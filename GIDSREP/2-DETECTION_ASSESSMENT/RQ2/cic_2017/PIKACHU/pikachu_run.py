#!/usr/bin/env python3
"""
pikachu_run.py
==============
PIKACHU for the EULER-style experiment grid (TensorFlow environment). Two stages:

  embed   Train the node embeddings of ONE graph (base, red or cpr) once, with a fixed seed. These are
          PIKACHU's short-term CTDNE embeddings per snapshot and its long-term GRU autoencoder output,
          exactly as main.py / pikachu.learn_embedding produce them. The result is FROZEN: every run
          of every configuration on that graph reads the same files (see PIKACHU_CHANGES.md).
  detect  One run (one configuration, one seed): load the frozen embedding of its graph, rebuild the
          per-snapshot graphs from the graph's CSV, add the configuration's feature (optional TDF / hist /
          quantiles / RED vector per directed IP pair, concatenated at the edge-probability step as in
          anomaly_detection.py), train the edge-probability weights with the run's seed, score the test
          flows, and write run.json and scores.npz into the run directory (metrics in the reduced,
          orig and inherited views of pikachu_scoring.py).

Nothing here changes the model: the calls into pikachu.py, utils.py and anomaly_detection.py are the
ones main.py makes. The differences are the staging, the seeds, the frozen embeddings, the per-run
directories and the outputs (see PIKACHU_CHANGES.md).

    python pikachu_run.py embed  --graph base --csv_dir DATA --embed_root EMB --seed 0
    python pikachu_run.py detect --graph base --csv_dir DATA --embed_root EMB --feature_dir FEAT \
        --run_dir RUNS/base/seed00 --config base --seed 0 [--feature tdf_b100_base.pkl --mode tdf --dim 100]
        [--feature_test tdf_b100_base_test.pkl]   (scored flows read this file, training rows --feature)
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import random
import resource
import shutil
import socket
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pikachu_grid as grid  # noqa: E402
from pikachu_scoring import inherited_or_orig, inherited_view, orig_view, pair_ids, reduced_view  # noqa: E402

DATASET = "cic_20"
FILE_TAG = "sample"          # main.py's file tag, used in every weight file name
DIM = grid.DIM               # PIKACHU embedding dimension, 100


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pikachu_args(csv, trainwin, alpha, support, iters, epochs, walklen, numwalk, train=True):
    return SimpleNamespace(
        dataset=DATASET, input=csv, dimensions=DIM, walklen=walklen, numwalk=numwalk,
        epoch=epochs, iter=iters, alpha=alpha, support=support, trainwin=trainwin,
        train=train, device="cpu", kde_file=None,
    )


def set_seeds(seed):
    """Python, NumPy and TensorFlow seeds, and TensorFlow op determinism. Single-threaded execution
    is NOT forced (see PIKACHU_CHANGES.md): with the frozen embeddings the detection stage is
    deterministic up to floating-point reduction order."""
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception as e:  # pragma: no cover - older TF
        log(f"op determinism not available: {e}")


def load_csv(csv):
    from utils import DataUtils
    data_df, node_map = DataUtils(data_folder=csv).get_data()
    return data_df, node_map


def build_graphs(data_df, node_map):
    from utils import GraphUtils
    g_util = GraphUtils(node_map)
    ids = data_df.snapshot.unique()
    return [g_util.create_graph(data_df[data_df["snapshot"] == t]) for t in ids], ids


def weight_name(dim=DIM):
    return "_" + DATASET + "_" + FILE_TAG + "_d" + str(dim) + ".pickle"


# ------------------------------------------------------------------------------- embed
def stage_embed(a):
    from pikachu import PIKACHU
    csv = os.path.join(a.csv_dir, grid.GRAPH_CSV[a.graph])
    out = os.path.join(a.embed_root, a.graph)
    if os.path.exists(os.path.join(out, "meta.json")) and not a.force:
        log(f"embedding for '{a.graph}' already frozen in {out}; not retraining (use --force to redo)")
        return
    if os.path.exists(out) and a.force:
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "weights"), exist_ok=True)
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    cwd = os.getcwd()
    os.chdir(out)  # pikachu.learn_embedding writes to weights/ relative to the working directory
    try:
        t_all = time.time()
        set_seeds(a.seed)
        t0 = time.time()
        data_df, node_map = load_csv(csv)
        graphs, ids = build_graphs(data_df, node_map)
        graph_s = time.time() - t0
        with open("node_map.pkl", "wb") as f:
            pickle.dump(node_map, f, protocol=pickle.HIGHEST_PROTOCOL)
        node_list = [str(v) for k, v in node_map.items()]
        args = pikachu_args(csv, a.trainwin, a.alpha, a.support, a.iter, a.epoch, a.walklen, a.numwalk)
        wf = weight_name()
        t1 = time.time()
        PIKACHU(args=args, node_list=node_list, node_map=node_map, graphs=graphs).learn_embedding(wf)
        embed_s = time.time() - t1
        meta = {
            "graph": a.graph, "csv": os.path.abspath(csv), "weight_file": wf, "seed": a.seed,
            "n_snapshots": int(len(ids)), "snapshot_ids": [int(x) for x in ids],
            "n_nodes": len(node_list), "graph_build_s": round(graph_s, 3),
            "embedding_train_s": round(embed_s, 3), "total_s": round(time.time() - t_all, 3),
            "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            "host": socket.gethostname(), "python": platform.python_version(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
        }
        with open("meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        log(f"embedding '{a.graph}' frozen: {meta['n_snapshots']} snapshots, {meta['n_nodes']} nodes, "
            f"{embed_s:.0f}s training -> {out}")
    finally:
        os.chdir(cwd)


# ------------------------------------------------------------------------------- detect
def stage_detect(a):
    from anomaly_detection import AnomalyDetection
    from pikachu_features import load_feature_dict
    csv = os.path.join(a.csv_dir, grid.GRAPH_CSV[a.graph])
    base_csv = os.path.join(a.csv_dir, grid.GRAPH_CSV["base"])
    emb_dir = os.path.join(a.embed_root, a.graph)
    meta_path = os.path.join(emb_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise SystemExit(f"no frozen embedding for graph '{a.graph}' in {emb_dir}; run the embed stage first")
    with open(meta_path) as f:
        emeta = json.load(f)

    run = os.path.abspath(a.run_dir)
    done = os.path.join(run, "run.json")
    if os.path.exists(done):
        with open(done) as f:
            if json.load(f).get("status") == "ok":
                log(f"{run} already finished; skipping")
                return
        log(f"{run} has a failed record; rerunning")
    os.makedirs(os.path.join(run, "weights"), exist_ok=True)
    os.makedirs(os.path.join(run, "results"), exist_ok=True)
    cwd = os.getcwd()
    os.chdir(run)
    backend = os.environ.get("PIKACHU_BACKEND", "cpu")   # cpu: anomaly_detection.py; gpu: anomaly_detection_gpu.py
    if backend not in ("cpu", "gpu"):
        raise SystemExit(f"PIKACHU_BACKEND must be cpu or gpu, got {backend!r}")
    rec = {"config": a.config, "seed": a.seed, "graph": a.graph, "feature": a.feature, "mode": a.mode,
           "dim": a.dim, "feature_test": a.feature_test, "status": "running", "run_dir": run, "host": socket.gethostname(),
           "slurm_job": os.environ.get("SLURM_JOB_ID"), "start": time.strftime("%Y-%m-%d %H:%M:%S"),
           "pikachu_workers": os.environ.get("PIKACHU_WORKERS"), "backend": backend, "stages": {}}
    try:
        t_all = time.time()
        set_seeds(a.seed)

        # 1. frozen embedding (linked, never written)
        t = time.time()
        wf = emeta["weight_file"]
        link = os.path.join("weights", "long_term" + wf)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.join(emb_dir, "weights", "long_term" + wf), link)
        with open(os.path.join(emb_dir, "node_map.pkl"), "rb") as f:
            frozen_map = pickle.load(f)
        with open(link, "rb") as f:
            long_term = pickle.load(f)
        long_term = np.transpose(long_term, (1, 0, 2))  # (node, time, dim) as main.py
        rec["stages"]["load_embedding_s"] = round(time.time() - t, 3)

        # 2. graphs of this run's CSV, with the frozen node map
        t = time.time()
        data_df, node_map = load_csv(csv)
        if node_map != frozen_map:
            raise SystemExit("node map of this CSV differs from the frozen embedding's map")
        ids_now = [int(x) for x in data_df.snapshot.unique()]
        if ids_now != emeta["snapshot_ids"]:
            raise SystemExit("snapshot order differs from the frozen embedding's; the split would misalign")
        base_ids = [int(x) for x in _base_frame(base_csv, a.trainwin)[1]]
        if ids_now[:a.trainwin] != base_ids[:a.trainwin]:
            raise SystemExit("the training snapshots of this graph differ from the base graph's; the split would misalign")
        graphs, _ = build_graphs(data_df, node_map)
        node_list = [str(v) for k, v in node_map.items()]
        rec["stages"]["build_graphs_s"] = round(time.time() - t, 3)

        # 3. feature (per directed IP pair), concatenated at the edge-probability step; with --feature_test the
        #    scored flows read that file instead (training rows keep --feature)
        kde, finfo, kde_test = None, None, None
        if a.feature:
            t = time.time()
            kde, finfo = load_feature_dict(os.path.join(a.feature_dir, a.feature), d=a.dim)
            rec["stages"]["load_feature_s"] = round(time.time() - t, 3)
            rec["feature_info"] = finfo
        if a.feature_test:
            if not a.feature:
                raise SystemExit("--feature_test needs --feature (the training rows' feature file)")
            t = time.time()
            kde_test, tinfo = load_feature_dict(os.path.join(a.feature_dir, a.feature_test), d=a.dim)
            rec["stages"]["load_feature_test_s"] = round(time.time() - t, 3)
            rec["feature_test_info"] = tinfo

        # 4. edge-probability weights (trained per run with the run's seed) and scoring
        args = pikachu_args(csv, a.trainwin, a.alpha, a.support, a.iter, a.epoch, a.walklen, a.numwalk)
        if backend == "gpu":
            from anomaly_detection_gpu import AnomalyDetectionGPU, device_info
            ad = AnomalyDetectionGPU(args, node_list, node_map, long_term, idx=0, kde_dict=kde, kde_dict_test=kde_test)
        else:
            ad = AnomalyDetection(args, node_list, node_map, long_term, idx=0, kde_dict=kde, kde_dict_test=kde_test)
        param = "weights/param_" + DATASET + "_" + FILE_TAG + "_d" + str(DIM) + ("_kde" if kde else "")
        t = time.time()
        edge_scores, pik_metrics = ad.anomaly_detection(graphs, param_file=param)
        rec["stages"]["weights_and_scoring_s"] = round(time.time() - t, 3)
        rec["stages"]["weights_train_s"] = round(ad.train_seconds or 0.0, 3)
        rec["stages"]["scoring_s"] = round(ad.score_seconds or 0.0, 3)
        if backend == "gpu":
            rec["gpu"] = device_info(ad.device)
        cutoff = float(pik_metrics["cutoff"])

        # 5. metrics: reduced view (flows the run scored) and original view (removed flows = not flagged)
        m_red = reduced_view(edge_scores, cutoff)
        base_df, _ = _base_frame(base_csv, a.trainwin)
        graph_orig = data_df["Unnamed: 0"].values  # original row index of each positional row (read_csv header=0)
        if a.graph == "base" and len(edge_scores) != len(base_df):
            raise SystemExit("base run did not score every original test flow")
        m_orig, arrays = orig_view(edge_scores, graph_orig, base_df, cutoff)
        # inherited view: a removed flow takes the score and verdict of the latest scored flow of its pair before it
        m_inh, arr_inh = inherited_view(_pair_ids(base_csv), arrays["orig_index"], arrays["scored"],
                                        arrays["score"], arrays["label"], arrays["pred"])
        m_inh = inherited_or_orig(m_orig, m_inh)
        arrays.update(arr_inh)

        # 6. outputs: compact per-flow scores, metrics, run record; drop PIKACHU's large CSV
        t = time.time()
        np.savez_compressed(os.path.join(run, "scores.npz"), **arrays)
        for fn in os.listdir(os.path.join(run, "results")):
            if fn.endswith("all_users.csv"):
                os.remove(os.path.join(run, "results", fn))
        # the trained edge-probability weights: 15-168 MB per run (~110 GB for the grid). Their size and sha256 are
        # recorded; the file is deleted unless --keep_weights (a seeded rerun recreates it).
        wdir = os.path.join(run, "weights")
        winfo = []
        for fn in sorted(os.listdir(wdir)):
            fp = os.path.join(wdir, fn)
            if fn.startswith("param") and os.path.isfile(fp) and not os.path.islink(fp):
                h = hashlib.sha256()
                with open(fp, "rb") as f:
                    for block in iter(lambda: f.read(1 << 22), b""):
                        h.update(block)
                winfo.append({"file": fn, "bytes": os.path.getsize(fp), "sha256": h.hexdigest()})
                if not a.keep_weights:
                    os.remove(fp)
        rec["weights"] = {"files": winfo, "kept": bool(a.keep_weights)}
        rec["stages"]["write_outputs_s"] = round(time.time() - t, 3)
        rec["cutoff"] = cutoff
        rec["metrics"] = {"pikachu_reported": {k: pik_metrics[k] for k in ("auc", "ap", "tpr", "fpr", "precision",
                                                                           "f1", "tp", "fp", "tn", "fn")},
                          "reduced": m_red, "orig": m_orig, "inherited": m_inh}
        rec["stages"]["total_s"] = round(time.time() - t_all, 3)
        rec["maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        rec["status"] = "ok"
        rec["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
        log(f"{a.config} seed{a.seed}: AUC(orig) {m_orig['auc']:.4f} AP {m_orig['ap']:.4f} "
            f"F1 {m_orig['f1']:.4f} FPR {m_orig['fpr']:.4f}  total {rec['stages']['total_s']:.0f}s")
    except BaseException as e:
        rec["status"] = "failed"
        rec["error"] = repr(e)
        raise
    finally:
        with open(os.path.join(run, "run.json"), "w") as f:
            json.dump(rec, f, indent=2, default=str)
        os.chdir(cwd)


_BASE_CACHE = {}
_PAIR_CACHE = {}


def _pair_ids(base_csv):
    if base_csv not in _PAIR_CACHE:
        _PAIR_CACHE[base_csv] = pair_ids(base_csv)
    return _PAIR_CACHE[base_csv]


def _base_frame(base_csv, trainwin):
    """Original test rows (index = original row index, column label) and the train snapshot ids."""
    import pandas as pd
    if base_csv in _BASE_CACHE:
        return _BASE_CACHE[base_csv]
    df = pd.read_csv(base_csv, index_col=0, usecols=[0, 4, 5])  # index = original row, label, snapshot
    ids = pd.unique(df["snapshot"].values)
    test = df[~df["snapshot"].isin(ids[:trainwin])][["label", "snapshot"]]
    _BASE_CACHE[base_csv] = (test, ids)
    return test, ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["embed", "detect"])
    ap.add_argument("--graph", choices=grid.GRAPHS, required=True)
    ap.add_argument("--csv_dir", required=True)
    ap.add_argument("--embed_root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--trainwin", type=int, default=25)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--support", type=int, default=15)  # run_pikachu_experiments.sh SUPPORT=15
    ap.add_argument("--iter", type=int, default=10)
    ap.add_argument("--epoch", type=int, default=50)
    ap.add_argument("--walklen", type=int, default=500)
    ap.add_argument("--numwalk", type=int, default=1)
    ap.add_argument("--feature_dir", default=None)
    ap.add_argument("--feature", default=None)
    ap.add_argument("--feature_test", default=None,
                    help="feature file read for the scored flows instead of --feature (same dimension)")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--config", default="base")
    ap.add_argument("--run_dir", default=None)
    ap.add_argument("--keep_weights", action="store_true",
                    help="keep the trained edge-probability weights (deleted by default after a successful run)")
    a = ap.parse_args()
    # both stages chdir into their output directory before reading inputs: make every path absolute first
    for k in ("csv_dir", "embed_root", "feature_dir", "run_dir"):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    if a.stage == "embed":
        stage_embed(a)
    else:
        if not a.run_dir:
            ap.error("--run_dir is required for detect")
        stage_detect(a)


if __name__ == "__main__":
    main()
