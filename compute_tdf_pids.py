#!/usr/bin/env python3
"""
compute_tdf_pids.py
===================
Stage 1 of the TDF experiments for KAIROS / ORTHRUS (PIDSMaker), the counterpart of
GIDSREP/.../EULER/compute_tdf_euler.py.

For every edge (src, dst, edge_type) with >= --min_occurrences timestamps in the train +
val feat_inference files, fit one Timing Distribution Function on its inter-arrival times
(paper Sec. IV-B, VI-A) and store ONLY the retained DPGMM components:

    stored per edge : (w_k, mu_k, sigma_k) for each retained component
                      + (delta_min, delta_max), the range used by the Eq. 18 grid
    NOT stored      : timestamps, inter-arrival times, density vectors

The d-point vectors (Eq. 17-20) are rebuilt by RKHSVectorLoader when the detector loads
the file, with d = kde_params.rkhs_dim, so one file serves every d.

Fit: pidsmaker/utils/tdf.py (a copy of EULER's loaders/tdf.py): scikit-learn
BayesianGaussianMixture, Dirichlet-process prior 1/k, scikit-learn default priors
otherwise, k = --max_components, keep the heaviest components covering 99% of the weight,
random 50,000-event subsample for longer edges (delta_min / delta_max from all events),
max_iter 200, random_state 42. Units: the raw timestamps (ns for DARPA E3).
Edges are fitted in parallel (one process per core, largest edges first); each fit is
independent and seeded, so the result is identical to a single-core run.

Edge set and parsing are kde_computation.py's (extract_edge_timestamps +
filter_merged_edges with use_timestamp_diffs=True), so the keys equal those of the
existing DPGMM / hist / quantile vectors and of the reduced graphs built from them.

Sources and key filters (Algorithm 1 = fit on the events BEFORE the reduction, keep the
edges AFTER it):
    --artifacts_dir R            events from R's feat_inference (train + val)
    --from_construction R        events from R's construction windows, --splits (default train val)
    --keep_keys_root R           keep the keys of R's feat_inference (detection prep roots)
    --keep_keys_construction R   keep the keys of R's construction windows over the same --splits
                                 (roots that stop at construction, e.g. red_exp/<DATASET>/<tech>)
The size baselines (jobs/reduction/02_tdf.sh) use --from_construction <unfused root>
--keep_keys_construction <technique root> --splits train val test: one TDF per edge key over
all days, for the edges the technique kept. The detection features keep the defaults.

Output: <output_dir>/<DATASET>_kde_vectors.pt (format 'tdf_components_v1', see
pidsmaker/utils/tdf.py) and <output_dir>/<DATASET>_tdf_stats.json.

Usage:
    python compute_tdf_pids.py kairos_kde_diff CLEARSCOPE_E3 \
        --artifacts_dir artifacts_clearscope_temporal --max_components 100 \
        --output_dir tdf_exp/features/kairos/tdf_b100
"""
import argparse
import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from kde_computation import (  # noqa: E402  (same edge set / parsing as the DPGMM vectors)
    SimpleConfig,
    extract_edge_timestamps,
    filter_merged_edges,
    load_config,
)
from pidsmaker.utils import tdf  # noqa: E402

logger = logging.getLogger("compute_tdf_pids")


def edge_timestamps_from_construction(root, dataset, splits=("train", "val"), n_threads=4):
    """{(src, dst, edge_type): [t, ...]} read from the construction-stage window graphs of `root`
    (nx/graph_<day>/<window>), i.e. before any later reduction. Keys and timestamps are the ones
    feat_inference writes (src=u, dst=v, edge_type = one-hot index of the label, t = time)."""
    import glob
    from concurrent.futures import ThreadPoolExecutor

    from pidsmaker.config.config import DATASET_DEFAULT_CONFIG
    from pidsmaker.utils.dataset_utils import rel2id_darpa_tc

    hashes = [d for d in glob.glob(os.path.join(root, "construction", dataset, "construction", "*"))
              if os.path.isdir(d)]
    if len(hashes) != 1:
        raise SystemExit(f"{root}: expected one construction hash dir, found {len(hashes)}")
    days = [d for s in splits for d in DATASET_DEFAULT_CONFIG[dataset][f"{s}_files"]]
    files = sorted(f for d in days for f in glob.glob(os.path.join(hashes[0], "nx", d, "*")))

    def one(path):
        g = torch.load(path, weights_only=False)
        return [(int(u), int(v), rel2id_darpa_tc[a["label"]] - 1, int(a["time"]))
                for u, v, a in g.edges(data=True)]

    edge_ts = {}
    with ThreadPoolExecutor(n_threads) as ex:
        for rows in ex.map(one, files):
            for u, v, e, t in rows:
                edge_ts.setdefault((u, v, e), []).append(t)
    logger.info(f"{len(files)} construction windows ({', '.join(days)}) from {hashes[0]}")
    return edge_ts


def _fit_one(i, diffs, k, retain, downsample, seed, max_iter):
    """One edge's fit in a worker process (one BLAS thread per worker)."""
    warnings.filterwarnings("ignore")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:  # pragma: no cover
        pass
    t0 = time.perf_counter()
    comps, rng, _ = tdf.fit_tdf(diffs, max_components=k, retain=retain, downsample=downsample,
                                random_state=seed, max_iter=max_iter)
    return i, comps, rng, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="config name, used for dataset settings only (e.g. kairos_kde_diff)")
    ap.add_argument("dataset", help="e.g. CLEARSCOPE_E3")
    ap.add_argument("--artifacts_dir", default=None, help="artifact root holding feat_inference/")
    ap.add_argument("--feat_hash", default=None, help="feat_inference hash (default: the latest one)")
    ap.add_argument("--from_construction", default=None,
                    help="read train+val events from this root's construction graphs instead of feat_inference "
                         "(the unfused graph BEFORE CPR, for the paper's Algorithm 1)")
    ap.add_argument("--keep_keys_root", default=None,
                    help="keep only edges present in this root's train+val feat_inference (the edges the "
                         "reduction kept, Algorithm 1)")
    ap.add_argument("--keep_keys_hash", default=None, help="feat_inference hash of --keep_keys_root")
    ap.add_argument("--keep_keys_construction", default=None,
                    help="keep only edges present in this root's construction graphs over --splits (the edges "
                         "the reduction kept, Algorithm 1) for roots that stop at the construction stage, e.g. "
                         "red_exp/<DATASET>/<technique>; not with --keep_keys_root")
    ap.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"],
                    help="day groups read from --from_construction (and --keep_keys_construction); the "
                         "feat_inference source always reads train and val")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_components", type=int, default=100, help="DPGMM upper bound k")
    ap.add_argument("--retain", type=float, default=tdf.DEFAULT_RETAIN)
    ap.add_argument("--downsample", type=int, default=tdf.DEFAULT_DOWNSAMPLE)
    ap.add_argument("--max_iter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_occurrences", type=int, default=10, help="keep edges with >= this many timestamps")
    ap.add_argument("--kde_dim", type=int, default=tdf.DEFAULT_DIM, help="default rebuild size d stored in the file")
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--io_workers", type=int, default=4)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    splits = tuple(dict.fromkeys(a.splits))  # order kept, duplicates dropped
    if a.keep_keys_root and a.keep_keys_construction:
        raise SystemExit("give --keep_keys_root or --keep_keys_construction, not both")
    if splits != ("train", "val") and not a.from_construction:
        raise SystemExit("--splits other than 'train val' needs --from_construction (feat_inference holds train and val)")
    os.makedirs(a.output_dir, exist_ok=True)
    t_all = time.time()

    cfg = SimpleConfig(load_config(a.model), a.dataset)
    t0 = time.time()
    if a.from_construction:
        edge_ts = edge_timestamps_from_construction(os.path.abspath(a.from_construction), a.dataset,
                                                    splits=splits, n_threads=a.io_workers)
    else:
        if not a.artifacts_dir:
            raise SystemExit("give --artifacts_dir or --from_construction")
        edge_ts = extract_edge_timestamps(cfg, a.dataset, feat_hash=a.feat_hash, n_workers=a.io_workers,
                                          artifacts_dir=os.path.abspath(a.artifacts_dir))
    load_seconds = time.time() - t0
    keys, gaps, counts_all = filter_merged_edges(edge_ts, a.min_occurrences, use_timestamp_diffs=True)
    post_counts = None
    if a.keep_keys_root or a.keep_keys_construction:
        # Algorithm 1: TDF of every edge the reduction KEEPS, fitted on its events before the reduction
        if a.keep_keys_construction:
            kept_root = os.path.abspath(a.keep_keys_construction)
            kept_ts = edge_timestamps_from_construction(kept_root, a.dataset, splits=splits, n_threads=a.io_workers)
        else:
            kept_root = os.path.abspath(a.keep_keys_root)
            kept_ts = extract_edge_timestamps(cfg, a.dataset, feat_hash=a.keep_keys_hash, n_workers=a.io_workers,
                                              artifacts_dir=kept_root)
        sel = [i for i, k in enumerate(keys) if k in kept_ts]
        logger.info(f"Keeping {len(sel):,} of {len(keys):,} eligible edges present after the reduction "
                    f"({kept_root}); events {sum(len(gaps[i]) + 1 for i in sel):,} before -> "
                    f"{sum(len(kept_ts[keys[i]]) for i in sel):,} after")
        post_counts = {keys[i]: len(kept_ts[keys[i]]) for i in sel}
        keys, gaps = [keys[i] for i in sel], [gaps[i] for i in sel]
        del kept_ts
    n_events_total = int(sum(len(v) for v in edge_ts.values()))
    del edge_ts
    lens = np.array([len(g) for g in gaps], dtype=np.int64)
    logger.info(f"{len(keys):,} edges with >= {a.min_occurrences} timestamps of {len(counts_all):,} "
                f"({n_events_total:,} events); gaps per edge: median {np.median(lens):.0f}, "
                f"max {lens.max() if len(lens) else 0}")

    order = np.argsort(-lens, kind="stable")  # largest first (LPT scheduling)
    logger.info(f"Fitting k={a.max_components} on {a.n_jobs} worker(s) ...")
    from joblib import Parallel, delayed
    t1 = time.time()
    res = Parallel(n_jobs=a.n_jobs, batch_size=1, prefer="processes")(
        delayed(_fit_one)(int(i), gaps[i], a.max_components, a.retain, a.downsample, a.seed, a.max_iter)
        for i in order)
    fit_seconds = time.time() - t1

    tdf_dict, counts, per_key_s = {}, {}, np.zeros(len(keys))
    for i, comps, rng, sec in res:
        tdf_dict[keys[i]] = (comps, rng)
        counts[keys[i]] = int(counts_all[keys[i]])
        per_key_s[i] = sec

    out = {
        "format": tdf.FORMAT_TAG,
        "tdf_dict": tdf_dict,
        "counts": counts,
        "metadata": {
            "dataset": a.dataset,
            "rkhs_dim": a.kde_dim,
            "max_components": a.max_components,
            "weight_concentration_prior": 1.0 / a.max_components,
            "retain": a.retain,
            "downsample": a.downsample,
            "max_iter": a.max_iter,
            "seed": a.seed,
            "min_occurrences": a.min_occurrences,
            "use_timestamp_diffs": True,
            "units": "raw timestamp units (ns for DARPA E3)",
            "splits": list(splits),
            "artifacts_dir": os.path.abspath(a.artifacts_dir) if a.artifacts_dir else None,
            "feat_hash": a.feat_hash,
            "from_construction": os.path.abspath(a.from_construction) if a.from_construction else None,
            "keep_keys_root": os.path.abspath(a.keep_keys_root) if a.keep_keys_root else None,
            "keep_keys_construction": (os.path.abspath(a.keep_keys_construction)
                                       if a.keep_keys_construction else None),
            "algorithm1": bool(a.from_construction and (a.keep_keys_root or a.keep_keys_construction)),
            "timestamps_after_reduction": ({f"{s},{d},{e}": c for (s, d, e), c in post_counts.items()}
                                           if post_counts is not None else None),
            "n_edges_total": len(counts_all),
            "n_events_total": n_events_total,
            "n_jobs": a.n_jobs,
            "load_seconds": load_seconds,
            "fit_seconds": fit_seconds,                       # wall, n_jobs workers
            "fit_cpu_seconds": float(per_key_s.sum()),        # sum of per-edge fits = single-core time
            "per_edge_n_gaps": lens.tolist(),                 # aligned with per_edge_fit_seconds
            "per_edge_fit_seconds": per_key_s.round(5).tolist(),
            "edge_key_format": "(src, dst, edge_type)",
            "source": "compute_tdf_pids.py",
            "created": datetime.now().isoformat(timespec="seconds"),
        },
    }
    path = tdf.feature_file_path(a.output_dir, a.dataset)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(out, tmp)
    os.replace(tmp, path)

    s = tdf.storage_summary(out)
    stats = {k: v for k, v in out["metadata"].items()
             if not k.startswith("per_edge") and k != "timestamps_after_reduction"}
    stats["storage"] = s
    stats["file_bytes"] = os.path.getsize(path)
    stats["legacy_vector_bytes_d20_float32"] = s["n_edges"] * 20 * 4
    stats["total_seconds"] = time.time() - t_all
    with open(os.path.join(a.output_dir, f"{a.dataset}_tdf_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Done in {stats['total_seconds']:.1f}s (load {load_seconds:.1f}s, fit {fit_seconds:.1f}s wall, "
                f"{per_key_s.sum():.1f}s summed)")
    logger.info(f"  edges {s['n_edges']:,}; components/edge mean {s['components_mean']:.2f}, max {s['components_max']}")
    logger.info(f"  numbers/edge (3K+2) {s['numbers_per_edge_mean']:.2f}; stored {s['bytes_stored'] / 1e6:.3f} MB "
                f"float64 ({s['bytes_float32_equiv'] / 1e6:.3f} MB float32)")
    logger.info(f"  -> {path}")


if __name__ == "__main__":
    main()
