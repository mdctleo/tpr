#!/usr/bin/env python3
"""
Summarise the KAIROS / ORTHRUS TDF runs on CLEARSCOPE_E3 (tdf_exp/runs/<det>/<cfg>/seed<k>/run.json),
the PIDS counterpart of GIDSREP/.../EULER/summarize_gids_n50.py.

Per run (runs.csv)
  * epoch choice: best = highest TP, ties -> higher AUC (as collect_dpgmm_dims.py); also the last
    evaluated epoch. Metrics at both: tp fp fn tn accuracy precision recall fscore fpr auc ap
    adp_score attacks_detected.
  * node delta (Table VII): nodes whose y_hat differs from the same-seed reference run at the
    best epochs; reference = base for main/temporal configs, gr_base for the CPR family and
    nm_base for the NodeMerge family (plus node_delta_vs_base for both reduction families).
    Nodes missing from one run count as not flagged.
  * reduction families' "original node set" view (*_orig): metrics recomputed over the node set
    of the same-seed base run, with nodes removed by the reduction counted as not flagged (as
    EULER's *_orig).
  * timings from run.json: every pipeline stage (wall / CPU), data load, model build,
    feature read / Eq. 17-20 rebuild / lookup, train loop and per-epoch train, inference per
    split, ms per batch, tainted-batch (edges with a TDF) train and test ms, evaluation,
    peak GPU memory, max RSS; stage-1 fit / build time and storage from the feature files;
    reduction time from the reduction summaries.
Per config (configs.csv): mean and std over seeds, number of finished runs.
significance.csv: two-sided Mann-Whitney U per detector and metric, every config vs base, red,
  hist100 and q100 (CPR family vs gr_base, NodeMerge family vs nm_base), Holm-corrected within
  each (detector, metric, reference).
stage_table_<det>.csv: stage x config (mean +- std), as EULER's summary/stage_table.csv.

    python summarize_pids_tdf.py [--exp tdf_exp] [--out tdf_exp/summary]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

METRICS = ["tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "fscore", "fpr", "auc", "ap",
           "adp_score", "attacks_detected"]
TEST_METRICS = ["fpr", "precision", "fscore", "auc", "ap", "tp", "fp", "node_delta"]


def family(cfg):
    if cfg.startswith("gr_"):
        return "graph_reduction"
    if cfg.startswith("nm_"):
        return "graph_reduction_nm"
    if cfg.startswith("hist") or re.match(r"^q\d+$", cfg):
        return "temporal"
    return "main"


# reference config of each family (the unreduced base for main/temporal)
FAMILY_REF = {"graph_reduction": "gr_base", "graph_reduction_nm": "nm_base"}
REDUCTION_FAMILIES = set(FAMILY_REF)
# TDF file whose fit time the stage table reports for a *_tdf_* config of a reduction family
FAMILY_TDF_FEATURE = {"gr_": "gr_tdf_pre_b100", "nm_": "nm_tdf_pre_b100"}


def epoch_metrics(ep):
    out = {k: ep.get(k) for k in METRICS if k != "fpr" and k != "attacks_detected"}
    fp, tn = ep.get("fp"), ep.get("tn")
    out["fpr"] = fp / (fp + tn) if fp is not None and tn and (fp + tn) > 0 else None
    out["attacks_detected"] = ep.get("percent_detected_attacks")
    return out


def pick_epochs(eval_epochs):
    eps = {int(k): v for k, v in eval_epochs.items() if "tp" in v}
    if not eps:
        return None, None
    best = max(eps, key=lambda e: (eps[e].get("tp", -1), eps[e].get("auc", float("-inf")) or float("-inf"), -e))
    return best, max(eps)


def load_preds(pr_dir, epoch):
    p = os.path.join(pr_dir or "", f"result_model_epoch_{epoch}.pth")
    if not pr_dir or not os.path.exists(p):
        return None
    res = torch.load(p, map_location="cpu")
    return {int(n): (int(v.get("y_hat", 0)), int(v.get("y_true", 0))) for n, v in res.items()}


def node_delta(a, b):
    if a is None or b is None:
        return None
    nodes = set(a) | set(b)
    return sum(1 for n in nodes if a.get(n, (0, 0))[0] != b.get(n, (0, 0))[0])


def orig_view(preds, universe):
    """Confusion counts over the reference node set; nodes missing from preds (removed by the
    reduction) = not flagged."""
    if preds is None or universe is None:
        return {}
    tp = fp = fn = tn = 0
    for n, (_, y_true) in universe.items():
        y_hat = preds.get(n, (0, y_true))[0]
        if y_true and y_hat:
            tp += 1
        elif y_true:
            fn += 1
        elif y_hat:
            fp += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tp_orig": tp, "fp_orig": fp, "fn_orig": fn, "tn_orig": tn,
            "precision_orig": prec, "recall_orig": rec,
            "fscore_orig": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr_orig": fp / (fp + tn) if fp + tn else 0.0,
            "accuracy_orig": (tp + tn) / max(tp + fp + fn + tn, 1),
            "nodes_missing_vs_base": sum(1 for n in universe if n not in preds)}


def mean_of(d, key):
    vals = [v.get(key) for v in d.values() if isinstance(v, dict) and v.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def timing_row(rj):
    r = {}
    st = rj.get("stages", {})
    for t, v in st.items():
        r[f"stage_{t}_s"] = v.get("wall_s")
        r[f"stage_{t}_cpu_s"] = v.get("cpu_s")
        r[f"stage_{t}_executed"] = v.get("executed")
    tr, inf, fe, ev = rj.get("training", {}), rj.get("inference", {}), rj.get("features", {}), rj.get("evaluation", {})
    for k in ("data_load_s", "data_load_cpu_s", "model_build_s", "model_build_cpu_s", "train_loop_s",
              "train_epoch_mean_s", "epochs_run", "n_parameters", "peak_train_gpu_gb", "n_train_batches"):
        r[k] = tr.get(k)
    r["train_epoch_cpu_mean_s"] = mean_of(tr.get("epochs", {}), "train_cpu_s")
    bt = (tr.get("batch_timing") or {})
    for part in ("all", "tainted", "untainted"):
        for f in ("total_time_ms_mean", "forward_time_ms_mean", "backward_time_ms_mean"):
            r[f"train_{part}_{f}"] = (bt.get(part) or {}).get(f)
        r[f"train_{part}_batches"] = (bt.get(part) or {}).get("n")
    r["inference_total_s"] = inf.get("total_s")
    ie = inf.get("epochs", {})
    for sp in ("val", "test"):
        r[f"{sp}_s_mean"] = mean_of(ie, f"{sp}_s")
        r[f"{sp}_ms_per_batch_mean"] = mean_of(ie, f"{sp}_ms_per_batch")
        r[f"{sp}_peak_gpu_gb_max"] = max([v.get(f"{sp}_peak_gpu_gb") or 0 for v in ie.values()] or [0]) or None
        vals = [((v.get("batch_timing") or {}).get(sp) or {}).get("tainted", {}).get("forward_time_ms_mean")
                for v in ie.values()]
        vals = [x for x in vals if x is not None]
        r[f"{sp}_tainted_forward_ms_mean"] = float(np.mean(vals)) if vals else None
        vals = [((v.get("batch_timing") or {}).get(sp) or {}).get("all", {}).get("forward_time_ms_mean")
                for v in ie.values()]
        vals = [x for x in vals if x is not None]
        r[f"{sp}_all_forward_ms_mean"] = float(np.mean(vals)) if vals else None
    for k in ("read_s", "rebuild_s", "normalize_s", "table_mb", "file_mb", "n_edges", "dim",
              "lookup_train_s", "lookup_val_s", "lookup_test_s", "uses_with_vector", "uses_fallback",
              "meta_fit_seconds", "meta_build_seconds", "meta_max_components"):
        r[f"feat_{k}"] = fe.get(k)
    stor = fe.get("storage") or {}
    r["feat_components_mean"] = stor.get("components_mean")
    r["feat_bytes_stored"] = stor.get("bytes_stored")
    r["feat_bytes_float32"] = stor.get("bytes_float32_equiv")
    r["eval_s_mean"] = mean_of(ev.get("epochs", {}), "eval_s")
    r["tw_labels_s"] = ev.get("tw_labels_s")
    c = rj.get("context", {})
    r["pipeline_wall_s"] = c.get("pipeline_wall_s")
    r["maxrss_mb"] = c.get("maxrss_mb")
    r["host"] = c.get("host")
    r["gpu"] = c.get("gpu")
    return r


def stage1_info(exp, det):
    """Fit / build seconds and storage of every feature file, reduction seconds of prep roots."""
    out = {}
    for stats in glob.glob(os.path.join(exp, "features", det, "*", "*_tdf_stats.json")):
        name = os.path.basename(os.path.dirname(stats))
        s = json.load(open(stats))
        out[name] = {"fit_seconds": s.get("fit_seconds"), "fit_cpu_seconds": s.get("fit_cpu_seconds"),
                     "n_jobs": s.get("n_jobs"), "load_seconds": s.get("load_seconds"),
                     "components_mean": s["storage"]["components_mean"],
                     "bytes_stored": s["storage"]["bytes_stored"],
                     "bytes_float32": s["storage"]["bytes_float32_equiv"],
                     "n_edges": s["storage"]["n_edges"]}
    for root in glob.glob(os.path.join(exp, "prep", f"{det}_*")):
        for summ in glob.glob(os.path.join(root, "**", "reduction_summary.json"), recursive=True):
            s = json.load(open(summ))
            key = "reduction_" + os.path.basename(root)
            if "reduction_seconds" in s:
                out[key] = {"seconds": s["reduction_seconds"],
                            "edges_in": sum(v.get("total_original_edges", 0) for v in s["splits"].values()),
                            "edges_out": sum(v.get("total_reduced_edges", 0) for v in s["splits"].values())}
            else:  # CPR / NodeMerge (reduce_graphs_faust.py; NodeMerge adds its learning pass)
                out[key] = {"seconds": sum(v.get("seconds", 0) for v in s["splits"].values())
                            + (s.get("nodemerge") or {}).get("learning_seconds", 0),
                            "edges_in": sum(v.get("edges_in", 0) for v in s["splits"].values()),
                            "edges_out": sum(v.get("edges_kept", 0) for v in s["splits"].values()),
                            "per_split": {k: {kk: v.get(kk) for kk in ("edges_in", "edges_kept", "reduction_pct",
                                                                       "nodes_removed", "reduced")}
                                          for k, v in s["splits"].items()}}
    return out


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tdf_exp"))
    ap.add_argument("--runs", default=None, help="default <exp>/runs")
    ap.add_argument("--out", default=None, help="default <exp>/summary")
    a = ap.parse_args()
    runs_dir = a.runs or os.path.join(a.exp, "runs")
    out_dir = a.out or os.path.join(a.exp, "summary")
    os.makedirs(out_dir, exist_ok=True)

    recs, preds = [], {}
    for rjp in sorted(glob.glob(os.path.join(runs_dir, "*", "*", "seed*", "run.json"))):
        seed_dir = os.path.dirname(rjp)
        det, cfg, seed = rjp.split(os.sep)[-4], rjp.split(os.sep)[-3], int(os.path.basename(seed_dir)[4:])
        rj = json.load(open(rjp))
        row = {"detector": det, "config": cfg, "family": family(cfg), "seed": seed, "status": rj.get("status")}
        ev = rj.get("evaluation", {})
        best, last = pick_epochs(ev.get("epochs", {}))
        row["best_epoch"], row["last_epoch"] = best, last
        if best is not None:
            for k, v in epoch_metrics(ev["epochs"][str(best)]).items():
                row[k] = v
            for k, v in epoch_metrics(ev["epochs"][str(last)]).items():
                row[f"{k}_last"] = v
            preds[(det, cfg, seed)] = load_preds(ev.get("precision_recall_dir"), best)
        row.update(timing_row(rj))
        recs.append(row)
    if not recs:
        raise SystemExit(f"No run.json under {runs_dir}")
    df = pd.DataFrame(recs)

    # node delta + original-node-set view
    nd, ndb, origs = [], [], []
    for _, r in df.iterrows():
        key = (r.detector, r.config, r.seed)
        ref_cfg = FAMILY_REF.get(r.family, "base")
        nd.append(node_delta(preds.get(key), preds.get((r.detector, ref_cfg, r.seed)))
                  if r.config != ref_cfg else 0)
        if r.family in REDUCTION_FAMILIES:
            base = preds.get((r.detector, "base", r.seed))
            ndb.append(node_delta(preds.get(key), base))
            origs.append(orig_view(preds.get(key), base))
        else:
            ndb.append(nd[-1])
            origs.append({})
    df["node_delta"] = nd
    df["node_delta_vs_base"] = ndb
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(origs)], axis=1)
    df.to_csv(os.path.join(out_dir, "runs.csv"), index=False)

    ok = df[df.status == "ok"]
    num_cols = [c for c in ok.columns if c not in ("detector", "config", "family", "seed", "status", "host", "gpu")
                and pd.api.types.is_numeric_dtype(ok[c])]
    g = ok.groupby(["detector", "family", "config"])
    agg = g[num_cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg.insert(0, "n_runs", g.size())
    agg.reset_index().to_csv(os.path.join(out_dir, "configs.csv"), index=False)

    # significance
    sig = []
    try:
        from scipy.stats import mannwhitneyu
        for det, dd in ok.groupby("detector"):
            for metric in TEST_METRICS:
                for ref in ("base", "red", "hist100", "q100", "gr_base", "nm_base"):
                    refv = dd[dd.config == ref][metric].dropna()
                    if len(refv) < 2:
                        continue
                    # a reduction family's configs are compared with its own base only
                    ref_family = family(ref) if family(ref) in REDUCTION_FAMILIES else None
                    cands = [c for c in dd.config.unique() if c != ref and
                             (family(c) if family(c) in REDUCTION_FAMILIES else None) == ref_family]
                    rows = []
                    for c in cands:
                        v = dd[dd.config == c][metric].dropna()
                        if len(v) < 2:
                            continue
                        p = mannwhitneyu(v, refv, alternative="two-sided").pvalue
                        rows.append({"detector": det, "metric": metric, "reference": ref, "config": c,
                                     "n": len(v), "n_ref": len(refv), "median": float(v.median()),
                                     "median_ref": float(refv.median()), "p": float(p)})
                    if rows:
                        adj = holm(np.array([x["p"] for x in rows]))
                        for x, pa in zip(rows, adj):
                            x["p_holm"] = float(pa)
                        sig.extend(rows)
    except ImportError:
        print("scipy not available: significance.csv skipped")
    pd.DataFrame(sig).to_csv(os.path.join(out_dir, "significance.csv"), index=False)

    # stage table per detector (EULER summary/stage_table.csv layout)
    stages = [
        ("stage1: fit / build (s)", None),
        ("load: data load (s)", "data_load_s"),
        ("load: model build incl. feature read+rebuild (s)", "model_build_s"),
        ("load: feature file read (s)", "feat_read_s"),
        ("load: Eq. 17-20 rebuild (s)", "feat_rebuild_s"),
        ("train: loop, all epochs (s)", "train_loop_s"),
        ("train: per epoch (s)", "train_epoch_mean_s"),
        ("train: per batch, all (ms)", "train_all_total_time_ms_mean"),
        ("train: per batch, tainted (ms)", "train_tainted_total_time_ms_mean"),
        ("train: feature lookup (s)", "feat_lookup_train_s"),
        ("inference: all evaluated epochs (s)", "inference_total_s"),
        ("inference: val per epoch (s)", "val_s_mean"),
        ("inference: test per epoch (s)", "test_s_mean"),
        ("inference: test per batch (ms)", "test_ms_per_batch_mean"),
        ("inference: test per batch, tainted (ms)", "test_tainted_forward_ms_mean"),
        ("inference: feature lookup, test (s)", "feat_lookup_test_s"),
        ("evaluation: per epoch (s)", "eval_s_mean"),
        ("stage: batching (s)", "stage_batching_s"),
        ("stage: training incl. inference (s)", "stage_training_s"),
        ("stage: evaluation (s)", "stage_evaluation_s"),
        ("total: pipeline wall (s)", "pipeline_wall_s"),
        ("memory: peak train GPU (GB)", "peak_train_gpu_gb"),
        ("memory: max RSS (MB)", "maxrss_mb"),
        ("storage: feature table in memory (MB)", "feat_table_mb"),
        ("storage: TDF stored, float64 (MB)", "feat_bytes_stored"),
    ]
    for det, dd in ok.groupby("detector"):
        s1 = stage1_info(a.exp, det)
        json.dump(s1, open(os.path.join(out_dir, f"stage1_{det}.json"), "w"), indent=2)
        cols = {}
        for cfg, cd in dd.groupby("config"):
            col = {}
            for label, key in stages:
                if key is None:
                    m = re.match(r"^(tdf_b\d+)_d\d+$", cfg)
                    name = m.group(1) if m else next(
                        (feat for pre, feat in FAMILY_TDF_FEATURE.items() if cfg.startswith(pre + "tdf")), None)
                    fs = s1.get(name or "", {}).get("fit_seconds")
                    if fs is None:
                        fs = cd["feat_meta_build_seconds"].dropna().mean() if "feat_meta_build_seconds" in cd else None
                    col[label] = "" if fs is None or (isinstance(fs, float) and np.isnan(fs)) else f"{fs:.2f}"
                    continue
                v = cd[key].dropna() if key in cd else pd.Series(dtype=float)
                if key == "feat_bytes_stored":
                    v = v / 1e6
                col[label] = "" if v.empty else (f"{v.mean():.3f} ± {v.std():.3f}" if len(v) > 1 else f"{v.mean():.3f}")
            cols[cfg] = col
        pd.DataFrame(cols).to_csv(os.path.join(out_dir, f"stage_table_{det}.csv"))

    # short text summary
    lines = []
    for (det, fam, cfg), cd in ok.groupby(["detector", "family", "config"]):
        lines.append(f"{det:8s} {fam:16s} {cfg:18s} n={len(cd)}  TP {cd.tp.mean():.1f}  FP {cd.fp.mean():8.1f} "
                     f"FPR {cd.fpr.mean():.5f}  prec {cd.precision.mean():.5f}  AUC {cd.auc.mean():.4f}  "
                     f"node delta {cd.node_delta.mean():8.1f}  train/epoch {cd.train_epoch_mean_s.mean():.1f}s  "
                     f"test/batch {cd.test_ms_per_batch_mean.mean():.1f}ms")
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n{len(df)} runs ({len(ok)} ok) -> {out_dir}")


if __name__ == "__main__":
    main()
