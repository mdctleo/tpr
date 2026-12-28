#!/usr/bin/env python3
"""
pikachu_summary.py
==================
Collects the PIKACHU grid (runs/<config>/seed<NN>/run.json) into the tables EULER's summaries give:
  runs.csv          one row per run (all metrics of the three views, stage timings, memory)
  configs.csv       mean and std over the seeds, per configuration
  significance.csv  two-sided Mann-Whitney U of every config against the reference configs
                    (base, cpr_base, cpr_tdf_post, cpr_tdf_pre), Holm-corrected per (metric, reference)
  timing.csv        mean stage times per configuration (embedding is not repeated per run; see the embed records)
No TensorFlow needed.

    python pikachu_summary.py --runs RUNS --out SUMMARY [--embed EMBED] [--view orig|reduced|inherited]
Views (pikachu_scoring.py): reduced = scored flows only. orig = all original test flows, removed = not
flagged. inherited = all original test flows, removed = the verdict of the live edge they were merged into.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

METRICS = ["auc", "ap", "f1", "precision", "tpr", "fpr", "tp", "fp", "fn", "tn"]
REFERENCES = ["base", "cpr_base", "cpr_tdf_post_b100_d100", "cpr_tdf_pre_b100_d100"]
VIEWS = ("orig", "reduced", "inherited")


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def load_runs(root):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "seed*", "run.json"))):
        with open(path) as f:
            r = json.load(f)
        row = {"config": r["config"], "graph": r["graph"], "seed": r["seed"], "status": r["status"],
               "feature": r.get("feature"), "dim": r.get("dim"), "cutoff": r.get("cutoff"),
               "maxrss_mb": r.get("maxrss_mb"), "host": r.get("host")}
        for view in VIEWS:
            m = (r.get("metrics") or {}).get(view) or {}
            for k in METRICS:
                row[f"{k}_{view}"] = m.get(k)
            row[f"n_removed_{view}"] = m.get("n_removed")
            row[f"n_scored_{view}"] = m.get("n_scored")
            if view == "inherited":
                row["n_inherited"] = m.get("n_inherited")
                row["n_unresolved"] = m.get("n_unresolved")
        for k, v in (r.get("stages") or {}).items():
            row[f"t_{k}"] = v
        if r.get("feature_info"):
            row["feature_read_s"] = r["feature_info"].get("read_s")
            row["feature_rebuild_s"] = r["feature_info"].get("rebuild_s")
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", default=None, help="embeddings root (embed records are summarised too)")
    ap.add_argument("--view", choices=list(VIEWS), default="orig",
                    help="view used for the headline table and tests (orig = Euler's *_orig protocol)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load_runs(a.runs)
    if df.empty:
        raise SystemExit(f"no run.json under {a.runs}")
    df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    ok = df[df.status == "ok"].copy()
    print(f"{len(df)} run records, {len(ok)} ok, {len(df) - len(ok)} not ok")

    num = [c for c in ok.columns if c not in ("config", "graph", "feature", "host", "status") and
           pd.api.types.is_numeric_dtype(ok[c])]
    g = ok.groupby("config")
    cfg = g[num].agg(["mean", "std"])
    cfg.columns = [f"{c}_{s}" for c, s in cfg.columns]
    cfg.insert(0, "n_runs", g.size())
    cfg.reset_index().to_csv(os.path.join(a.out, "configs.csv"), index=False)

    timing_cols = [c for c in num if c.startswith("t_") or c.startswith("feature_")]
    ok.groupby("config")[timing_cols].mean().reset_index().to_csv(os.path.join(a.out, "timing.csv"), index=False)

    sig = []
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:  # pragma: no cover
        mannwhitneyu = None
    if mannwhitneyu is not None:
        for m in ("auc", "ap", "f1", "fpr", "tpr"):
            col = f"{m}_{a.view}"
            for ref in REFERENCES:
                rv = ok.loc[ok.config == ref, col].dropna()
                if len(rv) < 2:
                    continue
                rows = []
                for c in sorted(ok.config.unique()):
                    if c == ref:
                        continue
                    v = ok.loc[ok.config == c, col].dropna()
                    if len(v) < 2:
                        continue
                    p = mannwhitneyu(v, rv, alternative="two-sided").pvalue
                    rows.append({"metric": col, "reference": ref, "config": c, "n": len(v),
                                 "mean": v.mean(), "mean_ref": rv.mean(), "delta": v.mean() - rv.mean(),
                                 "p": p})
                if rows:
                    for r, pa in zip(rows, holm([r["p"] for r in rows])):
                        r["p_holm"] = pa
                    sig.extend(rows)
    pd.DataFrame(sig).to_csv(os.path.join(a.out, "significance.csv"), index=False)

    if a.embed:
        emb = []
        for p in sorted(glob.glob(os.path.join(a.embed, "*", "meta.json"))):
            with open(p) as f:
                emb.append(json.load(f))
        pd.DataFrame(emb).drop(columns=["snapshot_ids"], errors="ignore").to_csv(
            os.path.join(a.out, "embeddings.csv"), index=False)

    head = ok[["config", f"auc_{a.view}", f"ap_{a.view}", f"f1_{a.view}", f"fpr_{a.view}", f"tpr_{a.view}"]]
    print(head.groupby("config").agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
