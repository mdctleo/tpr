#!/usr/bin/env python3
"""
pikachu_features.py
===================
Per-edge feature files for PIKACHU on CIC-IDS 2017 (cic_20.csv), the counterpart of the EULER
feature scripts. No TensorFlow here: this runs on the CPU in the preparation job.

Edge key: (src_computer, dst_computer), i.e. the directed IP pair that PIKACHU's KDE lookup uses
(anomaly_detection._lookup_kde). Training events: the first --trainwin snapshot ids in order of
appearance, exactly as main.py takes graphs[:trainwin]. With trainwin=25 this is the Monday
period, the same as EULER's ts < 29136 (checked: max ts of snapshot < 25 is 29136).

Modes
  tdf        Timing Distribution Function (paper Sec. IV-B, VI-A), Euler's tdf.py: DPGMM with the
             DP prior 1/b, 99% retention, components stored, d-point vectors rebuilt at load time.
  hist       histogram of the inter-arrival gaps, EULER's shared range [min, P95 of pooled gaps],
             overflow in the last bin, l2-normalised (--norm l2).
  quantiles  N quantiles i/(N+1) of the gaps mapped to [0,1] on the same range, plus a presence
             flag (dimension N+1), as in EULER.
  red        (first, last, count) of every training edge, scaled as in EULER: first/tr_end,
             last/tr_end, log1p(count)/log1p(max count).

Eligibility (tdf, hist, quantiles): more than --min_ts (10) training events, as EULER.

--rows test fits on the other snapshots instead (every snapshot after the first --trainwin ids, the
period PIKACHU scores), with the same eligibility rule over those rows. This is the test-period
feature of the tdf_split_* configs: training rows keep the Monday fit, scored flows read this one.

--keep_keys_csv restricts the edges to those present in another CSV's training rows. This is the
Algorithm 1 (pre-reduction) TDF for the CPR family: the fit uses the UNREDUCED events of every edge
the reduction keeps (--csv = cic_20.csv, --keep_keys_csv = the CPR-reduced cic_20).

Output pickle
  tdf:          {'format': 'tdf_components_v1', 'tdf_dict': {(u,v): (comps, rng)}, 'counts': {...},
                 'max_components': b, 'metadata': {...}}
  hist/quant/red: {'kde_dict': {(u,v): float32 vector}, 'kde_dim': dim, 'metadata': {...}}
Keys are the IP strings (u, v), not the integer node ids.
"""
import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pikachu_tdf as tdf  # noqa: E402

warnings.filterwarnings("ignore")
TR_END_DEFAULT = 29136.0  # EULER's training cutoff; == end of cic_20 snapshot 24 (see module doc)
DEFAULT_PROBS_N = 100


def training_rows(df, trainwin):
    """Rows of the first `trainwin` snapshot ids in order of appearance (main.py's graphs[:trainwin])."""
    ids = pd.unique(df["snapshot"].values)
    train_ids = ids[:trainwin]
    return df[df["snapshot"].isin(train_ids)], train_ids


def test_rows(df, trainwin):
    """Rows of every snapshot after the first `trainwin` ids (main.py's graphs[trainwin:])."""
    ids = pd.unique(df["snapshot"].values)
    train_ids = ids[:trainwin]
    return df[~df["snapshot"].isin(train_ids)], ids[trainwin:]


def select_rows(df, trainwin, rows):
    """(rows, snapshot ids) of the fitting period: 'train' or 'test'."""
    return training_rows(df, trainwin) if rows == "train" else test_rows(df, trainwin)


def directed_timestamps(rows):
    """{(src, dst): sorted float64 timestamps} over the given rows."""
    out = {}
    for (s, d), g in rows.groupby(["src_computer", "dst_computer"], sort=False)["timestamp"]:
        out[(s, d)] = np.sort(g.values.astype(np.float64))
    return out


def gaps_of(ts_by_key, min_ts):
    """{key: gaps} for keys with more than min_ts timestamps."""
    return {k: np.diff(v) for k, v in ts_by_key.items() if len(v) > min_ts}


def fit_one(key, g, b, retain, downsample, seed, max_iter):
    comps, rng, _ = tdf.fit_tdf(g, max_components=b, retain=retain, downsample=downsample,
                                random_state=seed, max_iter=max_iter)
    return key, comps, rng


def build_tdf(gaps, b, n_jobs, retain, downsample, seed, max_iter):
    from joblib import Parallel, delayed
    order = sorted(gaps, key=lambda k: -len(gaps[k]))  # largest first
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, batch_size=1, prefer="processes")(
        delayed(fit_one)(k, gaps[k], b, retain, downsample, seed, max_iter) for k in order)
    fit_s = time.time() - t0
    tdf_dict = {k: (c, r) for k, c, r in res}
    counts = {k: int(len(gaps[k]) + 1) for k in gaps}  # timestamps = gaps + 1 (metadata)
    return tdf_dict, counts, fit_s


def shared_range(gaps, upper_pct):
    pooled = np.concatenate(list(gaps.values()))
    lo = float(pooled.min())
    hi = float(np.percentile(pooled, upper_pct))
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def hist_vec(g, edges, norm):
    g = np.clip(g, edges[0], edges[-1])
    h, _ = np.histogram(g, bins=edges)
    h = h.astype(np.float64)
    n = np.linalg.norm(h) if norm == "l2" else h.sum()
    return (h / n if n > 0 else h).astype(np.float32)


def quant_vec(g, probs, lo, hi):
    q = (np.quantile(g, probs) - lo) / (hi - lo)
    return np.append(np.clip(q, 0.0, 1.0), 1.0).astype(np.float32)  # presence flag, as EULER


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="flow CSV (cic_20.csv or a reduced version)")
    ap.add_argument("--mode", choices=["tdf", "hist", "quantiles", "red"], required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--trainwin", type=int, default=25)
    ap.add_argument("--tr_end", type=float, default=TR_END_DEFAULT)
    ap.add_argument("--min_ts", type=int, default=10)
    ap.add_argument("--keep_keys_csv", default=None, help="restrict edges to those in this CSV's rows of the same period")
    ap.add_argument("--rows", choices=["train", "test"], default="train",
                    help="fitting period: the first --trainwin snapshots (train) or every later snapshot (test)")
    ap.add_argument("--bound", type=int, default=100, help="[tdf] DPGMM upper bound b")
    ap.add_argument("--retain", type=float, default=tdf.DEFAULT_RETAIN)
    ap.add_argument("--downsample", type=int, default=tdf.DEFAULT_DOWNSAMPLE)
    ap.add_argument("--max_iter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bins", type=int, default=100, help="[hist] number of bins")
    ap.add_argument("--uniform", type=int, default=100, help="[quantiles] N levels i/(N+1)")
    ap.add_argument("--upper_pct", type=float, default=95.0)
    ap.add_argument("--norm", choices=["l1", "l2"], default="l2")
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = ap.parse_args()
    t_all = time.time()

    df = pd.read_csv(a.csv, usecols=["timestamp", "src_computer", "dst_computer", "snapshot"])
    rows, fit_ids = select_rows(df, a.trainwin, a.rows)
    ts_by_key = directed_timestamps(rows)
    if a.keep_keys_csv:
        kdf = pd.read_csv(a.keep_keys_csv, usecols=["timestamp", "src_computer", "dst_computer", "snapshot"])
        kept = set(directed_timestamps(select_rows(kdf, a.trainwin, a.rows)[0]).keys())
        ts_by_key = {k: v for k, v in ts_by_key.items() if k in kept}
    n_keys_all = len(ts_by_key)
    meta = {
        "csv": os.path.abspath(a.csv), "mode": a.mode, "trainwin": a.trainwin, "rows": a.rows,
        "fit_snapshot_ids": [int(x) for x in fit_ids], "fit_rows": int(len(rows)),
        "keep_keys_csv": os.path.abspath(a.keep_keys_csv) if a.keep_keys_csv else None,
        "min_ts": a.min_ts, "tr_end": a.tr_end, "n_keys_candidates": n_keys_all,
        "created": datetime.now().isoformat(timespec="seconds"), "source": "pikachu_features.py",
    }

    if a.mode == "red":
        counts = {}
        raw = {}
        for k, v in ts_by_key.items():
            raw[k] = (float(v[0]), float(v[-1]), int(len(v)))
        cmax = max(c for _, _, c in raw.values())
        vecs = {k: np.array([f / a.tr_end, l / a.tr_end, np.log1p(c) / np.log1p(cmax)], dtype=np.float32)
                for k, (f, l, c) in raw.items()}
        out = {"kde_dict": vecs, "kde_dim": 3,
               "metadata": dict(meta, fields=["first/tr_end", "last/tr_end", "log1p(count)/log1p(max)"],
                                max_count=cmax, n_keys=len(vecs))}
        with open(a.output, "wb") as f:
            import pickle
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"red: {len(vecs):,} edges -> {a.output} ({time.time() - t_all:.1f}s)")
        return

    gaps = gaps_of(ts_by_key, a.min_ts)
    if not gaps:
        raise SystemExit(f"no edge has enough {a.rows} events")

    if a.mode == "tdf":
        tdf_dict, counts, fit_s = build_tdf(gaps, a.bound, a.n_jobs, a.retain, a.downsample, a.seed, a.max_iter)
        out = {"format": tdf.FORMAT_TAG, "tdf_dict": tdf_dict, "counts": counts,
               "max_components": a.bound,
               "metadata": dict(meta, retain=a.retain, downsample=a.downsample, max_iter=a.max_iter,
                                seed=a.seed, kde_dim=tdf.DEFAULT_DIM, n_edges=len(tdf_dict),
                                fit_seconds=fit_s, n_jobs=a.n_jobs,
                                units="raw timestamp units (seconds, cic_20 timestamp)")}
        s = tdf.storage_summary(out)
        meta_print = f"tdf b={a.bound}: {len(tdf_dict):,} edges, {s['components_mean']:.2f} comps/edge, fit {fit_s:.1f}s"
    else:
        lo, hi = shared_range(gaps, a.upper_pct)
        vecs = {}
        if a.mode == "hist":
            edges = np.linspace(lo, hi, a.bins + 1)
            vecs = {k: hist_vec(g, edges, a.norm) for k, g in gaps.items()}
            dim = a.bins
            extra = {"bins": a.bins, "norm": a.norm, "grid": edges}
        else:
            probs = np.arange(1, a.uniform + 1, dtype=np.float64) / (a.uniform + 1)
            vecs = {k: quant_vec(g, probs, lo, hi) for k, g in gaps.items()}
            dim = a.uniform + 1
            extra = {"uniform": a.uniform, "probs": probs.tolist(), "presence_flag": True}
        out = {"kde_dict": vecs, "kde_dim": dim,
               "metadata": dict(meta, lo=lo, hi=hi, upper_pct=a.upper_pct, n_keys=len(vecs), **extra)}
        meta_print = f"{a.mode}: dim {dim}, {len(vecs):,} edges, range [{lo:.1f}, {hi:.1f}]"

    import pickle
    tmp = a.output + f".tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, a.output)
    print(f"{meta_print} -> {a.output} ({time.time() - t_all:.1f}s)")
    with open(a.output + ".json", "w") as f:
        json.dump({k: v for k, v in out["metadata"].items() if not isinstance(v, (list, np.ndarray))}, f, indent=2,
                  default=str)


def load_feature_dict(path, d=None):
    """{(u_ip, v_ip): float32 vector} for PIKACHU's KDE lookup, plus timing.

    TDF component files are rebuilt with Eq. 17-20 at dimension d; vector files are used as stored
    (d must equal their dimension)."""
    import pickle
    t0 = time.time()
    with open(path, "rb") as f:
        raw = pickle.load(f)
    read_s = time.time() - t0
    t1 = time.time()
    if isinstance(raw, dict) and raw.get("format") == tdf.FORMAT_TAG:
        dim = int(d or raw["metadata"].get("kde_dim", tdf.DEFAULT_DIM))
        kde = tdf.reconstruct_kde_dict(raw, dim)
        fmt = tdf.FORMAT_TAG
    else:
        kde = raw["kde_dict"]
        dim = int(raw["kde_dim"])
        if d is not None and int(d) != dim:
            raise ValueError(f"{path} stores dim {dim}, requested {d}")
        fmt = "vectors"
    rebuild_s = time.time() - t1
    return kde, {"format": fmt, "dim": dim, "n_edges": len(kde), "read_s": read_s, "rebuild_s": rebuild_s}


if __name__ == "__main__":
    main()
