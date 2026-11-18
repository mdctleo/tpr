#!/usr/bin/env python3
"""
Direct temporal features for the PIDSMaker KDE pipeline (no DPGMM / KDE).

Drop-in replacement for the *vector computation* step of kde_computation.py.
Everything else in the pipeline (reduce_graphs_kde.py, RKHSVectorLoader,
PrecomputedKDETimeEncoder, kde_patch) is reused unchanged: this script writes the
same file, {output_dir}/{DATASET}_kde_vectors.pt, with the same schema
    {'edge_vectors': {(src, dst, edge_type): Tensor(dim)}, 'metadata': {...}}

Per edge (src, dst, edge_type) with >= min_occurrences timestamps in train+val:
    gaps = |diff(sort(t))|              (same as kde_computation --use_timestamp_diffs)

--range per_edge (default, the original recipe)
    scaled = gaps / max(gaps) in [0, 1]          (per-edge MaxAbs scaling)
    hist      : np.histogram(scaled, bins=B, range=(0,1)), --norm (default l1)
    quantiles : np.quantile(scaled, probs)

--range shared (EULER's recipe, GIDSREP/.../EULER/compute_temporal_features_euler.py)
    one range for all edges: lo = min, hi = --upper_pct (95) percentile of the pooled gaps
    of the eligible edges
    hist      : B equal-width bins on [lo, hi], gaps above hi clipped into the last bin,
                normalised per edge (--norm l2 as in EULER, or l1)
    quantiles : np.quantile(gaps, probs) mapped by (q - lo) / (hi - lo), clipped to [0, 1]
    No presence flag (EULER appends one because its loader gives missing edges a zero
    vector; PIDSMaker's loader masks missing edges, so a zero vector is never ambiguous).

--mode red (baseline reduction, BASE+RED): (first ts, last ts, count) for EVERY edge seen in
    train+val (no min_occurrences filter), scaled to [0, 1] as in EULER:
    (first - T0) / (T1 - T0), (last - T0) / (T1 - T0), log1p(count) / log1p(max count),
    with T0, T1 the first and last train+val timestamp. Raw values kept in metadata['raw'].

Quantile levels: --uniform N  -> i/(N+1), i=1..N;  or --probs p1 p2 ...

Usage (from the PIDSMaker root, env `pids`):
    python compute_temporal_features.py kairos_kde_diff CLEARSCOPE_E3 --mode hist --bins 100 \
        --range shared --norm l2 --artifacts_dir artifacts_clearscope_temporal --output_dir <dir>
    python compute_temporal_features.py kairos_kde_diff CLEARSCOPE_E3 --mode quantiles --uniform 100 \
        --range shared --artifacts_dir artifacts_clearscope_temporal --output_dir <dir>
    python compute_temporal_features.py kairos_kde_diff CLEARSCOPE_E3 --mode red \
        --artifacts_dir artifacts_clearscope_temporal --output_dir <dir>
"""

import argparse
import logging
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kde_computation import (  # noqa: E402  (reuse, do not duplicate)
    SimpleConfig,
    extract_edge_timestamps,
    filter_merged_edges,
    load_config,
    save_results,
)

logger = logging.getLogger("temporal_features")


def scaled_gaps(arr: np.ndarray) -> np.ndarray:
    """Per-edge MaxAbs scaling to [0, 1] (same as scale_merged_edges)."""
    m = float(np.abs(arr).max())
    if m < 1e-15:
        m = 1.0
    return arr / m


def _normalise(h: np.ndarray, norm: str) -> np.ndarray:
    h = h.astype(np.float64)
    n = np.linalg.norm(h) if norm == "l2" else h.sum()
    return (h / n if n > 0 else h).astype(np.float32)


def hist_vector(g: np.ndarray, bins: int, norm: str = "l1") -> np.ndarray:
    """Per-edge recipe: histogram of max-scaled gaps on [0, 1]."""
    h, _ = np.histogram(g, bins=bins, range=(0.0, 1.0))
    return _normalise(h, norm)


def quantile_vector(g: np.ndarray, probs: np.ndarray) -> np.ndarray:
    return np.quantile(g, probs).astype(np.float32)


def hist_vector_shared(g: np.ndarray, bin_edges: np.ndarray, norm: str) -> np.ndarray:
    """EULER recipe: histogram of raw gaps on the shared range, overflow into the last bin."""
    g = np.clip(g, bin_edges[0], bin_edges[-1])
    h, _ = np.histogram(g, bins=bin_edges)
    return _normalise(h, norm)


def quantile_vector_shared(g: np.ndarray, probs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    q = (np.quantile(g, probs) - lo) / (hi - lo)
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="config name used only for dataset/feature settings (e.g. kairos_kde_diff)")
    ap.add_argument("dataset", help="e.g. CLEARSCOPE_E3")
    ap.add_argument("--mode", choices=["hist", "quantiles", "red"], required=True)
    ap.add_argument("--bins", type=int, default=20, help="histogram bins (hist mode)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--uniform", type=int, help="N interior quantile levels i/(N+1)")
    g.add_argument("--probs", type=float, nargs="+", help="explicit quantile levels in (0,1)")
    ap.add_argument("--range", dest="range_mode", choices=["per_edge", "shared"], default="per_edge",
                    help="per_edge: gaps / max(gaps) (original); shared: EULER's [min, P<upper_pct>] of pooled gaps")
    ap.add_argument("--upper_pct", type=float, default=95.0, help="[shared] upper percentile of pooled gaps")
    ap.add_argument("--norm", choices=["l1", "l2"], default="l1", help="[hist] per-edge normalisation")
    ap.add_argument("--min_occurrences", type=int, default=10)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--artifacts_dir", default="artifacts")
    ap.add_argument("--feat_hash", default=None)
    ap.add_argument("--n_workers", type=int, default=8)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    cfg = SimpleConfig(load_config(args.model), args.dataset)

    edge_ts = extract_edge_timestamps(
        cfg, args.dataset, feat_hash=args.feat_hash, n_workers=args.n_workers,
        artifacts_dir=os.path.abspath(args.artifacts_dir),
    )

    # ---------------------------------------------------------------- RED (BASE+RED)
    if args.mode == "red":
        t_build = time.time()
        raw = {}
        t0, t1 = float("inf"), float("-inf")
        for k, ts in edge_ts.items():
            arr = np.asarray(ts, dtype=np.float64)
            f_, l_ = float(arr.min()), float(arr.max())
            raw[k] = (f_, l_, int(arr.size))
            t0, t1 = min(t0, f_), max(t1, l_)
        span = max(t1 - t0, 1.0)
        cmax = max(c for _, _, c in raw.values())
        vecs = {k: torch.tensor([(f_ - t0) / span, (l_ - t0) / span, np.log1p(c_) / np.log1p(cmax)],
                                dtype=torch.float32)
                for k, (f_, l_, c_) in raw.items()}
        build_seconds = time.time() - t_build
        counts = {k: c for k, (_, _, c) in raw.items()}
        save_results(vecs, counts, args.dataset,
                     {"min_occurrences": 1, "rkhs_dim": 3, "use_summary_stats": True}, args.output_dir)
        path = os.path.join(args.output_dir, f"{args.dataset}_kde_vectors.pt")
        blob = torch.load(path, map_location="cpu")
        blob["metadata"].update({
            "feature_mode": "red",
            "fields": ["(first - T0)/(T1 - T0)", "(last - T0)/(T1 - T0)", "log1p(count)/log1p(max count)"],
            "T0": t0, "T1": t1, "max_count": cmax,
            "raw": {f"{s},{d},{e}": v for (s, d, e), v in raw.items()},
            "build_seconds": build_seconds,
            "use_timestamp_diffs": False,
        })
        blob["metadata"]["min_occurrences"] = 1
        torch.save(blob, path)
        logger.info(f"RED: {len(vecs):,} edges (all train+val edges), T0={t0:.0f} T1={t1:.0f}, "
                    f"max count {cmax}, build {build_seconds:.2f}s -> {path}")
        return

    # ---------------------------------------------------------------- hist / quantiles
    if args.mode == "quantiles":
        if args.probs:
            probs = np.array(sorted(args.probs), dtype=np.float64)
        else:
            n = args.uniform or 6
            probs = np.arange(1, n + 1, dtype=np.float64) / (n + 1)
        assert probs.min() > 0 and probs.max() < 1, "quantile levels must be in (0,1)"
        dim = len(probs)
    else:
        probs = None
        dim = args.bins

    keys, arrays, counts = filter_merged_edges(edge_ts, args.min_occurrences, use_timestamp_diffs=True)
    del edge_ts
    logger.info(f"Eligible edges: {len(keys):,} / {len(counts):,}")

    t_build = time.time()
    lo = hi = None
    if args.range_mode == "shared":
        pooled = np.concatenate(arrays)
        lo = float(pooled.min())
        hi = float(np.percentile(pooled, args.upper_pct))
        if hi <= lo:
            hi = lo + 1.0
        del pooled
        bin_edges = np.linspace(lo, hi, args.bins + 1) if args.mode == "hist" else None
        logger.info(f"Shared range: lo={lo:.6g}, hi(P{args.upper_pct:g})={hi:.6g}")

    vecs = {}
    for k, a in zip(keys, arrays):
        if args.range_mode == "shared":
            v = (hist_vector_shared(a, bin_edges, args.norm) if args.mode == "hist"
                 else quantile_vector_shared(a, probs, lo, hi))
        else:
            sg = scaled_gaps(a)
            v = hist_vector(sg, args.bins, args.norm) if args.mode == "hist" else quantile_vector(sg, probs)
        vecs[k] = torch.from_numpy(v)
    build_seconds = time.time() - t_build

    kde_params = {"min_occurrences": args.min_occurrences, "rkhs_dim": dim, "use_timestamp_diffs": True}
    save_results(vecs, counts, args.dataset, kde_params, args.output_dir)

    # Annotate metadata (schema unchanged: extra keys are ignored by the loader)
    path = os.path.join(args.output_dir, f"{args.dataset}_kde_vectors.pt")
    blob = torch.load(path, map_location="cpu")
    blob["metadata"].update({
        "feature_mode": args.mode,
        "bins": args.bins if args.mode == "hist" else None,
        "norm": args.norm if args.mode == "hist" else None,
        "quantile_probs": probs.tolist() if probs is not None else None,
        "range_mode": args.range_mode,
        "lo": lo, "hi": hi, "upper_pct": args.upper_pct if args.range_mode == "shared" else None,
        "scaling": ("shared [min, P%g] of pooled gaps" % args.upper_pct if args.range_mode == "shared"
                    else "per-edge max of |diff(sort(t))|"),
        "use_timestamp_diffs": True,
        "build_seconds": build_seconds,
    })
    torch.save(blob, path)

    M = torch.stack(list(vecs.values()))
    logger.info(f"Saved {len(vecs):,} vectors dim={dim} ({args.mode}, {args.range_mode}) -> {path}")
    logger.info(f"value range [{M.min():.4f}, {M.max():.4f}]  mean={M.mean():.4f}  "
                f"frac_zero={(M == 0).float().mean():.3f}  build {build_seconds:.2f}s")


if __name__ == "__main__":
    main()
