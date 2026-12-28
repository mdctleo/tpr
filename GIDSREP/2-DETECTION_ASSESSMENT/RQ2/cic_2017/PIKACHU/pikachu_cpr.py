#!/usr/bin/env python3
"""
pikachu_cpr.py
==============
The reduced flow log that PIKACHU's CPR runs use, built from cic_20.csv (no TensorFlow).

cpr  : FAuST causality-preserving reduction (Inam et al., ACSAC'22, Algorithm 3), applied to the flow
       log exactly as EULER's reduce_euler_faust.py does: batches of 100,000 events with state reset,
       log order, first flow of a run kept. The rule is reduction/faust_filters.py cpr_flows() of this
       repository (the same module that reduces the KAIROS provenance graphs), verified to give the
       same keep mask as EULER's cpr_batch on cic_20.csv (1,055,400 of 2,830,742 flows kept).
       Durations, bytes and packets are not used by CPR.

The output is a CSV file with the same header as cic_20.csv, and the first (unnamed) column still
holds the ORIGINAL row index. That index is what the scoring uses to match reduced flows with the
original test flows (pikachu_scoring.py: in the orig view a removed flow is not flagged, in the inherited
view it takes the score of the kept flow CPR merged it into).

red  : the global first-occurrence dedup (generate_reduced_csv.py) is kept as a function for reference
       but is no longer written: it is a reduction without a feature and not the paper's Base+Red.

    python pikachu_cpr.py --csv cic_20.csv --out_dir inputs/   # writes cic_20_cpr.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))  # tpr repository root
sys.path.insert(0, REPO)

BATCH = 100_000  # events per CPR batch (Euler default; state reset between batches)


def load_full(csv):
    df = pd.read_csv(csv, index_col=0)  # first column = original row index
    df.index.name = None
    return df


def red_global(df):
    """Earliest flow per (src, dst) over the whole log (stable on timestamp), original order kept."""
    order = np.argsort(df["timestamp"].values, kind="mergesort")
    srt = df.iloc[order]
    keep_idx = srt.drop_duplicates(subset=["src_computer", "dst_computer"], keep="first").index
    out = df.loc[np.sort(keep_idx.values)]
    return out


def cpr(df, batch=BATCH):
    """FAuST CPR over the rows of df (must be in time order). Returns (kept row positions, stats)."""
    from reduction.faust_filters import cpr_flows
    ts = df["timestamp"].values.astype(np.int64)
    if np.any(np.diff(ts) < 0):
        raise SystemExit("cic_20.csv is not in time order; CPR needs the log order")
    ips = pd.unique(np.concatenate([df["src_computer"].values.astype(str),
                                    df["dst_computer"].values.astype(str)]))
    nid = {ip: i for i, ip in enumerate(ips)}
    src = np.fromiter((nid[x] for x in df["src_computer"].values.astype(str)), dtype=np.int64, count=len(df))
    dst = np.fromiter((nid[x] for x in df["dst_computer"].values.astype(str)), dtype=np.int64, count=len(df))
    n = len(df)
    keep = np.ones(n, dtype=bool)
    batches = []
    t0 = time.time()
    for b0 in range(0, n, batch):
        b1 = min(b0 + batch, n)
        k, st = cpr_flows(src[b0:b1], dst[b0:b1])
        keep[b0:b1] = k
        st.update(first_row=b0)
        batches.append(st)
    return np.flatnonzero(keep), {"events": n, "kept": int(keep.sum()), "removed": int((~keep).sum()),
                                  "batches": len(batches), "batch_events": batch, "retain": "first",
                                  "order": "seq", "rule": "reduction/faust_filters.py cpr_flows",
                                  "seconds": round(time.time() - t0, 2)}


def split_counts(df, kept_index, trainwin):
    ids = pd.unique(df["snapshot"].values)
    train_ids = set(ids[:trainwin].tolist())
    in_train = df["snapshot"].isin(train_ids).values
    kept_mask = np.zeros(len(df), dtype=bool)
    kept_mask[kept_index] = True
    return {
        "train_in": int(in_train.sum()), "train_kept": int((kept_mask & in_train).sum()),
        "test_in": int((~in_train).sum()), "test_kept": int((kept_mask & ~in_train).sum()),
        "attack_in": int(df["label"].sum()), "attack_kept": int(df["label"].values[kept_mask].sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="original cic_20.csv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--trainwin", type=int, default=25)
    ap.add_argument("--which", nargs="+", choices=["red", "cpr"], default=["cpr"],
                    help="cpr (default); red only on request, see the module docstring")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = load_full(a.csv)
    summary = {"source": os.path.abspath(a.csv), "rows": int(len(df))}

    if "red" in a.which:
        out = red_global(df)
        path = os.path.join(a.out_dir, "cic_20_red.csv")
        out.to_csv(path)
        kept_pos = np.flatnonzero(np.isin(df.index.values, out.index.values))
        summary["red"] = {"kept": int(len(out)), "removed": int(len(df) - len(out)),
                          "pairs": int(out.groupby(["src_computer", "dst_computer"]).ngroups),
                          **split_counts(df, kept_pos, a.trainwin),
                          "file": path}
        print(f"red: kept {len(out):,} of {len(df):,} rows -> {path}")

    if "cpr" in a.which:
        kept_pos, st = cpr(df)
        out = df.iloc[kept_pos]
        path = os.path.join(a.out_dir, "cic_20_cpr.csv")
        out.to_csv(path)
        summary["cpr"] = {**st, **split_counts(df, kept_pos, a.trainwin), "file": path,
                          "pct_removed": round(100.0 * st["removed"] / len(df), 3)}
        print(f"cpr: kept {st['kept']:,} of {len(df):,} rows ({summary['cpr']['pct_removed']}% removed) "
              f"in {st['seconds']} s -> {path}")

    with open(os.path.join(a.out_dir, "reduction_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
