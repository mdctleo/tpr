#!/usr/bin/env python3
"""
pikachu_rescore.py
==================
Add the inherited view (pikachu_scoring.inherited_view) to finished runs that predate it, from the per-flow
arrays each run stored (scores.npz: orig_index, label, score, scored, pred) and the original log (cic_20.csv,
for the directed pair of every flow). Detection outputs are not touched: run.json gains metrics.inherited
and scores.npz gains score_inh, pred_inh, resolved. Runs that already have the view, or whose status is
not ok, are skipped, so the script is idempotent and can precede every summary. No TensorFlow.

    python pikachu_rescore.py --runs RUNS --csv INPUTS/cic_20.csv [--force] [--shard I/N]

--force recomputes runs that already have the view (the 2027-01-01 repair: the view had re-thresholded the
float32 scores, see pikachu_scoring.py). --shard I/N handles every N-th run directory starting at I, so an
array job of N tasks covers the grid once; the summary is then run separately.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pikachu_scoring import inherited_or_orig, inherited_view, pair_ids  # noqa: E402


def rescore_run(run_dir, pairs, force=False):
    """Returns 'skip', 'done' or 'failed:<reason>'."""
    rj = os.path.join(run_dir, "run.json")
    npz = os.path.join(run_dir, "scores.npz")
    if not (os.path.exists(rj) and os.path.exists(npz)):
        return "failed:missing run.json or scores.npz"
    with open(rj) as f:
        rec = json.load(f)
    if rec.get("status") != "ok":
        return "skip"
    if "inherited" in (rec.get("metrics") or {}) and not force:
        return "skip"
    z = dict(np.load(npz))
    for k in ("orig_index", "label", "score", "scored", "pred"):
        if k not in z:
            return f"failed:scores.npz lacks {k}"
    m, arr = inherited_view(pairs, z["orig_index"], z["scored"], z["score"], z["label"], z["pred"])
    m = inherited_or_orig((rec.get("metrics") or {}).get("orig"), m)
    z.update(arr)
    tmp = npz + ".tmp.npz"
    np.savez_compressed(tmp, **z)
    os.replace(tmp, npz)
    rec.setdefault("metrics", {})["inherited"] = m
    rec["rescored"] = {"view": "inherited", "when": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "pikachu_rescore.py"}
    tmp = rj + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2, default=str)
    os.replace(tmp, rj)
    return "done"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="runs root: <config>/seed<NN>/run.json")
    ap.add_argument("--csv", required=True, help="original flow log (cic_20.csv)")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have the view")
    ap.add_argument("--shard", default="0/1", help="I/N: handle every N-th run directory starting at I (default all)")
    a = ap.parse_args()
    shard, n_shards = (int(x) for x in a.shard.split("/"))
    if not 0 <= shard < n_shards:
        ap.error(f"--shard {a.shard}: need 0 <= I < N")
    t0 = time.time()
    pairs = pair_ids(a.csv)
    print(f"{len(pairs):,} flows, {int(pairs.max()) + 1:,} directed pairs in {a.csv} ({time.time() - t0:.1f}s)")
    counts = {"done": 0, "skip": 0, "failed": 0}
    run_dirs = [d for d in sorted(glob.glob(os.path.join(a.runs, "*", "seed*"))) if os.path.isdir(d)]
    if n_shards > 1:
        print(f"shard {shard}/{n_shards}: {len(run_dirs[shard::n_shards])} of {len(run_dirs)} run directories")
    for run_dir in run_dirs[shard::n_shards]:
        st = rescore_run(run_dir, pairs, a.force)
        key = st.split(":")[0]
        counts[key] += 1
        if key != "skip":
            print(f"[{key}] {os.path.relpath(run_dir, a.runs)}" + (f" ({st.split(':', 1)[1]})" if ":" in st else ""))
    print(f"rescored {counts['done']}, skipped {counts['skip']}, failed {counts['failed']} ({time.time() - t0:.0f}s)")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
