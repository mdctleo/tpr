#!/usr/bin/env python3
"""
pikachu_compare.py
==================
Flow-by-flow comparison of two detect runs of the same configuration and seed, typically the CPU run
(anomaly_detection.py, pikachu_exp/runs) and the GPU run (anomaly_detection_gpu.py, pikachu_exp/runs_gpu).
Reads run.json and scores.npz of both run directories and reports

  score      max and mean |score_gpu - score_cpu| over the flows both runs scored (scores.npz stores
             float32, so one ulp near 1 is about 6e-8; the default tolerance 2e-7 allows three)
  pred       number of flows whose predicted label differs (pred is computed in float64 before storage)
  metrics    difference of every metric of the orig, reduced and pikachu_reported blocks, and of the cutoff
  resources  stage times, maxrss and, for the GPU run, device and peak GPU allocation (reported, not judged)

Exit status 0 when every threshold holds, 1 otherwise, 2 when the runs are not comparable (different
config, seed, graph, flows or labels).

    python pikachu_compare.py --cpu RUNS/tdf_b100_d100/seed00 --gpu RUNS_GPU/tdf_b100_d100/seed00 [--out compare.json]
"""
import argparse
import json
import os
import sys

import numpy as np

SCORE_KEYS = ("auc", "ap", "tpr", "fpr", "precision", "f1", "accuracy")
COUNT_KEYS = ("tp", "fp", "tn", "fn", "n_flows", "n_attack", "n_scored", "n_removed")


def load_run(path):
    with open(os.path.join(path, "run.json")) as f:
        rec = json.load(f)
    arrays = dict(np.load(os.path.join(path, "scores.npz")))
    return rec, arrays


def compare(cpu_dir, gpu_dir, tol_score, max_flips, tol_metric):
    a_rec, a = load_run(cpu_dir)
    b_rec, b = load_run(gpu_dir)
    out = {"cpu": os.path.abspath(cpu_dir), "gpu": os.path.abspath(gpu_dir),
           "thresholds": {"tol_score": tol_score, "max_flips": max_flips, "tol_metric": tol_metric}}
    problems = []

    for key in ("config", "seed", "graph", "feature", "mode", "dim"):
        if a_rec.get(key) != b_rec.get(key):
            return out, ["runs differ in %s: %r vs %r" % (key, a_rec.get(key), b_rec.get(key))], 2
    if a_rec.get("status") != "ok" or b_rec.get("status") != "ok":
        return out, ["both runs must have status ok (cpu %s, gpu %s)" % (a_rec.get("status"), b_rec.get("status"))], 2
    if a["orig_index"].shape != b["orig_index"].shape or not np.array_equal(a["orig_index"], b["orig_index"]):
        return out, ["orig_index differs: the runs scored different flow sets"], 2
    if not np.array_equal(a["label"], b["label"]):
        return out, ["labels differ"], 2
    if not np.array_equal(a["scored"], b["scored"]):
        return out, ["scored masks differ (%d flows)" % int((a["scored"] != b["scored"]).sum())], 2

    both = a["scored"]
    d = np.abs(a["score"][both].astype(np.float64) - b["score"][both].astype(np.float64))
    flips = int((a["pred"] != b["pred"]).sum())
    out["flows"] = {"total": int(len(a["orig_index"])), "scored": int(both.sum())}
    out["score"] = {"max_abs_diff": float(d.max()) if d.size else 0.0,
                    "mean_abs_diff": float(d.mean()) if d.size else 0.0,
                    "n_diff_gt_tol": int((d > tol_score).sum())}
    out["pred"] = {"flips": flips, "cpu_flagged": int(a["pred"].sum()), "gpu_flagged": int(b["pred"].sum())}
    if out["score"]["max_abs_diff"] > tol_score:
        problems.append("max |score diff| %.3e > %.1e" % (out["score"]["max_abs_diff"], tol_score))
    if flips > max_flips:
        problems.append("%d prediction flips > %d" % (flips, max_flips))

    out["cutoff"] = {"cpu": a_rec.get("cutoff"), "gpu": b_rec.get("cutoff"),
                     "diff": abs(float(a_rec.get("cutoff", 0)) - float(b_rec.get("cutoff", 0)))}
    out["metrics"] = {}
    for block in ("pikachu_reported", "reduced", "orig"):
        ma = a_rec.get("metrics", {}).get(block, {})
        mb = b_rec.get("metrics", {}).get(block, {})
        diffs = {}
        for k in sorted(set(ma) | set(mb)):
            va, vb = ma.get(k), mb.get(k)
            if va is None or vb is None:
                diffs[k] = {"cpu": va, "gpu": vb}
                problems.append("%s.%s present in only one run" % (block, k))
                continue
            diffs[k] = {"cpu": va, "gpu": vb, "diff": vb - va}
            if k in SCORE_KEYS and abs(vb - va) > tol_metric:
                problems.append("%s.%s differs by %.3e > %.1e" % (block, k, vb - va, tol_metric))
            if k in COUNT_KEYS and vb != va and abs(vb - va) > max_flips:
                problems.append("%s.%s differs by %d > %d" % (block, k, vb - va, max_flips))
        out["metrics"][block] = diffs

    out["resources"] = {
        "cpu": {"stages": a_rec.get("stages"), "maxrss_mb": a_rec.get("maxrss_mb"),
                "workers": a_rec.get("pikachu_workers"), "host": a_rec.get("host")},
        "gpu": {"stages": b_rec.get("stages"), "maxrss_mb": b_rec.get("maxrss_mb"),
                "device": b_rec.get("gpu"), "host": b_rec.get("host")},
    }
    out["ok"] = not problems
    out["problems"] = problems
    return out, problems, (0 if not problems else 1)


def report(out, problems, rc):
    print("compare %s  vs  %s" % (out["cpu"], out["gpu"]))
    if rc == 2:
        print("  NOT COMPARABLE: " + "; ".join(problems))
        return
    print("  flows: %d total, %d scored" % (out["flows"]["total"], out["flows"]["scored"]))
    print("  score: max |diff| %.3e, mean %.3e, %d flows above tolerance"
          % (out["score"]["max_abs_diff"], out["score"]["mean_abs_diff"], out["score"]["n_diff_gt_tol"]))
    print("  pred:  %d flips (flagged cpu %d, gpu %d)" % (out["pred"]["flips"], out["pred"]["cpu_flagged"],
                                                          out["pred"]["gpu_flagged"]))
    print("  cutoff: cpu %r gpu %r" % (out["cutoff"]["cpu"], out["cutoff"]["gpu"]))
    for block, diffs in out["metrics"].items():
        parts = []
        for k in ("auc", "ap", "tp", "fp", "fn", "tn"):
            if k in diffs and "diff" in diffs[k]:
                parts.append("%s %+.3g" % (k, diffs[k]["diff"]))
        print("  %-17s %s" % (block + ":", ", ".join(parts)))
    r = out["resources"]
    sa, sb = r["cpu"]["stages"] or {}, r["gpu"]["stages"] or {}
    print("  time:  cpu total %.0fs (train %.0fs, score %.0fs), gpu total %.0fs (train %.0fs, score %.0fs)"
          % (sa.get("total_s", 0), sa.get("weights_train_s", 0), sa.get("scoring_s", 0),
             sb.get("total_s", 0), sb.get("weights_train_s", 0), sb.get("scoring_s", 0)))
    print("  memory: cpu maxrss %s MB, gpu maxrss %s MB, gpu device %s"
          % (r["cpu"]["maxrss_mb"], r["gpu"]["maxrss_mb"], r["gpu"]["device"]))
    print("  RESULT: %s" % ("ok" if rc == 0 else "FAIL: " + "; ".join(problems)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", required=True, help="run directory of the reference (CPU) run")
    ap.add_argument("--gpu", required=True, help="run directory of the run under test (GPU)")
    ap.add_argument("--tol_score", type=float, default=2e-7)
    ap.add_argument("--max_flips", type=int, default=10)
    ap.add_argument("--tol_metric", type=float, default=1e-6)
    ap.add_argument("--out", default=None, help="write the comparison as JSON to this path")
    a = ap.parse_args()
    out, problems, rc = compare(a.cpu, a.gpu, a.tol_score, a.max_flips, a.tol_metric)
    report(out, problems, rc)
    if a.out:
        out["exit"] = rc
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2, default=str)
    sys.exit(rc)


if __name__ == "__main__":
    main()
