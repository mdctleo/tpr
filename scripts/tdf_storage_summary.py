#!/usr/bin/env python3
"""
tdf_storage_summary.py
======================
One CSV per dataset joining the reduction size baselines (each technique's reduction_summary.json,
"total" block, written by scripts/reduce_graphs_faust.py) with the TDF storage fitted on top of the
technique (compute_tdf_pids.py stats and components file, written by jobs/reduction/02_tdf.sh).

TDF storage is what is stored per surviving edge: 3 numbers per retained component (w, mu, sigma)
plus 2 range numbers (delta_min, delta_max); bytes at float64 (as stored) and at float32.

    python scripts/tdf_storage_summary.py THEIA_E3 [--red_root red_exp] [--out CSV] [--techniques ...]

Input : <red_root>/<DATASET>/<technique>/construction/<DATASET>/construction/<hash>/reduction_summary.json
        <red_root>/<DATASET>/tdf/<technique>/<DATASET>_tdf_stats.json and <DATASET>_kde_vectors.pt
Output: <red_root>/<DATASET>/tdf/storage_summary.csv (default --out), one row per technique in the
        order of jobs/reduction/common.sh, columns
          technique, edges_before, edges_after, edges_removed_pct, nodes_before, nodes_after,
          bytes_before, bytes_after, bytes_removed_pct,
          tdf_edges            surviving edges with a TDF (>= 10 events on the unfused graph)
          tdf_components       retained components over those edges
          tdf_numbers          3 * components + 2 * edges
          tdf_bytes_f64        tdf_numbers * 8 (as stored)
          tdf_bytes_f32        tdf_numbers * 4
          tdf_overhead_pct_f64 100 * tdf_bytes_f64 / bytes_after
          tdf_edge_equiv       tdf_numbers / 4 (one raw edge = src, dst, type, time)
          tdf_bytes_f64_retain95, tdf_bytes_f64_retain90
                               the stored 99% components re-truncated to 95% / 90% of the weight
                               (tdf.truncate_components on the stored, renormalised weights; within
                               one component per edge of a fit run with --retain 0.95 / 0.90)
          tdf_fit_seconds      wall seconds of the fit (n_jobs workers)
        A technique whose TDF stats file is missing gets empty TDF columns. A technique whose
        reduction_summary.json is missing gets empty reduction columns. Both are reported on stderr.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from pidsmaker.utils import tdf  # noqa: E402

TECHNIQUES = ["cpr", "nodemerge", "pcar", "logapprox", "winnower", "dpr_fd", "dpr_sd", "fused"]  # common.sh order
RED_COLS = ["edges_before", "edges_after", "edges_removed_pct", "nodes_before", "nodes_after",
            "bytes_before", "bytes_after", "bytes_removed_pct"]
TDF_COLS = ["tdf_edges", "tdf_components", "tdf_numbers", "tdf_bytes_f64", "tdf_bytes_f32",
            "tdf_overhead_pct_f64", "tdf_edge_equiv", "tdf_bytes_f64_retain95", "tdf_bytes_f64_retain90",
            "tdf_fit_seconds"]
COLUMNS = ["technique"] + RED_COLS + TDF_COLS


def reduction_total(red_root, dataset, technique):
    """The 'total' block of the technique's reduction_summary.json as the RED_COLS, or None."""
    hits = glob.glob(os.path.join(red_root, dataset, technique, "construction", dataset, "construction",
                                  "*", "reduction_summary.json"))
    if len(hits) != 1:
        return None
    with open(hits[0]) as f:
        t = json.load(f)["total"]
    return {
        "edges_before": int(t["edges_in"]),
        "edges_after": int(t["edges_kept"]),
        "edges_removed_pct": round(float(t["reduction_pct"]), 4),
        "nodes_before": int(t["nodes_before"]),
        "nodes_after": int(t["nodes_after"]),
        "bytes_before": int(t["bytes_in"]),
        "bytes_after": int(t["bytes_out"]),
        "bytes_removed_pct": round(float(t["bytes_reduction_pct"]), 4),
    }


def retained_numbers(tdf_dict, retain):
    """Numbers stored (3 per component + 2 per edge) after re-truncating every edge's stored
    components to `retain` of their (renormalised) weight."""
    total = 0
    for comps, _ in tdf_dict.values():
        c = np.asarray(comps, dtype=np.float64).reshape(-1, 3)
        w, _, _ = tdf.truncate_components(c[:, 0], c[:, 1], c[:, 2], retain=retain)
        total += 3 * len(w) + 2
    return int(total)


def tdf_storage(red_root, dataset, technique, bytes_after=None):
    """The TDF_COLS for one technique from its stats JSON and components file, or None."""
    d = os.path.join(red_root, dataset, "tdf", technique)
    stats_path = os.path.join(d, f"{dataset}_tdf_stats.json")
    if not os.path.isfile(stats_path):
        return None
    with open(stats_path) as f:
        st = json.load(f)
    s = st["storage"]
    numbers = int(s["numbers_total"])
    raw = tdf.load_feature_file(tdf.feature_file_path(d, dataset))
    td = raw["tdf_dict"]
    return {
        "tdf_edges": int(s["n_edges"]),
        "tdf_components": int(s["components_total"]),
        "tdf_numbers": numbers,
        "tdf_bytes_f64": numbers * 8,
        "tdf_bytes_f32": numbers * 4,
        "tdf_overhead_pct_f64": (round(100.0 * numbers * 8 / bytes_after, 4) if bytes_after else ""),
        "tdf_edge_equiv": round(numbers / 4.0, 1),
        "tdf_bytes_f64_retain95": retained_numbers(td, 0.95) * 8,
        "tdf_bytes_f64_retain90": retained_numbers(td, 0.90) * 8,
        "tdf_fit_seconds": round(float(st.get("fit_seconds", 0.0)), 1),
    }


def build_rows(red_root, dataset, techniques):
    rows = []
    for tech in techniques:
        row = {c: "" for c in COLUMNS}
        row["technique"] = tech
        red = reduction_total(red_root, dataset, tech)
        if red is None:
            print(f"[{tech}] no reduction_summary.json under {os.path.join(red_root, dataset, tech)}", file=sys.stderr)
        else:
            row.update(red)
        st = tdf_storage(red_root, dataset, tech, bytes_after=(red or {}).get("bytes_after"))
        if st is None:
            print(f"[{tech}] no {dataset}_tdf_stats.json under {os.path.join(red_root, dataset, 'tdf', tech)}",
                  file=sys.stderr)
        else:
            row.update(st)
        rows.append(row)
    return rows


def write_csv(rows, path):
    """Write the CSV through a temporary file and rename it, so concurrent writers (the array tasks
    of jobs/reduction/02_tdf.sh each refresh the CSV when they finish) never leave a partial file."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="e.g. THEIA_E3")
    ap.add_argument("--red_root", default="red_exp", help="root holding <DATASET>/<technique> and <DATASET>/tdf")
    ap.add_argument("--out", default=None, help="CSV path (default <red_root>/<DATASET>/tdf/storage_summary.csv)")
    ap.add_argument("--techniques", nargs="+", default=TECHNIQUES)
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.red_root, a.dataset, "tdf", "storage_summary.csv")
    rows = build_rows(a.red_root, a.dataset, a.techniques)
    write_csv(rows, out)
    print(f"{len(rows)} rows -> {out}")
    for r in rows:
        print(f"  {r['technique']:<10} edges_after {r['edges_after']!s:>12} bytes_after {r['bytes_after']!s:>14} "
              f"tdf_bytes_f64 {r['tdf_bytes_f64']!s:>12} overhead% {r['tdf_overhead_pct_f64']!s}")


if __name__ == "__main__":
    main()
