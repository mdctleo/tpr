#!/usr/bin/env python3
"""
Apply a log-reduction technique (FAuST's CPR or LogGC, or NodeMerge, all in
reduction/faust_filters.py) to PIDSMaker's construction-stage window graphs and write the
reduced graphs to a sibling artifacts root.

Input  (read-only): <artifacts_dir>/construction/<DATASET>/construction/<hash>/
                    (most recently modified <hash>): nx/graph_<day>/<window> MultiDiGraphs,
                    indexid2msg/indexid2msg.pkl, done.txt
Output:             <output_dir>/construction/<DATASET>/construction/<same hash>/
                    nx/graph_<day>/<window>      reduced graphs, original file names
                    indexid2msg/split2nodes.pkl  recomputed from the reduced graphs
                    indexid2msg/indexid2msg.pkl  source dict filtered to the surviving nodes
                    done.txt                     so PIDSMaker treats construction as done
                    reduction_summary.json, removed_nodes_<split>.pt (and liveness.pt for loggc)
                    The input tree is never written to.

Reducing at the construction stage means transformation, featurization, feature inference,
batching, training and evaluation all run on the reduced graph. PIDSMaker does that by itself
when pointed at the output root, because only construction carries a done marker there:
    python pidsmaker/main.py <model> <DATASET> --artifact_dir <output_dir>/ --construction.fuse_edge=False
(the construction flags must match the run that built the source graphs; they feed the hash).
DPGMM vectors for the KDE configs keep coming from the ORIGINAL root (kde_computation.py reads
its feat_inference files); they are keyed by node ids, which reduction preserves.

Usage:
    python scripts/reduce_graphs_faust.py CADETS_E3 --technique cpr   --artifacts_dir ./artifacts --output_dir ./artifacts_cpr
    python scripts/reduce_graphs_faust.py CADETS_E3 --technique loggc --artifacts_dir ./artifacts --output_dir ./artifacts_loggc
    python scripts/reduce_graphs_faust.py CLEARSCOPE_E3 --technique nodemerge --artifacts_dir <unfused root> \
        --output_dir <out root> --splits train val test [--nm_initial_stage_s 2 --nm_min_support 3]

--technique nodemerge first walks every processed day in time order (learning pass: first write
per file, process starts, accesses in the initial stage), learns the templates from the train
and val rows and plans the merges (reduction/faust_filters.py, NodeMergeLearner); the per-window
pass then drops the planned edges. It needs the node path table node_to_paths.pkl: --node_paths,
else <source hash dir>/node_id_to_path/, else $PIDS_LABEL_CACHE_DIR/<DATASET>/. The templates,
the matches and the statistics go to nodemerge_templates.json in the output hash dir.

--technique loggc additionally needs the Postgres database of the dataset (same
--database_* flags and defaults as pidsmaker) and the raw DARPA JSON under --raw_dir
(default /data/, where the database loaders expect it). The recovered exit/unlink table is
cached as liveness.pt in the output hash dir. --technique cpr touches neither.

Run this right after the construction run whose graphs you want reduced: the latest-modified
hash dir is picked, and reduction_summary.json records which one it was.
"""

import argparse
import json
import os
import shutil
import sys
import time
from typing import Dict, Tuple

import networkx as nx
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from pidsmaker.config.config import DATASET_DEFAULT_CONFIG  # noqa: E402
from pidsmaker.config.pipeline import TASK_FINISHED_FILE  # noqa: E402
from pidsmaker.utils.dataset_utils import ntype2id, rel2id_darpa_tc  # noqa: E402
from pidsmaker.utils.utils import datetime_to_ns_time_US  # noqa: E402
from reduction.faust_filters import Liveness, NodeMergeLearner, WindowEdges, cpr, loggc, nodemerge  # noqa: E402

TECHNIQUES = ("cpr", "loggc", "nodemerge")
SPLITS = ("train", "val", "test")
NX_DIR = "nx"
DICTS_DIR = "indexid2msg"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def latest_hash_dir(artifacts_dir: str, dataset: str) -> str:
    base = os.path.join(artifacts_dir, "construction", dataset, "construction")
    subdirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    if not subdirs:
        raise FileNotFoundError(f"No hash directories under {base}")
    return max(subdirs, key=os.path.getmtime)


def _ns_from_nano_str(s: str) -> int:
    date, _, nanos = s.partition(".")
    return datetime_to_ns_time_US(date) + (int(nanos.ljust(9, "0")) if nanos else 0)


def window_bounds(file_name: str, t: np.ndarray) -> Tuple[int, int]:
    """Epoch bounds from the window file name '<start>~<end>' (as written by construction),
    falling back to the min/max edge timestamp if the name does not parse."""
    try:
        start, end = file_name.split("~")
        return _ns_from_nano_str(start), _ns_from_nano_str(end)
    except ValueError:
        return int(t.min()), int(t.max())


def window_from_graph(graph: nx.MultiDiGraph, file_name: str) -> Tuple[WindowEdges, np.ndarray]:
    """WindowEdges (rows sorted by time) plus the permutation back to the graph's edge order."""
    edges = list(graph.edges(data=True, keys=True))
    n = len(edges)
    src = np.empty(n, dtype=np.int64)
    dst = np.empty(n, dtype=np.int64)
    etype = np.empty(n, dtype=np.int64)
    t = np.empty(n, dtype=np.int64)
    src_ntype = np.empty(n, dtype=np.int64)
    dst_ntype = np.empty(n, dtype=np.int64)
    for i, (u, v, _, attr) in enumerate(edges):
        src[i] = int(u)
        dst[i] = int(v)
        etype[i] = rel2id_darpa_tc[attr["label"]] - 1
        t[i] = int(attr["time"])
        src_ntype[i] = ntype2id[graph.nodes[u]["node_type"]] - 1
        dst_ntype[i] = ntype2id[graph.nodes[v]["node_type"]] - 1
    order = np.argsort(t, kind="stable")
    t_start, t_end = window_bounds(file_name, t)
    window = WindowEdges(
        src=src[order],
        dst=dst[order],
        etype=etype[order],
        t=t[order],
        src_ntype=src_ntype[order],
        dst_ntype=dst_ntype[order],
        t_start=t_start,
        t_end=t_end,
    )
    return window, order


def reduce_window(graph: nx.MultiDiGraph, file_name: str, technique: str, liveness,
                  plan=None) -> Tuple[np.ndarray, set, Dict]:
    """Keep-mask over graph.edges(keys=True) in iteration order, LogGC-removed nodes, stats."""
    window, order = window_from_graph(graph, file_name)
    if technique == "cpr":
        keep_sorted, stats = cpr(window)
        removed_nodes = set()
    elif technique == "nodemerge":
        keep_sorted, stats = nodemerge(window, plan)
        removed_nodes = set()
    else:
        keep_sorted, removed_nodes, stats = loggc(window, liveness)
    keep = np.empty_like(keep_sorted)
    keep[order] = keep_sorted
    return keep, removed_nodes, stats


def masked_graph(graph: nx.MultiDiGraph, keep: np.ndarray) -> nx.MultiDiGraph:
    """New MultiDiGraph with the kept edges (all attributes, original order) and only their
    endpoint nodes (with attributes)."""
    reduced = nx.MultiDiGraph()
    for (u, v, _, attr), k in zip(graph.edges(data=True, keys=True), keep):
        if not k:
            continue
        if u not in reduced:
            reduced.add_node(u, **graph.nodes[u])
        if v not in reduced:
            reduced.add_node(v, **graph.nodes[v])
        reduced.add_edge(u, v, **attr)
    return reduced


def split_days(dataset: str) -> Dict[str, list]:
    ds = DATASET_DEFAULT_CONFIG[dataset]
    return {split: list(ds[f"{split}_files"]) for split in SPLITS}


def _day_number(day: str):
    try:
        return (0, int(day.rsplit("_", 1)[1]))
    except (IndexError, ValueError):
        return (1, day)


def chronological_days(days: Dict[str, list], splits) -> list:
    """(split, day) for the given splits in day order (CLEARSCOPE's val day precedes its train days)."""
    items = [(s, d) for s in splits for d in days[s]]
    return sorted(items, key=lambda sd: _day_number(sd[1]))


def iter_graphs(paths, n_threads: int = 4):
    """Yield (path, graph) in order, loading up to 2*n_threads windows ahead."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    it = iter(paths)
    with ThreadPoolExecutor(n_threads) as ex:
        pending = deque()
        for p in it:
            pending.append((p, ex.submit(torch.load, p, weights_only=False)))
            if len(pending) >= 2 * n_threads:
                break
        while pending:
            p, fut = pending.popleft()
            for nxt in it:
                pending.append((nxt, ex.submit(torch.load, nxt, weights_only=False)))
                break
            yield p, fut.result()


def load_node_paths(explicit: str, src_hash_dir: str, dataset: str) -> Tuple[Dict[int, dict], str]:
    """node_to_paths.pkl ({index_id: {"path", "type"[, "cmd"]}}) from --node_paths, the source
    hash dir, or the PIDS_LABEL_CACHE_DIR cache (common.sh exports it). Keys are returned as int."""
    cands = [explicit] if explicit else []
    cands.append(os.path.join(src_hash_dir, "node_id_to_path", "node_to_paths.pkl"))
    cache = os.environ.get("PIDS_LABEL_CACHE_DIR")
    if cache:
        cands.append(os.path.join(cache, dataset, "node_to_paths.pkl"))
    for c in cands:
        if os.path.isfile(c):
            try:
                table = torch.load(c, weights_only=False)
            except Exception:  # a plain pickle.dump file
                import pickle

                with open(c, "rb") as f:
                    table = pickle.load(f)
            return {int(k): v for k, v in table.items()}, c
    raise FileNotFoundError(
        "node_to_paths.pkl not found (tried: " + ", ".join(cands) + "); pass --node_paths or set PIDS_LABEL_CACHE_DIR"
    )


def learn_nodemerge_plan(args, src_nx: str, days: Dict[str, list], node_paths: Dict[int, dict]):
    """Learning pass over every processed day in time order; returns the plan and its wall time."""
    t_start = time.time()
    processed = list(args.splits) + list(args.copy_splits)
    learn_splits = [s for s in ("train", "val") if s in args.splits]
    if not learn_splits:
        raise ValueError("nodemerge learns its templates from the train/val splits; include them in --splits")
    learner = NodeMergeLearner(int(round(args.nm_initial_stage_s * 1e9)), learn_splits=learn_splits,
                               plan_splits=list(args.splits))
    order = chronological_days(days, processed)
    log(f"NodeMerge learning pass over {[d for _, d in order]} (templates from {learn_splits}, "
        f"merges planned for {list(args.splits)})")
    files = []
    for split, day in order:
        day_in = os.path.join(src_nx, day)
        if not os.path.isdir(day_in):
            continue
        files += [(split, os.path.join(day_in, name)) for name in sorted(os.listdir(day_in))]
    split_of = {p: s for s, p in files}
    for path, graph in iter_graphs([p for _, p in files]):
        window, _ = window_from_graph(graph, os.path.basename(path))
        learner.observe(split_of[path], window)
    log(f"  {learner.n_windows} windows, {learner.n_edges} edges, {len(learner.start)} subjects with an "
        f"observed start, {len(learner.first_write)} files written")
    plan = learner.finish(node_paths, args.nm_min_support, args.nm_min_utilization)
    st = plan.stats
    log(f"  {st['rows_learn']} FAP rows over {st['applications_with_rows']} applications -> "
        f"{st['templates']} templates for {st['applications_with_templates']} applications; "
        f"{st['matched_subjects']} subjects matched, {st['merged_edges']} access edges merged "
        f"(support sweep: {st['support_sweep']})")
    if st["mining_capped_apps"]:
        log(f"  WARNING: itemset mining hit its cap for {len(st['mining_capped_apps'])} applications")
    return plan, round(time.time() - t_start, 3)


def connect_db(dataset: str, args):
    import psycopg2

    database = DATASET_DEFAULT_CONFIG[dataset]["database"]
    log(f"Connecting to database {database} on {args.database_host}:{args.database_port}")
    return psycopg2.connect(
        database=database,
        host=args.database_host,
        user=args.database_user,
        password=args.database_password,
        port=args.database_port,
    )


def load_or_build_liveness(dataset: str, args, cache_path: str) -> Tuple[Liveness, Dict]:
    if os.path.exists(cache_path):
        log(f"Loading cached liveness table {cache_path}")
        table = torch.load(cache_path, weights_only=False)
    else:
        from reduction.liveness import build_liveness

        conn = connect_db(dataset, args)
        try:
            table = build_liveness(dataset, conn, raw_dir=args.raw_dir)
        finally:
            conn.close()
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(table, cache_path)
        log(f"Saved liveness table to {cache_path}")
    return Liveness.from_dicts(table["process_exit"], table["file_unlink"]), table["metadata"]


def run(args) -> Dict:
    if args.technique not in TECHNIQUES:
        raise ValueError(f"--technique must be one of {TECHNIQUES}")
    artifacts_dir = os.path.abspath(args.artifacts_dir)
    output_dir = os.path.abspath(args.output_dir or f"{args.artifacts_dir.rstrip('/')}_{args.technique}")
    if output_dir == artifacts_dir:
        raise ValueError("--output_dir must differ from --artifacts_dir")

    src_hash_dir = latest_hash_dir(artifacts_dir, args.dataset)
    src_nx = os.path.join(src_hash_dir, NX_DIR)
    src_indexid2msg = os.path.join(src_hash_dir, DICTS_DIR, "indexid2msg.pkl")
    if not os.path.isdir(src_nx):
        raise FileNotFoundError(f"No {NX_DIR}/ under {src_hash_dir}")
    if not os.path.exists(src_indexid2msg):
        raise FileNotFoundError(f"No {DICTS_DIR}/indexid2msg.pkl under {src_hash_dir}")
    if not os.path.exists(os.path.join(src_hash_dir, TASK_FINISHED_FILE)):
        raise FileNotFoundError(f"Construction not finished ({TASK_FINISHED_FILE} missing) in {src_hash_dir}")
    out_hash_dir = os.path.join(output_dir, os.path.relpath(src_hash_dir, artifacts_dir))
    out_nx = os.path.join(out_hash_dir, NX_DIR)
    if os.path.exists(out_nx):
        raise FileExistsError(f"Output already exists, refusing to overwrite: {out_nx}")

    log(f"Technique : {args.technique}")
    log(f"Source    : {src_nx}")
    log(f"Output    : {out_nx}")

    days = split_days(args.dataset)
    overlap = set(args.splits) & set(args.copy_splits)
    if overlap:
        raise ValueError(f"Splits both reduced and copied: {sorted(overlap)}")

    liveness, liveness_meta = (None, None)
    if args.technique == "loggc":
        liveness, liveness_meta = load_or_build_liveness(
            args.dataset, args, os.path.join(out_hash_dir, "liveness.pt")
        )
    plan, nodemerge_meta = (None, None)
    if args.technique == "nodemerge":
        node_paths, node_paths_src = load_node_paths(args.node_paths, src_hash_dir, args.dataset)
        log(f"Node paths: {len(node_paths)} entries from {node_paths_src}")
        plan, learn_seconds = learn_nodemerge_plan(args, src_nx, days, node_paths)
        nodemerge_meta = {**plan.params, **{k: v for k, v in plan.stats.items() if k != "rows_per_app_top"},
                          "learning_seconds": learn_seconds, "node_paths_source": node_paths_src}
        os.makedirs(out_hash_dir, exist_ok=True)
        with open(os.path.join(out_hash_dir, "nodemerge_templates.json"), "w") as f:
            json.dump({**plan.to_json(), "learning_seconds": learn_seconds,
                       "node_paths_source": node_paths_src}, f, indent=1)
        np_dir = os.path.join(out_hash_dir, "node_id_to_path")
        if not os.path.exists(os.path.join(np_dir, "node_to_paths.pkl")):
            os.makedirs(np_dir, exist_ok=True)
            torch.save(node_paths, os.path.join(np_dir, "node_to_paths.pkl"))

    summary = {
        "technique": args.technique,
        "dataset": args.dataset,
        "source_hash_dir": src_hash_dir,
        "output_hash_dir": out_hash_dir,
        "splits": {},
        "liveness": liveness_meta,
        "nodemerge": nodemerge_meta,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    split2nodes = {}
    summary["reduced_splits"] = list(args.splits)
    summary["copied_splits"] = list(args.copy_splits)
    for split in list(args.splits) + list(args.copy_splits):
        reduce_split = split in args.splits
        t_split = time.time()
        totals = {"files": 0, "edges_in": 0, "edges_kept": 0, "removed_per_etype": {}}
        nodes_before, nodes_after = set(), set()
        trimmed_nodes = set()
        loggc_totals = {"processes_removed": 0, "files_removed": 0, "trims_attempted": 0}
        nm_totals = {"merged_edges": 0, "windows_with_merges": 0}

        for day in days[split]:
            day_in = os.path.join(src_nx, day)
            if not os.path.isdir(day_in):
                log(f"{split}: {day} not found under {src_nx}, skipping")
                continue
            day_out = os.path.join(out_nx, day)
            os.makedirs(day_out)
            for name in sorted(os.listdir(day_in)):
                graph = torch.load(os.path.join(day_in, name), weights_only=False)
                if not reduce_split:
                    # copied unreduced (e.g. the raw test split of the train/val-only CPR config)
                    shutil.copy2(os.path.join(day_in, name), os.path.join(day_out, name))
                    n_e = graph.number_of_edges()
                    totals["files"] += 1
                    totals["edges_in"] += n_e
                    totals["edges_kept"] += n_e
                    nodes_before |= set(graph.nodes())
                    nodes_after |= set(graph.nodes())
                    continue
                keep, removed_nodes, stats = reduce_window(graph, name, args.technique, liveness, plan)
                if not keep.any():
                    raise RuntimeError(
                        f"{args.technique} would leave window {day}/{name} empty; aborting (downstream cannot handle empty windows)"
                    )
                reduced = masked_graph(graph, keep)
                torch.save(reduced, os.path.join(day_out, name))

                totals["files"] += 1
                totals["edges_in"] += stats["edges_in"]
                totals["edges_kept"] += stats["edges_kept"]
                for et, c in stats["removed_per_etype"].items():
                    totals["removed_per_etype"][str(et)] = totals["removed_per_etype"].get(str(et), 0) + c
                nodes_before |= set(graph.nodes())
                nodes_after |= set(reduced.nodes())
                trimmed_nodes |= removed_nodes
                for k in loggc_totals:
                    loggc_totals[k] += stats.get(k, 0)
                nm_totals["merged_edges"] += stats.get("merged_edges", 0)
                nm_totals["windows_with_merges"] += int(stats.get("merged_edges", 0) > 0)

        split2nodes[split] = nodes_after
        removed_ids = sorted(nodes_before - nodes_after)
        os.makedirs(out_hash_dir, exist_ok=True)
        torch.save(removed_ids, os.path.join(out_hash_dir, f"removed_nodes_{split}.pt"))
        split_summary = {
            **totals,
            "edges_removed": totals["edges_in"] - totals["edges_kept"],
            "reduction_pct": (
                100.0 * (totals["edges_in"] - totals["edges_kept"]) / totals["edges_in"]
                if totals["edges_in"]
                else 0.0
            ),
            "nodes_before": len(nodes_before),
            "nodes_after": len(nodes_after),
            "nodes_removed": len(removed_ids),
            "reduced": reduce_split,
            "seconds": round(time.time() - t_split, 3),
        }
        if args.technique == "loggc":
            split_summary.update(loggc_totals)
            split_summary["nodes_trimmed_by_loggc"] = len(trimmed_nodes)
        if args.technique == "nodemerge" and reduce_split:
            split_summary.update(nm_totals)
        summary["splits"][split] = split_summary
        log(
            f"{split}: {totals['files']} files, edges {totals['edges_in']} -> {totals['edges_kept']} "
            f"({split_summary['reduction_pct']:.2f}% removed), nodes {len(nodes_before)} -> {len(nodes_after)}"
        )

    # Construction side outputs, recomputed for the reduced graphs (build_default_graphs.py:126-175).
    out_dicts = os.path.join(out_hash_dir, DICTS_DIR)
    os.makedirs(out_dicts, exist_ok=True)
    torch.save(split2nodes, os.path.join(out_dicts, "split2nodes.pkl"))
    # Node ids are compared as strings: the nx graphs and indexid2msg both key nodes by the
    # database index id as a string (build_default_graphs.save_indexid2msg does the same).
    all_nodes = {str(n) for n in set().union(*split2nodes.values())}
    indexid2msg = torch.load(src_indexid2msg, weights_only=False)
    indexid2msg = {k: v for k, v in indexid2msg.items() if str(k) in all_nodes}
    if not indexid2msg:
        raise RuntimeError("Filtered indexid2msg is empty: node ids of the graphs and of indexid2msg.pkl do not match")
    torch.save(indexid2msg, os.path.join(out_dicts, "indexid2msg.pkl"))
    # Node-id -> path/type cache (node ids are preserved), so evaluation needs no database
    for cache_dir in ("node_id_to_path",):
        src_cache = os.path.join(src_hash_dir, cache_dir)
        if os.path.isdir(src_cache) and not os.path.exists(os.path.join(out_hash_dir, cache_dir)):
            shutil.copytree(src_cache, os.path.join(out_hash_dir, cache_dir))
    with open(os.path.join(out_hash_dir, TASK_FINISHED_FILE), "w") as f:
        f.write("Task done")
    summary["nodes_in_indexid2msg"] = len(indexid2msg)

    summary_path = os.path.join(out_hash_dir, "reduction_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"Summary written to {summary_path}")
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Reduce PIDSMaker construction graphs with a ported FAuST technique")
    p.add_argument("dataset", help="Dataset name, e.g. CADETS_E3")
    p.add_argument("--technique", required=True, choices=TECHNIQUES)
    p.add_argument("--artifacts_dir", default="artifacts", help="Root holding the original artifacts")
    p.add_argument("--output_dir", default=None, help="Root for the reduced copy (default: <artifacts_dir>_<technique>)")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS,
                   help="splits to reduce")
    p.add_argument("--copy_splits", nargs="*", default=[], choices=SPLITS,
                   help="splits copied unreduced into the output (e.g. test for the train/val-only config)")
    p.add_argument("--nm_initial_stage_s", type=float, default=2.0,
                   help="nodemerge: initial stage after a process start, seconds (paper: 2 s)")
    p.add_argument("--nm_min_support", type=int, default=3,
                   help="nodemerge: minimum number of process instances sharing a template")
    p.add_argument("--nm_min_utilization", type=float, default=0.0,
                   help="nodemerge: FP-tree utilisation-ratio pruning threshold (paper Eq. 2); 0 = off")
    p.add_argument("--node_paths", default=None,
                   help="nodemerge: node_to_paths.pkl (default: source hash dir, then $PIDS_LABEL_CACHE_DIR)")
    p.add_argument("--raw_dir", default="/data/", help="Raw DARPA CDM JSON directory (loggc only)")
    p.add_argument("--database_host", default="postgres")
    p.add_argument("--database_user", default="postgres")
    p.add_argument("--database_password", default="postgres")
    p.add_argument("--database_port", default="5432")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
