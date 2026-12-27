#!/usr/bin/env python3
"""
Apply one of the eight FAuST log-reduction techniques (cpr, loggc, nodemerge, pcar, logapprox,
winnower, dpr_fd, dpr_sd) or PIDSMaker's own edge fusion (fused, construction.fuse_edge as a
filter), all in reduction/faust_filters.py, to PIDSMaker's construction-stage (unfused)
window graphs and write the reduced graphs to a sibling artifacts root. Every technique resets its
state per epoch. An epoch is a batch of --epoch_events consecutive events of a day (default
100,000, FAuST's offline analysis setting behind its Figure 3. Its shipped config says 50,000 and
its online daemon closes an epoch after 300 s). The day's 60 s window files are concatenated in time
order, cut every N events, filtered, and the kept edges are written back into their own files, so
the output keeps PIDSMaker's window layout. On CLEARSCOPE_E3 a window holds about 4,000 events, so
one epoch spans about 25 windows. --epoch_events 0 makes every window file its own epoch (the recipe
of the Clearscope TDF prep roots, jobs/pids_tdf_clearscope/02_prep.sh).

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
    python scripts/reduce_graphs_faust.py THEIA_E3 --technique dpr_sd --artifacts_dir <unfused root> --output_dir <out root>

--technique nodemerge, logapprox and winnower need the node path table node_to_paths.pkl
(file paths, subject executables): --node_paths, else <source hash dir>/node_id_to_path/, else
$PIDS_LABEL_CACHE_DIR/<DATASET>/. nodemerge learns its templates within each window (FAuST
Appendix A, Algorithm 2) and has no learning pass over days.

--technique loggc additionally needs the Postgres database of the dataset (same
--database_* flags and defaults as pidsmaker) and the raw DARPA JSON under --raw_dir
(default /data/, where the database loaders expect it). The recovered exit/unlink table is
cached as liveness.pt in the output hash dir. cpr, pcar, dpr_fd and dpr_sd need neither.

reduction_summary.json reports per split the nodes, edges and bytes of the source and written
window files before and after (with percentages), the epochs, the windows left empty, and the
technique's own counters summed over its epochs. The "total" block sums the reduced splits.

A window whose edges are all removed aborts the run, because PIDSMaker's later stages cannot read
an empty window. --allow_empty_windows (size measurements, jobs/reduction/) writes it as an empty
graph and counts it in empty_windows instead. With --epoch_events > 0 such windows are expected: a
60 s file whose events are all repeats of keys first seen earlier in the batch keeps nothing.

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
from reduction.faust_filters import (  # noqa: E402
    Liveness, WindowEdges, cpr, dpr_fd, dpr_sd, fused, logapprox, loggc, nodemerge, pcar, winnower,
)

TECHNIQUES = ("cpr", "loggc", "nodemerge", "pcar", "logapprox", "winnower", "dpr_fd", "dpr_sd", "fused")
NODE_PATH_TECHNIQUES = ("nodemerge", "logapprox", "winnower")
# window-level counters that are not summed into the technique totals (handled separately)
_SKIP_STAT_KEYS = {"edges_in", "edges_kept", "removed_per_etype"}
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


def apply_technique(window: WindowEdges, technique: str, liveness=None, node_paths=None,
                    nm_params=None) -> Tuple[np.ndarray, set, Dict]:
    """Run one technique on one epoch: keep mask over the epoch's rows (time order), the nodes
    LogGC removed, and the technique's stats."""
    removed_nodes = set()
    if technique == "cpr":
        keep_sorted, stats = cpr(window)
    elif technique == "loggc":
        keep_sorted, removed_nodes, stats = loggc(window, liveness)
    elif technique == "nodemerge":
        keep_sorted, stats = nodemerge(window, node_paths, **(nm_params or {}))
    elif technique == "pcar":
        keep_sorted, stats = pcar(window)
    elif technique == "logapprox":
        keep_sorted, stats = logapprox(window, node_paths)
    elif technique == "winnower":
        keep_sorted, stats = winnower(window, node_paths)
    elif technique == "dpr_fd":
        keep_sorted, stats = dpr_fd(window)
    elif technique == "dpr_sd":
        keep_sorted, stats = dpr_sd(window)
    elif technique == "fused":
        keep_sorted, stats = fused(window)
    else:
        raise ValueError(f"unknown technique {technique}")
    return keep_sorted, removed_nodes, stats


def reduce_window(graph: nx.MultiDiGraph, file_name: str, technique: str, liveness=None,
                  node_paths=None, nm_params=None) -> Tuple[np.ndarray, set, Dict]:
    """One window file as one epoch (--epoch_events 0). Keep-mask over graph.edges(keys=True) in
    iteration order, LogGC-removed nodes, stats."""
    window, order = window_from_graph(graph, file_name)
    keep_sorted, removed_nodes, stats = apply_technique(window, technique, liveness, node_paths, nm_params)
    keep = np.empty_like(keep_sorted)
    keep[order] = keep_sorted
    return keep, removed_nodes, stats


class DayEdges:
    """The time-sorted edge rows of every window file of one day, concatenated in file order, with
    the bookkeeping to hand each file its keep mask back.

    file_slices[i] = (lo, hi): rows of file i in the concatenated arrays (each file's rows are in
    its own time order). orders[i]: permutation from that file's sorted rows to graph.edges order.
    bounds[i]: (t_start, t_end) parsed from the file name. perm: stable time order over the whole
    day (identity when the files do not share timestamps at their boundaries)."""

    def __init__(self):
        self.parts = []
        self.file_slices = []
        self.orders = []
        self.bounds = []
        self.n = 0

    def add(self, window: WindowEdges, order: np.ndarray) -> None:
        self.parts.append(window)
        self.file_slices.append((self.n, self.n + len(window)))
        self.orders.append(order)
        self.bounds.append((window.t_start, window.t_end))
        self.n += len(window)

    def finish(self) -> None:
        cat = lambda f: np.concatenate([f(w) for w in self.parts]) if self.parts else np.empty(0, dtype=np.int64)
        self.src = cat(lambda w: w.src)
        self.dst = cat(lambda w: w.dst)
        self.etype = cat(lambda w: w.etype)
        self.t = cat(lambda w: w.t)
        self.src_ntype = cat(lambda w: w.src_ntype)
        self.dst_ntype = cat(lambda w: w.dst_ntype)
        # files are consecutive in time, so this only orders ties across a file boundary (file
        # order kept: stable sort)
        self.perm = np.argsort(self.t, kind="stable")
        self.parts = []

    def epoch(self, rows: np.ndarray, t_start: int, t_end: int) -> WindowEdges:
        return WindowEdges(src=self.src[rows], dst=self.dst[rows], etype=self.etype[rows], t=self.t[rows],
                           src_ntype=self.src_ntype[rows], dst_ntype=self.dst_ntype[rows],
                           t_start=int(t_start), t_end=int(t_end))

    def iter_epochs(self, n_events: int):
        """Yield (rows, t_start, t_end): one epoch per file when n_events == 0 (bounds from the file
        name), else batches of n_events rows of the day in time order (the last one shorter,
        bounds = first and last event time), as FAuST's offline analysis batches the log."""
        if n_events == 0:
            for (lo, hi), (ts, te) in zip(self.file_slices, self.bounds):
                yield np.arange(lo, hi), ts, te
            return
        for lo in range(0, self.n, n_events):
            rows = self.perm[lo:lo + n_events]
            yield rows, self.t[rows[0]], self.t[rows[-1]]

    def file_keep(self, i: int, keep_rows: np.ndarray) -> np.ndarray:
        """Keep mask of file i in graph.edges(keys=True) order from the day-level mask
        (indexed by concatenated row)."""
        lo, hi = self.file_slices[i]
        keep_sorted = keep_rows[lo:hi]
        keep = np.empty_like(keep_sorted)
        keep[self.orders[i]] = keep_sorted
        return keep


def accumulate_stats(totals: Dict, stats: Dict) -> None:
    """Sum the technique's integer counters over windows (lists and dicts are not summed)."""
    for k, v in stats.items():
        if k in _SKIP_STAT_KEYS or isinstance(v, bool) or not isinstance(v, int):
            continue
        totals[k] = totals.get(k, 0) + v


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


def total_block(splits: Dict[str, Dict], nodes_before: Dict[str, set], nodes_after: Dict[str, set],
                reduced_splits) -> Dict:
    """Sums over the reduced splits (the paper table: nodes, edges and bytes before and after).
    Node counts are unions over the splits, since a node can appear in several."""
    red = [s for s in reduced_splits if s in splits]
    tot = {k: sum(splits[s][k] for s in red) for k in
           ("files", "epochs", "empty_windows", "edges_in", "edges_kept", "bytes_in", "bytes_out", "seconds")}
    nb = set().union(*[nodes_before[s] for s in red]) if red else set()
    na = set().union(*[nodes_after[s] for s in red]) if red else set()
    tot["seconds"] = round(tot["seconds"], 3)
    tot["edges_removed"] = tot["edges_in"] - tot["edges_kept"]
    tot["reduction_pct"] = 100.0 * tot["edges_removed"] / tot["edges_in"] if tot["edges_in"] else 0.0
    tot["nodes_before"] = len(nb)
    tot["nodes_after"] = len(na)
    tot["nodes_removed"] = len(nb - na)
    tot["nodes_reduction_pct"] = 100.0 * len(nb - na) / len(nb) if nb else 0.0
    tot["bytes_reduction_pct"] = 100.0 * (tot["bytes_in"] - tot["bytes_out"]) / tot["bytes_in"] if tot["bytes_in"] else 0.0
    tot["splits"] = red
    return tot


def run(args) -> Dict:
    if args.technique not in TECHNIQUES:
        raise ValueError(f"--technique must be one of {TECHNIQUES}")
    if args.epoch_events < 0:
        raise ValueError("--epoch_events must be >= 0 (0 = one epoch per window file)")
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
    node_paths, node_paths_src = (None, None)
    if args.technique in NODE_PATH_TECHNIQUES:
        node_paths, node_paths_src = load_node_paths(args.node_paths, src_hash_dir, args.dataset)
        log(f"Node paths: {len(node_paths)} entries from {node_paths_src}")
        np_dir = os.path.join(out_hash_dir, "node_id_to_path")
        if not os.path.exists(os.path.join(np_dir, "node_to_paths.pkl")):
            os.makedirs(np_dir, exist_ok=True)
            torch.save(node_paths, os.path.join(np_dir, "node_to_paths.pkl"))
    nm_params = None
    if args.technique == "nodemerge":
        nm_params = {"initial_stage_ns": int(round(args.nm_initial_stage_s * 1e9)),
                     "min_support": int(args.nm_min_support)}

    summary = {
        "technique": args.technique,
        "dataset": args.dataset,
        "source_hash_dir": src_hash_dir,
        "output_hash_dir": out_hash_dir,
        "params": nm_params or {},
        "epoch_events": int(args.epoch_events),
        "allow_empty_windows": bool(args.allow_empty_windows),
        "node_paths_source": node_paths_src,
        "splits": {},
        "liveness": liveness_meta,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    split2nodes = {}
    split_nodes_before: Dict[str, set] = {}
    summary["reduced_splits"] = list(args.splits)
    summary["copied_splits"] = list(args.copy_splits)
    for split in list(args.splits) + list(args.copy_splits):
        reduce_split = split in args.splits
        t_split = time.time()
        totals = {"files": 0, "epochs": 0, "empty_windows": 0, "edges_in": 0, "edges_kept": 0,
                  "bytes_in": 0, "bytes_out": 0, "removed_per_etype": {}}
        nodes_before, nodes_after = set(), set()
        trimmed_nodes = set()
        technique_totals: Dict[str, int] = {"epochs_with_removals": 0}

        for day in days[split]:
            day_in = os.path.join(src_nx, day)
            if not os.path.isdir(day_in):
                log(f"{split}: {day} not found under {src_nx}, skipping")
                continue
            day_out = os.path.join(out_nx, day)
            os.makedirs(day_out)
            names = sorted(os.listdir(day_in))
            if not reduce_split:
                # copied unreduced (e.g. the raw test split of the train/val-only CPR config)
                for name in names:
                    src_path = os.path.join(day_in, name)
                    out_path = os.path.join(day_out, name)
                    graph = torch.load(src_path, weights_only=False)
                    totals["bytes_in"] += os.path.getsize(src_path)
                    shutil.copy2(src_path, out_path)
                    n_e = graph.number_of_edges()
                    totals["files"] += 1
                    totals["edges_in"] += n_e
                    totals["edges_kept"] += n_e
                    totals["bytes_out"] += os.path.getsize(out_path)
                    nodes_before |= set(graph.nodes())
                    nodes_after |= set(graph.nodes())
                continue

            # Pass 1: collect the time-sorted edge rows of every window file of the day.
            day_edges = DayEdges()
            n_in_per_file = []
            for name in names:
                src_path = os.path.join(day_in, name)
                graph = torch.load(src_path, weights_only=False)
                totals["bytes_in"] += os.path.getsize(src_path)
                window, order = window_from_graph(graph, name)
                day_edges.add(window, order)
                n_in_per_file.append(len(window))
                nodes_before |= set(graph.nodes())
                del graph
            day_edges.finish()

            # Pass 2: one technique call per epoch (a window file, or a batch of --epoch_events
            # rows of the day in time order), decisions scattered back to the concatenated rows.
            keep_rows = np.zeros(day_edges.n, dtype=bool)
            for rows, t_start, t_end in day_edges.iter_epochs(args.epoch_events):
                epoch = day_edges.epoch(rows, t_start, t_end)
                keep_sorted, removed_nodes, stats = apply_technique(
                    epoch, args.technique, liveness, node_paths, nm_params)
                keep_rows[rows] = keep_sorted
                totals["epochs"] += 1
                totals["edges_in"] += stats["edges_in"]
                totals["edges_kept"] += stats["edges_kept"]
                for et, c in stats["removed_per_etype"].items():
                    totals["removed_per_etype"][str(et)] = totals["removed_per_etype"].get(str(et), 0) + c
                trimmed_nodes |= removed_nodes
                accumulate_stats(technique_totals, stats)
                technique_totals["epochs_with_removals"] += int(stats["edges_kept"] < stats["edges_in"])

            # Pass 3: write every file with its kept edges in the original edge order.
            for i, name in enumerate(names):
                src_path = os.path.join(day_in, name)
                out_path = os.path.join(day_out, name)
                graph = torch.load(src_path, weights_only=False)
                keep = day_edges.file_keep(i, keep_rows)
                if n_in_per_file[i] > 0 and not keep.any():
                    if not args.allow_empty_windows:
                        raise RuntimeError(
                            f"{args.technique} would leave window {day}/{name} empty; aborting (downstream cannot "
                            f"handle empty windows; --allow_empty_windows writes it empty for a size measurement)"
                        )
                    totals["empty_windows"] += 1
                reduced = masked_graph(graph, keep)
                torch.save(reduced, out_path)
                totals["bytes_out"] += os.path.getsize(out_path)
                totals["files"] += 1
                nodes_after |= set(reduced.nodes())
            del day_edges, keep_rows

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
            "nodes_reduction_pct": 100.0 * len(removed_ids) / len(nodes_before) if nodes_before else 0.0,
            "bytes_reduction_pct": (
                100.0 * (totals["bytes_in"] - totals["bytes_out"]) / totals["bytes_in"] if totals["bytes_in"] else 0.0
            ),
            "reduced": reduce_split,
            "seconds": round(time.time() - t_split, 3),
            "technique_totals": technique_totals if reduce_split else {},
        }
        if args.technique == "loggc":
            split_summary["nodes_trimmed_by_loggc"] = len(trimmed_nodes)
        summary["splits"][split] = split_summary
        log(
            f"{split}: {totals['files']} files, {totals['epochs']} epochs, edges {totals['edges_in']} -> "
            f"{totals['edges_kept']} ({split_summary['reduction_pct']:.2f}% removed), bytes {totals['bytes_in']} -> "
            f"{totals['bytes_out']}, nodes {len(nodes_before)} -> {len(nodes_after)}, "
            f"empty windows {totals['empty_windows']}"
        )
        split_nodes_before[split] = nodes_before
    summary["total"] = total_block(summary["splits"], split_nodes_before, split2nodes, args.splits)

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
    p.add_argument("--epoch_events", type=int, default=100000,
                   help="Events per filter epoch: a day's windows are concatenated in time order and cut "
                        "every N events, as FAuST's offline analysis batches the log (paper runs: 100,000). "
                        "0 = one epoch per 60 s window file (the recipe of the Clearscope TDF prep roots)")
    p.add_argument("--allow_empty_windows", action="store_true",
                   help="Write a window whose edges were all removed as an empty graph and count it, instead "
                        "of aborting (size measurements only; PIDSMaker stages cannot read empty windows)")
    p.add_argument("--nm_initial_stage_s", type=float, default=2.0,
                   help="nodemerge: initial stage after a process start, seconds (FAuST Algorithm 2: k = 2 s)")
    p.add_argument("--nm_min_support", type=int, default=3,
                   help="nodemerge: rows a file set must appear in to be a template (FAuST: more than 2)")
    p.add_argument("--node_paths", default=None,
                   help="nodemerge/logapprox/winnower: node_to_paths.pkl (default: source hash dir, then $PIDS_LABEL_CACHE_DIR)")
    p.add_argument("--raw_dir", default="/data/", help="Raw DARPA CDM JSON directory (loggc only)")
    p.add_argument("--database_host", default="postgres")
    p.add_argument("--database_user", default="postgres")
    p.add_argument("--database_password", default="postgres")
    p.add_argument("--database_port", default="5432")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
