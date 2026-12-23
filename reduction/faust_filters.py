"""
Log-reduction filters in Python over PIDSMaker edge windows.

Two filters of the vendored FAuST daemon (reduction/faust/) are reproduced so they can run
offline on the edge lists PIDSMaker saves per time window:

- CPR  (FAuST REDUNDANT_IO, paper Algorithm 3): drops repeated read/write events between the
  same process and object when no new information flow occurred in between, keeping the first
  event of a run. Edge-only. cpr_flows() is the same rule over a host-flow log (EULER / PiKachu).
- LogGC (FAuST logGC.cpp): removes dead processes that affected nothing still alive and dead
  temporary files, recursing to their parents. Needs process-exit and file-unlink times
  (see reduction/liveness.py). Removes nodes.

Both operate on one window at a time, mirroring FAuST's per-epoch state reset.

- NodeMerge (Tang et al., CCS 2018) follows the paper, not FAuST's node.h: templates are the
  closed frequent sets of read-only files an application reads in the first seconds after a
  process start (FP-growth, support threshold, greedy selection by the paper's reduction score,
  Sec. 6-8), learned once over the train+val days and applied to every processed day. From
  FAuST's version only the event-level reading is kept: a matched set of reads is merged by
  dropping the events and keeping the earliest one; no template node is inserted. It needs a
  learning pass over all windows (NodeMergeLearner) before the per-window apply (nodemerge()).

Inputs are plain numpy arrays (see WindowEdges); outputs are a boolean keep-mask over the rows
plus statistics. Edge types and node types use PIDSMaker's own tables
(pidsmaker/utils/dataset_utils.py), with indices as they appear in the one-hot blocks of the msg
tensor (rel2id - 1, ntype2id - 1). Reads are stored object -> process, writes process -> object.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from pidsmaker.utils.dataset_utils import ntype2id, rel2id_darpa_tc

# Node type indices as encoded in the msg one-hot block.
NODE_SUBJECT = ntype2id["subject"] - 1
NODE_FILE = ntype2id["file"] - 1
NODE_NETFLOW = ntype2id["netflow"] - 1


def _etype_ids(names) -> frozenset:
    return frozenset(rel2id_darpa_tc[n] - 1 for n in names)


# CPR edge classes. Direction in PIDSMaker graphs already encodes read vs write
# (edge_reversed): reads are object -> process, writes are process -> object.
READ_TYPES = _etype_ids(["EVENT_READ", "EVENT_RECVFROM", "EVENT_RECVMSG"])
WRITE_TYPES = _etype_ids(["EVENT_WRITE", "EVENT_SENDTO", "EVENT_SENDMSG"])
PASSTHROUGH_TYPES = _etype_ids(["EVENT_OPEN", "EVENT_EXECUTE", "EVENT_CONNECT", "EVENT_CLONE"])

# LogGC: a process "affects state" while it has a surviving out-edge of one of these types.
# FAuST treats opened_by / closed_by / used / exited_by as non-modifying and everything else
# as modifying; in PIDSMaker direction those non-modifying relations are the in-edges of a
# process (READ/OPEN/EXECUTE into it), so only out-edges can count.
MODIFYING_OUT_TYPES = _etype_ids(
    ["EVENT_WRITE", "EVENT_SENDTO", "EVENT_SENDMSG", "EVENT_CONNECT", "EVENT_CLONE"]
)

_READ = 0
_WRITE = 1


@dataclass
class WindowEdges:
    """Edges of one time window, rows sorted by timestamp (stable)."""

    src: np.ndarray
    dst: np.ndarray
    etype: np.ndarray
    t: np.ndarray
    src_ntype: np.ndarray
    dst_ntype: np.ndarray
    t_start: int
    t_end: int

    def __len__(self) -> int:
        return int(self.src.shape[0])


@dataclass
class Liveness:
    """Death instants per node (ns timestamps), sorted by time for window lookups."""

    proc_ids: np.ndarray
    proc_ts: np.ndarray
    file_ids: np.ndarray
    file_ts: np.ndarray

    @classmethod
    def from_dicts(cls, process_exit: Dict[int, int], file_unlink: Dict[int, int]) -> "Liveness":
        def sorted_arrays(d):
            if not d:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
            ids = np.fromiter(d.keys(), dtype=np.int64, count=len(d))
            ts = np.fromiter(d.values(), dtype=np.int64, count=len(d))
            order = np.argsort(ts, kind="stable")
            return ids[order], ts[order]

        p_ids, p_ts = sorted_arrays(process_exit)
        f_ids, f_ts = sorted_arrays(file_unlink)
        return cls(p_ids, p_ts, f_ids, f_ts)

    def deaths_in(self, t_start: int, t_end: int):
        """Yield (ts, kind, node) for deaths within [t_start, t_end], kind 0=process, 1=file."""
        events = []
        for kind, ids, ts in ((0, self.proc_ids, self.proc_ts), (1, self.file_ids, self.file_ts)):
            lo = np.searchsorted(ts, t_start, side="left")
            hi = np.searchsorted(ts, t_end, side="right")
            for k in range(lo, hi):
                events.append((int(ts[k]), kind, int(ids[k])))
        events.sort()
        return events


def _removed_per_type(etype: np.ndarray, keep: np.ndarray) -> Dict[int, int]:
    removed = etype[~keep]
    if removed.size == 0:
        return {}
    ids, counts = np.unique(removed, return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts)}


def _cpr_core(n: int, events) -> Tuple[np.ndarray, int, int, int]:
    """
    FAuST CPR (paper Algorithm 3) over one batch of `n` events in log order.

    `events` yields (i, key, watch, mark) for every event that CPR considers, where `key`
    identifies the edge (the live edge e' of that key spans T_s .. T_e), `watch` lists the
    "last seen" markers that signal a new information flow when they moved after T_e, and
    `mark` is the marker this event sets. A repeat of a live edge with no new flow since T_e
    is redundant: the repeat is removed and e'.end moves to it (e.remove(); e'.end <- e.end),
    so only the first event of a redundant run survives. A repeat after a new flow starts a
    new live edge and is kept.

    Retention follows the paper's pseudocode and the EULER / PiKachu reduction of the CIC-IDS
    2017 flow log (GIDSREP faust-reduction, decided 2026-12-22). The vendored C++ daemon
    (reduction/faust/event_analysis.h) instead drops the previous T_e event and keeps the
    repeat, so first and last survive; the KAIROS gr-family results produced before this
    change (tdf_exp/prep/*cpr*) used that first-and-last rule.

    Returns (keep mask, repeats seen, repeats that started a new flow, distinct edges).
    """
    keep = np.ones(n, dtype=bool)
    live: Dict[tuple, list] = {}
    last: Dict[tuple, int] = {}
    repeats = 0
    new_flows = 0
    for i, key, watch, mark in events:
        state = live.get(key)
        if state is None:
            live[key] = [i, i]
        else:
            repeats += 1
            t_e = state[1]
            new_flow = False
            for w in watch:
                if last.get(w, -1) > t_e:
                    new_flow = True
                    break
            if new_flow:
                new_flows += 1
                live[key] = [i, i]
            else:
                keep[i] = False
                state[1] = i
        last[mark] = i
    return keep, repeats, new_flows, len(live)


def _window_events(window: WindowEdges):
    """CPR event stream of a provenance window: reads and writes, everything else passes through."""
    src, dst, etype = window.src, window.dst, window.etype
    for i in range(len(window)):
        et = int(etype[i])
        if et in READ_TYPES:
            proc, obj = int(dst[i]), int(src[i])
            # new flow since T_e iff the object was written by anyone or the process read anything
            yield i, (proc, obj, _READ), (("w", obj), ("r", proc)), ("r", proc)
        elif et in WRITE_TYPES:
            proc, obj = int(src[i]), int(dst[i])
            # new flow since T_e iff the process read anything
            yield i, (proc, obj, _WRITE), (("r", proc),), ("w", obj)


def cpr(window: WindowEdges) -> Tuple[np.ndarray, Dict]:
    """
    FAuST CPR (REDUNDANT_IO) over one window of provenance edges.

    Per (process, object, read|write) a live edge spans T_s (first kept event) .. T_e (latest
    event). A repeat creates a new flow, and is kept as a new live edge, iff since T_e
      - read : the object was written by anyone, or the process read anything;
      - write: the process read anything.
    Otherwise the repeat is dropped and becomes T_e, so only the first event of a redundant
    run survives (see _cpr_core). OPEN/EXECUTE/CONNECT/CLONE pass through untouched.
    """
    n = len(window)
    keep, repeats, new_flows, _ = _cpr_core(n, _window_events(window))
    stats = {
        "edges_in": n,
        "edges_kept": int(keep.sum()),
        "repeats_seen": repeats,
        "repeats_with_new_flow": new_flows,
        "removed_per_etype": _removed_per_type(window.etype, keep),
    }
    return keep, stats


def _flow_events(src: np.ndarray, dst: np.ndarray):
    """CPR event stream of a host-flow log: every flow is a write src -> dst and dst receives."""
    for i in range(len(src)):
        a, b = int(src[i]), int(dst[i])
        yield i, (a, b), (("r", a),), ("r", b)


def cpr_flows(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    FAuST CPR transcribed to a host graph (EULER / PiKachu on CIC-IDS 2017): nodes are hosts,
    an event is a flow src -> dst, and the in-flows of a host are its reads. A repeated flow
    A -> B is redundant, and removed, unless some flow X -> A arrived after the live A -> B
    edge's last event. Rows must be in log order; the caller resets state per batch (EULER:
    100,000 events) by calling this once per batch. Same decisions as GIDSREP's
    faust-reduction/reduce_euler_faust.py cpr_batch(retain='first', order='seq').
    """
    n = int(len(src))
    keep, repeats, new_flows, pairs = _cpr_core(n, _flow_events(src, dst))
    stats = {
        "events": n,
        "kept": int(keep.sum()),
        "removed": int(n - keep.sum()),
        "merged": repeats - new_flows,
        "repeats_seen": repeats,
        "repeats_with_new_flow": new_flows,
        "pairs": pairs,
    }
    return keep, stats


def loggc(window: WindowEdges, liveness: Liveness, max_depth: int = 1000) -> Tuple[np.ndarray, Set[int], Dict]:
    """
    FAuST LogGC over one window.

    Rows and in-window death events (process exit, last file unlink) are replayed in time
    order. At a death instant the node is marked dead and a trim is attempted on the graph
    built so far:
      - a dead process is trimmed if no surviving out-edge of it is a modifying relation
        (WRITE/SENDTO/SENDMSG/CONNECT/CLONE);
      - a dead file is trimmed if every edge touching it connects to one single neighbour.
    Trimming removes all edges of the node and recurses to the sources of its in-edges
    (FAuST's out-neighbours: parent process, files it read, processes that wrote it).
    """
    n = len(window)
    keep = np.ones(n, dtype=bool)
    src, dst, etype = window.src, window.dst, window.etype
    src_ntype, dst_ntype, t = window.src_ntype, window.dst_ntype, window.t

    adj: Dict[int, list] = {}
    ntype_of: Dict[int, int] = {}
    dead: Set[int] = set()
    removed: Set[int] = set()
    stats = {
        "edges_in": n,
        "deaths_in_window": {"process": 0, "file": 0},
        "deaths_with_edges": {"process": 0, "file": 0},
        "trims_attempted": 0,
        "processes_removed": 0,
        "files_removed": 0,
    }

    def affects_state(node: int) -> bool:
        for e in adj[node]:
            if keep[e] and int(src[e]) == node and int(etype[e]) in MODIFYING_OUT_TYPES:
                return True
        return False

    def is_temp_file(node: int) -> bool:
        neighbour = -1
        for e in adj[node]:
            other = int(dst[e]) if int(src[e]) == node else int(src[e])
            if other == node:
                continue
            if neighbour == -1:
                neighbour = other
            elif other != neighbour:
                return False
        return True

    def trimable(node: int) -> bool:
        if node not in dead:
            return False
        if ntype_of.get(node) == NODE_SUBJECT:
            return not affects_state(node)
        return is_temp_file(node)

    def trim(node: int, depth: int) -> None:
        if node in removed or depth > max_depth:
            return
        stats["trims_attempted"] += 1
        if not trimable(node):
            return
        for e in adj[node]:
            keep[e] = False
        removed.add(node)
        if ntype_of.get(node) == NODE_SUBJECT:
            stats["processes_removed"] += 1
        else:
            stats["files_removed"] += 1
        parents = []
        seen = set()
        for e in adj[node]:
            s = int(src[e])
            if int(dst[e]) == node and s != node and s not in seen:
                seen.add(s)
                parents.append(s)
        for p in parents:
            trim(p, depth + 1)

    deaths = liveness.deaths_in(int(window.t_start), int(window.t_end))
    for _, kind, _ in deaths:
        stats["deaths_in_window"]["process" if kind == 0 else "file"] += 1

    i = 0
    for death_ts, kind, node in deaths:
        # add every edge up to and including the death instant
        while i < n and int(t[i]) <= death_ts:
            s, d = int(src[i]), int(dst[i])
            adj.setdefault(s, []).append(i)
            if d != s:
                adj.setdefault(d, []).append(i)
            ntype_of.setdefault(s, int(src_ntype[i]))
            ntype_of.setdefault(d, int(dst_ntype[i]))
            i += 1
        if node not in adj:
            continue  # nothing of this node in the window so far: nothing to trim
        stats["deaths_with_edges"]["process" if kind == 0 else "file"] += 1
        dead.add(node)
        trim(node, 0)

    stats["edges_kept"] = int(keep.sum())
    stats["removed_per_etype"] = _removed_per_type(etype, keep)
    return keep, removed, stats


# ---------------------------------------------------------------------------------------------
# NodeMerge (Tang et al., CCS 2018), offline version
# ---------------------------------------------------------------------------------------------

# A file access by a process: the file -> subject relations PIDSMaker allows
# (possible_events[("file", "subject")]). netflow -> subject carries the same labels, so the
# source node type is checked as well wherever these sets are used.
ACCESS_TYPES = _etype_ids(["EVENT_READ", "EVENT_OPEN", "EVENT_EXECUTE", "EVENT_RECVFROM", "EVENT_RECVMSG"])
# A write to a file: the subject -> file relations that change the file. EVENT_CLONE also occurs
# subject -> file in the data model as a recording artefact and is not counted as a write.
FILE_WRITE_TYPES = _etype_ids(["EVENT_WRITE", "EVENT_SENDTO", "EVENT_SENDMSG", "EVENT_CONNECT"])
# Process start: CLONE parent subject -> child subject (the paper creates a FAP row on the
# process-start event; processes whose start is not observed are never merged).
START_TYPE = rel2id_darpa_tc["EVENT_CLONE"] - 1
UNKNOWN_APP = "<unknown>"


def application_of(info: Optional[dict]) -> str:
    """Application of a subject from its node_to_paths entry: the executable path, else the
    command line (CLEARSCOPE subjects often have path "None"), else UNKNOWN_APP."""
    if not info:
        return UNKNOWN_APP
    for key in ("path", "cmd"):
        v = info.get(key)
        if v is not None and str(v) not in ("", "None"):
            return str(v)
    return UNKNOWN_APP


def file_path_of(info: Optional[dict], node: int) -> str:
    v = info.get("path") if info else None
    return str(v) if v is not None and str(v) not in ("", "None") else f"<file {node}>"


# --- closed frequent itemsets (FP-growth, paper Sec. 7) ---------------------------------------

class _FPNode:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item, parent):
        self.item, self.count, self.parent, self.children = item, 0, parent, {}


def _build_tree(rows: Iterable[Tuple[Iterable[str], int]], min_support: int):
    """FP-tree over the frequent items of `rows` ((items, count) pairs); items are ordered by
    descending support along every path (paper 7.1). Returns (root, header, item_support)."""
    rows = list(rows)
    support: Dict[str, int] = {}
    for items, c in rows:
        for it in items:
            support[it] = support.get(it, 0) + c
    support = {it: s for it, s in support.items() if s >= min_support}
    root = _FPNode(None, None)
    header: Dict[str, List[_FPNode]] = {}
    for items, c in rows:
        node = root
        for it in sorted((it for it in items if it in support), key=lambda x: (-support[x], x)):
            child = node.children.get(it)
            if child is None:
                child = _FPNode(it, node)
                node.children[it] = child
                header.setdefault(it, []).append(child)
            child.count += c
            node = child
    return root, header, support


def _prune_utilisation(root: _FPNode, n_rows: int, min_util: float) -> Dict[str, List[_FPNode]]:
    """Paper Eq. 2: remove a node and its subtree when count / n_rows < min_util. Returns the
    header table of what is left."""
    header: Dict[str, List[_FPNode]] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        for it in list(node.children):
            ch = node.children[it]
            if min_util > 0 and ch.count / n_rows < min_util:
                del node.children[it]
                continue
            header.setdefault(it, []).append(ch)
            stack.append(ch)
    return header


def _single_path(root: _FPNode):
    path, node = [], root
    while len(node.children) == 1:
        node = next(iter(node.children.values()))
        path.append((node.item, node.count))
    return path if not node.children else None


def _mine(root, header, min_support, suffix: frozenset, out: Dict[frozenset, int], cap: int) -> None:
    """Frequent itemsets of the tree extended by `suffix` (support in `out`). A single-path tree
    contributes only the prefixes at which the count drops (the other prefixes are not closed),
    which keeps a long common start-up sequence from producing 2^n sets (the paper's weakly
    dominated path idea). Non-closed sets from the branching levels are removed afterwards."""
    if len(out) >= cap:
        return
    sp = _single_path(root)
    if sp is not None:
        for i, (_, c) in enumerate(sp):
            if c >= min_support and (i + 1 == len(sp) or sp[i + 1][1] < c):
                items = frozenset(x for x, _ in sp[: i + 1]) | suffix
                if out.get(items, 0) < c:
                    out[items] = c
        return
    for it in sorted(header, key=lambda x: (sum(n.count for n in header[x]), x)):
        nodes = header[it]
        sup = sum(n.count for n in nodes)
        if sup < min_support:
            continue
        new_suffix = suffix | {it}
        if out.get(new_suffix, 0) < sup:
            out[new_suffix] = sup
        cond = []
        for n in nodes:
            path, p = [], n.parent
            while p.item is not None:
                path.append(p.item)
                p = p.parent
            if path:
                cond.append((path, n.count))
        if cond:
            croot, cheader, _ = _build_tree(cond, min_support)
            _mine(croot, cheader, min_support, new_suffix, out, cap)
            if len(out) >= cap:
                return


def _closed(itemsets: Dict[frozenset, int]) -> Dict[frozenset, int]:
    """Keep the sets that have no proper superset with the same support."""
    by_sup: Dict[int, List[frozenset]] = {}
    for s, c in itemsets.items():
        by_sup.setdefault(c, []).append(s)
    closed: Dict[frozenset, int] = {}
    for c, sets in by_sup.items():
        sets.sort(key=len, reverse=True)
        kept: List[frozenset] = []
        for s in sets:
            if not any(s < k for k in kept):
                kept.append(s)
                closed[s] = c
    return closed


def fpgrowth_closed(rows: List[frozenset], min_support: int, min_util: float = 0.0,
                    cap: int = 20000) -> Tuple[Dict[frozenset, int], bool]:
    """Closed frequent itemsets (frozenset -> support) of `rows`, each row a set of items.
    `cap` bounds the number of candidate sets per call; the flag says whether it was hit."""
    counted: Dict[frozenset, int] = {}
    for r in rows:
        counted[r] = counted.get(r, 0) + 1
    root, _, _ = _build_tree(counted.items(), min_support)
    header = _prune_utilisation(root, len(rows), min_util)
    out: Dict[frozenset, int] = {}
    _mine(root, header, min_support, frozenset(), out, cap)
    return _closed(out), len(out) >= cap


def template_score(support: int, size: int) -> int:
    """Paper Eq. 1: space saved by one template, support*size - size - support."""
    return support * size - size - support


def select_templates(closed: Dict[frozenset, int], min_size: int = 2) -> List[dict]:
    """Greedy non-overlapping selection by score (paper 7.2.1) over the closed frequent sets.
    The paper's greedy runs over every frequent set; restricting it to closed sets can only
    leave out a non-closed subset whose closure overlaps an earlier pick, so it merges the same
    or fewer edges, never different ones. Returns dicts with sorted `files`, `support`, `score`,
    in selection order."""
    cands = [(template_score(sup, len(s)), sup, s) for s, sup in closed.items() if len(s) >= min_size]
    cands = [c for c in cands if c[0] > 0]
    cands.sort(key=lambda x: (-x[0], -x[1], -len(x[2]), sorted(x[2])))
    chosen, used = [], set()
    for score, sup, s in cands:
        if s & used:
            continue
        chosen.append({"files": sorted(s), "support": int(sup), "score": int(score)})
        used |= s
    return chosen


# --- learning pass and plan --------------------------------------------------------------------

@dataclass
class SubjectPlan:
    t_end: int
    drop: Set[Tuple[int, int, int]]        # (t, file, etype) of merged access edges
    reps: Set[Tuple[int, int, int]]        # one representative per matched template


@dataclass
class NodeMergePlan:
    templates: Dict[str, List[dict]]       # application -> templates (score order)
    subjects: Dict[int, SubjectPlan]       # subject -> edges to drop
    matches: List[dict]                    # one entry per (subject, template) match
    params: dict
    stats: dict
    subject_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))

    def __post_init__(self):
        self.subject_ids = np.fromiter(self.subjects.keys(), dtype=np.int64, count=len(self.subjects))

    def to_json(self, with_matches: bool = True) -> dict:
        d = {"params": self.params, "stats": self.stats, "templates": self.templates}
        if with_matches:
            d["matches"] = self.matches
        return d


class NodeMergeLearner:
    """Accumulates, over windows observed in time order, what the paper's Data Collector keeps:
    the first write to every file, the start of every process (its CLONE in-edge) and the file
    accesses inside its initial stage. finish() learns the templates and plans the merges."""

    def __init__(self, initial_stage_ns: int, learn_splits: Iterable[str] = ("train", "val"),
                 plan_splits: Iterable[str] = ("train", "val", "test")):
        self.stage = int(initial_stage_ns)
        self.learn_splits = set(learn_splits)
        self.plan_splits = set(plan_splits)
        self.first_write: Dict[int, int] = {}
        self.start: Dict[int, Tuple[int, str]] = {}      # subject -> (t0, split)
        self.access: Dict[int, List[Tuple[int, int, int]]] = {}  # subject -> [(t, file, etype)]
        self.subjects_seen: Set[int] = set()
        self.n_edges = 0
        self.n_access_edges = 0
        self.n_windows = 0

    def observe(self, split: str, window: WindowEdges) -> None:
        src, dst, etype, t = window.src, window.dst, window.etype, window.t
        s_nt, d_nt = window.src_ntype, window.dst_ntype
        n = len(window)
        self.n_edges += n
        self.n_windows += 1
        is_subj_src, is_subj_dst = s_nt == NODE_SUBJECT, d_nt == NODE_SUBJECT
        is_file_src, is_file_dst = s_nt == NODE_FILE, d_nt == NODE_FILE
        starts = is_subj_src & is_subj_dst & (etype == START_TYPE)
        access = is_file_src & is_subj_dst & np.isin(etype, list(ACCESS_TYPES))
        writes = is_subj_src & is_file_dst & np.isin(etype, list(FILE_WRITE_TYPES))
        self.n_access_edges += int(access.sum())
        self.subjects_seen.update(int(x) for x in np.unique(np.concatenate([src[is_subj_src], dst[is_subj_dst]])))
        for i in np.flatnonzero(starts | access | writes):
            i = int(i)
            ti = int(t[i])
            if writes[i]:
                f = int(dst[i])
                if f not in self.first_write or ti < self.first_write[f]:
                    self.first_write[f] = ti
            elif starts[i]:
                child = int(dst[i])
                if child not in self.start:
                    self.start[child] = (ti, split)
            else:
                s = int(dst[i])
                st = self.start.get(s)
                if st is not None and ti <= st[0] + self.stage:
                    self.access.setdefault(s, []).append((ti, int(src[i]), int(etype[i])))

    # rows and matching -----------------------------------------------------------------------

    def _rows(self, node_paths: Dict[int, dict]):
        """Per started subject: (app, split, {path: [(t, file, etype), ...] mergeable accesses})."""
        rows = {}
        for s, (t0, split) in self.start.items():
            by_path: Dict[str, List[Tuple[int, int, int]]] = {}
            for (ti, f, et) in self.access.get(s, ()):
                fw = self.first_write.get(f)
                if fw is None or ti < fw:
                    by_path.setdefault(file_path_of(node_paths.get(f), f), []).append((ti, f, et))
            rows[s] = (application_of(node_paths.get(s)), split, by_path)
        return rows

    @staticmethod
    def _learn(rows, learn_splits, min_support, min_util):
        by_app: Dict[str, List[frozenset]] = {}
        for app, split, by_path in rows.values():
            if split in learn_splits and app != UNKNOWN_APP and len(by_path) >= 2:
                by_app.setdefault(app, []).append(frozenset(by_path))
        templates, capped = {}, []
        for app, app_rows in by_app.items():
            closed, hit = fpgrowth_closed(app_rows, min_support, min_util)
            if hit:
                capped.append(app)
            sel = select_templates(closed)
            if sel:
                templates[app] = sel
        return templates, by_app, capped

    @staticmethod
    def _match(rows, templates, plan_splits, t_end_of):
        subjects, matches = {}, []
        for s, (app, split, by_path) in rows.items():
            if split not in plan_splits or app not in templates:
                continue
            present = set(by_path)
            for k, tmpl in enumerate(templates[app]):
                files = tmpl["files"]
                if not set(files) <= present:
                    continue
                # distinct (t, file, etype) tuples: identical duplicate events count once here and
                # are kept or dropped together by nodemerge()
                edges = sorted({e for p in files for e in by_path[p]})
                rep, merged = edges[0], edges[1:]
                sp = subjects.get(s)
                if sp is None:
                    sp = subjects[s] = SubjectPlan(t_end_of(s), set(), set())
                sp.reps.add(rep)
                sp.drop.update(e for e in merged if e not in sp.reps)
                matches.append({"subject": s, "app": app, "template": k, "split": split,
                                "t0": t_end_of(s, start=True), "representative": list(rep),
                                "merged": len(merged)})
        return subjects, matches

    def finish(self, node_paths: Dict[int, dict], min_support: int, min_util: float = 0.0,
               support_sweep: Iterable[int] = (2, 3, 5, 10)) -> NodeMergePlan:
        rows = self._rows(node_paths)
        t_end_of = lambda s, start=False: self.start[s][0] + (0 if start else self.stage)  # noqa: E731
        templates, by_app, capped = self._learn(rows, self.learn_splits, min_support, min_util)
        subjects, matches = self._match(rows, templates, self.plan_splits, t_end_of)
        for sp in subjects.values():
            sp.drop -= sp.reps

        sweep = {}
        for sup in sorted(set(support_sweep) | {min_support}):
            if sup == min_support:
                tm, subj = templates, subjects
            else:
                tm, _, _ = self._learn(rows, self.learn_splits, sup, min_util)
                subj, _ = self._match(rows, tm, self.plan_splits, t_end_of)
            sweep[str(sup)] = {"templates": sum(len(v) for v in tm.values()),
                               "applications": len(tm),
                               "matched_subjects": len(subj),
                               "merged_edges": sum(len(s.drop - s.reps) for s in subj.values())}

        app_counts = {app: len(r) for app, r in by_app.items()}
        top_apps = sorted(app_counts.items(), key=lambda kv: -kv[1])[:30]
        self_stats = {
            "windows": self.n_windows,
            "edges": self.n_edges,
            "access_edges": self.n_access_edges,
            "files_written": len(self.first_write),
            "subjects_seen": len(self.subjects_seen),
            "subjects_with_start": len(self.start),
            "subjects_without_start": len(self.subjects_seen - set(self.start)),
            "rows_learn": sum(app_counts.values()),
            "rows_learn_unknown_app": sum(1 for app, split, bp in rows.values()
                                          if split in self.learn_splits and app == UNKNOWN_APP and len(bp) >= 2),
            "applications_with_rows": len(by_app),
            "applications_with_templates": len(templates),
            "templates": sum(len(v) for v in templates.values()),
            "mining_capped_apps": capped,
            "matched_subjects": len(subjects),
            "merged_edges": sum(len(s.drop) for s in subjects.values()),
            "rows_per_app_top": top_apps,
            "support_sweep": sweep,
        }
        params = {"initial_stage_ns": self.stage, "min_support": int(min_support), "min_utilization": float(min_util),
                  "learn_splits": sorted(self.learn_splits), "plan_splits": sorted(self.plan_splits),
                  "access_types": sorted(ACCESS_TYPES), "file_write_types": sorted(FILE_WRITE_TYPES),
                  "start_type": START_TYPE}
        return NodeMergePlan(templates, subjects, matches, params, self_stats)


def nodemerge(window: WindowEdges, plan: NodeMergePlan) -> Tuple[np.ndarray, Dict]:
    """NodeMerge apply over one window: drop exactly the access edges the plan merged (the
    earliest edge of every matched template stays as its representative)."""
    n = len(window)
    keep = np.ones(n, dtype=bool)
    matched = set()
    if plan.subject_ids.size and n:
        src, dst, etype, t = window.src, window.dst, window.etype, window.t
        for i in np.flatnonzero(np.isin(dst, plan.subject_ids)):
            i = int(i)
            s = int(dst[i])
            if (int(t[i]), int(src[i]), int(etype[i])) in plan.subjects[s].drop:
                keep[i] = False
                matched.add(s)
    stats = {
        "edges_in": n,
        "edges_kept": int(keep.sum()),
        "merged_edges": int(n - keep.sum()),
        "matched_subjects": len(matched),
        "removed_per_etype": _removed_per_type(window.etype, keep),
    }
    return keep, stats
