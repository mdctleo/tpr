"""
Log-reduction filters in Python over PIDSMaker edge windows.

The eight reduction techniques of the vendored FAuST daemon (reduction/faust/, Inam et al.,
ACSAC 2022) run offline on the edge lists PIDSMaker saves per time window. One PIDSMaker window
(60 s by default) plays the role of one FAuST epoch: every filter resets its state per window.
The daemon ran all eight filters at once and recorded, per event, which filters marked it. Its
per-technique numbers are each filter's own DROP marks. The ports below reproduce exactly those
marks, so each function can be run on its own and compared with FAuST's Figure 3.

- CPR       (event_analysis.h handle_read/handle_write, paper Algorithm 3): repeated read/write
            events between the same process and object with no new information flow in between.
            Our port keeps the FIRST event of a run (paper), the C++ keeps first and last. The
            existing KAIROS gr-family and PiKachu results use this function, which is not changed.
            cpr_flows() is the same rule over a host-flow log (EULER / PiKachu).
- LogGC     (logGC.cpp): dead processes that affected nothing still alive and dead temporary
            files, recursing to their parents. Needs process-exit and file-unlink times
            (reduction/liveness.py) because PIDSMaker graphs carry neither event.
- PCAR      (IBURST marks in event_analysis.h): CPR's redundancy with the C++ first-and-last
            rule, plus the removal of both events of a repeat that starts a new flow while the
            process is bursting (>= 17 of its events within 5 s), plus repeated OPENs.
- LogApprox (approx.h + regex.c, APPROX marks): file paths grouped by edit-distance similarity
            into regexes, and per group and process only the oldest read and the oldest write stay.
            Also the repeated OPEN and, as in the C++, the redundant network repeat.
- Winnower  (induction.h, INDUCTION marks): processes of the same application, where objects
            every invocation touched are kept on the first invocation only.
- F-DPR / S-DPR (dpreserve.cpp): full and source dependence preserving reduction, keeping per
            node only the oldest in-edge needed for reachability.
- NodeMerge (FAuST Appendix A, Algorithm 2, which follows Tang et al., CCS 2018): file reads in
            the first seconds after a process start that form a frequent set are removed. The
            vendored node.h is not followed: it keys rows by the process's own executable.

Deviations from the C++ applied on purpose (see the function docstrings):
  Winnower counts distinct processes per object, not edges. Netflow nodes stay distinct (the
  C++ folds every socket into one node). DPR uses the real timestamp of every edge (the C++
  leaves OPEN/EXECVE/EXIT/UNLINK edges without one, so they always ranked oldest). node.h's
  std::includes over unsorted ranges is a sorted-set test. FAuST deletes reads and writes on
  /dev, /sys and /proc before counting. This module does not, so that every technique sees the
  same input as the CPR runs already made. The cwd part of LogApprox and its rule on file
  descriptors 0-2 have no counterpart in CDM data and are left out.

Four filters differ between the C++ and the paper's Appendix A pseudocode (NodeMerge, Winnower,
LogApprox, DPR). The C++ is followed except for NodeMerge, as recorded in
docs/features/2026-12-24-faust-filters-port.md.

Inputs are plain numpy arrays (see WindowEdges); outputs are a boolean keep-mask over the rows
plus statistics. Edge types and node types use PIDSMaker's own tables
(pidsmaker/utils/dataset_utils.py), with indices as they appear in the one-hot blocks of the msg
tensor (rel2id - 1, ntype2id - 1). Reads are stored object -> process, writes process -> object.
FAuST's own graph points from dependent to ancestor, and _faust_view() maps between the two.
"""

from collections import deque
from dataclasses import dataclass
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
# (edge_reversed): reads are object -> process, writes process -> object.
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
    FAuST CPR (REDUNDANT_IO, event_analysis.h handle_read/handle_write, paper Algorithm 3) over
    one window of provenance edges.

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
    FAuST LogGC (logGC.cpp) over one window.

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
# FAuST edge model shared by PCAR, LogApprox, Winnower, DPR and NodeMerge
# ---------------------------------------------------------------------------------------------

# FAuST relations (structures.h edge_relation) that the PIDSMaker edge types map onto.
REL_NONE = -1       # EVENT_CONNECT: FAuST's connect handler creates no edge, the event passes through
REL_USED = 0        # read / recv: FAuST edge process -> object
REL_GENERATED = 1   # write / send: FAuST edge object -> process
REL_OPENED = 2      # open, and execute (the executable read like an opened file): object -> process
REL_FORKED = 3      # clone: FAuST edge child -> parent (created by its execve handler)

E_OPEN = rel2id_darpa_tc["EVENT_OPEN"] - 1
E_EXECUTE = rel2id_darpa_tc["EVENT_EXECUTE"] - 1
E_CLONE = rel2id_darpa_tc["EVENT_CLONE"] - 1
E_CONNECT = rel2id_darpa_tc["EVENT_CONNECT"] - 1

BURST_SEC = 5          # event_analysis.h BURST_SEC: sliding window of a process's events, seconds
BURST_PROC_LIM = 17    # event_analysis.h BURST_PROC_LIM: events within the window that make a burst
SIM_THRESHOLD = 0.70   # regex.h SIM_THRESHOLD: Levenshtein similarity that joins a path group
LENGTH_THRESHOLD = 10  # regex.h LENGTH_THRESHOLD: shorter group regexes are not applied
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


def _has_path(info: Optional[dict]) -> bool:
    v = info.get("path") if info else None
    return v is not None and str(v) not in ("", "None")


@dataclass
class _View:
    """Per-event FAuST reading of a window (see _faust_view)."""

    rel: np.ndarray        # REL_* per event
    proc: np.ndarray       # the acting process (the syscall's pid in FAuST)
    obj: np.ndarray        # the other endpoint
    obj_ntype: np.ndarray  # node type of `obj`
    fsrc: np.ndarray       # tail of the FAuST edge
    fdst: np.ndarray       # head of the FAuST edge
    is_sock: np.ndarray    # object is a netflow node (FAuST's recv/send handlers)
    is_open: np.ndarray    # EVENT_OPEN
    is_exec: np.ndarray    # EVENT_EXECUTE


def _faust_view(window: WindowEdges) -> _View:
    """
    Map PIDSMaker edges onto FAuST's graph (event_analysis.h handlers, paper Table 1):
      READ/RECV*  (obj -> subj)  USED,              FAuST process -> object, actor = dst
      WRITE/SEND* (subj -> obj)  WAS_GENERATED_BY,  FAuST object -> process, actor = src
      OPEN        (obj -> subj)  OPENED_BY,         FAuST object -> process, actor = dst
      EXECUTE     (file -> subj) treated as OPENED_BY (FAuST has no exec-file edge), actor = dst
      CLONE       (parent -> child) FORKED_BY,      FAuST child -> parent, actor = src (parent)
      CONNECT     (subj -> netflow) no FAuST edge,  passes through every filter
    A socket event is one whose object is a netflow node. Netflow nodes stay distinct (the C++
    folds every socket into one node, a hack we do not copy).
    """
    et, src, dst = window.etype, window.src, window.dst
    n = len(window)
    rel = np.full(n, REL_NONE, dtype=np.int8)
    read = np.isin(et, list(READ_TYPES))
    write = np.isin(et, list(WRITE_TYPES))
    is_open = et == E_OPEN
    is_exec = et == E_EXECUTE
    clone = et == E_CLONE
    rel[read] = REL_USED
    rel[write] = REL_GENERATED
    rel[is_open | is_exec] = REL_OPENED
    rel[clone] = REL_FORKED
    dst_acts = read | is_open | is_exec
    proc = np.where(dst_acts, dst, src)
    obj = np.where(dst_acts, src, dst)
    obj_ntype = np.where(dst_acts, window.src_ntype, window.dst_ntype)
    fsrc = np.where(read, proc, obj)
    fdst = np.where(read, obj, proc)
    return _View(rel, proc, obj, obj_ntype, fsrc, fdst, obj_ntype == NODE_NETFLOW, is_open, is_exec)


@dataclass
class _Replay:
    """FAuST's per-epoch bookkeeping replayed over a window (see _replay)."""

    kind: np.ndarray         # per USED/GENERATED event: 0 first of its key, 1 redundant repeat, 2 repeat with a new flow; -1 otherwise
    prev_ts: np.ndarray      # for repeats: T_s (first event) of the live edge before this event
    prev_te: np.ndarray      # for repeats: T_e (latest event) of the live edge before this event
    repeat_open: np.ndarray  # EVENT_OPEN of a (process, file) already opened in the window
    burst: np.ndarray        # the acting process is bursting at this event


def _replay(window: WindowEdges, view: _View) -> _Replay:
    """
    Walk the window once in log order and rebuild what FAuST's event handlers keep per epoch
    (event_analysis.h): for every (process, object, USED|GENERATED) key the live edge with its
    T_s and T_e and auxiliary_flow()'s decision for each repeat (read: a write to the object or
    a read by the process after T_e, write: a read by the process after T_e), handle_open's
    "edge already exists" test for repeated opens, and update_iburst_queue()/is_burst(): the
    acting process's event timestamps in integer seconds, entries older than BURST_SEC popped,
    bursting when BURST_PROC_LIM or more remain including the current event. Every event the
    process acts in counts towards its burst, as every syscall does in the daemon.
    """
    n = len(window)
    kind = np.full(n, -1, dtype=np.int8)
    prev_ts = np.full(n, -1, dtype=np.int64)
    prev_te = np.full(n, -1, dtype=np.int64)
    repeat_open = np.zeros(n, dtype=bool)
    burst = np.zeros(n, dtype=bool)
    rel, proc, obj, is_open = view.rel, view.proc, view.obj, view.is_open
    t_sec = window.t // 1_000_000_000
    live: Dict[tuple, list] = {}
    last_read_by: Dict[int, int] = {}
    last_write_to: Dict[int, int] = {}
    opened: Set[tuple] = set()
    queues: Dict[int, deque] = {}
    for i in range(n):
        p = int(proc[i])
        o = int(obj[i])
        r = int(rel[i])
        q = queues.get(p)
        if q is None:
            q = queues[p] = deque()
        s = int(t_sec[i])
        while q and s - q[0] > BURST_SEC:
            q.popleft()
        q.append(s)
        burst[i] = len(q) >= BURST_PROC_LIM
        if is_open[i]:
            key = (p, o)
            if key in opened:
                repeat_open[i] = True
            else:
                opened.add(key)
            continue
        if r == REL_USED or r == REL_GENERATED:
            key = (p, o, r)
            st = live.get(key)
            if st is None:
                live[key] = [i, i]
                kind[i] = 0
            else:
                te = st[1]
                if r == REL_USED:
                    new_flow = last_write_to.get(o, -1) > te or last_read_by.get(p, -1) > te
                else:
                    new_flow = last_read_by.get(p, -1) > te
                prev_ts[i] = st[0]
                prev_te[i] = te
                if new_flow:
                    kind[i] = 2
                    live[key] = [i, i]
                else:
                    kind[i] = 1
                    st[1] = i
            if r == REL_USED:
                last_read_by[p] = i
            else:
                last_write_to[o] = i
    return _Replay(kind, prev_ts, prev_te, repeat_open, burst)


def _finish(window: WindowEdges, keep: np.ndarray, stats: Dict) -> Tuple[np.ndarray, Dict]:
    stats["edges_in"] = len(window)
    stats["edges_kept"] = int(keep.sum())
    stats["removed_per_etype"] = _removed_per_type(window.etype, keep)
    return keep, stats


# ---------------------------------------------------------------------------------------------
# PCAR
# ---------------------------------------------------------------------------------------------

def pcar(window: WindowEdges) -> Tuple[np.ndarray, Dict]:
    """
    FAuST PCAR: the IBURST marks of event_analysis.h with every filter active.
      (a) handle_open: a second OPEN of the same file by the same process is dropped.
      (b) handle_read/handle_write, redundant repeat (no new flow since T_e): the previous T_e
          event is dropped unless it is the live edge's first event (T_s), so first and last of
          a redundant run survive (the C++ CPR rule, not our first-only cpr()).
      (c) handle_read/handle_write, repeat with a new flow while the process is bursting: the
          previous T_e event and the repeat itself are dropped.
    Only file reads and writes: the recv/send handlers carry no IBURST marks, so netflow events
    are never dropped here. Deviation: the daemon would still mark a read()/write() made on a
    socket file descriptor, which CDM reports as a READ/WRITE on a netflow object. Those events
    cannot be told apart from recvfrom/sendto here and are exempted as well. State resets per
    window.
    """
    view = _faust_view(window)
    rp = _replay(window, view)
    n = len(window)
    keep = np.ones(n, dtype=bool)
    repeat_opens = int(rp.repeat_open.sum())
    keep[rp.repeat_open] = False
    redundant_dropped: Set[int] = set()
    burst_dropped: Set[int] = set()
    kind, prev_ts, prev_te, burst, is_sock = rp.kind, rp.prev_ts, rp.prev_te, rp.burst, view.is_sock
    for i in np.flatnonzero(kind > 0):
        i = int(i)
        if is_sock[i]:
            continue
        if kind[i] == 1:
            if prev_ts[i] != prev_te[i]:
                redundant_dropped.add(int(prev_te[i]))
        elif burst[i]:
            burst_dropped.add(int(prev_te[i]))
            burst_dropped.add(i)
    for e in redundant_dropped:
        keep[e] = False
    for e in burst_dropped:
        keep[e] = False
    stats = {
        "repeat_opens_dropped": repeat_opens,
        "redundant_dropped": len(redundant_dropped),
        "burst_dropped": len(burst_dropped - redundant_dropped),
        "bursting_events": int(burst.sum()),
        "bursting_processes": len(set(int(x) for x in view.proc[burst])),
    }
    return _finish(window, keep, stats)


# ---------------------------------------------------------------------------------------------
# LogApprox
# ---------------------------------------------------------------------------------------------

def _compute_regex(s1: str, s2: str) -> str:
    """regex.c compute_regex: Levenshtein alignment of s1 and s2 with the C++ tie-breaking
    (match/substitution first, then deletion from s1, then insertion), mismatching stretches
    collapsed to one '*'."""
    n1, n2 = len(s1), len(s2)
    memo = [[0] * (n2 + 1) for _ in range(n1 + 1)]
    for j in range(n2 + 1):
        memo[0][j] = j
    for i in range(1, n1 + 1):
        row, prev = memo[i], memo[i - 1]
        row[0] = i
        c1 = s1[i - 1]
        for j in range(1, n2 + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (c1 != s2[j - 1]))
    p1: List[str] = []
    p2: List[str] = []
    i, j = n1, n2
    while not (i == 0 and j == 0):
        if i == 0:
            p1.append("?")
            j -= 1
            p2.append(s2[j])
        elif j == 0:
            i -= 1
            p1.append(s1[i])
            p2.append("?")
        else:
            temp = memo[i - 1][j - 1] + (0 if s1[i - 1] == s2[j - 1] else 1)
            if memo[i][j] == temp:
                i -= 1
                p1.append(s1[i])
                j -= 1
                p2.append(s2[j])
            elif memo[i][j] == memo[i - 1][j] + 1:
                i -= 1
                p1.append(s1[i])
                p2.append("?")
            else:
                p1.append("?")
                j -= 1
                p2.append(s2[j])
    p1.reverse()
    p2.reverse()
    out: List[str] = []
    for a, b in zip(p1, p2):
        if a != b:
            if not out or out[-1] != "*":
                out.append("*")
        else:
            out.append(a)
    return "".join(out)


def _gen_groups(paths: List[str]) -> List[List[int]]:
    """regex.c gen_groups over `paths` (distinct strings, first-occurrence order): the first
    ungrouped path opens a group and every later ungrouped path whose similarity
    (max_len - distance) / max_len joins it. The C++ computes the ratio in single precision and
    compares it with the double literal .70, so the float32 value is promoted to float64 before
    the comparison here as well (a ratio of exactly 7/10 rounds below .70 and does not join). Returns index lists. Distances come from rapidfuzz (imported here so the module
    loads without it)."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cdist

    m = len(paths)
    remaining = np.ones(m, dtype=bool)
    lens = np.fromiter((len(p) for p in paths), dtype=np.int64, count=m)
    groups: List[List[int]] = []
    for i in range(m):
        if not remaining[i]:
            continue
        remaining[i] = False
        cand = np.flatnonzero(remaining)
        group = [i]
        if cand.size:
            d = cdist([paths[i]], [paths[j] for j in cand], scorer=Levenshtein.distance, workers=1)[0]
            max_len = np.maximum(lens[cand], lens[i])
            sim = ((max_len - d).astype(np.float32) / max_len.astype(np.float32)).astype(np.float64)
            join = cand[sim >= SIM_THRESHOLD]
            remaining[join] = False
            group.extend(int(j) for j in join)
        groups.append(group)
    return groups


def _group_regex(members: List[str]) -> str:
    """regex.c gen_regex_map: a one-path group keeps its path, larger groups fold
    compute_regex over the members (in our first-occurrence order)."""
    if len(members) == 1:
        return members[0]
    rgx = _compute_regex(members[0], members[1])
    for s in members[2:]:
        rgx = _compute_regex(rgx, s)
    return rgx


def logapprox(window: WindowEdges, node_paths: Dict[int, dict]) -> Tuple[np.ndarray, Dict]:
    """
    FAuST LogApprox: the APPROX marks of event_analysis.h and approx.h with every filter active.
      (a) handle_open: a second OPEN of the same file by the same process is dropped.
      (b) handle_recvfrom/handle_sendto: a redundant network repeat drops the previous T_e event
          unless it is T_s (the daemon files this under APPROX, comment "maybe here by error").
      (c) approx_filter (batch): the distinct paths of files that file reads and writes touch,
          in first-occurrence order, are grouped by edit-distance similarity (regex.c gen_groups)
          and each group gets a regex (compute_regex folded over its members). Groups whose regex
          is shorter than LENGTH_THRESHOLD are skipped. In every other group, per process, the
          oldest read stays (the daemon rewrites its path to the regex) and all other reads of
          the process to the group's files are dropped; the same for writes.
    The daemon also groups the syscall's cwd and drops I/O on file descriptors 0-2. CDM records
    have neither, so those parts have no port. Files without a usable path are not grouped.
    """
    view = _faust_view(window)
    rp = _replay(window, view)
    n = len(window)
    keep = np.ones(n, dtype=bool)
    repeat_opens = int(rp.repeat_open.sum())
    keep[rp.repeat_open] = False
    network_dropped: Set[int] = set()
    for i in np.flatnonzero((rp.kind == 1) & view.is_sock):
        i = int(i)
        if rp.prev_ts[i] != rp.prev_te[i]:
            network_dropped.add(int(rp.prev_te[i]))
    for e in network_dropped:
        keep[e] = False

    # batch part: file reads and writes (USED / GENERATED whose object is a file node)
    io = ((view.rel == REL_USED) | (view.rel == REL_GENERATED)) & (view.obj_ntype == NODE_FILE)
    io_idx = np.flatnonzero(io)
    path_of_file: Dict[int, str] = {}
    paths: List[str] = []
    path_pos: Dict[str, int] = {}
    for i in io_idx:
        f = int(view.obj[i])
        if f in path_of_file:
            continue
        info = node_paths.get(f)
        if not _has_path(info):
            path_of_file[f] = ""
            continue
        p = str(info["path"])
        path_of_file[f] = p
        if p not in path_pos:
            path_pos[p] = len(paths)
            paths.append(p)
    groups = _gen_groups(paths) if paths else []
    group_of_path: Dict[str, str] = {}   # path -> group regex (approx.h keys its per-process sets by regex)
    group_info = []
    skipped_short = 0
    for g, members in enumerate(groups):
        names = [paths[k] for k in members]
        rgx = _group_regex(names)
        applied = len(rgx) >= LENGTH_THRESHOLD
        if not applied:
            skipped_short += 1
        else:
            for name in names:
                group_of_path[name] = rgx
        group_info.append({"regex": rgx, "paths": len(names), "applied": applied})

    seen: Set[tuple] = set()
    mangled = 0
    batch_dropped = 0
    rel, proc, obj = view.rel, view.proc, view.obj
    for i in io_idx:
        p = path_of_file[int(obj[i])]
        g = group_of_path.get(p) if p else None
        if g is None:
            continue
        key = (int(proc[i]), g, int(rel[i]))
        if key in seen:
            if keep[i]:
                batch_dropped += 1
            keep[i] = False
        else:
            seen.add(key)
            mangled += 1
    stats = {
        "repeat_opens_dropped": repeat_opens,
        "network_redundant_dropped": len(network_dropped),
        "paths": len(paths),
        "groups": len(groups),
        "groups_multi": sum(1 for g in groups if len(g) > 1),
        "groups_skipped_short": skipped_short,
        "mangled_kept": mangled,
        "batch_dropped": batch_dropped,
        "group_regexes": group_info,
    }
    return _finish(window, keep, stats)


# ---------------------------------------------------------------------------------------------
# Winnower
# ---------------------------------------------------------------------------------------------

def winnower(window: WindowEdges, node_paths: Dict[int, dict]) -> Tuple[np.ndarray, Dict]:
    """
    FAuST Winnower (induction.h induction_filter, INDUCTION marks), a batch filter.
    Processes that executed in the window (an EXECUTE in-edge, as the daemon keys on the execve
    event) are grouped by application (application_of: the subject's path, else its command
    line, and subjects with neither are not grouped). In a group of two or more, ordered by subject
    id as the daemon's pid-ordered map does, the first invocation is the exemplar. An object is
    common on the in-side when every invocation has a FAuST in-edge from it (writes, opens,
    executes) and on the out-side when every invocation has a FAuST out-edge to it (reads). The
    other invocations lose all their edges to common objects on that side. FORKED_BY edges
    (CLONE) neither count nor drop, as in the daemon, and CONNECT has no FAuST edge. The grammar
    (application -> common object paths) is returned in the statistics, not written to a file.

    Deviation: the daemon sums edges per object and compares the sum with the group size, which
    is only right when every invocation touched the object exactly once. We count distinct
    invocations, which is what its comment ("present in all other invocations") and the
    Winnower paper describe.
    """
    view = _faust_view(window)
    n = len(window)
    keep = np.ones(n, dtype=bool)
    rel, proc, obj = view.rel, view.proc, view.obj
    executed = set(int(x) for x in proc[view.is_exec])
    groups: Dict[str, List[int]] = {}
    for s in sorted(executed):
        app = application_of(node_paths.get(s))
        if app == UNKNOWN_APP:
            continue
        groups.setdefault(app, []).append(s)
    groups = {app: ms for app, ms in groups.items() if len(ms) > 1}
    # per process: in-side objects (GENERATED, OPENED) and out-side objects (USED), with edge ids
    in_edges: Dict[int, Dict[int, List[int]]] = {}
    out_edges: Dict[int, Dict[int, List[int]]] = {}
    members_all = set(s for ms in groups.values() for s in ms)
    for i in np.flatnonzero((rel == REL_USED) | (rel == REL_GENERATED) | (rel == REL_OPENED)):
        p = int(proc[i])
        if p not in members_all:
            continue
        side = out_edges if rel[i] == REL_USED else in_edges
        side.setdefault(p, {}).setdefault(int(obj[i]), []).append(int(i))
    grammar: Dict[str, List[str]] = {}
    dropped = 0
    for app, members in groups.items():
        size = len(members)
        common_names: List[str] = []
        for side in (in_edges, out_edges):
            count: Dict[int, int] = {}
            for s in members:
                for o in side.get(s, {}):
                    count[o] = count.get(o, 0) + 1
            common = {o for o, c in count.items() if c == size}
            if not common:
                continue
            for s in members[1:]:
                for o, es in side.get(s, {}).items():
                    if o in common:
                        for e in es:
                            if keep[e]:
                                dropped += 1
                            keep[e] = False
            common_names.extend(file_path_of(node_paths.get(o), o) for o in common)
        if common_names:
            grammar[app] = sorted(set(common_names))
    stats = {
        "executed_subjects": len(executed),
        "groups": len(groups),
        "grouped_subjects": sum(len(ms) for ms in groups.values()),
        "applications_with_rules": len(grammar),
        "grammar_objects": sum(len(v) for v in grammar.values()),
        "dropped": dropped,
        "grammar": grammar,
    }
    return _finish(window, keep, stats)


# ---------------------------------------------------------------------------------------------
# Dependence preserving reduction (F-DPR, S-DPR)
# ---------------------------------------------------------------------------------------------

def _scc(n_nodes: int, out_adj: List[List[int]], head: np.ndarray) -> Tuple[List[int], List[int]]:
    """Iterative Tarjan. Returns (component id per node, component ids in emission order, which
    is reverse topological order of the condensation: every successor component is emitted
    before its predecessors)."""
    index = [-1] * n_nodes
    low = [0] * n_nodes
    on_stack = [False] * n_nodes
    comp = [-1] * n_nodes
    stack: List[int] = []
    order: List[int] = []
    counter = 0
    n_comp = 0
    for root in range(n_nodes):
        if index[root] != -1:
            continue
        work = [(root, 0)]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        while work:
            v, k = work[-1]
            edges = out_adj[v]
            if k < len(edges):
                work[-1] = (v, k + 1)
                w = int(head[edges[k]])
                if index[w] == -1:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, 0))
                elif on_stack[w]:
                    if index[w] < low[v]:
                        low[v] = index[w]
            else:
                work.pop()
                if work:
                    u = work[-1][0]
                    if low[v] < low[u]:
                        low[u] = low[v]
                if low[v] == index[v]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = n_comp
                        if w == v:
                            break
                    order.append(n_comp)
                    n_comp += 1
    return comp, order


def _dpr(window: WindowEdges, full: bool) -> Tuple[np.ndarray, Dict]:
    view = _faust_view(window)
    rp = _replay(window, view)
    n = len(window)
    keep = np.ones(n, dtype=bool)
    keep[rp.repeat_open] = False
    in_graph = (view.rel != REL_NONE) & ~rp.repeat_open
    eidx = np.flatnonzero(in_graph)
    m = len(eidx)
    stats = {"repeat_opens_dropped": int(rp.repeat_open.sum()), "graph_edges": m}
    if m == 0:
        stats.update({"graph_nodes": 0, "sccs": 0, "sources": 0, "required_forward": 0, "required_reverse": 0})
        return _finish(window, keep, stats)
    tails, heads = view.fsrc[eidx], view.fdst[eidx]
    nodes, inv = np.unique(np.concatenate([tails, heads]), return_inverse=True)
    N = len(nodes)
    tail = inv[:m]
    head = inv[m:]
    t = window.t[eidx]
    out_adj: List[List[int]] = [[] for _ in range(N)]
    in_adj: List[List[int]] = [[] for _ in range(N)]
    for k in range(m):
        out_adj[int(tail[k])].append(k)
        in_adj[int(head[k])].append(k)
    comp, order = _scc(N, out_adj, head)
    C = len(order)
    members = [0] * C
    for v in range(N):
        members[comp[v]] |= 1 << v
    succ: List[Set[int]] = [set() for _ in range(C)]
    pred: List[Set[int]] = [set() for _ in range(C)]
    for k in range(m):
        a, b = comp[int(tail[k])], comp[int(head[k])]
        if a != b:
            succ[a].add(b)
            pred[b].add(a)
    # anc[c]: nodes that can reach component c (its own members included)
    anc = [0] * C
    for c in reversed(order):
        bits = members[c]
        for b in pred[c]:
            bits |= anc[b]
        anc[c] = bits

    def required_by_in_edges(src_bits: int) -> Set[int]:
        """find_req(rev=false): for each source s and node n in reach(s), n != s, the oldest
        in-edge of n whose tail is in reach(s); ties go to the last created edge (`ts <= reqts`
        over edges in creation order). Edge (u -> n) is required by s iff s reaches u and no
        in-edge of n earlier in (time, -creation) order has a tail s reaches."""
        req: Set[int] = set()
        for v in range(N):
            es = in_adj[v]
            if not es:
                continue
            es = sorted(es, key=lambda k: (int(t[k]), -k))
            union = 0
            not_v = ~(1 << v)
            for k in es:
                bits = anc[comp[int(tail[k])]] & src_bits
                if bits & ~union & not_v:
                    req.add(k)
                union |= bits
        return req

    if full:
        all_bits = (1 << N) - 1
        req = required_by_in_edges(all_bits)
        n_forward = len(req)
        # reverse pass (find_req(rev=true, fd=true)): out-edges, nodes reachable from the head
        desc = [0] * C
        for c in order:
            bits = members[c]
            for b in succ[c]:
                bits |= desc[b]
            desc[c] = bits
        rreq: Set[int] = set()
        for v in range(N):
            es = out_adj[v]
            if not es:
                continue
            es = sorted(es, key=lambda k: (int(t[k]), -k))
            union = 0
            not_v = ~(1 << v)
            for k in es:
                bits = desc[comp[int(head[k])]]
                if bits & ~union & not_v:
                    rreq.add(k)
                union |= bits
        req |= rreq
        n_reverse = len(rreq)
        sources = N
    else:
        src_bits = 0
        sources = 0
        for v in range(N):
            if not in_adj[v]:
                src_bits |= 1 << v
                sources += 1
        req = required_by_in_edges(src_bits)
        n_forward = len(req)
        n_reverse = 0
    drop = np.ones(m, dtype=bool)
    if req:
        drop[np.fromiter(req, dtype=np.int64, count=len(req))] = False
    keep[eidx[drop]] = False
    stats.update({"graph_nodes": N, "sccs": C, "sources": sources,
                  "required_forward": n_forward, "required_reverse": n_reverse})
    return _finish(window, keep, stats)


def dpr_sd(window: WindowEdges) -> Tuple[np.ndarray, Dict]:
    """
    FAuST S-DPR (dpreserve.cpp DPreserve::sd): over the FAuST-oriented graph of the window
    (every event an edge, repeated OPENs excluded since the daemon never creates that edge and
    marks the event dropped), the sources are the nodes without in-edges; for every source s
    and every node n it reaches, n != s, the oldest in-edge of n from a node s reaches is
    required, and everything else is dropped. Reachability is plain (the C++ DFS ignores time).
    A window with no source keeps nothing (dpreserve.h documents this edge case).

    Deviation: real timestamps for every edge (the daemon's OPEN/EXECVE/EXIT/UNLINK edges carry
    none and rank as oldest). Implementation: SCC condensation and bitsets of ancestors, which
    gives the same required set as the per-source search in O(E) bitset operations.
    """
    return _dpr(window, full=False)


def dpr_fd(window: WindowEdges) -> Tuple[np.ndarray, Dict]:
    """
    FAuST F-DPR (dpreserve.cpp DPreserve::fd): the S-DPR rule with every node as a source,
    forward and in reverse (oldest out-edge towards a node the head reaches), union of both
    required sets. Same deviations and implementation as dpr_sd.
    """
    return _dpr(window, full=True)


# ---------------------------------------------------------------------------------------------
# NodeMerge (FAuST Appendix A, Algorithm 2)
# ---------------------------------------------------------------------------------------------

FILE_READ_TYPES = _etype_ids(["EVENT_READ", "EVENT_OPEN"])
FILE_WRITE_TYPES = _etype_ids(["EVENT_WRITE", "EVENT_SENDTO", "EVENT_SENDMSG"])
START_TYPE = E_CLONE


def nodemerge(window: WindowEdges, node_paths: Dict[int, dict], initial_stage_ns: int = 2_000_000_000,
              min_support: int = 3) -> Tuple[np.ndarray, Dict]:
    """
    FAuST NodeMerge (paper Appendix A, Algorithm 2, after Tang et al., CCS 2018), per window.
    Rows (the File Access Pattern): for every subject whose start (the child end of a CLONE)
    lies in the window, the set of file paths it reads (EVENT_READ or EVENT_OPEN of a file
    node) within `initial_stage_ns` of the start, keeping only read-only files, i.e. files no
    subject wrote (WRITE/SEND) anywhere in the window (node.h's filter). Templates are the
    frequent itemsets of size >= 2 with support >= `min_support` over the rows; a row that
    contains a template loses all its reads of the template's files, nothing is kept in their
    place (the daemon stores templates outside the log). Frequent itemsets are closed under
    subsets, so a file of a row is removed iff some other file of the same row forms a pair of
    support >= min_support with it; the port counts pair supports instead of mining an FP-tree.
    No application grouping and no learning across windows (Algorithm 2 has neither).

    The vendored node.h is not followed: it takes the "file" from the syscall's exe field (the
    process's own executable), treats every non-write syscall as a read and drops a count of
    syscalls rather than matched reads. A subject with several CLONE in-edges in the window
    starts at the earliest.
    """
    n = len(window)
    keep = np.ones(n, dtype=bool)
    src, dst, et, t = window.src, window.dst, window.etype, window.t
    s_nt, d_nt = window.src_ntype, window.dst_ntype
    starts = (et == START_TYPE) & (s_nt == NODE_SUBJECT) & (d_nt == NODE_SUBJECT)
    reads = np.isin(et, list(FILE_READ_TYPES)) & (s_nt == NODE_FILE) & (d_nt == NODE_SUBJECT)
    writes = np.isin(et, list(FILE_WRITE_TYPES)) & (s_nt == NODE_SUBJECT) & (d_nt == NODE_FILE)
    written = set(int(f) for f in dst[writes])
    t0: Dict[int, int] = {}
    for i in np.flatnonzero(starts):
        child = int(dst[i])
        ti = int(t[i])
        if child not in t0 or ti < t0[child]:
            t0[child] = ti
    rows: Dict[int, Dict[str, List[int]]] = {}
    for i in np.flatnonzero(reads):
        s = int(dst[i])
        start = t0.get(s)
        if start is None:
            continue
        ti = int(t[i])
        if ti < start or ti - start >= initial_stage_ns:
            continue
        f = int(src[i])
        if f in written:
            continue
        rows.setdefault(s, {}).setdefault(file_path_of(node_paths.get(f), f), []).append(int(i))
    # pair supports over rows, restricted to items frequent on their own
    item_support: Dict[str, int] = {}
    for by_path in rows.values():
        for p in by_path:
            item_support[p] = item_support.get(p, 0) + 1
    frequent_items = {p for p, c in item_support.items() if c >= min_support}
    pair_support: Dict[Tuple[str, str], int] = {}
    for by_path in rows.values():
        items = sorted(p for p in by_path if p in frequent_items)
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                key = (items[a], items[b])
                pair_support[key] = pair_support.get(key, 0) + 1
    frequent_pairs = {k for k, c in pair_support.items() if c >= min_support}
    partner: Dict[str, Set[str]] = {}
    for a, b in frequent_pairs:
        partner.setdefault(a, set()).add(b)
        partner.setdefault(b, set()).add(a)
    matched_rows = 0
    removed = 0
    for s, by_path in rows.items():
        present = set(by_path)
        hit = False
        for p, es in by_path.items():
            if partner.get(p) and partner[p] & present:
                hit = True
                for e in es:
                    keep[e] = False
                    removed += 1
        matched_rows += int(hit)
    stats = {
        "starts": len(t0),
        "rows": len(rows),
        "frequent_items": len(frequent_items),
        "frequent_pairs": len(frequent_pairs),
        "matched_rows": matched_rows,
        "merged_edges": removed,
    }
    return _finish(window, keep, stats)


# ---------------------------------------------------------------------------------------------
# PIDSMaker edge fusion (not a FAuST technique, but the detectors' default construction)
# ---------------------------------------------------------------------------------------------

def fused(window: WindowEdges) -> Tuple[np.ndarray, Dict]:
    """
    PIDSMaker's `construction.fuse_edge` (build_default_graphs.gen_edge_fused_tw) as a filter.
    For every (src, dst) node pair the pair's events are taken in time order and each run of
    consecutive events of the same type is collapsed into its first event. All node and edge
    types take part, every pair keeps at least one edge, so no node is removed. PIDSMaker applies
    it per construction window, the caller chooses the epoch. Ties in time keep the row order,
    which is the database order PIDSMaker's stable per-pair sort keeps as well.
    """
    n = len(window)
    keep = np.ones(n, dtype=bool)
    if n:
        pair = window.src.astype(np.int64) * (int(window.dst.max()) + 1) + window.dst.astype(np.int64)
        order = np.argsort(pair, kind="stable")        # grouped by pair, time order inside a pair
        p_sorted, e_sorted = pair[order], window.etype[order]
        same_run = np.zeros(n, dtype=bool)
        same_run[1:] = (p_sorted[1:] == p_sorted[:-1]) & (e_sorted[1:] == e_sorted[:-1])
        keep[order[same_run]] = False
        pairs = int(np.count_nonzero(np.r_[True, p_sorted[1:] != p_sorted[:-1]]))
    else:
        pairs = 0
    stats = {"pairs": pairs, "runs_kept": int(keep.sum()), "fused_away": int(n - keep.sum())}
    return _finish(window, keep, stats)
