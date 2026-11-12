"""
FAuST log-reduction filters ported to Python over PIDSMaker edge windows.

Two of the filters implemented in the vendored FAuST daemon (reduction/faust/) are
reproduced here so they can run offline on the edge lists PIDSMaker saves per time window:

- CPR  (FAuST REDUNDANT_IO, event_analysis.h): drops repeated read/write events between the
  same process and object when no new information flow occurred in between. Edge-only.
- LogGC (FAuST logGC.cpp): removes dead processes that affected nothing still alive and dead
  temporary files, recursing to their parents. Needs process-exit and file-unlink times
  (see reduction/liveness.py). Removes nodes.

Both operate on one window at a time, mirroring FAuST's per-epoch state reset. Inputs are plain
numpy arrays (see WindowEdges); outputs are a boolean keep-mask over the rows plus statistics.
Edge types and node types use PIDSMaker's own tables (pidsmaker/utils/dataset_utils.py), with
indices as they appear in the one-hot blocks of the msg tensor (rel2id - 1, ntype2id - 1).
"""

from dataclasses import dataclass
from typing import Dict, Set, Tuple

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


def cpr(window: WindowEdges) -> Tuple[np.ndarray, Dict]:
    """
    FAuST CPR (REDUNDANT_IO) over one window.

    Per (process, object, read|write) a live edge spans T_s (first kept event) .. T_e (latest
    event). A repeat creates a new flow, and is kept as a new live edge, iff since T_e
      - read : the object was written by anyone, or the process read anything;
      - write: the process read anything.
    Otherwise the previous T_e event is dropped (unless it is T_s) and the repeat becomes T_e,
    so the first and last event of a redundant run survive. OPEN/EXECUTE/CONNECT/CLONE pass
    through untouched.
    """
    n = len(window)
    keep = np.ones(n, dtype=bool)
    src, dst, etype = window.src, window.dst, window.etype

    live: Dict[Tuple[int, int, int], list] = {}
    last_read: Dict[int, int] = {}
    last_write: Dict[int, int] = {}
    repeats = 0
    new_flows = 0

    for i in range(n):
        et = int(etype[i])
        if et in READ_TYPES:
            cls, proc, obj = _READ, int(dst[i]), int(src[i])
        elif et in WRITE_TYPES:
            cls, proc, obj = _WRITE, int(src[i]), int(dst[i])
        else:
            continue

        key = (proc, obj, cls)
        state = live.get(key)
        if state is None:
            live[key] = [i, i]
        else:
            repeats += 1
            t_s, t_e = state
            if cls == _READ:
                new_flow = last_write.get(obj, -1) > t_e or last_read.get(proc, -1) > t_e
            else:
                new_flow = last_read.get(proc, -1) > t_e
            if new_flow:
                new_flows += 1
                live[key] = [i, i]
            else:
                if t_e != t_s:
                    keep[t_e] = False
                state[1] = i

        if cls == _READ:
            last_read[proc] = i
        else:
            last_write[obj] = i

    stats = {
        "edges_in": n,
        "edges_kept": int(keep.sum()),
        "repeats_seen": repeats,
        "repeats_with_new_flow": new_flows,
        "removed_per_etype": _removed_per_type(etype, keep),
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
