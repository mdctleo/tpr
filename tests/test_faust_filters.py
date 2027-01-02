"""Spec-first oracle tests for the FAuST filter ports in reduction/faust_filters.py.

The oracles here are written from the FAuST C++ (reduction/faust/) and the paper's Appendix A,
not from the Python under test: a plain transcription of event_analysis.h's per-event marks, of
regex.c's compute_dist / gen_groups, of dpreserve.cpp's find_req DFS, and a brute-force frequent
itemset miner for NodeMerge. cpr / cpr_flows / loggc are checked for unchanged behaviour against
the module as committed before the port (git show 3f89edb:reduction/faust_filters.py).

Run with
  cd /ws && .venv/bin/python -m pytest tests/test_faust_filters.py -q -p no:cacheprovider --device cpu
"""

import importlib.util
import itertools
import json
import os
import random
import subprocess
import sys
from collections import defaultdict

import networkx as nx
import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from pidsmaker.config.config import DATASET_DEFAULT_CONFIG  # noqa: E402
from pidsmaker.utils.dataset_utils import ntype2id, rel2id_darpa_tc  # noqa: E402
from pidsmaker.utils.utils import ns_time_to_datetime_US  # noqa: E402
from reduction import faust_filters as F  # noqa: E402

SEC = 10**9
WIN = 60 * SEC
DATASET = "CLEARSCOPE_E3"
BASE = 1_522_800_000 * SEC
PRE_PORT_COMMIT = "3f89edb"

SUB, FIL, NET = F.NODE_SUBJECT, F.NODE_FILE, F.NODE_NETFLOW
READS = ("EVENT_READ", "EVENT_RECVFROM", "EVENT_RECVMSG")
WRITES = ("EVENT_WRITE", "EVENT_SENDTO", "EVENT_SENDMSG")


def et(label):
    return rel2id_darpa_tc[label] - 1


def make_window(events, ntypes, t_start=0, t_end=WIN):
    """events: [(u, v, label, t_ns)] in any order; ntypes: {node: ntype index}."""
    events = sorted(events, key=lambda e: e[3])  # stable
    n = len(events)
    arr = lambda f, dt=np.int64: np.array([f(e) for e in events], dtype=dt) if n else np.empty(0, dtype=dt)
    return F.WindowEdges(
        src=arr(lambda e: e[0]), dst=arr(lambda e: e[1]), etype=arr(lambda e: et(e[2])),
        t=arr(lambda e: e[3]), src_ntype=arr(lambda e: ntypes[e[0]]), dst_ntype=arr(lambda e: ntypes[e[1]]),
        t_start=t_start, t_end=t_end,
    ), events


def random_window(rng, n_sub=4, n_file=5, n_net=2, n_events=40, span_s=30, opens=True, clones=True):
    """Random provenance window with PIDSMaker orientation; returns (window, sorted events, ntypes)."""
    subs = list(range(1, n_sub + 1))
    files = list(range(100, 100 + n_file))
    nets = list(range(200, 200 + n_net))
    ntypes = {**{s: SUB for s in subs}, **{f: FIL for f in files}, **{x: NET for x in nets}}
    events = []
    for _ in range(n_events):
        kind = rng.random()
        t = rng.randint(0, span_s * SEC)
        s = rng.choice(subs)
        if kind < 0.78 and not files:
            continue
        if kind < 0.35:
            events.append((rng.choice(files), s, "EVENT_READ", t))
        elif kind < 0.6:
            events.append((s, rng.choice(files), "EVENT_WRITE", t))
        elif kind < 0.7 and opens:
            events.append((rng.choice(files), s, "EVENT_OPEN", t))
        elif kind < 0.78:
            events.append((rng.choice(files), s, "EVENT_EXECUTE", t))
        elif kind < 0.86 and clones:
            c = rng.choice(subs)
            if c != s:
                events.append((s, c, "EVENT_CLONE", t))
        elif kind < 0.92:
            events.append((rng.choice(nets), s, rng.choice(["EVENT_RECVFROM", "EVENT_RECVMSG"]), t))
        elif kind < 0.97:
            events.append((s, rng.choice(nets), rng.choice(["EVENT_SENDTO", "EVENT_SENDMSG"]), t))
        else:
            events.append((s, rng.choice(nets), "EVENT_CONNECT", t))
    w, ev = make_window(events, ntypes)
    return w, ev, ntypes


# --------------------------------------------------------------------------------------------
# Oracle: FAuST event_analysis.h marks (CPR first-and-last, IBURST, APPROX network, repeat OPEN)
# --------------------------------------------------------------------------------------------

def faust_marks(events, ntypes):
    """Replay the daemon's handlers over sorted events. Returns dict of mark sets (event indices):
    repeat_open, cpr (redundant: drop old T_e unless == T_s), iburst (cpr marks on files plus the
    bursting new-flow drops), approx_net (cpr marks on sockets)."""
    marks = {"repeat_open": set(), "cpr": set(), "iburst": set(), "approx_net": set()}
    live = {}                     # (proc, obj, rel) -> [T_s, T_e]
    last_read = {}                # proc -> last read index
    last_write = {}               # obj -> last write index
    opened = set()
    bursts = defaultdict(list)    # proc -> list of int-second timestamps
    for i, (u, v, label, t) in enumerate(events):
        if label in READS or label in ("EVENT_OPEN", "EVENT_EXECUTE"):
            proc, obj = v, u
        else:
            proc, obj = u, v
        q = bursts[proc]
        s = t // SEC
        while q and s - q[0] > F.BURST_SEC:
            q.pop(0)
        q.append(s)
        bursting = len(q) >= F.BURST_PROC_LIM
        if label == "EVENT_OPEN":
            if (proc, obj) in opened:
                marks["repeat_open"].add(i)
            opened.add((proc, obj))
            continue
        if label in READS or label in WRITES:
            rel = "r" if label in READS else "w"
            sock = ntypes[obj] == NET
            key = (proc, obj, rel)
            if key not in live:
                live[key] = [i, i]
            else:
                ts, te = live[key]
                if rel == "r":
                    new_flow = last_write.get(obj, -1) > te or last_read.get(proc, -1) > te
                else:
                    new_flow = last_read.get(proc, -1) > te
                if new_flow:
                    live[key] = [i, i]
                    if bursting and not sock:
                        marks["iburst"] |= {te, i}
                else:
                    if ts != te:
                        marks["cpr"].add(te)
                        if sock:
                            marks["approx_net"].add(te)
                        else:
                            marks["iburst"].add(te)
                    live[key][1] = i
            if rel == "r":
                last_read[proc] = i
            else:
                last_write[obj] = i
    return marks


def keep_from(n, dropped):
    keep = np.ones(n, dtype=bool)
    for i in dropped:
        keep[i] = False
    return keep


# --------------------------------------------------------------------------------------------
# Oracle: regex.c compute_dist / gen_groups
# --------------------------------------------------------------------------------------------

def compute_dist(s1, s2):
    """regex.c compute_dist: plain Levenshtein distance."""
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        cur = [i]
        for j, c2 in enumerate(s2, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (c1 != c2)))
        prev = cur
    return prev[-1]


def similarity(s1, s2):
    """regex.c: (float) (max_len - dist) / max_len in single precision, then promoted to double
    for the comparison with the literal .70 (Python float)."""
    m = max(len(s1), len(s2))
    return float(np.float32(m - compute_dist(s1, s2)) / np.float32(m))


def gen_groups_oracle(paths):
    remaining = list(range(len(paths)))
    groups = []
    while remaining:
        i = remaining.pop(0)
        g = [i]
        rest = []
        for j in remaining:
            if similarity(paths[i], paths[j]) >= F.SIM_THRESHOLD:
                g.append(j)
            else:
                rest.append(j)
        remaining = rest
        groups.append(g)
    return groups


# --------------------------------------------------------------------------------------------
# Oracle: dpreserve.cpp find_req
# --------------------------------------------------------------------------------------------

def faust_graph(events, ntypes):
    """FAuST-oriented edges (tail, head, t, event index) of a window with repeated OPENs
    removed and CONNECT absent, in creation (event) order."""
    opened = set()
    edges = []
    for i, (u, v, label, t) in enumerate(events):
        if label == "EVENT_CONNECT":
            continue
        if label in READS:
            edges.append((v, u, t, i))            # process -> object
        elif label in WRITES:
            edges.append((v, u, t, i))            # object -> process (u is the process)
        elif label in ("EVENT_OPEN", "EVENT_EXECUTE"):
            if label == "EVENT_OPEN":
                if (v, u) in opened:
                    continue
                opened.add((v, u))
            edges.append((u, v, t, i))            # object -> process
        elif label == "EVENT_CLONE":
            edges.append((v, u, t, i))            # child -> parent
    return edges


def find_req_oracle(edges, rev, fd):
    nodes = sorted({x for e in edges for x in e[:2]})
    out_e = defaultdict(list)
    in_e = defaultdict(list)
    for k, (a, b, t, _) in enumerate(edges):
        out_e[a].append(k)
        in_e[b].append(k)
    if rev:  # swap directions as the macros do
        out_e, in_e = in_e, out_e
        head_of = lambda k: edges[k][0]
        tail_of = lambda k: edges[k][1]
    else:
        head_of = lambda k: edges[k][1]
        tail_of = lambda k: edges[k][0]
    sources = [n for n in nodes if fd or not in_e[n]]

    def reach(s):
        seen = set()
        stack = [s]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            for k in out_e[n]:
                stack.append(head_of(k))
        return seen

    req = set()
    for s in sources:
        rs = reach(s)
        for n in rs:
            if n == s:
                continue
            reqts, reqid = None, -1
            for k in sorted(in_e[n]):  # SNAP keeps in-edge ids sorted ascending
                if tail_of(k) in rs:
                    ts = edges[k][2]
                    if reqts is None or ts <= reqts:
                        reqts, reqid = ts, k
            if reqid != -1:
                req.add(reqid)
    return req


# --------------------------------------------------------------------------------------------
# Requirement 1: cpr / cpr_flows / loggc unchanged
# --------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def old_module(tmp_path_factory):
    p = subprocess.run(["git", "show", f"{PRE_PORT_COMMIT}:reduction/faust_filters.py"],
                       capture_output=True, text=True, cwd=REPO)
    if p.returncode != 0:
        pytest.skip("pre-port module not available from git")
    path = tmp_path_factory.mktemp("old") / "faust_filters_old.py"
    path.write_text(p.stdout)
    spec = importlib.util.spec_from_file_location("faust_filters_old", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cpr_and_cpr_flows_unchanged(old_module):
    rng = random.Random(1)
    for _ in range(40):
        w, _, _ = random_window(rng, n_events=rng.randint(0, 80))
        k_new, s_new = F.cpr(w)
        k_old, s_old = old_module.cpr(old_module.WindowEdges(**w.__dict__))
        assert np.array_equal(k_new, k_old)
        assert s_new == s_old
        src = np.array([rng.randint(0, 4) for _ in range(60)])
        dst = np.array([rng.randint(0, 4) for _ in range(60)])
        k_new, s_new = F.cpr_flows(src, dst)
        k_old, s_old = old_module.cpr_flows(src, dst)
        assert np.array_equal(k_new, k_old) and s_new == s_old


def test_loggc_unchanged(old_module):
    rng = random.Random(2)
    for _ in range(40):
        w, ev, ntypes = random_window(rng, n_events=rng.randint(1, 80))
        exits = {s: rng.randint(0, 40 * SEC) for s in ntypes if ntypes[s] == SUB and rng.random() < 0.5}
        unlinks = {f: rng.randint(0, 40 * SEC) for f in ntypes if ntypes[f] == FIL and rng.random() < 0.4}
        lv_new = F.Liveness.from_dicts(exits, unlinks)
        lv_old = old_module.Liveness.from_dicts(exits, unlinks)
        k_new, r_new, s_new = F.loggc(w, lv_new)
        k_old, r_old, s_old = old_module.loggc(old_module.WindowEdges(**w.__dict__), lv_old)
        assert np.array_equal(k_new, k_old) and r_new == r_old and s_new == s_old


# --------------------------------------------------------------------------------------------
# Requirement 3: edge mapping, CONNECT never dropped
# --------------------------------------------------------------------------------------------

def test_faust_view_mapping():
    ntypes = {1: SUB, 2: SUB, 10: FIL, 20: NET}
    w, ev = make_window([(10, 1, "EVENT_READ", 1), (1, 10, "EVENT_WRITE", 2), (10, 1, "EVENT_OPEN", 3),
                         (10, 2, "EVENT_EXECUTE", 4), (1, 2, "EVENT_CLONE", 5), (1, 20, "EVENT_CONNECT", 6),
                         (20, 1, "EVENT_RECVFROM", 7), (1, 20, "EVENT_SENDTO", 8)], ntypes)
    v = F._faust_view(w)
    assert v.rel.tolist() == [F.REL_USED, F.REL_GENERATED, F.REL_OPENED, F.REL_OPENED, F.REL_FORKED, F.REL_NONE,
                              F.REL_USED, F.REL_GENERATED]
    assert v.proc.tolist() == [1, 1, 1, 2, 1, 1, 1, 1]
    assert v.obj.tolist() == [10, 10, 10, 10, 2, 20, 20, 20]
    assert v.fsrc.tolist() == [1, 10, 10, 10, 2, 20, 1, 20]   # USED process->object, others object->process, CLONE child->parent
    assert v.fdst.tolist() == [10, 1, 1, 2, 1, 1, 20, 1]
    assert v.is_sock.tolist() == [False, False, False, False, False, True, True, True]


def test_connect_never_dropped_by_new_filters():
    rng = random.Random(3)
    for _ in range(20):
        w, ev, ntypes = random_window(rng, n_events=60)
        paths = {n: {"path": f"/p/{n}", "type": "x"} for n in ntypes}
        connect = w.etype == et("EVENT_CONNECT")
        for fn in (F.pcar, F.dpr_fd, F.dpr_sd):
            assert fn(w)[0][connect].all()
        for fn in (F.logapprox, F.winnower, F.nodemerge):
            assert fn(w, paths)[0][connect].all()


# --------------------------------------------------------------------------------------------
# Requirement 4: PCAR
# --------------------------------------------------------------------------------------------

def test_pcar_matches_handler_oracle_on_random_windows():
    rng = random.Random(4)
    for _ in range(60):
        # short spans make bursts likely
        w, ev, ntypes = random_window(rng, n_sub=2, n_file=3, n_events=rng.randint(0, 90), span_s=rng.choice([3, 12, 40]))
        m = faust_marks(ev, ntypes)
        keep, st = F.pcar(w)
        assert np.array_equal(keep, keep_from(len(ev), m["repeat_open"] | m["iburst"]))
        assert st["repeat_opens_dropped"] == len(m["repeat_open"])


def test_pcar_hand_cases():
    ntypes = {1: SUB, 2: SUB, 10: FIL, 20: NET}
    # (a) repeated open; (b) redundant run keeps first and last; network untouched
    ev = [(10, 1, "EVENT_OPEN", 1), (10, 1, "EVENT_OPEN", 2),
          (10, 1, "EVENT_READ", 3), (10, 1, "EVENT_READ", 4), (10, 1, "EVENT_READ", 5),
          (20, 1, "EVENT_RECVFROM", 6), (20, 1, "EVENT_RECVFROM", 7), (20, 1, "EVENT_RECVFROM", 8)]
    w, _ = make_window(ev, ntypes)
    keep, _ = F.pcar(w)
    assert keep.tolist() == [True, False, True, False, True, True, True, True]
    # (c) bursting process: reads of f with a new flow each time (a different process writes f in
    # between, one writer per write so the writes themselves are not redundant repeats)
    ev = []
    for i in range(25):
        t = i * SEC // 10
        ev.append((10, 1, "EVENT_READ", t))
        ev.append((30 + i, 10, "EVENT_WRITE", t + 1))
        ntypes[30 + i] = SUB
    w, sorted_ev = make_window(ev, ntypes)
    keep, st = F.pcar(w)
    reads = [i for i, e in enumerate(sorted_ev) if e[2] == "EVENT_READ"]
    # read k is process 1's (k+1)-th event; from the 17th read on it is bursting and the repeat
    # has a new flow, so read k-1 and read k are dropped: reads 0..14 survive
    assert [bool(keep[i]) for i in reads] == [k < 15 for k in range(25)]
    assert keep[[i for i, e in enumerate(sorted_ev) if e[2] == "EVENT_WRITE"]].all()
    assert st["bursting_processes"] == 1


# --------------------------------------------------------------------------------------------
# Requirement 5: LogApprox
# --------------------------------------------------------------------------------------------

def random_paths(rng, n):
    stems = ["/usr/lib/lib", "/tmp/sess_", "/var/log/app", "/etc/", "/home/u/.cache/"]
    out = []
    for _ in range(n):
        p = rng.choice(stems) + "".join(rng.choice("abcxyz0123") for _ in range(rng.randint(1, 6)))
        if rng.random() < 0.5:
            p += rng.choice([".so.6", ".log", ".txt", ""])
        if p not in out:
            out.append(p)
    return out


def test_gen_groups_matches_brute_force():
    rng = random.Random(5)
    for _ in range(40):
        paths = random_paths(rng, rng.randint(1, 25))
        assert F._gen_groups(paths) == gen_groups_oracle(paths)


def test_gen_groups_similarity_boundary():
    # 7 of 10 characters shared: float32(0.7) promoted to double is below .70, so the C++ rejects it
    a, b = "/tmp/abcde", "/tmp/xyzde"
    assert compute_dist(a, b) == 3 and len(a) == len(b) == 10
    assert F._gen_groups([a, b]) == [[0], [1]]
    # 8 of 10 shared joins
    assert F._gen_groups(["/tmp/abcde", "/tmp/xycde"]) == [[0, 1]]


def test_compute_regex_examples():
    assert F._compute_regex("/tmp/a1.log", "/tmp/a22.log") == "/tmp/a*.log"
    assert F._compute_regex("/usr/lib/libc.so.6", "/usr/lib/libm.so.6") == "/usr/lib/lib*.so.6"
    assert F._compute_regex("same", "same") == "same"
    assert F._compute_regex("abc", "xyz") == "*"
    assert F._group_regex(["/tmp/a1.log"]) == "/tmp/a1.log"
    assert F._group_regex(["/tmp/a1.log", "/tmp/a2.log", "/tmp/b3.log"]) == "/tmp/*.log"


def test_logapprox_batch_and_network_rules():
    ntypes = {1: SUB, 2: SUB, 10: FIL, 11: FIL, 12: FIL, 13: FIL, 14: FIL, 20: NET}
    paths = {10: {"path": "/usr/lib/libc.so.6"}, 11: {"path": "/usr/lib/libm.so.6"}, 12: {"path": "None"},
             13: {"path": "/a1"}, 14: {"path": "/a2"}, 20: {"path": "1.2.3.4:1->5.6.7.8:80"}}
    ev = [(10, 1, "EVENT_READ", 1), (11, 1, "EVENT_READ", 2), (10, 1, "EVENT_READ", 3), (11, 2, "EVENT_READ", 4),
          (1, 11, "EVENT_WRITE", 5), (1, 10, "EVENT_WRITE", 6), (12, 1, "EVENT_READ", 7), (12, 1, "EVENT_READ", 8),
          (13, 1, "EVENT_READ", 9), (14, 1, "EVENT_READ", 10),
          (20, 1, "EVENT_RECVFROM", 11), (20, 1, "EVENT_RECVFROM", 12), (20, 1, "EVENT_RECVFROM", 13),
          (10, 2, "EVENT_OPEN", 14), (10, 2, "EVENT_OPEN", 15)]
    w, _ = make_window(ev, ntypes)
    keep, st = F.logapprox(w, paths)
    expect = [True, False, False, True,      # group lib*: process 1 keeps its oldest read only, process 2 its own
              True, False,                   # process 1 keeps its oldest write to the group
              True, True,                    # no usable path: untouched (the redundant repeat is not APPROX's)
              True, True,                    # "/a1", "/a2" (similarity 2/3) are two one-path groups, each shorter than LENGTH_THRESHOLD
              True, False, True,             # network redundant repeat: first and last
              True, False]                   # repeated open
    assert keep.tolist() == expect
    assert st["groups_skipped_short"] == 2 and st["network_redundant_dropped"] == 1
    assert st["repeat_opens_dropped"] == 1 and st["mangled_kept"] == 3


def test_logapprox_grouping_is_by_path_not_node():
    # two file nodes with the same path belong to one group (PIDSMaker keys files per UUID)
    ntypes = {1: SUB, 10: FIL, 11: FIL}
    paths = {10: {"path": "/usr/lib/libc.so.6"}, 11: {"path": "/usr/lib/libc.so.6"}}
    w, _ = make_window([(10, 1, "EVENT_READ", 1), (11, 1, "EVENT_READ", 2)], ntypes)
    keep, st = F.logapprox(w, paths)
    assert keep.tolist() == [True, False] and st["paths"] == 1


def test_logapprox_keep_one_sets_are_keyed_by_regex(monkeypatch):
    # approx.h keys the per-process keep-one sets by the group's regex string: two groups that fold
    # to the same regex share one set, so the second group's first read is dropped too
    ntypes = {1: SUB, 10: FIL, 11: FIL}
    paths = {10: {"path": "/var/log/aaaaaaaa"}, 11: {"path": "/opt/zzzzzzzzzzzz"}}
    w, _ = make_window([(10, 1, "EVENT_READ", 1), (11, 1, "EVENT_READ", 2)], ntypes)
    assert F._gen_groups([paths[10]["path"], paths[11]["path"]]) == [[0], [1]]
    keep, st = F.logapprox(w, paths)
    assert keep.tolist() == [True, True] and st["groups"] == 2
    monkeypatch.setattr(F, "_group_regex", lambda members: "/shared/regex/*")
    keep, st = F.logapprox(w, paths)
    assert keep.tolist() == [True, False] and st["groups"] == 2 and st["mangled_kept"] == 1


def test_logapprox_network_marks_match_oracle():
    rng = random.Random(6)
    for _ in range(30):
        w, ev, ntypes = random_window(rng, n_file=0, n_net=2, n_events=50, opens=False)
        m = faust_marks(ev, ntypes)
        keep, _ = F.logapprox(w, {})
        assert np.array_equal(keep, keep_from(len(ev), m["repeat_open"] | m["approx_net"]))


# --------------------------------------------------------------------------------------------
# Requirement 6: Winnower
# --------------------------------------------------------------------------------------------

def test_winnower_rules():
    ntypes = {1: SUB, 2: SUB, 3: SUB, 4: SUB, 5: SUB, 6: SUB, 10: FIL, 11: FIL, 12: FIL, 13: FIL, 20: NET}
    paths = {1: {"path": "/bin/app"}, 2: {"path": "/bin/app"}, 3: {"path": "None", "cmd": "/bin/app"},
             4: {"path": "/bin/app"}, 5: {"path": "/bin/solo"}, 6: {"path": "None"},
             10: {"path": "/usr/lib/libc.so.6"}, 11: {"path": "/usr/lib/libm.so.6"}, 12: {"path": "/tmp/x"}, 13: {"path": "/bin/app"}}
    ev = [(13, 1, "EVENT_EXECUTE", 1), (13, 2, "EVENT_EXECUTE", 2), (13, 3, "EVENT_EXECUTE", 3), (13, 5, "EVENT_EXECUTE", 4),
          (13, 6, "EVENT_EXECUTE", 5),
          # common read libc (all of 1,2,3), libm only 1,2
          (10, 1, "EVENT_READ", 10), (10, 2, "EVENT_READ", 11), (10, 3, "EVENT_READ", 12), (10, 3, "EVENT_READ", 13),
          (11, 1, "EVENT_READ", 14), (11, 2, "EVENT_READ", 15),
          # common write /tmp/x (1 twice, 2, 3); CLONE and CONNECT present
          (1, 12, "EVENT_WRITE", 20), (1, 12, "EVENT_WRITE", 21), (2, 12, "EVENT_WRITE", 22), (3, 12, "EVENT_WRITE", 23),
          (1, 2, "EVENT_CLONE", 30), (1, 3, "EVENT_CLONE", 31), (2, 20, "EVENT_CONNECT", 32),
          # subject 4 is /bin/app but did not execute in the window: not grouped
          (10, 4, "EVENT_READ", 40), (4, 12, "EVENT_WRITE", 41),
          # solo application and unknown application: untouched
          (10, 5, "EVENT_READ", 42), (10, 6, "EVENT_READ", 43)]
    w, sorted_ev = make_window(ev, ntypes)
    keep, st = F.winnower(w, paths)
    got = {sorted_ev[i] for i in np.flatnonzero(~keep)}
    expect = {(13, 2, "EVENT_EXECUTE", 2), (13, 3, "EVENT_EXECUTE", 3),             # the executable is a common in-side object
              (10, 2, "EVENT_READ", 11), (10, 3, "EVENT_READ", 12), (10, 3, "EVENT_READ", 13),
              (2, 12, "EVENT_WRITE", 22), (3, 12, "EVENT_WRITE", 23)}
    assert got == expect
    assert st["groups"] == 1 and st["grouped_subjects"] == 3
    assert st["grammar"] == {"/bin/app": ["/bin/app", "/tmp/x", "/usr/lib/libc.so.6"]}


def test_winnower_counts_processes_not_edges():
    # object read twice by one member and never by another is not common
    ntypes = {1: SUB, 2: SUB, 10: FIL, 13: FIL}
    paths = {1: {"path": "/bin/app"}, 2: {"path": "/bin/app"}, 10: {"path": "/f"}, 13: {"path": "/bin/app"}}
    ev = [(13, 1, "EVENT_EXECUTE", 1), (13, 2, "EVENT_EXECUTE", 2), (10, 1, "EVENT_READ", 3), (10, 1, "EVENT_READ", 4)]
    w, _ = make_window(ev, ntypes)
    keep, _ = F.winnower(w, paths)
    assert keep.tolist() == [True, False, True, True]


# --------------------------------------------------------------------------------------------
# Requirements 7 and 8: DPR
# --------------------------------------------------------------------------------------------

def test_dpr_matches_find_req_transcription():
    rng = random.Random(7)
    for _ in range(80):
        w, ev, ntypes = random_window(rng, n_sub=rng.randint(1, 4), n_file=rng.randint(1, 4), n_net=1,
                                      n_events=rng.randint(1, 40), span_s=rng.choice([1, 30]))
        edges = faust_graph(ev, ntypes)
        in_graph = {e[3] for e in edges}
        sd_req = {edges[k][3] for k in find_req_oracle(edges, rev=False, fd=False)}
        fd_req = {edges[k][3] for k in (find_req_oracle(edges, rev=False, fd=True) | find_req_oracle(edges, rev=True, fd=True))}
        connect = {i for i, e in enumerate(ev) if e[2] == "EVENT_CONNECT"}
        keep_sd, _ = F.dpr_sd(w)
        keep_fd, _ = F.dpr_fd(w)
        assert set(np.flatnonzero(keep_sd)) == sd_req | connect, (ev,)
        assert set(np.flatnonzero(keep_fd)) == fd_req | connect, (ev,)
        assert not (set(np.flatnonzero(keep_sd)) - in_graph - connect)


def test_dpr_sd_without_sources_keeps_nothing():
    # 1 reads f (1 -> f), f written by 2 (f -> 2), 2 reads g (2 -> g), g written by 1 (g -> 1): one cycle
    ntypes = {1: SUB, 2: SUB, 10: FIL, 11: FIL}
    ev = [(10, 1, "EVENT_READ", 1), (2, 10, "EVENT_WRITE", 2), (11, 2, "EVENT_READ", 3), (1, 11, "EVENT_WRITE", 4)]
    w, _ = make_window(ev, ntypes)
    keep, st = F.dpr_sd(w)
    assert not keep.any() and st["sources"] == 0
    keep_fd, _ = F.dpr_fd(w)
    assert keep_fd.all()


# --------------------------------------------------------------------------------------------
# Requirement 9: NodeMerge
# --------------------------------------------------------------------------------------------

def frequent_itemsets(rows, min_support):
    items = sorted(set().union(*rows)) if rows else []
    out = {}
    for n in range(2, len(items) + 1):
        for combo in itertools.combinations(items, n):
            s = frozenset(combo)
            sup = sum(1 for r in rows if s <= r)
            if sup >= min_support:
                out[s] = sup
    return out


def test_nodemerge_matches_itemset_oracle():
    rng = random.Random(8)
    for _ in range(40):
        n_rows = rng.randint(0, 9)
        files = list(range(100, 100 + rng.randint(2, 6)))
        written = {f for f in files if rng.random() < 0.2}
        ntypes = {0: SUB, 50: SUB, **{f: FIL for f in files}}
        paths = {f: {"path": f"/f{f}"} for f in files}
        ev = []
        rows = []
        for r in range(n_rows):
            s = 1 + r
            ntypes[s] = SUB
            t0 = rng.randint(0, 50 * SEC)
            ev.append((0, s, "EVENT_CLONE", t0))
            if rng.random() < 0.3:  # a second, later CLONE into the same child: the earliest counts
                ev.append((0, s, "EVENT_CLONE", t0 + rng.randint(1, 3 * SEC)))
            row = set()
            for f in files:
                if rng.random() < 0.6:
                    dt = rng.choice([0, SEC // 2, int(1.9 * SEC), 2 * SEC, 5 * SEC])
                    label = rng.choice(["EVENT_READ", "EVENT_OPEN"])
                    ev.append((f, s, label, t0 + dt))
                    if dt < 2 * SEC and f not in written:
                        row.add(f"/f{f}")
            rows.append(row)
        for f in written:
            ev.append((50, f, "EVENT_WRITE", rng.randint(0, 59 * SEC)))
        ev.append((files[0], 50, "EVENT_READ", 10))  # subject without a start: not a row
        w, sorted_ev = make_window(ev, ntypes)
        freq = frequent_itemsets(rows, 3)
        expected_drop = set()
        for r_idx, row in enumerate(rows):
            removed = set().union(*[s for s in freq if s <= row]) if freq else set()
            s = 1 + r_idx
            for i, (u, v, label, t) in enumerate(sorted_ev):
                if v == s and label in ("EVENT_READ", "EVENT_OPEN") and f"/f{u}" in removed:
                    # only the in-stage reads of that file belong to the row
                    t0 = min(e[3] for e in sorted_ev if e[2] == "EVENT_CLONE" and e[1] == s)
                    if t0 <= t < t0 + 2 * SEC:
                        expected_drop.add(i)
        keep, st = F.nodemerge(w, paths, initial_stage_ns=2 * SEC, min_support=3)
        assert set(np.flatnonzero(~keep)) == expected_drop


# --------------------------------------------------------------------------------------------
# Requirement 10: no virtual-file pre-filter
# --------------------------------------------------------------------------------------------

def test_virtual_files_not_prefiltered():
    ntypes = {1: SUB, 2: SUB, 3: SUB, 10: FIL, 11: FIL, 12: FIL}
    paths = {1: {"path": "/bin/a"}, 2: {"path": "/bin/b"}, 3: {"path": "/bin/c"},
             10: {"path": "/dev/null"}, 11: {"path": "/proc/1/status"}, 12: {"path": "/sys/class/net"}}
    ev = [(10, 1, "EVENT_READ", 1), (11, 2, "EVENT_READ", 2), (3, 12, "EVENT_WRITE", 3)]
    w, _ = make_window(ev, ntypes)
    for fn in (F.cpr, F.pcar, F.dpr_fd, F.dpr_sd):
        assert fn(w)[0].all()
    for fn in (F.logapprox, F.winnower, F.nodemerge):
        assert fn(w, paths)[0].all()
    assert "/dev" in F.__doc__ and "/proc" in F.__doc__


# --------------------------------------------------------------------------------------------
# Requirement 15: docstrings name their FAuST source
# --------------------------------------------------------------------------------------------

def test_docstrings_name_sources():
    sources = {F.pcar: "event_analysis.h", F.logapprox: "approx.h", F.winnower: "induction.h",
               F.dpr_fd: "dpreserve.cpp", F.dpr_sd: "dpreserve.cpp", F.nodemerge: "Algorithm 2",
               F.cpr: "Algorithm 3", F.loggc: "logGC.cpp"}
    for fn, src in sources.items():
        assert src in fn.__doc__, fn.__name__


# --------------------------------------------------------------------------------------------
# Requirements 11, 12, 13, 14, 16: driver, removed symbols, README
# --------------------------------------------------------------------------------------------

def window_name(w0):
    return f"{ns_time_to_datetime_US(w0)}~{ns_time_to_datetime_US(w0 + WIN)}"


def build_root(root, edges_by_day, paths):
    """Synthetic construction root: {day: [(u, v, label, t)]} with t relative to the day's base."""
    hdir = os.path.join(root, "construction", DATASET, "construction", "h1")
    os.makedirs(hdir)
    day_nums = {d: int(d.split("_")[1]) for d in edges_by_day}
    for day, edges in edges_by_day.items():
        ddir = os.path.join(hdir, "nx", day)
        os.makedirs(ddir)
        base = BASE + day_nums[day] * 86400 * SEC
        per_window = defaultdict(list)
        for u, v, label, t in edges:
            per_window[window_name(base + (t // WIN) * WIN)].append((u, v, label, base + t))
        for name, es in per_window.items():
            g = nx.MultiDiGraph()
            for u, v, label, t in es:
                for n in (u, v):
                    if str(n) not in g:
                        g.add_node(str(n), node_type=paths[n]["type"], label=paths[n]["path"])
                g.add_edge(str(u), str(v), label=label, time=int(t))
            torch.save(g, os.path.join(ddir, name))
    os.makedirs(os.path.join(hdir, "indexid2msg"))
    torch.save({str(k): [v["type"], v["path"]] for k, v in paths.items()}, os.path.join(hdir, "indexid2msg", "indexid2msg.pkl"))
    with open(os.path.join(hdir, "done.txt"), "w") as f:
        f.write("Task done")
    np_pkl = os.path.join(root, "node_to_paths.pkl")
    torch.save(paths, np_pkl)
    return hdir, np_pkl


def find_one(root, name):
    hits = [os.path.join(d, name) for d, _, files in os.walk(root) if name in files]
    assert len(hits) == 1, (name, hits)
    return hits[0]


@pytest.fixture(scope="module")
def driver_scenario():
    cfg = DATASET_DEFAULT_CONFIG[DATASET]
    train_day, test_day = cfg["train_files"][0], cfg["test_files"][0]
    paths = {1: {"path": "/bin/app", "type": "subject"}, 2: {"path": "/bin/app", "type": "subject"},
             3: {"path": "/bin/app", "type": "subject"}, 4: {"path": "/bin/app", "type": "subject"},
             10: {"path": "/usr/lib/libc.so.6", "type": "file"}, 11: {"path": "/usr/lib/libm.so.6", "type": "file"},
             12: {"path": "/tmp/out", "type": "file"}, 13: {"path": "/bin/app", "type": "file"},
             20: {"path": "1.1.1.1:1->2.2.2.2:80", "type": "netflow"}}
    ev = []
    for k, s in enumerate((2, 3, 4)):
        t0 = 5 * SEC + k * SEC
        ev += [(1, s, "EVENT_CLONE", t0), (13, s, "EVENT_EXECUTE", t0 + 1), (10, s, "EVENT_READ", t0 + 2),
               (11, s, "EVENT_READ", t0 + 3), (10, s, "EVENT_READ", t0 + 4), (10, s, "EVENT_OPEN", t0 + 5),
               (10, s, "EVENT_OPEN", t0 + 6), (s, 12, "EVENT_WRITE", t0 + 7), (s, 12, "EVENT_WRITE", t0 + 8),
               (20, s, "EVENT_RECVFROM", t0 + 9), (s, 20, "EVENT_CONNECT", t0 + 10)]
    ev += [(10, 1, "EVENT_READ", 70 * SEC), (10, 1, "EVENT_READ", 71 * SEC)]  # second window
    return {train_day: ev, test_day: list(ev)}, paths


@pytest.mark.parametrize("technique", ["cpr", "nodemerge", "pcar", "logapprox", "winnower", "dpr_fd", "dpr_sd"])
def test_driver_end_to_end(tmp_path, driver_scenario, technique):
    from scripts.reduce_graphs_faust import parse_args, run

    edges_by_day, paths = driver_scenario
    root = str(tmp_path / "src")
    out = str(tmp_path / "out")
    os.makedirs(root)
    hdir, np_pkl = build_root(root, edges_by_day, paths)
    argv = [DATASET, "--technique", technique, "--artifacts_dir", root, "--output_dir", out,
            "--splits", "train", "--copy_splits", "test", "--node_paths", np_pkl, "--epoch_events", "0"]
    run(parse_args(argv))
    summ = json.load(open(find_one(out, "reduction_summary.json")))
    assert summ["technique"] == technique
    assert summ["epoch_events"] == 0 and summ["allow_empty_windows"] is False
    tr = summ["splits"]["train"]
    for key in ("edges_in", "edges_kept", "reduction_pct", "bytes_in", "bytes_out"):
        assert key in tr
    assert tr["bytes_in"] > 0 and tr["bytes_out"] > 0 and tr["edges_kept"] <= tr["edges_in"]
    assert tr["reduced"] and summ["splits"]["test"]["reduced"] is False
    assert summ["splits"]["test"]["bytes_in"] == summ["splits"]["test"]["bytes_out"]
    # the written windows hold exactly edges_kept edges
    out_nx = os.path.join(os.path.dirname(find_one(out, "reduction_summary.json")), "nx")
    n_edges = 0
    for d, _, files in os.walk(out_nx):
        if os.path.basename(os.path.dirname(d)) == "nx" and os.path.basename(d).endswith(edges_by_day and list(edges_by_day)[0]):
            for f in files:
                n_edges += torch.load(os.path.join(d, f), weights_only=False).number_of_edges()
    assert n_edges == tr["edges_kept"]
    # every technique but cpr removes something in this scenario (repeated opens at least)
    if technique != "cpr":
        assert tr["edges_kept"] < tr["edges_in"]
    assert not [f for _, _, fs in os.walk(out) for f in fs if f == "nodemerge_templates.json"]
    if technique in ("nodemerge", "logapprox", "winnower"):
        assert os.path.exists(os.path.join(os.path.dirname(find_one(out, "reduction_summary.json")), "node_id_to_path", "node_to_paths.pkl"))
    if technique == "nodemerge":
        assert summ["params"] == {"initial_stage_ns": 2 * SEC, "min_support": 3}
        assert tr["technique_totals"]["merged_edges"] > 0   # libc+libm read by three started subjects
    assert find_one(out, "done.txt")


def test_driver_flags():
    from scripts.reduce_graphs_faust import TECHNIQUES, parse_args

    assert set(TECHNIQUES) == {"cpr", "loggc", "nodemerge", "pcar", "logapprox", "winnower", "dpr_fd", "dpr_sd", "fused"}
    with pytest.raises(SystemExit):
        parse_args([DATASET, "--technique", "nodemerge", "--nm_min_utilization", "0.5"])
    a = parse_args([DATASET, "--technique", "nodemerge", "--nm_initial_stage_s", "1.5", "--nm_min_support", "4"])
    assert a.nm_initial_stage_s == 1.5 and a.nm_min_support == 4


def test_removed_symbols_gone():
    for name in ("NodeMergeLearner", "NodeMergePlan", "SubjectPlan", "fpgrowth_closed", "select_templates",
                 "template_score", "ACCESS_TYPES"):
        assert not hasattr(F, name), name
    hits = []
    for d, dirs, files in os.walk(REPO):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "node_modules", "__pycache__", "faust", "docs")]
        for f in files:
            if f.endswith((".py", ".sh")):
                text = open(os.path.join(d, f), errors="ignore").read()
                if any(s in text for s in ("NodeMergeLearner", "fpgrowth_closed", "select_templates")) and f != "test_faust_filters.py":
                    hits.append(os.path.join(d, f))
    assert not os.path.exists(os.path.join(REPO, "tests", "test_nodemerge.py"))
    assert hits == [], hits


def test_readme_states_nm_family_predates_port():
    text = open(os.path.join(REPO, "jobs", "pids_tdf_clearscope", "README.md")).read()
    assert "predate" in text and "nm family" in text


# --------------------------------------------------------------------------------------------
# Event-batch epochs and the empty-window flag (docs/features/2026-12-26-reduction-baselines-launcher.md)
# --------------------------------------------------------------------------------------------

def edge_rows(graph):
    """[(u, v, label, time)] in graph.edges(keys=True) order."""
    return [(u, v, a["label"], a["time"]) for u, v, _, a in graph.edges(data=True, keys=True)]


def out_windows(out_root, day):
    nx_dir = os.path.join(os.path.dirname(find_one(out_root, "reduction_summary.json")), "nx", day)
    return {n: torch.load(os.path.join(nx_dir, n), weights_only=False) for n in sorted(os.listdir(nx_dir))}


def run_driver(tmp_root, edges_by_day, paths, technique, extra):
    from scripts.reduce_graphs_faust import parse_args, run
    src = os.path.join(tmp_root, "src"); out = os.path.join(tmp_root, "out")
    os.makedirs(src)
    build_root(src, edges_by_day, paths)
    argv = [DATASET, "--technique", technique, "--artifacts_dir", src, "--output_dir", out,
            "--splits", "train", "--node_paths", os.path.join(src, "node_to_paths.pkl")] + extra
    run(parse_args(argv))
    return src, out, json.load(open(find_one(out, "reduction_summary.json")))


def three_window_day():
    """One train day, three 60 s windows, repeats of the same keys across windows so that CPR and
    the other filters make cross-window decisions; a timestamp tie across the window boundary."""
    paths = {1: {"path": "/bin/app", "type": "subject"}, 2: {"path": "/bin/app", "type": "subject"},
             3: {"path": "/bin/other", "type": "subject"},
             10: {"path": "/usr/lib/libc.so.6", "type": "file"}, 11: {"path": "/usr/lib/libm.so.6", "type": "file"},
             12: {"path": "/tmp/out", "type": "file"}, 13: {"path": "/bin/app", "type": "file"},
             20: {"path": "1.1.1.1:1->2.2.2.2:80", "type": "netflow"}}
    ev = []
    for w in range(3):
        b = w * WIN
        ev += [(10, 1, "EVENT_READ", b + 1 * SEC), (10, 1, "EVENT_READ", b + 2 * SEC),
               (11, 1, "EVENT_READ", b + 3 * SEC), (1, 12, "EVENT_WRITE", b + 4 * SEC),
               (1, 12, "EVENT_WRITE", b + 5 * SEC), (10, 2, "EVENT_OPEN", b + 6 * SEC),
               (10, 2, "EVENT_OPEN", b + 7 * SEC), (20, 1, "EVENT_RECVFROM", b + 8 * SEC),
               (1, 20, "EVENT_CONNECT", b + 9 * SEC), (10, 3, "EVENT_READ", b + 59 * SEC)]
        if w == 0:
            ev += [(1, 2, "EVENT_CLONE", b + 10 * SEC), (13, 2, "EVENT_EXECUTE", b + 10 * SEC + 1),
                   (13, 3, "EVENT_EXECUTE", b + 11 * SEC)]
    ev.append((12, 3, "EVENT_READ", WIN))           # first event of window 2 shares t with nothing
    ev.append((10, 3, "EVENT_READ", 2 * WIN - 1))   # last event of window 2 ...
    ev.append((11, 3, "EVENT_READ", 2 * WIN))       # ... and window 3 starts at the boundary
    train_day = DATASET_DEFAULT_CONFIG[DATASET]["train_files"][0]
    return {train_day: ev}, paths, train_day


def concat_cpr_batches(windows, n_events):
    """Oracle for requirement 3 with cpr: the day's edges of all files in time order (file order on
    ties), cut every n_events rows, cpr() per batch; returns the kept (u, v, label, time) multiset."""
    rows = []
    for name in sorted(windows):
        g = windows[name]
        rs = edge_rows(g)
        rs_sorted = sorted(range(len(rs)), key=lambda i: rs[i][3])
        rows += [(rs[i], g.nodes[rs[i][0]]["node_type"], g.nodes[rs[i][1]]["node_type"]) for i in rs_sorted]
    order = sorted(range(len(rows)), key=lambda i: rows[i][0][3])  # stable
    rows = [rows[i] for i in order]
    kept = []
    step = n_events if n_events > 0 else len(rows)
    for lo in range(0, len(rows), step):
        batch = rows[lo:lo + step]
        w = F.WindowEdges(
            src=np.array([int(r[0][0]) for r in batch]), dst=np.array([int(r[0][1]) for r in batch]),
            etype=np.array([et(r[0][2]) for r in batch]), t=np.array([r[0][3] for r in batch]),
            src_ntype=np.array([ntype2id[r[1]] - 1 for r in batch]), dst_ntype=np.array([ntype2id[r[2]] - 1 for r in batch]),
            t_start=batch[0][0][3], t_end=batch[-1][0][3])
        keep, _ = F.cpr(w)
        kept += [r[0] for r, k in zip(batch, keep) if k]
    return sorted(kept)


@pytest.mark.parametrize("technique", ["cpr", "nodemerge", "pcar", "logapprox", "winnower", "dpr_fd", "dpr_sd"])
def test_epoch_zero_equals_reduce_window(tmp_path, technique):
    """Requirements 2 and 6: --epoch_events 0 writes exactly what reduce_window() decides per file."""
    from scripts.reduce_graphs_faust import reduce_window
    edges_by_day, paths, day = three_window_day()
    src, out, summ = run_driver(str(tmp_path), edges_by_day, paths, technique, ["--epoch_events", "0"])
    src_nx = os.path.join(src, "construction", DATASET, "construction", "h1", "nx", day)
    node_paths = {int(k): v for k, v in torch.load(os.path.join(src, "node_to_paths.pkl"), weights_only=False).items()}
    outs = out_windows(out, day)
    assert sorted(outs) == sorted(os.listdir(src_nx))
    n_files = 0
    for name, g_out in outs.items():
        g_in = torch.load(os.path.join(src_nx, name), weights_only=False)
        keep, _, _ = reduce_window(g_in, name, technique, None, node_paths,
                                   {"initial_stage_ns": 2 * SEC, "min_support": 3} if technique == "nodemerge" else None)
        expected = [r for r, k in zip(edge_rows(g_in), keep) if k]
        # masked_graph rebuilds the MultiDiGraph, so edge iteration follows networkx adjacency
        # order (as before the change): compare as multisets
        assert sorted(edge_rows(g_out)) == sorted(expected), name
        n_files += 1
    tr = summ["splits"]["train"]
    assert tr["epochs"] == n_files == tr["files"] == 3 and tr["empty_windows"] == 0


@pytest.mark.parametrize("n_events", [1, 7, 10, 23, 100000])
def test_epoch_batches_match_concatenated_cpr(tmp_path, n_events):
    """Requirement 3: with --epoch_events N the kept edges equal cpr() on the day's time-sorted
    stream cut every N rows, and every file keeps its edge order and attributes."""
    edges_by_day, paths, day = three_window_day()
    src, out, summ = run_driver(str(tmp_path), edges_by_day, paths, "cpr",
                                ["--epoch_events", str(n_events), "--allow_empty_windows"])
    src_nx = os.path.join(src, "construction", DATASET, "construction", "h1", "nx", day)
    ins = {n: torch.load(os.path.join(src_nx, n), weights_only=False) for n in os.listdir(src_nx)}
    outs = out_windows(out, day)
    kept = []
    for name, g_out in outs.items():
        rows_in, rows_out = edge_rows(ins[name]), edge_rows(g_out)
        from collections import Counter
        assert not (Counter(rows_out) - Counter(rows_in)), name   # every kept edge is an input edge, attributes intact
        kept += rows_out
        for n_id, attr in g_out.nodes(data=True):
            assert attr == ins[name].nodes[n_id]
    assert sorted(kept) == concat_cpr_batches(ins, n_events)
    tr = summ["splits"]["train"]
    n_rows = sum(g.number_of_edges() for g in ins.values())
    assert tr["epochs"] == (-(-n_rows // n_events))
    assert tr["edges_in"] == n_rows and tr["edges_kept"] == len(kept)


def test_epoch_batches_never_cross_a_day(tmp_path):
    """Requirement 1: the batch counter restarts per day (two days, N larger than one day)."""
    edges_by_day, paths, day = three_window_day()
    cfg = DATASET_DEFAULT_CONFIG[DATASET]
    day2 = cfg["train_files"][1]
    edges_by_day[day2] = list(edges_by_day[day])
    n_rows = len(edges_by_day[day])
    _, _, summ = run_driver(str(tmp_path), edges_by_day, paths, "cpr",
                            ["--epoch_events", str(n_rows + 5), "--allow_empty_windows"])
    tr = summ["splits"]["train"]
    assert tr["epochs"] == 2 and tr["files"] == 6
    # per day the same decisions: the kept count doubles
    _, _, one = run_driver(str(tmp_path / "one"), {day: edges_by_day[day]}, paths, "cpr",
                           ["--epoch_events", str(n_rows + 5), "--allow_empty_windows"])
    assert tr["edges_kept"] == 2 * one["splits"]["train"]["edges_kept"]


def test_empty_window_abort_and_flag(tmp_path):
    """Requirement 4: a file emptied by the technique aborts without the flag and is written
    empty and counted with it. Window 2 holds only a repeat of window 1's key under cpr."""
    paths = {1: {"path": "/bin/app", "type": "subject"}, 10: {"path": "/etc/passwd", "type": "file"}}
    day = DATASET_DEFAULT_CONFIG[DATASET]["train_files"][0]
    ev = [(10, 1, "EVENT_READ", 1 * SEC), (10, 1, "EVENT_READ", WIN + 1 * SEC), (10, 1, "EVENT_READ", 2 * WIN + 1 * SEC)]
    with pytest.raises(RuntimeError, match="empty"):
        run_driver(str(tmp_path / "abort"), {day: ev}, paths, "cpr", ["--epoch_events", "100000"])
    assert not os.path.exists(os.path.join(str(tmp_path / "abort"), "out", "construction", DATASET,
                                           "construction", "h1", "reduction_summary.json"))
    src, out, summ = run_driver(str(tmp_path / "flag"), {day: ev}, paths, "cpr",
                                ["--epoch_events", "100000", "--allow_empty_windows"])
    outs = out_windows(out, day)
    sizes = [g.number_of_edges() for _, g in sorted(outs.items())]
    assert sizes == [1, 0, 0]
    tr = summ["splits"]["train"]
    assert tr["empty_windows"] == 2 and tr["files"] == 3 and tr["edges_kept"] == 1
    assert summ["allow_empty_windows"] is True and summ["total"]["empty_windows"] == 2
    # per window (N=0) nothing is emptied: every window keeps its first read
    _, _, s0 = run_driver(str(tmp_path / "zero"), {day: ev}, paths, "cpr", ["--epoch_events", "0"])
    assert s0["splits"]["train"]["empty_windows"] == 0 and s0["splits"]["train"]["edges_kept"] == 3


def test_summary_fields_and_total(tmp_path):
    """Requirement 5: new per-split fields and the total block over the reduced splits."""
    edges_by_day, paths, day = three_window_day()
    cfg = DATASET_DEFAULT_CONFIG[DATASET]
    edges_by_day[cfg["val_files"][0]] = list(edges_by_day[day])
    from scripts.reduce_graphs_faust import parse_args, run
    src = str(tmp_path / "src"); out = str(tmp_path / "out")
    os.makedirs(src)
    build_root(src, edges_by_day, paths)
    run(parse_args([DATASET, "--technique", "pcar", "--artifacts_dir", src, "--output_dir", out,
                    "--splits", "train", "val", "--epoch_events", "10", "--allow_empty_windows"]))
    summ = json.load(open(find_one(out, "reduction_summary.json")))
    assert summ["epoch_events"] == 10 and summ["allow_empty_windows"] is True
    for sp in ("train", "val"):
        b = summ["splits"][sp]
        for k in ("epochs", "empty_windows", "nodes_reduction_pct", "bytes_reduction_pct", "edges_in", "edges_kept",
                  "reduction_pct", "bytes_in", "bytes_out", "nodes_before", "nodes_after", "nodes_removed", "seconds"):
            assert k in b, (sp, k)
        assert abs(b["bytes_reduction_pct"] - 100.0 * (b["bytes_in"] - b["bytes_out"]) / b["bytes_in"]) < 1e-9
        assert abs(b["nodes_reduction_pct"] - 100.0 * b["nodes_removed"] / b["nodes_before"]) < 1e-9
        assert "epochs_with_removals" in b["technique_totals"] and "windows_with_removals" not in b["technique_totals"]
    tot = summ["total"]
    assert tot["splits"] == ["train", "val"]
    for k in ("files", "epochs", "empty_windows", "edges_in", "edges_kept", "bytes_in", "bytes_out"):
        assert tot[k] == summ["splits"]["train"][k] + summ["splits"]["val"][k], k
    assert tot["edges_removed"] == tot["edges_in"] - tot["edges_kept"]
    assert abs(tot["reduction_pct"] - 100.0 * tot["edges_removed"] / tot["edges_in"]) < 1e-9
    # the same nodes appear on both days, so the union is one day's node set
    assert tot["nodes_before"] == summ["splits"]["train"]["nodes_before"]
    assert tot["nodes_removed"] == tot["nodes_before"] - tot["nodes_after"]
    assert abs(tot["bytes_reduction_pct"] - 100.0 * (tot["bytes_in"] - tot["bytes_out"]) / tot["bytes_in"]) < 1e-9
    assert tot["seconds"] >= 0


def test_epoch_flag_validation():
    from scripts.reduce_graphs_faust import parse_args, run
    a = parse_args([DATASET, "--technique", "cpr"])
    assert a.epoch_events == 100000 and a.allow_empty_windows is False
    with pytest.raises(ValueError, match="epoch_events"):
        run(parse_args([DATASET, "--technique", "cpr", "--epoch_events", "-1", "--artifacts_dir", "/nonexistent"]))


def test_02_prep_passes_epoch_zero():
    """Requirement 7."""
    text = open(os.path.join(REPO, "jobs", "pids_tdf_clearscope", "02_prep.sh")).read()
    line = [l for l in text.splitlines() if "reduce_graphs_faust.py" in l or "--epoch_events" in l]
    assert any("--epoch_events 0" in l for l in line), line


def test_reduction_launcher(tmp_path):
    """Requirement 8: task decode, dataset guard, shebang, absolute source, skip and clean branches,
    exact driver arguments (python replaced by a recording stub on PATH)."""
    jobs = os.path.join(REPO, "jobs", "reduction")
    launcher = os.path.join(jobs, "01_reduce.sh")
    assert open(launcher).readline().rstrip() == "#!/bin/bash -l"
    text = open(launcher).read()
    assert "/depot/antoniob/data/lin1736/tpr/jobs/reduction}/common.sh" in text and "$0" not in text
    for f in ("common.sh", "01_reduce.sh"):
        subprocess.run(["bash", "-n", os.path.join(jobs, f)], check=True)
    pids = str(tmp_path / "pids")
    os.makedirs(os.path.join(pids, "tdf_exp", "prep", "kairos_unfused"))
    env = {**os.environ, "PIDS": pids, "RED_JOBS": jobs}
    # decode for every task
    dec = subprocess.run(["bash", "-c", f"source {jobs}/common.sh; for i in 0 1 2 3 4 5 6 7; do decode_task $i; echo $TECH $OUT; done; "
                          "decode_task 8 && echo BAD; unfused_root CADETS_E3 && echo BAD2; exit 0"],
                         env=env, capture_output=True, text=True)
    lines = dec.stdout.strip().splitlines()
    assert lines == [f"{t} {pids}/red_exp/CLEARSCOPE_E3/{t}" for t in
                     ("cpr", "nodemerge", "pcar", "logapprox", "winnower", "dpr_fd", "dpr_sd", "fused")], dec.stdout
    assert "BAD" not in dec.stdout and "no unfused construction root for CADETS_E3" in dec.stderr
    # stub python that records its arguments
    # the launcher's activate_env puts $PIDS/.venv/bin first on PATH, so the stub lives there
    stub = tmp_path / "pids" / ".venv" / "bin"; stub.mkdir(parents=True)
    rec = tmp_path / "args.txt"
    (stub / "python").write_text("#!/bin/bash\necho \"$@\" > " + str(rec) + "\necho PWD=$PWD >> " + str(rec) + "\nexit 0\n")
    os.chmod(stub / "python", 0o755)
    env2 = {**env, "SLURM_ARRAY_TASK_ID": "3"}
    r = subprocess.run(["bash", launcher], env=env2, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    args = rec.read_text().splitlines()
    assert args[0] == (f"scripts/reduce_graphs_faust.py CLEARSCOPE_E3 --technique logapprox --artifacts_dir "
                       f"{pids}/tdf_exp/prep/kairos_unfused --output_dir {pids}/red_exp/CLEARSCOPE_E3/logapprox "
                       f"--splits train val test --epoch_events 100000 --allow_empty_windows"), args
    assert args[1] == f"PWD={pids}"
    assert "technique=logapprox" in r.stdout
    # skip branch: an existing summary under the output root
    sm = os.path.join(pids, "red_exp", "CLEARSCOPE_E3", "logapprox", "construction", "CLEARSCOPE_E3", "construction", "h1")
    os.makedirs(sm)
    open(os.path.join(sm, "reduction_summary.json"), "w").write("{}")
    rec.unlink()
    r = subprocess.run(["bash", launcher], env=env2, capture_output=True, text=True)
    assert r.returncode == 0 and "[skip] logapprox" in r.stdout and not rec.exists()
    # clean branch: output without a summary (a preempted task) is removed before the driver runs
    os.unlink(os.path.join(sm, "reduction_summary.json"))
    partial = os.path.join(sm, "nx", "graph_1")
    os.makedirs(partial)
    open(os.path.join(partial, "w1"), "w").write("x")
    r = subprocess.run(["bash", launcher], env=env2, capture_output=True, text=True)
    assert r.returncode == 0 and "[clean] logapprox" in r.stdout, r.stdout + r.stderr
    assert not os.path.exists(os.path.join(pids, "red_exp", "CLEARSCOPE_E3", "logapprox")) and rec.exists()
    rec.unlink()
    # unknown dataset fails before anything runs
    r = subprocess.run(["bash", launcher], env={**env2, "RED_DATASET": "CADETS_E3"}, capture_output=True, text=True)
    assert r.returncode != 0 and "no unfused construction root" in r.stderr and not rec.exists()


# ---------------------------------------------------------------------------------------------
# PIDSMaker edge fusion
# ---------------------------------------------------------------------------------------------

def pidsmaker_fuse(events):
    """Transcription of gen_edge_fused_tw's fuse_edge branch: per (src, dst) pair, events sorted by
    time, the first event of every run of equal labels is kept. Returns the kept events as a set of
    (u, v, label, t) tuples (the test events have distinct timestamps)."""
    by_pair = defaultdict(list)
    for u, v, label, t in events:
        by_pair[(u, v)].append((t, label))
    kept = set()
    for (u, v), data in by_pair.items():
        data = sorted(data, key=lambda x: x[0])
        current = None
        for t, label in data:
            if label != current:
                kept.add((u, v, label, t))
                current = label
    return kept


def test_fused_hand_case():
    nt = {1: SUB, 10: FIL, 20: NET, 2: SUB}
    ev = [
        (1, 10, "EVENT_READ", 1), (1, 10, "EVENT_READ", 2), (1, 10, "EVENT_WRITE", 3),
        (1, 10, "EVENT_READ", 4), (1, 10, "EVENT_READ", 5),      # pair (1,10): R R W R R -> R W R
        (10, 1, "EVENT_READ", 6),                                 # reversed pair is its own pair
        (2, 20, "EVENT_SENDTO", 7), (2, 20, "EVENT_SENDTO", 8),   # -> one SENDTO
        (1, 2, "EVENT_CLONE", 9),
    ]
    w, sorted_ev = make_window(ev, nt)
    keep, stats = F.fused(w)
    kept = {sorted_ev[i] for i in np.flatnonzero(keep)}
    assert kept == {(1, 10, "EVENT_READ", 1), (1, 10, "EVENT_WRITE", 3), (1, 10, "EVENT_READ", 4),
                    (10, 1, "EVENT_READ", 6), (2, 20, "EVENT_SENDTO", 7), (1, 2, "EVENT_CLONE", 9)}
    assert stats["edges_in"] == 9 and stats["edges_kept"] == 6 and stats["fused_away"] == 3
    assert stats["pairs"] == 4 and stats["runs_kept"] == 6
    assert stats["removed_per_etype"] == {et("EVENT_READ"): 2, et("EVENT_SENDTO"): 1}


def test_fused_matches_pidsmaker_on_random_windows():
    rng = random.Random(7)
    for _ in range(30):
        w, ev, _nt = random_window(rng, n_events=rng.randint(0, 120), span_s=20)
        keep, stats = F.fused(w)
        kept = {ev[i] for i in np.flatnonzero(keep)}
        assert kept == pidsmaker_fuse(ev)
        assert stats["edges_kept"] == len(kept)
        # every pair keeps at least one edge, so no node disappears
        assert {(e[0], e[1]) for e in kept} == {(e[0], e[1]) for e in ev}


def test_fused_is_dispatched_by_the_driver():
    from scripts.reduce_graphs_faust import TECHNIQUES, apply_technique
    assert "fused" in TECHNIQUES
    w, ev, _nt = random_window(random.Random(3), n_events=50)
    keep, removed, stats = apply_technique(w, "fused")
    assert removed == set() and {ev[i] for i in np.flatnonzero(keep)} == pidsmaker_fuse(ev)
