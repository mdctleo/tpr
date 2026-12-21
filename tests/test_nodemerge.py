"""Spec-first brute-force oracle tests for the offline NodeMerge reduction.

The oracle in this file is written from the NodeMerge paper (Tang et al.,
CCS 2018, Sec. 5-8) and the offline spec, independently of the code under
test.  It enumerates every itemset per application, keeps the closed
frequent ones, applies Eq. 1 and the greedy selection, matches templates
against the subjects' initial-stage rows and derives the expected kept edge
multiset per window.  The implementation is compared at two levels:

  (a) unit: ``window_from_graph`` -> ``NodeMergeLearner`` / ``nodemerge``
  (b) end to end: ``run(parse_args([...]))`` and the files it writes

plus the standalone audit script ``scripts/audit_nodemerge.py``.

Run with
  cd /ws && <python> -m pytest tests/test_nodemerge.py -q -p no:cacheprovider
"""

import itertools
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pidsmaker.config.config import DATASET_DEFAULT_CONFIG  # noqa: E402
from pidsmaker.utils.dataset_utils import rel2id_darpa_tc  # noqa: E402
from pidsmaker.utils.utils import ns_time_to_datetime_US  # noqa: E402

DATASET = "CLEARSCOPE_E3"
SEC = 10**9
WIN = 60 * SEC
BASE = 1_522_800_000 * SEC
ACCESS = {"EVENT_READ", "EVENT_OPEN", "EVENT_EXECUTE", "EVENT_RECVFROM", "EVENT_RECVMSG"}
WRITES = {"EVENT_WRITE", "EVENT_SENDTO", "EVENT_SENDMSG", "EVENT_CONNECT"}
UNKNOWN = "<unknown>"

_cfg = DATASET_DEFAULT_CONFIG[DATASET]
DAY_SPLIT = {}
for _split, _key in (("train", "train_files"), ("val", "val_files"), ("test", "test_files")):
    for _d in _cfg[_key]:
        DAY_SPLIT[_d] = _split


def day_num(day):
    return int(day.split("_")[1])


def day_base(k):
    return BASE + k * 86400 * SEC


def etype_of(label):
    return rel2id_darpa_tc[label] - 1


def window_name(w0):
    return f"{ns_time_to_datetime_US(w0)}~{ns_time_to_datetime_US(w0 + WIN)}"


# --------------------------------------------------------------------------
# scenario description and fixture builder
# --------------------------------------------------------------------------


class Scenario:
    """paths: {int id: {"path","type"[,"cmd"]}}; edges: {day: [(u, v, label, t)]}."""

    def __init__(self, paths):
        self.paths = dict(paths)
        self.edges = defaultdict(list)

    def add(self, day, u, v, label, t):
        assert u in self.paths and v in self.paths, (u, v)
        assert label in rel2id_darpa_tc, label
        self.edges[day].append((u, v, label, int(t)))

    def ntype(self, n):
        return self.paths[n]["type"]

    def path(self, n):
        return self.paths[n]["path"]

    def application(self, s):
        p = self.paths[s].get("path")
        if p in (None, "None", ""):
            p = self.paths[s].get("cmd")
        if p in (None, "None", ""):
            return UNKNOWN
        return p

    def windows(self, day):
        """{window file name: [(u, v, label, t)]} for one day, sorted by name."""
        base = day_base(day_num(day))
        out = defaultdict(list)
        for u, v, label, t in self.edges[day]:
            w = (t - base) // WIN
            assert 0 <= w < 1440, (day, t)
            out[window_name(base + w * WIN)].append((u, v, label, t))
        return dict(sorted(out.items()))

    def build(self, root):
        """Write the synthetic construction root. Returns (hash_dir, node_paths_pkl)."""
        hdir = os.path.join(root, "construction", DATASET, "construction", "h1")
        os.makedirs(hdir)
        for day in self.edges:
            ddir = os.path.join(hdir, "nx", day)
            os.makedirs(ddir, exist_ok=True)
            for name, edges in self.windows(day).items():
                g = nx.MultiDiGraph()
                for u, v, label, t in edges:
                    for n in (u, v):
                        if str(n) not in g:
                            g.add_node(str(n), node_type=self.ntype(n), label=self.path(n))
                    g.add_edge(str(u), str(v), label=label, time=int(t))
                torch.save(g, os.path.join(ddir, name))
        i2m = {str(k): [v["type"], v["path"]] for k, v in self.paths.items()}
        os.makedirs(os.path.join(hdir, "indexid2msg"))
        torch.save(i2m, os.path.join(hdir, "indexid2msg", "indexid2msg.pkl"))
        with open(os.path.join(hdir, "done.txt"), "w") as f:
            f.write("Task done")
        np_pkl = os.path.join(root, "node_to_paths.pkl")
        torch.save(self.paths, np_pkl)  # the repo's node_to_paths cache is torch-serialized
        return hdir, np_pkl


# --------------------------------------------------------------------------
# brute-force oracle
# --------------------------------------------------------------------------


def brute_closed(rows, min_support):
    """All closed itemsets with support >= min_support (any size >= 1)."""
    items = sorted(set().union(*rows)) if rows else []
    freq = {}
    for n in range(1, len(items) + 1):
        for combo in itertools.combinations(items, n):
            s = frozenset(combo)
            sup = sum(1 for r in rows if s <= r)
            if sup >= min_support:
                freq[s] = sup
    closed = {}
    for s, sup in freq.items():
        if not any(s < o and sup == osup for o, osup in freq.items()):
            closed[s] = sup
    return closed


def score(sup, size):
    return sup * size - size - sup


def brute_templates(rows, min_support):
    """Greedy selection over closed frequent itemsets of size >= 2 with score > 0."""
    closed = brute_closed(rows, min_support)
    cands = [(s, sup) for s, sup in closed.items() if len(s) >= 2 and score(sup, len(s)) > 0]
    cands.sort(key=lambda c: (-score(c[1], len(c[0])), -c[1], -len(c[0]), tuple(sorted(c[0]))))
    picked = []
    used = set()
    for s, sup in cands:
        if s & used:
            continue
        picked.append({"files": s, "support": sup, "score": score(sup, len(s))})
        used |= s
    return picked


class Oracle:
    def __init__(self, sc, splits, copy_splits=(), stage_s=2.0, min_support=3):
        self.sc = sc
        self.splits = tuple(splits)
        self.copy_splits = tuple(copy_splits)
        self.stage = int(stage_s * SEC)
        self.min_support = min_support
        processed = [
            d for d in sc.edges if DAY_SPLIT[d] in set(self.splits) | set(self.copy_splits)
        ]
        self.days = sorted(processed, key=day_num)
        self._compute()

    def _compute(self):
        sc = self.sc
        stream = []  # chronological stream of (day, u, v, label, t)
        for day in self.days:
            for name, edges in sc.windows(day).items():
                for e in sorted(edges, key=lambda e: e[3]):
                    stream.append((day,) + e)

        self.first_write = {}
        self.t0 = {}
        self.subject_day = {}
        for day, u, v, label, t in stream:
            if sc.ntype(u) == "subject" and sc.ntype(v) == "file" and label in WRITES:
                if v not in self.first_write or t < self.first_write[v]:
                    self.first_write[v] = t
            if label == "EVENT_CLONE" and sc.ntype(u) == "subject" and sc.ntype(v) == "subject":
                if v not in self.t0 or t < self.t0[v]:
                    self.t0[v] = t
                    self.subject_day[v] = day

        def mergeable(f, t):
            return f not in self.first_write or t < self.first_write[f]

        def is_access(u, v, label):
            return sc.ntype(u) == "file" and sc.ntype(v) == "subject" and label in ACCESS

        self.stage_edges = defaultdict(list)  # s -> [(t, file, label)]
        for day, u, v, label, t in stream:
            if is_access(u, v, label) and v in self.t0:
                if self.t0[v] <= t <= self.t0[v] + self.stage and mergeable(u, t):
                    self.stage_edges[v].append((t, u, label))

        self.rows = {}  # s -> frozenset(paths)
        for s in self.t0:
            self.rows[s] = frozenset(sc.path(f) for _, f, _ in self.stage_edges[s])

        learn_rows = defaultdict(list)
        for s, row in self.rows.items():
            split = DAY_SPLIT[self.subject_day[s]]
            app = sc.application(s)
            if split in ("train", "val") and split in self.splits and app != UNKNOWN and len(row) >= 2:
                learn_rows[app].append(row)
        self.templates = {app: brute_templates(rows, self.min_support) for app, rows in learn_rows.items()}
        self.templates = {a: t for a, t in self.templates.items() if t}

        self.matches = []  # (s, app, files, split, t0, rep(t, file, etype), n_merged, n_dropped)
        self.drop = defaultdict(set)  # s -> {(t, file, etype)}
        for s, row in self.rows.items():
            split = DAY_SPLIT[self.subject_day[s]]
            app = sc.application(s)
            if split not in self.splits or app == UNKNOWN:
                continue
            for tpl in self.templates.get(app, []):
                if not tpl["files"] <= row:
                    continue
                merged = [(t, f, etype_of(l)) for t, f, l in self.stage_edges[s] if sc.path(f) in tpl["files"]]
                rep = min(merged)
                dropped = {e for e in merged if e != rep}
                self.drop[s] |= dropped
                self.matches.append(
                    (s, app, tpl["files"], split, self.t0[s], rep, len(merged), len(dropped))
                )
        self.matched_subjects = {m[0] for m in self.matches}

    def is_dropped(self, u, v, label, t):
        return v in self.drop and (t, u, etype_of(label)) in self.drop[v]

    def kept(self, day):
        """{window name: Counter of (str u, str v, label, t)} for one processed day."""
        out = {}
        copied = DAY_SPLIT[day] in self.copy_splits
        for name, edges in self.sc.windows(day).items():
            c = Counter()
            for u, v, label, t in edges:
                if copied or not self.is_dropped(u, v, label, t):
                    c[(str(u), str(v), label, t)] += 1
            out[name] = c
        return out

    def expect_empty_window(self):
        for day in self.days:
            if DAY_SPLIT[day] in self.copy_splits:
                continue
            for name, c in self.kept(day).items():
                if sum(c.values()) == 0:
                    return True
        return False

    def summary(self):
        """split -> (edges_in, edges_kept, nodes_removed_sum, nodes_removed_union)."""
        out = {}
        for day in self.days:
            split = DAY_SPLIT[day]
            ein = ekept = nrem = 0
            n_in, n_out = set(), set()
            kept = self.kept(day)
            for name, edges in self.sc.windows(day).items():
                ein += len(edges)
                ekept += sum(kept[name].values())
                src_nodes = {str(x) for e in edges for x in e[:2]}
                out_nodes = {x for e in kept[name] for x in e[:2]}
                nrem += len(src_nodes) - len(out_nodes)
                n_in |= src_nodes
                n_out |= out_nodes
            a, b, c, d = out.get(split, (0, 0, 0, (set(), set())))
            out[split] = (a + ein, b + ekept, c + nrem, (d[0] | n_in, d[1] | n_out))
        return {s: (a, b, c, len(d[0]) - len(d[1])) for s, (a, b, c, d) in out.items()}

    def surviving_nodes(self):
        nodes = set()
        for day in self.days:
            for c in self.kept(day).values():
                nodes |= {x for e in c for x in e[:2]}
        return nodes


# --------------------------------------------------------------------------
# scenarios
# --------------------------------------------------------------------------

F = {  # file ids -> paths
    1: "/lib/a.so", 2: "/lib/b.so", 3: "/etc/c.cfg", 4: "/tmp/w.txt", 5: "/lib/e.so",
    6: "/lib/f.so", 7: "/lib/g.so", 8: "/lib/h.so", 9: "/lib/i.so", 10: "/etc/d.cfg",
    11: "/x1", 12: "/x2", 13: "/x3", 14: "/x4", 15: "/lib/t1.so", 16: "/lib/t2.so",
    17: "/p", 18: "/q", 19: "/r", 20: "/s", 21: "/u", 22: "/v", 23: "/m", 24: "/n",
    25: "/y1", 26: "/y2", 27: "/y3",
}
A, B_CMD, C, V = "/bin/app", "sh -c foo", "/bin/c", "/bin/valapp"


def base_paths():
    paths = {k: {"path": p, "type": "file"} for k, p in F.items()}
    paths[500] = {"path": "1.2.3.4:1->5.6.7.8:9", "type": "netflow"}
    paths[99] = {"path": "/init", "type": "subject", "cmd": "init"}
    return paths


def main_scenario():
    """The rich scenario covering most required cases (see test names)."""
    paths = base_paths()
    for s in list(range(100, 112)) + list(range(131, 135)):
        paths[s] = {"path": A, "type": "subject", "cmd": "app -x"}
    for s in list(range(200, 204)) + [130]:
        paths[s] = {"path": "None", "type": "subject", "cmd": B_CMD}
    for s in range(140, 144):
        paths[s] = {"path": C, "type": "subject", "cmd": "c"}
    for s in range(120, 124):
        paths[s] = {"path": V, "type": "subject", "cmd": "valapp"}
    sc = Scenario(paths)
    D2, D3, D11 = day_base(2), day_base(3), day_base(11)

    # ---- train day graph_3
    sc.add("graph_3", 99, 4, "EVENT_WRITE", D3)  # w written before any read
    sc.add("graph_3", 99, 1, "EVENT_CLONE", D3)  # CLONE subject->file is not a write
    sc.add("graph_3", 99, 7, "EVENT_SENDTO", D3 + 500 * SEC)  # g written (SENDTO is a write)
    sc.add("graph_3", 99, 3, "EVENT_WRITE", D3 + 100 * SEC)  # c written on day 3
    for k, s in enumerate(range(100, 105)):
        ts = D3 + k * 10 * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_3", 1, s, "EVENT_READ", ts + SEC // 10)  # representative
        sc.add("graph_3", 2, s, "EVENT_OPEN", ts + 2 * SEC // 10)
        sc.add("graph_3", 2, s, "EVENT_READ", ts + 3 * SEC // 10)
        sc.add("graph_3", 7, s, "EVENT_EXECUTE", ts + 4 * SEC // 10)
        sc.add("graph_3", 4, s, "EVENT_READ", ts + 5 * SEC // 10)  # w: written -> kept
        sc.add("graph_3", 500, s, "EVENT_READ", ts + 6 * SEC // 10)  # netflow -> kept
        sc.add("graph_3", s, 4, "EVENT_WRITE", ts + 7 * SEC // 10)  # write -> kept
        sc.add("graph_3", 1, s, "EVENT_READ", ts + 5 * SEC)  # outside stage -> kept
    # 100: boundary accesses
    sc.add("graph_3", 1, 100, "EVENT_READ", D3 + 2 * SEC)  # exactly t0+stage -> merged
    sc.add("graph_3", 2, 100, "EVENT_READ", D3 + 2 * SEC + 1)  # t0+stage+1ns -> kept
    # 102: identical duplicates of the representative (kept) and of a dropped edge (dropped)
    sc.add("graph_3", 1, 102, "EVENT_READ", D3 + 20 * SEC + SEC // 10)
    sc.add("graph_3", 7, 102, "EVENT_EXECUTE", D3 + 20 * SEC + 4 * SEC // 10)
    # 103: access before t0 -> outside the stage -> kept
    sc.add("graph_3", 1, 103, "EVENT_READ", D3 + 30 * SEC - SEC // 2)
    # 105: stage spans two windows
    ts = D3 + 59 * SEC
    sc.add("graph_3", 99, 105, "EVENT_CLONE", ts)
    sc.add("graph_3", 1, 105, "EVENT_READ", ts + SEC // 10)
    sc.add("graph_3", 2, 105, "EVENT_OPEN", ts + 11 * SEC // 10)
    sc.add("graph_3", 7, 105, "EVENT_READ", ts + 15 * SEC // 10)
    # 106, 107: start after g's first write -> row {a,b} -> no match -> all kept
    for k, s in enumerate((106, 107)):
        ts = D3 + (600 + 10 * k) * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_3", 1, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_3", 2, s, "EVENT_READ", ts + 2 * SEC // 10)
        sc.add("graph_3", 7, s, "EVENT_READ", ts + 3 * SEC // 10)
    # 108: proper superset of the template
    ts = D3 + 80 * SEC
    sc.add("graph_3", 99, 108, "EVENT_CLONE", ts)
    for k, f in enumerate((1, 2, 7, 3, 5)):
        sc.add("graph_3", f, 108, "EVENT_READ", ts + (k + 1) * SEC // 10)
    # 109: no CLONE observed
    ts = D3 + 700 * SEC
    for k, f in enumerate((1, 2, 7)):
        sc.add("graph_3", f, 109, "EVENT_READ", ts + (k + 1) * SEC // 10)
    # 110, 111: pattern {h,i} with support 2 < 3
    for k, s in enumerate((110, 111)):
        ts = D3 + (300 + 10 * k) * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_3", 8, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_3", 9, s, "EVENT_READ", ts + 2 * SEC // 10)
    # app B (path None, grouped by cmd): {e,f}
    for k, s in enumerate(range(200, 204)):
        ts = D3 + (400 + 10 * k) * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_3", 5, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_3", 6, s, "EVENT_READ", ts + 2 * SEC // 10)
    # app C: only a single shared file -> no size-1 template
    for k, s in enumerate(range(140, 144)):
        ts = D3 + (800 + 10 * k) * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_3", 5, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_3", 11 + k, s, "EVENT_READ", ts + 2 * SEC // 10)
    # app V on train day, after c's first write -> row {d} -> nothing
    ts = D3 + 200 * SEC
    sc.add("graph_3", 99, 123, "EVENT_CLONE", ts)
    sc.add("graph_3", 3, 123, "EVENT_READ", ts + SEC // 10)
    sc.add("graph_3", 10, 123, "EVENT_READ", ts + 2 * SEC // 10)

    # ---- val day graph_2 (earlier): c read before its day-3 write is mergeable
    for k, s in enumerate(range(120, 123)):
        ts = D2 + 10 * k * SEC
        sc.add("graph_2", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_2", 3, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_2", 10, s, "EVENT_READ", ts + 2 * SEC // 10)

    # ---- test day graph_11: app-B instance 130 matches {e,f}; c (written on day 3) is noise
    ts = D11
    sc.add("graph_11", 99, 130, "EVENT_CLONE", ts)
    for k, f in enumerate((5, 6, 3)):
        sc.add("graph_11", f, 130, "EVENT_READ", ts + (k + 1) * SEC // 10)
    for k, s in enumerate(range(131, 135)):  # test-only pattern {t1,t2}
        ts = D11 + (100 + 10 * k) * SEC
        sc.add("graph_11", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_11", 15, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_11", 16, s, "EVENT_READ", ts + 2 * SEC // 10)
    return sc


def overlap_scenario():
    """Overlapping candidates: score, then support, then sorted files."""
    paths = base_paths()
    O1, O2 = "/bin/o1", "/bin/o2"
    for s in range(300, 311):
        paths[s] = {"path": O1, "type": "subject"}
    for s in range(320, 326):
        paths[s] = {"path": O2, "type": "subject"}
    sc = Scenario(paths)
    D3 = day_base(3)
    k = 0

    def inst(s, files):
        nonlocal k
        ts = D3 + 10 * k * SEC
        k += 1
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        for j, f in enumerate(files):
            sc.add("graph_3", f, s, "EVENT_READ", ts + (j + 1) * SEC // 10)

    # O1: 5x{p,q} (score 3), 3x{q,r,s} (score 3, lower support -> loses), 3x{u,v} (disjoint)
    for s in range(300, 305):
        inst(s, (17, 18))
    for s in range(305, 308):
        inst(s, (18, 19, 20))
    for s in range(308, 311):
        inst(s, (21, 22))
    # O2: 3x{p,q} vs 3x{q,r}: same score/support/size -> sorted files -> {p,q}
    for s in range(320, 323):
        inst(s, (17, 18))
    for s in range(323, 326):
        inst(s, (18, 19))
    return sc


def score_filter_scenario():
    """At min_support 2: 2x{m,n} has score 0 (no template), 2x{y1,y2,y3} has score 1."""
    paths = base_paths()
    for s in (400, 401):
        paths[s] = {"path": "/bin/z", "type": "subject"}
    for s in (410, 411):
        paths[s] = {"path": "/bin/y", "type": "subject"}
    sc = Scenario(paths)
    D3 = day_base(3)
    for k, s in enumerate((400, 401)):
        ts = D3 + 10 * k * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_3", 23, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_3", 24, s, "EVENT_READ", ts + 2 * SEC // 10)
    for k, s in enumerate((410, 411)):
        ts = D3 + (100 + 10 * k) * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        for j, f in enumerate((25, 26, 27)):
            sc.add("graph_3", f, s, "EVENT_READ", ts + (j + 1) * SEC // 10)
    return sc


def tie_scenario():
    """Representative tie: files 9 and 10 read at the same ns -> lower int file id (9) wins."""
    paths = base_paths()
    for s in range(700, 703):
        paths[s] = {"path": "/bin/tie", "type": "subject"}
    sc = Scenario(paths)
    D3 = day_base(3)
    for k, s in enumerate(range(700, 703)):
        ts = D3 + 10 * k * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_3", 10, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_3", 9, s, "EVENT_READ", ts + SEC // 10)
        sc.add("graph_3", 9, s, "EVENT_OPEN", ts + SEC // 10)  # same t and file, lower etype (OPEN=2 < READ=3)
    return sc


def empty_window_scenario():
    """Second window of each instance contains only a non-representative merged read."""
    paths = base_paths()
    for s in range(600, 603):
        paths[s] = {"path": "/bin/e", "type": "subject"}
    sc = Scenario(paths)
    D3 = day_base(3)
    for k, s in enumerate(range(600, 603)):
        ts = D3 + (120 * k + 59) * SEC
        sc.add("graph_3", 99, s, "EVENT_CLONE", ts)
        sc.add("graph_3", 17, s, "EVENT_READ", ts + SEC // 2)  # 59.5 s, window 2k
        sc.add("graph_3", 18, s, "EVENT_READ", ts + 12 * SEC // 10)  # 60.2 s, window 2k+1 alone
    return sc


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

PY = sys.executable
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cli_args(root, out, np_pkl, splits, copy_splits=(), stage_s=2.0, min_support=3):
    args = [DATASET, "--technique", "nodemerge", "--artifacts_dir", root, "--output_dir", out,
            "--splits", *splits, "--node_paths", np_pkl,
            "--nm_initial_stage_s", str(stage_s), "--nm_min_support", str(min_support)]
    if copy_splits:
        args += ["--copy_splits", *copy_splits]
    return args


def find_one(root, name):
    hits = []
    for d, _, files in os.walk(root):
        if name in files:
            hits.append(os.path.join(d, name))
    assert len(hits) == 1, (name, hits)
    return hits[0]


def out_windows(root):
    """{day: {window name: path}} of every graph_*/ window under root."""
    out = defaultdict(dict)
    for d, dirs, files in os.walk(root):
        if os.path.basename(os.path.dirname(d)) == "nx" and os.path.basename(d).startswith("graph_"):
            for f in files:
                out[os.path.basename(d)][f] = os.path.join(d, f)
    return dict(out)


def graph_edges(g):
    return Counter((str(u), str(v), d["label"], int(d["time"])) for u, v, d in g.edges(data=True))


def tpl_key(files, support, sc):
    return (frozenset(files), int(support), int(sc))


def check_run_output(sc, orc, root, out, np_pkl):
    """Compare everything run() wrote with the oracle."""
    src_w = out_windows(os.path.join(root, "construction"))
    red_w = out_windows(out)
    assert set(red_w) == set(orc.days), (set(red_w), orc.days)
    surviving = set()
    for day in orc.days:
        exp = orc.kept(day)
        assert set(red_w[day]) == set(exp), day
        for name, c in exp.items():
            if DAY_SPLIT[day] in orc.copy_splits:
                with open(src_w[day][name], "rb") as a, open(red_w[day][name], "rb") as b:
                    assert a.read() == b.read(), (day, name, "not byte-identical")
            g = torch.load(red_w[day][name])
            assert graph_edges(g) == c, (day, name)
            nodes = {x for e in c for x in e[:2]}
            assert set(map(str, g.nodes)) == nodes, (day, name)
            for n, d in g.nodes(data=True):
                assert d["node_type"] == sc.ntype(int(n)) and d["label"] == sc.path(int(n))
            surviving |= nodes
    assert surviving == orc.surviving_nodes()

    i2m = torch.load(find_one(out, "indexid2msg.pkl"))
    assert set(map(str, i2m)) == surviving
    for n in surviving:
        assert i2m[n if n in i2m else int(n)] == [sc.ntype(int(n)), sc.path(int(n))]

    s2n = torch.load(find_one(out, "split2nodes.pkl"))
    assert isinstance(s2n, dict)
    all_s2n = set()
    for split, nodes in s2n.items():
        nodes = set(map(str, nodes))
        assert nodes <= surviving, split
        all_s2n |= nodes
    assert all_s2n == surviving

    with open(find_one(out, "reduction_summary.json")) as f:
        summ = json.load(f)
    assert "nodemerge" in summ
    exp_summary = orc.summary()
    assert set(summ["splits"]) >= set(exp_summary)
    for split, (ein, ekept, nrem_sum, nrem_union) in exp_summary.items():
        s = summ["splits"][split]
        assert s["edges_in"] == ein, split
        assert s["edges_kept"] == ekept, split
        assert abs(s["reduction_pct"] - 100.0 * (1 - ekept / ein)) < 1e-6, split
        assert s["nodes_removed"] in (nrem_sum, nrem_union), (split, s["nodes_removed"], nrem_sum, nrem_union)
        assert bool(s["reduced"]) == (split in orc.splits and split not in orc.copy_splits), split

    with open(find_one(out, "nodemerge_templates.json")) as f:
        tj = json.load(f)
    for key in ("params", "stats", "templates", "matches", "learning_seconds", "node_paths_source"):
        assert key in tj, key
    got_t = {app: {tpl_key(t["files"], t["support"], t["score"]) for t in lst} for app, lst in tj["templates"].items() if lst}
    exp_t = {app: {tpl_key(t["files"], t["support"], t["score"]) for t in lst} for app, lst in orc.templates.items()}
    assert got_t == exp_t
    for lst in tj["templates"].values():
        for t in lst:
            assert len(t["files"]) >= 2 and t["score"] > 0
            assert t["score"] == score(t["support"], len(t["files"]))

    got_m = set()
    merged_mode = set()
    for m in tj["matches"]:
        tpl = m["template"]
        files = frozenset(tj["templates"][m["app"]][tpl]["files"]) if isinstance(tpl, int) else frozenset(tpl)
        rep = tuple(int(x) for x in m["representative"])
        got_m.add((int(m["subject"]), m["app"], files, m["split"], int(m["t0"]), rep))
        exp = [x for x in orc.matches if x[0] == int(m["subject"]) and x[2] == files]
        assert len(exp) == 1, m
        if int(m["merged"]) == exp[0][6]:
            merged_mode.add("all")
        if int(m["merged"]) == exp[0][7]:
            merged_mode.add("dropped")
        assert int(m["merged"]) in (exp[0][6], exp[0][7]), (m, exp)
    assert got_m == {(s, app, files, split, t0, rep) for s, app, files, split, t0, rep, _, _ in orc.matches}
    assert len(tj["matches"]) == len(orc.matches)

    ntp = find_one(os.path.join(out), "node_to_paths.pkl")
    assert os.path.basename(os.path.dirname(ntp)) == "node_id_to_path"
    assert find_one(out, "done.txt")
    return tj, summ, merged_mode


def run_audit(root, out, np_pkl, expect_ok=True):
    cmd = [PY, os.path.join(REPO, "scripts", "audit_nodemerge.py"), root, out, "--dataset", DATASET, "--node_paths", np_pkl]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    if expect_ok:
        assert p.returncode == 0, p.stdout + p.stderr
    return p


# --------------------------------------------------------------------------
# oracle self-tests (brute force on random small row sets)
# --------------------------------------------------------------------------


def random_rows(rng, n_items=8, n_rows=12):
    items = [f"f{i}" for i in range(rng.randint(2, n_items))]
    rows = []
    for _ in range(rng.randint(1, n_rows)):
        k = rng.randint(1, len(items))
        rows.append(frozenset(rng.sample(items, k)))
    return rows


def test_fpgrowth_closed_matches_brute_force():
    from reduction.faust_filters import fpgrowth_closed

    rng = random.Random(1234)
    for trial in range(30):
        rows = random_rows(rng)
        k = rng.randint(1, 4)
        got, capped = fpgrowth_closed(rows, k)
        assert capped is False or capped == 0
        exp = brute_closed(rows, k)
        got2 = {frozenset(s): sup for s, sup in got.items() if len(s) >= 2}
        exp2 = {s: sup for s, sup in exp.items() if len(s) >= 2}
        assert got2 == exp2, (trial, rows, k)
        for s, sup in got.items():
            if len(s) == 1:
                assert exp.get(frozenset(s)) == sup, (trial, s, sup)


def test_select_templates_matches_brute_force():
    from reduction.faust_filters import fpgrowth_closed, select_templates, template_score

    rng = random.Random(99)
    for trial in range(30):
        rows = random_rows(rng)
        k = rng.randint(1, 4)
        closed, _ = fpgrowth_closed(rows, k)
        got = select_templates(closed)
        exp = brute_templates(rows, k)
        norm = lambda lst: [(frozenset(t["files"]), t["support"], t["score"]) for t in lst]
        assert norm(got) == norm(exp), (trial, rows, k)
        for t in got:
            assert template_score(t["support"], len(t["files"])) == score(t["support"], len(t["files"]))


# --------------------------------------------------------------------------
# main scenario, end to end
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def main_run(tmp_path_factory):
    from scripts.reduce_graphs_faust import parse_args, run

    sc = main_scenario()
    root = str(tmp_path_factory.mktemp("main_src"))
    out = str(tmp_path_factory.mktemp("main_out"))
    hdir, np_pkl = sc.build(root)
    orc = Oracle(sc, ("train", "val", "test"))
    run(parse_args(run_cli_args(root, out, np_pkl, ("train", "val", "test"))))
    return sc, orc, root, out, np_pkl


def test_main_oracle_sanity():
    """Hand-derived expectations for the main scenario (guards the oracle itself)."""
    sc = main_scenario()
    orc = Oracle(sc, ("train", "val", "test"))
    exp = {
        A: {(frozenset({"/lib/a.so", "/lib/b.so", "/lib/g.so"}), 7, 11)},
        B_CMD: {(frozenset({"/lib/e.so", "/lib/f.so"}), 4, 2)},
        V: {(frozenset({"/etc/c.cfg", "/etc/d.cfg"}), 3, 1)},
    }
    got = {app: {(t["files"], t["support"], t["score"]) for t in lst} for app, lst in orc.templates.items()}
    assert got == exp
    assert orc.matched_subjects == set(range(100, 106)) | {108, 130} | set(range(200, 204)) | set(range(120, 123))
    assert 109 not in orc.t0
    D3 = day_base(3)
    assert orc.drop[100] == {
        (D3 + 2 * SEC // 10, 2, etype_of("EVENT_OPEN")),
        (D3 + 3 * SEC // 10, 2, etype_of("EVENT_READ")),
        (D3 + 4 * SEC // 10, 7, etype_of("EVENT_EXECUTE")),
        (D3 + 2 * SEC, 1, etype_of("EVENT_READ")),
    }
    assert orc.first_write[3] == D3 + 100 * SEC and orc.first_write[7] == D3 + 500 * SEC
    assert 1 not in orc.first_write
    assert not orc.expect_empty_window()


def test_e2e_main_outputs(main_run):
    sc, orc, root, out, np_pkl = main_run
    tj, summ, merged_mode = check_run_output(sc, orc, root, out, np_pkl)
    assert len(merged_mode) == 1, "the 'merged' counter must be consistent across matches"


def test_e2e_main_audit(main_run):
    sc, orc, root, out, np_pkl = main_run
    p = run_audit(root, out, np_pkl)
    assert "templates" in p.stdout


def _window_of(orc, day, t):
    base = day_base(day_num(day))
    return window_name(base + ((t - base) // WIN) * WIN)


def _edge_count(out, day, name, u, v, label, t):
    g = torch.load(out_windows(out)[day][name])
    return graph_edges(g)[(str(u), str(v), label, t)]


def test_e2e_written_file_earlier_reads_merged_later_kept(main_run):
    sc, orc, root, out, _ = main_run
    D3 = day_base(3)
    # 101 read g at +0.4 s before g's first write -> dropped
    assert _edge_count(out, "graph_3", _window_of(orc, "graph_3", D3), 7, 101, "EVENT_EXECUTE", D3 + 10 * SEC + 4 * SEC // 10) == 0
    # 106 read g after the write -> row {a,b}, no match -> all three reads kept
    w = _window_of(orc, "graph_3", D3 + 600 * SEC)
    for f, lab, dt in ((1, "EVENT_READ", SEC // 10), (2, "EVENT_READ", 2 * SEC // 10), (7, "EVENT_READ", 3 * SEC // 10)):
        assert _edge_count(out, "graph_3", w, f, 106, lab, D3 + 600 * SEC + dt) == 1


def test_e2e_never_written_file_merged_and_written_file_kept(main_run):
    sc, orc, root, out, _ = main_run
    D3 = day_base(3)
    w = _window_of(orc, "graph_3", D3)
    assert _edge_count(out, "graph_3", w, 2, 101, "EVENT_OPEN", D3 + 10 * SEC + 2 * SEC // 10) == 0  # b never written
    assert _edge_count(out, "graph_3", w, 4, 101, "EVENT_READ", D3 + 10 * SEC + 5 * SEC // 10) == 1  # w written at D3
    assert _edge_count(out, "graph_3", w, 1, 101, "EVENT_READ", D3 + 10 * SEC + SEC // 10) == 1  # representative


def test_e2e_stage_boundary(main_run):
    sc, orc, root, out, _ = main_run
    D3 = day_base(3)
    w = _window_of(orc, "graph_3", D3)
    assert _edge_count(out, "graph_3", w, 1, 100, "EVENT_READ", D3 + 2 * SEC) == 0  # t0+stage merged
    assert _edge_count(out, "graph_3", w, 2, 100, "EVENT_READ", D3 + 2 * SEC + 1) == 1  # t0+stage+1ns kept
    assert _edge_count(out, "graph_3", w, 1, 103, "EVENT_READ", D3 + 30 * SEC - SEC // 2) == 1  # before t0 kept
    assert _edge_count(out, "graph_3", w, 1, 101, "EVENT_READ", D3 + 10 * SEC + 5 * SEC) == 1  # outside stage kept


def test_e2e_stage_spanning_two_windows(main_run):
    sc, orc, root, out, _ = main_run
    D3 = day_base(3)
    w0 = _window_of(orc, "graph_3", D3)
    w1 = _window_of(orc, "graph_3", D3 + 60 * SEC)
    assert w0 != w1
    assert _edge_count(out, "graph_3", w0, 1, 105, "EVENT_READ", D3 + 59 * SEC + SEC // 10) == 1
    assert _edge_count(out, "graph_3", w1, 2, 105, "EVENT_OPEN", D3 + 59 * SEC + 11 * SEC // 10) == 0
    assert _edge_count(out, "graph_3", w1, 7, 105, "EVENT_READ", D3 + 59 * SEC + 15 * SEC // 10) == 0


def test_e2e_non_access_and_netflow_untouched(main_run):
    sc, orc, root, out, _ = main_run
    D3 = day_base(3)
    w = _window_of(orc, "graph_3", D3)
    assert _edge_count(out, "graph_3", w, 99, 101, "EVENT_CLONE", D3 + 10 * SEC) == 1
    assert _edge_count(out, "graph_3", w, 101, 4, "EVENT_WRITE", D3 + 10 * SEC + 7 * SEC // 10) == 1
    assert _edge_count(out, "graph_3", w, 500, 101, "EVENT_READ", D3 + 10 * SEC + 6 * SEC // 10) == 1
    assert _edge_count(out, "graph_3", w, 99, 1, "EVENT_CLONE", D3) == 1


def test_e2e_subject_without_clone_never_merged(main_run):
    sc, orc, root, out, _ = main_run
    D3 = day_base(3)
    w = _window_of(orc, "graph_3", D3 + 700 * SEC)
    for k, f in enumerate((1, 2, 7)):
        assert _edge_count(out, "graph_3", w, f, 109, "EVENT_READ", D3 + 700 * SEC + (k + 1) * SEC // 10) == 1
    with open(find_one(out, "nodemerge_templates.json")) as f:
        tj = json.load(f)
    assert all(int(m["subject"]) != 109 for m in tj["matches"])


def test_e2e_min_support_cut_and_no_size_one_template(main_run):
    sc, orc, root, out, _ = main_run
    with open(find_one(out, "nodemerge_templates.json")) as f:
        tj = json.load(f)
    for lst in tj["templates"].values():
        for t in lst:
            assert len(t["files"]) >= 2
            assert not ({"/lib/h.so", "/lib/i.so"} <= set(t["files"]))
    assert not tj["templates"].get(C)
    D3 = day_base(3)
    w = _window_of(orc, "graph_3", D3 + 300 * SEC)
    assert _edge_count(out, "graph_3", w, 8, 110, "EVENT_READ", D3 + 300 * SEC + SEC // 10) == 1
    assert _edge_count(out, "graph_3", w, 9, 110, "EVENT_READ", D3 + 300 * SEC + 2 * SEC // 10) == 1
    w = _window_of(orc, "graph_3", D3 + 800 * SEC)
    assert _edge_count(out, "graph_3", w, 5, 140, "EVENT_READ", D3 + 800 * SEC + SEC // 10) == 1


def test_e2e_two_apps_and_none_path_grouped_by_cmd(main_run):
    sc, orc, root, out, _ = main_run
    with open(find_one(out, "nodemerge_templates.json")) as f:
        tj = json.load(f)
    assert B_CMD in tj["templates"] and A in tj["templates"]
    assert "None" not in tj["templates"]
    D3 = day_base(3)
    w = _window_of(orc, "graph_3", D3 + 400 * SEC)
    assert _edge_count(out, "graph_3", w, 5, 200, "EVENT_READ", D3 + 400 * SEC + SEC // 10) == 1
    assert _edge_count(out, "graph_3", w, 6, 200, "EVENT_READ", D3 + 400 * SEC + 2 * SEC // 10) == 0


def test_e2e_duplicates(main_run):
    sc, orc, root, out, _ = main_run
    D3 = day_base(3)
    w = _window_of(orc, "graph_3", D3)
    assert _edge_count(out, "graph_3", w, 1, 102, "EVENT_READ", D3 + 20 * SEC + SEC // 10) == 2
    assert _edge_count(out, "graph_3", w, 7, 102, "EVENT_EXECUTE", D3 + 20 * SEC + 4 * SEC // 10) == 0


def test_e2e_superset_row_matches(main_run):
    sc, orc, root, out, _ = main_run
    D3 = day_base(3)
    ts = D3 + 80 * SEC
    w = _window_of(orc, "graph_3", ts)
    assert _edge_count(out, "graph_3", w, 1, 108, "EVENT_READ", ts + SEC // 10) == 1
    assert _edge_count(out, "graph_3", w, 2, 108, "EVENT_READ", ts + 2 * SEC // 10) == 0
    assert _edge_count(out, "graph_3", w, 7, 108, "EVENT_READ", ts + 3 * SEC // 10) == 0
    assert _edge_count(out, "graph_3", w, 3, 108, "EVENT_READ", ts + 4 * SEC // 10) == 1  # noise kept
    assert _edge_count(out, "graph_3", w, 5, 108, "EVENT_READ", ts + 5 * SEC // 10) == 1


def test_e2e_val_before_train_write_on_day3_read_on_day2(main_run):
    sc, orc, root, out, _ = main_run
    D2, D3 = day_base(2), day_base(3)
    w = _window_of(orc, "graph_2", D2)
    assert _edge_count(out, "graph_2", w, 3, 120, "EVENT_READ", D2 + SEC // 10) == 1  # representative c
    assert _edge_count(out, "graph_2", w, 10, 120, "EVENT_READ", D2 + 2 * SEC // 10) == 0  # d merged
    w = _window_of(orc, "graph_3", D3 + 200 * SEC)
    assert _edge_count(out, "graph_3", w, 3, 123, "EVENT_READ", D3 + 200 * SEC + SEC // 10) == 1
    assert _edge_count(out, "graph_3", w, 10, 123, "EVENT_READ", D3 + 200 * SEC + 2 * SEC // 10) == 1


def test_e2e_test_subject_uses_trainval_templates_only(main_run):
    sc, orc, root, out, _ = main_run
    D11 = day_base(11)
    w = _window_of(orc, "graph_11", D11)
    assert _edge_count(out, "graph_11", w, 5, 130, "EVENT_READ", D11 + SEC // 10) == 1  # representative e
    assert _edge_count(out, "graph_11", w, 6, 130, "EVENT_READ", D11 + 2 * SEC // 10) == 0  # f merged
    assert _edge_count(out, "graph_11", w, 3, 130, "EVENT_READ", D11 + 3 * SEC // 10) == 1  # c written day 3
    with open(find_one(out, "nodemerge_templates.json")) as f:
        tj = json.load(f)
    for lst in tj["templates"].values():
        for t in lst:
            assert not ({"/lib/t1.so", "/lib/t2.so"} & set(t["files"]))
    w = _window_of(orc, "graph_11", D11 + 100 * SEC)
    assert _edge_count(out, "graph_11", w, 15, 131, "EVENT_READ", D11 + 100 * SEC + SEC // 10) == 1
    assert _edge_count(out, "graph_11", w, 16, 131, "EVENT_READ", D11 + 100 * SEC + 2 * SEC // 10) == 1
    assert any(m["split"] == "test" and int(m["subject"]) == 130 for m in tj["matches"])


# --------------------------------------------------------------------------
# main scenario, unit level
# --------------------------------------------------------------------------


def _window_rows(window):
    """Rows of a WindowEdges as [(src, dst, label, t)] in row order."""
    from pidsmaker.utils.dataset_utils import rel2id_darpa_tc as r2i

    src = np.asarray(window.src).tolist()
    dst = np.asarray(window.dst).tolist()
    t = np.asarray(window.t).tolist()
    et = np.asarray(window.etype).tolist()
    return [(int(s), int(d), r2i[int(e) + 1], int(tt)) for s, d, tt, e in zip(src, dst, t, et)]


def _learn(sc, orc, hdir, np_pkl, plan_splits):
    from reduction.faust_filters import NodeMergeLearner
    from scripts.reduce_graphs_faust import window_from_graph

    learner = NodeMergeLearner(orc.stage, learn_splits=("train", "val"), plan_splits=tuple(plan_splits))
    windows = []
    for day in orc.days:
        for name in sorted(os.listdir(os.path.join(hdir, "nx", day))):
            g = torch.load(os.path.join(hdir, "nx", day, name))
            w, order = window_from_graph(g, name)
            rows = _window_rows(w)
            assert rows == sorted(rows, key=lambda r: r[3])
            assert Counter((str(a), str(b), l, t) for a, b, l, t in rows) == graph_edges(g)
            windows.append((day, name, w))
            learner.observe(DAY_SPLIT[day], w)
    node_paths = torch.load(np_pkl)
    plan = learner.finish(node_paths, orc.min_support)
    return plan, windows


def test_unit_plan_and_nodemerge_match_oracle(tmp_path):
    from reduction.faust_filters import nodemerge

    sc = main_scenario()
    hdir, np_pkl = sc.build(str(tmp_path))
    orc = Oracle(sc, ("train", "val", "test"))
    plan, windows = _learn(sc, orc, hdir, np_pkl, ("train", "val", "test"))

    got_t = {app: {(frozenset(t["files"]), t["support"], t["score"]) for t in lst} for app, lst in plan.templates.items() if lst}
    exp_t = {app: {(t["files"], t["support"], t["score"]) for t in lst} for app, lst in orc.templates.items()}
    assert got_t == exp_t

    for s in orc.matched_subjects:
        assert s in plan.subjects, s
        assert {(int(t), int(f), int(e)) for t, f, e in plan.subjects[s].drop} == orc.drop[s], s
        assert plan.subjects[s].t_end == orc.t0[s] + orc.stage, s
    for s, sp in plan.subjects.items():
        if s not in orc.matched_subjects:
            assert not sp.drop, s
    assert 109 not in plan.subjects or not plan.subjects[109].drop
    assert {int(m["subject"]) for m in plan.matches} == orc.matched_subjects

    for day, name, w in windows:
        keep, stats = nodemerge(w, plan)
        keep = np.asarray(keep, dtype=bool)
        rows = _window_rows(w)
        assert keep.shape == (len(rows),)
        got = Counter((str(a), str(b), l, t) for (a, b, l, t), k in zip(rows, keep) if k)
        assert got == orc.kept(day)[name], (day, name)


def test_unit_plan_splits_exclude_test(tmp_path):
    from reduction.faust_filters import nodemerge

    sc = main_scenario()
    hdir, np_pkl = sc.build(str(tmp_path))
    orc = Oracle(sc, ("train", "val"), copy_splits=("test",))
    plan, windows = _learn(sc, orc, hdir, np_pkl, ("train", "val"))
    assert 130 not in orc.matched_subjects
    assert all(int(m["subject"]) != 130 for m in plan.matches)
    assert 130 not in plan.subjects or not plan.subjects[130].drop
    for day, name, w in windows:
        keep, _ = nodemerge(w, plan)
        rows = _window_rows(w)
        got = Counter((str(a), str(b), l, t) for (a, b, l, t), k in zip(rows, np.asarray(keep, dtype=bool)) if k)
        assert got == orc.kept(day)[name], (day, name)


# --------------------------------------------------------------------------
# other scenarios, end to end
# --------------------------------------------------------------------------


def test_e2e_copy_splits_test(tmp_path):
    from scripts.reduce_graphs_faust import parse_args, run

    sc = main_scenario()
    root, out = str(tmp_path / "src"), str(tmp_path / "out")
    hdir, np_pkl = sc.build(root)
    orc = Oracle(sc, ("train", "val"), copy_splits=("test",))
    run(parse_args(run_cli_args(root, out, np_pkl, ("train", "val"), copy_splits=("test",))))
    tj, summ, _ = check_run_output(sc, orc, root, out, np_pkl)
    assert all(m["split"] != "test" for m in tj["matches"])
    assert summ["splits"]["test"]["edges_in"] == summ["splits"]["test"]["edges_kept"]
    assert summ["copied_splits"] == ["test"]
    # same templates as the full run: learned on train+val either way
    exp = {app: {(t["files"], t["support"], t["score"]) for t in lst} for app, lst in Oracle(sc, ("train", "val", "test")).templates.items()}
    got = {app: {tpl_key(t["files"], t["support"], t["score"]) for t in lst} for app, lst in tj["templates"].items() if lst}
    assert got == exp
    run_audit(root, out, np_pkl)


def test_e2e_overlapping_candidates(tmp_path):
    from scripts.reduce_graphs_faust import parse_args, run

    sc = overlap_scenario()
    root, out = str(tmp_path / "src"), str(tmp_path / "out")
    hdir, np_pkl = sc.build(root)
    orc = Oracle(sc, ("train", "val", "test"))
    exp = {
        "/bin/o1": {(frozenset({"/p", "/q"}), 5, 3), (frozenset({"/u", "/v"}), 3, 1)},
        "/bin/o2": {(frozenset({"/p", "/q"}), 3, 1)},
    }
    assert {app: {(t["files"], t["support"], t["score"]) for t in lst} for app, lst in orc.templates.items()} == exp
    run(parse_args(run_cli_args(root, out, np_pkl, ("train", "val", "test"))))
    check_run_output(sc, orc, root, out, np_pkl)
    run_audit(root, out, np_pkl)


def test_e2e_score_filter_min_support_2(tmp_path):
    from scripts.reduce_graphs_faust import parse_args, run

    sc = score_filter_scenario()
    root, out = str(tmp_path / "src"), str(tmp_path / "out")
    hdir, np_pkl = sc.build(root)
    orc = Oracle(sc, ("train", "val", "test"), min_support=2)
    assert set(orc.templates) == {"/bin/y"}
    assert orc.templates["/bin/y"][0]["score"] == 1
    run(parse_args(run_cli_args(root, out, np_pkl, ("train", "val", "test"), min_support=2)))
    tj, _, _ = check_run_output(sc, orc, root, out, np_pkl)
    assert not tj["templates"].get("/bin/z")
    run_audit(root, out, np_pkl)


def test_e2e_representative_tie_break(tmp_path):
    from scripts.reduce_graphs_faust import parse_args, run

    sc = tie_scenario()
    root, out = str(tmp_path / "src"), str(tmp_path / "out")
    hdir, np_pkl = sc.build(root)
    orc = Oracle(sc, ("train", "val", "test"))
    D3 = day_base(3)
    assert etype_of("EVENT_OPEN") < etype_of("EVENT_READ")
    assert [m[5] for m in sorted(orc.matches)] == [(D3 + 10 * k * SEC + SEC // 10, 9, etype_of("EVENT_OPEN")) for k in range(3)]
    run(parse_args(run_cli_args(root, out, np_pkl, ("train", "val", "test"))))
    check_run_output(sc, orc, root, out, np_pkl)
    w = _window_of(orc, "graph_3", D3)
    assert _edge_count(out, "graph_3", w, 9, 700, "EVENT_OPEN", D3 + SEC // 10) == 1  # representative
    assert _edge_count(out, "graph_3", w, 9, 700, "EVENT_READ", D3 + SEC // 10) == 0
    assert _edge_count(out, "graph_3", w, 10, 700, "EVENT_READ", D3 + SEC // 10) == 0
    run_audit(root, out, np_pkl)


def test_e2e_empty_window_raises(tmp_path):
    from scripts.reduce_graphs_faust import parse_args, run

    sc = empty_window_scenario()
    root, out = str(tmp_path / "src"), str(tmp_path / "out")
    sc.build(root)
    np_pkl = os.path.join(root, "node_to_paths.pkl")
    orc = Oracle(sc, ("train", "val", "test"))
    assert orc.expect_empty_window()
    with pytest.raises(RuntimeError):
        run(parse_args(run_cli_args(root, out, np_pkl, ("train", "val", "test"))))


def test_audit_detects_tampering(tmp_path):
    """The audit script must fail when a reduced window loses a non-access edge."""
    from scripts.reduce_graphs_faust import parse_args, run

    sc = main_scenario()
    root, out = str(tmp_path / "src"), str(tmp_path / "out")
    hdir, np_pkl = sc.build(root)
    run(parse_args(run_cli_args(root, out, np_pkl, ("train", "val", "test"))))
    run_audit(root, out, np_pkl)
    D3 = day_base(3)
    name = window_name(D3)
    path = out_windows(out)["graph_3"][name]
    g = torch.load(path)
    good = open(path, "rb").read()

    def tamper(pred, check):
        g = torch.load(path)
        victims = [(u, v, k) for u, v, k, d in g.edges(keys=True, data=True) if pred(u, v, d)]
        assert victims
        g.remove_edge(*victims[0])
        torch.save(g, path)
        p = run_audit(root, out, np_pkl, expect_ok=False)
        assert p.returncode == 1 and f"FAIL [{check}]" in p.stdout, p.stdout + p.stderr
        with open(path, "wb") as f:
            f.write(good)

    # a non-access edge removed -> check 1 (and 6: node set no longer the endpoints is not implied, CLONE's nodes remain)
    tamper(lambda u, v, d: d["label"] == "EVENT_CLONE" and v == "101", 1)
    # the representative of subject 101 removed -> check 4
    tamper(lambda u, v, d: u == "1" and v == "101" and d["time"] == D3 + 10 * SEC + SEC // 10, 4)
    # a kept read after the first write removed -> check 2
    tamper(lambda u, v, d: u == "4" and v == "101" and d["label"] == "EVENT_READ", 2)
    # a kept access outside the stage removed -> check 3
    tamper(lambda u, v, d: u == "1" and v == "101" and d["time"] == D3 + 10 * SEC + 5 * SEC, 3)
    run_audit(root, out, np_pkl)
    # falsified summary count -> check 7
    sp = find_one(out, "reduction_summary.json")
    summ = json.load(open(sp))
    summ["splits"]["train"]["edges_kept"] += 1
    json.dump(summ, open(sp, "w"))
    p = run_audit(root, out, np_pkl, expect_ok=False)
    assert p.returncode == 1 and "FAIL [7]" in p.stdout, p.stdout
