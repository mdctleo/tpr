#!/usr/bin/env python
"""Independent audit of a NodeMerge-reduced construction root.

Usage:
  python scripts/audit_nodemerge.py <source root> <nm root> [--dataset CLEARSCOPE_E3]
                                    [--node_paths node_to_paths.pkl]

Both roots are walked for ``nx/graph_<day>/<window>`` files (any depth).
From the SOURCE graphs the script recomputes, per the offline spec, the
first write time of every file, the start time (first CLONE in-edge) of
every subject and the initial stage, then streams window by window over
the reduced root and checks:

  1. every removed edge is a file -> subject access edge
  2. it precedes the first write to its file (or the file is never written)
  3. its subject has a CLONE in-edge, the edge lies in the subject's initial
     stage and a template listed for that subject in nodemerge_templates.json
     contains the edge's file path
  4. per (subject, template) match exactly one distinct access edge to the
     template's files survives inside the stage, namely the representative
  5. the multiset of all other edges is identical (nothing added, nothing
     else removed)
  6. node set per reduced window = endpoints of its kept edges, and the
     indexid2msg keys = union of the nodes of all output windows
  7. reduction_summary.json counts match the recount
  8. splits that were copied (not reduced) are byte-identical to the source

Exit status 1 on any failure.  Only per-window data plus the small
per-subject / per-file tables are kept in memory.
"""

import argparse
import filecmp
import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pidsmaker.config.config import DATASET_DEFAULT_CONFIG  # noqa: E402
from pidsmaker.utils.dataset_utils import rel2id_darpa_tc  # noqa: E402

ACCESS = {"EVENT_READ", "EVENT_OPEN", "EVENT_EXECUTE", "EVENT_RECVFROM", "EVENT_RECVMSG"}
WRITES = {"EVENT_WRITE", "EVENT_SENDTO", "EVENT_SENDMSG", "EVENT_CONNECT"}
SEC = 10**9


class Audit:
    def __init__(self):
        self.failures = []
        self.n_checked = Counter()

    def fail(self, check, msg):
        self.failures.append((check, msg))
        if len(self.failures) <= 50:
            print(f"FAIL [{check}] {msg}")

    def ok(self, check):
        self.n_checked[check] += 1


def find_day_dirs(root):
    """{day: dir} for every nx/graph_* directory under root."""
    out = {}
    for d, dirs, _ in os.walk(root):
        if os.path.basename(d) == "nx":
            for sub in dirs:
                if sub.startswith("graph_"):
                    if sub in out:
                        raise SystemExit(f"duplicate day dir {sub} under {root}")
                    out[sub] = os.path.join(d, sub)
    return out


def find_file(root, name):
    hits = []
    for d, _, files in os.walk(root):
        if name in files:
            hits.append(os.path.join(d, name))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one {name} under {root}, found {hits}")
    return hits[0]


def day_num(day):
    return int(day.split("_")[1])


def load_graph(path):
    return torch.load(path)


def edge_counter(g):
    return Counter((str(u), str(v), d["label"], int(d["time"])) for u, v, d in g.edges(data=True))


def node_types(g):
    return {str(n): d.get("node_type") for n, d in g.nodes(data=True)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source_root")
    ap.add_argument("nm_root")
    ap.add_argument("--dataset", default="CLEARSCOPE_E3")
    ap.add_argument("--node_paths", default=None, help="node_to_paths.pkl; default: the copy in the nm root")
    args = ap.parse_args(argv)

    cfg = DATASET_DEFAULT_CONFIG[args.dataset]
    day_split = {}
    for split, key in (("train", "train_files"), ("val", "val_files"), ("test", "test_files")):
        for d in cfg[key]:
            day_split[d] = split

    audit = Audit()
    src_days = find_day_dirs(args.source_root)
    nm_days = find_day_dirs(args.nm_root)
    if not nm_days:
        raise SystemExit("no nx/graph_* directories under the nm root")
    for day in nm_days:
        if day not in src_days:
            audit.fail(5, f"day {day} present in the reduced root but not in the source root")
    days = sorted((d for d in nm_days if d in src_days), key=day_num)

    tj_path = find_file(args.nm_root, "nodemerge_templates.json")
    with open(tj_path) as f:
        tj = json.load(f)
    params = tj.get("params", {})
    stage_ns = params.get("initial_stage_ns")
    if stage_ns is None:
        stage_ns = int(float(params.get("initial_stage_s", 2.0)) * SEC)
    stage_ns = int(stage_ns)
    copy_splits = set(params.get("copy_splits", []) or [])
    with open(find_file(args.nm_root, "reduction_summary.json")) as f:
        summary_all = json.load(f)
    summary = summary_all.get("splits", summary_all)
    copy_splits |= set(summary_all.get("copied_splits", []) or [])
    for split, s in summary.items():
        if isinstance(s, dict) and s.get("reduced") is False:
            copy_splits.add(split)

    np_path = args.node_paths or find_file(args.nm_root, "node_to_paths.pkl")
    try:
        node_paths = torch.load(np_path)
    except Exception:
        with open(np_path, "rb") as f:
            node_paths = pickle.load(f)

    def path_of(node):
        rec = node_paths.get(int(node)) or node_paths.get(str(node)) or {}
        return rec.get("path")

    # ---- templates sanity and per-subject match table
    templates = tj["templates"]
    n_templates = 0
    for app, lst in templates.items():
        used = set()
        for t in lst:
            n_templates += 1
            files = set(t["files"])
            sup, sc = int(t["support"]), int(t["score"])
            if len(files) < 2:
                audit.fail("T", f"template of size {len(files)} for {app!r}: {sorted(files)}")
            if sc != sup * len(files) - len(files) - sup or sc <= 0:
                audit.fail("T", f"bad score {sc} for support {sup} size {len(files)} ({app!r})")
            if files & used:
                audit.fail("T", f"templates of {app!r} overlap on {sorted(files & used)}")
            used |= files
    # subject -> list of dict(files, rep, key)
    matches = defaultdict(list)
    for m in tj["matches"]:
        s = str(m["subject"])
        tpl = m["template"]
        files = set(templates[m["app"]][tpl]["files"]) if isinstance(tpl, int) else set(tpl)
        rep = tuple(int(x) for x in m["representative"])  # (t, src, etype)
        matches[s].append({"files": files, "rep": rep, "t0": int(m["t0"]), "split": m["split"],
                           "survivors": Counter(), "row": set(), "merged": int(m.get("merged", -1))})
        if m["split"] in copy_splits:
            audit.fail(8, f"subject {s} of copied split {m['split']} has a match")

    # ---- pass 1 over the source: first writes, start times, per-split input counts
    first_write = {}
    t0 = {}
    src_edges_in = Counter()
    src_nodes_per_window = {}  # (day, name) -> number of nodes (for the nodes_removed recount)
    src_nodes_per_split = defaultdict(set)
    for day in days:
        for name in sorted(os.listdir(src_days[day])):
            g = load_graph(os.path.join(src_days[day], name))
            nt = node_types(g)
            n_edges = 0
            for u, v, d in g.edges(data=True):
                u, v = str(u), str(v)
                label, t = d["label"], int(d["time"])
                n_edges += 1
                if label in WRITES and nt[u] == "subject" and nt[v] == "file":
                    if v not in first_write or t < first_write[v]:
                        first_write[v] = t
                if label == "EVENT_CLONE" and nt[u] == "subject" and nt[v] == "subject":
                    if v not in t0 or t < t0[v]:
                        t0[v] = t
            src_edges_in[day_split[day]] += n_edges
            src_nodes_per_window[(day, name)] = len(nt)
            src_nodes_per_split[day_split[day]] |= set(nt)
            del g

    for s, lst in matches.items():
        if s not in t0:
            audit.fail(3, f"matched subject {s} has no CLONE in-edge in the source")
        else:
            for m in lst:
                if m["t0"] != t0[s]:
                    audit.fail(3, f"match of subject {s} lists t0={m['t0']} but first CLONE is at {t0[s]}")

    # ---- pass 2: window by window
    kept_edges = Counter()
    nodes_removed_sum = Counter()
    out_nodes_per_split = defaultdict(set)
    all_out_nodes = set()
    for day in days:
        split = day_split[day]
        src_names = sorted(os.listdir(src_days[day]))
        nm_names = sorted(os.listdir(nm_days[day]))
        if src_names != nm_names:
            audit.fail(5, f"{day}: window files differ (source {len(src_names)}, reduced {len(nm_names)})")
        for name in nm_names:
            if name not in src_names:
                continue
            src_path, nm_path = os.path.join(src_days[day], name), os.path.join(nm_days[day], name)
            if split in copy_splits:
                if not filecmp.cmp(src_path, nm_path, shallow=False):
                    audit.fail(8, f"{day}/{name}: copied window is not byte-identical")
                else:
                    audit.ok(8)
            gs = load_graph(src_path)
            gr = load_graph(nm_path)
            nt = node_types(gs)
            cs, cr = edge_counter(gs), edge_counter(gr)
            kept_edges[split] += sum(cr.values())
            r_nodes = set(map(str, gr.nodes))
            all_out_nodes |= r_nodes
            out_nodes_per_split[split] |= r_nodes
            nodes_removed_sum[split] += src_nodes_per_window[(day, name)] - len(r_nodes)

            extra = cr - cs
            if extra:
                audit.fail(5, f"{day}/{name}: {sum(extra.values())} edges in the reduced window are not in the source, e.g. {next(iter(extra))}")
            else:
                audit.ok(5)
            removed = cs - cr

            if split not in copy_splits:
                endpoints = {x for e in cr for x in e[:2]}
                if r_nodes != endpoints:
                    audit.fail(6, f"{day}/{name}: node set != endpoints of kept edges ({len(r_nodes)} vs {len(endpoints)})")
                else:
                    audit.ok(6)
                for n, d in gr.nodes(data=True):
                    if d != gs.nodes[n]:
                        audit.fail(6, f"{day}/{name}: node {n} attributes changed")
                        break

            for (u, v, label, t), cnt in removed.items():
                etype = rel2id_darpa_tc[label] - 1
                if not (nt.get(u) == "file" and nt.get(v) == "subject" and label in ACCESS):
                    audit.fail(1, f"{day}/{name}: removed non-access edge {(u, v, label, t)} x{cnt}")
                    continue
                audit.ok(1)
                if u in first_write and not t < first_write[u]:
                    audit.fail(2, f"{day}/{name}: removed read of {u} at {t} after its first write {first_write[u]}")
                else:
                    audit.ok(2)
                if v not in t0:
                    audit.fail(3, f"{day}/{name}: removed edge of subject {v} without CLONE in-edge")
                    continue
                if not (t0[v] <= t <= t0[v] + stage_ns):
                    audit.fail(3, f"{day}/{name}: removed edge at {t} outside stage [{t0[v]}, {t0[v] + stage_ns}] of {v}")
                    continue
                p = path_of(u)
                owners = [m for m in matches.get(v, []) if p in m["files"]]
                if not owners:
                    audit.fail(3, f"{day}/{name}: removed edge {(u, v, label, t)}: no template of subject {v} contains {p!r}")
                    continue
                audit.ok(3)
                for m in owners:
                    if (t, int(u), etype) == m["rep"]:
                        audit.fail(4, f"{day}/{name}: representative {m['rep']} of subject {v} was removed")

            # survivors inside the stage for matched subjects, and rows
            for (u, v, label, t), cnt in cs.items():
                if v not in matches or nt.get(u) != "file" or label not in ACCESS:
                    continue
                if not (t0.get(v, 1 << 62) <= t <= t0[v] + stage_ns):
                    continue
                if u in first_write and not t < first_write[u]:
                    continue
                p = path_of(u)
                for m in matches[v]:
                    m["row"].add(p)
                    if p in m["files"] and cr.get((u, v, label, t), 0):
                        m["survivors"][(t, int(u), rel2id_darpa_tc[label] - 1)] += cr[(u, v, label, t)]
            del gs, gr

    # ---- (4) one representative per match
    n_matched_subjects = 0
    for s, lst in matches.items():
        n_matched_subjects += 1
        for m in lst:
            if not m["files"] <= m["row"]:
                audit.fail(3, f"subject {s}: template {sorted(m['files'])} is not a subset of the row {sorted(m['row'])}")
            keys = set(m["survivors"])
            if keys != {m["rep"]}:
                audit.fail(4, f"subject {s} template {sorted(m['files'])}: surviving stage accesses {sorted(keys)} != representative {m['rep']}")
            else:
                audit.ok(4)

    # ---- (6) indexid2msg keys
    i2m = torch.load(find_file(args.nm_root, "indexid2msg.pkl"))
    keys = set(map(str, i2m))
    if keys != all_out_nodes:
        audit.fail(6, f"indexid2msg keys ({len(keys)}) != union of output nodes ({len(all_out_nodes)}); "
                      f"only in indexid2msg: {len(keys - all_out_nodes)}, only in windows: {len(all_out_nodes - keys)}")
    else:
        audit.ok(6)
    s2n_path = None
    for d, _, files in os.walk(args.nm_root):
        if "split2nodes.pkl" in files:
            s2n_path = os.path.join(d, "split2nodes.pkl")
    if s2n_path:
        s2n = torch.load(s2n_path)
        union = set()
        for split, nodes in s2n.items():
            union |= set(map(str, nodes))
        if union != all_out_nodes:
            audit.fail(6, f"split2nodes union ({len(union)}) != union of output nodes ({len(all_out_nodes)})")
    else:
        audit.fail(6, "split2nodes.pkl missing")

    # ---- (7) summary counts
    for split in sorted(set(src_edges_in) | set(kept_edges)):
        s = summary.get(split)
        if not isinstance(s, dict):
            audit.fail(7, f"reduction_summary.json has no block for split {split!r}")
            continue
        ein, ekept = src_edges_in[split], kept_edges[split]
        if int(s.get("edges_in", -1)) != ein:
            audit.fail(7, f"{split}: edges_in {s.get('edges_in')} != recount {ein}")
        if int(s.get("edges_kept", -1)) != ekept:
            audit.fail(7, f"{split}: edges_kept {s.get('edges_kept')} != recount {ekept}")
        pct = 100.0 * (1 - ekept / ein) if ein else 0.0
        if abs(float(s.get("reduction_pct", -1)) - pct) > 1e-6:
            audit.fail(7, f"{split}: reduction_pct {s.get('reduction_pct')} != recount {pct}")
        nr_union = len(src_nodes_per_split[split] - out_nodes_per_split[split])
        if int(s.get("nodes_removed", -1)) not in (nodes_removed_sum[split], nr_union):
            audit.fail(7, f"{split}: nodes_removed {s.get('nodes_removed')} matches neither per-window sum {nodes_removed_sum[split]} nor union difference {nr_union}")
        if bool(s.get("reduced")) == (split in copy_splits):
            audit.fail(7, f"{split}: 'reduced' flag {s.get('reduced')} inconsistent with copy status")
        print(f"{split}: edges_in={ein} edges_kept={ekept} reduction={pct:.4f}% nodes_removed={s.get('nodes_removed')}")

    print(f"templates: {n_templates} over {sum(1 for l in templates.values() if l)} applications")
    print(f"matched subjects: {n_matched_subjects} ({len(tj['matches'])} matches)")
    print("checks passed: " + ", ".join(f"{k}:{v}" for k, v in sorted(audit.n_checked.items(), key=lambda kv: str(kv[0]))))
    if audit.failures:
        print(f"AUDIT FAILED: {len(audit.failures)} failure(s)")
        return 1
    print("AUDIT OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
