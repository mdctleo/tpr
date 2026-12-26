# Port of the remaining FAuST filters to `reduction/faust_filters.py`

## Summary
The paper's storage figure for prior reduction techniques was transcribed from FAuST's Figure 3
(Inam et al., ACSAC 2022), not measured. For the rebuttal every FAuST technique is to be re-run on
the PIDSMaker unfused graphs of the E3 datasets, with TDF added on top later. The module held CPR
(first-only, unchanged here), LogGC and a paper-based NodeMerge. This change ports PCAR, LogApprox,
Winnower, F-DPR and S-DPR from the vendored C++ (`reduction/faust/`), replaces NodeMerge by FAuST's
Appendix A Algorithm 2, and makes the driver run all eight techniques with byte counts.

## Files touched
- reduction/faust_filters.py: modified, new `_faust_view`/`_replay` edge model and `pcar`, `logapprox`, `winnower`, `dpr_fd`, `dpr_sd`, per-window `nodemerge`; paper NodeMerge (learner, FP-growth, plans) removed; module docstring rewritten
- reduction/__init__.py: modified, docstring names the eight techniques
- scripts/reduce_graphs_faust.py: modified, eight techniques, node paths loaded for nodemerge/logapprox/winnower, no learning pass or templates file, `--nm_min_utilization` removed, `bytes_in`/`bytes_out` and summed technique counters per split
- tests/test_faust_filters.py: new, oracle tests (see Verification)
- tests/test_nodemerge.py: deleted
- scripts/audit_nodemerge.py: deleted, audited the pre-port NodeMerge roots via `nodemerge_templates.json`, which the driver no longer writes
- jobs/pids_tdf_clearscope/README.md, 02_prep.sh: modified, state that the nm family predates the port
- pyproject.toml, uv.lock: `rapidfuzz>=3.13.0` added (Levenshtein distances for LogApprox)

## Settled decisions
- The C++ is the authority, run as FAuST ran it: all filters active, each filter's own DROP marks
  counted. Exception: NodeMerge follows Appendix A Algorithm 2 because `node.h` keys rows by the
  process's own executable, counts every non-write syscall as a read and drops syscall counts.
- Fixes applied to the C++: Winnower counts distinct processes per object (its edge sum only matches
  when every invocation touched the object once), netflow nodes stay distinct (no single-socket
  node), DPR uses the real timestamp of every edge (OPEN/EXECVE/EXIT/UNLINK edges carry none in the
  daemon and rank oldest), the unsorted `std::includes` becomes a sorted-set test. Copied as is: the
  network redundant repeat dropped under the LogApprox label, the repeated OPEN dropped under PCAR,
  LogApprox, F-DPR and S-DPR, PCAR's embedded first-and-last CPR rule.
- One PIDSMaker window (60 s) is one FAuST epoch, state reset per window. `cpr()` keeps first-only.
- FAuST deleted reads and writes on `/dev`, `/sys`, `/proc` (`.faustvirtual`) before counting. Not
  ported: the existing CPR prep roots and runs were made without it, so no technique pre-filters.
- The cwd part of LogApprox and its rule on file descriptors 0-2 have no counterpart in CDM data.
- Four filters differ between the C++ and Appendix A: NodeMerge (above), Winnower (prefix/suffix
  grammar vs. common-object drop), LogApprox (descriptor regex vs. path regex only), DPR
  (timestamp-ordered BFS vs. plain DFS with oldest in-edge). The C++ is followed except NodeMerge.
- Reference, FAuST Figure 3, percent removed on E3 Theia / Cadets / Trace: LogGC 9/12/11, NodeMerge
  11/43/14, CPR 22/83/20, F-DPR 89/88/55, S-DPR 92/89/58, PCAR 37/84/26, LogApprox 61/85/22,
  Winnower 17/30/16. FAuST's batch was 100,000 events on all audit events, so digits will differ.

## Requirements
1. `reduction/faust_filters.py` exposes `pcar`, `logapprox`, `winnower`, `dpr_fd`, `dpr_sd`, `nodemerge` with the signatures below; `cpr`, `cpr_flows`, `loggc` and `WindowEdges`, `Liveness` are byte-for-byte unchanged in behaviour (same outputs on the same inputs).
2. The module still imports under Python 3.8 with only numpy and the repo root on the path, and `cpr_flows` works without `rapidfuzz` installed.
3. Edge mapping follows the table: READ-class edges are USED process->object, WRITE-class WAS_GENERATED_BY object->process, OPEN and EXECUTE object->process, CLONE child->parent, CONNECT is never dropped by any new filter. Socket-ness is the netflow node type of the object endpoint.
4. `pcar`: a second OPEN of the same file by the same process in a window is dropped. A file read or write repeat with no new flow since the live edge's T_e drops the previous T_e event unless it is the first event of the live edge. A repeat with a new flow drops the previous T_e event and the repeat itself iff the acting process is bursting at that event (>= 17 of its events within the trailing 5 s in integer seconds, computed before the event is processed, including the event). Network events are never dropped by `pcar`.
5. `logapprox`: repeated OPEN dropped; network repeats with no new flow drop the previous T_e event unless it is T_s, counted separately; file paths touched by file READ/WRITE events are grouped by greedy Levenshtein similarity >= 0.70 in first-occurrence order, group regex per `compute_regex` folded in that order, groups with regex length < 10 skipped; within a kept group and per process the earliest READ and the earliest WRITE survive and the others are dropped; files without a path are left alone. Grouping gives the same groups as a brute-force pure-Python `compute_dist`.
6. `winnower`: groups = subjects with an EXECUTE in-edge in the window, keyed by application; groups of size 1 do nothing; an object is common per side iff every group member has an edge on that side (distinct processes); members after the first in ascending subject id lose all their edges to common objects on that side; CLONE edges neither count nor drop; CONNECT untouched.
7. `dpr_sd`: with repeated OPENs removed, the kept set equals the C++ `find_req(rev=false, fd=false)` over the FAuST-oriented graph with real timestamps and last-created tie-break; verified against a direct transcription of the C++ DFS on random graphs. A window without any zero-in-degree node keeps nothing (documented FAuST behaviour, driver abort unchanged).
8. `dpr_fd`: kept set equals the union of the forward and reverse `find_req(fd=true)` transcriptions on random graphs, repeated OPENs removed.
9. `nodemerge`: rows as defined (CLONE start in window, READ/OPEN of file nodes within 2 s, read-only within the window); a read is removed iff its file shares a pair of support >= 3 with another file of the same row; nothing else is removed; equals a brute-force frequent-itemset oracle.
10. No technique pre-filters its input: no edge is removed for being on /dev, /sys or /proc, and the module docstring and the record state that FAuST did remove such reads and writes before counting.
11. Driver: `--technique` accepts the eight names; the per-split summary keeps `edges_in`, `edges_kept`, `reduction_pct` and gains `bytes_in`, `bytes_out`, the sums of the source and written window file sizes.
12. Driver for nodemerge no longer performs a learning pass, writes no `nodemerge_templates.json`, and `--nm_min_utilization` is gone; `--nm_initial_stage_s` and `--nm_min_support` remain.
13. Removed symbols are gone from the module and nothing in the repo imports them (`grep -rn "NodeMergeLearner\|fpgrowth_closed\|select_templates"` finds only the record).
14. `tests/test_faust_filters.py` passes with `pytest -q -p no:cacheprovider --device cpu` in the repo environment with `rapidfuzz` installed; `tests/test_nodemerge.py` no longer exists.
15. Every function's docstring names the FAuST source it follows (C++ file and function, or Appendix algorithm) and the deviations applied.
16. The clearscope jobs README states that the nm family predates the port.

## Functions
All filters take a `WindowEdges` (rows sorted by time) and return `(keep: np.ndarray[bool], stats: dict)`
with at least `edges_in`, `edges_kept`, `removed_per_etype`. `node_paths` is `{index_id: {"path", "type"[, "cmd"]}}`.

### `reduction.faust_filters._faust_view(window) -> _View`
Purpose: FAuST reading of every event. Output arrays: relation (`REL_USED` reads, `REL_GENERATED`
writes, `REL_OPENED` open and execute, `REL_FORKED` clone, `REL_NONE` connect), acting process,
object, FAuST tail and head, socket flag (object is a netflow node), open and exec flags.

### `reduction.faust_filters._replay(window, view) -> _Replay`
Purpose: the daemon's per-epoch bookkeeping. Output per event: kind (first of its key, redundant
repeat, repeat with a new flow), the live edge's T_s and T_e before the event, repeated-OPEN flag,
and whether the acting process is bursting (>= 17 of its events in the trailing 5 s, integer seconds).

### `pcar(window)`
IBURST marks: repeated OPENs, previous T_e of a redundant file repeat unless it is T_s, and both the
previous T_e and the repeat for a new-flow file repeat while bursting. Netflow events never dropped.
Stats: `repeat_opens_dropped`, `redundant_dropped`, `burst_dropped`, `bursting_events`, `bursting_processes`.

### `logapprox(window, node_paths)`
APPROX marks: repeated OPENs, the network redundant repeat (previous T_e unless T_s), and the batch
part: distinct file paths of file reads and writes in first-occurrence order, `_gen_groups` (greedy,
rapidfuzz Levenshtein, single-precision similarity >= 0.70), `_group_regex` (`_compute_regex` folded,
a transcription of regex.c with its tie-breaking), groups with a regex shorter than 10 skipped, per
(process, group, read|write) the oldest event kept. Stats include `group_regexes`, `mangled_kept`,
`batch_dropped`, `network_redundant_dropped`, `groups_skipped_short`.

### `winnower(window, node_paths)`
Subjects with an EXECUTE in the window grouped by `application_of`, groups > 1 ordered by subject id,
common objects per side (in-side: writes, opens, executes; out-side: reads) counted over distinct
members, edges of the later members to common objects dropped. Stats include `grammar`
(application -> common object paths), `groups`, `grouped_subjects`, `dropped`.

### `dpr_sd(window)`, `dpr_fd(window)`
Repeated OPENs dropped and excluded from the graph. Every other non-CONNECT event is a FAuST edge with
its real timestamp. `_dpr` condenses SCCs (`_scc`, iterative Tarjan) and keeps per node the oldest
in-edge whose tail some source reaches, ties to the last created edge (`ts <= reqts`), with Python-int
bitsets of ancestors. S-DPR: sources = zero in-degree nodes, forward only (no source keeps nothing).
F-DPR: all nodes as sources, forward union reverse. Stats: `graph_nodes`, `graph_edges`, `sccs`,
`sources`, `required_forward`, `required_reverse`.

### `nodemerge(window, node_paths, initial_stage_ns=2_000_000_000, min_support=3)`
Rows: subjects whose earliest CLONE (child end) is in the window, file paths of READ/OPEN of file nodes
with start <= t < start + stage, excluding files written (WRITE/SEND) by anyone in the window. A row's
read of file f is removed iff another file of the row forms a pair with support >= min_support with f
(equivalent to frequent itemsets of size >= 2). Nothing is kept in their place. Stats: `starts`, `rows`,
`frequent_items`, `frequent_pairs`, `matched_rows`, `merged_edges`.

### `scripts/reduce_graphs_faust.py <DATASET> --technique {cpr,loggc,nodemerge,pcar,logapprox,winnower,dpr_fd,dpr_sd} --artifacts_dir A --output_dir O [--splits ...] [--copy_splits ...] [--node_paths P] [--nm_initial_stage_s 2.0] [--nm_min_support 3]`
Reads `A/construction/<DATASET>/construction/<hash>/nx/graph_<day>/<window>` and, for nodemerge,
logapprox and winnower, `node_to_paths.pkl` (`--node_paths`, else the source hash dir, else
`$PIDS_LABEL_CACHE_DIR`). Writes the same tree under `O` with reduced windows, `indexid2msg.pkl`,
`split2nodes.pkl`, `removed_nodes_<split>.pt`, `done.txt`, a `node_id_to_path/` copy for the three
path-based techniques, and `reduction_summary.json` with per split `files`, `edges_in`, `edges_kept`,
`reduction_pct`, `bytes_in`, `bytes_out`, `nodes_*`, `removed_per_etype`, `technique_totals` (the
filter's integer counters summed over windows plus `windows_with_removals`), and top-level `params`
(nodemerge parameters) and `node_paths_source`. A technique that would empty a window aborts the run.

## Control and data flow
```
A/construction/<DS>/construction/<hash>/nx/graph_<day>/<window>  (unfused PIDSMaker MultiDiGraph)
        │
        ▼
scripts/reduce_graphs_faust.py run()
   window_from_graph ──► WindowEdges (time-sorted)            node_to_paths.pkl ──┐
        │                                                                          │
        ▼  reduce_window(technique)                                                │
   reduction/faust_filters.py                                                      │
     cpr ─────────────── _cpr_core                                                 │
     loggc ───────────── Liveness (reduction/liveness.py: raw CDM exit, DB unlink) │
     pcar ────┐                                                                    │
     logapprox┤── _faust_view ──► _replay (live edges, repeat opens, bursts)       │
     dpr_sd   ┤        │              logapprox: _gen_groups (rapidfuzz) ◄─────────┤
     dpr_fd ──┘        └── _dpr: _scc + ancestor bitsets                           │
     winnower ── _faust_view, application_of ◄─────────────────────────────────────┤
     nodemerge ── rows from CLONE starts, pair supports, file_path_of ◄────────────┘
        │  keep mask
        ▼
   masked_graph ──► O/.../nx/graph_<day>/<window>      bytes_in / bytes_out summed per split
   indexid2msg.pkl, split2nodes.pkl, removed_nodes_<split>.pt, done.txt, reduction_summary.json
```

## Verification
2026-12-25. Implementer's checks: `tests/test_faust_filters.py` (28 tests) passes in `/ws/.venv`
(Python 3.9, rapidfuzz 3.13.0): cpr/cpr_flows/loggc equality with the pre-port module from
`git show 3f89edb` on random windows, PCAR against a transcription of the event_analysis.h handler
marks (60 random windows plus hand cases including a 25-read burst), `_gen_groups` against a
pure-Python `compute_dist` grouping (40 random path sets), `_compute_regex` examples, LogApprox hand
cases, Winnower hand cases, DPR against a transcription of `find_req` (80 random graphs, forward and
reverse, both modes) and the no-source case, NodeMerge against a brute-force frequent-itemset oracle
(40 random row sets), virtual-file paths untouched, driver end to end for seven techniques on a
synthetic root, flag and symbol checks. The module imports and `cpr_flows` runs in a Python 3.8 venv
with numpy only. Throughput on a random 60,000-event window: every filter under 0.3 s.

Independent verifier (fresh agent, requirements 1 to 16, local only, 2026-12-25): no requirement
violation. Evidence: AST diff of the unchanged functions against 3f89edb, Python 3.8 numpy-only
import, 3,000 random windows for PCAR against its own handler transcription, 1,500 for LogApprox,
2,000 for Winnower, 2,500 plus 30 large ones for S-DPR and F-DPR against a `find_req` DFS
transcription, 3,000 for NodeMerge against a brute-force itemset oracle, `_compute_regex` against the
compiled `regex.c` (0 mismatches on 400 path sets), driver end to end on a three-day synthetic root.
Not verified: loggc end to end (database), real E3 windows, the driver under Python 3.8.

Findings and decisions (2026-12-25):
1. Similarity boundary at exactly 0.70: `_gen_groups` compared in float32, the compiled C++ promotes
   the float to double against `.70` and rejects a ratio of exactly 7/10. Fixed: the float32 ratio is
   promoted to float64 before the comparison, the test oracle does the same, and
   `test_gen_groups_similarity_boundary` pins the boundary.
2. LogApprox keep-one sets were keyed by group index, the daemon keys them by regex string, so two
   groups folding to the same regex share one set there. Fixed: keyed by regex string,
   `test_logapprox_keep_one_sets_are_keyed_by_regex` covers it.
3. PCAR exempts every netflow-object event. The daemon exempts only recvfrom/sendto and would
   IBURST-mark a read()/write() on a socket fd. Requirement 4 asked for the exemption, the code
   keeps it. Fixed: the pcar docstring now states this deviation.
4. `scripts/audit_nodemerge.py` audited the pre-port NodeMerge roots through
   `nodemerge_templates.json`, which the driver no longer writes. Removed as outdated (git rm). The
   literal grep of requirement 13 also hits the test file's own string literals, which check for the
   removed symbols; the test excludes itself.
5. Notes, no action: pathless files enter NodeMerge rows as `<file N>` per node id. CLONE bursts are
   attributed to the parent. LogApprox group and fold order are first-occurrence, not the daemon's
   pid order, so the regexes in stats can differ from the daemon's.

After the fixes `tests/test_faust_filters.py` (30 tests) passes.
