# Reduction size baselines: event-batch epochs, empty-window flag, `jobs/reduction/` launcher

## Summary
For the rebuttal, every FAuST reduction technique is to be run on its own on the unfused PIDSMaker
construction graphs, first on CLEARSCOPE_E3, to report nodes, edges and megabytes before and after.
The driver `scripts/reduce_graphs_faust.py` filtered one 60 s window at a time and aborted when a
technique emptied a window, both inherited from its role of building prep roots for the Clearscope
TDF detection experiment. This change adds FAuST-style event-batch epochs (100,000 events, the
offline analysis behind FAuST's Figure 3), an opt-in flag that writes emptied windows instead of
aborting, the paper's numbers in the summary, and a separate launcher folder for the baseline runs.

## Files touched
- scripts/reduce_graphs_faust.py: modified, `--epoch_events`, `--allow_empty_windows`, `DayEdges`, `apply_technique`, `total_block`, three-pass day loop, summary fields, docstring
- jobs/pids_tdf_clearscope/02_prep.sh: modified, `--epoch_events 0` on the driver call (recipe of the existing CPR root unchanged)
- jobs/reduction/common.sh: new, dataset to unfused root, technique list, task decode, output root `red_exp/<DATASET>/<technique>`
- jobs/reduction/01_reduce.sh: new, gateway array launcher, one technique per task
- jobs/reduction/README.md: new, setting, layout, how to run, how to add a dataset
- tests/test_faust_filters.py: modified, tests for the epoch option, the flag, the summary and the launcher

## Settled decisions
- Epochs are event batches, as in FAuST's offline analysis (Figure 3 route): default 100,000 events
  (the paper's runs). FAuST's shipped config says 50,000 and its online daemon closes an epoch after
  300 s (`EPOCH_MAX_TIME` in `reduction/faust/listener-unix.c`). A CLEARSCOPE_E3 60 s window holds
  about 4,000 events, so one epoch spans about 25 windows. Event batches were chosen over time epochs
  because the reference numbers came from that route and a fixed event count gives every filter the
  same opportunity per epoch across datasets. Time-based epochs are not implemented.
- The day's window files are concatenated in time order and cut every N events. The kept edges go
  back into their own 60 s files, so the output keeps PIDSMaker's window layout. Not bit-identical to
  a construction rebuild with larger windows (PIDSMaker closes windows at 1024-event batch edges),
  same event content.
- `--epoch_events 0` is the old behaviour (one epoch per file) and what `02_prep.sh` uses.
- The abort on an emptied window stays the default (detection prep roots must not hold empty
  windows). `--allow_empty_windows` is for size measurements only and is what the baseline
  launcher passes. With N > 0 emptied files are expected under CPR and DPR.
- Each task writes only its own `reduction_summary.json`. No cross-technique aggregation.
- The baseline array runs FAuST's setting only (N = 100,000), seven techniques, LogGC excluded
  (Postgres and raw CDM JSON needed, the raw files are no longer on the cluster). Standby QoS, one
  idle GPU per task because the gateway refuses CPU-only jobs.
- Output roots `/depot/antoniob/data/lin1736/tpr/red_exp/<DATASET>/<technique>`, separate from the
  detection experiment trees.

## Requirements
1. `--epoch_events N` cuts each day's time-sorted event stream into batches of N events (the last batch of a day shorter); N=0 means one batch per window file; N < 0 is rejected; default 100000. A day is never merged with the next day.
2. With N=0 every output of the driver (window files, dictionaries, summary split counts) is identical to the pre-change driver's output on the same input.
3. For N > 0 the technique is applied once per batch to the batch's rows sorted by time (stable across a file boundary, file order kept on ties), with `t_start`/`t_end` the batch's first and last event time, and the kept edges are written back into their original files with all attributes (edge iteration order of the written MultiDiGraph follows networkx adjacency order, as before). For cpr the union of the written files equals `cpr()` on the hand-concatenated batch, for every N including one that splits files and one larger than a day.
4. Without `--allow_empty_windows` a file whose kept edge set is empty aborts the run with the existing error. With the flag the file is written as an empty graph and counted in the split's `empty_windows`.
5. `reduction_summary.json` carries `epoch_events`, `allow_empty_windows`, per split `epochs`, `empty_windows`, `nodes_reduction_pct`, `bytes_reduction_pct` next to the existing fields, and a `total` block over the reduced splits with files, epochs, empty_windows, edges_in, edges_kept, edges_removed, reduction_pct, nodes_before, nodes_after (union of the split node sets), nodes_removed, nodes_reduction_pct, bytes_in, bytes_out, bytes_reduction_pct, seconds.
6. `reduce_window(graph, name, technique, ...)` keeps its signature and output.
7. `jobs/pids_tdf_clearscope/02_prep.sh` passes `--epoch_events 0`.
8. `jobs/reduction/common.sh` maps tasks 0-6 to the seven techniques in the order listed, builds `OUT=$RED/$DATASET/<technique>`, and fails with a message for a dataset without an unfused root. `01_reduce.sh` has the `#!/bin/bash -l` shebang, sources common.sh by absolute path, skips a task whose summary exists, removes an output root that exists without a summary before rerunning, passes `--epoch_events 100000 --allow_empty_windows`, and never writes under the input root.
9. `tests/test_faust_filters.py` passes (`pytest -q -p no:cacheprovider tests/test_faust_filters.py --device cpu` in `/ws/.venv`), including the new tests.
10. The record states the FAuST offline (event batch) versus online (300 s) comparison, the Clearscope events-per-window figure, and why event batches were chosen.

## Functions
### `reduce_graphs_faust.apply_technique(window: WindowEdges, technique: str, liveness=None, node_paths=None, nm_params=None) -> (keep_sorted: np.ndarray[bool], removed_nodes: set, stats: dict)`
Purpose: run one technique on one epoch (the dispatch formerly inside `reduce_window`).
Input: the epoch's rows in time order, the technique name, LogGC liveness, node path table, NodeMerge parameters.
Output: keep mask over the epoch rows, nodes LogGC removed, the technique's stats. No disk effect.

### `reduce_graphs_faust.reduce_window(graph, file_name, technique, liveness=None, node_paths=None, nm_params=None) -> (keep, removed_nodes, stats)`
Purpose: one window file as one epoch (unchanged signature and output). Keep mask in `graph.edges(keys=True)` order.

### `reduce_graphs_faust.DayEdges`
Purpose: the time-sorted rows of every window file of one day, concatenated in file order, with the bookkeeping to hand each file its mask back.
`add(window, order)`: append one file's sorted rows and its permutation to graph order. `finish()`: concatenate, stable argsort of the day by time (`perm`). `iter_epochs(n_events)`: yields `(rows, t_start, t_end)`, one per file for 0 (bounds from the file name), else `perm` slices of `n_events` rows (bounds = first and last event time). `epoch(rows, t_start, t_end)`: the `WindowEdges` of those rows. `file_keep(i, keep_rows)`: file i's mask in graph edge order from the day-level mask indexed by concatenated row.

### `reduce_graphs_faust.total_block(splits, nodes_before, nodes_after, reduced_splits) -> dict`
Purpose: the `total` block of the summary. Sums files, epochs, empty_windows, edges, bytes, seconds over the reduced splits, unions the node sets, derives the percentages.

### CLI `scripts/reduce_graphs_faust.py <DATASET> --technique T --artifacts_dir A --output_dir O [--splits ...] [--copy_splits ...] [--epoch_events N] [--allow_empty_windows] ...`
Input: `A/construction/<DATASET>/construction/<hash>/{nx/graph_<day>/<window>, indexid2msg/indexid2msg.pkl, done.txt}`, node paths as before.
Output: the same tree under `O` with reduced window files (empty graphs allowed under the flag), `indexid2msg/{split2nodes,indexid2msg}.pkl`, `node_id_to_path/` for the path techniques, `removed_nodes_<split>.pt`, `done.txt`, `reduction_summary.json` (new fields: `epoch_events`, `allow_empty_windows`, per split `epochs`, `empty_windows`, `nodes_reduction_pct`, `bytes_reduction_pct`, `technique_totals.epochs_with_removals`, and `total`). The input tree is never written to.

### `jobs/reduction/01_reduce.sh` (array task i = technique i of `common.sh`)
Input: `SLURM_ARRAY_TASK_ID`, `RED_DATASET` (default CLEARSCOPE_E3), the unfused root from `common.sh`.
Output: `$PIDS/red_exp/$DATASET/<technique>/...` via the driver with `--splits train val test --epoch_events 100000 --allow_empty_windows`. Skips when the summary exists, removes a summary-less output root before rerunning. Log at `<checkout>/slurm-<jobid>_<task>.out`.

## Control and data flow
```
jobs/reduction/01_reduce.sh (array task i)
  └─ source jobs/reduction/common.sh  ── decode_task i -> TECH, OUT ; unfused_root DATASET -> SRC
  └─ python scripts/reduce_graphs_faust.py DATASET --technique TECH --artifacts_dir SRC
        --output_dir OUT --splits train val test --epoch_events 100000 --allow_empty_windows
        │
        │  per split, per day (SRC/.../nx/graph_<day>/):
        │   pass 1  torch.load each window ─ window_from_graph ─► DayEdges.add   (rows, order, bounds)
        │           DayEdges.finish: concat + stable time sort (perm)
        │   pass 2  DayEdges.iter_epochs(N) ─► WindowEdges per batch ─► apply_technique
        │           (reduction/faust_filters.py: cpr | nodemerge | pcar | logapprox | winnower | dpr_fd | dpr_sd)
        │           keep_rows[rows] = keep_sorted ; stats summed
        │   pass 3  torch.load each window again ─ DayEdges.file_keep(i) ─► masked_graph ─► torch.save
        │           empty mask: RuntimeError, or with the flag an empty graph + empty_windows += 1
        │
        └─► OUT/construction/DATASET/construction/<hash>/
              nx/graph_<day>/<window>      indexid2msg/{split2nodes,indexid2msg}.pkl
              removed_nodes_<split>.pt     node_id_to_path/ (path techniques)   done.txt
              reduction_summary.json  { splits: {train,val,test}, total: {...} }   <- the paper table
```

## Verification
2026-12-26. Implementer's checks: `tests/test_faust_filters.py` (48 tests) passes in `/ws/.venv`:
N=0 equals `reduce_window` per file for all seven techniques, cpr with N in {1, 7, 10, 23, 100000}
against a brute-force concatenated-batch oracle, batches restart per day, abort versus empty file
and counter, summary fields and `total`, flag validation, `02_prep.sh` grep, launcher decode, dry
run with a recording python stub (exact arguments, skip branch, unknown dataset). A separate script
compared the pre-change driver with the new one at N=0 on a two-day synthetic root for all seven
techniques: 73 written files identical (edges with attributes, nodes with attributes, dictionaries),
summary split counts identical. Smoke run of every technique with N=10 on the synthetic day.

Independent verifier (fresh agent, requirements 1 to 9, local only, 2026-12-26): no requirement
violation in the batching. Evidence: N=0 against the pre-change driver on 11 window files for all
seven techniques (edge lists with attributes in iteration order, node lists, dictionaries, split
counts identical), an independent concatenated-batch oracle for nine N values x seven techniques x
three days (multiset of kept edges equal, every written edge an input edge with intact attributes),
batches restart per day, `total_block` union semantics on overlapping node sets, abort and flag,
launcher decode for tasks 0 to 6, dry run with a stub python (exact arguments, skip branch, unknown
dataset, nothing written under the input root), 48 tests pass. Not verified: runtime and memory on
the real Clearscope root (every window is loaded twice, once to collect rows and once to write),
LogGC under batching (database), behaviour under sbatch on Gilbreth.

Findings and the user's decisions (2026-12-26):
1. Medium, operational: the launcher and README say a resubmission resumes, but the driver refuses
   an existing `nx/` output (`FileExistsError`). A task preempted or killed mid-write leaves `nx/`
   without a summary, so its resubmission aborts until `$OUT` is removed by hand. Pre-existing driver
   behaviour, newly advertised as resume. Fixed: `01_reduce.sh` removes an output root that exists
   without a summary (guarded to paths under `$RED`) before running the driver. Covered by the clean
   branch of `test_reduction_launcher`.
2. Low, theoretical: a window file with zero input edges is now written empty without abort or count
   (`n_in_per_file[i] > 0` guard), where the pre-change driver aborted. PIDSMaker never writes such a
   file. Left as is.
3. Low: `technique_totals.windows_with_removals` is renamed `epochs_with_removals`. The FAuST port
   record (2026-12-24) still names the old key once. Nothing in the repo reads either. Fixed: the
   2026-12-24 record now names `epochs_with_removals`.
4. Observation: with N > 0 a batch's bounds are its first and last event time, so LogGC's death
   lookup misses deaths between batches. Literal to requirement 3, LogGC is not in the launcher.
   Ignored for now (LogGC is out of scope for the baselines).
5. Observation: written windows iterate edges in networkx adjacency order, as before the change and
   as the unreduced construction graphs do (`feat_inference.py` reads edges unsorted). Kept
   multiset and attributes are exact. Accepted as documented.
6. Cosmetic: `01_reduce.sh` calls `hostname` (absent in the container, present on Gilbreth);
   `iter_graphs` in the driver is unused (pre-existing). Fixed: both removed.

Not verifiable locally: throughput and memory on the real Clearscope root (first cluster run),
LogGC under batching (database).

## Addendum 2026-12-27: PIDSMaker edge fusion as technique `fused`
Requested after the Clearscope results: measure PIDSMaker's own `construction.fuse_edge` (the
detectors' default graph) with the same metrics. `reduction/faust_filters.fused(window)` keeps,
per (src, dst) pair in time order, the first event of every run of equal edge types, exactly
`gen_edge_fused_tw`'s fuse branch. No node is ever removed since every pair keeps an edge.
Driver: `fused` in `TECHNIQUES` and `apply_technique`. Launcher: task 7 (`--array=0-7`), output
`red_exp/<DATASET>/fused`, run at 100,000-event epochs like the other rows (decided 2026-12-27,
the 60 s per-window variant that reproduces the construction graph byte for byte was not run).
Tests: hand case, 30 random windows against a transcription of PIDSMaker's loop, driver dispatch,
launcher decode for tasks 0 to 7. 51 tests pass.
