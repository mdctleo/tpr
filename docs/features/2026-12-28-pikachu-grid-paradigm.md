# PiKachu CIC-IDS grid: Base+Red, original-graph features for CPR, 50 seeds, inherited view

## Summary
The grid lacked the paper's Base+Red (its `red` config was a whole-week dedup graph with no feature) and three
CPR configurations used features computed from the CPR output. Under the agreed paradigm a reduction
technique produces the graph PiKachu runs on and every feature is computed from the original graph, so
`base_red` was added, `cpr_red`, `cpr_hist100` and `cpr_q100` were repointed at the original-graph feature
files, and `red` was removed. The collaborator asked for 50 seeds, so the detect array packs 10 seeds of one
config per task and reruns a config whose recorded feature file changed. A third metric view lets a flow
that CPR removed inherit the score of the kept flow it was merged into, so the CPR rows are no longer pinned
by the 98.3% of attack flows that CPR deletes before scoring.

## Files touched
- GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/pikachu_grid.py: modified, grid of req. 1, `feature_of` command, old `status` command removed (one status report: `grid_status`)
- .../pikachu_cpr.py: modified, writes only cic_20_cpr.csv (`--which` default cpr)
- .../pikachu_scoring.py: modified, `inherited_view`, `pair_ids`, three-view docstring
- .../pikachu_run.py: modified, computes the inherited view and stores it with the run
- .../pikachu_rescore.py: new, adds the inherited view to finished runs (idempotent)
- .../pikachu_summary.py: modified, third view in all tables, `--view inherited`, references without red
- .../jobs/common.sh: modified, N_SEEDS 50, SEEDS_PER_TASK 10, `grid_index <task> <k>`, `run_done`, packed `grid_status`
- .../jobs/01_prepare.sh, 02_embed.sh: modified, CPR log only, two graphs
- .../jobs/03_detect.sh: modified, loop over the task's seeds, feature-aware skip, missing-feature guard
- .../jobs/03_detect_gpu.sh: modified, CPU comparison per seed of the task
- .../jobs/04_summary.sh: modified, rescore before the summary
- .../tests/test_pikachu_grid.py: new

## Requirements
1. `pikachu_grid.py`: 44 configs. `red` removed. `base_red` added after `base` (graph base, feature `red_base.pkl`,
   mode red, dim 3, orig_view False). `cpr_red`, `cpr_hist100`, `cpr_q100` use `red_base.pkl`, `hist100_base.pkl`,
   `q100_base.pkl`. `FEATURE_SPECS` gains `("red_base.pkl", "base", "--mode red")` and loses `hist100_cpr.pkl`,
   `q100_cpr.pkl`, `red_cpr.pkl`. `GRAPHS = ["base", "cpr"]`. Docstring corrected. All other configs identical in
   name, graph, feature, mode, dim and relative order.
2. `pikachu_cpr.py` no longer writes `cic_20_red.csv`. `01_prepare.sh` and `02_embed.sh` follow (embed array of 2).
3. Detect launcher skip rule: a run is skipped only if `run.json` says ok AND its `feature` equals the grid's
   current feature file for that config (None == None). Otherwise it is rerun in place.
4. Seed packing: `SEEDS_PER_TASK` (10) and `N_SEEDS` (50) in `common.sh`. Task t covers config
   t // (N_SEEDS / SEEDS_PER_TASK), seeds (t mod that) * SEEDS_PER_TASK .. +SEEDS_PER_TASK-1. `03_detect.sh` loops
   over its seeds, applies the skip rule per seed, exits non-zero if any seed failed, prints per-seed lines.
   `03_detect_gpu.sh` compares per finished seed when a CPU run exists. `grid_status` reports packed task ids.
   220 tasks for the grid.
5. `pikachu_scoring.inherited_view`: for every original test flow, score and verdict = its own if scored, else those
   of the latest scored flow of the same (src, dst) at or before it in log order (CPR's live edge). A removed flow
   whose live edge is unscored is treated as in the orig view (min score - 1, not flagged) and counted in
   `n_unresolved`. The verdict is the orig view's float64 decision, copied, never re-thresholded (2027-01-01 fix,
   Verification). Equals orig on a graph with no removed flows, and `inherited_or_orig` makes that literal: such a
   run stores its orig metrics as the view. Stored as `metrics.inherited` and as `score_inh`, `pred_inh`, `resolved`
   in scores.npz; per-flow scores are stored as float64.
6. `pikachu_run.py` computes the view for new runs. `pikachu_rescore.py` adds it to existing runs from scores.npz
   and cic_20.csv, idempotent, skips runs that have it, never touches detection outputs. `04_summary.sh` runs it first.
7. `pikachu_summary.py`: `inherited` as a third view, `--view` accepts it, REFERENCES = base, cpr_base,
   cpr_tdf_post_b100_d100, cpr_tdf_pre_b100_d100.
8. Tests in tests/test_pikachu_grid.py cover 1 to 7 (grid invariants, CPR writer CLI, inherited view cases, rescore
   idempotence, summary views, launcher mapping and skip rule through a stub python harness).
9. This record, the grid docstring and the launcher headers state the paradigm, the packing and the three views.

## Functions
### `pikachu_scoring.inherited_view(pair_id_full, orig_index, scored, score, label, pred) -> (metrics, arrays)`
Purpose: metrics over all original test flows with removed flows inheriting from their live edge.
Input: `pair_id_full` int per row of the ORIGINAL log in log order (row i = original index i). `orig_index`,
`scored`, `score`, `label`, `pred` per test flow (the orig view's arrays; `pred` is its float64 verdict).
Output: `binary_metrics` dict plus `n_scored`, `n_removed`, `n_inherited`, `n_unresolved`. Arrays `score_inh`
(float64), `pred_inh`, `resolved` (bool). Pure function, nothing on disk.

### `pikachu_scoring.inherited_or_orig(m_orig, m_inh) -> metrics`
Purpose: the stored inherited view of a run with `n_removed == 0` is its orig metrics plus `n_inherited = 0`,
`n_unresolved = 0`; any other run keeps `m_inh`. Used by pikachu_run.py and pikachu_rescore.py.

### `pikachu_scoring.pair_ids(csv) -> np.ndarray`
Purpose: directed pair id of every row of a flow log, file order. Input: CSV with src_computer, dst_computer.

### `pikachu_rescore.py --runs RUNS --csv cic_20.csv [--force] [--shard I/N]`
Purpose: add `metrics.inherited` and the three arrays to every ok run under RUNS that lacks them. `--shard I/N`
handles every N-th run directory from I (jobs/05_rescore_gpu.sh: one shard per array task, `--force`).
Output: run.json and scores.npz rewritten atomically (tmp + rename), `rescored` block in run.json. Exit 1 if any
run failed (missing npz or arrays). Runs not ok or already rescored are skipped.

### `pikachu_grid.py feature_of CONFIG`
Purpose: the feature file the grid names for CONFIG, empty line if none. Not used by the launchers, which take
`CFG_FEATURE` from `resolve`.

### Launchers (argument-free, gateway-submitted from the checkout root)
- `jobs/common.sh`: `grid_index <task> <k>` = grid index of the k-th seed of the task. `run_done <run dir> <feature>`
  exits 0 when run.json is ok with that feature. `grid_status` counts ok / stale / failed / missing per config and
  prints the packed 03_detect.sh task ids to (re)submit. Exits if N_SEEDS is not a multiple of SEEDS_PER_TASK.
- `jobs/03_detect.sh`: for k in 0..SEEDS_PER_TASK-1: resolve, skip if `run_done`, fail if the feature file is
  missing, run `pikachu_run.py detect`, record exit. Exit 1 if any seed failed.
- `jobs/03_detect_gpu.sh`: runs 03_detect.sh with the GPU backend, then the CPU comparison for every seed of the
  task that is ok and has a finished CPU run.
- `jobs/04_summary.sh`: `grid_status`, `pikachu_rescore.py`, `pikachu_summary.py --view orig`.

## Control and data flow
```
cic_20.csv ──pikachu_cpr.py──> inputs/cic_20_cpr.csv
cic_20.csv ──pikachu_features.py (01_prepare.sh, FEATURE_SPECS)──> features/*_base.pkl, red_base.pkl,
                                                                   tdf_pre_b100_cpr.pkl (cic_20_cpr.csv -> tdf_post)
embeddings/{base,cpr}            (frozen, unchanged)

03_detect_gpu.sh task t ──> 03_detect.sh ──loop k──> pikachu_grid.py resolve ──> run_done? skip
                                                   └─> pikachu_run.py detect ──> runs_gpu/<cfg>/seed<NN>/
                                                         ├ reduced_view, orig_view            run.json (metrics.{reduced,orig,inherited})
                                                         └ inherited_view(pair_ids(cic_20))  scores.npz (+score_inh, pred_inh, resolved)
04_summary.sh ──> grid_status ──> pikachu_rescore.py (old runs) ──> pikachu_summary.py ──> summary_gpu/*.csv
```

## Verification
2026-12-28: 12 tests in tests/test_pikachu_grid.py pass locally (`/ws/.venv`, no TensorFlow). Independent verifier
(fresh agent, requirements 1 to 9, local only) confirmed 1 to 8 and the launcher headers for 9, including the
inherited rule against the real `cpr_flows` on 300k random flows (the latest scored flow of a pair before a removed
flow is CPR's live edge). Findings and decisions:
1. High: `pikachu_run.py` skips any ok run.json regardless of feature, so the launcher's rerun of a stale run would
   have been a no-op. User decision: remove the 15 stale run directories by hand on the cluster
   (`runs_gpu/{cpr_hist100,cpr_q100,cpr_red}/seed00..04`, done 2026-12-28) instead of a code change. The detector's
   own skip is therefore still feature-blind: a future repoint needs the same manual step.
2. Low: grid docstring lacked packing and views. Fixed (docstring and tests).
3. Low: `pikachu_grid.py status` was feature-blind and printed pre-packing indices. Fixed by removing it. The one
   status report is `grid_status` in jobs/common.sh (user decision).
4. Low (as assessed then): for base configs the inherited AUC/AP can differ from orig in the ninth decimal (float32
   per-flow scores). Left as is. Wrong, see the 2027-01-01 entry below: the effect was 0.4 of TPR.
5. Info: the GPU wrapper's comparison loop runs after an early launcher failure (noise only), the summary's
   rescoring also touches stale runs before they are rerun. Left as is.
Not verified: a real detect run (TensorFlow absent locally), cluster state.

2027-01-01, 50-seed summary (job 13863167): the inherited view of the base family disagreed with its orig view
although nothing was removed (base: TPR 0.59 vs 0.99, FN 231k vs 7k, mean of 50 seeds; seed 0 agreed, seed 10 did
not). Cause: orig_view stored the per-flow scores as float32 and inherited_view re-applied the float64 cutoff to
them. PIKACHU's cutoff sits on the score shared by about 246,000 attack flows, so whether that value rounds up or
down in float32 flips the whole block, seed by seed. AUC and AP moved only by a few thousandths (ties). Fix:
inherited_view copies the orig view's verdicts (own or live edge's) and no longer takes a cutoff; scores are stored
as float64; `inherited_or_orig` makes the view of a run without removals its orig view; `pikachu_rescore.py --shard`
and jobs/05_rescore_gpu.sh recompute the stored view of all 2,205 runs from scores.npz (the float64 verdict `pred`
was stored all along). Not repaired by this: the inherited AUC/AP of the six CPR configs stay computed from the
float32 scores on disk (error of the order of 0.005) until those 300 runs are detected again. 13 tests pass.
