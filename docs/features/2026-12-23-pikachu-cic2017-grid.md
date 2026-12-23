# PiKachu CIC-IDS 2017 grid on Gilbreth

## Summary
The collaborator rebuilt the PiKachu experiment on CIC-IDS 2017 as an EULER-mirroring grid (44 configs,
frozen embeddings, seeded runs, FAuST CPR on the flow log, TDF fitted before or after CPR). This change
brings the necessary files into our tree, points the CPR step at our own `reduction/faust_filters.py`
(switched to the first-only retention the collaborator and the paper's Algorithm 3 use), and adds
argument-free launchers for the gateway so the grid runs on Gilbreth with 5 seeds per config (220 runs).

## Files touched
- reduction/faust_filters.py: modified, one CPR core loop (`_cpr_core`) with first-only retention, `cpr(window)` and new `cpr_flows(src, dst)` feed it
- GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/anomaly_detection.py: replaced by the collaborator's (dict node lookup, parallel scoring pool, blockwise log loss, timing attributes)
- GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/pikachu.py: replaced (worker count capped to the allocation)
- GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/pikachu_{grid,run,scoring,features,summary,tdf}.py, requirements_pikachu.txt: new, verbatim copies
- GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/pikachu_cpr.py: new, imports `cpr_flows` from our module instead of the collaborator's `faust-reduction` directory
- GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs/{common.sh,01_prepare.sh,02_embed.sh,03_detect.sh,04_summary.sh}: new launchers (`common.sh` sourced by absolute cluster path, `PIK_JOBS` override. `grid_status` reports the planned runs)
- GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/.gitignore: new (weights/, __pycache__/, grid/)

## Requirements
1. All PiKachu code, launchers and the requirements file live under `GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/`. The only outward import is our CPR in `reduction/faust_filters.py`.
2. `anomaly_detection.py` and `pikachu.py` are replaced by the collaborator's versions. `utils.py`, `CTDNE/`, `main.py`, `hv_attacks_config.py` stay as they are.
3. `pikachu_grid.py`, `pikachu_run.py`, `pikachu_scoring.py`, `pikachu_features.py`, `pikachu_summary.py`, `pikachu_tdf.py`, `requirements_pikachu.txt` are copied verbatim. Their sbatch files, env script, submit chain, results, logs and handoff are not copied.
4. `reduction/faust_filters.py` switches CPR to first-only retention: a redundant repeat is dropped and the kept edge's end moves forward, matching the collaborator's `cpr_batch` and the paper's Algorithm 3. No flag. `cpr(window)` for provenance edges and new `cpr_flows(src, dst)` for host-flow logs share one core loop. Docstrings state the change and that the existing KAIROS gr-family results were produced with the earlier first-and-last rule. The module imports under Python 3.8 with only numpy and the repo root on the path.
5. `pikachu_cpr.py` imports `cpr_flows` from our module and runs it in 100,000-row batches. On the full `cic_20.csv` its keep mask equals the collaborator's `cpr_batch` output: 1,055,400 flows kept, 62.716 percent removed.
6. Launchers `jobs/common.sh`, `01_prepare.sh`, `02_embed.sh`, `03_detect.sh`, `04_summary.sh` are argument-free, start with `#!/bin/bash -l`, run from the checkout root, and take every path from `common.sh`.
7. `common.sh` sets the checkout, `PIK_DATA=<checkout>/data/cic_2017`, `PIK_ROOT=/depot/antoniob/data/lin1736/tpr/pikachu_exp` with `env/ inputs/ features/ embeddings/ runs/ summary/`, the collaborator's parameters (trainwin 25, alpha 0.001, support 15, iter 10, epoch 50, walklen 500, numwalk 1, dim 100), the CSV check (sha256, 2,830,742 rows, 557,646 attacks), and aborts if the output filesystem has under 50 GB free.
8. `01_prepare.sh` builds the venv at `PIK_ROOT/env` with uv (Python 3.8, `requirements_pikachu.txt`) when missing, checks the imports, checks the CSV, builds `cic_20_red.csv` and `cic_20_cpr.csv`, builds all 20 feature files (skipping existing ones), and fails if any is missing.
9. `02_embed.sh` is an array of 3 (base, red, cpr), frozen embedding with seed 0, skips an existing embedding.
10. `03_detect.sh` is an array of 220. Task i maps to grid index (i / 5) × 50 + (i % 5), resolved through `pikachu_grid.py resolve`, so configs stay in the collaborator's order and seeds are 0 to 4. Finished runs (status ok) are skipped. Weights are deleted after hashing. `PYTHONHASHSEED` is the seed, `PIKACHU_WORKERS` the allocated CPUs.
11. `04_summary.sh` runs `pikachu_summary.py` over the runs with the collaborator's default view (orig) into `PIK_ROOT/summary`.
12. A local smoke test in a scratchpad Python 3.8 venv runs prepare, embed, detect and summary on a slice of the CSV with few epochs, then is removed.

## Functions
### `reduction.faust_filters._cpr_core(n: int, events) -> (keep: np.ndarray[bool], repeats: int, new_flows: int, edges: int)`
Purpose: FAuST CPR (Algorithm 3) over one batch of events in log order, first-only retention.
Input: `n` rows. `events` yields `(i, key, watch, mark)`: edge key, markers that signal a new flow when moved after the live edge's end, marker this event sets.
Output: keep mask (a repeat with no new flow since the live edge's end is dropped and becomes the new end), counts.

### `reduction.faust_filters.cpr(window: WindowEdges) -> (keep, stats)`
Purpose: CPR over a PIDSMaker provenance window (reads and writes, OPEN/EXECUTE/CONNECT/CLONE pass through). Same signature and stats keys as before (`edges_in`, `edges_kept`, `repeats_seen`, `repeats_with_new_flow`, `removed_per_etype`). Retention changed from first-and-last to first-only.

### `reduction.faust_filters.cpr_flows(src: np.ndarray, dst: np.ndarray) -> (keep, stats)`
Purpose: CPR over a host-flow log in log order. Every flow is a write src -> dst and dst receives. One call per batch (the caller resets state).
Output: keep mask and stats `events, kept, removed, merged, repeats_seen, repeats_with_new_flow, pairs`.

### `pikachu_cpr.py --csv cic_20.csv --out_dir DIR [--trainwin 25] [--which red cpr]`
Reads the flow CSV, writes `cic_20_red.csv` (global first-occurrence dedup), `cic_20_cpr.csv` (CPR in 100,000-row batches via `cpr_flows`) and `reduction_summary.json` (counts, `retain: first`, `rule`).

### Launchers (`jobs/`, argument-free, run from the checkout root)
- `01_prepare.sh`: venv build if missing, space/env/data checks, reduced logs, 20 feature files into `PIK_ROOT/features`.
- `02_embed.sh`: array task 0..2 -> graph base/red/cpr, `pikachu_run.py embed --seed 0` into `PIK_ROOT/embeddings/<graph>`.
- `03_detect.sh`: array task 0..219 -> grid index via `grid_index`, `pikachu_run.py detect` into `PIK_ROOT/runs/<config>/seed0N/{run.json,scores.npz}`.
- `04_summary.sh`: `pikachu_grid.py status` then `pikachu_summary.py --view orig` into `PIK_ROOT/summary`.
Environment overrides (`PIDS, PIK_DIR, PIK_DATA, PIK_ROOT, PY, N_SEEDS, PIK_*, CIC20_*, MIN_FREE_GB`) exist for the local smoke test only.

## Control and data flow
```
data/cic_2017/cic_20.csv ──► 01_prepare.sh ──► pikachu_cpr.py ──► reduction/faust_filters.cpr_flows
                                 │                   └─► inputs/{cic_20_red.csv, cic_20_cpr.csv, reduction_summary.json}
                                 └─► pikachu_features.py (x20, uses pikachu_tdf.py) ──► features/*.pkl
inputs/ ──► 02_embed.sh (x3) ──► pikachu_run.py embed ──► pikachu.py / CTDNE ──► embeddings/<graph>/
inputs/ + features/ + embeddings/ ──► 03_detect.sh (x220) ──► pikachu_run.py detect
        ──► anomaly_detection.py (edge-probability weights, scoring) + pikachu_scoring.py (reduced/orig views)
        ──► runs/<config>/seed0N/{run.json, scores.npz}
runs/ ──► 04_summary.sh ──► pikachu_summary.py ──► summary/*.csv
```

## Verification
2026-12-23, independent verifier (fresh agent, no conversation context), local only.

Confirmed: all 12 requirements. Copied files byte-identical to the collaborator's. `main.py`, `utils.py`,
`CTDNE/`, `hv_attacks_config.py` unchanged from HEAD. `cpr_flows` equals the collaborator's `cpr_batch`
(first, seq) on the full `cic_20.csv` (1,055,400 kept, 62.716 percent removed, first-and-last would keep
1,399,781) and on 3,000 random fuzz logs with zero mismatches. Synthetic provenance window gives the
hand-derived first-only mask with passthrough types untouched. Module imports under Python 3.8 without
torch. Chain (prepare, embed x3, detect for tasks 0, 5, 10, 190, 219, summary) ran on a 1-in-50 slice of
the CSV. Skip path, out-of-range task (220) and weight deletion confirmed from the run records.

Findings and decisions:
1. Launchers located `common.sh` via `BASH_SOURCE`, which breaks under Slurm's spool copy. Fixed: sourced by
   the absolute cluster path with a `PIK_JOBS` override. Spool simulation re-verified.
2. sha256 mismatch of the CSV only warns (rows and attacks enforced). Left as the collaborator had it. The
   cluster file's hash was verified at upload.
3. Free-space check runs only in `01_prepare.sh`. Left by decision (one estimate before the runs start).
4. `pikachu_grid.py status` counted 50 seeds and printed grid indices. Fixed: `grid_status` in `common.sh`
   reports the planned seeds and the `03_detect.sh` task ids. Re-verified against the unfinished runs.
5. `common.sh` shebang is `#!/bin/bash` (only sourced). Left.
6. `faust_filters.py` transitively imports `pidsmaker/utils/dataset_utils.py` (pure tables). Noted.
7. Verbatim copies mention the collaborator's handoff and `prepare_pikachu.sh`, which are not in this repo. Noted.

Not verifiable locally: behaviour on Gilbreth (venv build with uv on a compute node, full-size memory and
time per run). The first cluster submissions cover these.
