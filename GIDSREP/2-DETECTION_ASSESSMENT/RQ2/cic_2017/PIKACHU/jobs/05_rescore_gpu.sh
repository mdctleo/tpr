#!/bin/bash -l
# GPU grid, inherited-view repair (2027-01-01): pikachu_rescore.py --force over runs_gpu, one shard of the run
# directories per array task (--shard TASK/COUNT, from Slurm's array variables), so the 2,205 runs of the grid are
# recomputed once with the verdict-inheritance rule (pikachu_scoring.py: the view had re-thresholded the float32
# scores and lost a block of 246k tied attack flows in most base seeds). Detection outputs are untouched; run.json
# and scores.npz are rewritten atomically. Run 04_summary_gpu.sh afterwards (its own rescore then skips every run).
# Gateway: standby QoS, 1 GPU (idle: the gateway refuses CPU-only jobs), 2 CPUs, 16 GB, array 0..7, 45 min per task
# (about 276 runs of 5 s each).
PIK_ROOT_DEFAULT=/depot/antoniob/data/lin1736/tpr/pikachu_exp
export PIK_ROOT=${PIK_ROOT:-$PIK_ROOT_DEFAULT}
export PIK_RUNS=${PIK_RUNS:-$PIK_ROOT/runs_gpu}
export PY=${PY:-${PIK_ENV_GPU:-$PIK_ROOT/env_gpu}/bin/python}
JOBS=${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}
case "$PIK_RUNS" in */runs|*/runs/) echo "[ERROR] PIK_RUNS=$PIK_RUNS is the CPU grid"; exit 1;; esac
source "$JOBS/common.sh" || exit 1
set -uo pipefail
[ -x "$PY" ] || { echo "[ERROR] no Python at $PY"; exit 1; }
SHARD="${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}"
"$PY" "$PIK_DIR/pikachu_rescore.py" --runs "$PIK_RUNS" --csv "$PIK_INPUTS/cic_20.csv" --force --shard "$SHARD"
rc=$?
echo "Finished: $(date) exit=$rc"
exit $rc
