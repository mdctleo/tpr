#!/bin/bash -l
# Step 2 of 4 (CPU, TensorFlow): the frozen embedding of one graph per array task, trained once with seed 0.
# Array 0-2 -> base, red, cpr (pikachu_grid.py graphs). An existing embedding is skipped.
# Gateway: normal QoS, array of 3, 8 CPUs, 64 GB, 8 h each, after 01_prepare.sh.
source "${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}/common.sh" || exit 1
set -uo pipefail
check_env
G=$("$PY" "$PIK_DIR/pikachu_grid.py" graphs | sed -n "$((${SLURM_ARRAY_TASK_ID:-0} + 1))p")
[ -n "$G" ] || { echo "[ERROR] no graph for task ${SLURM_ARRAY_TASK_ID:-0}"; exit 1; }
echo "[embed] graph=$G"
# shellcheck disable=SC2046
"$PY" "$PIK_DIR/pikachu_run.py" embed --graph "$G" --csv_dir "$PIK_INPUTS" --embed_root "$PIK_EMBED" --seed 0 \
    $(pikachu_params)
rc=$?
echo "Finished: $(date) exit=$rc"
exit $rc
