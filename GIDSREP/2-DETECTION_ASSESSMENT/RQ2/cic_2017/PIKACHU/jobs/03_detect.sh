#!/bin/bash -l
# Step 3 of 4 (CPU, TensorFlow): one PiKachu run per array task on top of the frozen embedding of its graph.
# Task i -> grid index (i / N_SEEDS) * 50 + i % N_SEEDS (common.sh), resolved by pikachu_grid.py: the 44
# configs in the collaborator's order, seeds 0..N_SEEDS-1 each. Array 0..N_TASKS-1 (220 for 5 seeds).
# A run whose run.json says ok is skipped, so a resubmission resumes; the trained weights are hashed and
# deleted (no --keep_weights). Gateway: standby QoS, 8 CPUs, 80 GB, 4 h per task, after 02_embed.sh.
source "${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}/common.sh" || exit 1
set -uo pipefail
check_env
TASK=${SLURM_ARRAY_TASK_ID:-0}
[ "$TASK" -lt "$N_TASKS" ] || { echo "[ERROR] task $TASK outside 0..$((N_TASKS - 1))"; exit 1; }
IDX=$(grid_index "$TASK")
eval "$("$PY" "$PIK_DIR/pikachu_grid.py" resolve "$IDX")"
[ "$CFG_SEED" -eq $(( TASK % N_SEEDS )) ] || { echo "[ERROR] index mapping broken: task $TASK -> seed $CFG_SEED"; exit 1; }
RUN="$PIK_RUNS/$CFG_NAME/seed$(printf %02d "$CFG_SEED")"
if [ -f "$RUN/run.json" ] && grep -q '"status": "ok"' "$RUN/run.json"; then
    echo "[skip] $CFG_NAME seed$CFG_SEED (done)"; exit 0
fi
FEAT=()
if [ -n "$CFG_FEATURE" ]; then FEAT=(--feature "$CFG_FEATURE" --mode "$CFG_MODE" --dim "$CFG_DIM"); fi
echo "[run] task=$TASK index=$IDX config=$CFG_NAME graph=$CFG_GRAPH seed=$CFG_SEED run=$RUN"
s=$(date +%s)
# PYTHONHASHSEED fixes the iteration order of Python sets for this run (read once, at process start)
# shellcheck disable=SC2046
PYTHONHASHSEED=$CFG_SEED "$PY" "$PIK_DIR/pikachu_run.py" detect --graph "$CFG_GRAPH" --csv_dir "$PIK_INPUTS" \
    --embed_root "$PIK_EMBED" --feature_dir "$PIK_FEATURES" --run_dir "$RUN" \
    --config "$CFG_NAME" --seed "$CFG_SEED" ${FEAT[@]+"${FEAT[@]}"} $(pikachu_params)
rc=$?
echo "Finished: $(date) exit=$rc wall=$(( $(date +%s) - s ))s"
exit $rc
