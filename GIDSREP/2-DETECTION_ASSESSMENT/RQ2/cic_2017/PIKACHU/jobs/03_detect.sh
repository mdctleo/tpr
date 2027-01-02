#!/bin/bash -l
# Step 3 of 4 (CPU, TensorFlow): SEEDS_PER_TASK PiKachu runs of one config per array task, on top of the frozen
# embedding of its graph. Task t -> config t / TASKS_PER_CONFIG, seeds (t % TASKS_PER_CONFIG) * SEEDS_PER_TASK ..
# + SEEDS_PER_TASK - 1 (common.sh, 45 configs x 50 seeds, 10 per task = array 0..224), each seed resolved by
# pikachu_grid.py. A seed is skipped when its run.json says ok AND records the feature file the grid names for
# the config now (run_done), so a resubmission resumes and a repointed config reruns in place. The config's
# feature file must exist before the first run (01_prepare.sh). The trained weights are hashed and deleted
# (no --keep_weights). Needs the embedding written by 02_embed.sh. Exit 1 if any seed failed.
source "${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}/common.sh" || exit 1
set -uo pipefail
check_env
TASK=${SLURM_ARRAY_TASK_ID:-0}
[ "$TASK" -lt "$N_TASKS" ] || { echo "[ERROR] task $TASK outside 0..$((N_TASKS - 1))"; exit 1; }
failed=0
for (( k = 0; k < SEEDS_PER_TASK; k++ )); do
    IDX=$(grid_index "$TASK" "$k")
    eval "$("$PY" "$PIK_DIR/pikachu_grid.py" resolve "$IDX")"
    [ "$CFG_SEED" -eq $(( (TASK % TASKS_PER_CONFIG) * SEEDS_PER_TASK + k )) ] || { echo "[ERROR] index mapping broken: task $TASK k=$k -> seed $CFG_SEED"; exit 1; }
    RUN="$PIK_RUNS/$CFG_NAME/seed$(printf %02d "$CFG_SEED")"
    if run_done "$RUN" "$CFG_FEATURE"; then
        echo "[skip] $CFG_NAME seed$CFG_SEED (done with feature '${CFG_FEATURE:-none}')"; continue
    fi
    FEAT=()
    if [ -n "$CFG_FEATURE" ]; then
        [ -s "$PIK_FEATURES/$CFG_FEATURE" ] || { echo "[ERROR] feature file $PIK_FEATURES/$CFG_FEATURE missing; run 01_prepare.sh first"; exit 1; }
        FEAT=(--feature "$CFG_FEATURE" --mode "$CFG_MODE" --dim "$CFG_DIM")
        if [ -n "${CFG_FEATURE_TEST:-}" ]; then
            [ -s "$PIK_FEATURES/$CFG_FEATURE_TEST" ] || { echo "[ERROR] feature file $PIK_FEATURES/$CFG_FEATURE_TEST missing; run 01_prepare.sh first"; exit 1; }
            FEAT+=(--feature_test "$CFG_FEATURE_TEST")
        fi
    fi
    echo "[run] task=$TASK k=$k index=$IDX config=$CFG_NAME graph=$CFG_GRAPH seed=$CFG_SEED run=$RUN ($(date +%T))"
    s=$(date +%s)
    # PYTHONHASHSEED fixes the iteration order of Python sets for this run (read once, at process start)
    # shellcheck disable=SC2046
    PYTHONHASHSEED=$CFG_SEED "$PY" "$PIK_DIR/pikachu_run.py" detect --graph "$CFG_GRAPH" --csv_dir "$PIK_INPUTS" \
        --embed_root "$PIK_EMBED" --feature_dir "$PIK_FEATURES" --run_dir "$RUN" \
        --config "$CFG_NAME" --seed "$CFG_SEED" ${FEAT[@]+"${FEAT[@]}"} $(pikachu_params)
    rc=$?
    echo "[done] $CFG_NAME seed$CFG_SEED exit=$rc wall=$(( $(date +%s) - s ))s"
    [ "$rc" -eq 0 ] || failed=$(( failed + 1 ))
done
echo "Finished: $(date) task=$TASK failed_seeds=$failed"
[ "$failed" -eq 0 ]
