#!/bin/bash
#SBATCH -p a100-80gb
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --qos=normal
#SBATCH -A antoniob
#SBATCH -o logs/04_runs.%A_%a.out

# Step 4 of 5: one PIDSMaker training + evaluation per array index (no database: the ground
# truth comes from tdf_exp/label_cache). index -> (detector, config, seed), see common.sh:
#   KAIROS 0-229 | ORTHRUS 230-459; within a detector: config = (i % 230) / 5, seed = i % 5
#   configs: base red tdf_b{5,10,100}_d{20,40,60,80,100,200,500,1000} hist{5,10,100} q{5,10,100}
#            gr_base gr_tdf_all gr_tdf_trainval (160-174)  nm_base nm_tdf_all nm_tdf_trainval (175-189)
#            gr_notime gr_tdf_zscore gr_tdf_perm gr_tdf_concat (190-209, time-slot ablation)
#            tdf_split_b100_d100 tdf_split_b100_d100_concat tdf_split_red_b100_d100 tdf_split_red_b100_d100_concat
#            (210-229, TDF fitted on each split's own days; 03_split_features.sh)
# Each run gets tdf_exp/runs/<det>/<cfg>/seed<k>/ with construction..feat_inference linked
# read-only from its prep root and its own batching/training/evaluation; node featurization
# is therefore frozen per family (paper Sec. VII). The training seed is PIDS_TRAIN_SEED.
# run.json in that directory holds the timing of every stage (pidsmaker/utils/run_timing.py)
# and per-epoch metrics; runs with run.json status "ok" are skipped, so re-submitting resumes.
#
# Arguments: RUNS_PER_TASK OFFSET (default 1 0); array task t runs indices OFFSET + t*RUNS_PER_TASK .. + RUNS_PER_TASK-1.
# SMOKE=1 in the environment runs one epoch into tdf_exp/smoke/ instead. Two live arrays must never cover
# the same index (a task wipes its run dir when it starts).
# Argument-free wrappers: launch/04_ablation.sh (array 0-19 -> indices 190-209), launch/04_ablation_smoke.sh
# and launch/04_split_seed0.sh (array tasks 0,5,10,15 -> indices 210,215,220,225, seed 0 of the four
# tdf_split_* configs).

RPT=${1:-1}
OFFSET=${2:-0}
source /depot/antoniob/data/lin1736/tpr/jobs/pids_tdf_clearscope/common.sh
activate_env
cd $PIDS
echo "Start: $(date) job=${SLURM_JOB_ID:-} task=${SLURM_ARRAY_TASK_ID:-} host=$(hostname) RPT=$RPT OFFSET=$OFFSET SMOKE=${SMOKE:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

RUNS=$EXP/runs
EPOCH_ARGS=""
if [ "${SMOKE:-0}" = 1 ]; then RUNS=$EXP/smoke; EPOCH_ARGS="--training.num_epochs=1"; fi

for ((j = 0; j < RPT; j++)); do
    idx=$(( OFFSET + ${SLURM_ARRAY_TASK_ID:-0} * RPT + j ))
    [ "$idx" -ge "$N_TOTAL" ] && break
    decode_index $idx
    config_spec $DET $CFG || continue
    RD=$RUNS/$DET/$CFG/seed$SEED

    if [ -f "$RD/run.json" ] && grep -q '"status": "ok"' "$RD/run.json"; then
        echo "[skip] $DET $CFG seed$SEED (done)"; continue
    fi
    if [ ! -f "$PREP/feat_inference/$DATASET/feat_inference/$(feat_hash $PREP)/done.txt" ]; then
        echo "[ERROR] prep root not ready: $PREP"; continue
    fi
    if [[ "$EXTRA" == *kde_vectors_dir=* ]]; then
        V=$(echo "$EXTRA" | sed -E 's/.*kde_vectors_dir=([^ ]+).*/\1/')
        if [[ "$EXTRA" == *split_vectors=True* ]]; then
            for sp in train val test; do
                [ -f "$V/$sp/${DATASET}_kde_vectors.pt" ] || { echo "[ERROR] missing features $V/$sp"; V=""; break; }
            done
            [ -n "$V" ] || continue
        else
            [ -f "$V/${DATASET}_kde_vectors.pt" ] || { echo "[ERROR] missing features $V"; continue; }
        fi
    fi
    # tainted-batch timing needs the family's TDF file (a missing one is only a warning inside training)
    [ -f "$TAINT/${DATASET}_kde_vectors.pt" ] || { echo "[ERROR] missing taint vectors $TAINT"; continue; }

    rm -rf "$RD"
    make_run_root "$PREP" "$RD"
    export PIDS_RUN_JSON=$RD/run.json PIDS_TRAIN_SEED=$SEED PIDS_RUN_LABEL="$DET/$CFG/seed$SEED"
    export PIDS_TAINT_VECTORS_DIR=$TAINT
    echo "[run $idx] $DET $CFG seed$SEED model=$MODEL prep=$PREP $(date +%T)"
    s=$(date +%s)
    python -m pidsmaker.main $MODEL $DATASET $(flags_for $DET) $EXTRA $EPOCH_ARGS \
        --force_restart=batching --artifact_dir $RD/ --database_host localhost > "$RD/run.log" 2>&1
    rc=$?
    echo "wall_seconds: $(( $(date +%s) - s ))  exit: $rc" >> "$RD/run.log"
    echo "[done $idx] exit=$rc wall=$(( $(date +%s) - s ))s"
done
echo "Finished: $(date)"
