#!/bin/bash
#SBATCH -p htc
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH --gres=gpu:a100:1
#SBATCH -t 04:00:00
#SBATCH -q public
#SBATCH -A grp_moozmen
#SBATCH -o logs/04_runs.%A_%a.out
#SBATCH -e logs/04_runs.%A_%a.err
#SBATCH --export=NONE

# Step 4 of 5: one PIDSMaker training + evaluation per array index (no database: the ground
# truth comes from tdf_exp/label_cache). index -> (detector, config, seed), see common.sh:
#   KAIROS 0-174 | ORTHRUS 175-349; within a detector: config = (i % 175) / 5, seed = i % 5
#   configs: base red tdf_b{5,10,100}_d{20,40,60,80,100,200,500,1000} hist{5,10,100} q{5,10,100}
#            gr_base gr_tdf_all gr_tdf_trainval
# Each run gets tdf_exp/runs/<det>/<cfg>/seed<k>/ with construction..feat_inference linked
# read-only from its prep root and its own batching/training/evaluation; node featurization
# is therefore frozen per family (paper Sec. VII). The training seed is PIDS_TRAIN_SEED.
# run.json in that directory holds the timing of every stage (pidsmaker/utils/run_timing.py)
# and per-epoch metrics; runs with run.json status "ok" are skipped, so re-submitting resumes.
#
#   sbatch --dependency=afterok:<03 job> --array=0-349 04_runs.sh          # all 350 runs
#   sbatch --array=0-349%40 04_runs.sh                                     # at most 40 at a time
#   sbatch --array=0 04_runs.sh 1 0                                        # args: RUNS_PER_TASK OFFSET
#   SMOKE=1 sbatch --export=ALL,SMOKE=1 --array=0,10 04_runs.sh            # 1-epoch check -> tdf_exp/smoke/

RPT=${1:-1}
OFFSET=${2:-0}
source /scratch/asawan15/myjobs/projects/default/pids_tdf_clearscope/common.sh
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
        [ -f "$V/${DATASET}_kde_vectors.pt" ] || { echo "[ERROR] missing features $V"; continue; }
    fi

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
