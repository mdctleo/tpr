#!/bin/bash -l
# TDF fitted on each split's own days, for the tdf_split_* configs (task 0 = KAIROS, 1 = ORTHRUS).
# One fit per split (train days, val day, test days): events from the UNFUSED construction windows
# (prep/<det>_unfused), keys restricted to those present in the fused base graph's windows of the
# same split (compute_tdf_pids.py --keep_keys_construction; its log states how many of the eligible
# keys that is). Settings as tdf_b100: k=100, 99% retained weight, >= 10 events, downsample 50,000.
# Output features/<det>/tdf_split_b100/<split>/<DATASET>_kde_vectors.pt + <DATASET>_tdf_stats.json;
# a split whose vectors file exists is skipped.
source /depot/antoniob/data/lin1736/tpr/jobs/pids_tdf_clearscope/common.sh
set -euo pipefail
activate_env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $PIDS
det=${DETECTORS[${SLURM_ARRAY_TASK_ID:-0}]}
NJ=${SLURM_CPUS_PER_TASK:-16}
BASE=$(base_root $det)
M=$(tdf_model $det)
echo "Start: $(date) det=$det unfused=$(unfused_root $det) keys_from=$BASE host=$(hostname)"
for split in train val test; do
    o=$(feat_dir $det $SPLIT_FEAT)/$split
    if [ -f "$o/${DATASET}_kde_vectors.pt" ]; then echo "[skip] $o"; continue; fi
    s=$(date +%s)
    python compute_tdf_pids.py $M $DATASET --from_construction $(unfused_root $det) \
        --keep_keys_construction $BASE --splits $split --max_components $GR_BOUND --output_dir $o --n_jobs $NJ
    echo "[done] $split wall=$(( $(date +%s) - s ))s -> $o"
done
echo "Finished: $(date)"
