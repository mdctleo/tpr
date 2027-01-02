#!/bin/bash -l
# TDF storage on top of the reduction baselines: one technique per array task. For $DATASET (default
# CLEARSCOPE_E3, override with RED_DATASET), task i -> TECHNIQUES[i] of common.sh. Fits one TDF per
# edge key (src, dst, edge type) on the UNFUSED graph's timestamps over train, val and test (the
# paper's Algorithm 1: fit before the reduction), keeps the keys present in the technique's reduced
# root $RED/$DATASET/<technique> (the edges that survived), and stores only the DPGMM components:
# k=100, 99% retained weight, downsample above 50,000 inter-arrivals, 200 iterations, seed 42,
# >= 10 events (compute_tdf_pids.py defaults, the paper's setting). Output
# $RED/$DATASET/tdf/<technique>/<DATASET>_kde_vectors.pt + <DATASET>_tdf_stats.json, whose "storage"
# block (numbers, float64/float32 bytes, components) scripts/tdf_storage_summary.py joins with the
# technique's reduction_summary.json. Every task ends by refreshing that CSV,
# $RED/$DATASET/tdf/storage_summary.csv, from whatever stats files exist, so the last task to finish
# leaves the complete table (one file to read; 03_tdf_summary.sh rebuilds it on its own). A task whose
# stats file exists is skipped (the CSV is still refreshed). A task whose technique has no
# reduction_summary.json fails (run 01_reduce.sh first).
# Gateway: normal QoS, array 0-7 two at a time, 1 GPU (required by the gateway, unused), 16 CPUs,
# 64 GB, 90 min. Manual equivalent from the checkout root:
#   sbatch -A antoniob --qos=normal -p a100-80gb --gres=gpu:1 -c 16 --mem=64G -t 90 --array=0-7%2 jobs/reduction/02_tdf.sh
source "${RED_JOBS:-/depot/antoniob/data/lin1736/tpr/jobs/reduction}/common.sh" || exit 1
set -uo pipefail
activate_env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$PIDS" || exit 1
TASK=${SLURM_ARRAY_TASK_ID:?run as an array job}
decode_task "$TASK" || exit 1
SRC=$(unfused_root "$DATASET") || exit 1
TDF_OUT=$(tdf_root "$TECH")
NJ=${SLURM_CPUS_PER_TASK:-16}
echo "Start: $(date) job=${SLURM_JOB_ID:-} task=$TASK dataset=$DATASET technique=$TECH"
echo "Timestamps: $SRC"
echo "Kept edges: $OUT"
echo "Output: $TDF_OUT"
if [ -f "$TDF_OUT/${DATASET}_tdf_stats.json" ]; then
    echo "[skip] $TECH: ${DATASET}_tdf_stats.json exists under $TDF_OUT"
    python scripts/tdf_storage_summary.py "$DATASET" --red_root "$RED"
    exit 0
fi
if ! compgen -G "$OUT/construction/$DATASET/construction/*/reduction_summary.json" > /dev/null; then
    echo "ERROR: $TECH has no reduction_summary.json under $OUT (run 01_reduce.sh first)" >&2
    exit 1
fi
s=$(date +%s)
python compute_tdf_pids.py "$TDF_MODEL" "$DATASET" \
    --from_construction "$SRC" --keep_keys_construction "$OUT" --splits train val test \
    --output_dir "$TDF_OUT" --n_jobs "$NJ"
rc=$?
echo "Finished: $(date) exit=$rc wall=$(( $(date +%s) - s ))s"
[ $rc -eq 0 ] && python scripts/tdf_storage_summary.py "$DATASET" --red_root "$RED"
exit $rc
