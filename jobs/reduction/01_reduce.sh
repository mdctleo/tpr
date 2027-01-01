#!/bin/bash -l
# Reduction size baselines: one FAuST technique per array task on the unfused construction graphs
# of $DATASET (default CLEARSCOPE_E3, override with RED_DATASET). Task i -> TECHNIQUES[i] of
# common.sh: 0 cpr, 1 nodemerge, 2 pcar, 3 logapprox, 4 winnower, 5 dpr_fd, 6 dpr_sd, 7 fused.
# The gateway passes no environment, so other datasets use a pinned launcher (01_reduce_theia.sh).
# Output $RED/$DATASET/<technique>. A task whose reduction_summary.json exists is skipped. A task
# that finds output without a summary (preempted or killed mid-write) removes that output root and
# starts over, so a resubmission finishes the array. Epochs of 100,000 events, windows emptied by a technique are written empty
# and counted (--allow_empty_windows): these roots are for size measurement, not for detection runs.
# Gateway: standby QoS, array 0-7 all concurrent, 1 GPU (required by the gateway, unused), 4 CPUs,
# 32 GB, 45 min. Manual equivalent from the checkout root:
#   sbatch -A antoniob --qos=standby -p a100-80gb --gres=gpu:1 -c 4 --mem=32G -t 45 --array=0-7 jobs/reduction/01_reduce.sh
source "${RED_JOBS:-/depot/antoniob/data/lin1736/tpr/jobs/reduction}/common.sh" || exit 1
set -uo pipefail
activate_env
cd "$PIDS" || exit 1
TASK=${SLURM_ARRAY_TASK_ID:?run as an array job}
decode_task "$TASK" || exit 1
SRC=$(unfused_root "$DATASET") || exit 1
echo "Start: $(date) job=${SLURM_JOB_ID:-} task=$TASK dataset=$DATASET technique=$TECH"
echo "Source: $SRC"
echo "Output: $OUT"
if compgen -G "$OUT/construction/$DATASET/construction/*/reduction_summary.json" > /dev/null; then
    echo "[skip] $TECH: reduction_summary.json exists under $OUT"
    exit 0
fi
if [ -d "$OUT" ]; then
    case "$OUT" in "$RED"/*) ;; *) echo "refusing to remove $OUT: not under $RED" >&2; exit 1 ;; esac
    echo "[clean] $TECH: output without reduction_summary.json, removing $OUT"
    rm -rf "$OUT" || exit 1
fi
s=$(date +%s)
python scripts/reduce_graphs_faust.py "$DATASET" --technique "$TECH" \
    --artifacts_dir "$SRC" --output_dir "$OUT" --splits train val test \
    --epoch_events "$EPOCH_EVENTS" --allow_empty_windows
rc=$?
echo "Finished: $(date) exit=$rc wall=$(( $(date +%s) - s ))s"
exit $rc
