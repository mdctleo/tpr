#!/bin/bash -l
# GPU backend, step 3: the same detect array as 03_detect.sh (SEEDS_PER_TASK seeds of one config per task, common.sh),
# run with anomaly_detection_gpu.py (PIKACHU_BACKEND=gpu) from the env_gpu venv, writing under pikachu_exp/runs_gpu so
# the CPU grid in runs/ is never read or written. 03_detect.sh itself is executed unchanged with the three variables
# exported. Afterwards, for every seed of the task whose GPU run is ok and that the CPU grid also holds, pikachu_compare.py
# checks the two run directories flow by flow and writes compare.json next to the GPU run (a failed comparison does
# not fail the task). Gateway: standby QoS, 1 GPU, 4 CPUs, 64 GB, 60 min per task (10 runs of about 225 s), after
# 01_prepare_gpu.sh and a 01_prepare.sh that built every feature file.
PIK_ROOT_DEFAULT=/depot/antoniob/data/lin1736/tpr/pikachu_exp
export PIK_ROOT=${PIK_ROOT:-$PIK_ROOT_DEFAULT}
export PIK_RUNS=${PIK_RUNS:-$PIK_ROOT/runs_gpu}
export PY=${PY:-${PIK_ENV_GPU:-$PIK_ROOT/env_gpu}/bin/python}
export PIKACHU_BACKEND=gpu
export PIKACHU_DEVICE=${PIKACHU_DEVICE:-cuda}
JOBS=${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}
[ -x "$PY" ] || { echo "[ERROR] no Python at $PY; run 01_prepare_gpu.sh first"; exit 1; }
case "$PIKACHU_DEVICE" in
    cuda*) "$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'" || { echo "[ERROR] $PY has no CUDA torch"; exit 1; };;
    *) "$PY" -c "import torch" || { echo "[ERROR] $PY cannot import torch"; exit 1; }; echo "[warn] PIKACHU_DEVICE=$PIKACHU_DEVICE (local dry run)";;
esac
case "$PIK_RUNS" in */runs|*/runs/) echo "[ERROR] PIK_RUNS=$PIK_RUNS is the CPU grid; GPU runs go to runs_gpu"; exit 1;; esac
bash "$JOBS/03_detect.sh"
rc=$?
source "$JOBS/common.sh" >/dev/null || exit 1
TASK=${SLURM_ARRAY_TASK_ID:-0}
for (( k = 0; k < SEEDS_PER_TASK; k++ )); do
    eval "$("$PY" "$PIK_DIR/pikachu_grid.py" resolve "$(grid_index "$TASK" "$k")")"
    SEED=$(printf %02d "$CFG_SEED")
    CPU_RUN="$PIK_ROOT/runs/$CFG_NAME/seed$SEED"
    GPU_RUN="$PIK_RUNS/$CFG_NAME/seed$SEED"
    if [ -f "$CPU_RUN/run.json" ] && grep -q '"status": "ok"' "$CPU_RUN/run.json" && run_done "$GPU_RUN" "$CFG_FEATURE"; then
        "$PY" "$PIK_DIR/pikachu_compare.py" --cpu "$CPU_RUN" --gpu "$GPU_RUN" --out "$GPU_RUN/compare.json"
        echo "[compare] exit=$? ($CFG_NAME seed$CFG_SEED)"
    fi
done
exit $rc
