#!/bin/bash -l
# GPU backend, step 4: 04_summary.sh over the GPU grid only (runs_gpu -> summary_gpu). Nothing under runs/ or
# summary/ is read or written. Gateway: normal QoS, 2 CPUs, 16 GB, 1 h, after the 03_detect_gpu.sh array.
PIK_ROOT_DEFAULT=/depot/antoniob/data/lin1736/tpr/pikachu_exp
export PIK_ROOT=${PIK_ROOT:-$PIK_ROOT_DEFAULT}
export PIK_RUNS=${PIK_RUNS:-$PIK_ROOT/runs_gpu}
export PIK_SUMMARY=${PIK_SUMMARY:-$PIK_ROOT/summary_gpu}
export PY=${PY:-${PIK_ENV_GPU:-$PIK_ROOT/env_gpu}/bin/python}
JOBS=${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}
case "$PIK_RUNS" in */runs|*/runs/) echo "[ERROR] PIK_RUNS=$PIK_RUNS is the CPU grid"; exit 1;; esac
exec bash "$JOBS/04_summary.sh"
