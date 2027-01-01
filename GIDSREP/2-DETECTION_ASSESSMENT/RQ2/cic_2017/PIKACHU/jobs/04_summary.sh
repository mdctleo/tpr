#!/bin/bash -l
# Step 4 of 4 (CPU, no TensorFlow): adds the inherited view to runs that lack it (pikachu_rescore.py, idempotent),
# then the tables over every run record (pikachu_summary.py, headline view "orig", the collaborator's default:
# all original test flows, removed flows count as not flagged. The reduced and inherited views are in the same
# tables), after a status table of the planned runs (grid_status in common.sh, with the 03_detect.sh task ids
# to resubmit). Unfinished runs are reported as missing, so it may follow the detect array with afterany.
# Gateway: normal QoS, 2 CPUs, 16 GB, 1 h.
source "${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}/common.sh" || exit 1
set -uo pipefail
[ -x "$PY" ] || { echo "[ERROR] no Python at $PY"; exit 1; }
mkdir -p "$PIK_SUMMARY"
grid_status
"$PY" "$PIK_DIR/pikachu_rescore.py" --runs "$PIK_RUNS" --csv "$PIK_INPUTS/cic_20.csv" ${PIK_RESCORE_FLAGS:-} || echo "[WARN] rescore reported failures"
"$PY" "$PIK_DIR/pikachu_summary.py" --runs "$PIK_RUNS" --embed "$PIK_EMBED" --out "$PIK_SUMMARY" --view orig
rc=$?
echo "Finished: $(date) exit=$rc"
exit $rc
