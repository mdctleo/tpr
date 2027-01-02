#!/bin/bash -l
# Gateway launcher (no arguments): rebuild the TDF storage tables of both E3 datasets,
# $RED/<DATASET>/tdf/storage_summary.csv, from the reduction summaries (01_reduce.sh) and the TDF
# stats + components files (02_tdf.sh) already on disk. Needed only when the array's own refresh
# (the end of every 02_tdf.sh task) predates the files, e.g. an array launched from a commit without
# it; otherwise read the CSV directly. Prints each table. A dataset without a tdf/ directory is
# skipped. Gateway: normal QoS, 1 GPU (required by the gateway, unused), 4 CPUs, 16 GB, 15 min.
# Manual equivalent from the checkout root:
#   sbatch -A antoniob --qos=normal -p a100-80gb --gres=gpu:1 -c 4 --mem=16G -t 15 jobs/reduction/03_tdf_summary.sh
source "${RED_JOBS:-/depot/antoniob/data/lin1736/tpr/jobs/reduction}/common.sh" || exit 1
set -uo pipefail
activate_env
cd "$PIDS" || exit 1
rc=0
for ds in CLEARSCOPE_E3 THEIA_E3; do
    if [ ! -d "$RED/$ds/tdf" ]; then
        echo "[skip] $ds: no $RED/$ds/tdf"
        continue
    fi
    echo "== $ds =="
    python scripts/tdf_storage_summary.py "$ds" --red_root "$RED" || rc=1
done
echo "Finished: $(date) exit=$rc"
exit $rc
