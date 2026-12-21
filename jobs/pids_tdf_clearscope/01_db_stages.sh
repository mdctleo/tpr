#!/bin/bash
#SBATCH -p a100-80gb
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --qos=normal
#SBATCH -A antoniob
#SBATCH -o logs/01_db_stages.%j.out

# Step 1 of 5: the only step that needs Postgres (run nothing else that starts the DB meanwhile).
#   a. prime the ground-truth cache (tdf_exp/label_cache) so steps 2-5 run without a database
#   b. construction stage of the roots that do not exist yet:
#        KAIROS + ORTHRUS fused base (base_root)              - main / temporal families
#        KAIROS + ORTHRUS unfused (fuse_edge=False)            - source graphs of the CPR and NodeMerge families
# Every step is skipped when its done marker exists, so re-submitting is safe.
#   sbatch 01_db_stages.sh

source /depot/antoniob/data/lin1736/tpr/jobs/pids_tdf_clearscope/common.sh
set -euo pipefail
activate_env
db_up
trap db_down EXIT
cd $PIDS
echo "Start: $(date) job=${SLURM_JOB_ID:-} host=$(hostname)"

python scripts/prime_label_cache.py kairos $DATASET $(flags_for kairos) \
    --artifact_dir $(base_root kairos)/ --database_host localhost

for det in kairos orthrus; do
    python scripts/run_stages.py $(base_model $det) $DATASET $(flags_for $det) \
        --artifact_dir $(base_root $det)/ --database_host localhost --until construction
    python scripts/run_stages.py $(base_model $det) $DATASET $(flags_for $det) --construction.fuse_edge=False \
        --artifact_dir $(unfused_root $det)/ --database_host localhost --until construction
done
echo "Finished: $(date)"
