#!/bin/bash
#SBATCH -p htc
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH -q public
#SBATCH -A grp_moozmen
#SBATCH -o logs/01_db_stages.%j.out
#SBATCH -e logs/01_db_stages.%j.err
#SBATCH --export=NONE

# Step 1 of 5: the only step that needs Postgres (run nothing else that starts the DB meanwhile).
#   a. prime the ground-truth cache (tdf_exp/label_cache) so steps 2-5 run without a database
#   b. construction stage of the roots that do not exist yet:
#        ORTHRUS fused base (tdf_exp/prep/orthrus_base)        - main / temporal families
#        KAIROS + ORTHRUS unfused (fuse_edge=False)            - source graphs of the CPR family
#      (KAIROS fused base = existing artifacts_clearscope_temporal, same flags as the paper runs)
# Every step is skipped when its done marker exists, so re-submitting is safe.
#   sbatch 01_db_stages.sh

source /scratch/asawan15/myjobs/projects/default/pids_tdf_clearscope/common.sh
set -euo pipefail
activate_env
db_up
trap db_down EXIT
cd $PIDS
echo "Start: $(date) job=${SLURM_JOB_ID:-} host=$(hostname)"

python scripts/prime_label_cache.py kairos $DATASET $(flags_for kairos) \
    --artifact_dir $(base_root kairos)/ --database_host localhost

python scripts/run_stages.py $(base_model orthrus) $DATASET $(flags_for orthrus) \
    --artifact_dir $(base_root orthrus)/ --database_host localhost --until construction

for det in kairos orthrus; do
    python scripts/run_stages.py $(base_model $det) $DATASET $(flags_for $det) --construction.fuse_edge=False \
        --artifact_dir $(unfused_root $det)/ --database_host localhost --until construction
done
echo "Finished: $(date)"
