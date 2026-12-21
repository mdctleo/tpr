#!/bin/bash
#SBATCH -p a100-80gb
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --qos=normal
#SBATCH -A antoniob
#SBATCH -o logs/05_summarize.%j.out

# Step 5 of 5: tables from every run.json -> tdf_exp/summary/
#   runs.csv, configs.csv (mean/std over seeds), significance.csv (Mann-Whitney + Holm),
#   stage_table_<det>.csv (stage x config timings), stage1_<det>.json, summary.txt
#   sbatch --dependency=afterany:<04 job> 05_summarize.sh

source /depot/antoniob/data/lin1736/tpr/jobs/pids_tdf_clearscope/common.sh
set -euo pipefail
activate_env
cd $PIDS
python summarize_pids_tdf.py --exp $EXP
