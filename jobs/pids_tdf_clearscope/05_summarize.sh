#!/bin/bash
#SBATCH -p htc
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -q public
#SBATCH -A grp_moozmen
#SBATCH -o logs/05_summarize.%j.out
#SBATCH -e logs/05_summarize.%j.err
#SBATCH --export=NONE

# Step 5 of 5: tables from every run.json -> tdf_exp/summary/
#   runs.csv, configs.csv (mean/std over seeds), significance.csv (Mann-Whitney + Holm),
#   stage_table_<det>.csv (stage x config timings), stage1_<det>.json, summary.txt
#   sbatch --dependency=afterany:<04 job> 05_summarize.sh

source /scratch/asawan15/myjobs/projects/default/pids_tdf_clearscope/common.sh
set -euo pipefail
activate_env
cd $PIDS
python summarize_pids_tdf.py --exp $EXP
