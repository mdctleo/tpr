#!/bin/bash -l
# Gateway launcher (no arguments; sbatch runs from the checkout root): 1-epoch smoke of the two
# ablation configs that change the model, on one GPU, one after the other -> tdf_exp/smoke/.
#   index 190 = kairos gr_notime seed0, index 205 = kairos gr_tdf_concat seed0 (common.sh)
export SMOKE=1
unset SLURM_ARRAY_TASK_ID
bash jobs/pids_tdf_clearscope/04_runs.sh 1 190
exec bash jobs/pids_tdf_clearscope/04_runs.sh 1 205
