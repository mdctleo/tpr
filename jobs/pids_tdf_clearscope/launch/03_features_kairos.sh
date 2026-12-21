#!/bin/bash -l
# Gateway launcher (no arguments; sbatch runs from the checkout root): step 3 for KAIROS,
# i.e. 03_features.sh task 0. Builds only the missing feature files (today gr_tdf_perm_b100)
# and re-runs the verification checks.
export SLURM_ARRAY_TASK_ID=0
exec bash jobs/pids_tdf_clearscope/03_features.sh
