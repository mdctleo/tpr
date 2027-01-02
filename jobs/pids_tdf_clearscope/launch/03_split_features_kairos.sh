#!/bin/bash -l
# The split-fitted TDF files of KAIROS (03_split_features.sh task 0): train, val and test fits
# under tdf_exp/features/kairos/tdf_split_b100/.
export SLURM_ARRAY_TASK_ID=0
exec bash jobs/pids_tdf_clearscope/03_split_features.sh
