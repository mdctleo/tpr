#!/bin/bash -l
# Gateway launcher (no arguments; sbatch runs from the checkout root): the KAIROS time-slot
# ablation, one run per array task. Submit as an array of 20: task i runs index 190 + i,
# i.e. gr_notime, gr_tdf_zscore, gr_tdf_perm, gr_tdf_concat x seeds 0-4 (common.sh).
exec bash jobs/pids_tdf_clearscope/04_runs.sh 1 190
