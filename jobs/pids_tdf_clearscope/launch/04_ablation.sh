#!/bin/bash -l
# The KAIROS time-slot
# ablation, one run per array task (20 tasks): task i runs index 190 + i,
# i.e. gr_notime, gr_tdf_zscore, gr_tdf_perm, gr_tdf_concat x seeds 0-4 (common.sh).
exec bash jobs/pids_tdf_clearscope/04_runs.sh 1 190
