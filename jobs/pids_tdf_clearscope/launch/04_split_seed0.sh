#!/bin/bash -l
# Seed 0 of the four tdf_split_* KAIROS configs: array task i runs index 210 + i, so tasks
# 0, 5, 10, 15 are tdf_split_b100_d100, tdf_split_b100_d100_concat, tdf_split_red_b100_d100 and
# tdf_split_red_b100_d100_concat at seed 0 (common.sh).
exec bash jobs/pids_tdf_clearscope/04_runs.sh 1 210
