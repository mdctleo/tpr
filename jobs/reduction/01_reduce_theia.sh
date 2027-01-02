#!/bin/bash -l
# The eight reduction techniques on the unfused THEIA_E3 graphs built by 00_construct_theia.sh
# (RED_DATASET pinned here). Array task i -> TECHNIQUES[i] of common.sh, output
# $RED/THEIA_E3/<technique>.
export RED_DATASET=THEIA_E3
exec bash "${RED_JOBS:-/depot/antoniob/data/lin1736/tpr/jobs/reduction}/01_reduce.sh"
