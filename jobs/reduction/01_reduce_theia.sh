#!/bin/bash -l
# Gateway launcher (no arguments): the eight reduction techniques on the unfused THEIA_E3 graphs
# built by 00_construct_theia.sh. Array task i -> TECHNIQUES[i] of common.sh, output
# $RED/THEIA_E3/<technique>. Same shape as the Clearscope run: 1 GPU per task (gateway), 4 CPUs,
# 32 GB, 45 min; normal QoS with 2 tasks at a time.
export RED_DATASET=THEIA_E3
exec bash "${RED_JOBS:-/depot/antoniob/data/lin1736/tpr/jobs/reduction}/01_reduce.sh"
