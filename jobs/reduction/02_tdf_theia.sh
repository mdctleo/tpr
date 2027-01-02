#!/bin/bash -l
# Gateway launcher (no arguments): TDF storage on top of the eight THEIA_E3 reduction roots, see
# 02_tdf.sh. Same shape: normal QoS, array 0-7 two at a time, 1 GPU (gateway), 16 CPUs, 64 GB, 90 min.
export RED_DATASET=THEIA_E3
exec bash "${RED_JOBS:-/depot/antoniob/data/lin1736/tpr/jobs/reduction}/02_tdf.sh"
