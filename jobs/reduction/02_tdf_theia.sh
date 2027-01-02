#!/bin/bash -l
# TDF storage on top of the eight THEIA_E3 reduction roots, see 02_tdf.sh (RED_DATASET pinned here).
export RED_DATASET=THEIA_E3
exec bash "${RED_JOBS:-/depot/antoniob/data/lin1736/tpr/jobs/reduction}/02_tdf.sh"
