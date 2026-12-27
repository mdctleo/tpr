#!/bin/bash
# Shared settings for the log-reduction size baselines (NDSS'27 #1482 rebuttal): every FAuST
# technique applied on its own to the unfused PIDSMaker construction graphs of one E3 dataset, to
# measure nodes, edges and bytes before and after. Separate from the detection experiments under
# jobs/pids_tdf_clearscope (which build prep roots for KAIROS/ORTHRUS) and from GIDSREP.
#
# Layout: $RED/<DATASET>/<technique>/construction/<DATASET>/construction/<hash>/
#           nx/graph_<day>/<window>   reduced windows (same names as the source, may be empty)
#           reduction_summary.json    per split and "total": nodes, edges, bytes before/after
# Epoch = 100,000 events (FAuST offline analysis, Figure 3), see scripts/reduce_graphs_faust.py.

PIDS=${PIDS:-/depot/antoniob/data/lin1736/tpr}      # override only for local dry runs
RED=${RED:-$PIDS/red_exp}
DATASET=${RED_DATASET:-CLEARSCOPE_E3}
EPOCH_EVENTS=100000

export PIDS_LABEL_CACHE_DIR=$PIDS/tdf_exp/label_cache   # node_to_paths.pkl for nodemerge/logapprox/winnower
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1

# loggc is left out: it needs the Postgres database and the raw CDM JSON under /data.
TECHNIQUES=(cpr nodemerge pcar logapprox winnower dpr_fd dpr_sd fused)
N_TASKS=${#TECHNIQUES[@]}

# Unfused construction root (fuse_edge=False, construction stage only) per dataset. Add a dataset
# here once its construction has been built (Postgres job, see jobs/pids_tdf_clearscope/01_db_stages.sh).
unfused_root() {
    case $1 in
        CLEARSCOPE_E3) echo $PIDS/tdf_exp/prep/kairos_unfused ;;
        *) echo "ERROR: no unfused construction root for $1 (add it to jobs/reduction/common.sh)" >&2; return 1 ;;
    esac
}

# decode_task <i> -> TECH, OUT
decode_task() {
    local i=$1
    [ "$i" -ge 0 ] && [ "$i" -lt "$N_TASKS" ] || { echo "ERROR: task $i outside 0..$((N_TASKS - 1))" >&2; return 1; }
    TECH=${TECHNIQUES[$i]}
    OUT=$RED/$DATASET/$TECH
}

# Python environment: $PIDS/.venv from pyproject.toml + uv.lock (uv sync --extra cu117)
activate_env() {
    export PATH=$PIDS/.venv/bin:$PATH
}
