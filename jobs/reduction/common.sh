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

# Unfused construction root (fuse_edge=False, construction stage only) per dataset. Clearscope's was
# built by jobs/pids_tdf_clearscope/01_db_stages.sh; later datasets by 00_construct_<dataset>.sh here.
unfused_root() {
    case $1 in
        CLEARSCOPE_E3) echo $PIDS/tdf_exp/prep/kairos_unfused ;;
        THEIA_E3)      echo $RED/THEIA_E3/unfused ;;
        *) echo "ERROR: no unfused construction root for $1 (add it to jobs/reduction/common.sh)" >&2; return 1 ;;
    esac
}

# Construction flags per dataset: PIDSMaker's tuned KAIROS setting (docs/docs/tuned_systems.md),
# the same construction the paper's detection runs use. Only construction.* enters the graph hash.
construction_flags() {
    case $1 in
        CLEARSCOPE_E3) echo "--construction.time_window_size=1" ;;
        THEIA_E3)      echo "--construction.time_window_size=15" ;;
        *) echo "ERROR: no construction flags for $1" >&2; return 1 ;;
    esac
}

# Postgres (only the 00_construct_* jobs need it; one server at a time on the shared data dir,
# started from scripts/apptainer because its scripts use relative paths). The dumps in $PIDS/data
# are visible inside the container as /data/<name>.dump.
db_up()   { (cd $PIDS/scripts/apptainer && make up); }
db_down() { (cd $PIDS/scripts/apptainer && make down); }
db_exec() { apptainer exec instance://postgres_instance "$@"; }

# TDF storage on top of a technique (02_tdf.sh): components fitted on the unfused graph's timestamps
# over train, val and test for the edges the technique kept. Output $RED/<DATASET>/tdf/<technique>
# (<DATASET>_kde_vectors.pt + <DATASET>_tdf_stats.json); scripts/tdf_storage_summary.py joins them.
TDF_MODEL=kairos_kde_diff          # config name for compute_tdf_pids.py (dataset settings only)
tdf_root() { echo $RED/$DATASET/tdf/$1; }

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
