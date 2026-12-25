#!/bin/bash
# Shared settings of the PiKachu CIC-IDS 2017 grid on Gilbreth (NDSS'27 rebuttal; counterpart of the
# EULER gids_n50* runs and of jobs/pids_tdf_clearscope for KAIROS). Sourced by 01_prepare.sh ..
# 04_summary.sh, which are argument-free so the gateway can submit them from the checkout root.
# Every variable has a default for the cluster; the local smoke test overrides them from the environment.
# Slurm runs a copy of the batch script from its spool directory, so the launchers source this file by
# its path on the cluster (override: PIK_JOBS), never relative to $0 or BASH_SOURCE.
#
# Grid: pikachu_grid.py (44 configs, the collaborator's order and numbering, grid index = config * 50 + seed).
# This run uses seeds 0..N_SEEDS-1 of every config: 03_detect.sh task i -> grid index (i / N_SEEDS) * 50 + i % N_SEEDS.

PIDS=${PIDS:-/depot/antoniob/data/lin1736/tpr}
PIK_DIR=${PIK_DIR:-$PIDS/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU}
PIK_DATA=${PIK_DATA:-$PIDS/data/cic_2017}            # holds cic_20.csv (rsynced, not in git)
PIK_ROOT=${PIK_ROOT:-$PIDS/pikachu_exp}               # every output, outside the git tree
PIK_ENV=${PIK_ENV:-$PIK_ROOT/env}                     # Python 3.8 venv (requirements_pikachu.txt), built by 01_prepare.sh
PIK_INPUTS=$PIK_ROOT/inputs                           # cic_20.csv (link), cic_20_red.csv, cic_20_cpr.csv, reduction_summary.json
PIK_FEATURES=$PIK_ROOT/features                       # the 20 per-edge feature files
PIK_EMBED=$PIK_ROOT/embeddings                        # one frozen embedding per graph (base, red, cpr)
PIK_RUNS=${PIK_RUNS:-$PIK_ROOT/runs}                  # runs/<config>/seed<NN>/{run.json,scores.npz}; the GPU launchers set runs_gpu
PIK_SUMMARY=${PIK_SUMMARY:-$PIK_ROOT/summary}         # the GPU launchers set summary_gpu
PY=${PY:-$PIK_ENV/bin/python}

N_SEEDS=${N_SEEDS:-5}
GRID_SEEDS=50                                         # pikachu_grid.py N_SEEDS: seeds per config in the grid numbering
N_CONFIGS=44
N_TASKS=$(( N_CONFIGS * N_SEEDS ))                    # 03_detect.sh array 0..N_TASKS-1

# PiKachu parameters (collaborator's run_pikachu_experiments.sh: DIM=100, TRAINWIN=25, EPOCHS=50, ITER=10, LR=0.001, SUPPORT=15)
PIK_TRAINWIN=${PIK_TRAINWIN:-25}
PIK_ALPHA=${PIK_ALPHA:-0.001}
PIK_SUPPORT=${PIK_SUPPORT:-15}
PIK_ITER=${PIK_ITER:-10}
PIK_EPOCH=${PIK_EPOCH:-50}
PIK_WALKLEN=${PIK_WALKLEN:-500}
PIK_NUMWALK=${PIK_NUMWALK:-1}

# cic_20.csv as produced by 1-DATA_PROCESSING/cic_2017/process_cic_2017.py (the copy the EULER runs used)
CIC20_SHA256=${CIC20_SHA256:-f0b7b69c43af0fe85b7280cdee08045044c3882cd6c16b7e6bafa48e344f207c}
CIC20_ROWS=${CIC20_ROWS:-2830742}
CIC20_ATTACKS=${CIC20_ATTACKS:-557646}

MIN_FREE_GB=${MIN_FREE_GB:-50}                        # abort before writing when the output filesystem is nearly full

export TF_CPP_MIN_LOG_LEVEL=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PIKACHU_WORKERS=${PIKACHU_WORKERS:-${SLURM_CPUS_PER_TASK:-8}}   # scoring pool (anomaly_detection.py)

echo "Start: $(date) job=${SLURM_JOB_ID:-} task=${SLURM_ARRAY_TASK_ID:-} host=${HOSTNAME:-$(hostname 2>/dev/null)} cpus=${SLURM_CPUS_PER_TASK:-?} root=$PIK_ROOT"

check_space() {   # free space under PIK_ROOT in GB (the directory is created first so df sees the right filesystem)
    mkdir -p "$PIK_ROOT"
    local avail
    avail=$(df -BG --output=avail "$PIK_ROOT" | tail -1 | tr -dc '0-9')
    if [ -z "$avail" ] || [ "$avail" -lt "$MIN_FREE_GB" ]; then
        echo "[ERROR] ${avail:-?} GB free under $PIK_ROOT, need at least $MIN_FREE_GB GB"; exit 1
    fi
    echo "[ok] $avail GB free under $PIK_ROOT"
}

check_env() {     # TensorFlow, gensim 3.8, networkx and sklearn must import from the PiKachu venv
    [ -x "$PY" ] || { echo "[ERROR] no Python at $PY; run 01_prepare.sh first"; exit 1; }
    if ! "$PY" -c "import tensorflow, gensim, networkx, sklearn; assert gensim.__version__.startswith('3.8')" >/dev/null 2>&1; then
        echo "[ERROR] $PY cannot import tensorflow / gensim 3.8 / networkx / sklearn (requirements_pikachu.txt)"; exit 1
    fi
}

check_data() {    # the flow log must be the file the EULER runs used
    local csv="$PIK_DATA/cic_20.csv"
    [ -s "$csv" ] || { echo "[ERROR] $csv not found"; exit 1; }
    "$PY" - "$csv" "$CIC20_ROWS" "$CIC20_ATTACKS" "$CIC20_SHA256" <<'PYEOF'
import hashlib, sys
import pandas as pd
csv, rows, attacks, sha = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
df = pd.read_csv(csv, usecols=["label"])
if len(df) != rows or int(df["label"].sum()) != attacks:
    sys.exit(f"[ERROR] {csv}: {len(df):,} rows, {int(df['label'].sum()):,} attacks; expected {rows:,} and {attacks:,}")
h = hashlib.sha256()
with open(csv, "rb") as f:
    for block in iter(lambda: f.read(1 << 22), b""):
        h.update(block)
if h.hexdigest() != sha:
    print(f"[WARN] {csv}: sha256 differs from the EULER copy, but rows and attacks match; continuing")
else:
    print(f"[ok] {csv}: sha256 matches, {rows:,} rows, {attacks:,} attacks")
PYEOF
}

pikachu_params() {   # arguments shared by the embed and detect stages
    echo "--trainwin $PIK_TRAINWIN --alpha $PIK_ALPHA --support $PIK_SUPPORT --iter $PIK_ITER --epoch $PIK_EPOCH --walklen $PIK_WALKLEN --numwalk $PIK_NUMWALK"
}

grid_index() {       # array task -> grid index of pikachu_grid.py
    echo $(( ($1 / N_SEEDS) * GRID_SEEDS + $1 % N_SEEDS ))
}

grid_status() {      # ok / failed / missing runs per config over the seeds this run plans, and the 03_detect.sh tasks to (re)submit
    "$PY" - "$PIK_DIR" "$PIK_RUNS" "$N_SEEDS" "$GRID_SEEDS" <<'PYEOF'
import json, os, sys
pik_dir, runs, n_seeds, grid_seeds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, pik_dir)
import pikachu_grid as grid
assert grid.N_SEEDS == grid_seeds, f"pikachu_grid.N_SEEDS is {grid.N_SEEDS}, common.sh GRID_SEEDS is {grid_seeds}"
todo, tot_ok = [], 0
print(f"{'config':28} {'ok':>4} {'failed':>6} {'missing':>7}")
for ci, c in enumerate(grid.CONFIGS):
    ok = failed = missing = 0
    for seed in range(n_seeds):
        path = os.path.join(runs, c["name"], f"seed{seed:02d}", "run.json")
        st = None
        if os.path.exists(path):
            try:
                with open(path) as f:
                    st = json.load(f).get("status")
            except (OSError, ValueError):
                st = "unreadable"
        if st == "ok":
            ok += 1
        else:
            todo.append(ci * n_seeds + seed)
            if st is None:
                missing += 1
            else:
                failed += 1
    tot_ok += ok
    print(f"{c['name']:28} {ok:>4} {failed:>6} {missing:>7}")
n = len(grid.CONFIGS) * n_seeds
print(f"\n{tot_ok} of {n} planned runs ok ({len(grid.CONFIGS)} configs x {n_seeds} seeds); {len(todo)} to (re)submit")
print(f"03_detect.sh tasks: {grid.ranges(todo) if todo else '(none)'}")
PYEOF
}
