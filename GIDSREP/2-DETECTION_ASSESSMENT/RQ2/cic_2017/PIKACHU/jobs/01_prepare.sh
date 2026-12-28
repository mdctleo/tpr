#!/bin/bash -l
# Step 1 of 4 (CPU, no GPU): build the PiKachu venv if missing, check cic_20.csv, build the CPR-reduced
# log and every per-edge feature file of the grid (pikachu_grid.py feature_specs). Existing outputs are
# skipped, so a rerun builds only what a grid change added (e.g. red_base.pkl). Gateway: normal QoS, 1 node, 16 CPUs, 32 GB, 4 h. Log: <checkout>/slurm-<id>.out.
source "${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}/common.sh" || exit 1
set -uo pipefail
check_space
mkdir -p "$PIK_INPUTS" "$PIK_FEATURES" "$PIK_EMBED" "$PIK_RUNS" "$PIK_SUMMARY"

if [ ! -x "$PY" ]; then
    echo "[env] building $PIK_ENV (Python 3.8, requirements_pikachu.txt)"
    command -v uv >/dev/null || { echo "[ERROR] uv not on PATH"; exit 1; }
    uv venv --python 3.8 "$PIK_ENV" || exit 1
    uv pip install --python "$PIK_ENV/bin/python" -r "$PIK_DIR/requirements_pikachu.txt" || exit 1
fi
check_env
check_data

ln -sfn "$PIK_DATA/cic_20.csv" "$PIK_INPUTS/cic_20.csv"
if [ ! -s "$PIK_INPUTS/cic_20_cpr.csv" ]; then
    "$PY" "$PIK_DIR/pikachu_cpr.py" --csv "$PIK_INPUTS/cic_20.csv" --out_dir "$PIK_INPUTS" --trainwin "$PIK_TRAINWIN" || exit 1
else
    echo "[skip] CPR log exists"
fi

# feature files: name|csv|extra arguments (pikachu_grid.py FEATURE_SPECS); __CPR__ = the CPR log (Algorithm 1 keys)
while IFS='|' read -r name csv extra; do
    out="$PIK_FEATURES/$name"
    if [ -s "$out" ]; then echo "[skip] $name"; continue; fi
    src="$PIK_INPUTS/cic_20.csv"
    [ "$csv" = cpr ] && src="$PIK_INPUTS/cic_20_cpr.csv"
    extra=${extra//__CPR__/$PIK_INPUTS/cic_20_cpr.csv}
    echo "[feature] $name  ($(date +%T))"
    # shellcheck disable=SC2086
    "$PY" "$PIK_DIR/pikachu_features.py" --csv "$src" --output "$out" --trainwin "$PIK_TRAINWIN" \
        --n_jobs "${SLURM_CPUS_PER_TASK:-4}" $extra || echo "[ERROR] feature $name failed"
done < <("$PY" "$PIK_DIR/pikachu_grid.py" feature_specs)

missing=0
while read -r f; do [ -s "$PIK_FEATURES/$f" ] || { echo "[MISSING] $f"; missing=1; }; done < <("$PY" "$PIK_DIR/pikachu_grid.py" features)
[ "$missing" -eq 0 ] || { echo "[ERROR] feature files missing"; exit 1; }
echo "Finished: $(date)"
