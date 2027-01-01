#!/bin/bash -l
# Theia E3 prerequisites for the reduction size baselines (gateway launcher, no arguments):
#   a. start Postgres and restore data/theia_e3.dump into database theia_e3 if it is not loaded
#      (only Clearscope was restored so far; data/ also holds cadets and optc dumps, left alone)
#   b. unfused KAIROS construction (fuse_edge=False, construction stage only) -> $RED/THEIA_E3/unfused,
#      the source graphs of 01_reduce_theia.sh (window size from construction_flags in common.sh)
#   c. prime the ground-truth cache tdf_exp/label_cache/THEIA_E3 (node_to_paths.pkl for nodemerge,
#      logapprox, winnower; labels for later detection runs) while the database is up
# Each part is skipped when its result exists, so a resubmission finishes the job. Normal QoS,
# 1 GPU (required by the gateway, unused), 8 CPUs (pg_restore -j 4), 64 GB, 180 min.
export RED_DATASET=THEIA_E3
source "${RED_JOBS:-/depot/antoniob/data/lin1736/tpr/jobs/reduction}/common.sh" || exit 1
set -uo pipefail
activate_env
cd "$PIDS" || exit 1
DB=theia_e3
DUMP=/data/$DB.dump                      # $PIDS/data/theia_e3.dump inside the container
ROOT=$(unfused_root "$DATASET") || exit 1
FLAGS=$(construction_flags "$DATASET") || exit 1
echo "Start: $(date) job=${SLURM_JOB_ID:-} host=$(hostname) dataset=$DATASET"
echo "Construction root: $ROOT   flags: $FLAGS"
[ -f "$PIDS/data/$DB.dump" ] || { echo "ERROR: $PIDS/data/$DB.dump missing" >&2; exit 1; }

db_up || exit 1
trap db_down EXIT
PSQL=(psql -U postgres -h localhost -p 5432)

tables() { db_exec "${PSQL[@]}" -d "$DB" -tA -c "SELECT count(*) FROM information_schema.tables WHERE table_schema='public';" 2>/dev/null || echo 0; }
if db_exec "${PSQL[@]}" -lqt | cut -d '|' -f 1 | grep -qw "$DB" && [ "$(tables)" -gt 0 ]; then
    echo "[skip] database $DB already holds $(tables) tables"
else
    echo "[restore] $DUMP -> $DB ($(date))"
    s=$(date +%s)
    db_exec "${PSQL[@]}" -lqt | cut -d '|' -f 1 | grep -qw "$DB" || db_exec "${PSQL[@]}" -c "CREATE DATABASE \"$DB\";" || exit 1
    # pg_restore returns non-zero on harmless ownership warnings; the table count is the check.
    db_exec pg_restore -U postgres -h localhost -p 5432 -j 4 --no-owner --no-privileges -d "$DB" "$DUMP" \
        || echo "[restore] pg_restore reported errors (checking the tables)"
    n=$(tables)
    [ "$n" -gt 0 ] || { echo "ERROR: $DB has no tables after the restore" >&2; exit 1; }
    echo "[restore] done: $n tables in $(( $(date +%s) - s ))s"
fi
db_exec "${PSQL[@]}" -d "$DB" -c "SELECT relname, n_live_tup FROM pg_stat_user_tables ORDER BY relname;"

s=$(date +%s)
python scripts/run_stages.py kairos "$DATASET" $FLAGS --construction.fuse_edge=False \
    --artifact_dir "$ROOT/" --database_host localhost --until construction || exit 1
echo "[construction] done in $(( $(date +%s) - s ))s"

s=$(date +%s)
python scripts/prime_label_cache.py kairos "$DATASET" $FLAGS --construction.fuse_edge=False \
    --artifact_dir "$ROOT/" --database_host localhost || exit 1
echo "[label cache] done in $(( $(date +%s) - s ))s"
ls -la "$PIDS_LABEL_CACHE_DIR/$DATASET/"
echo "Finished: $(date)"
