#!/bin/bash
#SBATCH -p a100-80gb
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --qos=normal
#SBATCH -A antoniob
#SBATCH -o logs/03_features.%A_%a.out

# Step 3 of 5 (CPU, no database): stage-1 features and the reduced graphs, per detector
# (task 0 = KAIROS, task 1 = ORTHRUS). Everything is fit on train+val only.
#   features/<det>/tdf_b{5,10,100}   TDF components (compute_tdf_pids.py, scikit-learn DPGMM,
#                                    parallel over edges; d is chosen at load time)
#   features/<det>/hist{5,10,100}    EULER recipe: shared [min, P95] range, l2 histograms
#   features/<det>/q{5,10,100}       EULER recipe: quantiles mapped to [0,1] on the shared range
#   features/<det>/red               (first, last, count) for every edge, scaled to [0,1]
#   prep/<det>_reduced               >=10-event keys collapsed per window in train/val (TDF, hist, q)
#   prep/<det>_reduced_all           every repeated key collapsed per window in train/val (RED)
#   features/<det>/gr_tdf_pre_b100   CPR family: TDF fit on the unfused train+val events before CPR,
#                                    for the edges CPR keeps (Algorithm 1)
#   features/<det>/nm_tdf_pre_b100   NodeMerge family: same, for the edges NodeMerge keeps (skipped
#                                    while prep/<det>_nm_all has no feat_inference; see 03_cpr_tdf.sh)
#   features/<det>/gr_tdf_perm_b100  gr_tdf_pre_b100 vectors permuted across its keys (gr_tdf_perm control)
# Then verify_tdf_pids.py (parity with EULER's tdf.py, refit == stored, rebuild, loader, keys).
# Existing outputs are kept (delete a directory to rebuild it).
#   sbatch --array=0 03_features.sh        (KAIROS)

source /depot/antoniob/data/lin1736/tpr/jobs/pids_tdf_clearscope/common.sh
set -euo pipefail
activate_env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $PIDS
det=${DETECTORS[${SLURM_ARRAY_TASK_ID:?run as an array job}]}
NJ=${SLURM_CPUS_PER_TASK:-16}
BASE=$(base_root $det)
H=$(feat_hash $BASE)
M=$(tdf_model $det)
echo "Start: $(date) det=$det base=$BASE hash=$H host=$(hostname)"

have() { [ -f "$1/${DATASET}_kde_vectors.pt" ]; }

for b in 5 10 100; do
    o=$(feat_dir $det tdf_b$b)
    have $o || python compute_tdf_pids.py $M $DATASET --artifacts_dir $BASE --feat_hash $H \
        --max_components $b --output_dir $o --n_jobs $NJ
done
for k in 5 10 100; do
    o=$(feat_dir $det hist$k)
    have $o || python compute_temporal_features.py $M $DATASET --mode hist --bins $k --range shared --norm l2 \
        --artifacts_dir $BASE --feat_hash $H --output_dir $o
    o=$(feat_dir $det q$k)
    have $o || python compute_temporal_features.py $M $DATASET --mode quantiles --uniform $k --range shared \
        --artifacts_dir $BASE --feat_hash $H --output_dir $o
done
o=$(feat_dir $det red)
have $o || python compute_temporal_features.py $M $DATASET --mode red --artifacts_dir $BASE --feat_hash $H --output_dir $o

# Reduced graphs (train/val collapsed per window, test copied unreduced as in the paper's runs)
reduce() {  # <vectors dir> <output root>
    if [ -f "$2/feat_inference/$DATASET/feat_inference/$H/done.txt" ]; then echo "[skip] $2"; return; fi
    python scripts/reduce_graphs_kde.py $DATASET --artifacts_dir $BASE --kde_vectors_dir $1 \
        --feat_hash $H --output_root $2 --symlink_stages --cpu
}
reduce $(feat_dir $det tdf_b100) $(reduced_root $det)
reduce $(feat_dir $det red) $(reduced_all_root $det)

# CPR family (Algorithm 1): events from the unfused construction graphs before CPR, keys = the
# train+val edges CPR kept (identical in the _all and _trainval roots)
CPR=$(cpr_root $det all)
HC=$(feat_hash $CPR)
o=$(feat_dir $det $GR_FEAT)
have $o || python compute_tdf_pids.py $M $DATASET --from_construction $(unfused_root $det) \
    --keep_keys_root $CPR --keep_keys_hash $HC --max_components $GR_BOUND --output_dir $o --n_jobs $NJ

# Checks (exit 1 on failure)
LEGACY=""
[ "$det" = kairos ] && LEGACY="--legacy_vectors_dir kde_vectors_temporal_dpgmm"
python verify_tdf_pids.py $M $DATASET --tdf_dir $(feat_dir $det tdf_b100) --artifacts_dir $BASE --feat_hash $H \
    --reference_vectors_dir $(feat_dir $det hist100) $LEGACY
python verify_tdf_pids.py $M $DATASET --tdf_dir $(feat_dir $det $GR_FEAT) --from_construction $(unfused_root $det) \
    --keep_keys_root $CPR --keep_keys_hash $HC --n_parity 20 --n_refit 10

# Time-slot ablation control (gr_tdf_perm): the CPR family's vectors permuted across its keys
o=$(feat_dir $det $PERM_FEAT)
have $o || python permute_tdf_vectors.py $DATASET --tdf_dir $(feat_dir $det $GR_FEAT) --output_dir $o \
    --rkhs_dim $GR_D --seed 0

# NodeMerge family (same recipe on the NodeMerge-reduced root; feat_hash exits 1 when the root is
# missing, so test for the stage directory first)
NM=$(nm_root $det all)
if [ -d "$NM/feat_inference/$DATASET/feat_inference" ]; then
    HN=$(feat_hash $NM)
    o=$(feat_dir $det $NM_FEAT)
    have $o || python compute_tdf_pids.py $M $DATASET --from_construction $(unfused_root $det) \
        --keep_keys_root $NM --keep_keys_hash $HN --max_components $GR_BOUND --output_dir $o --n_jobs $NJ
    python verify_tdf_pids.py $M $DATASET --tdf_dir $o --from_construction $(unfused_root $det) \
        --keep_keys_root $NM --keep_keys_hash $HN --n_parity 20 --n_refit 10
else
    echo "[skip] NodeMerge family: $NM has no feat_inference yet (02_prep.sh tasks 6-7)"
fi
echo "Finished: $(date)"
