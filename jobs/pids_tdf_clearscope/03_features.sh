#!/bin/bash
#SBATCH -p htc
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH -q public
#SBATCH -A grp_moozmen
#SBATCH -o logs/03_features.%A_%a.out
#SBATCH -e logs/03_features.%A_%a.err
#SBATCH --export=NONE

# Step 3 of 5 (CPU, no database): stage-1 features and the reduced graphs, per detector
# (task 0 = KAIROS, task 1 = ORTHRUS). Everything is fit on train+val only.
#   features/<det>/tdf_b{5,10,100}   TDF components (compute_tdf_pids.py, scikit-learn DPGMM,
#                                    parallel over edges; d is chosen at load time)
#   features/<det>/hist{5,10,100}    EULER recipe: shared [min, P95] range, l2 histograms
#   features/<det>/q{5,10,100}       EULER recipe: quantiles mapped to [0,1] on the shared range
#   features/<det>/red               (first, last, count) for every edge, scaled to [0,1]
#   prep/<det>_reduced               >=10-event keys collapsed per window in train/val (TDF, hist, q)
#   prep/<det>_reduced_all           every repeated key collapsed per window in train/val (RED)
#   features/<det>/gr_tdf_b100       TDF fit on the CPR-reduced train+val stream (CPR family)
# Then verify_tdf_pids.py (parity with EULER's tdf.py, refit == stored, rebuild, loader, keys).
# Existing outputs are kept (delete a directory to rebuild it).
#   sbatch --dependency=afterok:<02 job> --array=0-1 03_features.sh

source /scratch/asawan15/myjobs/projects/default/pids_tdf_clearscope/common.sh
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

# CPR family: TDF on the CPR-reduced train+val stream (identical in the _all and _trainval roots)
CPR=$(cpr_root $det all)
HC=$(feat_hash $CPR)
o=$(feat_dir $det gr_tdf_b$GR_BOUND)
have $o || python compute_tdf_pids.py $M $DATASET --artifacts_dir $CPR --feat_hash $HC \
    --max_components $GR_BOUND --output_dir $o --n_jobs $NJ

# Checks (exit 1 on failure)
LEGACY=""
[ "$det" = kairos ] && LEGACY="--legacy_vectors_dir kde_vectors_temporal_dpgmm"
python verify_tdf_pids.py $M $DATASET --tdf_dir $(feat_dir $det tdf_b100) --artifacts_dir $BASE --feat_hash $H \
    --reference_vectors_dir $(feat_dir $det hist100) $LEGACY
python verify_tdf_pids.py $M $DATASET --tdf_dir $(feat_dir $det gr_tdf_b$GR_BOUND) --artifacts_dir $CPR \
    --feat_hash $HC --n_parity 20 --n_refit 10
echo "Finished: $(date)"
