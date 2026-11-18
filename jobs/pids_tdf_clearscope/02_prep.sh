#!/bin/bash
#SBATCH -p htc
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH --gres=gpu:a100:1
#SBATCH -t 04:00:00
#SBATCH -q public
#SBATCH -A grp_moozmen
#SBATCH -o logs/02_prep.%A_%a.out
#SBATCH -e logs/02_prep.%A_%a.err
#SBATCH --export=NONE

# Step 2 of 5 (no database): build the shared prep roots up to feat_inference.
#   task 0 : ORTHRUS fused base (transformation -> feat_inference on 01's construction)
#   task 1 : KAIROS  CPR on train+val+test   -> tdf_exp/prep/kairos_cpr_all       (config gr_base, gr_tdf_all)
#   task 2 : KAIROS  CPR on train+val only, test copied raw -> kairos_cpr_trainval (config gr_tdf_trainval)
#   task 3 : ORTHRUS CPR on train+val+test   -> orthrus_cpr_all
#   task 4 : ORTHRUS CPR on train+val only   -> orthrus_cpr_trainval
# CPR = FAuST REDUNDANT_IO port (PIDSMaker/reduction/faust_filters.py), applied to the unfused
# construction graphs of 01; the rest of the pipeline then runs on the reduced graphs.
#   sbatch --dependency=afterok:<01 job> --array=0-4 02_prep.sh

source /scratch/asawan15/myjobs/projects/default/pids_tdf_clearscope/common.sh
set -euo pipefail
activate_env
cd $PIDS
T=${SLURM_ARRAY_TASK_ID:?run as an array job}
echo "Start: $(date) job=${SLURM_JOB_ID:-} task=$T host=$(hostname)"

if [ "$T" -eq 0 ]; then
    python scripts/run_stages.py $(base_model orthrus) $DATASET $(flags_for orthrus) \
        --artifact_dir $(base_root orthrus)/ --database_host localhost --until feat_inference
else
    case $T in
        1) det=kairos;  v=all ;;
        2) det=kairos;  v=trainval ;;
        3) det=orthrus; v=all ;;
        4) det=orthrus; v=trainval ;;
        *) echo "bad task $T"; exit 1 ;;
    esac
    out=$(cpr_root $det $v)
    if [ -z "$(find "$out/construction" -name reduction_summary.json 2>/dev/null | head -1)" ]; then
        if [ "$v" = all ]; then SPL="--splits train val test"; else SPL="--splits train val --copy_splits test"; fi
        python scripts/reduce_graphs_faust.py $DATASET --technique cpr \
            --artifacts_dir $(unfused_root $det) --output_dir $out $SPL
    else
        echo "[skip] CPR output exists: $out"
    fi
    python scripts/run_stages.py $(base_model $det) $DATASET $(flags_for $det) --construction.fuse_edge=False \
        --artifact_dir $out/ --database_host localhost --until feat_inference
fi
echo "Finished: $(date)"
