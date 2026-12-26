#!/bin/bash
#SBATCH -p a100-80gb
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --qos=normal
#SBATCH -A antoniob
#SBATCH -o logs/02_prep.%A_%a.out

# Step 2 of 5 (no database): build the shared prep roots up to feat_inference.
#   task 0 : ORTHRUS fused base (transformation -> feat_inference on 01's construction)
#   task 1 : KAIROS  CPR on train+val+test   -> tdf_exp/prep/kairos_cpr_all       (config gr_base, gr_tdf_all)
#   task 2 : KAIROS  CPR on train+val only, test copied raw -> kairos_cpr_trainval (config gr_tdf_trainval)
#   task 3 : ORTHRUS CPR on train+val+test   -> orthrus_cpr_all
#   task 4 : ORTHRUS CPR on train+val only   -> orthrus_cpr_trainval
#   task 5 : KAIROS  fused base (transformation -> feat_inference on 01's construction)
#   task 6 : KAIROS  NodeMerge on train+val+test -> kairos_nm_all          (config nm_base, nm_tdf_all)
#   task 7 : KAIROS  NodeMerge on train+val only, test copied raw -> kairos_nm_trainval (nm_tdf_trainval)
# CPR = FAuST REDUNDANT_IO port, NodeMerge = FAuST Appendix A per window (both reduction/faust_filters.py),
# applied to the unfused construction graphs of 01 by scripts/reduce_graphs_faust.py; the rest of
# the pipeline then runs on the reduced graphs. NodeMerge reads the node path table from
# $PIDS_LABEL_CACHE_DIR (common.sh). The existing nm_* roots were made with the earlier paper-based
# NodeMerge (learned over days, nodemerge_templates.json), before the FAuST port of 2026-12-24.
#   sbatch --array=0-5 02_prep.sh        sbatch --array=6-7 02_prep.sh

source /depot/antoniob/data/lin1736/tpr/jobs/pids_tdf_clearscope/common.sh
set -euo pipefail
activate_env
cd $PIDS
T=${SLURM_ARRAY_TASK_ID:?run as an array job}
echo "Start: $(date) job=${SLURM_JOB_ID:-} task=$T host=$(hostname)"

if [ "$T" -eq 0 ] || [ "$T" -eq 5 ]; then
    [ "$T" -eq 0 ] && det=orthrus || det=kairos
    python scripts/run_stages.py $(base_model $det) $DATASET $(flags_for $det) \
        --artifact_dir $(base_root $det)/ --database_host localhost --until feat_inference
else
    tech=cpr
    case $T in
        1) det=kairos;  v=all ;;
        2) det=kairos;  v=trainval ;;
        3) det=orthrus; v=all ;;
        4) det=orthrus; v=trainval ;;
        6) det=kairos;  v=all;      tech=nodemerge ;;
        7) det=kairos;  v=trainval; tech=nodemerge ;;
        *) echo "bad task $T"; exit 1 ;;
    esac
    if [ "$tech" = cpr ]; then out=$(cpr_root $det $v); else out=$(nm_root $det $v); fi
    if [ -z "$(find "$out/construction" -name reduction_summary.json 2>/dev/null | head -1)" ]; then
        if [ "$v" = all ]; then SPL="--splits train val test"; else SPL="--splits train val --copy_splits test"; fi
        python scripts/reduce_graphs_faust.py $DATASET --technique $tech \
            --artifacts_dir $(unfused_root $det) --output_dir $out $SPL --epoch_events 0
    else
        echo "[skip] $tech output exists: $out"
    fi
    python scripts/run_stages.py $(base_model $det) $DATASET $(flags_for $det) --construction.fuse_edge=False \
        --artifact_dir $out/ --database_host localhost --until feat_inference
fi
echo "Finished: $(date)"
