#!/bin/bash
# Shared settings for the KAIROS / ORTHRUS TDF experiments on CLEARSCOPE_E3
# (NDSS'27 #1482 rebuttal; counterpart of the EULER runs in myjobs/.../gidsrep_cic2017).
# Sourced by 01_db_stages.sh .. 05_summarize.sh. Plan: https://claude.ai/artifact/MTSzkizbFr1VmAeBT1vP9V
#
# Families (per detector, 5 seeds each):
#   main      base | red | tdf_b{5,10,100}_d{20,40,60,80,100,200,500,1000}
#   temporal  hist{5,10,100} | q{5,10,100}        (EULER's shared-range recipe)
#   gr        gr_base | gr_tdf_all | gr_tdf_trainval   (unfused graph + FAuST CPR)
#   nm        nm_base | nm_tdf_all | nm_tdf_trainval   (unfused graph + NodeMerge)
#   gr_abl    gr_notime | gr_tdf_zscore | gr_tdf_perm | gr_tdf_concat   (time-slot ablation on the CPR root)
#   split     tdf_split_b100_d100 | tdf_split_b100_d100_concat | tdf_split_red_b100_d100 | tdf_split_red_b100_d100_concat
#             (TDF fitted on each split's own days, served by run phase; fused or reduced root)
# 46 configs x 5 seeds x 2 detectors = 460 runs (array indices 0-459; KAIROS 0-229, ORTHRUS 230-459).
# Each array task re-sources this file, so change it only while no 04_runs.sh array is pending.

PIDS=/depot/antoniob/data/lin1736/tpr
EXP=$PIDS/tdf_exp
DATASET=CLEARSCOPE_E3
JOBDIR=$PIDS/jobs/pids_tdf_clearscope

export PIDS_LABEL_CACHE_DIR=$EXP/label_cache   # ground truth cached once -> runs need no Postgres
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1

DETECTORS=(kairos orthrus)
SEEDS=(0 1 2 3 4)
GR_BOUND=100      # TDF bound and grid size of the graph-reduction family (EULER's CPR run: tdf_b100_d100)
GR_D=100
# TDF file of the CPR family: fitted on the unfused train+val events BEFORE CPR, for the edges CPR
# keeps (paper's Algorithm 1; compute_tdf_pids.py --from_construction / --keep_keys_root).
# features/<det>/gr_tdf_b100 is the earlier fit on the CPR-reduced stream and is no longer used.
GR_FEAT=gr_tdf_pre_b$GR_BOUND
# Same for the NodeMerge family: fitted on the unfused train+val events before NodeMerge, for the
# edges NodeMerge keeps (prep/<det>_nm_all).
NM_FEAT=nm_tdf_pre_b$GR_BOUND
# Control file of the time-slot ablation: the vectors of $GR_FEAT reassigned to the keys by one
# random permutation (permute_tdf_vectors.py, seed 0): same keys, same vectors, no timing content.
PERM_FEAT=gr_tdf_perm_b$GR_BOUND
# Split-fitted TDF of the tdf_split_* configs: one file per split under features/<det>/$SPLIT_FEAT/{train,val,test},
# each fitted on that split's days of the unfused graph for the keys present in the fused base graph's windows of
# the same split (03_split_features.sh). A run reads the table of the phase it is in (kde_params.split_vectors).
SPLIT_FEAT=tdf_split_b$GR_BOUND

CONFIGS=(base red)
for B in 5 10 100; do for D in 20 40 60 80 100 200 500 1000; do CONFIGS+=("tdf_b${B}_d${D}"); done; done
CONFIGS+=(hist5 hist10 hist100 q5 q10 q100)
CONFIGS+=(gr_base gr_tdf_all gr_tdf_trainval)        # KAIROS 160-174
CONFIGS+=(nm_base nm_tdf_all nm_tdf_trainval)        # KAIROS 175-189
# Time-slot ablation, all on the gr_base / gr_tdf_all root (cpr_root <det> all):
#   gr_notime      base model without the time slot in the attention edge features
#   gr_tdf_zscore  gr_tdf_all with z-scored vectors
#   gr_tdf_perm    gr_tdf_all with the permuted vectors ($PERM_FEAT)
#   gr_tdf_concat  gr_tdf_all with the vector appended to the time slot instead of replacing it
CONFIGS+=(gr_notime gr_tdf_zscore gr_tdf_perm gr_tdf_concat)   # KAIROS 190-209
# TDF fitted on each split's own days ($SPLIT_FEAT), vectors rebuilt at d=100, no z-scoring:
#   tdf_split_b100_d100            fused base graph (the root of `base`), vector replaces the time slot
#   tdf_split_b100_d100_concat     same root, vector appended to the time slot
#   tdf_split_red_b100_d100        reduced root (the root of tdf_b100_d100), replace
#   tdf_split_red_b100_d100_concat reduced root, concat
CONFIGS+=(tdf_split_b100_d100 tdf_split_b100_d100_concat tdf_split_red_b100_d100 tdf_split_red_b100_d100_concat)   # KAIROS 210-229
N_PER_DET=$(( ${#CONFIGS[@]} * ${#SEEDS[@]} ))
N_TOTAL=$(( N_PER_DET * ${#DETECTORS[@]} ))

# The exact flags of the paper's Clearscope runs
COMMON_FLAGS="--training.encoder.dropout=0.3 --training.lr=0.0001 --training.num_epochs=12 --featurization.emb_dim=128 --construction.time_window_size=1"
flags_for() {
    case $1 in
        kairos)  echo "$COMMON_FLAGS --training.node_hid_dim=256 --training.node_out_dim=256" ;;
        orthrus) echo "$COMMON_FLAGS --training.node_hid_dim=64 --training.node_out_dim=64" ;;
    esac
}
base_model() { case $1 in kairos) echo kairos ;; orthrus) echo orthrus_non_snooped_edge_ts ;; esac; }
tdf_model()  { case $1 in kairos) echo kairos_kde_diff ;; orthrus) echo orthrus_kde_diff ;; esac; }

# Shared, read-only "prep" artifact roots (construction -> feat_inference)
base_root() {      # unreduced, fused graph (BASE); built by 01 (construction) and 02 (rest).
    case $1 in kairos) echo $PIDS/artifacts_clearscope_temporal ;; orthrus) echo $EXP/prep/orthrus_base ;; esac
}
reduced_root()     { echo $EXP/prep/$1_reduced; }      # >=10-event keys collapsed per window (train, val)
reduced_all_root() { echo $EXP/prep/$1_reduced_all; }  # every repeated key collapsed (BASE+RED graph)
unfused_root()     { echo $EXP/prep/$1_unfused; }      # construction only, fuse_edge=False
cpr_root()         { echo $EXP/prep/$1_cpr_$2; }       # $2 = all | trainval
nm_root()          { echo $EXP/prep/$1_nm_$2; }        # NodeMerge, $2 = all | trainval
feat_dir()         { echo $EXP/features/$1/$2; }       # <DATASET>_kde_vectors.pt (+ stats)

# The single feat_inference hash of a prep root (fails if there is not exactly one)
feat_hash() {
    local d=$1/feat_inference/$DATASET/feat_inference
    local n; n=$(ls -1 "$d" 2>/dev/null | wc -l)
    [ "$n" -eq 1 ] || { echo "ERROR: $d holds $n hash dirs" >&2; return 1; }
    ls -1 "$d"
}

# Python environment: $PIDS/.venv from pyproject.toml + uv.lock, built once on a login node with
#   cd $PIDS && uv sync --extra cu117        (UV_CACHE_DIR on scratch to spare the home quota)
activate_env() {
    export PATH=$PIDS/.venv/bin:$PATH
}

# Postgres (only 01_db_stages.sh needs it; one server at a time on the shared data dir)
db_up()   { (cd $PIDS/scripts/apptainer && make up); }
db_down() { (cd $PIDS/scripts/apptainer && make down); }

# config_spec <det> <cfg>  ->  sets MODEL, PREP, EXTRA, TAINT
config_spec() {
    local det=$1 cfg=$2
    TAINT=$(feat_dir $det tdf_b100)
    case $cfg in
        base)
            MODEL=$(base_model $det); PREP=$(base_root $det); EXTRA="" ;;
        red)
            MODEL=$(tdf_model $det); PREP=$(reduced_all_root $det)
            EXTRA="--kde_params.kde_vectors_dir=$(feat_dir $det red) --kde_params.rkhs_dim=3 --kde_params.normalize=none" ;;
        tdf_b*_d*)
            local b=${cfg#tdf_b}; b=${b%%_*}; local d=${cfg##*_d}
            MODEL=$(tdf_model $det); PREP=$(reduced_root $det)
            EXTRA="--kde_params.kde_vectors_dir=$(feat_dir $det tdf_b$b) --kde_params.rkhs_dim=$d --kde_params.normalize=none" ;;
        hist*|q*)
            local k=${cfg#hist}; k=${k#q}
            MODEL=$(tdf_model $det); PREP=$(reduced_root $det)
            EXTRA="--kde_params.kde_vectors_dir=$(feat_dir $det $cfg) --kde_params.rkhs_dim=$k --kde_params.normalize=none" ;;
        gr_base)
            MODEL=$(base_model $det); PREP=$(cpr_root $det all); EXTRA="--construction.fuse_edge=False"
            TAINT=$(feat_dir $det $GR_FEAT) ;;
        gr_tdf_all|gr_tdf_trainval)
            local v=${cfg#gr_tdf_}
            MODEL=$(tdf_model $det); PREP=$(cpr_root $det $v)
            EXTRA="--construction.fuse_edge=False --kde_params.kde_vectors_dir=$(feat_dir $det $GR_FEAT) --kde_params.rkhs_dim=$GR_D --kde_params.normalize=none"
            TAINT=$(feat_dir $det $GR_FEAT) ;;
        gr_notime)
            MODEL=$(base_model $det); PREP=$(cpr_root $det all)
            EXTRA="--construction.fuse_edge=False --batching.edge_features=msg"
            TAINT=$(feat_dir $det $GR_FEAT) ;;
        gr_tdf_zscore)
            MODEL=$(tdf_model $det); PREP=$(cpr_root $det all)
            EXTRA="--construction.fuse_edge=False --kde_params.kde_vectors_dir=$(feat_dir $det $GR_FEAT) --kde_params.rkhs_dim=$GR_D --kde_params.normalize=zscore"
            TAINT=$(feat_dir $det $GR_FEAT) ;;
        gr_tdf_perm)
            MODEL=$(tdf_model $det); PREP=$(cpr_root $det all)
            EXTRA="--construction.fuse_edge=False --kde_params.kde_vectors_dir=$(feat_dir $det $PERM_FEAT) --kde_params.rkhs_dim=$GR_D --kde_params.normalize=none"
            TAINT=$(feat_dir $det $GR_FEAT) ;;
        gr_tdf_concat)
            MODEL=$(tdf_model $det); PREP=$(cpr_root $det all)
            EXTRA="--construction.fuse_edge=False --kde_params.kde_vectors_dir=$(feat_dir $det $GR_FEAT) --kde_params.rkhs_dim=$GR_D --kde_params.normalize=none --kde_params.integration=concat"
            TAINT=$(feat_dir $det $GR_FEAT) ;;
        tdf_split_b*_d*|tdf_split_red_b*_d*)
            local rest=${cfg#tdf_split_} root=base integ=""
            [[ $rest == red_* ]] && { root=reduced; rest=${rest#red_}; }
            local b=${rest#b}; b=${b%%_*}; local d=${rest#*_d}; d=${d%%_*}
            [[ $cfg == *_concat ]] && integ=" --kde_params.integration=concat"
            MODEL=$(tdf_model $det)
            case $root in base) PREP=$(base_root $det) ;; reduced) PREP=$(reduced_root $det) ;; esac
            EXTRA="--kde_params.kde_vectors_dir=$(feat_dir $det tdf_split_b$b) --kde_params.rkhs_dim=$d --kde_params.normalize=none --kde_params.split_vectors=True$integ" ;;
        nm_base)
            MODEL=$(base_model $det); PREP=$(nm_root $det all); EXTRA="--construction.fuse_edge=False"
            TAINT=$(feat_dir $det $NM_FEAT) ;;
        nm_tdf_all|nm_tdf_trainval)
            local v=${cfg#nm_tdf_}
            MODEL=$(tdf_model $det); PREP=$(nm_root $det $v)
            EXTRA="--construction.fuse_edge=False --kde_params.kde_vectors_dir=$(feat_dir $det $NM_FEAT) --kde_params.rkhs_dim=$GR_D --kde_params.normalize=none"
            TAINT=$(feat_dir $det $NM_FEAT) ;;
        *) echo "unknown config $cfg" >&2; return 1 ;;
    esac
}

# index -> DET CFG SEED
decode_index() {
    local idx=$1
    DET=${DETECTORS[$(( idx / N_PER_DET ))]}
    local rem=$(( idx % N_PER_DET ))
    CFG=${CONFIGS[$(( rem / ${#SEEDS[@]} ))]}
    SEED=${SEEDS[$(( rem % ${#SEEDS[@]} ))]}
}

# make_run_root <prep root> <run root>: link the shared stages read-only, keep batching ->
# evaluation private to the run (kde_params does not enter the stage hashes, so every
# (config, seed) needs its own root)
make_run_root() {
    local prep=$1 rd=$2
    mkdir -p "$rd"
    for s in construction transformation featurization feat_inference; do
        [ -e "$rd/$s" ] || ln -s "$(readlink -f "$prep/$s")" "$rd/$s"
    done
}
