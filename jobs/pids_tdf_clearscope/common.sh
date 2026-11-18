#!/bin/bash
# Shared settings for the KAIROS / ORTHRUS TDF experiments on CLEARSCOPE_E3
# (NDSS'27 #1482 rebuttal; counterpart of the EULER runs in myjobs/.../gidsrep_cic2017).
# Sourced by 01_db_stages.sh .. 05_summarize.sh. Plan: https://claude.ai/artifact/MTSzkizbFr1VmAeBT1vP9V
#
# Families (per detector, 5 seeds each):
#   main      base | red | tdf_b{5,10,100}_d{20,40,60,80,100,200,500,1000}
#   temporal  hist{5,10,100} | q{5,10,100}        (EULER's shared-range recipe)
#   gr        gr_base | gr_tdf_all | gr_tdf_trainval   (unfused graph + FAuST CPR)
# 35 configs x 5 seeds x 2 detectors = 350 runs (array indices 0-349).

PIDS=/scratch/asawan15/PIDSMaker
EXP=$PIDS/tdf_exp
DATASET=CLEARSCOPE_E3
JOBDIR=/scratch/asawan15/myjobs/projects/default/pids_tdf_clearscope

export PIDS_LABEL_CACHE_DIR=$EXP/label_cache   # ground truth cached once -> runs need no Postgres
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1

DETECTORS=(kairos orthrus)
SEEDS=(0 1 2 3 4)
GR_BOUND=100      # TDF bound and grid size of the graph-reduction family (EULER's CPR run: tdf_b100_d100)
GR_D=100

CONFIGS=(base red)
for B in 5 10 100; do for D in 20 40 60 80 100 200 500 1000; do CONFIGS+=("tdf_b${B}_d${D}"); done; done
CONFIGS+=(hist5 hist10 hist100 q5 q10 q100)
CONFIGS+=(gr_base gr_tdf_all gr_tdf_trainval)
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
base_root() {      # unreduced, fused graph (BASE). KAIROS reuses the existing root (same flags).
    case $1 in kairos) echo $PIDS/artifacts_clearscope_temporal ;; orthrus) echo $EXP/prep/orthrus_base ;; esac
}
reduced_root()     { echo $EXP/prep/$1_reduced; }      # >=10-event keys collapsed per window (train, val)
reduced_all_root() { echo $EXP/prep/$1_reduced_all; }  # every repeated key collapsed (BASE+RED graph)
unfused_root()     { echo $EXP/prep/$1_unfused; }      # construction only, fuse_edge=False
cpr_root()         { echo $EXP/prep/$1_cpr_$2; }       # $2 = all | trainval
feat_dir()         { echo $EXP/features/$1/$2; }       # <DATASET>_kde_vectors.pt (+ stats)

# The single feat_inference hash of a prep root (fails if there is not exactly one)
feat_hash() {
    local d=$1/feat_inference/$DATASET/feat_inference
    local n; n=$(ls -1 "$d" 2>/dev/null | wc -l)
    [ "$n" -eq 1 ] || { echo "ERROR: $d holds $n hash dirs" >&2; return 1; }
    ls -1 "$d"
}

activate_env() {
    module load mamba
    source activate pids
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
            TAINT=$(feat_dir $det gr_tdf_b$GR_BOUND) ;;
        gr_tdf_all|gr_tdf_trainval)
            local v=${cfg#gr_tdf_}
            MODEL=$(tdf_model $det); PREP=$(cpr_root $det $v)
            EXTRA="--construction.fuse_edge=False --kde_params.kde_vectors_dir=$(feat_dir $det gr_tdf_b$GR_BOUND) --kde_params.rkhs_dim=$GR_D --kde_params.normalize=none"
            TAINT=$(feat_dir $det gr_tdf_b$GR_BOUND) ;;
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
