# KAIROS / ORTHRUS TDF experiments on CLEARSCOPE_E3

PIDS counterpart of the EULER + CIC-IDS 2017 TDF, temporal-feature and CPR experiments
(GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/EULER, readme_tdf_components.md and
readme_temporal_reduction.md). Plan and decisions: https://claude.ai/artifact/MTSzkizbFr1VmAeBT1vP9V

## Environment

`pyproject.toml` / `uv.lock` pin the versions of PIDSMaker's `scripts/apptainer/environment.yaml`
(Python 3.9, torch 1.13.1, PyG 2.5.3); the `cu117` extra selects the CUDA 11.7 wheels. Build the
environment once from a login node (internet needed), then every job uses `$PIDS/.venv/bin/python`
via `activate_env` in `common.sh`:

```bash
cd /depot/antoniob/data/lin1736/tpr
export UV_CACHE_DIR=/depot/antoniob/data/lin1736/.uv_cache     # wheels and the Python 3.9 interpreter
uv sync --extra cu117
.venv/bin/python -c "import torch, torch_geometric; print(torch.__version__, torch.cuda.is_available())"
```

(`cuda.is_available()` is False on a login node; it is checked again by `nvidia-smi` in `04_runs.sh`.)

## Database setup (CLEARSCOPE_E3)

Postgres is needed only by `01_db_stages.sh` (ground-truth cache + the construction stage).
Everything after it reads the ground truth from `tdf_exp/label_cache/` and runs without a database.

The server runs from Apptainer with one shared data directory,
`/depot/antoniob/data/lin1736/tpr/scripts/apptainer/postgres_data` (the `clearscope_e3` database,
4.8 GB loaded, is already in it). Only one server may use that directory at a time, so do not run
anything else that calls `make up` while step 1 runs.

**1. Check whether the database is already there** (run in an interactive job or a login shell
on a compute node; the commands below are what `make up` / `make down` do):

```bash
cd /depot/antoniob/data/lin1736/tpr/scripts/apptainer
make up                       # starts instance "postgres_instance" on localhost:5432
apptainer exec instance://postgres_instance psql -U postgres -h localhost -lqt | cut -d'|' -f1 | grep -w clearscope_e3
apptainer exec instance://postgres_instance psql -U postgres -h localhost -d clearscope_e3 \
    -c "select count(*) from event_table;"
make down
```

If `clearscope_e3` is listed and `event_table` is not empty, skip to **Submit**.
Note: `postgres-start.sh` kills every process on the node whose command line matches
`apptainer.*postgres`; run `make up` from a script or an interactive shell, not from a one-line
`bash -c "... apptainer ... postgres ..."` wrapper, which it would kill.

**2. Otherwise restore PIDSMaker's pre-processed dump** (PIDSMaker docs: `docs/docs/ten-minute-install.md`):

```bash
cd /depot/antoniob/data/lin1736/tpr/data          # bound to /data inside the Postgres container
# Archive with the CLEARSCOPE_E3 / CADETS_E3 / THEIA_E3 / OpTC dumps, from the PIDSMaker Google
# Drive folder https://drive.google.com/drive/folders/1hqfz8__zVqb3QzBuOI2SxrW4lLIdYqFr.
# ACCESS_TOKEN: OAuth 2.0 Playground, scope https://www.googleapis.com/auth/drive.readonly.
# Repeat the curl command until the download is complete (-C - resumes).
curl -H "Authorization: Bearer ACCESS_TOKEN" -C - \
    "https://www.googleapis.com/drive/v3/files/1i7CkK20p21aBp3HGw46o-Uy31JpPC_Yx?alt=media" \
    -o optc_and_cadets_theia_clearscope_e3.tar
tar -xvf optc_and_cadets_theia_clearscope_e3.tar   # gives clearscope_e3.dump (0.6 GB) among others
# keep only the dumps you want restored here: load_dumps.sh restores every /data/*.dump
# (it skips databases that already have tables)

cd /depot/antoniob/data/lin1736/tpr/scripts/apptainer
make full-setup        # = make up + load_dumps.sh: creates database clearscope_e3 and pg_restores it
make down
```

The database name comes from the dump file name and must be `clearscope_e3`
(`DATASET_DEFAULT_CONFIG["CLEARSCOPE_E3"]["database"]` in `pidsmaker/config/config.py`).
Then repeat the check in step 1.

**3. From the raw DARPA files instead** (several hours): the raw CLEARSCOPE E3 archives are in
`/depot/antoniob/data/lin1736/tpr/data/` (`ta1-clearscope-e3-official-{1,2}.{bin,json}-*.tar.gz`). Follow
`docs/docs/create-db-from-scratch.md`: uncompress with
`dataset_preprocessing/darpa_tc/scripts/uncompress_darpa_files.sh /data/`, then with the server up run
`python dataset_preprocessing/darpa_tc/create_database_e3.py orthrus CLEARSCOPE_E3 --database_host localhost`.

**4. Ground-truth cache.** Step 1 of the jobs (`01_db_stages.sh`) fills `tdf_exp/label_cache/` from the
database; it is already primed (18 Nov 2026: 41 ground-truth nodes, 1 attack, 20,494 labelled
timestamps, 369,101 node paths). To refill it by hand, with the server up:

```bash
cd /depot/antoniob/data/lin1736/tpr
PIDS_LABEL_CACHE_DIR=tdf_exp/label_cache python scripts/prime_label_cache.py kairos CLEARSCOPE_E3 \
    --training.encoder.dropout=0.3 --training.lr=0.0001 --training.num_epochs=12 \
    --featurization.emb_dim=128 --construction.time_window_size=1 \
    --training.node_hid_dim=256 --training.node_out_dim=256 \
    --artifact_dir ./artifacts_clearscope_temporal/ --database_host localhost
```

## Submit (one plain `sbatch` per step; wait for each to finish before the next)

```bash
cd /depot/antoniob/data/lin1736/tpr/jobs/pids_tdf_clearscope
sbatch 01_db_stages.sh                              # Postgres: label cache + 3 constructions
sbatch --array=0-5 02_prep.sh                       # base prep (0 ORTHRUS, 5 KAIROS), 4 CPR roots
sbatch --array=6-7 02_prep.sh                       # KAIROS NodeMerge roots (nm_all, nm_trainval)
sbatch --array=0 03_features.sh                     # TDF/hist/q/RED, reduced graphs, both family TDFs, checks
sbatch --export=ALL,TECH=nodemerge --array=0 03_cpr_tdf.sh   # NodeMerge family TDF on its own (if 03_features ran before step 2's tasks 6-7)
sbatch --export=ALL,SMOKE=1 --array=0,12,160,175 04_runs.sh  # 1-epoch smoke (base, tdf, gr_base, nm_base)
# after the smoke runs end with run.json status "ok" (tdf_exp/smoke/...):
sbatch --array=0-189%2 04_runs.sh                   # KAIROS runs, 2 at a time (normal queue limit)
sbatch 05_summarize.sh                              # tables in tdf_exp/summary/
```

With the argument-free wrappers under `launch/` (run from the checkout root, job log
`<checkout>/slurm-<jobid>.out`), the time-slot ablation has three launchers:
`03_features_kairos.sh` (builds `gr_tdf_perm_b100`, re-runs the checks), `04_ablation_smoke.sh`
(1-epoch gr_notime and gr_tdf_concat, seed 0, into `tdf_exp/smoke/`) and `04_ablation.sh`
(array of 20 = indices 190-209). The split-fitted TDF probe has two: `03_split_features_kairos.sh`
(three fits under `tdf_exp/features/kairos/tdf_split_b100/{train,val,test}`) and `04_split_seed0.sh`
(array tasks 0,5,10,15 = indices 210,215,220,225: seed 0 of the four `tdf_split_*` configs).

The queue is chosen with `--qos=normal` (at most 2 GPU jobs) or `--qos=standby`; split a range
into disjoint parts to use both, never two live arrays on the same index. Re-submitting any step
is safe: finished pieces are skipped (done markers, existing feature files, run.json with status
"ok"). Only `01_db_stages.sh` starts Postgres; every later step reads the ground truth from
`tdf_exp/label_cache`, so the array jobs can run concurrently. `common.sh` is re-read by every
array task, so upload a changed copy only while no `04_runs.sh` array is pending.

## Runs (46 configs x 5 seeds x 2 detectors = 460, array index -> run in common.sh; KAIROS 0-229)

| Family | Configs | Graph (train/val) | Test graph | Feature in the time slot |
|---|---|---|---|---|
| main | base | unreduced, fused | unreduced | cos(Linear(dt)) |
| main | red | every repeated key collapsed per window | unreduced | (first, last, count) in [0,1], all keys |
| main | tdf_b{5,10,100}_d{20,40,60,80,100,200,500,1000} | >=10-event keys collapsed per window | unreduced | TDF Eq. 20 vector, rebuilt at d |
| temporal | hist{5,10,100}, q{5,10,100} | as TDF | unreduced | EULER shared-range histogram / quantiles |
| CPR | gr_base | unfused + CPR | unfused + CPR | cos(Linear(dt)) |
| CPR | gr_tdf_all | unfused + CPR | unfused + CPR | TDF b=100 d=100 fit on the unfused train+val events before CPR, for the edges CPR keeps (Algorithm 1) |
| CPR | gr_tdf_trainval | unfused + CPR | unfused, raw | same TDF; looked up on test too |
| NodeMerge | nm_base | unfused + NodeMerge | unfused + NodeMerge | cos(Linear(dt)) |
| NodeMerge | nm_tdf_all | unfused + NodeMerge | unfused + NodeMerge | TDF b=100 d=100 fit on the unfused train+val events before NodeMerge, for the edges it keeps |
| NodeMerge | nm_tdf_trainval | unfused + NodeMerge | unfused, raw | same TDF; looked up on test too |
| CPR ablation | gr_notime | unfused + CPR | unfused + CPR | none: `batching.edge_features=msg`, the attention edge features carry no time slot (TGN memory keeps its time encoding) |
| CPR ablation | gr_tdf_zscore | unfused + CPR | unfused + CPR | gr_tdf_all's TDF, z-scored per dimension (`normalize=zscore`) |
| CPR ablation | gr_tdf_perm | unfused + CPR | unfused + CPR | gr_tdf_all's vectors reassigned to the keys by a random permutation (`gr_tdf_perm_b100`) |
| CPR ablation | gr_tdf_concat | unfused + CPR | unfused + CPR | cos(Linear(dt)) kept on every edge, projected TDF appended (`kde_params.integration=concat`), zeros on unkeyed edges |
| split | tdf_split_b100_d100 | unreduced, fused | unreduced | TDF b=100 d=100 fitted on each split's own days of the unfused graph (train days, graph_2, graph_11+12), keys restricted to the fused graph's edges of that split; each phase reads its own table (`kde_params.split_vectors`), replace |
| split | tdf_split_b100_d100_concat | unreduced, fused | unreduced | same tables, concat |
| split | tdf_split_red_b100_d100 | >=10-event keys collapsed per window | unreduced | same tables, replace |
| split | tdf_split_red_b100_d100_concat | >=10-event keys collapsed per window | unreduced | same tables, concat |

The ablation rows share gr_base's and gr_tdf_all's prep root (`prep/kairos_cpr_all`) and are compared
with them: gr_notime asks whether the cosine time slot carries signal, gr_tdf_zscore whether the TDF's
scale is the problem, gr_tdf_perm whether the TDF's content matters or only the per-key constant
marker, gr_tdf_concat whether EULER's additive integration recovers the loss. Every run also records
the learned frequencies of the cosine time encoder in `run.json` (`training.time_encoder_slopes`).

The nm family (`nm_base`, `nm_tdf_all`, `nm_tdf_trainval`, prep roots `nm_all`, `nm_trainval`) was
produced with the paper-based NodeMerge of Tang et al. (CCS'18) that `reduction/faust_filters.py`
held before the port of the FAuST filters (2026-12-24): templates learned on train+val over all
days, applied by dropping the matched reads and keeping the earliest one, with
`nodemerge_templates.json` written next to `reduction_summary.json`. The current `--technique
nodemerge` follows FAuST's Appendix A per window and writes no templates file, so those roots
and results predate it and are not reproducible with the current code.

Commands are the paper's (`kairos` / `kairos_kde_diff`: hid/out 256; `orthrus_non_snooped_edge_ts` /
`orthrus_kde_diff`: hid/out 64; dropout 0.3, lr 1e-4, 12 epochs, emb 128, 1-minute windows),
plus `--kde_params.kde_vectors_dir / rkhs_dim / normalize=none` and `--force_restart=batching`.
Node featurization is frozen per family (shared prep root); the training seed is `PIDS_TRAIN_SEED`.

## Outputs (all under /depot/antoniob/data/lin1736/tpr/tdf_exp)

- `features/<det>/<name>/CLEARSCOPE_E3_kde_vectors.pt` (+ `_tdf_stats.json` with fit time, storage);
  the CPR family reads `gr_tdf_pre_b100` and the NodeMerge family `nm_tdf_pre_b100` (family blocks of
  `03_features.sh`, or `03_cpr_tdf.sh` with `TECH`); `gr_tdf_b100`, fit on the CPR-reduced stream, is the
  earlier variant and is not used by any config; `gr_tdf_perm_b100` (+ `_perm_stats.json`) holds
  `gr_tdf_pre_b100`'s vectors permuted across its keys for the gr_tdf_perm control
- `prep/<det>_{reduced,reduced_all,unfused,cpr_all,cpr_trainval,nm_all,nm_trainval}`, `prep/orthrus_base`
  (the `nm_*` roots hold `nodemerge_templates.json` next to `reduction_summary.json`)
- `runs/<det>/<cfg>/seed<k>/run.json`: status, every stage's wall/CPU time, data load, model build,
  feature read / rebuild / lookup, per-epoch train and val/test inference, ms per batch (all and
  tainted = batches with TDF-keyed edges, same key set for every config), evaluation per epoch with
  all metrics, peak GPU memory, max RSS; `run.log` is the PIDSMaker log
- `summary/`: runs.csv, configs.csv, significance.csv, stage_table_<det>.csv, stage1_<det>.json

About 425 MB per run (edge losses + evaluation), ~80 GB for the 190 KAIROS runs.
