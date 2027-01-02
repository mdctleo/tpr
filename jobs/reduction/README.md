# Log-reduction size baselines on the E3 datasets

Every FAuST reduction technique (Inam et al., ACSAC 2022) applied on its own to the unfused
PIDSMaker construction graphs, to report nodes, edges and bytes before and after, plus PIDSMaker's
own edge fusion (`fused`, task 7: `construction.fuse_edge`, the detectors' default construction,
collapses each run of same-type events between a node pair into its first event) measured the same
way. The techniques are the Python ports in `reduction/faust_filters.py`, run by
`scripts/reduce_graphs_faust.py`.
Kept apart from the detection experiments (`jobs/pids_tdf_clearscope`, GIDSREP), which build prep
roots for the detectors. These roots are measurements only.

## Setting

- Epoch: 100,000 events, FAuST's offline analysis batch (the route behind its Figure 3). A day's
  60 s window files are concatenated in time order and cut every 100,000 events. The kept edges go
  back into their own window files. On CLEARSCOPE_E3 that is about 25 windows per epoch.
- A window a technique empties is written as an empty graph and counted (`empty_windows`), so the
  roots must not be fed to detection runs without handling that.
- LogGC is not run: it needs the Postgres database and the raw CDM JSON under `/data`.
- Input per dataset: the unfused construction root in `common.sh` (`unfused_root`):
  `CLEARSCOPE_E3` -> `tdf_exp/prep/kairos_unfused` (1 min windows, the paper's Clearscope setting),
  `THEIA_E3` -> `red_exp/THEIA_E3/unfused` (15 min windows, PIDSMaker's tuned KAIROS Theia setting;
  built by `00_construct_theia.sh`). Window size does not change node or edge counts; the epochs
  are event batches across windows. Node paths come from `tdf_exp/label_cache/<DATASET>/node_to_paths.pkl`.

## Layout

```
/depot/antoniob/data/lin1736/tpr/red_exp/<DATASET>/<technique>/
  construction/<DATASET>/construction/<hash>/
    nx/graph_<day>/<window>      reduced windows, source file names
    reduction_summary.json       per split ("train", "val", "test") and "total":
                                 nodes_before/after, nodes_reduction_pct, edges_in/kept,
                                 reduction_pct, bytes_in/out, bytes_reduction_pct, epochs,
                                 empty_windows, seconds, technique_totals (debug counters)
```

The paper numbers are the `total` block of each technique's `reduction_summary.json`.

## Running

`01_reduce.sh` is an array over the eight techniques (task i -> `TECHNIQUES[i]` in `common.sh`).
Submitted through the gateway (standby, array 0-7, 1 GPU per task as the gateway requires, 4 CPUs,
32 GB, 45 min), or by hand from the checkout root:

```
sbatch -A antoniob --qos=standby -p a100-80gb --gres=gpu:1 -c 4 --mem=32G -t 45 --array=0-7 jobs/reduction/01_reduce.sh
```

A task whose summary exists is skipped. A task whose output root exists without a summary (a
preempted or killed run) is removed and redone. Logs: `slurm-<jobid>_<task>.out` in the checkout root.

## TDF storage on top of a technique

`02_tdf.sh` (array over the same eight techniques, `02_tdf_theia.sh` the pinned Theia launcher) fits
the TDF components that the paper stores with a reduced graph and measures their size. Per technique:
one TDF per edge key (src, dst, edge type), fitted on the **unfused** graph's inter-arrival times over
train, val and test (the paper's Algorithm 1: fit before the reduction), for the edges present in the
technique's reduced root (the edges that survived). Settings are `compute_tdf_pids.py`'s defaults, the
paper's: k = 100, components covering 99% of the weight retained, downsample above 50,000 events,
200 iterations, seed 42, edges with >= 10 events. Only the components are stored: 3 numbers
(w, mu, sigma) per retained component + 2 range numbers per edge.

```
red_exp/<DATASET>/tdf/<technique>/<DATASET>_kde_vectors.pt   components (format tdf_components_v1)
                                  <DATASET>_tdf_stats.json   "storage": n_edges, components_total,
                                                             numbers_total, bytes_stored (float64),
                                                             bytes_float32_equiv, histogram
red_exp/<DATASET>/tdf/storage_summary.csv                    scripts/tdf_storage_summary.py <DATASET>
```

The CSV has one row per technique: the reduction totals (edges, nodes, bytes before and after) next
to `tdf_edges`, `tdf_components`, `tdf_numbers`, `tdf_bytes_f64`, `tdf_bytes_f32`,
`tdf_overhead_pct_f64` (TDF bytes over the reduced graph's bytes), `tdf_edge_equiv` (numbers / 4, one
raw edge being src, dst, type, time) and `tdf_bytes_f64_retain95` / `_retain90` (the stored components
re-truncated to 95% / 90% of the weight, the paper's truncation tradeoff). Every array task ends by
rebuilding the CSV from the stats files present, so once the array is done the CSV is the one file to
read; `03_tdf_summary.sh` (one short job, both datasets) rebuilds it when the array ran from a commit
without that step. Gateway shape: normal QoS, array 0-7 two at a time, 1 GPU (unused), 16 CPUs,
64 GB, 90 min. A task whose stats file exists is skipped; a technique without
`reduction_summary.json` fails. The detection feature files are not touched: the two options the step
uses (`--splits`, `--keep_keys_construction`) default to the detection behaviour.

## Adding a dataset

`00_construct_theia.sh` is the template: restore the dataset's dump from `data/` into Postgres if
it is not loaded, run the unfused KAIROS construction (`--construction.fuse_edge=False --until
construction`, flags from `construction_flags` in `common.sh`) into `red_exp/<DATASET>/unfused`,
and prime `tdf_exp/label_cache/<DATASET>` (that writes `node_to_paths.pkl`). Add the root and
flags to `common.sh`, then submit a pinned launcher like `01_reduce_theia.sh` (the gateway passes
no environment, so `RED_DATASET` is exported inside the launcher). Theia chain, 2027-01-01:
`00_construct_theia.sh` (normal, 1 GPU, 8 CPUs, 64 GB, 180 min) then `01_reduce_theia.sh`
(normal, array 0-7, 2 at a time, 4 CPUs, 32 GB, 45 min).
