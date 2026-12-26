# PiKachu detect stage on the GPU (PyTorch backend, switchable)

## Summary
The detect stage of the CIC-IDS 2017 PiKachu grid ran the authors' edge-probability model in NumPy on
8 to 16 CPUs, 38 min to 5 h per run, 85 percent of it scoring 2.3 M flows against a 19,129-way softmax.
A PyTorch backend was added as a subclass of the authors' class, selected by `PIKACHU_BACKEND`, with
its own launchers, venv and output root (`pikachu_exp/runs_gpu`), and a flow-by-flow comparison
against the finished CPU runs. The authors' files and the CPU path are unchanged.

## Files touched
- `GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/anomaly_detection_gpu.py`: new, `AnomalyDetectionGPU`.
- `.../PIKACHU/pikachu_compare.py`: new, comparison CLI (exit 0 ok, 1 threshold exceeded, 2 not comparable).
- `.../PIKACHU/requirements_pikachu_gpu.txt`: new, torch 2.4.1 cu121 pin and index.
- `.../PIKACHU/pikachu_run.py`: modified, `PIKACHU_BACKEND` switch at the detector construction and a
  `backend` field (plus a `gpu` block for the GPU backend) in `run.json`.
- `.../PIKACHU/jobs/common.sh`: modified, `PIK_RUNS` and `PIK_SUMMARY` honour an environment override.
- `.../PIKACHU/jobs/01_prepare_gpu.sh`: new, builds `pikachu_exp/env_gpu` and reports CUDA.
- `.../PIKACHU/jobs/03_detect_gpu.sh`: new, runs `03_detect.sh` with the GPU backend into `runs_gpu`,
  then `pikachu_compare.py` against the CPU twin when it exists.
- `.../PIKACHU/jobs/04_summary_gpu.sh`: new, `04_summary.sh` over `runs_gpu` into `summary_gpu`.
- `.../PIKACHU/tests/test_anomaly_detection_gpu.py`: new, 15 tests (equivalence, chunking, compare CLI).
- Unchanged: `anomaly_detection.py`, `utils.py`, `pikachu.py`, `main.py`, `03_detect.sh`, `04_summary.sh`,
  `pikachu_summary.py`.

## Requirements
1. `AnomalyDetectionGPU` with `PIKACHU_DEVICE=cpu` and the authors' `AnomalyDetection` produce, on the
   same synthetic graphs, seed and feature dict, identical training rows and labels, weights equal to
   1e-10, scores equal to 1e-10 and identical metrics dicts.
2. `get_train_edges` of the subclass makes exactly the same `random.*` calls as the parent (same state
   after the call), and returns integer labels instead of one-hot rows.
3. The chunked gradient and cost equal the unchunked NumPy `propagate` to 1e-10 for any chunk size.
4. GPU scoring handles MultiGraph parallel edges (one score row per edge, own snapshot/time/anom), nodes
   without neighbours, and a feature dict with and without entries for a pair.
5. With `PIKACHU_BACKEND` unset or `cpu`, `pikachu_run.py detect` behaves exactly as today (same class,
   same `run.json` keys plus `backend: cpu`).
6. With `PIKACHU_BACKEND=gpu`, `run.json` records backend, torch version, device name, dtype and peak
   GPU allocation, and the weight pickle has the same name and `{"w": ndarray float64}` format.
7. `03_detect_gpu.sh` writes only under `runs_gpu`, never under `runs`. `03_detect.sh` and
   `04_summary.sh` are byte-for-byte unchanged.
8. `04_summary_gpu.sh` summarises `runs_gpu` into `summary_gpu` and reads nothing from `runs`.
9. `pikachu_compare.py` reports max and mean |score difference|, prediction flips, metric and cutoff
   differences, stage times and maxrss; exits 1 on any exceeded threshold, 0 on identical runs, 2 when
   the runs are not comparable.
10. Host memory of a GPU detect run stays below 32 GB and GPU memory below 8 GB at dim 1000 (observed
    on the cluster from `maxrss_mb` and `gpu.gpu_max_alloc_mb` in `run.json`).
11. GPU runs of configurations with a finished CPU twin pass `pikachu_compare.py` at the default
    thresholds (score 2e-7, flips 10, metrics 1e-6), observed from the array's `compare.json` files.
12. Every quantity the CPU path computes in float64 (logits, softmax, cost, gradient, weights, scores) is
    float64 on the GPU. Every quantity it computes in float32 (neighbour averages over the float32
    embeddings, concatenation with the float32 feature vectors) stays float32 in the CPU's order of
    operations. The authors' training softmax is normalised over the whole rows-by-nodes matrix
    (scipy default axis) and the GPU path reproduces that.

## Functions
### `anomaly_detection_gpu.AnomalyDetectionGPU(args, node_list, node_map, node_embeddings, idx, kde_dict=None)`
Purpose: the authors' detector with training and scoring on a torch device.
Input: as `AnomalyDetection`. Device from `PIKACHU_DEVICE` (default `cuda`, error if unavailable), row
chunk from `PIKACHU_GPU_CHUNK` (default 8192).
Output: `anomaly_detection(graphs, param_file)` returns the authors' `(edge_scores DataFrame, metrics
dict)` and sets `train_seconds`, `score_seconds`; writes the weight pickle `{"w": ndarray float64}`
under the same name and `results/results.txt` as the parent.

### `anomaly_detection_gpu.chunked_propagate(w, X, y, device, chunk) -> (dw, cost)`
Purpose: the authors' `propagate` for integer labels, in row chunks with a global log-sum-exp.
Input: `w` (nodes, features) float64, `X` (rows, features) in the embedding dtype, `y` (rows,) int64.
Output: `dw = (1/m) (p - Y)^T X` with `m = X.shape[1]`, `cost` = sklearn log loss of the clipped,
row-renormalised probabilities (printed only).

### `anomaly_detection_gpu.device_info(device) -> dict`
Purpose: the `gpu` block of `run.json`: torch version, device, dtype, device name, peak allocation.

### `pikachu_compare.py --cpu RUN --gpu RUN [--tol_score 2e-7] [--max_flips 10] [--tol_metric 1e-6] [--out JSON]`
Input: two run directories with `run.json` and `scores.npz`.
Output: a printed block (flows, score diff, flips, cutoff, metric diffs, times, memory, RESULT) and the
same as JSON with `--out`; exit code as in requirement 9.

### Launchers (argument-free, gateway-submitted)
- `01_prepare_gpu.sh`: `uv venv` + `uv pip install` of both requirement files into `pikachu_exp/env_gpu`,
  prints driver, torch, CUDA availability and device. Fails if CUDA is unavailable.
- `03_detect_gpu.sh`: exports `PIK_RUNS=.../runs_gpu`, `PY=env_gpu/bin/python`, `PIKACHU_BACKEND=gpu`,
  refuses a `PIK_RUNS` ending in `runs`, runs `03_detect.sh`, then compares with `runs/<config>/seed<NN>`
  if that CPU run is ok, writing `compare.json` next to the GPU run.
- `04_summary_gpu.sh`: exports `PIK_RUNS=.../runs_gpu`, `PIK_SUMMARY=.../summary_gpu`, execs `04_summary.sh`.

## Control and data flow
```
03_detect_gpu.sh --exports PIK_RUNS, PY, PIKACHU_BACKEND=gpu--> 03_detect.sh --> pikachu_run.py detect
                                                                                    |
                              PIKACHU_BACKEND == "gpu" ? AnomalyDetectionGPU : AnomalyDetection
                                                                                    |
   frozen embedding (float32) + graph CSV + feature file ---------------------------+
                                                                                    v
        get_train_edges (CPU, authors' loop, integer labels) -> X (rows x width), y
        gradient_descent (device): 10 x chunked_propagate -> w (float64) -> weights/param_*.pickle
        per test snapshot (device): neighbour means (float32, G.neighbors order) -> [H | feature]
                                     -> chunked softmax over nodes -> P[v], P[u] -> score
        calculate_performance_metrics (CPU, inherited) -> cutoff, metrics
                                                                                    |
                        runs_gpu/<config>/seed<NN>/{run.json (backend, gpu block), scores.npz}
                                                                                    |
   03_detect_gpu.sh: pikachu_compare.py --cpu runs/<config>/seed<NN> --gpu runs_gpu/... --> compare.json
04_summary_gpu.sh --exports PIK_RUNS, PIK_SUMMARY--> 04_summary.sh --> summary_gpu/
```

## Verification
Date: 2026-12-25.
Local (scratch Python 3.8 venv with TensorFlow 2.10 CPU, torch 2.4.1 CPU, numpy 1.23.5):
- `tests/test_anomaly_detection_gpu.py`: 15 passed (requirements 1 to 5, 9, 12 on synthetic graphs).
- End-to-end smoke run on a synthetic 16-node, 8-snapshot flow log: embed stage, then `03_detect.sh`
  (CPU) and `03_detect_gpu.sh` with `PIKACHU_DEVICE=cpu` on task 0. Both finished, scores identical
  (max |diff| 0), 0 flips, `compare.json` written, GPU run under `runs_gpu`, `run.json` carries
  `backend: gpu` and the `gpu` block.
- Independent verifier: see below.
Cluster (requirements 6, 10, 11): observed from the first GPU array, not run as a gate (user decision
2026-12-25).

### Independent verifier findings (2026-12-25, none blocking, user decision pending on each)
The verifier ran the 15 tests, its own numerics scripts (three datasets with self loops, parallel edges
and partial feature dicts, chunk sizes 1 to 8192, embedding scales 1e-3 to 1e3) and the launchers on a
fake root. Weights agreed to 7e-17, scores to 1.1e-16, neighbour averages bit-identical, `runs/`
untouched by the GPU launchers, `summary_gpu` written with `runs/` and `summary/` unreadable.
1. Low, latent: `_score_graph` takes the target column as `node_pos[str(v)]` while the parent uses the
   raw node id `v`. Identical only because `DataUtils.get_node_map` numbers nodes 0..n-1 in insertion
   order. Unreachable through `pikachu_run.py` (node map checked against the frozen map).
2. Low: `pikachu_compare.py` passes a metric that is NaN in exactly one run (practically unreachable,
   labels are checked equal first). A missing `scores.npz` exits 1 with a traceback instead of 2.
3. Low: the cutoff difference is reported, not thresholded (as the plan worded it).
4. Low: `03_detect_gpu.sh` and `04_summary_gpu.sh` hard-code the depot `pikachu_exp` default and ignore
   `PIDS`, unlike `common.sh`. A local run overriding only `PIDS` fails at the Python check, with no
   misdirected writes.
5. Info: the header comment of `03_detect_gpu.sh` says `runs/` is never read, but the comparison reads it.
6. Info: weight pickles differ at the bit level between backends (summation order), so the recorded
   sha256 is not a cross-backend check; the comparison does not use it.
7. Info: `test_pikachu_run_defaults_to_cpu_backend` is a source grep; the verifier's own launcher run
   covered the behaviour.
Cluster run (2026-12-26): `pik_prepare_gpu` 13612330 completed (torch 2.4.1+cu121, A100 80GB).
`pik_detect_gpu` 13612456, array 0-219 on normal, 2 concurrent, ran 20:59 EST Dec 25 to 06:17 EST
Dec 26, state COMPLETED, exit 0:0, all 220 runs under `pikachu_exp/runs_gpu` with status ok. The
CPU grid had finished only tdf_b100_d100 and tdf_b100_d200 (the other `runs/` dirs hold no
run.json), so 10 comparisons ran, all `RESULT: ok`: score max |diff| 0.0, 0 prediction flips,
identical cutoff and confusion counts, AUC diff 1e-16. Resources at dim 100: CPU total 3853 s
(train 460 s, scoring 3181 s, maxrss 62.5 GB) versus GPU total 224 s (train 2.8 s, scoring 17.4 s,
maxrss 4.2 GB, GPU peak 5.1 GB). At dim 1000: GPU total 241 s, maxrss 5.8 GB, GPU peak 5.9 GB
(requirement 10 met). Job peak over all tasks 5.47 GB host memory.

Not verifiable locally: CUDA branch of the `gpu` block, memory at dim 1000 (verifier's estimate 4 to
5 GB on the GPU at chunk 8192), the cu121 wheel install, CUDA determinism of `index_add_`.
