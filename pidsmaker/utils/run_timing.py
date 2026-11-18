"""
run_timing.py
=============
Per-run timing record for the TDF experiments, the PIDSMaker counterpart of EULER's
run.json (GIDSREP/.../EULER/spinup.py, readme_tdf_components.md §7 and §10).

Enabled only when the environment variable PIDS_RUN_JSON points to an output file.
Without it every function here is a cheap no-op, so normal PIDSMaker runs are unchanged.

What gets recorded (all times in seconds; *_cpu_s = process CPU time of the main process):
  context        host, SLURM ids, CPUs, GPU, argv, seed, start/end time, status
  stages         one entry per pipeline task (construction ... evaluation):
                 executed (False = reused from disk), wall_s, cpu_s, maxrss_mb after the task
  training       data load, model build (includes the feature-file read + Eq. 17-20 rebuild),
                 per-epoch train time / CPU / batches / loss / peak GPU+CPU memory,
                 tainted-batch (edges carrying a feature vector) forward/backward ms
  inference      per evaluated epoch: val and test wall time, batches, per-batch ms,
                 tainted-batch forward ms
  features       file format, edges, d, read_s, rebuild_s, in-memory table MB,
                 storage summary of the TDF components, lookup time per phase
  evaluation     per epoch: wall time and every scalar metric (tp, fp, ..., auc, ap)

The file is rewritten atomically after every stage (and at the end), so a run killed by
the 4-hour limit still leaves the timings of the stages it finished.
"""
import json
import os
import resource
import socket
import sys
import threading
import time
from contextlib import contextmanager

_LOCK = threading.Lock()
_STATE = {"data": None, "phase": None}


def path():
    return os.environ.get("PIDS_RUN_JSON") or None


def enabled():
    return path() is not None


def _sync_cuda():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception:
        pass


def maxrss_mb():
    """Peak resident set size of this process (Linux reports KiB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _data():
    if _STATE["data"] is None:
        cpus = None
        try:
            cpus = len(os.sched_getaffinity(0))
        except Exception:
            pass
        gpu = None
        try:
            import torch
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
        except Exception:
            pass
        _STATE["data"] = {
            "context": {
                "host": socket.gethostname(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
                "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
                "cpus_allowed": cpus,
                "gpu": gpu,
                "argv": sys.argv,
                "train_seed": int(os.environ.get("PIDS_TRAIN_SEED", "0") or 0),
                "run_label": os.environ.get("PIDS_RUN_LABEL"),
                "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "loadavg_start": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
            },
            "status": "running",
            "stages": {},
            "training": {"epochs": {}},
            "inference": {"epochs": {}},
            "features": {},
            "evaluation": {"epochs": {}},
        }
    return _STATE["data"]


def set_value(section, key, value):
    if not enabled():
        return
    with _LOCK:
        _data().setdefault(section, {})[key] = value


def add_value(section, key, value):
    if not enabled():
        return
    with _LOCK:
        d = _data().setdefault(section, {})
        d[key] = d.get(key, 0) + value


def epoch_value(section, epoch, key, value):
    if not enabled():
        return
    with _LOCK:
        ep = _data().setdefault(section, {}).setdefault("epochs", {}).setdefault(str(epoch), {})
        ep[key] = value


def set_phase(name):
    """Current phase ('train', 'val', 'test', ...) used to split feature-lookup time."""
    _STATE["phase"] = name


def get_phase():
    return _STATE["phase"] or "other"


@contextmanager
def timed(section, key, epoch=None, sync=True):
    """Record wall and CPU seconds of a block as <key>_s / <key>_cpu_s."""
    if not enabled():
        yield
        return
    if sync:
        _sync_cuda()
    w0, c0 = time.perf_counter(), time.process_time()
    try:
        yield
    finally:
        if sync:
            _sync_cuda()
        wall, cpu = time.perf_counter() - w0, time.process_time() - c0
        if epoch is None:
            set_value(section, f"{key}_s", round(wall, 4))
            set_value(section, f"{key}_cpu_s", round(cpu, 4))
        else:
            epoch_value(section, epoch, f"{key}_s", round(wall, 4))
            epoch_value(section, epoch, f"{key}_cpu_s", round(cpu, 4))


def batch_summary(results):
    """Aggregate BatchTimingResult objects: all batches, tainted (>= 1 edge with a feature
    vector) and untainted, mean forward / backward / total milliseconds."""
    def agg(rs):
        if not rs:
            return {"n": 0}
        out = {"n": len(rs), "edges": int(sum(r.total_edges for r in rs)),
               "feature_edges": int(sum(r.kde_eligible_edges for r in rs))}
        for f in ("forward_time_ms", "backward_time_ms", "total_time_ms"):
            vals = [getattr(r, f) for r in rs if getattr(r, f, None) is not None]
            if vals:
                out[f"{f}_mean"] = round(sum(vals) / len(vals), 4)
                out[f"{f}_sum"] = round(sum(vals), 2)
        return out

    results = list(results)
    return {
        "all": agg(results),
        "tainted": agg([r for r in results if r.kde_eligible_edges > 0]),
        "untainted": agg([r for r in results if r.kde_eligible_edges == 0]),
    }


def flush(status=None):
    """Atomically rewrite the JSON file."""
    p = path()
    if p is None:
        return
    with _LOCK:
        d = _data()
        if status is not None:
            d["status"] = status
        d["context"]["maxrss_mb"] = maxrss_mb()
        d["context"]["last_update"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if status in ("ok", "failed"):
            d["context"]["end_time"] = d["context"]["last_update"]
            d["context"]["loadavg_end"] = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        tmp = f"{p}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(d, f, indent=1, default=_jsonable)
        os.replace(tmp, p)


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    try:
        import torch
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
    except Exception:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)
