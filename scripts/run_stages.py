#!/usr/bin/env python3
"""
Run the PIDSMaker pipeline only up to (and including) one stage, with PIDSMaker's own
hashing and restart logic. Used to build the shared "prep" artifact roots of the TDF
experiments (construction -> feat_inference) without training a model.

    python scripts/run_stages.py <model> <DATASET> --until feat_inference \
        [any pidsmaker.main argument, e.g. --construction.time_window_size=1 \
         --construction.fuse_edge=False --artifact_dir ./tdf_exp/prep/x/ --database_host localhost]
        [--paths_json out.json]   # writes {stage: task_path} for the stages it covered

Stages already done (done marker present) are skipped, so re-running is cheap.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ORDER = ["construction", "transformation", "featurization", "feat_inference",
         "batching", "training", "evaluation", "triage"]


def _pop_opt(argv, name):
    if name in argv:
        i = argv.index(name)
        val = argv[i + 1]
        del argv[i:i + 2]
        return val
    for i, a in enumerate(argv):
        if a.startswith(name + "="):
            del argv[i]
            return a.split("=", 1)[1]
    return None


def main():
    argv = sys.argv[1:]
    until = _pop_opt(argv, "--until") or "feat_inference"
    paths_json = _pop_opt(argv, "--paths_json")
    if until not in ORDER:
        raise SystemExit(f"--until must be one of {ORDER}")

    import wandb
    from pidsmaker.config import (get_runtime_required_args, get_yml_cfg, set_task_to_done,
                                  update_task_paths_to_restart)
    from pidsmaker.main import get_task_to_module
    from pidsmaker.utils.utils import log, set_seed

    wandb.init(mode="disabled")
    args, unknown = get_runtime_required_args(return_unknown_args=True, args=argv)
    if unknown:
        raise SystemExit(f"Unknown args {unknown}")
    cfg = get_yml_cfg(args)
    set_seed(cfg)

    paths = {}
    for task in ORDER[:ORDER.index(until) + 1]:
        should_restart = update_task_paths_to_restart(cfg)
        info = get_task_to_module(cfg)[task]
        paths[task] = os.path.abspath(info["task_path"])
        if should_restart[task]:
            t0 = time.time()
            log(f"[run_stages] {task}: running -> {info['task_path']}")
            info["module"].main(cfg)
            set_task_to_done(info["task_path"])
            log(f"[run_stages] {task}: done in {time.time() - t0:.1f}s")
        else:
            log(f"[run_stages] {task}: already done ({info['task_path']})")

    if paths_json:
        os.makedirs(os.path.dirname(os.path.abspath(paths_json)), exist_ok=True)
        with open(paths_json, "w") as f:
            json.dump(paths, f, indent=2)
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
