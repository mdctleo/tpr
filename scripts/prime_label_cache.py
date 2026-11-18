#!/usr/bin/env python3
"""
Fill the dataset-level ground-truth cache (PIDS_LABEL_CACHE_DIR) while Postgres is up, so
that the training/evaluation array jobs of the TDF experiments run without a database.

Cached (all depend only on the dataset's database and ground-truth files):
  labelling.get_ground_truth, labelling.get_GP_of_each_attack,
  labelling.get_t2malicious_node_by_attack, utils.get_node_to_path_and_type

    PIDS_LABEL_CACHE_DIR=tdf_exp/label_cache python scripts/prime_label_cache.py kairos CLEARSCOPE_E3 \
        --artifact_dir ./artifacts_clearscope_temporal/ --database_host localhost \
        --construction.time_window_size=1 --featurization.emb_dim=128
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    if not os.environ.get("PIDS_LABEL_CACHE_DIR"):
        raise SystemExit("Set PIDS_LABEL_CACHE_DIR first")
    import wandb
    from pidsmaker.config import get_runtime_required_args, get_yml_cfg, update_task_paths_to_restart
    from pidsmaker.utils import labelling
    from pidsmaker.utils.utils import get_node_to_path_and_type, log

    wandb.init(mode="disabled")
    args, unknown = get_runtime_required_args(return_unknown_args=True, args=sys.argv[1:])
    if unknown:
        raise SystemExit(f"Unknown args {unknown}")
    cfg = get_yml_cfg(args)
    update_task_paths_to_restart(cfg)

    gt_nids, _, _ = labelling.get_ground_truth(cfg)
    gps = labelling.get_GP_of_each_attack(cfg)
    t2m = labelling.get_t2malicious_node_by_attack(cfg)
    n2p = get_node_to_path_and_type(cfg)
    cache = os.path.join(os.environ["PIDS_LABEL_CACHE_DIR"], cfg.dataset.name, "node_to_paths.pkl")
    if not os.path.exists(cache):
        import shutil
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        shutil.copy2(os.path.join(cfg.construction._node_id_to_path, "node_to_paths.pkl"), cache)
    log(f"Label cache primed for {cfg.dataset.name}: {len(gt_nids)} ground-truth nodes, "
        f"{len(gps)} attack(s), {sum(len(v) for v in t2m.values())} labelled timestamps, "
        f"{len(n2p)} node paths -> {os.environ['PIDS_LABEL_CACHE_DIR']}")


if __name__ == "__main__":
    main()
