#!/usr/bin/env python3
"""
Control feature file for the time-slot ablation: the fitted TDF vectors with the key-to-vector
link broken.

Reads a TDF component file (format 'tdf_components_v1', compute_tdf_pids.py), rebuilds every
edge's d-point vector (Eq. 17-20, pidsmaker.utils.tdf.reconstruct_matrix) and writes the same
vectors reassigned to the keys by one random permutation. The key set and the multiset of
vectors are those of the source file; only which key gets which vector changes, so a run on
this file sees per-key constant markers of the TDF's exact scale and shape without any of its
timing content.

Output: <output_dir>/<DATASET>_kde_vectors.pt in the legacy vector format read by
RKHSVectorLoader ({'edge_vectors': {(src, dst, edge_type): Tensor(d)}, 'metadata': {...}})
and <output_dir>/<DATASET>_perm_stats.json.

    python permute_tdf_vectors.py CLEARSCOPE_E3 \
        --tdf_dir tdf_exp/features/kairos/gr_tdf_pre_b100 \
        --output_dir tdf_exp/features/kairos/gr_tdf_perm_b100 --rkhs_dim 100 --seed 0
"""
import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import torch

from pidsmaker.utils import tdf


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--tdf_dir", required=True, help="directory holding <DATASET>_kde_vectors.pt (TDF components)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--rkhs_dim", type=int, default=None,
                   help="grid size d of the rebuilt vectors (default: the file's rkhs_dim)")
    p.add_argument("--seed", type=int, default=0, help="seed of the permutation")
    return p.parse_args(argv)


def permute_vectors(keys, mat, seed):
    """(permuted keys order kept, mat rows reassigned, permutation, n_fixed_points)."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(keys))
    return mat[perm], perm, int((perm == np.arange(len(keys))).sum())


def run(a):
    t0 = time.time()
    src_path = tdf.feature_file_path(a.tdf_dir, a.dataset)
    raw = tdf.load_feature_file(src_path)
    if not tdf.is_tdf_file(raw):
        raise SystemExit(f"{src_path} is not a '{tdf.FORMAT_TAG}' file")
    meta_src = dict(raw.get("metadata", {}))
    d = int(a.rkhs_dim or meta_src.get("rkhs_dim", tdf.DEFAULT_DIM))

    keys, mat = tdf.reconstruct_matrix(raw["tdf_dict"], d)
    mat_perm, perm, n_fixed = permute_vectors(keys, mat, a.seed)

    edge_vectors = {k: torch.from_numpy(np.ascontiguousarray(mat_perm[i])) for i, k in enumerate(keys)}
    counts = raw.get("counts", {})
    metadata = {
        "feature_mode": "tdf_permuted",
        "rkhs_dim": d,
        "min_occurrences": meta_src.get("min_occurrences"),
        "max_components": meta_src.get("max_components"),
        "source_file": os.path.abspath(src_path),
        "source_metadata_keys": sorted(meta_src.keys()),
        "seed": a.seed,
        "n_edges": len(keys),
        "n_fixed_points": n_fixed,
        "edge_key_format": "(src, dst, edge_type)",
        "edge_occurrence_counts": {f"{s},{t},{e}": int(c) for (s, t, e), c in counts.items()},
        "source": "permute_tdf_vectors.py",
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    out = {"edge_vectors": edge_vectors, "metadata": metadata}

    os.makedirs(a.output_dir, exist_ok=True)
    path = tdf.feature_file_path(a.output_dir, a.dataset)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(out, tmp)
    os.replace(tmp, path)

    stats = {k: v for k, v in metadata.items() if k != "edge_occurrence_counts"}
    stats.update({
        "file_bytes": os.path.getsize(path),
        "vector_sum_min": float(mat.sum(axis=1).min()),
        "vector_sum_max": float(mat.sum(axis=1).max()),
        "total_seconds": round(time.time() - t0, 3),
    })
    with open(os.path.join(a.output_dir, f"{a.dataset}_perm_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"permuted {len(keys):,} vectors (d={d}, seed={a.seed}, {n_fixed} fixed points) -> {path}")
    return path


if __name__ == "__main__":
    run(parse_args())
