"""
RKHS / temporal feature-vector loader for the KDE-patched TGN time encoder.

Edge keys are 3-tuples (src, dst, edge_type), i.e. the paper's (u, v, tau).

Two file formats are read from <kde_vectors_dir>/<DATASET>_kde_vectors.pt:
  * TDF components ('format': 'tdf_components_v1', written by compute_tdf_pids.py):
    per edge only the retained DPGMM components (w, mu, sigma) and (delta_min, delta_max)
    are stored; the d-point vectors of Eq. 17-20 are rebuilt here at load time, with
    d = kde_params.rkhs_dim (or the file's default when not given).
  * Legacy vectors ({'edge_vectors': {key: Tensor(d)}, 'metadata': {...}}), written by
    kde_computation.py and compute_temporal_features.py; loaded as before.

normalize:
  'zscore' (default, the original behaviour): z-score every dimension across edges.
  'none'  : use the vectors as built (Eq. 20 for TDF, as EULER does).

Lookup: a float32 matrix (one row per edge plus an all-zero row for misses) and sorted
int64 key codes; a batch is resolved with torch.searchsorted on the device. The values
returned are identical to the former per-edge dict loop.
"""

import logging
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from pidsmaker.utils import run_timing, tdf

logger = logging.getLogger(__name__)

# key code = (src << 29) | (dst << 5) | edge_type ; valid for dst < 2^24, edge_type < 32
_DST_SHIFT, _SRC_SHIFT = 5, 29
_DST_LIMIT, _ET_LIMIT = 1 << 24, 1 << 5


def _encode(src, dst, et):
    return (src << _SRC_SHIFT) | (dst << _DST_SHIFT) | et


class RKHSVectorLoader:
    """Loads per-edge feature vectors and serves batched lookups."""

    def __init__(self, dataset_name: str, kde_vectors_dir: str = "kde_vectors",
                 rkhs_dim: Optional[int] = None, normalize: Optional[str] = None):
        self.dataset_name = dataset_name
        self.kde_vectors_dir = kde_vectors_dir
        self.requested_dim = int(rkhs_dim) if rkhs_dim else None
        self.normalize = (normalize or "zscore").lower()
        if self.normalize not in ("zscore", "none"):
            raise ValueError(f"kde_params.normalize must be 'zscore' or 'none', got {normalize}")
        self.metadata: Dict = {}
        self.file_format = None
        self.device = None
        self.dim = 0
        self._keys = []
        self._mat = None          # (N+1, d) float32, last row = zeros (miss)
        self._codes_sorted = None  # (N,) int64
        self._perm = None          # (N,) int64 row index of each sorted code
        self._dict_fallback = False
        self._load_vectors()

    # ------------------------------------------------------------------ loading
    def _load_vectors(self):
        vector_file = tdf.feature_file_path(self.kde_vectors_dir, self.dataset_name)
        if not os.path.exists(vector_file):
            logger.warning(f"Feature vector file not found: {vector_file}; all edges use the fallback encoder")
            return

        t0 = time.perf_counter()
        data = torch.load(vector_file, map_location="cpu")
        read_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        storage = None
        if tdf.is_tdf_file(data):
            self.file_format = tdf.FORMAT_TAG
            meta = dict(data.get("metadata", {}))
            d = self.requested_dim or int(meta.get("rkhs_dim", tdf.DEFAULT_DIM))
            keys, mat = tdf.reconstruct_matrix(data["tdf_dict"], d)
            storage = tdf.storage_summary(data)
            meta["rkhs_dim"] = d
            meta["reconstructed_from_components"] = True
        else:
            self.file_format = "vectors"
            meta = dict(data.get("metadata", {}))
            ev = data.get("edge_vectors", {})
            keys = list(ev.keys())
            mat = (torch.stack([torch.as_tensor(ev[k], dtype=torch.float32) for k in keys]).numpy()
                   if keys else np.zeros((0, int(meta.get("rkhs_dim", 0) or 0)), dtype=np.float32))
            if self.requested_dim and mat.shape[1] != self.requested_dim:
                logger.warning(f"kde_params.rkhs_dim={self.requested_dim} but the vector file has "
                               f"dim {mat.shape[1]}; using the file's dim")
            meta["rkhs_dim"] = int(mat.shape[1])
        meta.pop("edge_occurrence_counts", None)  # can be huge; not needed for lookups
        rebuild_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        mat_t = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32))
        if self.normalize == "zscore" and len(keys) > 0:
            mean = mat_t.mean(dim=0)
            std = mat_t.std(dim=0)
            std[std < 1e-8] = 1.0
            mat_t = (mat_t - mean) / std
            logger.info(f"Z-scored vectors: mean_norm={mean.norm():.4e}, std_range=[{std.min():.4e}, {std.max():.4e}]")
        normalize_s = time.perf_counter() - t2

        self._keys = keys
        self.dim = int(mat_t.shape[1]) if mat_t.ndim == 2 else 0
        self.metadata = meta
        self._mat = torch.cat([mat_t, torch.zeros(1, self.dim)], dim=0)
        self._build_index()

        table_mb = (self._mat.numel() * 4 + (self._codes_sorted.numel() * 16 if self._codes_sorted is not None else 0)) / 1e6
        logger.info(f"Loaded {len(keys)} feature vectors ({self.file_format}, dim={self.dim}, "
                    f"normalize={self.normalize}) from {vector_file}: read {read_s:.3f}s, "
                    f"rebuild {rebuild_s:.3f}s")
        run_timing.set_value("features", "file", os.path.abspath(vector_file))
        run_timing.set_value("features", "format", self.file_format)
        run_timing.set_value("features", "n_edges", len(keys))
        run_timing.set_value("features", "dim", self.dim)
        run_timing.set_value("features", "normalize", self.normalize)
        run_timing.set_value("features", "read_s", round(read_s, 4))
        run_timing.set_value("features", "rebuild_s", round(rebuild_s, 4))
        run_timing.set_value("features", "normalize_s", round(normalize_s, 4))
        run_timing.set_value("features", "table_mb", round(table_mb, 3))
        run_timing.set_value("features", "file_mb", round(os.path.getsize(vector_file) / 1e6, 3))
        for k in ("max_components", "retain", "downsample", "fit_seconds", "build_seconds",
                  "feature_mode", "min_occurrences", "units", "range_mode", "lo", "hi"):
            if k in meta:
                run_timing.set_value("features", f"meta_{k}", meta[k])
        if storage is not None:
            run_timing.set_value("features", "storage", storage)

    def _build_index(self):
        if not self._keys:
            self._codes_sorted = torch.zeros(0, dtype=torch.long)
            self._perm = torch.zeros(0, dtype=torch.long)
            return
        k = np.asarray(self._keys, dtype=np.int64).reshape(-1, 3)
        if (k[:, 1] >= _DST_LIMIT).any() or (k[:, 2] >= _ET_LIMIT).any() or (k < 0).any():
            logger.warning("Node ids or edge types exceed the packed-key range; using the dict lookup")
            self._dict_fallback = True
            self._key_to_row = {tuple(map(int, kk)): i for i, kk in enumerate(self._keys)}
            return
        codes = torch.from_numpy(_encode(k[:, 0], k[:, 1], k[:, 2]))
        sorted_codes, perm = torch.sort(codes)
        if (sorted_codes[1:] == sorted_codes[:-1]).any():
            raise ValueError("Duplicate edge keys in the feature file")
        self._codes_sorted, self._perm = sorted_codes, perm

    # ------------------------------------------------------------------ lookups
    def get_vectors_batch(self, src_batch: torch.Tensor, dst_batch: torch.Tensor,
                          edge_type_batch: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """(vectors (B, d) float32, mask (B,) bool) for a batch of edges; misses get zeros."""
        timing = run_timing.enabled()
        if timing:
            if src_batch.is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

        device = src_batch.device
        B = src_batch.shape[0]
        if self._mat is None or len(self._keys) == 0:
            return (torch.zeros(B, self.dim, device=device, dtype=torch.float32),
                    torch.zeros(B, dtype=torch.bool, device=device))
        if self.device != device:
            self.set_device(device)

        if edge_type_batch is None:
            et = torch.zeros(B, dtype=torch.long, device=device)
        elif isinstance(edge_type_batch, torch.Tensor):
            et = edge_type_batch.max(dim=1).indices if edge_type_batch.ndim == 2 else edge_type_batch
            et = et.to(device=device, dtype=torch.long)
        else:
            et = torch.as_tensor(edge_type_batch, dtype=torch.long, device=device)
        src = src_batch.to(dtype=torch.long)
        dst = dst_batch.to(dtype=torch.long)

        if self._dict_fallback:
            rows = [self._key_to_row.get((int(s), int(d), int(e)), -1)
                    for s, d, e in zip(src.tolist(), dst.tolist(), et.tolist())]
            rows_t = torch.tensor(rows, dtype=torch.long, device=device)
            mask = rows_t >= 0
            rows_t = torch.where(mask, rows_t, torch.full_like(rows_t, len(self._keys)))
        else:
            valid = (src >= 0) & (dst >= 0) & (dst < _DST_LIMIT) & (et >= 0) & (et < _ET_LIMIT)
            codes = _encode(src.clamp(min=0), dst.clamp(min=0, max=_DST_LIMIT - 1), et.clamp(min=0, max=_ET_LIMIT - 1))
            pos = torch.searchsorted(self._codes_sorted, codes).clamp(max=self._codes_sorted.numel() - 1)
            mask = (self._codes_sorted[pos] == codes) & valid
            rows_t = torch.where(mask, self._perm[pos], torch.full_like(pos, len(self._keys)))
        vectors = self._mat.index_select(0, rows_t)

        if timing:
            if src_batch.is_cuda:
                torch.cuda.synchronize()
            phase = run_timing.get_phase()
            run_timing.add_value("features", f"lookup_{phase}_s", time.perf_counter() - t0)
            run_timing.add_value("features", f"lookup_{phase}_calls", 1)
        return vectors, mask

    def get_vector(self, src: int, dst: int, edge_type: int = 0) -> Optional[torch.Tensor]:
        v, m = self.get_vectors_batch(torch.tensor([src]), torch.tensor([dst]), torch.tensor([edge_type]))
        return v[0] if bool(m[0]) else None

    def set_device(self, device: torch.device):
        if self.device == device:
            return
        self.device = device
        if self._mat is not None:
            self._mat = self._mat.to(device)
            self._codes_sorted = self._codes_sorted.to(device)
            self._perm = self._perm.to(device)
        logger.info(f"Feature table moved to {device}")

    def has_vector(self, src: int, dst: int, edge_type: int = 0) -> bool:
        return self.get_vector(src, dst, edge_type) is not None

    def get_coverage_stats(self) -> Dict:
        return {
            'num_edges_with_vectors': len(self._keys),
            'rkhs_dim': self.dim,
            'min_occurrences': self.metadata.get('min_occurrences', 10),
            'dataset': self.dataset_name,
            'format': self.file_format,
            'normalize': self.normalize,
        }

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, edge_key: Tuple[int, int, int]) -> bool:
        return self.has_vector(*edge_key)


# Global loader instance (singleton pattern), used by encoders/precomputed_kde_time_encoder.py
_global_loader: Optional[RKHSVectorLoader] = None


def get_rkhs_loader(dataset_name: Optional[str] = None, kde_vectors_dir: str = "kde_vectors") -> RKHSVectorLoader:
    global _global_loader
    if _global_loader is None:
        if dataset_name is None:
            raise ValueError("dataset_name must be provided on first call to get_rkhs_loader()")
        _global_loader = RKHSVectorLoader(dataset_name, kde_vectors_dir)
    return _global_loader


def reset_rkhs_loader():
    global _global_loader
    _global_loader = None
