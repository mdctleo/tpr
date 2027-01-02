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

split_vectors:
  False (default): one file, <kde_vectors_dir>/<DATASET>_kde_vectors.pt, serves every lookup.
  True: one file per split, <kde_vectors_dir>/{train,val,test}/<DATASET>_kde_vectors.pt, each
  fitted on that split's own days. A lookup reads the table of the phase the run is in
  (run_timing.get_phase(): 'val' and 'test' select their tables, anything else the train
  table). A split whose file is missing has an empty table, so its edges all fall back.

Lookup: a float32 matrix (one row per edge plus an all-zero row for misses) and sorted
int64 key codes; a batch is resolved with torch.searchsorted on the device. The values
returned are identical to the former per-edge dict loop.
"""

import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from pidsmaker.utils import run_timing, tdf

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")

# key code = (src << 29) | (dst << 5) | edge_type ; valid for dst < 2^24, edge_type < 32
_DST_SHIFT, _SRC_SHIFT = 5, 29
_DST_LIMIT, _ET_LIMIT = 1 << 24, 1 << 5


def _encode(src, dst, et):
    return (src << _SRC_SHIFT) | (dst << _DST_SHIFT) | et


class _Table:
    """One lookup table: keys, the (N+1, d) matrix (last row = zeros for misses) and its index."""

    def __init__(self, keys: List, mat: torch.Tensor):
        self.keys = keys
        self.dim = int(mat.shape[1]) if mat.ndim == 2 else 0
        self.mat = torch.cat([mat, torch.zeros(1, self.dim)], dim=0)
        self.codes_sorted: Optional[torch.Tensor] = None
        self.perm: Optional[torch.Tensor] = None
        self.dict_fallback = False
        self.key_to_row: Dict = {}
        self.device = None
        self._build_index()

    def _build_index(self):
        if not self.keys:
            self.codes_sorted = torch.zeros(0, dtype=torch.long)
            self.perm = torch.zeros(0, dtype=torch.long)
            return
        k = np.asarray(self.keys, dtype=np.int64).reshape(-1, 3)
        if (k[:, 1] >= _DST_LIMIT).any() or (k[:, 2] >= _ET_LIMIT).any() or (k < 0).any():
            logger.warning("Node ids or edge types exceed the packed-key range; using the dict lookup")
            self.dict_fallback = True
            self.key_to_row = {tuple(map(int, kk)): i for i, kk in enumerate(self.keys)}
            return
        codes = torch.from_numpy(_encode(k[:, 0], k[:, 1], k[:, 2]))
        sorted_codes, perm = torch.sort(codes)
        if (sorted_codes[1:] == sorted_codes[:-1]).any():
            raise ValueError("Duplicate edge keys in the feature file")
        self.codes_sorted, self.perm = sorted_codes, perm

    def to(self, device: torch.device):
        if self.device == device:
            return
        self.device = device
        self.mat = self.mat.to(device)
        if self.codes_sorted is not None:
            self.codes_sorted = self.codes_sorted.to(device)
            self.perm = self.perm.to(device)

    def table_mb(self) -> float:
        codes = self.codes_sorted.numel() * 16 if self.codes_sorted is not None else 0
        return (self.mat.numel() * 4 + codes) / 1e6

    def rows(self, src: torch.Tensor, dst: torch.Tensor, et: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(row index per edge, hit mask); misses point at the zero row."""
        device = src.device
        if self.dict_fallback:
            rows = [self.key_to_row.get((int(s), int(d), int(e)), -1)
                    for s, d, e in zip(src.tolist(), dst.tolist(), et.tolist())]
            rows_t = torch.tensor(rows, dtype=torch.long, device=device)
            mask = rows_t >= 0
            return torch.where(mask, rows_t, torch.full_like(rows_t, len(self.keys))), mask
        valid = (src >= 0) & (dst >= 0) & (dst < _DST_LIMIT) & (et >= 0) & (et < _ET_LIMIT)
        codes = _encode(src.clamp(min=0), dst.clamp(min=0, max=_DST_LIMIT - 1), et.clamp(min=0, max=_ET_LIMIT - 1))
        pos = torch.searchsorted(self.codes_sorted, codes).clamp(max=self.codes_sorted.numel() - 1)
        mask = (self.codes_sorted[pos] == codes) & valid
        return torch.where(mask, self.perm[pos], torch.full_like(pos, len(self.keys))), mask


class RKHSVectorLoader:
    """Loads per-edge feature vectors and serves batched lookups."""

    def __init__(self, dataset_name: str, kde_vectors_dir: str = "kde_vectors",
                 rkhs_dim: Optional[int] = None, normalize: Optional[str] = None,
                 split_vectors: bool = False):
        self.dataset_name = dataset_name
        self.kde_vectors_dir = kde_vectors_dir
        self.requested_dim = int(rkhs_dim) if rkhs_dim else None
        self.normalize = (normalize or "zscore").lower()
        if self.normalize not in ("zscore", "none"):
            raise ValueError(f"kde_params.normalize must be 'zscore' or 'none', got {normalize}")
        self.split_vectors = bool(split_vectors)
        self.metadata: Dict = {}
        self.file_format = None
        self.device = None
        self.dim = 0
        self._keys: List = []          # keys of the single table, or of the train table
        self._table: Optional[_Table] = None
        self._tables: Dict[str, _Table] = {}
        if self.split_vectors:
            self._load_split_tables()
        else:
            self._load_vectors()

    # ------------------------------------------------------------------ loading
    def _read_file(self, vector_file: str, section: str) -> Optional[_Table]:
        """Read one feature file into a table (None when the file is missing)."""
        if not os.path.exists(vector_file):
            logger.warning(f"Feature vector file not found: {vector_file}; all edges use the fallback encoder")
            return None

        t0 = time.perf_counter()
        data = torch.load(vector_file, map_location="cpu")
        read_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        storage = None
        if tdf.is_tdf_file(data):
            file_format = tdf.FORMAT_TAG
            meta = dict(data.get("metadata", {}))
            d = self.requested_dim or int(meta.get("rkhs_dim", tdf.DEFAULT_DIM))
            keys, mat = tdf.reconstruct_matrix(data["tdf_dict"], d)
            storage = tdf.storage_summary(data)
            meta["rkhs_dim"] = d
            meta["reconstructed_from_components"] = True
        else:
            file_format = "vectors"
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

        table = _Table(keys, mat_t)
        if self.file_format is None:
            self.file_format = file_format
            self.metadata = meta

        logger.info(f"Loaded {len(keys)} feature vectors ({file_format}, dim={table.dim}, "
                    f"normalize={self.normalize}) from {vector_file}: read {read_s:.3f}s, "
                    f"rebuild {rebuild_s:.3f}s")
        run_timing.set_value(section, "file", os.path.abspath(vector_file))
        run_timing.set_value(section, "format", file_format)
        run_timing.set_value(section, "n_edges", len(keys))
        run_timing.set_value(section, "dim", table.dim)
        run_timing.set_value(section, "normalize", self.normalize)
        run_timing.set_value(section, "read_s", round(read_s, 4))
        run_timing.set_value(section, "rebuild_s", round(rebuild_s, 4))
        run_timing.set_value(section, "normalize_s", round(normalize_s, 4))
        run_timing.set_value(section, "table_mb", round(table.table_mb(), 3))
        run_timing.set_value(section, "file_mb", round(os.path.getsize(vector_file) / 1e6, 3))
        for k in ("max_components", "retain", "downsample", "fit_seconds", "build_seconds",
                  "feature_mode", "min_occurrences", "units", "range_mode", "lo", "hi", "splits"):
            if k in meta:
                run_timing.set_value(section, f"meta_{k}", meta[k])
        if storage is not None:
            run_timing.set_value(section, "storage", storage)
        return table

    def _load_vectors(self):
        table = self._read_file(tdf.feature_file_path(self.kde_vectors_dir, self.dataset_name), "features")
        if table is None:
            return
        self._table = table
        self._keys = table.keys
        self.dim = table.dim

    def _load_split_tables(self):
        run_timing.set_value("features", "split_vectors", True)
        for split in SPLITS:
            path = tdf.feature_file_path(os.path.join(self.kde_vectors_dir, split), self.dataset_name)
            table = self._read_file(path, f"features_{split}")
            if table is not None:
                self._tables[split] = table
        dims = {t.dim for t in self._tables.values() if len(t.keys) > 0}
        if len(dims) > 1:
            raise ValueError(f"split feature files differ in dimension: {sorted(dims)}")
        self.dim = dims.pop() if dims else 0
        for split in SPLITS:
            if split not in self._tables:
                self._tables[split] = _Table([], torch.zeros(0, self.dim))
        self._keys = self._tables["train"].keys
        logger.info("Split tables: " + ", ".join(f"{s} {len(self._tables[s].keys)} keys" for s in SPLITS))

    # ------------------------------------------------------------------ lookups
    def _active_table(self) -> Optional[_Table]:
        if not self.split_vectors:
            return self._table
        phase = run_timing.get_phase()
        return self._tables[phase if phase in ("val", "test") else "train"]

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
        table = self._active_table()
        if table is None or len(table.keys) == 0:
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

        rows_t, mask = table.rows(src, dst, et)
        vectors = table.mat.index_select(0, rows_t)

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
        for table in self._all_tables():
            table.to(device)
        logger.info(f"Feature table moved to {device}")

    def _all_tables(self) -> List[_Table]:
        if self.split_vectors:
            return list(self._tables.values())
        return [self._table] if self._table is not None else []

    def has_vector(self, src: int, dst: int, edge_type: int = 0) -> bool:
        return self.get_vector(src, dst, edge_type) is not None

    def split_sizes(self) -> Dict[str, int]:
        """Keys per split table (empty dict without split_vectors)."""
        return {s: len(t.keys) for s, t in self._tables.items()} if self.split_vectors else {}

    def get_coverage_stats(self) -> Dict:
        return {
            'num_edges_with_vectors': len(self._keys),
            'rkhs_dim': self.dim,
            'min_occurrences': self.metadata.get('min_occurrences', 10),
            'dataset': self.dataset_name,
            'format': self.file_format,
            'normalize': self.normalize,
            'split_vectors': self.split_vectors,
        }

    def __len__(self) -> int:
        """Keys with a vector (summed over the split tables with split_vectors)."""
        return sum(len(t.keys) for t in self._all_tables())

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
