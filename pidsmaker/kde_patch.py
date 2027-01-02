"""
KDE / TDF time-encoding patch for KAIROS and ORTHRUS (TGN encoders).

Replaces TGN's TimeEncoder class with one that also holds a PrecomputedKDETimeEncoder.
In TGNEncoder.forward the edge-feature time slot of every TGN edge whose
(src, dst, edge_type) has a precomputed vector becomes Linear(d -> time_dim)(vector);
all other edges, and every call made by TGN memory, keep the standard
cos(Linear(delta_t)) encoding (same weights as before: the fallback Linear).

Which call is which is decided explicitly: TGNEncoder.forward asks the encoder for the
edge-feature encoding when TGNEncoder._kde_edge_encoding is True (set by
patch_for_kde_time_encoding). Earlier versions monkey-patched TGNEncoder.forward and
guessed from the batch size whether a call came from TGN memory; that could misassign
vectors when a memory update happened to have as many rows as the TGN batch.

Vectors come from RKHSVectorLoader, which reads TDF component files (rebuilt with
Eq. 17-20 at d = kde_params.rkhs_dim) or legacy vector files, optionally z-scored
(kde_params.normalize). With kde_params.split_vectors the loader holds one table per
split (train, val, test) and serves the table of the phase the run is in.
"""

import logging
import os
from typing import Optional

import torch
import torch.nn as nn

from pidsmaker.utils.kde_vector_loader import RKHSVectorLoader

logger = logging.getLogger(__name__)

# Global state (usage counters are kept as device tensors to avoid a sync per batch)
_kde_state = {
    'vectors_loaded': False,
    'dataset_name': None,
    'device': None,
    'stats': {
        'total_edges': 0,
        'edges_with_kde': 0,
        'fallback_count': 0,
        'kde_count': 0,
    },
}


def _as_int(x):
    return int(x.item()) if isinstance(x, torch.Tensor) else int(x)


class PrecomputedKDETimeEncoder(nn.Module):
    """Time encoder using precomputed per-edge vectors, with the standard cosine
    encoding as fallback for edges without a vector."""

    def __init__(
        self,
        out_channels: int,
        rkhs_dim: int = 20,
        dataset_name: Optional[str] = None,
        kde_vectors_dir: str = "kde_vectors",
        device: Optional[torch.device] = None,
        normalize: Optional[str] = None,
        integration: str = "replace",
        split_vectors: bool = False,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.dataset_name = dataset_name
        self._device = device or torch.device('cpu')
        if integration not in ("replace", "concat"):
            raise ValueError(f"kde_params.integration must be 'replace' or 'concat', got {integration}")
        self.integration = integration

        self.rkhs_loader: Optional[RKHSVectorLoader] = None
        if dataset_name is not None:
            try:
                self.rkhs_loader = RKHSVectorLoader(dataset_name, kde_vectors_dir,
                                                    rkhs_dim=rkhs_dim, normalize=normalize,
                                                    split_vectors=split_vectors)
                if len(self.rkhs_loader) > 0:
                    logger.info(f"Loaded {len(self.rkhs_loader)} feature vectors for {dataset_name}")
                    _kde_state['stats']['edges_with_kde'] = len(self.rkhs_loader)
                    _kde_state['vectors_loaded'] = True
                else:
                    logger.warning(f"No feature vectors found for {dataset_name} in {kde_vectors_dir}")
            except Exception as e:
                logger.warning(f"Failed to load feature vectors: {e}")
                self.rkhs_loader = None

        # Projection width follows the vectors actually loaded (the rebuild size d for TDF files)
        if self.rkhs_loader is not None and self.rkhs_loader.dim > 0:
            rkhs_dim = self.rkhs_loader.dim
        self.rkhs_dim = rkhs_dim

        self.rkhs_projection = nn.Linear(rkhs_dim, out_channels)
        self.fallback_encoder = nn.Linear(1, out_channels)
        self.to(self._device)

    def reset_parameters(self):
        self.rkhs_projection.reset_parameters()
        self.fallback_encoder.reset_parameters()

    def forward(self, src: torch.Tensor, dst: torch.Tensor, t_diff: torch.Tensor,
                edge_type: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = t_diff.shape[0]
        device = t_diff.device

        if self.rkhs_loader is None or len(self.rkhs_loader) == 0:
            return self.fallback_encoder(t_diff.view(-1, 1)).cos()

        rkhs_vectors, mask = self.rkhs_loader.get_vectors_batch(src, dst, edge_type)

        output = torch.zeros(batch_size, self.out_channels, device=device, dtype=torch.float32)
        if mask.any():
            output[mask] = self.rkhs_projection(rkhs_vectors[mask])
        if (~mask).any():
            output[~mask] = self.fallback_encoder(t_diff[~mask].view(-1, 1)).cos()

        stats = _kde_state['stats']
        n_kde = mask.sum()
        stats['kde_count'] = stats['kde_count'] + n_kde
        stats['fallback_count'] = stats['fallback_count'] + (batch_size - n_kde)
        return output

    def forward_concat(self, src: torch.Tensor, dst: torch.Tensor, t_diff: torch.Tensor,
                       edge_type: Optional[torch.Tensor] = None) -> torch.Tensor:
        """integration='concat': [cos(Linear(t_diff)) for every edge | Linear(vector) for keyed
        edges, zeros otherwise], width 2 * out_channels."""
        batch_size = t_diff.shape[0]
        device = t_diff.device
        time_enc = self.fallback_encoder(t_diff.view(-1, 1)).cos()

        vec_enc = torch.zeros(batch_size, self.out_channels, device=device, dtype=torch.float32)
        if self.rkhs_loader is not None and len(self.rkhs_loader) > 0:
            rkhs_vectors, mask = self.rkhs_loader.get_vectors_batch(src, dst, edge_type)
            if mask.any():
                vec_enc[mask] = self.rkhs_projection(rkhs_vectors[mask])
            n_kde = mask.sum()
        else:
            n_kde = 0
        stats = _kde_state['stats']
        stats['kde_count'] = stats['kde_count'] + n_kde
        stats['fallback_count'] = stats['fallback_count'] + (batch_size - n_kde)
        return torch.cat([time_enc, vec_enc.to(time_enc.dtype)], dim=-1)


def patch_for_kde_time_encoding(cfg) -> bool:
    """Replace TGN's TimeEncoder and switch TGNEncoder to the explicit KDE edge encoding."""
    try:
        kde_params = getattr(cfg, 'kde_params', None)
        if kde_params is None:
            logger.warning("No kde_params found in config, skipping KDE patching")
            return False
        if not isinstance(kde_params, dict):
            kde_params = dict(kde_params)

        dataset_name = cfg.dataset.name if hasattr(cfg, 'dataset') else 'CLEARSCOPE_E3'
        rkhs_dim = kde_params.get('rkhs_dim', 20)
        normalize = kde_params.get('normalize', None) or 'zscore'
        integration = (kde_params.get('integration', None) or 'replace').lower()
        split_vectors = bool(kde_params.get('split_vectors', False))

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        kde_vectors_dir = kde_params.get('kde_vectors_dir', 'kde_vectors')
        if not os.path.isabs(kde_vectors_dir):
            kde_vectors_dir = os.path.join(base_dir, kde_vectors_dir)

        logger.info("Patching for KDE time encoding:")
        logger.info(f"  Dataset: {dataset_name}")
        logger.info(f"  rkhs_dim (d): {rkhs_dim}")
        logger.info(f"  normalize: {normalize}")
        logger.info(f"  integration: {integration}")
        logger.info(f"  split_vectors: {split_vectors}")
        logger.info(f"  vectors dir: {kde_vectors_dir}")

        _kde_state['dataset_name'] = dataset_name

        import pidsmaker.tgn as tgn_module

        class KDEPatchedTimeEncoder(nn.Module):
            """TimeEncoder replacement: memory calls get cos(Linear(t)); TGNEncoder uses
            kde_encoder for the edge-feature slot (see TGNEncoder.forward)."""

            def __init__(self, out_channels: int):
                super().__init__()
                self.kde_encoder = PrecomputedKDETimeEncoder(
                    out_channels=out_channels,
                    rkhs_dim=rkhs_dim,
                    dataset_name=dataset_name,
                    kde_vectors_dir=kde_vectors_dir,
                    device=_kde_state.get('device', torch.device('cpu')),
                    normalize=normalize,
                    integration=integration,
                    split_vectors=split_vectors,
                )
                self.out_channels = out_channels

            def reset_parameters(self):
                self.kde_encoder.reset_parameters()

            def forward(self, t: torch.Tensor) -> torch.Tensor:
                return self.kde_encoder.fallback_encoder(t.view(-1, 1)).cos()

        tgn_module.TimeEncoder = KDEPatchedTimeEncoder

        import pidsmaker.encoders.tgn_encoder as tgn_encoder_module
        tgn_encoder_module.TGNEncoder._kde_edge_encoding = True

        logger.info("Successfully patched for KDE time encoding (explicit edge-feature path)")
        return True

    except Exception as e:
        logger.error(f"Failed to patch for KDE time encoding: {e}")
        import traceback
        traceback.print_exc()
        return False


def reset_kde_state(model: nn.Module):
    """Reset KDE usage counters for a fresh training run."""
    _kde_state['stats'] = {
        'total_edges': 0,
        'edges_with_kde': _kde_state['stats'].get('edges_with_kde', 0),
        'fallback_count': 0,
        'kde_count': 0,
    }
    logger.info("KDE state reset")


def finalize_kde_training(model: nn.Module):
    """No-op for precomputed vectors (kept for API compatibility)."""
    logger.info("KDE training finalized (using precomputed vectors)")
    log_kde_debug_stats(model, -1, "final")


def log_kde_debug_stats(model: nn.Module, epoch: int, phase: str):
    stats = _kde_state['stats']
    kde_count, fallback_count = _as_int(stats['kde_count']), _as_int(stats['fallback_count'])
    total_uses = kde_count + fallback_count
    if total_uses > 0:
        kde_ratio = kde_count / total_uses * 100
        logger.info(f"[Epoch {epoch}] KDE Stats ({phase}):")
        logger.info(f"  - Edges with KDE vectors: {stats['edges_with_kde']}")
        logger.info(f"  - KDE uses: {kde_count} ({kde_ratio:.1f}%)")
        logger.info(f"  - Fallback uses: {fallback_count} ({100 - kde_ratio:.1f}%)")
        logger.info(f"  - Vectors loaded: {_kde_state['vectors_loaded']}")


def kde_usage_counts():
    """(kde_count, fallback_count) as Python ints."""
    s = _kde_state['stats']
    return _as_int(s['kde_count']), _as_int(s['fallback_count'])
