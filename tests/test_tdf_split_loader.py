"""
kde_params.split_vectors: one feature table per split (train, val, test), served by run phase.

Covers: the table a lookup reads follows run_timing's phase (val and test select their tables,
anything else the train table); keys absent from the active table fall back; a missing split file
gives an empty table; tables of different dimension are refused; with split_vectors off the loader
reads the single file exactly as before; kde_patch passes the option through.
"""
import os

import numpy as np
import pytest
import torch

from pidsmaker.utils import run_timing, tdf
from pidsmaker.utils.kde_vector_loader import RKHSVectorLoader

DS = "SYNTH"
D = 4


def _write_vectors(dirname, vectors):
    """Legacy-format feature file {(src, dst, et): vector} under dirname/<DS>_kde_vectors.pt."""
    os.makedirs(dirname, exist_ok=True)
    ev = {k: torch.tensor(v, dtype=torch.float32) for k, v in vectors.items()}
    torch.save({"edge_vectors": ev, "metadata": {"rkhs_dim": D}}, tdf.feature_file_path(dirname, DS))


def _vec(fill):
    return np.full(D, fill, dtype=np.float32)


@pytest.fixture
def split_dir(tmp_path):
    root = str(tmp_path / "split")
    _write_vectors(os.path.join(root, "train"), {(1, 2, 0): _vec(1.0), (3, 4, 1): _vec(2.0)})
    _write_vectors(os.path.join(root, "val"), {(1, 2, 0): _vec(10.0)})
    _write_vectors(os.path.join(root, "test"), {(1, 2, 0): _vec(100.0), (5, 6, 2): _vec(200.0)})
    return root


@pytest.fixture(autouse=True)
def _reset_phase():
    run_timing.set_phase(None)
    yield
    run_timing.set_phase(None)


def _lookup(loader, keys):
    src = torch.tensor([k[0] for k in keys])
    dst = torch.tensor([k[1] for k in keys])
    et = torch.tensor([k[2] for k in keys])
    return loader.get_vectors_batch(src, dst, et)


def test_phase_selects_table(split_dir):
    loader = RKHSVectorLoader(DS, split_dir, normalize="none", split_vectors=True)
    assert loader.dim == D and loader.split_sizes() == {"train": 2, "val": 1, "test": 2}
    assert len(loader) == 5
    keys = [(1, 2, 0), (3, 4, 1), (5, 6, 2)]

    run_timing.set_phase("train")
    v, m = _lookup(loader, keys)
    assert m.tolist() == [True, True, False]
    assert v[0, 0].item() == 1.0 and v[1, 0].item() == 2.0 and v[2].abs().sum().item() == 0.0

    run_timing.set_phase("val")
    v, m = _lookup(loader, keys)
    assert m.tolist() == [True, False, False] and v[0, 0].item() == 10.0

    run_timing.set_phase("test")
    v, m = _lookup(loader, keys)
    assert m.tolist() == [True, False, True]
    assert v[0, 0].item() == 100.0 and v[2, 0].item() == 200.0

    for other in (None, "other", "inference_test", "evaluation"):
        run_timing.set_phase(other)
        v, m = _lookup(loader, keys)
        assert m.tolist() == [True, True, False] and v[0, 0].item() == 1.0, other


def test_missing_split_file_is_an_empty_table(tmp_path):
    root = str(tmp_path / "split")
    _write_vectors(os.path.join(root, "train"), {(1, 2, 0): _vec(1.0)})
    _write_vectors(os.path.join(root, "test"), {(1, 2, 0): _vec(3.0)})
    loader = RKHSVectorLoader(DS, root, normalize="none", split_vectors=True)
    assert loader.split_sizes() == {"train": 1, "val": 0, "test": 1}
    run_timing.set_phase("val")
    v, m = _lookup(loader, [(1, 2, 0)])
    assert not m.any() and v.shape == (1, D) and v.abs().sum().item() == 0.0
    run_timing.set_phase("test")
    v, m = _lookup(loader, [(1, 2, 0)])
    assert m.all() and v[0, 0].item() == 3.0


def test_dimension_mismatch_refused(tmp_path):
    root = str(tmp_path / "split")
    _write_vectors(os.path.join(root, "train"), {(1, 2, 0): _vec(1.0)})
    os.makedirs(os.path.join(root, "test"))
    torch.save({"edge_vectors": {(1, 2, 0): torch.zeros(D + 1)}, "metadata": {"rkhs_dim": D + 1}},
               tdf.feature_file_path(os.path.join(root, "test"), DS))
    with pytest.raises(ValueError):
        RKHSVectorLoader(DS, root, normalize="none", split_vectors=True)


def test_single_file_path_unchanged(tmp_path, split_dir):
    """split_vectors off: one file, same values in every phase, and the split layout is not read."""
    single = str(tmp_path / "single")
    _write_vectors(single, {(1, 2, 0): _vec(7.0)})
    loader = RKHSVectorLoader(DS, single, normalize="none")
    assert not loader.split_vectors and loader.split_sizes() == {} and len(loader) == 1
    for phase in ("train", "val", "test", None):
        run_timing.set_phase(phase)
        v, m = _lookup(loader, [(1, 2, 0), (5, 6, 2)])
        assert m.tolist() == [True, False] and v[0, 0].item() == 7.0

    # the split layout has no top-level file: the old path sees nothing there
    nothing = RKHSVectorLoader(DS, split_dir, normalize="none")
    assert len(nothing) == 0
    v, m = _lookup(nothing, [(1, 2, 0)])
    assert not m.any()


def test_tdf_component_files_per_split(tmp_path):
    """TDF component files (the format compute_tdf_pids.py writes) rebuild per split at the requested d."""
    rng = np.random.RandomState(0)
    root = str(tmp_path / "split")
    for split, scale in (("train", 1.0), ("test", 50.0)):
        comps, rng_, _ = tdf.fit_tdf(rng.exponential(scale, 300), max_components=5)
        os.makedirs(os.path.join(root, split))
        torch.save({"format": tdf.FORMAT_TAG, "tdf_dict": {(1, 2, 0): (comps, rng_)}, "counts": {(1, 2, 0): 301},
                    "metadata": {"rkhs_dim": 20}}, tdf.feature_file_path(os.path.join(root, split), DS))
    loader = RKHSVectorLoader(DS, root, rkhs_dim=8, normalize="none", split_vectors=True)
    assert loader.dim == 8
    run_timing.set_phase("train")
    v_train, m = _lookup(loader, [(1, 2, 0)])
    assert m.all()
    run_timing.set_phase("test")
    v_test, m = _lookup(loader, [(1, 2, 0)])
    assert m.all() and not torch.allclose(v_train, v_test)
    assert torch.allclose(v_test[0], torch.from_numpy(tdf.tdf_vector(*torch.load(
        tdf.feature_file_path(os.path.join(root, "test"), DS), weights_only=False)["tdf_dict"][(1, 2, 0)], 8)).float())


def test_kde_patch_passes_split_option(split_dir):
    from pidsmaker.kde_patch import PrecomputedKDETimeEncoder
    enc = PrecomputedKDETimeEncoder(out_channels=6, rkhs_dim=D, dataset_name=DS, kde_vectors_dir=split_dir,
                                    normalize="none", split_vectors=True)
    assert enc.rkhs_loader is not None and enc.rkhs_loader.split_vectors
    enc_off = PrecomputedKDETimeEncoder(out_channels=6, rkhs_dim=D, dataset_name=DS, kde_vectors_dir=split_dir,
                                        normalize="none")
    assert enc_off.rkhs_loader is not None and not enc_off.rkhs_loader.split_vectors and len(enc_off.rkhs_loader) == 0
