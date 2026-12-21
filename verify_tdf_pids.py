#!/usr/bin/env python3
"""
Checks for the TDF component files used by KAIROS / ORTHRUS (run before any GPU job).

  1. parity  : pidsmaker/utils/tdf.py == EULER's loaders/tdf.py (same components, same
               Eq. 17-20 vectors) on edges of the file
  2. refit   : refitting edges from the raw train+val gaps reproduces the stored components
               (with --from_construction / --keep_keys_root the gaps are read the way
               compute_tdf_pids.py read them: construction graphs before the reduction,
               keys restricted to the edges the reduction kept)
  3. rebuild : every rebuilt row is finite, >= 0 and sums to 1, for each d in --dims
  4. loader  : RKHSVectorLoader (normalize=none) returns exactly the rebuilt vectors for
               known keys and misses for unknown keys; on a legacy vector file with
               normalize=zscore it reproduces the former dict-loop lookup bit for bit
  5. keys    : the key set equals that of --reference_vectors_dir (the existing reduced graph)

    python verify_tdf_pids.py kairos_kde_diff CLEARSCOPE_E3 --tdf_dir <dir> \
        --artifacts_dir artifacts_clearscope_temporal [--reference_vectors_dir kde_vectors_temporal_hist20] \
        [--legacy_vectors_dir kde_vectors_temporal_dpgmm]
Exit status 1 if any check fails.
"""
import argparse
import importlib.util
import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pidsmaker.utils import tdf  # noqa: E402
from pidsmaker.utils.kde_vector_loader import RKHSVectorLoader  # noqa: E402

EULER_TDF = "/scratch/asawan15/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/EULER/loaders/tdf.py"
warnings.filterwarnings("ignore")


def euler_module():
    spec = importlib.util.spec_from_file_location("euler_tdf", EULER_TDF)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def legacy_lookup(edge_vectors, src, dst, et):
    """The former RKHSVectorLoader: per-dimension z-score, then a per-edge dict loop."""
    keys = list(edge_vectors.keys())
    allv = torch.stack([edge_vectors[k] for k in keys])
    mean, std = allv.mean(dim=0), allv.std(dim=0)
    std[std < 1e-8] = 1.0
    norm = {k: (edge_vectors[k] - mean) / std for k in keys}
    d = allv.shape[1]
    out = torch.zeros(len(src), d)
    mask = torch.zeros(len(src), dtype=torch.bool)
    for i, k in enumerate(zip(src.tolist(), dst.tolist(), et.tolist())):
        v = norm.get(k)
        if v is not None:
            out[i], mask[i] = v, True
    return out, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("dataset")
    ap.add_argument("--tdf_dir", required=True)
    ap.add_argument("--artifacts_dir", default=None)
    ap.add_argument("--feat_hash", default=None)
    ap.add_argument("--from_construction", default=None,
                    help="root whose construction graphs hold the fitted events (as in compute_tdf_pids.py)")
    ap.add_argument("--keep_keys_root", default=None, help="root whose feat_inference keys were kept")
    ap.add_argument("--keep_keys_hash", default=None)
    ap.add_argument("--reference_vectors_dir", default=None)
    ap.add_argument("--legacy_vectors_dir", default=None)
    ap.add_argument("--n_parity", type=int, default=60)
    ap.add_argument("--n_refit", type=int, default=20)
    ap.add_argument("--dims", type=int, nargs="+", default=[20, 100, 1000])
    a = ap.parse_args()

    ok = True
    rng = np.random.default_rng(0)
    raw = tdf.load_feature_file(tdf.feature_file_path(a.tdf_dir, a.dataset))
    assert tdf.is_tdf_file(raw), "not a TDF component file"
    meta, td = raw["metadata"], raw["tdf_dict"]
    keys = list(td.keys())
    k_bound = int(meta["max_components"])
    s = tdf.storage_summary(raw)
    print(f"[info] {len(keys)} edges, k={k_bound}, components/edge {s['components_mean']:.2f} "
          f"(max {s['components_max']}), {s['numbers_per_edge_mean']:.2f} numbers/edge, "
          f"{s['bytes_stored'] / 1e6:.3f} MB float64, fit {meta.get('fit_seconds', float('nan')):.1f}s wall")

    # raw gaps of the same edge set (needed by parity and refit)
    from kde_computation import SimpleConfig, extract_edge_timestamps, filter_merged_edges, load_config
    cfg = SimpleConfig(load_config(a.model), a.dataset)
    if a.from_construction:
        from compute_tdf_pids import edge_timestamps_from_construction
        edge_ts = edge_timestamps_from_construction(os.path.abspath(a.from_construction), a.dataset, n_threads=4)
    else:
        assert a.artifacts_dir, "give --artifacts_dir or --from_construction"
        edge_ts = extract_edge_timestamps(cfg, a.dataset, feat_hash=a.feat_hash, n_workers=4,
                                          artifacts_dir=os.path.abspath(a.artifacts_dir))
    gkeys, gaps, _ = filter_merged_edges(edge_ts, int(meta["min_occurrences"]), use_timestamp_diffs=True)
    if a.keep_keys_root:
        kept = extract_edge_timestamps(cfg, a.dataset, feat_hash=a.keep_keys_hash, n_workers=4,
                                       artifacts_dir=os.path.abspath(a.keep_keys_root))
        sel = [(k, g) for k, g in zip(gkeys, gaps) if k in kept]
        gkeys, gaps = [k for k, _ in sel], [g for _, g in sel]
        del kept
    gap_of = dict(zip(gkeys, gaps))
    if set(gkeys) != set(keys):
        print(f"[FAIL] keys: file has {len(keys)}, raw data gives {len(gkeys)}")
        ok = False
    else:
        print(f"[ok] keys: {len(keys)} edges = eligible edges of the raw data"
              + (" kept by the reduction" if a.keep_keys_root else ""))

    # 1. parity with EULER's tdf.py (skipped when the EULER source tree is not on this machine)
    if not os.path.isfile(EULER_TDF):
        print(f"[skip] parity with EULER tdf.py: {EULER_TDF} not found")
    else:
        eu = euler_module()
        sample = [keys[i] for i in rng.choice(len(keys), min(a.n_parity, len(keys)), replace=False)]
        bad = 0
        for k in sample:
            g = gap_of[k]
            c1, r1, _ = tdf.fit_tdf(g, k_bound, meta["retain"], meta["downsample"], meta["seed"], meta["max_iter"])
            c2, r2, _ = eu.fit_tdf(g, k_bound, meta["retain"], meta["downsample"], meta["seed"], meta["max_iter"])
            v1, v2 = tdf.tdf_vector(c1, r1, 50), eu.tdf_vector(c2, r2, 50)
            if not (np.array_equal(c1, c2) and np.array_equal(r1, r2) and np.array_equal(v1, v2)):
                bad += 1
        print(f"[{'ok' if bad == 0 else 'FAIL'}] parity with EULER tdf.py: {len(sample) - bad}/{len(sample)} identical")
        ok &= bad == 0

    # 2. refit == stored
    sample = [keys[i] for i in rng.choice(len(keys), min(a.n_refit, len(keys)), replace=False)]
    bad = 0
    for k in sample:
        c, r, _ = tdf.fit_tdf(gap_of[k], k_bound, meta["retain"], meta["downsample"], meta["seed"], meta["max_iter"])
        sc, sr = td[k]
        if not (np.array_equal(c, sc) and np.array_equal(r, sr)):
            bad += 1
    print(f"[{'ok' if bad == 0 else 'FAIL'}] refit == stored: {len(sample) - bad}/{len(sample)}")
    ok &= bad == 0

    # 3. rebuild properties
    for d in a.dims:
        _, mat = tdf.reconstruct_matrix(td, d)
        good = np.isfinite(mat).all() and (mat >= 0).all() and np.allclose(mat.sum(1), 1.0, atol=1e-4)
        n_const = sum(1 for c, r in td.values() if r[0] == r[1])
        print(f"[{'ok' if good else 'FAIL'}] rebuild d={d}: finite, >= 0, rows sum to 1 "
              f"(mass at g_1 mean {mat[:, 0].mean():.3f}; {n_const} edges with delta_min = delta_max)")
        ok &= bool(good)

    # 4. loader lookups
    d = a.dims[0]
    loader = RKHSVectorLoader(a.dataset, a.tdf_dir, rkhs_dim=d, normalize="none")
    q = [keys[i] for i in rng.choice(len(keys), min(500, len(keys)), replace=False)]
    miss = [(k[0], k[1], (k[2] + 1) % 10) for k in q[:50] if (k[0], k[1], (k[2] + 1) % 10) not in td]
    allq = q + miss
    src = torch.tensor([k[0] for k in allq]); dst = torch.tensor([k[1] for k in allq])
    et = torch.tensor([k[2] for k in allq])
    vec, mask = loader.get_vectors_batch(src, dst, torch.nn.functional.one_hot(et, 10))
    expect = torch.from_numpy(np.stack([tdf.tdf_vector(*td[k], d) for k in q]))
    good = (loader.dim == d and bool(mask[:len(q)].all()) and not bool(mask[len(q):].any())
            and torch.equal(vec[:len(q)], expect) and bool((vec[len(q):] == 0).all()))
    print(f"[{'ok' if good else 'FAIL'}] loader (normalize=none, d={d}): {len(q)} hits exact, {len(miss)} misses")
    ok &= good

    if a.legacy_vectors_dir and not os.path.isfile(tdf.feature_file_path(a.legacy_vectors_dir, a.dataset)):
        print(f"[skip] legacy file + zscore: {tdf.feature_file_path(a.legacy_vectors_dir, a.dataset)} not found")
    elif a.legacy_vectors_dir:
        lraw = torch.load(tdf.feature_file_path(a.legacy_vectors_dir, a.dataset), map_location="cpu")
        lkeys = list(lraw["edge_vectors"].keys())
        lq = [lkeys[i] for i in rng.choice(len(lkeys), min(500, len(lkeys)), replace=False)]
        lq += [(k[0], k[1], (k[2] + 1) % 10) for k in lq[:50]]
        s_, d_, e_ = (torch.tensor([k[i] for k in lq]) for i in range(3))
        old_v, old_m = legacy_lookup(lraw["edge_vectors"], s_, d_, e_)
        new = RKHSVectorLoader(a.dataset, a.legacy_vectors_dir, normalize="zscore")
        new_v, new_m = new.get_vectors_batch(s_, d_, e_)
        good = torch.equal(old_m, new_m) and torch.equal(old_v, new_v)
        print(f"[{'ok' if good else 'FAIL'}] legacy file + zscore: vectorised lookup == former dict loop "
              f"({int(old_m.sum())} hits, {int((~old_m).sum())} misses)")
        ok &= good

    # 5. key set vs the existing reduced graph
    if a.reference_vectors_dir:
        ref = tdf.load_feature_file(tdf.feature_file_path(a.reference_vectors_dir, a.dataset))
        rkeys, _ = tdf.feature_keys_and_counts(ref)
        good = rkeys == set(keys)
        print(f"[{'ok' if good else 'FAIL'}] key set == {a.reference_vectors_dir} ({len(rkeys)} keys)")
        ok &= good

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
