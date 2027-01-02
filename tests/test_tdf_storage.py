"""
TDF storage on top of the reduction baselines (docs/features/2027-01-02-reduction-tdf-storage.md).

compute_tdf_pids.py: --splits (day groups read from a construction root) and --keep_keys_construction
(surviving edges read from a construction-layout root); the default call unchanged against the
pre-change script (commit a9038ea). jobs/reduction/02_tdf.sh and common.sh's tdf_root; the
scripts/tdf_storage_summary.py arithmetic.

    /ws/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_tdf_storage.py
"""
import csv
import json
import os
import subprocess
import sys

import networkx as nx
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pidsmaker.config.config import DATASET_DEFAULT_CONFIG  # noqa: E402
from pidsmaker.utils import tdf  # noqa: E402
from pidsmaker.utils.dataset_utils import rel2id_darpa_tc  # noqa: E402


def _load_summarizer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tdf_storage_summary", os.path.join(ROOT, "scripts", "tdf_storage_summary.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


summ = _load_summarizer()

PRE_CHANGE_COMMIT = "a9038ea"
DATASET = "CLEARSCOPE_E3"
SEC = 10**9
BASE = 1_522_800_000 * SEC
DAYS = DATASET_DEFAULT_CONFIG[DATASET]
TRAIN, VAL, TEST = DAYS["train_files"][0], DAYS["val_files"][0], DAYS["test_files"][0]
READ, WRITE = "EVENT_READ", "EVENT_WRITE"
FIT_ARGS = ["--max_components", "3", "--max_iter", "30", "--n_jobs", "1", "--io_workers", "1"]


def key(u, v, label):
    return (u, v, rel2id_darpa_tc[label] - 1)


def events(u, v, label, n, gap_s, day_offset=0):
    """n events of one key, gap_s seconds apart, starting day_offset seconds into the day."""
    return [(u, v, label, (day_offset + i * gap_s) * SEC) for i in range(n)]


# Keys of the synthetic graph (counts per day):
#   A = (1, 2, READ)  30 on every day            -> eligible with any splits
#   B = (3, 4, WRITE) 30 on the test day only    -> eligible only when test is read
#   C = (5, 6, READ)  3 on every day             -> never eligible (9 < 10 events)
#   D = (7, 8, READ)  30 on the train day only   -> eligible, dropped by the "technique"
A, B, C, D = key(1, 2, READ), key(3, 4, WRITE), key(5, 6, READ), key(7, 8, READ)


def unfused_edges():
    per_day = {}
    for day in (TRAIN, VAL, TEST):
        es = events(1, 2, READ, 30, 7) + events(5, 6, READ, 3, 60)
        if day == TEST:
            es += events(3, 4, WRITE, 30, 3)
        if day == TRAIN:
            es += events(7, 8, READ, 30, 11)
        per_day[day] = es
    return per_day


def kept_edges():
    """What a technique kept: every key but D, and only every third event of A and B."""
    out = {}
    for day, es in unfused_edges().items():
        kept = []
        seen = {}
        for e in es:
            k = key(e[0], e[1], e[2])
            if k == D:
                continue
            seen[k] = seen.get(k, 0) + 1
            if k in (A, B) and seen[k] % 3 != 1:
                continue
            kept.append(e)
        out[day] = kept
    return out


def build_root(root, edges_by_day):
    hdir = os.path.join(root, "construction", DATASET, "construction", "h1")
    for day, es in edges_by_day.items():
        ddir = os.path.join(hdir, "nx", day)
        os.makedirs(ddir)
        day_num = int(day.split("_")[1])
        base = BASE + day_num * 86400 * SEC
        per_window = {}
        for u, v, label, t in es:
            per_window.setdefault((base + t) // (60 * SEC), []).append((u, v, label, base + t))
        for w0, rows in per_window.items():
            g = nx.MultiDiGraph()
            for u, v, label, t in rows:
                for n in (u, v):
                    if str(n) not in g:
                        g.add_node(str(n), node_type="file", label=f"/n{n}")
                g.add_edge(str(u), str(v), label=label, time=int(t))
            torch.save(g, os.path.join(ddir, f"w{w0}"))
    with open(os.path.join(hdir, "done.txt"), "w") as f:
        f.write("Task done")
    return hdir


def run_fit(script, out_dir, *extra):
    cmd = [sys.executable, script, "kairos_kde_diff", DATASET, "--output_dir", out_dir, *FIT_ARGS, *extra]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def load(out_dir):
    raw = tdf.load_feature_file(tdf.feature_file_path(out_dir, DATASET))
    with open(os.path.join(out_dir, f"{DATASET}_tdf_stats.json")) as f:
        stats = json.load(f)
    return raw, stats


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    base = tmp_path_factory.mktemp("roots")
    unfused, kept = os.path.join(base, "unfused"), os.path.join(base, "kept")
    build_root(unfused, unfused_edges())
    build_root(kept, kept_edges())
    return unfused, kept


@pytest.fixture(scope="module")
def fits(roots, tmp_path_factory):
    """Four runs of the fit script: default splits, all splits, all splits + kept root, pre-change script."""
    unfused, kept = roots
    base = tmp_path_factory.mktemp("fits")
    outs = {k: os.path.join(base, k) for k in ("default", "all", "kept", "old")}
    r = run_fit("compute_tdf_pids.py", outs["default"], "--from_construction", unfused)
    assert r.returncode == 0, r.stderr[-3000:]
    r = run_fit("compute_tdf_pids.py", outs["all"], "--from_construction", unfused, "--splits", "train", "val", "test")
    assert r.returncode == 0, r.stderr[-3000:]
    r = run_fit("compute_tdf_pids.py", outs["kept"], "--from_construction", unfused, "--splits", "train", "val",
                "test", "--keep_keys_construction", kept)
    assert r.returncode == 0, r.stderr[-3000:]
    old = os.path.join(base, "compute_tdf_pids_old.py")
    src = subprocess.run(["git", "show", f"{PRE_CHANGE_COMMIT}:compute_tdf_pids.py"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    # the old script resolves its imports from its own directory: run a copy placed in the repo root
    old_in_root = os.path.join(ROOT, "_compute_tdf_pids_prechange_tmp.py")
    with open(old_in_root, "w") as f:
        f.write(src)
    try:
        r = run_fit(old_in_root, outs["old"], "--from_construction", unfused)
    finally:
        os.remove(old_in_root)
    assert r.returncode == 0, r.stderr[-3000:]
    return outs


# --------------------------------------------------------------------------------------------
# Requirement 1: --splits
# --------------------------------------------------------------------------------------------

def test_default_splits_read_train_and_val_only(fits):
    raw, stats = load(fits["default"])
    assert set(raw["tdf_dict"]) == {A, D}                 # B lives on the test day only, C has < 10 events
    assert raw["counts"][A] == 60                         # 30 on the train day + 30 on the val day
    assert raw["metadata"]["splits"] == ["train", "val"]
    assert stats["splits"] == ["train", "val"]


def test_all_splits_read_the_test_day(fits):
    raw, stats = load(fits["all"])
    assert set(raw["tdf_dict"]) == {A, B, D}
    assert raw["counts"][A] == 90 and raw["counts"][B] == 30
    assert raw["metadata"]["splits"] == ["train", "val", "test"]
    assert stats["n_events_total"] == 3 * 30 + 3 * 3 + 30 + 30


def test_splits_need_a_construction_source(tmp_path):
    r = run_fit("compute_tdf_pids.py", str(tmp_path / "o"), "--artifacts_dir", str(tmp_path), "--splits", "train",
                "val", "test")
    assert r.returncode != 0 and "--from_construction" in r.stderr


# --------------------------------------------------------------------------------------------
# Requirement 2: --keep_keys_construction
# --------------------------------------------------------------------------------------------

def test_kept_root_restricts_keys_and_records_counts(fits, roots):
    raw, stats = load(fits["kept"])
    assert set(raw["tdf_dict"]) == {A, B}                 # D dropped by the technique, C never eligible
    meta = raw["metadata"]
    assert meta["keep_keys_construction"] == os.path.abspath(roots[1])
    assert meta["keep_keys_root"] is None
    assert meta["algorithm1"] is True
    after = meta["timestamps_after_reduction"]
    assert after == {f"{A[0]},{A[1]},{A[2]}": 30, f"{B[0]},{B[1]},{B[2]}": 10}   # every third event kept
    assert raw["counts"][A] == 90                         # counts stay the unfused ones
    assert stats["algorithm1"] is True


def test_kept_fit_equals_unrestricted_fit_on_shared_keys(fits):
    """Each edge's components depend only on its own unfused timestamps."""
    all_raw, _ = load(fits["all"])
    kept_raw, _ = load(fits["kept"])
    for k in (A, B):
        np.testing.assert_array_equal(all_raw["tdf_dict"][k][0], kept_raw["tdf_dict"][k][0])
        np.testing.assert_array_equal(all_raw["tdf_dict"][k][1], kept_raw["tdf_dict"][k][1])


def test_two_key_filters_are_exclusive(roots, tmp_path):
    r = run_fit("compute_tdf_pids.py", str(tmp_path / "o"), "--from_construction", roots[0], "--keep_keys_root",
                roots[1], "--keep_keys_construction", roots[1])
    assert r.returncode != 0 and "not both" in r.stderr


# --------------------------------------------------------------------------------------------
# Requirement 3: the default call is unchanged
# --------------------------------------------------------------------------------------------

VOLATILE = {"created", "load_seconds", "fit_seconds", "fit_cpu_seconds", "per_edge_fit_seconds", "n_jobs"}


def test_default_call_matches_pre_change_script(fits):
    new, _ = load(fits["default"])
    old, _ = load(fits["old"])
    assert set(new["tdf_dict"]) == set(old["tdf_dict"])
    for k in new["tdf_dict"]:
        np.testing.assert_array_equal(new["tdf_dict"][k][0], old["tdf_dict"][k][0])
        np.testing.assert_array_equal(new["tdf_dict"][k][1], old["tdf_dict"][k][1])
    assert new["counts"] == old["counts"]
    nm = {k: v for k, v in new["metadata"].items() if k not in VOLATILE}
    om = {k: v for k, v in old["metadata"].items() if k not in VOLATILE}
    assert nm.pop("keep_keys_construction") is None       # the one new field, unset by default
    assert nm == om


# --------------------------------------------------------------------------------------------
# Requirement 4: launcher and common.sh
# --------------------------------------------------------------------------------------------

JOBS = os.path.join(ROOT, "jobs", "reduction")


def test_launchers_parse_and_branch():
    for name in ("02_tdf.sh", "02_tdf_theia.sh", "03_tdf_summary.sh", "common.sh"):
        subprocess.run(["bash", "-n", os.path.join(JOBS, name)], check=True)
    with open(os.path.join(JOBS, "02_tdf.sh")) as f:
        s = f.read()
    assert s.startswith("#!/bin/bash -l\n")
    assert "[skip]" in s and "_tdf_stats.json" in s
    assert s.count('scripts/tdf_storage_summary.py "$DATASET" --red_root "$RED"') == 2  # after skip and after fit
    with open(os.path.join(JOBS, "03_tdf_summary.sh")) as f:
        u = f.read()
    assert u.startswith("#!/bin/bash -l\n") and "CLEARSCOPE_E3 THEIA_E3" in u
    assert 'scripts/tdf_storage_summary.py "$ds" --red_root "$RED"' in u
    assert "reduction_summary.json" in s and "exit 1" in s
    assert "--from_construction" in s and "--keep_keys_construction" in s and "--splits train val test" in s
    assert "--retain" not in s and "--max_components" not in s and "--downsample" not in s  # paper defaults
    with open(os.path.join(JOBS, "02_tdf_theia.sh")) as f:
        t = f.read()
    assert "RED_DATASET=THEIA_E3" in t and "02_tdf.sh" in t


def test_common_sh_tdf_root(tmp_path):
    out = subprocess.run(
        ["bash", "-c", f"PIDS={tmp_path} RED_DATASET=THEIA_E3 source {JOBS}/common.sh && tdf_root pcar && echo $TDF_MODEL"],
        capture_output=True, text=True, check=True).stdout.split()
    assert out == [f"{tmp_path}/red_exp/THEIA_E3/tdf/pcar", "kairos_kde_diff"]


# --------------------------------------------------------------------------------------------
# Requirement 5: summarizer
# --------------------------------------------------------------------------------------------

def write_reduction_summary(red_root, technique, edges_in, edges_kept, bytes_in, bytes_out):
    d = os.path.join(red_root, DATASET, technique, "construction", DATASET, "construction", "h1")
    os.makedirs(d)
    total = {"edges_in": edges_in, "edges_kept": edges_kept, "reduction_pct": 100.0 * (edges_in - edges_kept) / edges_in,
             "nodes_before": 10, "nodes_after": 9, "bytes_in": bytes_in, "bytes_out": bytes_out,
             "bytes_reduction_pct": 100.0 * (bytes_in - bytes_out) / bytes_in}
    with open(os.path.join(d, "reduction_summary.json"), "w") as f:
        json.dump({"technique": technique, "total": total}, f)


def write_tdf(red_root, technique, comps_by_key):
    d = os.path.join(red_root, DATASET, "tdf", technique)
    os.makedirs(d)
    td = {k: (np.asarray(c, dtype=np.float64), np.array([1.0, 2.0])) for k, c in comps_by_key.items()}
    out = {"format": tdf.FORMAT_TAG, "tdf_dict": td, "counts": {k: 10 for k in td}, "metadata": {"rkhs_dim": 20}}
    torch.save(out, tdf.feature_file_path(d, DATASET))
    with open(os.path.join(d, f"{DATASET}_tdf_stats.json"), "w") as f:
        json.dump({"storage": tdf.storage_summary(out), "fit_seconds": 12.34}, f)


def test_summarizer_rows(tmp_path):
    red = str(tmp_path / "red_exp")
    write_reduction_summary(red, "cpr", 1000, 500, 2_000_000, 1_000_000)
    write_reduction_summary(red, "pcar", 1000, 250, 2_000_000, 400_000)
    # cpr: two edges, weights (.6,.32,.08) and (.97,.03); 95 % keeps 3 and 1 components, 90 % keeps 2 and 1
    write_tdf(red, "cpr", {(1, 2, 0): [[0.6, 1.0, 0.1], [0.32, 2.0, 0.1], [0.08, 3.0, 0.1]],
                           (3, 4, 1): [[0.97, 5.0, 0.2], [0.03, 9.0, 0.2]]})
    out = str(tmp_path / "s.csv")
    summ.main([DATASET, "--red_root", red, "--out", out, "--techniques", "cpr", "pcar", "fused"])
    with open(out) as f:
        rows = {r["technique"]: r for r in csv.DictReader(f)}
    assert list(rows) == ["cpr", "pcar", "fused"]
    c = rows["cpr"]
    assert (c["edges_before"], c["edges_after"], c["edges_removed_pct"]) == ("1000", "500", "50.0")
    assert (c["bytes_before"], c["bytes_after"], c["bytes_removed_pct"]) == ("2000000", "1000000", "50.0")
    assert (c["tdf_edges"], c["tdf_components"], c["tdf_numbers"]) == ("2", "5", str(3 * 5 + 2 * 2))
    assert c["tdf_bytes_f64"] == str(19 * 8) and c["tdf_bytes_f32"] == str(19 * 4)
    assert c["tdf_overhead_pct_f64"] == str(round(100.0 * 19 * 8 / 1_000_000, 4))
    assert c["tdf_edge_equiv"] == "4.8"                                    # 19 / 4 rounded to one decimal
    assert c["tdf_bytes_f64_retain95"] == str((3 * 3 + 2 + 3 * 1 + 2) * 8)   # 3 and 1 components
    assert c["tdf_bytes_f64_retain90"] == str((3 * 2 + 2 + 3 * 1 + 2) * 8)   # 2 and 1 components
    assert c["tdf_fit_seconds"] == "12.3"
    p = rows["pcar"]                                                       # reduction only, TDF columns empty
    assert p["edges_after"] == "250" and all(p[col] == "" for col in summ.TDF_COLS)
    f_ = rows["fused"]                                                     # nothing at all
    assert all(f_[col] == "" for col in summ.RED_COLS + summ.TDF_COLS)


def test_retained_numbers_at_99_is_at_most_stored():
    rng = np.random.default_rng(0)
    td = {}
    for i in range(20):
        k = rng.integers(1, 8)
        w = rng.dirichlet(np.ones(k))
        td[(i, i + 1, 0)] = (np.column_stack([w, rng.normal(size=k), np.abs(rng.normal(size=k))]), np.array([0.0, 1.0]))
    stored = sum(3 * c.shape[0] + 2 for c, _ in td.values())
    n99, n95, n90 = (summ.retained_numbers(td, r) for r in (0.99, 0.95, 0.90))
    assert n90 <= n95 <= n99 <= stored
