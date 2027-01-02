"""
Tests of the grid definition (pikachu_grid.py), the CPR writer (pikachu_cpr.py), the inherited view and the
rescoring script (pikachu_scoring.py, pikachu_rescore.py), the summary's third view (pikachu_summary.py) and
the launcher logic of jobs/common.sh and jobs/03_detect.sh (seed packing, feature-aware skip rule, missing
feature guard) through a shell harness with a stub pikachu_run.py. No TensorFlow, no torch, no GPU.

    python -m pytest tests/test_pikachu_grid.py -q -p no:cacheprovider
"""
import json
import pickle
import os
import stat
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PIK = os.path.dirname(HERE)
sys.path.insert(0, PIK)

import pikachu_grid as grid  # noqa: E402
from pikachu_scoring import inherited_or_orig, inherited_view, orig_view, pair_ids  # noqa: E402


# ----------------------------------------------------------------------------- requirement 1: grid
def test_grid_shape_and_paradigm():
    names = [c["name"] for c in grid.CONFIGS]
    assert len(names) == 45 and len(set(names)) == 45
    assert "red" not in names and names[:3] == ["base", "base_red", "tdf_b5_d20"]
    assert names[-1] == "tdf_split_b100_d100"   # appended: every earlier index keeps its meaning
    by = {c["name"]: c for c in grid.CONFIGS}
    assert by["base_red"] == dict(name="base_red", family="main", graph="base", feature="red_base.pkl",
                                  mode="red", dim=3, orig_view=False, feature_test=None)
    assert by["cpr_red"]["feature"] == "red_base.pkl" and by["cpr_red"]["dim"] == 3
    assert by["cpr_hist100"]["feature"] == "hist100_base.pkl" and by["cpr_hist100"]["dim"] == 100
    assert by["cpr_q100"]["feature"] == "q100_base.pkl" and by["cpr_q100"]["dim"] == 101
    assert by["cpr_tdf_pre_b100_d100"]["feature"] == "tdf_pre_b100_cpr.pkl"
    assert by["cpr_tdf_post_b100_d100"]["feature"] == "tdf_post_b100_cpr.pkl"
    # every feature of a CPR config except the post TDF is computed from the original graph
    spec_csv = {name: csv for name, csv, _ in grid.FEATURE_SPECS}
    for c in grid.CONFIGS:
        if c["feature"]:
            assert c["feature"] in spec_csv, c
            expect = "cpr" if c["name"] == "cpr_tdf_post_b100_d100" else "base"
            assert spec_csv[c["feature"]] == expect, c
    assert grid.GRAPHS == ["base", "cpr"] and set(grid.GRAPH_CSV) == {"base", "cpr"}
    assert ("red_base.pkl", "base", "--mode red") in grid.FEATURE_SPECS
    for gone in ("hist100_cpr.pkl", "q100_cpr.pkl", "red_cpr.pkl"):
        assert gone not in spec_csv and gone not in grid.FEATURE_FILES
    assert "BASE+RED graph" not in grid.__doc__
    for word in ("10 consecutive seeds", "225 tasks", "reduced", "orig", "inherited", "grid_status"):
        assert word in grid.__doc__, word
    assert not hasattr(grid, "run_status")   # one status report only: grid_status in jobs/common.sh


def test_unchanged_configs_keep_definition():
    """The 40 configs the paradigm did not touch keep name, graph, feature, mode, dim and relative order."""
    by = {c["name"]: c for c in grid.CONFIGS}
    expect = {"base": ("base", None, None, 0), "cpr_base": ("cpr", None, None, 0),
              "tdf_b100_d1000": ("base", "tdf_b100_base.pkl", "tdf", 1000), "hist5": ("base", "hist5_base.pkl", "hist", 5),
              "q1000": ("base", "q1000_base.pkl", "quantiles", 1001),
              "cpr_tdf_post_b100_d100": ("cpr", "tdf_post_b100_cpr.pkl", "tdf", 100),
              "cpr_tdf_pre_b100_d100": ("cpr", "tdf_pre_b100_cpr.pkl", "tdf", 100)}
    for n, (g, f, m, d) in expect.items():
        c = by[n]
        assert (c["graph"], c["feature"], c["mode"], c["dim"]) == (g, f, m, d), n
    names = [c["name"] for c in grid.CONFIGS]
    tdf = [n for n in names if n.startswith("tdf_b")]
    assert tdf == [f"tdf_b{b}_d{d}" for b in (5, 10, 100) for d in (20, 40, 60, 80, 100, 200, 500, 1000)]
    assert names.index("cpr_base") < names.index("cpr_tdf_post_b100_d100") < names.index("cpr_hist100") \
        < names.index("cpr_q100") < names.index("cpr_red") < names.index("cpr_tdf_pre_b100_d100")


def test_split_config_reads_test_fit_for_scoring():
    """tdf_split_b100_d100: original graph, Monday TDF for the training rows, test-period TDF for the scored
    flows; no other config names a second feature file; the test fit is built from the original log."""
    by = {c["name"]: c for c in grid.CONFIGS}
    c = by["tdf_split_b100_d100"]
    assert (c["family"], c["graph"], c["feature"], c["mode"], c["dim"], c["orig_view"]) == \
        ("main", "base", "tdf_b100_base.pkl", "tdf", 100, False)
    assert c["feature_test"] == "tdf_b100_base_test.pkl"
    assert all(cc["feature_test"] is None for cc in grid.CONFIGS if cc["name"] != "tdf_split_b100_d100")
    spec = {name: (csv, extra) for name, csv, extra in grid.FEATURE_SPECS}
    assert spec["tdf_b100_base_test.pkl"] == ("base", "--mode tdf --bound 100 --rows test")
    assert "tdf_b100_base_test.pkl" in grid.FEATURE_FILES and "tdf_b100_base.pkl" in grid.FEATURE_FILES
    assert grid.config_indices(["tdf_split_b100_d100"]) == list(range(2200, 2250))
    out = subprocess.run([sys.executable, os.path.join(PIK, "pikachu_grid.py"), "resolve", "2200"],
                         capture_output=True, text=True)
    assert "CFG_NAME=tdf_split_b100_d100" in out.stdout and "CFG_FEATURE_TEST=tdf_b100_base_test.pkl" in out.stdout
    out = subprocess.run([sys.executable, os.path.join(PIK, "pikachu_grid.py"), "resolve", "0"],
                         capture_output=True, text=True)
    assert "CFG_FEATURE_TEST=\n" in out.stdout   # empty for a config without a second file


def test_features_rows_test_fits_on_the_scored_snapshots(tmp_path):
    """pikachu_features.py --rows test: the fit uses exactly the snapshots after the first --trainwin ids;
    --rows train (the default) the first --trainwin ones."""
    csv = tmp_path / "cic_20.csv"
    rows, t = [], 0
    for s in range(4):                       # snapshots 0-1 train, 2-3 test with trainwin 2
        pairs = [("10.0.0.1", "10.0.1.1")] * 14 if s < 2 else [("10.0.0.1", "10.0.1.1")] * 14 + [("10.0.0.9", "10.0.1.1")] * 14
        for (a, b) in pairs:
            rows.append((t, a, b, 0, s))
            t += 1
    pd.DataFrame(rows, columns=["timestamp", "src_computer", "dst_computer", "label", "snapshot"]).to_csv(csv)
    outs = {}
    for which in ("train", "test"):
        out = tmp_path / f"q_{which}.pkl"
        r = subprocess.run([sys.executable, os.path.join(PIK, "pikachu_features.py"), "--csv", str(csv), "--mode",
                            "quantiles", "--uniform", "3", "--output", str(out), "--trainwin", "2", "--rows", which],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        raw = pickle.load(open(out, "rb"))
        outs[which] = (raw, raw["metadata"])
        assert json.load(open(str(out) + ".json"))["rows"] == which
    tr, trm = outs["train"]
    te, tem = outs["test"]
    assert trm["rows"] == "train" and trm["fit_snapshot_ids"] == [0, 1] and trm["fit_rows"] == 28
    assert tem["rows"] == "test" and tem["fit_snapshot_ids"] == [2, 3] and tem["fit_rows"] == 56
    assert set(tr["kde_dict"]) == {("10.0.0.1", "10.0.1.1")}                      # the pair seen in training
    assert set(te["kde_dict"]) == {("10.0.0.1", "10.0.1.1"), ("10.0.0.9", "10.0.1.1")}   # plus the test-only pair


def test_grid_cli(tmp_path):
    py = sys.executable
    out = subprocess.run([py, os.path.join(PIK, "pikachu_grid.py"), "feature_of", "cpr_red"], capture_output=True, text=True)
    assert out.stdout.strip() == "red_base.pkl"
    out = subprocess.run([py, os.path.join(PIK, "pikachu_grid.py"), "feature_of", "base"], capture_output=True, text=True)
    assert out.stdout.strip() == ""
    out = subprocess.run([py, os.path.join(PIK, "pikachu_grid.py"), "graphs"], capture_output=True, text=True)
    assert out.stdout.split() == ["base", "cpr"]
    out = subprocess.run([py, os.path.join(PIK, "pikachu_grid.py"), "resolve", "50"], capture_output=True, text=True)
    assert "CFG_NAME=base_red" in out.stdout and "CFG_SEED=0" in out.stdout and "CFG_FEATURE=red_base.pkl" in out.stdout
    out = subprocess.run([py, os.path.join(PIK, "pikachu_grid.py"), "status", "x"], capture_output=True, text=True)
    assert out.returncode != 0 and "Usage:" in out.stdout + out.stderr   # unknown command: the docstring is printed


# ----------------------------------------------------------------------------- requirement 2: CPR writer
def _small_log(path, n_pairs=3, reps=4, snaps=4):
    rows = []
    t = 0
    for s in range(snaps):
        for p in range(n_pairs):
            for _ in range(reps):
                rows.append((t, f"10.0.0.{p}", "10.0.1.1", int(s == snaps - 1 and p == 0), s))
                t += 1
    df = pd.DataFrame(rows, columns=["timestamp", "src_computer", "dst_computer", "label", "snapshot"])
    df.to_csv(path)  # first column = original row index, as cic_20.csv
    return df


def test_cpr_writer_writes_only_cpr(tmp_path):
    csv = tmp_path / "cic_20.csv"
    _small_log(str(csv))
    out = tmp_path / "inputs"
    r = subprocess.run([sys.executable, os.path.join(PIK, "pikachu_cpr.py"), "--csv", str(csv), "--out_dir", str(out),
                        "--trainwin", "2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / "cic_20_cpr.csv").exists() and not (out / "cic_20_red.csv").exists()
    summary = json.load(open(out / "reduction_summary.json"))
    assert "cpr" in summary and "red" not in summary
    cpr = pd.read_csv(out / "cic_20_cpr.csv", index_col=0)
    assert list(cpr.columns) == ["timestamp", "src_computer", "dst_computer", "label", "snapshot"]
    assert len(cpr) < 48 and cpr.index.is_monotonic_increasing
    # at least the first flow of every pair survives, so the original-graph features cover every CPR pair
    assert cpr.groupby(["src_computer", "dst_computer"]).ngroups == 3


# ----------------------------------------------------------------------------- requirement 5: inherited view
def _log_for_views():
    # log order = original row. rows 0-1 training. pair A (0): rows 0, 2 kept, 3 removed, 4 removed;
    # pair B (1): row 1 training kept, row 5 removed (live edge in training -> unresolved);
    # pair C (2): row 6 kept, row 7 removed.
    pairs = np.array([0, 1, 0, 0, 0, 1, 2, 2])
    orig = np.arange(2, 8)
    scored = np.array([True, False, False, False, True, False])
    score = np.array([0.9, 0.0, 0.0, 0.0, 0.2, 0.0])
    label = np.array([1, 1, 0, 1, 0, 0])
    return pairs, orig, scored, score, label


def test_inherited_view_rules():
    pairs, orig, scored, score, label = _log_for_views()
    pred = scored & (score >= 0.5)
    m, arr = inherited_view(pairs, orig, scored, score, label, pred)
    np.testing.assert_allclose(arr["score_inh"][[0, 1, 2]], 0.9)      # own score, then inherited twice
    np.testing.assert_allclose(arr["score_inh"][[4, 5]], 0.2)
    assert arr["score_inh"][3] == pytest.approx(0.2 - 1.0)             # unresolved: below every resolved score
    assert list(arr["pred_inh"]) == [True, True, True, False, False, False]
    assert list(arr["resolved"]) == [True, True, True, False, True, True]
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2)
    assert (m["n_scored"], m["n_removed"], m["n_inherited"], m["n_unresolved"]) == (2, 4, 3, 1)


def test_inherited_view_copies_verdicts_instead_of_rethresholding():
    # The cutoff sits exactly on the score shared by a block of attack flows (PIKACHU's cutoff rule does this on
    # CIC-IDS). In float64 the block is flagged; its float32 rounding falls below the cutoff. The inherited view
    # must keep the float64 verdicts (own and inherited) whatever the dtype of the scores it is handed.
    cutoff = float(np.float32(0.99994632)) + 1e-9            # one float64 step above a float32 value, as seed 10
    pairs = np.array([0, 0, 0, 1, 1])                       # rows 0,1,2 pair A; rows 3,4 pair B
    orig = np.arange(5)
    scored = np.array([True, False, True, True, False])
    score64 = np.array([cutoff, 0.0, cutoff, 0.1, 0.0])
    pred = scored & (score64 >= cutoff)                      # float64 verdicts: rows 0 and 2 flagged
    label = np.array([1, 1, 1, 0, 0])
    score32 = score64.astype(np.float32)
    assert float(score32[0]) < cutoff                         # the rounding really does cross the cutoff
    m, arr = inherited_view(pairs, orig, scored, score32, label, pred)
    assert list(arr["pred_inh"]) == [True, True, True, False, False]
    assert (m["tp"], m["fn"], m["fp"]) == (3, 0, 0) and m["tpr"] == 1.0


def test_inherited_equals_orig_without_removals():
    rng = np.random.default_rng(0)
    n = 40
    pairs = rng.integers(0, 5, size=n)
    orig = np.arange(10, n)
    scored = np.ones(len(orig), dtype=bool)
    score = rng.random(len(orig))
    label = rng.integers(0, 2, size=len(orig))
    edge_scores = pd.DataFrame({"score": score, "label": label, "time": np.arange(len(orig))})
    base_test = pd.DataFrame({"label": label}, index=orig)
    mo, ao = orig_view(edge_scores, orig, base_test, 0.5)
    assert ao["score"].dtype == np.float64                     # stored at full precision
    m, arr = inherited_view(pairs, orig, scored, score, label, ao["pred"])
    for k in ("auc", "ap", "tp", "fp", "fn", "tn", "tpr", "fpr", "f1"):
        assert m[k] == pytest.approx(mo[k])
    np.testing.assert_allclose(arr["score_inh"], ao["score"])
    assert m["n_inherited"] == 0 and m["n_unresolved"] == 0 and arr["resolved"].all()
    # and the stored view of such a run is the orig view itself, whatever the recomputation gave
    m2 = inherited_or_orig(mo, dict(m, auc=0.0, tp=0))
    assert m2 == dict(mo, n_inherited=0, n_unresolved=0)
    m_cpr = dict(m, n_removed=3)
    assert inherited_or_orig(mo, m_cpr) is m_cpr             # a run with removals keeps its own view


def test_pair_ids_follow_file_order(tmp_path):
    csv = tmp_path / "cic_20.csv"
    df = _small_log(str(csv), n_pairs=2, reps=2, snaps=2)
    ids = pair_ids(str(csv))
    assert len(ids) == len(df)
    key = df["src_computer"] + "|" + df["dst_computer"]
    assert (pd.factorize(key)[0] == ids).all()


# ----------------------------------------------------------------------------- requirement 6: rescore
def _fake_run(run_dir, orig, scored, score, label, cutoff=0.5, status="ok", with_inherited=False):
    os.makedirs(run_dir, exist_ok=True)
    rec = {"config": "c", "seed": 0, "graph": "cpr", "feature": None, "status": status, "cutoff": cutoff,
           "metrics": {"orig": {"auc": 0.5}, "reduced": {"auc": 0.5}}}
    if with_inherited:
        rec["metrics"]["inherited"] = {"auc": -1}
    json.dump(rec, open(os.path.join(run_dir, "run.json"), "w"))
    np.savez_compressed(os.path.join(run_dir, "scores.npz"), orig_index=orig.astype(np.int32),
                        label=label.astype(np.uint8), score=score.astype(np.float32), scored=scored,
                        pred=(scored & (score >= cutoff)))


def test_rescore_adds_view_and_is_idempotent(tmp_path):
    csv = tmp_path / "cic_20.csv"
    rows = [(i, f"10.0.0.{p}", "10.0.1.1", 0, i // 2) for i, p in enumerate([0, 1, 0, 0, 0, 1, 2, 2])]
    pd.DataFrame(rows, columns=["timestamp", "src_computer", "dst_computer", "label", "snapshot"]).to_csv(csv)
    _, orig, scored, score, label = _log_for_views()
    runs = tmp_path / "runs"
    _fake_run(str(runs / "c" / "seed00"), orig, scored, score, label)
    _fake_run(str(runs / "c" / "seed01"), orig, scored, score, label, with_inherited=True)
    _fake_run(str(runs / "c" / "seed02"), orig, scored, score, label, status="failed")
    _fake_run(str(runs / "b" / "seed00"), orig, np.ones_like(scored), score, label)   # nothing removed
    cmd = [sys.executable, os.path.join(PIK, "pikachu_rescore.py"), "--runs", str(runs), "--csv", str(csv)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "rescored 2, skipped 2, failed 0" in r.stdout
    rb = json.load(open(runs / "b" / "seed00" / "run.json"))
    assert rb["metrics"]["inherited"] == {"auc": 0.5, "n_inherited": 0, "n_unresolved": 0}   # = orig + counters
    rec = json.load(open(runs / "c" / "seed00" / "run.json"))
    assert rec["metrics"]["inherited"]["n_inherited"] == 3 and rec["metrics"]["inherited"]["n_unresolved"] == 1
    assert rec["metrics"]["orig"] == {"auc": 0.5} and rec["status"] == "ok"
    z = np.load(runs / "c" / "seed00" / "scores.npz")
    assert set(z.files) >= {"orig_index", "label", "score", "scored", "pred", "score_inh", "pred_inh", "resolved"}
    np.testing.assert_allclose(z["score"], score.astype(np.float32))   # detection outputs untouched
    assert json.load(open(runs / "c" / "seed01" / "run.json"))["metrics"]["inherited"] == {"auc": -1}
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    assert "rescored 0, skipped 4, failed 0" in r2.stdout
    # --force recomputes, --shard I/N splits the sorted run directories (b/seed00, c/seed00, c/seed01, c/seed02)
    r3 = subprocess.run(cmd + ["--force", "--shard", "1/2"], capture_output=True, text=True)
    assert r3.returncode == 0 and "rescored 1, skipped 1, failed 0" in r3.stdout, r3.stdout + r3.stderr
    assert "[done] c/seed00" in r3.stdout and "c/seed01" not in r3.stdout.split("[done]")[0]
    assert "rescored" in json.load(open(runs / "c" / "seed00" / "run.json"))


# ----------------------------------------------------------------------------- requirement 7: summary
def test_summary_reports_three_views(tmp_path):
    runs = tmp_path / "runs"
    for cfg, seeds in (("base", 3), ("cpr_base", 3), ("cpr_red", 3)):
        for s in range(seeds):
            d = runs / cfg / f"seed{s:02d}"
            os.makedirs(d)
            rec = {"config": cfg, "seed": s, "graph": "cpr" if cfg.startswith("cpr") else "base", "status": "ok",
                   "feature": "red_base.pkl" if cfg == "cpr_red" else None, "dim": 3, "cutoff": 0.5, "maxrss_mb": 1,
                   "stages": {"total_s": 1.0},
                   "metrics": {"orig": {"auc": 0.3 + 0.01 * s, "ap": 0.2, "f1": 0.1, "tp": 1, "fp": 1, "fn": 1, "tn": 1,
                                        "precision": .5, "tpr": .5, "fpr": .5, "n_removed": 4, "n_scored": 2},
                               "reduced": {"auc": 0.8, "ap": 0.2, "f1": 0.1, "tp": 1, "fp": 1, "fn": 1, "tn": 1,
                                           "precision": .5, "tpr": .5, "fpr": .5},
                               "inherited": {"auc": 0.7 + 0.01 * s, "ap": 0.2, "f1": 0.1, "tp": 1, "fp": 1, "fn": 1,
                                             "tn": 1, "precision": .5, "tpr": .5, "fpr": .5, "n_removed": 4,
                                             "n_scored": 2, "n_inherited": 3, "n_unresolved": 1}}}
            json.dump(rec, open(d / "run.json", "w"))
    out = tmp_path / "summary"
    r = subprocess.run([sys.executable, os.path.join(PIK, "pikachu_summary.py"), "--runs", str(runs), "--out", str(out),
                        "--view", "inherited"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    cfg = pd.read_csv(out / "configs.csv").set_index("config")
    assert {"auc_orig_mean", "auc_reduced_mean", "auc_inherited_mean", "n_inherited_mean", "n_unresolved_mean"} <= set(cfg.columns)
    assert cfg.loc["cpr_red", "auc_inherited_mean"] == pytest.approx(0.71)
    sig = pd.read_csv(out / "significance.csv")
    assert set(sig["reference"]) <= {"base", "cpr_base", "cpr_tdf_post_b100_d100", "cpr_tdf_pre_b100_d100"}
    assert (sig["metric"].str.endswith("_inherited")).all()
    src = open(os.path.join(PIK, "pikachu_summary.py")).read()
    assert '"red"' not in src.split("REFERENCES = ")[1].split("\n")[0]


# ----------------------------------------------------------------------------- requirements 3, 4: launchers
@pytest.fixture
def harness(tmp_path):
    """A scratch PIK_ROOT with a stub pikachu_run.py (records its arguments, writes an ok run.json) and the real grid."""
    root = tmp_path / "root"
    for d in ("inputs", "features", "embeddings", "runs"):
        os.makedirs(root / d)
    env_bin = root / "env" / "bin"
    os.makedirs(env_bin)
    # the launcher's $PY: the real interpreter for pikachu_grid.py/run_done, a stub for pikachu_run.py
    py = env_bin / "python"
    py.write_text(textwrap.dedent(f"""\
        #!/bin/bash
        if [[ "$1" == *pikachu_run.py ]]; then
            shift
            exec {sys.executable} "{tmp_path}/stub_run.py" "$@"
        fi
        if [[ "$1" == -c && "$2" == *tensorflow* ]]; then exit 0; fi   # check_env's import probe
        exec {sys.executable} "$@"
        """))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "stub_run.py").write_text(textwrap.dedent("""\
        import json, os, sys
        args = sys.argv[1:]
        run = args[args.index("--run_dir") + 1]
        os.makedirs(run, exist_ok=True)
        feat = args[args.index("--feature") + 1] if "--feature" in args else None
        cfg = args[args.index("--config") + 1]
        seed = int(args[args.index("--seed") + 1])
        rc = 3 if os.environ.get("STUB_FAIL_SEED") == str(seed) else 0
        json.dump({"config": cfg, "seed": seed, "feature": feat, "status": "ok" if rc == 0 else "failed",
                   "argv": args}, open(os.path.join(run, "run.json"), "w"))
        with open(os.environ["STUB_LOG"], "a") as f:
            f.write(f"{cfg} {seed} {feat}\\n")
        sys.exit(rc)
        """))
    env = dict(os.environ, PIK_ROOT=str(root), PIK_DIR=PIK, PIK_JOBS=os.path.join(PIK, "jobs"), PY=str(py),
               STUB_LOG=str(tmp_path / "stub.log"), MIN_FREE_GB="0")
    return root, env, tmp_path / "stub.log"


def _detect(env, task, **extra):
    e = dict(env, SLURM_ARRAY_TASK_ID=str(task), **{k: str(v) for k, v in extra.items()})
    return subprocess.run(["bash", os.path.join(PIK, "jobs", "03_detect.sh")], env=e, capture_output=True, text=True)


def test_task_mapping_and_packing(harness):
    root, env, log = harness
    r = subprocess.run(["bash", "-c", 'source "$PIK_JOBS/common.sh" && echo $N_TASKS $TASKS_PER_CONFIG && '
                        'grid_index 0 0 && grid_index 0 9 && grid_index 1 0 && grid_index 224 9 && grid_index 7 3'],
                       env=env, capture_output=True, text=True)
    out = r.stdout.split()[-7:]
    assert out == ["225", "5", "0", "9", "10", "2249", "73"], r.stdout + r.stderr
    r = subprocess.run(["bash", "-c", 'source "$PIK_JOBS/common.sh"'], env=dict(env, N_SEEDS="7"), capture_output=True, text=True)
    assert r.returncode != 0 and "not a multiple" in r.stdout + r.stderr


def test_detect_runs_pack_skips_and_reruns_stale(harness):
    root, env, log = harness
    env = dict(env, SEEDS_PER_TASK="2", N_SEEDS="4")   # 2 seeds per task, 2 tasks per config, for a short test
    (root / "features" / "red_base.pkl").write_bytes(b"x")
    # task 2 -> config 1 (base_red), seeds 0-1
    r = _detect(env, 2)
    assert r.returncode == 0, r.stdout + r.stderr
    assert log.read_text().splitlines() == ["base_red 0 red_base.pkl", "base_red 1 red_base.pkl"]
    assert "[run] task=2 k=0" in r.stdout and "[done] base_red seed1 exit=0" in r.stdout
    # second time: both skipped
    r = _detect(env, 2)
    assert r.returncode == 0 and r.stdout.count("[skip]") == 2 and len(log.read_text().splitlines()) == 2
    # a stale run (ok, but recorded with another feature file) is rerun in place
    rj = root / "runs" / "base_red" / "seed01" / "run.json"
    rec = json.load(open(rj))
    rec["feature"] = "red_cpr.pkl"
    json.dump(rec, open(rj, "w"))
    r = _detect(env, 2)
    assert r.returncode == 0 and r.stdout.count("[skip]") == 1
    assert log.read_text().splitlines()[-1] == "base_red 1 red_base.pkl"
    assert json.load(open(rj))["feature"] == "red_base.pkl"


def test_detect_fails_without_feature_file_and_on_failed_seed(harness):
    root, env, log = harness
    env = dict(env, SEEDS_PER_TASK="2", N_SEEDS="4")
    r = _detect(env, 2)                       # base_red without red_base.pkl
    assert r.returncode != 0 and "feature file" in r.stdout and "missing" in r.stdout
    assert not log.exists()
    r = _detect(env, 0, STUB_FAIL_SEED="1")   # base, seeds 0-1, seed 1 fails
    assert r.returncode != 0 and "failed_seeds=1" in r.stdout
    assert log.read_text().splitlines() == ["base 0 None", "base 1 None"]
    r = _detect(env, 0)                       # resubmission: seed 0 skipped, seed 1 rerun
    assert r.returncode == 0 and r.stdout.count("[skip]") == 1 and log.read_text().splitlines()[-1] == "base 1 None"



def test_detect_passes_the_test_feature_of_the_split_config(harness):
    root, env, log = harness
    env = dict(env, SEEDS_PER_TASK="2", N_SEEDS="4")   # 2 tasks per config: config 44 -> tasks 88, 89
    (root / "features" / "tdf_b100_base.pkl").write_bytes(b"x")
    r = _detect(env, 88)                      # the test-period file is missing
    assert r.returncode != 0 and "tdf_b100_base_test.pkl missing" in r.stdout
    assert not log.exists()
    (root / "features" / "tdf_b100_base_test.pkl").write_bytes(b"x")
    r = _detect(env, 88)
    assert r.returncode == 0, r.stdout + r.stderr
    assert log.read_text().splitlines() == ["tdf_split_b100_d100 0 tdf_b100_base.pkl", "tdf_split_b100_d100 1 tdf_b100_base.pkl"]
    argv = json.load(open(root / "runs" / "tdf_split_b100_d100" / "seed00" / "run.json"))["argv"]
    assert argv[argv.index("--feature_test") + 1] == "tdf_b100_base_test.pkl"
    assert argv[argv.index("--feature") + 1] == "tdf_b100_base.pkl" and argv[argv.index("--dim") + 1] == "100"
    # a config without a second file passes no --feature_test
    (root / "features" / "red_base.pkl").write_bytes(b"x")
    r = _detect(env, 2)
    assert r.returncode == 0
    assert "--feature_test" not in json.load(open(root / "runs" / "base_red" / "seed00" / "run.json"))["argv"]
