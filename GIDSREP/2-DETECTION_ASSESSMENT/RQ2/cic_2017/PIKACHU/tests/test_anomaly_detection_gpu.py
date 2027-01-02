"""
Equivalence tests of anomaly_detection_gpu.AnomalyDetectionGPU (PIKACHU_DEVICE=cpu) against the authors'
anomaly_detection.AnomalyDetection on synthetic snapshot graphs, plus tests of pikachu_compare.py.

Run from the PIKACHU directory with the Python 3.8 PiKachu environment (requirements_pikachu.txt plus
torch, see requirements_pikachu_gpu.txt; the CPU wheel of torch 2.4.1 is enough):

    python -m pytest tests/test_anomaly_detection_gpu.py -q -p no:cacheprovider
"""
import json
import os
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PIK = os.path.dirname(HERE)
sys.path.insert(0, PIK)
os.environ.setdefault("PIKACHU_DEVICE", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch  # noqa: E402

from anomaly_detection import AnomalyDetection, _onehot_log_loss  # noqa: E402
from anomaly_detection_gpu import AnomalyDetectionGPU, chunked_propagate  # noqa: E402
from utils import GraphUtils  # noqa: E402


# ----------------------------------------------------------------------------- synthetic data
def make_dataset(seed, n_nodes=24, n_snap=6, edges_per_snap=70, dim=6, kde_dim=3, with_kde=True,
                 self_loops=True):
    rng = np.random.RandomState(seed)
    ips = ["10.0.0.%d" % i for i in range(n_nodes)]
    node_map = {ip: i for i, ip in enumerate(ips)}
    rows = []
    for s in range(n_snap):
        for _ in range(edges_per_snap):
            u = rng.randint(n_nodes)
            v = rng.randint(n_nodes) if (not self_loops or rng.rand() > 0.05) else u
            label = int(s >= 3 and rng.rand() < 0.3)
            rows.append((ips[u], ips[v], label, s))
        # parallel edges: repeat the first two flows of the snapshot
        rows.append(rows[-edges_per_snap])
        rows.append(rows[-edges_per_snap])
    df = pd.DataFrame(rows, columns=["src_computer", "dst_computer", "label", "snapshot"])
    gu = GraphUtils(node_map)
    graphs = [gu.create_graph(df[df.snapshot == s]) for s in sorted(df.snapshot.unique())]
    node_list = [str(v) for v in node_map.values()]
    emb = rng.randn(n_snap, n_nodes, dim).astype(np.float32)      # frozen embeddings are float32
    kde = None
    if with_kde:
        kde = {}
        for (a, b) in set(zip(df.src_computer, df.dst_computer)):
            if rng.rand() < 0.6:                                  # some pairs have no feature vector
                kde[(a, b)] = rng.rand(kde_dim).astype(np.float32)
    return node_map, node_list, graphs, emb, kde


def make_args(dim, trainwin=3, iters=4, support=5):
    return SimpleNamespace(dataset="synth", input=None, dimensions=dim, walklen=5, numwalk=1, epoch=1,
                           iter=iters, alpha=0.01, support=support, trainwin=trainwin, train=True,
                           device="cpu", kde_file=None)


def run_detector(cls, workdir, seed, data, args):
    node_map, node_list, graphs, emb, kde = data
    os.makedirs(os.path.join(workdir, "results"), exist_ok=True)
    os.makedirs(os.path.join(workdir, "weights"), exist_ok=True)
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        random.seed(seed)
        np.random.seed(seed)
        ad = cls(args, node_list, node_map, emb, idx=0, kde_dict=kde)
        edge_scores, metrics = ad.anomaly_detection(graphs, param_file="weights/param_synth")
        import pickle
        wfile = [f for f in os.listdir("weights") if f.startswith("param")][0]
        with open(os.path.join("weights", wfile), "rb") as f:
            w = pickle.load(f)["w"]
    finally:
        os.chdir(cwd)
    return edge_scores, metrics, w, ad


# ----------------------------------------------------------------------------- requirement 2
@pytest.mark.parametrize("with_kde", [False, True])
def test_train_rows_identical_and_labels_integer(tmp_path, with_kde):
    data = make_dataset(1, with_kde=with_kde)
    node_map, node_list, graphs, emb, kde = data
    args = make_args(emb.shape[2])
    random.seed(7)
    cpu = AnomalyDetection(args, node_list, node_map, emb, idx=0, kde_dict=kde)
    xa, ya = cpu.get_train_edges(graphs[:3], args.support)
    state_a = random.getstate()
    random.seed(7)
    gpu = AnomalyDetectionGPU(args, node_list, node_map, emb, idx=0, kde_dict=kde)
    xb, yb = gpu.get_train_edges(graphs[:3], args.support)
    state_b = random.getstate()
    assert state_a == state_b, "the subclass consumed the random stream differently"
    assert xa.dtype == xb.dtype and xa.shape == xb.shape
    assert np.array_equal(xa, xb)
    assert yb.dtype == np.int64 and yb.ndim == 1
    assert np.array_equal(ya.argmax(axis=1), yb)
    assert cpu.idx == gpu.idx == 3


# ----------------------------------------------------------------------------- requirement 3
@pytest.mark.parametrize("chunk", [1, 3, 7, 1000])
def test_chunked_propagate_matches_numpy(chunk):
    rng = np.random.RandomState(3)
    rows, feats, nodes = 23, 5, 11
    X = rng.randn(rows, feats).astype(np.float32)
    y = rng.randint(nodes, size=rows)
    Y = np.zeros((rows, nodes))
    Y[np.arange(rows), y] = 1
    w = rng.randn(nodes, feats) * 0.1
    ad = AnomalyDetection(make_args(feats), [str(i) for i in range(nodes)], {}, None, idx=0)
    grads, cost = ad.propagate(w, X, Y)
    dw, cost_t = chunked_propagate(torch.as_tensor(w), torch.as_tensor(X), torch.as_tensor(y),
                                   torch.device("cpu"), chunk)
    assert np.allclose(dw.numpy(), grads["dw"], rtol=0, atol=1e-12)
    assert abs(float(cost_t) - float(cost)) < 1e-12
    # the printed cost is sklearn's log_loss as _onehot_log_loss computes it
    from scipy.special import softmax
    assert abs(float(cost_t) - _onehot_log_loss(Y, softmax(X @ w.T, axis=1))) < 1e-12


# ----------------------------------------------------------------------------- requirements 1, 4, 6
@pytest.mark.parametrize("with_kde", [False, True])
def test_end_to_end_equivalence(tmp_path, with_kde):
    data = make_dataset(11, with_kde=with_kde)
    args_a = make_args(data[3].shape[2])
    args_b = make_args(data[3].shape[2])
    es_a, m_a, w_a, _ = run_detector(AnomalyDetection, str(tmp_path / "cpu"), 5, data, args_a)
    es_b, m_b, w_b, ad_b = run_detector(AnomalyDetectionGPU, str(tmp_path / "gpu"), 5, data, args_b)
    # weights: same pickle format, float64, equal up to summation order
    assert w_b.dtype == np.float64 and w_a.shape == w_b.shape
    assert np.allclose(w_a, w_b, rtol=0, atol=1e-10)
    # one row per MultiGraph edge, same order, same bookkeeping columns
    n_test_edges = sum(G.number_of_edges() for G in data[2][args_a.trainwin:])
    assert len(es_a) == len(es_b) == n_test_edges
    for col in ("src", "dest", "snapshot", "time", "label"):
        assert np.array_equal(es_a[col].values, es_b[col].values), col
    assert np.allclose(es_a["score"].values, es_b["score"].values, rtol=0, atol=1e-10)
    # metrics dict: same keys, counts equal, floats equal to rounding
    assert set(m_a) == set(m_b)
    for k, v in m_a.items():
        if k in ("train_time_sec", "test_time_sec"):
            continue
        if isinstance(v, int):
            assert m_b[k] == v, k
        else:
            assert abs(m_b[k] - v) < 1e-9, k
    assert ad_b.train_seconds is not None and ad_b.score_seconds is not None


def test_scoring_handles_isolated_nodes_and_missing_features(tmp_path):
    """A test snapshot with a node that only has a self loop, a node of degree 1 and no feature entry for
    most pairs; the GPU scores must still equal the CPU scores."""
    data = make_dataset(21, n_nodes=10, edges_per_snap=12, with_kde=True)
    node_map, node_list, graphs, emb, kde = data
    kde = {k: v for i, (k, v) in enumerate(sorted(kde.items())) if i % 3 == 0}  # keep a third of the pairs
    G = graphs[-1]
    G.add_edge(9, 9, time=10 ** 6, anom=False, snapshot=5, weight=1)        # self loop only
    G.add_edge(8, 0, time=10 ** 6 + 1, anom=True, snapshot=5, weight=1)     # degree one
    data = (node_map, node_list, graphs, emb, kde)
    es_a, _, _, _ = run_detector(AnomalyDetection, str(tmp_path / "cpu"), 2, data, make_args(emb.shape[2]))
    es_b, _, _, _ = run_detector(AnomalyDetectionGPU, str(tmp_path / "gpu"), 2, data, make_args(emb.shape[2]))
    assert len(es_a) == len(es_b)
    assert np.allclose(es_a["score"].values, es_b["score"].values, rtol=0, atol=1e-10)


def test_chunk_size_does_not_change_scores(tmp_path, monkeypatch):
    data = make_dataset(31, with_kde=True)
    args = make_args(data[3].shape[2])
    monkeypatch.setenv("PIKACHU_GPU_CHUNK", "4096")
    es_big, _, w_big, _ = run_detector(AnomalyDetectionGPU, str(tmp_path / "big"), 9, data, args)
    monkeypatch.setenv("PIKACHU_GPU_CHUNK", "5")
    es_small, _, w_small, _ = run_detector(AnomalyDetectionGPU, str(tmp_path / "small"), 9, data, make_args(data[3].shape[2]))
    assert np.allclose(w_big, w_small, rtol=0, atol=1e-12)
    assert np.allclose(es_big["score"].values, es_small["score"].values, rtol=0, atol=1e-12)


def test_cuda_requested_but_unavailable_fails(monkeypatch):
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    monkeypatch.setenv("PIKACHU_DEVICE", "cuda")
    data = make_dataset(1, with_kde=False)
    with pytest.raises(RuntimeError):
        AnomalyDetectionGPU(make_args(data[3].shape[2]), data[1], data[0], data[3], idx=0)


# ----------------------------------------------------------------------------- requirement 5 (static)
def test_pikachu_run_defaults_to_cpu_backend():
    src = open(os.path.join(PIK, "pikachu_run.py")).read()
    assert 'os.environ.get("PIKACHU_BACKEND", "cpu")' in src
    assert "AnomalyDetectionGPU" in src and "from anomaly_detection import AnomalyDetection" in src


# ----------------------------------------------------------------------------- requirement 9
def _fake_run(path, score, pred, config="c", seed=0, auc=0.9, tp=3):
    os.makedirs(path, exist_ok=True)
    n = len(score)
    rec = {"config": config, "seed": seed, "graph": "base", "feature": None, "mode": None, "dim": 0,
           "status": "ok", "cutoff": 0.5, "stages": {"total_s": 1.0, "weights_train_s": 0.5, "scoring_s": 0.4},
           "maxrss_mb": 1.0,
           "metrics": {"pikachu_reported": {"auc": auc, "ap": 0.8, "tp": tp, "fp": 1, "tn": 2, "fn": 1},
                       "reduced": {"auc": auc, "ap": 0.8, "tp": tp, "fp": 1, "tn": 2, "fn": 1, "n_flows": n},
                       "orig": {"auc": auc, "ap": 0.8, "tp": tp, "fp": 1, "tn": 2, "fn": 1, "n_flows": n}}}
    with open(os.path.join(path, "run.json"), "w") as f:
        json.dump(rec, f)
    np.savez_compressed(os.path.join(path, "scores.npz"), orig_index=np.arange(n, dtype=np.int32),
                        label=np.array([0, 1, 1, 0, 1, 0, 0][:n], dtype=np.uint8),
                        score=np.asarray(score, dtype=np.float32), scored=np.ones(n, dtype=bool),
                        pred=np.asarray(pred, dtype=bool))


def _compare(cpu, gpu, *extra):
    cmd = [sys.executable, os.path.join(PIK, "pikachu_compare.py"), "--cpu", cpu, "--gpu", gpu] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True)


def test_compare_identical_runs_exit_0(tmp_path):
    s = [0.1, 0.9, 0.8, 0.2, 0.7, 0.3, 0.4]
    p = [v >= 0.5 for v in s]
    _fake_run(str(tmp_path / "a"), s, p)
    _fake_run(str(tmp_path / "b"), s, p)
    r = _compare(str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "c.json"))
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.load(open(tmp_path / "c.json"))
    assert out["ok"] and out["score"]["max_abs_diff"] == 0 and out["pred"]["flips"] == 0


def test_compare_score_and_pred_differences_exit_1(tmp_path):
    s = [0.1, 0.9, 0.8, 0.2, 0.7, 0.3, 0.4]
    p = [v >= 0.5 for v in s]
    _fake_run(str(tmp_path / "a"), s, p)
    s2 = list(s)
    s2[2] = 0.8 + 1e-3
    _fake_run(str(tmp_path / "b"), s2, p)
    r = _compare(str(tmp_path / "a"), str(tmp_path / "b"))
    assert r.returncode == 1 and "score diff" in r.stdout
    p2 = list(p)
    p2[0] = True
    _fake_run(str(tmp_path / "c"), s, p2)
    r = _compare(str(tmp_path / "a"), str(tmp_path / "c"), "--max_flips", "0")
    assert r.returncode == 1 and "flips" in r.stdout
    _fake_run(str(tmp_path / "d"), s, p, auc=0.9 + 1e-4)
    r = _compare(str(tmp_path / "a"), str(tmp_path / "d"))
    assert r.returncode == 1 and "auc differs" in r.stdout


def test_compare_not_comparable_exit_2(tmp_path):
    s = [0.1, 0.9, 0.8]
    _fake_run(str(tmp_path / "a"), s, [False, True, True])
    _fake_run(str(tmp_path / "b"), s, [False, True, True], config="other")
    r = _compare(str(tmp_path / "a"), str(tmp_path / "b"))
    assert r.returncode == 2 and "NOT COMPARABLE" in r.stdout


# ----------------------------------------------------------------------------- scoring feature of the split config
def _run_with_test_dict(cls, workdir, seed, data, kde_test):
    node_map, node_list, graphs, emb, kde = data
    os.makedirs(os.path.join(workdir, "results"), exist_ok=True)
    os.makedirs(os.path.join(workdir, "weights"), exist_ok=True)
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        random.seed(seed)
        np.random.seed(seed)
        ad = cls(make_args(emb.shape[2]), node_list, node_map, emb, idx=0, kde_dict=kde, kde_dict_test=kde_test)
        random.seed(seed)
        train_x, _ = ad.get_train_edges(graphs[:ad.args.trainwin], ad.args.support)
        random.seed(seed)
        np.random.seed(seed)
        edge_scores, _ = ad.anomaly_detection(graphs, param_file="weights/param_synth")
    finally:
        os.chdir(cwd)
    return train_x, edge_scores


@pytest.mark.parametrize("cls", [AnomalyDetection, AnomalyDetectionGPU])
def test_test_dict_used_for_scoring_only(tmp_path, cls):
    """kde_dict_test: the training rows still read kde_dict (identical rows), the scored flows read the
    test dict (scores change when it differs, and equal the kde_dict run when it is the same dict)."""
    data = make_dataset(41, with_kde=True)
    node_map, node_list, graphs, emb, kde = data
    rng = np.random.RandomState(7)
    other = {k: rng.rand(len(v)).astype(np.float32) * 5 for k, v in kde.items()}
    x_plain, es_plain = _run_with_test_dict(cls, str(tmp_path / "plain"), 3, data, None)
    x_same, es_same = _run_with_test_dict(cls, str(tmp_path / "same"), 3, data, dict(kde))
    x_other, es_other = _run_with_test_dict(cls, str(tmp_path / "other"), 3, data, other)
    assert np.array_equal(x_plain, x_same) and np.array_equal(x_plain, x_other)
    assert np.allclose(es_plain["score"].values, es_same["score"].values, rtol=0, atol=1e-12)
    assert not np.allclose(es_plain["score"].values, es_other["score"].values, rtol=0, atol=1e-6)


def test_test_dict_cpu_gpu_agree_and_validation(tmp_path):
    data = make_dataset(43, with_kde=True)
    node_map, node_list, graphs, emb, kde = data
    rng = np.random.RandomState(9)
    other = {k: rng.rand(len(v)).astype(np.float32) for k, v in list(kde.items())[::2]}   # half the pairs
    _, es_a = _run_with_test_dict(AnomalyDetection, str(tmp_path / "cpu"), 5, data, other)
    _, es_b = _run_with_test_dict(AnomalyDetectionGPU, str(tmp_path / "gpu"), 5, data, other)
    assert np.allclose(es_a["score"].values, es_b["score"].values, rtol=0, atol=1e-10)
    with pytest.raises(ValueError):            # a test dict without a training dict
        AnomalyDetection(make_args(emb.shape[2]), node_list, node_map, emb, idx=0, kde_dict=None, kde_dict_test=other)
    bad = {k: np.zeros(len(v) + 1, dtype=np.float32) for k, v in kde.items()}
    with pytest.raises(ValueError):            # dimensions must agree
        AnomalyDetection(make_args(emb.shape[2]), node_list, node_map, emb, idx=0, kde_dict=kde, kde_dict_test=bad)
