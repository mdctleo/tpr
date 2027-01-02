"""
anomaly_detection_gpu.py
========================
PyTorch backend for the edge-probability stage of PIKACHU (anomaly_detection.py). The authors' module
is imported, not modified: `AnomalyDetectionGPU` subclasses `AnomalyDetection` and overrides the three
methods that dominate a detect run, keeping their formulas and their floating-point types:

  get_train_edges     the authors' loop verbatim, with the same random.choices calls in the same order,
                      but the label is stored as the integer target node instead of a dense one-hot row
                      (the one-hot matrix over 19,129 nodes was the memory peak of a CPU run).
  gradient_descent    the authors' propagate() on the device, in float64 as NumPy computes it, in row
                      chunks: logits, softmax, the printed cost (clip to [eps, 1-eps], renormalise, mean of
                      -log p[y], as _onehot_log_loss) and the gradient (1/m) (p - Y)^T X with the authors'
                      m = number of features, written as p^T X minus the rows of X summed per label.
                      Their softmax is scipy.special.softmax without an axis, i.e. normalised over the whole
                      (rows x nodes) matrix; reproduced with a global log-sum-exp over the chunks.
  anomaly_detection   the authors' method with the multiprocessing scoring pool replaced by scoring on the
                      device: per test snapshot, the neighbour average of every node (embedding dtype,
                      float32, summed neighbour by neighbour in G.neighbors order exactly as the Python
                      sum does), the per-pair feature vector concatenated per directed edge as in
                      calculate_edge_probability, then one chunked softmax over all nodes and the gather of
                      P[v] and P[u]; score = ((1 - Pv) + (1 - Pu)) / 2.

Numerics: everything the CPU does in float64 (logits, softmax, cost, gradient, weights) is float64 here,
and everything it does in float32 (neighbour averages, feature concatenation) is float32 here, in the same
order of operations. TF32 is disabled, so matmuls are true float32/float64. Differences to the CPU path
are limited to the summation order inside matmuls (about 1e-16 relative).

Device: PIKACHU_DEVICE (default cuda; the run fails if CUDA is unavailable, cpu is for tests).
Row chunk for the dense (rows x nodes) matrices: PIKACHU_GPU_CHUNK (default 8192).
"""
import os
import pickle
import random
from timeit import default_timer as timer

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from anomaly_detection import AnomalyDetection, _lookup_kde

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEFAULT_CHUNK = 8192


def select_device():
    name = os.environ.get("PIKACHU_DEVICE", "cuda")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("PIKACHU_DEVICE=%s but torch.cuda.is_available() is False" % name)
    return torch.device(name)


def device_info(device):
    info = {"torch_version": torch.__version__, "device": str(device), "dtype": "float64"}
    if device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(device)
        info["gpu_max_alloc_mb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
    else:
        info["device_name"] = "cpu"
    return info


def chunk_size():
    return max(1, int(os.environ.get("PIKACHU_GPU_CHUNK", DEFAULT_CHUNK)))


# ----------------------------------------------------------------------------- training

def chunked_propagate(w, X, y, device, chunk):
    """propagate() of anomaly_detection.py for integer labels y, computed in row chunks.

    w: (nodes, features) float64 tensor on device. X: (rows, features) tensor on device, converted to
    float64 before the matmul as np.dot does. y: (rows,) int64 tensor. Returns (dw, cost) where
    p = softmax over all entries of X w^T (scipy default axis=None), dw = (1/m) (p - Y)^T X with
    m = X.shape[1] (the authors' normalisation) and cost = mean over rows of -log of the clipped, row-
    renormalised probability of the label (sklearn log_loss as _onehot_log_loss).
    """
    n_rows, m = X.shape
    eps = torch.finfo(torch.float64).eps
    dw = torch.zeros_like(w)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    # The authors call scipy.special.softmax(np.dot(X, w.T)) without an axis, so in training the
    # probabilities are normalised over the WHOLE (rows x nodes) matrix, not per row. Pass 1 finds the
    # global log-sum-exp of the logits, pass 2 forms p = exp(z - lse) chunk by chunk.
    lse = None
    for i in range(0, n_rows, chunk):
        z = X[i:i + chunk].to(torch.float64) @ w.T
        part = torch.logsumexp(z.reshape(-1), dim=0)
        lse = part if lse is None else torch.logaddexp(lse, part)
    for i in range(0, n_rows, chunk):
        Xc = X[i:i + chunk].to(torch.float64)
        yc = y[i:i + chunk]
        p = torch.exp(Xc @ w.T - lse)
        # cost (printed only; the gradient below does not use it)
        pc = torch.clamp(p, eps, 1 - eps)
        pc = pc / pc.sum(dim=1, keepdim=True)
        loss_sum += -torch.log(pc.gather(1, yc[:, None]).squeeze(1)).sum()
        # gradient: p^T X minus, for every label k, the sum of the rows of X whose label is k
        dw += p.T @ Xc
        dw.index_add_(0, yc, -Xc)
    dw = dw * (1.0 / m)
    cost = loss_sum / n_rows
    return dw, cost


class AnomalyDetectionGPU(AnomalyDetection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.device = select_device()
        self.chunk = chunk_size()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        print("PIKACHU GPU backend: device %s, chunk %d" % (self.device, self.chunk))

    # ------------------------------------------------------------------ training rows
    def get_train_edges(self, train_graphs, s=10):
        """anomaly_detection.py get_train_edges with integer labels. The loop, the random.choices calls
        and aggregate_neighbors_object are the authors'; only `y` changes from a one-hot row to `v`."""
        data_x = []
        data_y = []
        for G in tqdm(train_graphs):
            print("G: ", len(G.nodes()), len(G.edges()))
            for u in G.nodes():
                N = [n for n in G.neighbors(u)]
                for v in N:
                    if len(N) > 1:
                        n_minus_v = [n for n in N if n != v]
                        support_set = random.choices(n_minus_v, k=s)
                    else:
                        support_set = random.choices(N, k=s)
                    H = self.aggregate_neighbors_object(u, support_set)
                    if self.kde_dict is not None:
                        kde_vec = _lookup_kde(u, v, self.kde_dict,
                                              self.reverse_node_map, self.kde_zero)
                        H = np.concatenate([H, kde_vec])
                    data_x.append(H)
                    data_y.append(v)
            self.idx += 1

        return np.array(data_x), np.array(data_y, dtype=np.int64)

    # ------------------------------------------------------------------ weights
    def gradient_descent(self, w, X, Y, iterations, learning_rate):
        """anomaly_detection.py gradient_descent on the device. Y holds integer labels (get_train_edges
        above). Returns ({"w": ndarray float64}, costs) like the parent."""
        w_t = torch.as_tensor(np.asarray(w, dtype=np.float64)).to(self.device)
        X_t = torch.as_tensor(np.asarray(X)).to(self.device)        # embedding dtype (float32), as NumPy holds it
        y_t = torch.as_tensor(np.asarray(Y, dtype=np.int64)).to(self.device)
        costs = []
        for i in range(iterations):
            dw, cost = chunked_propagate(w_t, X_t, y_t, self.device, self.chunk)
            w_t = w_t - learning_rate * dw
            cost = float(cost.item())
            costs.append(cost)
            print("Cost after iteration %i/%i:      %f" % (i, iterations, cost))
        params = {"w": w_t.cpu().numpy()}
        return params, costs

    # ------------------------------------------------------------------ scoring
    def _neighbor_means(self, G, node_emb, node_pos):
        """H[u] = 1/(1+|N(u)|) * (C_u + sum of C_n over n in G.neighbors(u)) for every node of G, in the
        embedding dtype, with the neighbours added one by one in G.neighbors order (the Python sum of
        aggregate_neighbors). Returns (nodes list, H tensor (len(nodes), dim), row index per node)."""
        nodes = list(G.nodes())
        nbrs = [list(G.neighbors(u)) for u in nodes]
        emb = torch.as_tensor(np.asarray(node_emb)).to(self.device)
        dtype = emb.dtype
        rows_of = torch.as_tensor([node_pos[str(u)] for u in nodes], dtype=torch.int64, device=self.device)
        degs = np.fromiter((len(n) for n in nbrs), dtype=np.int64, count=len(nbrs))
        max_deg = int(degs.max()) if len(degs) else 0
        acc = torch.zeros((len(nodes), emb.shape[1]), dtype=dtype, device=self.device)
        order = np.argsort(-degs, kind="stable")        # rows with the largest degree first
        for k in range(max_deg):
            n_active = int((degs > k).sum())
            active = order[:n_active]                   # these rows have a k-th neighbour
            kth = [node_pos[str(nbrs[r][k])] for r in active]
            idx = torch.as_tensor(active, dtype=torch.int64, device=self.device)
            src = torch.as_tensor(kth, dtype=torch.int64, device=self.device)
            acc.index_add_(0, idx, emb[src])
        inv = torch.as_tensor([1 / (1 + d) for d in degs.tolist()], dtype=torch.float64,
                              device=self.device).to(dtype)
        H = (emb[rows_of] + acc) * inv[:, None]
        pos_in_H = {u: i for i, u in enumerate(nodes)}
        return nodes, H, pos_in_H

    def _score_graph(self, w_t, node_emb, node_pos, G):
        """calculate_edge_probability for one snapshot on the device. Returns the authors' rows
        [u, v, score, snapshot, time, anom], one per edge of the MultiGraph."""
        us, vs, snaps, times, anoms = [], [], [], [], []
        for u, v, data in G.edges(data=True):
            us.append(u)
            vs.append(v)
            snaps.append(data["snapshot"])
            times.append(data["time"])
            anoms.append(data["anom"])
        n_edges = len(us)
        if n_edges == 0:
            return []
        nodes, H, pos_in_H = self._neighbor_means(G, node_emb, node_pos)
        hu = torch.as_tensor([pos_in_H[u] for u in us], dtype=torch.int64, device=self.device)
        hv = torch.as_tensor([pos_in_H[v] for v in vs], dtype=torch.int64, device=self.device)
        Hu = H[hu]
        Hv = H[hv]
        if self.kde_dict_score is not None:
            ku = np.stack([_lookup_kde(u, v, self.kde_dict_score, self.reverse_node_map, self.kde_zero)
                           for u, v in zip(us, vs)])
            kv = np.stack([_lookup_kde(v, u, self.kde_dict_score, self.reverse_node_map, self.kde_zero)
                           for u, v in zip(us, vs)])
            ku_t = torch.as_tensor(ku).to(self.device)
            kv_t = torch.as_tensor(kv).to(self.device)
            cat_dtype = torch.promote_types(Hu.dtype, ku_t.dtype)   # np.concatenate's result type
            Hu = torch.cat([Hu.to(cat_dtype), ku_t.to(cat_dtype)], dim=1)
            Hv = torch.cat([Hv.to(cat_dtype), kv_t.to(cat_dtype)], dim=1)
        tu = torch.as_tensor([node_pos[str(v)] for v in vs], dtype=torch.int64, device=self.device)  # Pv[0, v]
        tv = torch.as_tensor([node_pos[str(u)] for u in us], dtype=torch.int64, device=self.device)  # Pu[0, u]
        score = torch.empty(n_edges, dtype=torch.float64, device=self.device)
        for i in range(0, n_edges, self.chunk):
            Pv = torch.softmax(Hu[i:i + self.chunk].to(torch.float64) @ w_t.T, dim=1)
            pv = Pv.gather(1, tu[i:i + self.chunk, None]).squeeze(1)
            del Pv
            Pu = torch.softmax(Hv[i:i + self.chunk].to(torch.float64) @ w_t.T, dim=1)
            pu = Pu.gather(1, tv[i:i + self.chunk, None]).squeeze(1)
            del Pu
            score[i:i + self.chunk] = ((1 - pv) + (1 - pu)) / 2
        score = score.cpu().numpy()
        return [[us[i], vs[i], float(score[i]), snaps[i], times[i], anoms[i]] for i in range(n_edges)]

    def anomaly_detection(self, graphs, param_file):
        """anomaly_detection.py anomaly_detection with device scoring in place of the worker pool."""
        print("\n\nEstimating Edge Probability Distribution....")
        learning_rates = [self.args.alpha]
        support_sets = [self.args.support]
        for s in support_sets:
            train_x, train_y = self.get_train_edges(graphs[:self.args.trainwin], self.args.support)
            for lr in learning_rates:
                f = open('./results/results.txt', 'a')
                f.write("lr: " + str(lr) + '\n')
                f.write("s: " + str(s) + '\n')
                f.close()
                self.args.alpha = lr
                self.args.support = s
                prob_param_file = param_file + '_' + str(self.args.alpha) + '_' + str(self.args.support) + '.pickle'
                print("++++++++++ Parameters +++++++ ")
                print("Learning Rate: ", lr)
                print("# of Support Set: ", s)
                print("Param File: ", prob_param_file)
                if self.args.train:
                    w = self.initialize_parameters(self.args.dimensions + self.kde_dim, len(self.node_list))

                    print("\n\nGenerating Training Edges....")
                    self.idx = 0

                    print("\n\nStarting Gradient Descent....")
                    tr_time = timer()
                    parameters, costs = self.gradient_descent(w, train_x, train_y, self.args.iter, self.args.alpha)
                    train_time = timer() - tr_time
                    self.train_seconds = train_time
                    w = parameters["w"]

                    with open(prob_param_file, 'wb') as f:
                        pickle.dump(parameters, f, protocol=pickle.HIGHEST_PROTOCOL)

                with open(prob_param_file, 'rb') as f:
                    param = pickle.load(f)
                w = param['w']
                print("\nScoring device: ", self.device)

                node_pos = {name: i for i, name in enumerate(self.node_list)}
                w_t = torch.as_tensor(np.asarray(w, dtype=np.float64)).to(self.device)
                test_graphs = graphs[self.args.trainwin:]
                te_time = timer()
                train_time = 0

                print("\nScoring %d snapshots on %s..." % (len(test_graphs), self.device))
                all_graph_edges = []
                for idx, G in enumerate(tqdm(test_graphs)):
                    node_emb = self.node_embeddings[self.args.trainwin + idx]
                    all_graph_edges.append(self._score_graph(w_t, node_emb, node_pos, G))

                print("\nEdge Probability Estimation Completed...   [%s Sec.]" % (timer() - te_time))
                test_time = timer() - te_time
                self.score_seconds = test_time
                edge_scores = [edges for g_edges in all_graph_edges for edges in g_edges]
                edge_scores = pd.DataFrame(edge_scores, columns=['src', 'dest', 'score', 'snapshot', 'time', 'label'])
                result_file = self.args.dataset + '_d' + str(self.args.dimensions) + 'all_users.csv'
                edge_scores_df, metrics_dict = self.calculate_performance_metrics(edge_scores, result_file, train_time, test_time)

        return edge_scores_df, metrics_dict
