"""
pikachu_scoring.py
==================
Metrics for the PIKACHU grid, without TensorFlow (imported by pikachu_run.py and by the tests).

Unit of evaluation: one FLOW (one row of the CSV), as PIKACHU scores it: every flow is a parallel edge
of its snapshot's MultiGraph and is scored and labelled on its own (anomaly_detection.py).

Three views:
  reduced    the flows the run actually scored (for the reduced graphs, the surviving flows only)
  orig       every flow of the ORIGINAL test period, EULER's *_orig protocol. A flow that the reduction
             removed is counted as not flagged (pred = False); for AUC and AP it is ranked below every
             scored flow (its score is set to min(score) - 1), so it can only hurt the detector.
  inherited  every flow of the original test period. A removed flow inherits the score and verdict of
             the latest scored flow of the same directed (src, dst) pair at or before it in log order,
             which for CPR is the live edge the flow was merged into. A removed flow with no such flow
             (its live edge is in the training period, which is never scored) stays unresolved and is
             treated as in the orig view, and n_unresolved counts them.
For the base graph the three views are identical.

The cutoff is the one PIKACHU itself selects in calculate_performance_metrics (the threshold that
balances TPR and FPR on the test scores, see PIKACHU_CHANGES.md). Threshold-free AUC and AP are the
primary metrics; the threshold metrics use the same cutoff in both views.
"""
import numpy as np
import pandas as pd


def binary_metrics(label, score, pred):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(label).astype(np.int64)
    s = np.asarray(score, dtype=np.float64)
    p = np.asarray(pred).astype(bool)
    tp = int(np.sum(p & (y == 1)))
    fp = int(np.sum(p & (y == 0)))
    fn = int(np.sum(~p & (y == 1)))
    tn = int(np.sum(~p & (y == 0)))
    has_both = (y.min() == 0) and (y.max() == 1)
    return {
        "auc": float(roc_auc_score(y, s)) if has_both else float("nan"),
        "ap": float(average_precision_score(y, s)) if has_both else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "tpr": tp / (tp + fn) if (tp + fn) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        "accuracy": (tp + tn) / max(len(y), 1),
        "n_flows": int(len(y)), "n_attack": int(y.sum()),
    }


def reduced_view(edge_scores, cutoff):
    """Metrics over the flows the run scored. edge_scores: DataFrame with score, label."""
    pred = edge_scores["score"].values >= cutoff
    return binary_metrics(edge_scores["label"].values, edge_scores["score"].values, pred)


def orig_view(edge_scores, graph_orig_index, base_test, cutoff):
    """Metrics over ALL original test flows.

    edge_scores      DataFrame from anomaly_detection (columns score, label, time); `time` is the
                     positional row of the graph's CSV (create_graph stores the DataFrame index).
    graph_orig_index array: original row index of each positional row of the graph's CSV
                     (the first column of the reduced CSVs; 0..n-1 for the base CSV).
    base_test        DataFrame of the original test rows: index = original row index, column label.
    Returns (metrics dict, per-flow arrays for storage).
    """
    pos = edge_scores["time"].astype(np.int64).values
    orig = np.asarray(graph_orig_index)[pos]
    if len(np.unique(orig)) != len(orig):
        raise ValueError("a flow appears twice in the scored graph; cannot map scores to original rows")
    scored = pd.Series(edge_scores["score"].values.astype(np.float64), index=orig)
    full = scored.reindex(base_test.index)
    removed = full.isna().values
    fill = (np.nanmin(full.values) - 1.0) if (~removed).any() else 0.0
    score_full = np.where(removed, fill, full.values)
    pred_full = (~removed) & (score_full >= cutoff)
    label = base_test["label"].values.astype(np.int64)
    m = binary_metrics(label, score_full, pred_full)
    m["n_scored"] = int((~removed).sum())
    m["n_removed"] = int(removed.sum())
    arrays = {
        "orig_index": base_test.index.values.astype(np.int32),  # row of the original CSV (< 2^31)
        "label": label.astype(np.uint8),
        "score": score_full.astype(np.float32),
        "scored": (~removed),
        "pred": pred_full,
    }
    if "snapshot" in base_test.columns:
        arrays["snapshot"] = base_test["snapshot"].values.astype(np.uint16)
    return m, arrays


def inherited_view(pair_id_full, orig_index, scored, score, label, cutoff):
    """Metrics over ALL original test flows with removed flows inheriting from their live edge.

    pair_id_full  int array over EVERY row of the original log in log order (row i = original index i):
                  the directed (src, dst) pair of each flow.
    orig_index    original row index of each test flow (the orig view's array).
    scored        bool per test flow: scored by the run (True) or removed by the reduction (False).
    score         float per test flow. Only the scored entries are read.
    label         int per test flow.
    cutoff        the run's threshold.
    Returns (metrics dict, arrays dict with score_inh, pred_inh, resolved).
    """
    pair_id_full = np.asarray(pair_id_full)
    orig_index = np.asarray(orig_index, dtype=np.int64)
    scored = np.asarray(scored, dtype=bool)
    n_full = len(pair_id_full)
    if orig_index.min() < 0 or orig_index.max() >= n_full:
        raise ValueError("orig_index outside the original log")
    live = np.full(n_full, np.nan)
    live[orig_index[scored]] = np.asarray(score, dtype=np.float64)[scored]
    # forward fill within each pair over the whole log, in log order
    filled = pd.Series(live).groupby(pair_id_full, sort=False).ffill().values
    inh = filled[orig_index]
    resolved = ~np.isnan(inh)
    fill = (np.nanmin(inh) - 1.0) if resolved.any() else 0.0
    score_inh = np.where(resolved, inh, fill)
    pred_inh = resolved & (score_inh >= cutoff)
    y = np.asarray(label).astype(np.int64)
    m = binary_metrics(y, score_inh, pred_inh)
    m["n_scored"] = int(scored.sum())
    m["n_removed"] = int((~scored).sum())
    m["n_inherited"] = int((resolved & ~scored).sum())
    m["n_unresolved"] = int((~resolved).sum())
    arrays = {"score_inh": score_inh.astype(np.float32), "pred_inh": pred_inh, "resolved": resolved}
    return m, arrays


def pair_ids(csv):
    """Directed (src, dst) pair id of every row of an original flow log, in file order."""
    df = pd.read_csv(csv, usecols=["src_computer", "dst_computer"], dtype=str)
    key = df["src_computer"].values.astype(object) + "\x00" + df["dst_computer"].values.astype(object)
    return pd.factorize(key)[0]
