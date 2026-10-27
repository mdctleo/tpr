#!/usr/bin/env python3
"""
Generate KDE visualizations for the HyperVision dataset.

For each of the 43 attacks, finds the 10 edges with the most timestamps and
generates an overlay plot showing:
  1. Actual histogram of timestamp diffs (bar graph)
  2. Pre-computed KDE vector from kde_computation (smooth curve)

Outputs: one figure per attack saved in hypervision_dataset_analysis/
"""

import os
import re
import glob
import sys
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

# ─── Configuration ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(
    BASE_DIR,
    "artifacts_hypervision_reduced",
    "feat_inference",
    "HYPERVISION_PER_ATTACK",
    "feat_inference",
    "e2d33c4b87bb124e3fdbc299ce1f45d0436f81ea43bef0e55dc83230f2334886",
    "edge_embeds",
)
KDE_VECTORS_PATH = os.path.join(
    BASE_DIR, "kde_vectors_diff", "HYPERVISION_PER_ATTACK_kde_vectors.pt"
)
OUTPUT_DIR = os.path.join(BASE_DIR, "hypervision_dataset_analysis")

# HyperVision dataset dimensions
NUM_NODE_TYPES = 1
NUM_EDGE_TYPES = 9
KDE_DIM = 20  # number of evaluation points in the KDE vectors
TOP_N_EDGES = 10  # how many edges per attack


# ─── Helper Functions ───────────────────────────────────────────────
def extract_edge_type_from_msg(
    msg: torch.Tensor, node_type_dim: int = 1, edge_type_dim: int = 9
) -> np.ndarray:
    """Extract edge type indices from one-hot encoded msg tensor.
    
    Layout: [node_type_src | emb_src | edge_type | emb_dst | node_type_dst]
    """
    msg_dim = msg.shape[1]
    emb_dim = (msg_dim - 2 * node_type_dim - edge_type_dim) // 2
    start = node_type_dim + emb_dim
    end = start + edge_type_dim
    return msg[:, start:end].argmax(dim=1).cpu().numpy().astype(np.int64)


def load_attack_file(filepath):
    """Load a .TemporalData.simple file and extract per-edge timestamp groups.
    
    Returns dict: (src, dst, edge_type) -> sorted numpy array of timestamps
    """
    data = torch.load(filepath, map_location="cpu", weights_only=False)
    src = data.src.cpu().numpy().astype(np.int64)
    dst = data.dst.cpu().numpy().astype(np.int64)
    t = data.t.cpu().numpy().astype(np.float64)
    edge_types = extract_edge_type_from_msg(data.msg, NUM_NODE_TYPES, NUM_EDGE_TYPES)

    # Group timestamps by (src, dst, edge_type)
    edge_timestamps = defaultdict(list)
    for i in range(len(src)):
        key = (int(src[i]), int(dst[i]), int(edge_types[i]))
        edge_timestamps[key].append(t[i])

    # Sort timestamps within each edge
    for key in edge_timestamps:
        edge_timestamps[key] = np.sort(np.array(edge_timestamps[key]))

    return edge_timestamps


def compute_timestamp_diffs(timestamps):
    """Compute absolute consecutive differences of sorted timestamps."""
    sorted_ts = np.sort(timestamps)
    diffs = np.abs(np.diff(sorted_ts))
    return diffs


def extract_attack_name(filepath):
    """Extract attack name like 'graph_10_crossfiremd' from the filepath."""
    fname = os.path.basename(filepath)
    match = re.match(r"(graph_\d+_\w+)__", fname)
    if match:
        return match.group(1)
    # Fallback: use filename without extension parts
    return fname.split("__")[0]


def plot_edge_kde(
    ax,
    diffs,
    kde_vector,
    edge_key,
    rank,
    num_timestamps,
):
    """Plot histogram of actual diffs overlaid with KDE curve on a single axes."""
    src, dst, et = edge_key

    # Convert diffs from nanoseconds to seconds for readability
    diffs_sec = diffs / 1e9

    if len(diffs_sec) == 0:
        ax.text(0.5, 0.5, "No diffs\n(single timestamp)",
                transform=ax.transAxes, ha="center", va="center")
        ax.set_title(f"#{rank}: ({src},{dst},et={et}) | n={num_timestamps}", fontsize=8)
        return

    # ── Bar graph: histogram of actual timestamp diffs ──
    n_bins = min(30, max(5, len(diffs_sec) // 3))
    counts, bin_edges, patches = ax.hist(
        diffs_sec,
        bins=n_bins,
        density=True,
        alpha=0.6,
        color="steelblue",
        edgecolor="white",
        linewidth=0.5,
        label="Actual diffs (hist)",
    )

    # ── Smooth curve: KDE vector from kde_computation ──
    if kde_vector is not None:
        kde_vals = kde_vector.numpy().astype(np.float64)

        # The KDE was computed on scaled data with per-edge linspace(min, max, 20).
        # We approximate the x-axis using the actual diff range.
        x_min, x_max = diffs_sec.min(), diffs_sec.max()
        if x_max - x_min < 1e-15:
            x_max = x_min + 1e-10
        x_eval = np.linspace(x_min, x_max, KDE_DIM)

        # The KDE vector is L1-normalized (sums to 1). Scale to match histogram density.
        # density = kde_vals / (integral over x). Approximate integral:
        dx = (x_max - x_min) / (KDE_DIM - 1) if KDE_DIM > 1 else 1.0
        integral = np.sum(kde_vals) * dx
        if integral > 1e-15:
            kde_density = kde_vals / integral
        else:
            kde_density = kde_vals

        # Smooth interpolation for plotting
        from scipy.interpolate import make_interp_spline

        try:
            if len(x_eval) >= 4:
                x_smooth = np.linspace(x_min, x_max, 200)
                spline = make_interp_spline(x_eval, kde_density, k=3)
                y_smooth = spline(x_smooth)
                y_smooth = np.maximum(y_smooth, 0)  # no negative densities
                ax.plot(
                    x_smooth,
                    y_smooth,
                    color="crimson",
                    linewidth=1.5,
                    label="KDE vector (smooth)",
                )
            else:
                ax.plot(
                    x_eval,
                    kde_density,
                    color="crimson",
                    linewidth=1.5,
                    marker="o",
                    markersize=3,
                    label="KDE vector",
                )
        except Exception:
            ax.plot(
                x_eval,
                kde_density,
                color="crimson",
                linewidth=1.5,
                marker="o",
                markersize=3,
                label="KDE vector",
            )

        ax.legend(fontsize=6, loc="upper right")
    else:
        ax.legend(["Actual diffs (hist)"], fontsize=6, loc="upper right")
        ax.text(
            0.98,
            0.7,
            "No KDE vector",
            transform=ax.transAxes,
            ha="right",
            fontsize=6,
            color="gray",
            fontstyle="italic",
        )

    ax.set_title(
        f"#{rank}: ({src},{dst},et={et}) | ts={num_timestamps}, diffs={len(diffs_sec)}",
        fontsize=7,
    )
    ax.set_xlabel("Timestamp diff (s)", fontsize=6)
    ax.set_ylabel("Density", fontsize=6)
    ax.tick_params(axis="both", labelsize=5)


# ─── Main ───────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load pre-computed KDE vectors
    print("Loading KDE vectors...")
    kv_data = torch.load(KDE_VECTORS_PATH, map_location="cpu", weights_only=False)
    edge_vectors = kv_data["edge_vectors"]  # dict: (src,dst,et) -> Tensor(20,)
    print(f"  Loaded {len(edge_vectors)} edge KDE vectors")

    # Find all test attack files
    test_dir = os.path.join(ARTIFACTS_DIR, "test")
    test_files = sorted(glob.glob(os.path.join(test_dir, "*.simple")))
    print(f"  Found {len(test_files)} attack test files")

    if not test_files:
        print("ERROR: No test files found. Check ARTIFACTS_DIR path.")
        sys.exit(1)

    # Also load train+val files to include benign edges in KDE lookup
    # (KDE vectors were computed from train+val data)
    train_files = sorted(glob.glob(os.path.join(ARTIFACTS_DIR, "train", "*.simple")))
    val_files = sorted(glob.glob(os.path.join(ARTIFACTS_DIR, "val", "*.simple")))
    print(f"  Train files: {len(train_files)}, Val files: {len(val_files)}")

    # Process each attack
    for file_idx, test_file in enumerate(test_files):
        attack_name = extract_attack_name(test_file)
        print(f"\n[{file_idx+1}/{len(test_files)}] Processing {attack_name}...")

        # Load per-edge timestamps for this attack
        edge_timestamps = load_attack_file(test_file)
        print(f"  Found {len(edge_timestamps)} unique edges")

        if not edge_timestamps:
            print("  WARNING: No edges found, skipping.")
            continue

        # Sort edges by timestamp count (descending) and take top N
        edges_sorted = sorted(
            edge_timestamps.items(), key=lambda x: len(x[1]), reverse=True
        )
        top_edges = edges_sorted[:TOP_N_EDGES]

        print(
            f"  Top {len(top_edges)} edges by timestamp count: "
            f"{[len(v) for _, v in top_edges]}"
        )

        # Create figure with subplots
        n_plots = len(top_edges)
        n_cols = 2
        n_rows = (n_plots + n_cols - 1) // n_cols
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(14, 3.5 * n_rows), squeeze=False
        )
        fig.suptitle(
            f"KDE Visualization: {attack_name}\n"
            f"Top {n_plots} edges by timestamp count "
            f"(total unique edges: {len(edge_timestamps)})",
            fontsize=11,
            fontweight="bold",
        )

        for rank, (edge_key, timestamps) in enumerate(top_edges, 1):
            row = (rank - 1) // n_cols
            col = (rank - 1) % n_cols
            ax = axes[row, col]

            # Compute actual timestamp diffs
            diffs = compute_timestamp_diffs(timestamps)

            # Look up the pre-computed KDE vector
            kde_vector = edge_vectors.get(edge_key, None)

            plot_edge_kde(
                ax=ax,
                diffs=diffs,
                kde_vector=kde_vector,
                edge_key=edge_key,
                rank=rank,
                num_timestamps=len(timestamps),
            )

        # Hide unused subplots
        for idx in range(n_plots, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].set_visible(False)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        output_path = os.path.join(OUTPUT_DIR, f"{attack_name}_kde.png")
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {output_path}")

    print(f"\n{'='*60}")
    print(f"Done! Figures saved in: {OUTPUT_DIR}")
    print(f"Total attacks processed: {len(test_files)}")


if __name__ == "__main__":
    main()
