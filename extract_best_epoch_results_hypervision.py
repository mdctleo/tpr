#!/usr/bin/env python3
"""
Extract best epoch and last epoch evaluation results from PIDSMaker HyperVision wandb runs.

Best epoch selection criteria (in priority order):
1. Highest number of attacks detected (attacks with TP > 0)
2. Highest number of total unique malicious nodes detected (total TP count) across attacks
3. Random tiebreaker (pick first from tied set)

For the best epoch AND last epoch of each run, outputs per-attack:
  TP, FP, FN, TN, precision, recall, fscore
Plus a summary of which attacks were detected.

Generates a single CSV combining best epoch and last epoch rows for all configs.
"""

import re
import csv
import os
from collections import defaultdict

# ============================================================
# Configuration: 6 HyperVision runs
# ============================================================
WANDB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wandb")

RUNS = [
    # (run_dir, config_name, last_epoch_override)
    # latest run (kairos_hypervision_red) has only epoch 0 — treat as both best and last
    ("run-20260413_142758-np1o7oak", "kairos_hypervision_red", 0),
    ("run-20260413_065929-n3yjt9gj", "orthrus_hypervision_red", None),
    ("run-20260412_231442-pvez5osq", "kairos_hypervision_kde_diff", None),
    ("run-20260412_202235-hl50yb9w", "orthrus_hypervision_kde_diff", None),
    ("run-20260411_213542-e7ltg0vn", "kairos_hypervision", None),
    ("run-20260411_024019-h39libcq", "orthrus_hypervision", None),
]

ATTACKS = [
    "graph_2_crossfiresm",
    "graph_3_sshpwdla",
    "graph_4_ackport",
    "graph_5_charrdos",
    "graph_6_sqlscan",
    "graph_7_ssh_lrscan",
    "graph_8_icmpsdos",
    "graph_9_crossfirela",
    "graph_10_crossfiremd",
    "graph_11_lrtcpdos02",
    "graph_12_lrtcpdos05",
    "graph_13_lrtcpdos10",
    "graph_14_sshpwdmd",
    "graph_15_sshpwdsm",
    "graph_16_telnetpwdla",
    "graph_17_telnetpwdmd",
    "graph_18_telnetpwdsm",
    "graph_19_ipidaddr",
    "graph_20_ipidport",
    "graph_21_cldaprdos",
    "graph_22_dnsrdos",
    "graph_23_memcachedrdos",
    "graph_24_ntprdos",
    "graph_25_riprdos",
    "graph_26_ssdprdos",
    "graph_27_dnsscan",
    "graph_28_httpscan",
    "graph_29_httpsscan",
    "graph_30_icmpscan",
    "graph_31_ntpscan",
    "graph_32_sshscan",
    "graph_33_dns_lrscan",
    "graph_34_http_lrscan",
    "graph_35_icmp_lrscan",
    "graph_36_netbios_lrscan",
    "graph_37_rdp_lrscan",
    "graph_38_smtp_lrscan",
    "graph_39_snmp_lrscan",
    "graph_40_telnet_lrscan",
    "graph_41_vlc_lrscan",
    "graph_42_rstsdos",
    "graph_43_synsdos",
    "graph_44_udpsdos",
]


def parse_log(filepath):
    """
    Parse a wandb output.log and return structured data per epoch.

    Returns:
        dict: epoch_num -> {
            'stats': { attack_name: {tp, fp, tn, fn, precision, recall, fscore, ...} },
        }
    """
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    epochs = {}

    # --- Parse per-attack stats from the Stats blocks ---
    # Pattern: [@model_epoch_X] - Stats  followed by per-attack metrics
    stats_re = re.compile(r"\[@model_epoch_(\d+)\] - Stats")
    metric_re = re.compile(
        r"- (graph_\w+)/(tp|fp|tn|fn|precision|recall|fscore|accuracy|ap|auc|adp_score|discrimination):\s+([\d.eE+-]+)"
    )

    current_epoch = None
    for line in lines:
        m = stats_re.search(line)
        if m:
            current_epoch = int(m.group(1))
            if current_epoch not in epochs:
                epochs[current_epoch] = {"stats": defaultdict(dict)}
            continue

        if current_epoch is not None:
            m2 = metric_re.search(line)
            if m2:
                attack = m2.group(1)
                metric = m2.group(2)
                value = float(m2.group(3))
                if metric in ("tp", "fp", "tn", "fn"):
                    value = int(value)
                epochs[current_epoch]["stats"][attack][metric] = value

    return dict(epochs)


def select_best_epoch(epochs_data):
    """
    Select best epoch according to the criteria:
    1. Highest number of attacks detected (attacks with TP > 0)
    2. Highest total TP count across attacks (proxy for unique malicious nodes)
    3. Random (pick first from tied set, deterministic by epoch_num)
    """
    epoch_scores = []
    for epoch_num, data in epochs_data.items():
        stats = data["stats"]

        # Criterion 1: number of attacks with TP > 0
        attacks_detected = sum(1 for a in ATTACKS if stats.get(a, {}).get("tp", 0) > 0)

        # Criterion 2: total TP count across all attacks
        total_tp = sum(stats.get(a, {}).get("tp", 0) for a in ATTACKS)

        epoch_scores.append((attacks_detected, total_tp, epoch_num))

    # Sort descending by criteria 1, 2; then by epoch_num ascending for determinism
    epoch_scores.sort(key=lambda x: (-x[0], -x[1], x[2]))

    best = epoch_scores[0]
    return best[2]  # epoch_num


def compute_summary(epochs_data, epoch_num):
    """Return (attacks_detected, total_tp, detected_attack_names) for a given epoch."""
    data = epochs_data[epoch_num]
    stats = data["stats"]
    detected = []
    total_tp = 0
    for a in ATTACKS:
        tp = stats.get(a, {}).get("tp", 0)
        total_tp += tp
        if tp > 0:
            detected.append(a)
    return len(detected), total_tp, detected


def build_rows(epochs_data, epoch_num, config_name, run_dir, epoch_label):
    """
    Build per-attack CSV rows for a given epoch.
    epoch_label is 'best' or 'last'.
    Returns (rows, summary_dict).
    """
    data = epochs_data[epoch_num]
    stats = data["stats"]
    attacks_detected, total_tp, detected_attacks = compute_summary(epochs_data, epoch_num)

    rows = []
    for attack in ATTACKS:
        s = stats.get(attack, {})
        rows.append({
            "config": config_name,
            "run_dir": run_dir,
            "epoch_type": epoch_label,
            "epoch": epoch_num,
            "attack": attack,
            "TP": s.get("tp", 0),
            "FP": s.get("fp", 0),
            "FN": s.get("fn", 0),
            "TN": s.get("tn", 0),
            "precision": s.get("precision", 0.0),
            "recall": s.get("recall", 0.0),
            "fscore": s.get("fscore", 0.0),
        })

    summary = {
        "config": config_name,
        "run_dir": run_dir,
        "epoch_type": epoch_label,
        "epoch": epoch_num,
        "attacks_detected": f"{attacks_detected}/{len(ATTACKS)}",
        "total_tp": total_tp,
        "detected_attacks": "; ".join(detected_attacks) if detected_attacks else "(none)",
    }

    return rows, summary


def main():
    all_rows = []          # detailed per-attack rows for the single CSV
    summary_rows = []      # compact summary rows

    print("=" * 80)
    print("HyperVision Best & Last Epoch Extraction")
    print("=" * 80)

    for run_dir, config_name, last_epoch_override in RUNS:
        log_path = os.path.join(WANDB_DIR, run_dir, "files", "output.log")
        if not os.path.exists(log_path):
            print(f"WARNING: {log_path} not found, skipping.")
            continue

        epochs_data = parse_log(log_path)
        if not epochs_data:
            print(f"WARNING: No evaluated epochs found in {config_name} ({run_dir}), skipping.")
            continue

        # --- Best epoch ---
        best_epoch = select_best_epoch(epochs_data)
        best_rows, best_summary = build_rows(epochs_data, best_epoch, config_name, run_dir, "best")
        all_rows.extend(best_rows)
        summary_rows.append(best_summary)

        # --- Last epoch ---
        if last_epoch_override is not None:
            last_epoch = last_epoch_override
        else:
            last_epoch = max(epochs_data.keys())

        if last_epoch not in epochs_data:
            print(f"WARNING: Last epoch {last_epoch} not found in {config_name}, using max available.")
            last_epoch = max(epochs_data.keys())

        last_rows, last_summary = build_rows(epochs_data, last_epoch, config_name, run_dir, "last")
        all_rows.extend(last_rows)
        summary_rows.append(last_summary)

        # --- Print console summary ---
        best_atk_det, best_total_tp, best_detected = compute_summary(epochs_data, best_epoch)
        last_atk_det, last_total_tp, last_detected = compute_summary(epochs_data, last_epoch)

        print(f"\n{'─' * 60}")
        print(f"Config: {config_name}  ({run_dir})")
        print(f"  Available epochs: {sorted(epochs_data.keys())}")
        print(f"  Best epoch: {best_epoch}")
        print(f"    Attacks detected: {best_atk_det}/{len(ATTACKS)}")
        print(f"    Total TP: {best_total_tp}")
        print(f"    Detected: {', '.join(best_detected) if best_detected else '(none)'}")
        print(f"  Last epoch: {last_epoch}")
        print(f"    Attacks detected: {last_atk_det}/{len(ATTACKS)}")
        print(f"    Total TP: {last_total_tp}")
        print(f"    Detected: {', '.join(last_detected) if last_detected else '(none)'}")

        # Per-epoch summary table
        print(f"  All epochs summary:")
        for ep in sorted(epochs_data.keys()):
            ep_atk_det, ep_total_tp, _ = compute_summary(epochs_data, ep)
            markers = []
            if ep == best_epoch:
                markers.append("BEST")
            if ep == last_epoch:
                markers.append("LAST")
            marker_str = f" <-- {', '.join(markers)}" if markers else ""
            print(f"    Epoch {ep:2d}: attacks_detected={ep_atk_det}, total_tp={ep_total_tp}{marker_str}")

    # ============================================================
    # Write single combined CSV (best + last, per-attack detail)
    # ============================================================
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hypervision_epoch_results.csv")
    fieldnames = [
        "config", "run_dir", "epoch_type", "epoch", "attack",
        "TP", "FP", "FN", "TN",
        "precision", "recall", "fscore",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n{'=' * 80}")
    print(f"Combined CSV written to: {csv_path}")
    print(f"Total rows: {len(all_rows)}")
    print(f"{'=' * 80}")

    # ============================================================
    # Write compact summary CSV
    # ============================================================
    summary_csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hypervision_epoch_summary.csv")
    summary_fieldnames = [
        "config", "run_dir", "epoch_type", "epoch",
        "attacks_detected", "total_tp", "detected_attacks",
    ]
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=summary_fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Summary CSV written to: {summary_csv_path}")
    print(f"Summary rows: {len(summary_rows)}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
