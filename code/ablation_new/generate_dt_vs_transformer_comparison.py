"""
Generate DT Baseline vs Transformer (Exp 8) comparison summary.
Reads JSON results from both models across temporal-split and user-split
evaluations, and produces a side-by-side comparison table.
"""

import json
import os
import glob
from datetime import datetime

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

METRIC_LABELS = [
    ("Accuracy",  "accuracy"),
    ("Precision", "precision"),
    ("Recall",    "recall"),
    ("F1-Score",  "f1_score"),
]


def find_latest(pattern):
    """Find the latest file matching the given glob pattern in RESULTS_DIR."""
    matches = sorted(glob.glob(os.path.join(RESULTS_DIR, pattern)))
    if not matches:
        return None
    return matches[-1]


def load_json(path):
    """Load and return JSON data from a file."""
    if path is None:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_agg(data, horizon_key):
    """Extract aggregated metrics for a given horizon key (H1 or H3)."""
    if data is None:
        return {}
    h = data.get(horizon_key, {})
    return h.get("aggregated", {})


def fmt_metric(agg, key):
    """Format a metric as 'mean +/- std%' or 'N/A'."""
    mean_key = f"{key}_mean" if f"{key}_mean" in agg else key
    std_key = f"{key}_std"

    mean_val = agg.get(mean_key)
    std_val = agg.get(std_key)

    if mean_val is None:
        return "N/A"
    if std_val is not None:
        return f"{mean_val:.2f} +/- {std_val:.2f}%"
    return f"{mean_val:.2f}%"


def build_comparison_table(
    transformer_temporal, transformer_usersplit,
    dt_temporal, dt_usersplit,
):
    """Build the full comparison table string."""
    lines = []
    w = 120

    lines.append("=" * w)
    lines.append("Exp 8 (Full + Momentum): Transformer vs Decision Tree Baseline")
    lines.append("Dataset: discrete_bert_v2_IAR.json  |  Seeds: [2, 42, 123]")
    lines.append("=" * w)

    for split_label, transformer_data, dt_data in [
        ("Temporal Split (80% days train / 20% days test)", transformer_temporal, dt_temporal),
        ("User Split (80% users train / 20% unseen users test)", transformer_usersplit, dt_usersplit),
    ]:
        lines.append("")
        lines.append("-" * w)
        lines.append(f"  {split_label}")
        lines.append("-" * w)

        for h_label, h_key in [("H=1 day", "H1"), ("H=3 days", "H3")]:
            trans_agg = extract_agg(transformer_data, h_key)
            dt_agg = extract_agg(dt_data, h_key)

            lines.append("")
            lines.append(f"  [{h_label}]")
            header = f"    {'Metric':<12} | {'Transformer':^24} | {'Decision Tree':^24} | {'Delta (T-DT)':^14}"
            lines.append(header)
            lines.append("    " + "-" * (len(header) - 4))

            for label, key in METRIC_LABELS:
                t_str = fmt_metric(trans_agg, key)
                d_str = fmt_metric(dt_agg, key)

                t_mean = trans_agg.get(f"{key}_mean", trans_agg.get(key))
                d_mean = dt_agg.get(f"{key}_mean", dt_agg.get(key))

                if t_mean is not None and d_mean is not None:
                    delta = t_mean - d_mean
                    delta_str = f"{'+' if delta >= 0 else ''}{delta:.2f}%"
                else:
                    delta_str = "N/A"

                lines.append(f"    {label:<12} | {t_str:^24} | {d_str:^24} | {delta_str:^14}")

    lines.append("")
    lines.append("=" * w)
    lines.append("")
    lines.append("Summary: Transformer advantage over Decision Tree")
    lines.append("-" * w)

    summary_rows = []
    for split_label_short, transformer_data, dt_data in [
        ("Temporal", transformer_temporal, dt_temporal),
        ("User-Split", transformer_usersplit, dt_usersplit),
    ]:
        for h_label, h_key in [("H=1", "H1"), ("H=3", "H3")]:
            trans_agg = extract_agg(transformer_data, h_key)
            dt_agg = extract_agg(dt_data, h_key)

            t_acc = trans_agg.get("accuracy_mean", trans_agg.get("accuracy"))
            d_acc = dt_agg.get("accuracy_mean", dt_agg.get("accuracy"))
            t_f1 = trans_agg.get("f1_score_mean", trans_agg.get("f1_score"))
            d_f1 = dt_agg.get("f1_score_mean", dt_agg.get("f1_score"))

            acc_delta = f"{'+' if (t_acc - d_acc) >= 0 else ''}{t_acc - d_acc:.2f}%" if t_acc and d_acc else "N/A"
            f1_delta = f"{'+' if (t_f1 - d_f1) >= 0 else ''}{t_f1 - d_f1:.2f}%" if t_f1 and d_f1 else "N/A"

            summary_rows.append((
                f"{split_label_short} / {h_label}",
                f"{t_acc:.2f}%" if t_acc else "N/A",
                f"{d_acc:.2f}%" if d_acc else "N/A",
                acc_delta,
                f"{t_f1:.2f}%" if t_f1 else "N/A",
                f"{d_f1:.2f}%" if d_f1 else "N/A",
                f1_delta,
            ))

    header = (f"  {'Setting':<22} | {'T-Acc':^8} | {'DT-Acc':^8} | {'Acc-Gap':^10} | "
              f"{'T-F1':^8} | {'DT-F1':^8} | {'F1-Gap':^10}")
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for row in summary_rows:
        lines.append(f"  {row[0]:<22} | {row[1]:^8} | {row[2]:^8} | {row[3]:^10} | "
                     f"{row[4]:^8} | {row[5]:^8} | {row[6]:^10}")

    lines.append("=" * w)
    return "\n".join(lines)


def main():
    print("Loading result files ...")

    # Find latest result files
    trans_temporal_path = find_latest("exp8_horizon_comparison_*.json")
    trans_usersplit_path = find_latest("exp8_horizon_usersplit_*.json")
    dt_temporal_path = find_latest("dt_baseline_horizon_2*.json")
    dt_usersplit_path = find_latest("dt_baseline_horizon_usersplit_*.json")

    print(f"  Transformer temporal:  {trans_temporal_path}")
    print(f"  Transformer usersplit: {trans_usersplit_path}")
    print(f"  DT temporal:           {dt_temporal_path}")
    print(f"  DT usersplit:          {dt_usersplit_path}")

    transformer_temporal = load_json(trans_temporal_path)
    transformer_usersplit = load_json(trans_usersplit_path)
    dt_temporal = load_json(dt_temporal_path)
    dt_usersplit = load_json(dt_usersplit_path)

    table = build_comparison_table(
        transformer_temporal, transformer_usersplit,
        dt_temporal, dt_usersplit,
    )
    print("\n")
    print(table)

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    txt_path = os.path.join(RESULTS_DIR, f"dt_vs_transformer_comparison_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(f"\n[Saved] {txt_path}")

    json_path = os.path.join(RESULTS_DIR, f"dt_vs_transformer_comparison_{timestamp}.json")
    payload = {
        "description": "DT Baseline vs Transformer (Exp 8) comparison",
        "transformer_temporal": trans_temporal_path,
        "transformer_usersplit": trans_usersplit_path,
        "dt_temporal": dt_temporal_path,
        "dt_usersplit": dt_usersplit_path,
        "timestamp": timestamp,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {json_path}")


if __name__ == "__main__":
    main()
