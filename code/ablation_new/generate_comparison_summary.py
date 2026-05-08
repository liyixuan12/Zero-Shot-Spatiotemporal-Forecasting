#!/usr/bin/env python3
"""
Generate summary_metrics txt from comparison JSON.
Output format matches ablation_paper_batch10/ablation/results/summary_metrics_*.txt:
  - One combined file with Exp/Dataset column (exp_id@dataset)
  - Interleaved rows: for each exp, one row per dataset
  - Per-dataset Feature Ablation Analysis sections
"""

import json
import os
from datetime import datetime
from typing import Optional

WIDTH = 118
EXP_DS_WIDTH = 18

# Feature comparisons for this ablation design (Exp A -> B)
COMPARISONS = [
    ("Exp 0 -> 1", 0, 1, "+ Distance", "Add distance to home"),
    ("Exp 1 -> 2", 1, 2, "+ GPS", "Add lon/lat"),
    ("Exp 2 -> 3", 2, 3, "+ Time2Vec", "Full model"),
    ("Exp 3 -> 4", 3, 4, "Full − Spatial", "Temporal only"),
    ("Exp 3 -> 5", 3, 5, "Full − Temporal", "Spatial only"),
    ("Exp 3 -> 6", 3, 6, "Full − Distance", "Remove distance"),
    ("Exp 3 -> 7", 3, 7, "Full − GPS", "Remove lon/lat"),
    ("Exp 3 -> 8", 3, 8, "Full + Momentum", "Add momentum"),
    ("Exp 3 -> 9", 3, 9, "+ Mom − GPS", "Momentum vs weak spatial"),
]


def _short_name(dataset_key: str) -> str:
    """Short name for Exp/Dataset column, e.g. 65_3_filtered.j, discrete_bert_v"""
    base = dataset_key.replace(".json", "")
    max_len = 16  # match reference: 65_3_filtered.j, discrete_bert_v
    if len(base) > max_len:
        return base[:max_len]
    return base + ".j" if not base.endswith(".j") else base


def _desc_with_suffix(desc: str, dataset_key: str, max_len: int = 45) -> str:
    """Description with dataset suffix like [65_3_fil], total length max_len"""
    short = dataset_key.replace(".json", "")[:12]
    suffix = f" [{short}]"
    avail = max_len - len(suffix)
    main = (desc or "N/A")[:avail]
    s = main + suffix
    return s[:max_len] if len(s) > max_len else s


def generate_summary(comparison_path: str, output_dir: Optional[str] = None) -> str:
    """
    Load comparison JSON and write one combined summary_metrics txt.
    Format matches ablation_paper_batch10/ablation/results/summary_metrics_*.txt
    Returns path to written file.
    """
    with open(comparison_path, encoding="utf-8") as f:
        data = json.load(f)

    if output_dir is None:
        output_dir = os.path.dirname(comparison_path)

    # Collect dataset results, sorted by exp_id
    datasets = {}
    exp_ids = []
    for dk, results in data.items():
        if isinstance(results, dict) and any(k.isdigit() for k in results.keys()):
            datasets[dk] = dict(sorted(results.items(), key=lambda x: int(x[0])))
            if not exp_ids:
                exp_ids = sorted([int(k) for k in results.keys() if k.isdigit()])

    # Flatten: (exp_id, dataset_key, result) interleaved by exp then dataset
    rows = []
    for exp_id in exp_ids:
        for dk in sorted(datasets.keys()):
            res = datasets[dk].get(str(exp_id), {})
            rows.append((exp_id, dk, res))

    # Best across all rows
    all_metrics = []
    for _, _, res in rows:
        if "metrics" in res and res["metrics"] and res["metrics"].get("accuracy") is not None:
            all_metrics.append(res["metrics"])
    best_acc = max((m["accuracy"] for m in all_metrics), default=0)
    best_prec = max((m["precision"] for m in all_metrics), default=0)
    best_rec = max((m["recall"] for m in all_metrics), default=0)
    best_f1 = max((m["f1_score"] for m in all_metrics), default=0)

    lines = []
    lines.append("=" * WIDTH)
    lines.append("Experiment Results Summary (Summary Metrics)")
    lines.append("=" * WIDTH)
    lines.append(
        f"{'Exp/Dataset':^{EXP_DS_WIDTH}} | {'Description':<45} | {'Accuracy':^10} | {'Precision':^10} | {'Recall':^10} | {'F1-Score':^10}"
    )
    lines.append("-" * WIDTH)

    for exp_id, dk, res in rows:
        exp_ds = f"{exp_id}@{_short_name(dk)}"
        desc = _desc_with_suffix(res.get("description", "N/A"), dk)
        if "error" in res:
            lines.append(
                f"{exp_ds:<{EXP_DS_WIDTH}} | {desc:<45} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10}"
            )
        elif "metrics" in res and res["metrics"]:
            m = res["metrics"]
            acc = m.get("accuracy")
            prec = m.get("precision")
            rec = m.get("recall")
            f1 = m.get("f1_score")
            acc_s = f"{acc:.2f}%" if acc is not None else "N/A"
            prec_s = f"{prec:.2f}%" if prec is not None else "N/A"
            rec_s = f"{rec:.2f}%" if rec is not None else "N/A"
            f1_s = f"{f1:.2f}%" if f1 is not None else "N/A"
            if acc == best_acc and acc is not None:
                acc_s = f"*{acc_s}"
            if prec == best_prec and prec is not None:
                prec_s = f"*{prec_s}"
            if rec == best_rec and rec is not None:
                rec_s = f"*{rec_s}"
            if f1 == best_f1 and f1 is not None:
                f1_s = f"*{f1_s}"
            lines.append(
                f"{exp_ds:<{EXP_DS_WIDTH}} | {desc:<45} | {acc_s:^10} | {prec_s:^10} | {rec_s:^10} | {f1_s:^10}"
            )
        else:
            lines.append(
                f"{exp_ds:<{EXP_DS_WIDTH}} | {desc:<45} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10}"
            )

    lines.append("-" * WIDTH)
    lines.append("Note: * indicates the best value for that metric")
    lines.append("=" * WIDTH)

    # Detailed Sample Statistics
    lines.append("")
    lines.append("=" * WIDTH)
    lines.append("Detailed Sample Statistics")
    lines.append("=" * WIDTH)
    lines.append(
        f"{'Exp/Dataset':^{EXP_DS_WIDTH}} | {'Total':^10} | {'Pos':^8} | {'Neg':^8} | {'TP':^8} | {'TN':^8} | {'FP':^8} | {'FN':^8}"
    )
    lines.append("-" * WIDTH)

    for exp_id, dk, res in rows:
        exp_ds = f"{exp_id}@{_short_name(dk)}"
        if "metrics" in res and res["metrics"]:
            m = res["metrics"]
            total = m.get("total_samples", "N/A")
            pos = m.get("positive_samples", "N/A")
            neg = m.get("negative_samples", "N/A")
            tp = m.get("true_positive", "N/A")
            tn = m.get("true_negative", "N/A")
            fp = m.get("false_positive", "N/A")
            fn = m.get("false_negative", "N/A")
            lines.append(
                f"{exp_ds:<{EXP_DS_WIDTH}} | {total:^10} | {pos:^8} | {neg:^8} | {tp:^8} | {tn:^8} | {fp:^8} | {fn:^8}"
            )
        else:
            lines.append(
                f"{exp_ds:<{EXP_DS_WIDTH}} | {'N/A':^10} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8}"
            )

    lines.append("=" * WIDTH)
    lines.append("TP=True Positive, TN=True Negative, FP=False Positive, FN=False Negative")

    # Feature Ablation Analysis (per dataset)
    lines.append("")
    lines.append("=" * WIDTH)
    lines.append("Feature Ablation Analysis")
    lines.append("=" * WIDTH)

    for dk in sorted(datasets.keys()):
        results = datasets[dk]
        lines.append("")
        lines.append(f"  [Dataset: {dk}]")
        lines.append(
            f" {'Comparison':^12} | {'Feature Change':^30} | {'Note':^18} | {'Accuracy Delta':^14} | {'F1-Score Delta':^14}"
        )
        lines.append("-" * (WIDTH - 2))

        for name, exp_a, exp_b, change_desc, note in COMPARISONS:
            res_a = results.get(str(exp_a), {}).get("metrics", {})
            res_b = results.get(str(exp_b), {}).get("metrics", {})
            if res_a and res_b:
                acc_a, acc_b = res_a.get("accuracy"), res_b.get("accuracy")
                f1_a, f1_b = res_a.get("f1_score"), res_b.get("f1_score")
                acc_str = (
                    f"{'+' if (acc_b - acc_a) >= 0 else ''}{acc_b - acc_a:.2f}%"
                    if acc_a is not None and acc_b is not None
                    else "N/A"
                )
                f1_str = (
                    f"{'+' if (f1_b - f1_a) >= 0 else ''}{f1_b - f1_a:.2f}%"
                    if f1_a is not None and f1_b is not None
                    else "N/A"
                )
                lines.append(f" {name:^12} | {change_desc:<30} | {note:<18} | {acc_str:^14} | {f1_str:^14}")
            else:
                lines.append(f" {name:^12} | {change_desc:<30} | {note:<18} | {'N/A':^14} | {'N/A':^14}")

    lines.append("=" * WIDTH)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"summary_metrics_{timestamp}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return out_path


if __name__ == "__main__":
    import sys

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    default_path = os.path.join(results_dir, "comparison_20260130_121245.json")

    path = sys.argv[1] if len(sys.argv) > 1 else default_path
    out = generate_summary(path)
    print(f"Summary written to: {out}")
