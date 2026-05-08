"""
Exp 3 vs Exp 8 显著性检验 (Significance Tests)
==============================================
- Exp 3: Full Model (no Momentum)
- Exp 8: Full + Momentum

使用已有 exp3_horizon_comparison_*.json 与 exp8_horizon_comparison_*.json（需含 by_seed），
对每个 horizon (H1, H3) 做配对检验，报告 p-value 与显著结果，突出 momentum 的重要性。

用法:
  python -m ablation_new.significance_exp3_vs_exp8
  # 或指定路径:
  python -m ablation_new.significance_exp3_vs_exp8 --exp3 results/exp3_horizon_comparison_xxx.json --exp8 results/exp8_horizon_comparison_xxx.json
"""

import os
import sys
import json
import argparse
import glob
from datetime import datetime

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

METRIC_KEYS = ["accuracy", "precision", "recall", "f1_score"]
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1_score": "F1-Score"}
ALPHA = 0.05


def find_latest(pattern: str, directory: str = None) -> str:
    directory = directory or RESULTS_DIR
    files = glob.glob(os.path.join(directory, pattern))
    if not files:
        return ""
    return max(files, key=os.path.getmtime)


def load_by_seed_vectors(path: str, horizon_key: str):
    """从 JSON 中取出该 horizon 下各 seed 的指标向量。返回 (seeds_order, dict metric_key -> list of values)。"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    h_block = data.get(horizon_key, {})
    by_seed = h_block.get("by_seed", {})
    # 统一 seed 顺序（字符串 key）
    seeds_order = sorted(by_seed.keys(), key=lambda x: int(x) if x.isdigit() else x)
    vectors = {k: [] for k in METRIC_KEYS}
    for seed in seeds_order:
        m = by_seed.get(seed, {})
        if m.get("error"):
            continue
        for key in METRIC_KEYS:
            v = m.get(key)
            if v is not None:
                vectors[key].append(float(v))
    # 只保留长度一致且等于 len(seeds_order) 的
    n = len(seeds_order)
    for key in METRIC_KEYS:
        if len(vectors[key]) != n:
            vectors[key] = []
    return seeds_order, vectors


def run_paired_tests(exp3_path: str, exp8_path: str, horizon_key: str):
    """
    对同一 horizon 的 Exp3 与 Exp8 做配对 t 检验与 Wilcoxon 符号秩检验。
    返回 list of dict: metric, mean_exp3, mean_exp8, diff, std_diff, t_stat, t_pvalue, w_stat, w_pvalue
    """
    seeds3, vec3 = load_by_seed_vectors(exp3_path, horizon_key)
    seeds8, vec8 = load_by_seed_vectors(exp8_path, horizon_key)
    # 保证同一批 seed 对齐（按 seed 顺序）
    if not seeds3 or not seeds8 or seeds3 != seeds8:
        return None
    results = []
    for key in METRIC_KEYS:
        a3 = np.array(vec3[key])
        a8 = np.array(vec8[key])
        if len(a3) != len(a8) or len(a3) < 2:
            results.append({
                "metric": key,
                "mean_exp3": np.mean(a3) if len(a3) else None,
                "mean_exp8": np.mean(a8) if len(a8) else None,
                "diff": None,
                "t_pvalue": None,
                "w_pvalue": None,
            })
            continue
        diff = a8 - a3
        t_stat, t_p = stats.ttest_rel(a8, a3)
        try:
            w_stat, w_p = stats.wilcoxon(a8, a3)
        except Exception:
            w_stat, w_p = None, None
        results.append({
            "metric": key,
            "mean_exp3": float(np.mean(a3)),
            "mean_exp8": float(np.mean(a8)),
            "diff": float(np.mean(diff)),
            "std_diff": float(np.std(diff)) if len(diff) > 1 else 0.0,
            "t_stat": float(t_stat) if t_stat is not None else None,
            "t_pvalue": float(t_p) if t_p is not None else None,
            "w_stat": float(w_stat) if w_stat is not None else None,
            "w_pvalue": float(w_p) if w_p is not None else None,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Exp3 vs Exp8 significance tests (momentum)")
    parser.add_argument("--exp3", type=str, default="", help="Path to exp3_horizon_comparison JSON")
    parser.add_argument("--exp8", type=str, default="", help="Path to exp8_horizon_comparison JSON")
    parser.add_argument("--output", type=str, default="", help="Optional path to save report TXT/JSON")
    args = parser.parse_args()

    exp3_path = args.exp3 or find_latest("exp3_horizon_comparison_*.json")
    exp8_path = args.exp8 or find_latest("exp8_horizon_comparison_*.json")

    if not exp3_path or not os.path.isfile(exp3_path):
        print("未找到 Exp3 结果文件。请先运行: python -m ablation_new.run_exp3_horizon")
        print("  或指定: --exp3 results/exp3_horizon_comparison_xxx.json")
        sys.exit(1)
    if not exp8_path or not os.path.isfile(exp8_path):
        print("未找到 Exp8 结果文件。请提供: --exp8 results/exp8_horizon_comparison_xxx.json")
        sys.exit(1)

    print("=" * 90)
    print("Exp 3 vs Exp 8 — 显著性检验 (突出 Momentum 重要性)")
    print("  Exp 3: Full Model (no Momentum)  |  Exp 8: Full + Momentum")
    print("=" * 90)
    print(f"  Exp3: {exp3_path}")
    print(f"  Exp8: {exp8_path}")
    print("=" * 90)

    all_results = {}
    report_lines = []
    report_lines.append("Exp 3 vs Exp 8 — Significance Tests (Momentum)")
    report_lines.append("  Exp 3: Full Model (no Momentum)  |  Exp 8: Full + Momentum")
    report_lines.append("")
    report_lines.append("Note: n=3 seeds (paired). Wilcoxon signed-rank is reported as main test; paired t-test for reference.")
    report_lines.append("  * p < 0.05, ** p < 0.01")
    report_lines.append("")

    for horizon_key in ["H1", "H3"]:
        h_label = "H=1 day" if horizon_key == "H1" else "H=3 days"
        report_lines.append("-" * 90)
        report_lines.append(f"Horizon: {h_label}")
        report_lines.append("-" * 90)

        res_list = run_paired_tests(exp3_path, exp8_path, horizon_key)
        if res_list is None:
            report_lines.append("  [Skip] Seed 不一致或缺少 by_seed 数据")
            all_results[horizon_key] = None
            continue

        all_results[horizon_key] = res_list
        header = f"{'Metric':<12} | {'Exp3 (mean)':^12} | {'Exp8 (mean)':^12} | {'Diff (E8-E3)':^12} | {'t-test p':^10} | {'Wilcoxon p':^10} | Sig."
        report_lines.append(header)
        report_lines.append("-" * 90)

        significant_findings = []
        for r in res_list:
            m = r["metric"]
            lbl = METRIC_LABELS.get(m, m)
            e3 = r.get("mean_exp3")
            e8 = r.get("mean_exp8")
            diff = r.get("diff")
            t_p = r.get("t_pvalue")
            w_p = r.get("w_pvalue")
            if e3 is None or e8 is None:
                report_lines.append(f"{lbl:<12} | {'N/A':^12} | {'N/A':^12} | {'N/A':^12} | {'N/A':^10} | {'N/A':^10} |")
                continue
            t_str = f"{t_p:.4f}" if t_p is not None else "N/A"
            w_str = f"{w_p:.4f}" if w_p is not None else "N/A"
            sig = ""
            if w_p is not None:
                if w_p < 0.01:
                    sig = "**"
                    significant_findings.append((h_label, lbl, diff, w_p, "p < 0.01"))
                elif w_p < 0.05:
                    sig = "*"
                    significant_findings.append((h_label, lbl, diff, w_p, "p < 0.05"))
            report_lines.append(
                f"{lbl:<12} | {e3:^12.2f} | {e8:^12.2f} | {diff:^+12.2f} | {t_str:^10} | {w_str:^10} | {sig}"
            )

        if significant_findings:
            report_lines.append("")
            report_lines.append("  >> Significant results (momentum effect):")
            for h_lab, metric, delta, p, sig_str in significant_findings:
                report_lines.append(f"     {h_lab} — {metric}: Exp8 − Exp3 = {delta:+.2f}% ({sig_str})")

        report_lines.append("")

    # Summary: 突出 momentum 重要性
    report_lines.append("=" * 90)
    report_lines.append("Summary — Momentum 重要性")
    report_lines.append("=" * 90)
    any_sig = False
    for h_key in ["H1", "H3"]:
        res_list = all_results.get(h_key)
        if not res_list:
            continue
        for r in res_list:
            w_p = r.get("w_pvalue")
            if w_p is not None and w_p < ALPHA:
                any_sig = True
                report_lines.append(
                    f"  • {h_key} {METRIC_LABELS.get(r['metric'], r['metric'])}: "
                    f"加入 Momentum (Exp8) 相对 Full (Exp3) 变化 {r['diff']:+.2f}% (p={w_p:.4f})"
                )
    if not any_sig:
        report_lines.append("  • 在 α=0.05 下，当前 seed 数 (n=3) 未得到统计显著差异；可增加 seeds 或报告效应量 (effect size)。")
        report_lines.append("  • 仍可结合点估计 (mean diff) 与 PR 曲线讨论 momentum 对 Recall/Precision 的权衡。")
    report_lines.append("")

    full_report = "\n".join(report_lines)
    print(full_report)

    # 保存
    out_path = args.output
    if not out_path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(RESULTS_DIR, f"significance_exp3_vs_exp8_{timestamp}")
    base, ext = os.path.splitext(out_path)
    if not ext:
        txt_path = out_path + ".txt"
        json_path = out_path + ".json"
    else:
        txt_path = base + ".txt"
        json_path = base + ".json"
    os.makedirs(os.path.dirname(txt_path) or ".", exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_report)
    print(f"[Saved] Report: {txt_path}")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"exp3_path": exp3_path, "exp8_path": exp8_path, "results": all_results}, f, indent=2, ensure_ascii=False)
    print(f"[Saved] JSON:  {json_path}")
    print("Done.")


if __name__ == "__main__":
    main()
