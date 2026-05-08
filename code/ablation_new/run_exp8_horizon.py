"""
Exp 8: Full + Momentum — Horizon Comparison (H=1 day vs H=3 days)
=================================================================
非交互式脚本，运行 Exp 8 (Full + Momentum) 实验：
  - 3 seeds: [2, 42, 123]
  - 2 horizons: H=1 day (prediction_total_length=1) vs H=3 days (prediction_total_length=3)

输出：
  - 终端打印对比表（Accuracy / Precision / Recall / F1，mean ± std）
  - JSON 文件：详细结果（每个 seed 的 metrics）
  - TXT 文件：可读的对比摘要
"""

import os
import sys
import json
import numpy as np
from datetime import datetime

# ---------------------------------------------------------------------------
# 项目路径设置（与 ablation_study_new.py 一致）
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

# 复用 ablation_study_new 的核心组件
from ablation_new.ablation_study_new import (
    AblationExperiment,
    aggregate_metrics,
    RESULTS_DIR,
)

# ---------------------------------------------------------------------------
# 实验参数（硬编码，非交互式）
# ---------------------------------------------------------------------------
SEEDS = [2, 42, 123]
HORIZONS = [1, 3]                         # H=1 day, H=3 days
DATA_FILE = "discrete_bert_v2_IAR.json"
BATCH_SIZE = 32
EPOCHS = 20

# Exp 8 的 feature 配置：Full + Momentum
EXP8_FEATURES = {
    "use_long": True,
    "use_lat": True,
    "use_distance": True,
    "use_minute": True,
    "use_momentum": True,
    "use_is_holiday": True,
    "use_weak_day": True,
    "use_timeslot": True,
}

# 公共模型 / 训练参数
COMMON_PARAMS = {
    "batch_size": BATCH_SIZE,
    "sequence_size": [16],
    "stride_size": 1,
    "epochs": EPOCHS,
    "split": 20,
    "hidden_dim": 64,
    "transformer_linear_dim": 512,
    "transformer_layer_count": 4,
}


def build_exp8_config(horizon: int) -> dict:
    """
    构建 Exp 8 的完整配置，指定 prediction_total_length = horizon。
    horizon 通过 model 字典传递给 ablation_transformer_wrapper。
    """
    config = {
        "description": f"Full + Momentum (H={horizon} day{'s' if horizon > 1 else ''})",
        "phase": "Momentum",
        "features": dict(EXP8_FEATURES),
        "model": {
            "prediction_total_length": horizon,
        },
        **COMMON_PARAMS,
    }
    return config


def run_horizon_experiment(horizon: int) -> dict:
    """
    对指定 horizon 运行 Exp 8（3 seeds），返回：
    {
        "horizon": int,
        "aggregated": { accuracy, accuracy_std, ... },
        "by_seed": { seed: metrics_dict, ... },
    }
    """
    config = build_exp8_config(horizon)
    experiment = AblationExperiment(
        experiment_id=8,
        description=config["description"],
        config=config,
    )

    metrics_by_seed = {}
    for seed in SEEDS:
        print(f"\n{'='*80}")
        print(f"  Exp 8  |  H={horizon} day{'s' if horizon > 1 else ''}  |  seed={seed}")
        print(f"{'='*80}")
        try:
            pp = experiment.run_training(seed=seed, data_storage_filename=DATA_FILE)
            metrics, y_true, y_prob, y_pred = experiment.run_evaluation(
                "latest", pp_instance=pp, data_storage_filename=DATA_FILE,
            )
            metrics_by_seed[seed] = metrics
            print(f"  [OK] H={horizon} seed={seed}  Acc={metrics.get('accuracy')}%  "
                  f"P={metrics.get('precision')}%  R={metrics.get('recall')}%  "
                  f"F1={metrics.get('f1_score')}%")
        except Exception as e:
            import traceback
            traceback.print_exc()
            metrics_by_seed[seed] = {"error": str(e)}
            print(f"  [FAILED] H={horizon} seed={seed}: {e}")

    aggregated = aggregate_metrics([metrics_by_seed[s] for s in SEEDS])
    return {
        "horizon": horizon,
        "aggregated": aggregated,
        "by_seed": metrics_by_seed,
    }


def format_comparison_table(results_h1: dict, results_h3: dict) -> str:
    """生成 H=1 vs H=3 对比表字符串。"""
    lines = []
    lines.append("=" * 90)
    lines.append("Exp 8: Full + Momentum — Horizon Comparison (H=1 day vs H=3 days)")
    lines.append(f"Seeds: {SEEDS}  |  Batch: {BATCH_SIZE}  |  Epochs: {EPOCHS}  |  Data: {DATA_FILE}")
    lines.append("=" * 90)

    header = f"{'Metric':<12} | {'H=1 day':^22} | {'H=3 days':^22} | {'Delta':^12}"
    lines.append(header)
    lines.append("-" * 90)

    metrics_keys = [
        ("Accuracy",  "accuracy"),
        ("Precision", "precision"),
        ("Recall",    "recall"),
        ("F1-Score",  "f1_score"),
    ]

    for label, key in metrics_keys:
        v1 = results_h1["aggregated"].get(key)
        s1 = results_h1["aggregated"].get(f"{key}_std")
        v3 = results_h3["aggregated"].get(key)
        s3 = results_h3["aggregated"].get(f"{key}_std")

        def _fmt(v, s):
            if v is None:
                return "N/A"
            return f"{v:.2f} ± {s:.2f}%" if s is not None else f"{v:.2f}%"

        cell1 = _fmt(v1, s1)
        cell3 = _fmt(v3, s3)

        if v1 is not None and v3 is not None:
            delta = v3 - v1
            delta_str = f"{'+' if delta >= 0 else ''}{delta:.2f}%"
        else:
            delta_str = "N/A"

        lines.append(f"{label:<12} | {cell1:^22} | {cell3:^22} | {delta_str:^12}")

    lines.append("-" * 90)

    # Per-seed 明细
    lines.append("")
    lines.append("Per-seed details:")
    lines.append(f"{'Seed':^6} | {'H':^4} | {'Accuracy':^10} | {'Precision':^10} | {'Recall':^10} | {'F1':^10}")
    lines.append("-" * 70)
    for res in [results_h1, results_h3]:
        h = res["horizon"]
        for seed in SEEDS:
            m = res["by_seed"].get(seed, {})
            if "error" in m:
                lines.append(f"{seed:^6} | H={h:<2} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10}")
            else:
                lines.append(
                    f"{seed:^6} | H={h:<2} | {m.get('accuracy', 'N/A'):^10} | "
                    f"{m.get('precision', 'N/A'):^10} | {m.get('recall', 'N/A'):^10} | "
                    f"{m.get('f1_score', 'N/A'):^10}"
                )

    lines.append("=" * 90)
    return "\n".join(lines)


def main():
    print("=" * 90)
    print("Exp 8: Full + Momentum — Horizon Comparison")
    print(f"  H=1 day vs H=3 days  |  Seeds: {SEEDS}  |  Batch: {BATCH_SIZE}  |  Epochs: {EPOCHS}")
    print(f"  Data: {DATA_FILE}")
    print("=" * 90)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ---------- 运行 H=1 ----------
    print("\n>>> Running H=1 day ...")
    results_h1 = run_horizon_experiment(horizon=1)

    # ---------- 运行 H=3 ----------
    print("\n>>> Running H=3 days ...")
    results_h3 = run_horizon_experiment(horizon=3)

    # ---------- 打印对比表 ----------
    table = format_comparison_table(results_h1, results_h3)
    print("\n")
    print(table)

    # ---------- 保存结果 ----------
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # JSON（完整数据）
    json_path = os.path.join(RESULTS_DIR, f"exp8_horizon_comparison_{timestamp}.json")
    payload = {
        "experiment": "Exp 8: Full + Momentum",
        "horizons": HORIZONS,
        "seeds": SEEDS,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "data_file": DATA_FILE,
        "H1": {
            "aggregated": results_h1["aggregated"],
            "by_seed": {str(k): v for k, v in results_h1["by_seed"].items()},
        },
        "H3": {
            "aggregated": results_h3["aggregated"],
            "by_seed": {str(k): v for k, v in results_h3["by_seed"].items()},
        },
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[Saved] JSON: {json_path}")

    # TXT（可读摘要）
    txt_path = os.path.join(RESULTS_DIR, f"exp8_horizon_comparison_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(f"[Saved] TXT:  {txt_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
