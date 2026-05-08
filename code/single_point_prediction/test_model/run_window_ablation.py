"""
窗口大小消融实验
自动测试不同的历史窗口大小和模型架构，找到最佳配置

实验设计:
1. 窗口大小: 4, 8, 12, 16 slots (1h, 2h, 3h, 4h)
2. 模型架构: MLP, LSTM, GRU
3. 预测目标: 4 slots (15min, 30min, 45min, 60min)
"""

import os
import sys
import json
import subprocess
from datetime import datetime
import pandas as pd

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


def run_experiment(window_size, model_type, num_future_slots=4, epochs=50):
    """运行单个实验"""
    print(f"\n{'='*60}")
    print(f"实验: window={window_size}, model={model_type}")
    print(f"{'='*60}\n")
    
    cmd = [
        sys.executable,
        os.path.join(project_root, "single_point_prediction", "window_multistep_train.py"),
        "--window_size", str(window_size),
        "--model_type", model_type,
        "--num_future_slots", str(num_future_slots),
        "--epochs", str(epochs),
        "--batch_size", "256",
        "--patience", "15",
        "--num_workers", "4"
    ]
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=3600)
        print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
        return {
            'window_size': window_size,
            'model_type': model_type,
            'status': 'success'
        }
    except subprocess.TimeoutExpired:
        return {
            'window_size': window_size,
            'model_type': model_type,
            'status': 'timeout'
        }
    except subprocess.CalledProcessError as e:
        print(f"实验失败: {e.stderr[-500:] if e.stderr else 'Unknown error'}")
        return {
            'window_size': window_size,
            'model_type': model_type,
            'status': 'failed',
            'error': str(e)
        }


def main():
    print(f"\n{'='*80}")
    print("窗口大小消融实验")
    print(f"{'='*80}\n")
    
    # 实验配置
    window_sizes = [4, 8, 12, 16]  # 1h, 2h, 3h, 4h
    model_types = ['lstm', 'mlp', 'gru']
    num_future_slots = 4  # 预测15min到60min
    epochs = 50  # 每个实验的epoch数
    
    print("实验配置:")
    print(f"  窗口大小: {window_sizes}")
    print(f"  模型类型: {model_types}")
    print(f"  预测目标: {num_future_slots} slots (15min-{num_future_slots*15}min)")
    print(f"  每实验Epochs: {epochs}")
    print(f"  总实验数: {len(window_sizes) * len(model_types)}")
    print()
    
    # 运行实验
    results = []
    
    for window_size in window_sizes:
        for model_type in model_types:
            result = run_experiment(
                window_size=window_size,
                model_type=model_type,
                num_future_slots=num_future_slots,
                epochs=epochs
            )
            results.append(result)
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_dir = os.path.join(project_root, "single_point_prediction", "results", "window_ablation")
    os.makedirs(summary_dir, exist_ok=True)
    
    # 保存JSON结果
    json_path = os.path.join(summary_dir, f"ablation_results_{timestamp}.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # 生成报告
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("窗口大小消融实验报告")
    report_lines.append("=" * 80)
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    report_lines.append("实验结果:")
    report_lines.append("-" * 80)
    report_lines.append(f"{'窗口大小':<12} {'模型':<10} {'状态':<10}")
    report_lines.append("-" * 80)
    
    for result in results:
        window_str = f"{result['window_size']} slots ({result['window_size']*15}min)"
        report_lines.append(f"{window_str:<12} {result['model_type']:<10} {result['status']:<10}")
    
    report_lines.append("-" * 80)
    report_lines.append("")
    
    report_lines.append("下一步:")
    report_lines.append("  1. 查看每个实验的日志目录获取详细指标")
    report_lines.append("  2. 比较不同配置的val_f1_avg")
    report_lines.append("  3. 选择性能最佳的配置")
    report_lines.append("")
    
    report_lines.append("推荐的分析命令:")
    report_lines.append("  # 查看所有实验结果")
    report_lines.append("  ls -la single_point_prediction/results/window*")
    report_lines.append("")
    report_lines.append("  # 比较不同窗口大小的效果")
    report_lines.append("  for d in single_point_prediction/results/window*; do")
    report_lines.append("    echo $d")
    report_lines.append("    tail -1 $d/logs/version_0/metrics.csv")
    report_lines.append("  done")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    
    report_text = "\n".join(report_lines)
    print(report_text)
    
    # 保存报告
    report_path = os.path.join(summary_dir, f"ablation_report_{timestamp}.txt")
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n结果已保存到:")
    print(f"  - {json_path}")
    print(f"  - {report_path}")


if __name__ == "__main__":
    main()
