"""
单点预测消融实验脚本
批量运行多个实验，比较不同特征组合的效果
"""

import os
import sys
import json
import subprocess
from datetime import datetime

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


def run_experiment(exp_id, model_type='mlp', epochs=100, batch_size=512):
    """
    运行单个实验
    
    Args:
        exp_id: 实验ID
        model_type: 模型类型
        epochs: 训练轮数
        batch_size: 批次大小
    
    Returns:
        dict: 实验结果信息
    """
    print(f"\n{'='*80}")
    print(f"开始实验 {exp_id} ({model_type})")
    print(f"{'='*80}\n")
    
    # 构建命令
    cmd = [
        sys.executable,
        os.path.join(project_root, "single_point_prediction", "single_point_train.py"),
        "--experiment_id", str(exp_id),
        "--model_type", model_type,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--num_workers", "4",
        "--patience", "20"
    ]
    
    # 运行训练
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        
        # 从输出中提取结果目录
        lines = result.stdout.split('\n')
        result_dir = None
        for line in lines:
            if '结果目录:' in line:
                result_dir = line.split('结果目录:')[1].strip()
                break
        
        if result_dir is None:
            # 尝试从其他行提取
            for line in lines:
                if 'results/exp' in line and model_type in line:
                    # 提取路径
                    import re
                    match = re.search(r'results/exp\d+_\w+_\d+', line)
                    if match:
                        result_dir = os.path.join(project_root, "single_point_prediction", match.group())
                        break
        
        return {
            'exp_id': exp_id,
            'model_type': model_type,
            'status': 'success',
            'result_dir': result_dir
        }
    
    except subprocess.CalledProcessError as e:
        print(f"实验 {exp_id} 失败!")
        print(f"错误信息: {e.stderr}")
        return {
            'exp_id': exp_id,
            'model_type': model_type,
            'status': 'failed',
            'error': str(e)
        }


def main():
    """
    运行所有消融实验
    """
    print(f"\n{'='*80}")
    print("单点预测消融实验")
    print(f"{'='*80}\n")
    
    # 定义实验配置
    experiments = [
        {'id': 0, 'name': '时间基线', 'model': 'mlp'},
        {'id': 1, 'name': '时间 + 距离', 'model': 'mlp'},
        {'id': 2, 'name': '时间 + 距离 + GPS', 'model': 'mlp'},
        {'id': 3, 'name': '完整配置', 'model': 'mlp'},
        {'id': 4, 'name': '完整 - GPS', 'model': 'mlp'},
        {'id': 5, 'name': '完整 - 时间上下文', 'model': 'mlp'},
    ]
    
    # 可选：也运行逻辑回归作为baseline
    run_logistic = True
    if run_logistic:
        experiments.append({'id': 3, 'name': '完整配置 (逻辑回归)', 'model': 'logistic'})
    
    print("实验列表:")
    for exp in experiments:
        print(f"  Exp {exp['id']}: {exp['name']} ({exp['model']})")
    print()
    
    # 运行所有实验
    results = []
    for exp in experiments:
        result = run_experiment(
            exp_id=exp['id'],
            model_type=exp['model'],
            epochs=100,
            batch_size=512
        )
        result['name'] = exp['name']
        results.append(result)
    
    # 保存实验汇总
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_dir = os.path.join(project_root, "single_point_prediction", "results", "summary")
    os.makedirs(summary_dir, exist_ok=True)
    
    summary_path = os.path.join(summary_dir, f"ablation_summary_{timestamp}.json")
    with open(summary_path, 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'experiments': results
        }, f, indent=2)
    
    # 打印汇总
    print(f"\n{'='*80}")
    print("所有实验完成！")
    print(f"{'='*80}\n")
    
    print("实验汇总:")
    for result in results:
        status_str = "✓" if result['status'] == 'success' else "✗"
        print(f"  {status_str} Exp {result['exp_id']} ({result['model_type']}): {result['name']}")
        if result['status'] == 'success' and result.get('result_dir'):
            print(f"      结果: {result['result_dir']}")
    
    print(f"\n汇总文件: {summary_path}")
    
    # 生成比较报告
    print(f"\n{'='*80}")
    print("生成比较报告...")
    print(f"{'='*80}\n")
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("单点预测消融实验报告")
    report_lines.append("=" * 80)
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    report_lines.append("实验概述:")
    report_lines.append("-" * 80)
    
    for result in results:
        report_lines.append(f"\nExp {result['exp_id']} - {result['name']} ({result['model_type']}):")
        report_lines.append(f"  状态: {result['status']}")
        
        if result['status'] == 'success' and result.get('result_dir'):
            # 尝试读取训练日志
            config_path = os.path.join(result['result_dir'], 'config.json')
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    report_lines.append(f"  特征配置:")
                    for key, value in config['features_config'].items():
                        if value:
                            report_lines.append(f"    - {key}")
                    
                    report_lines.append(f"  训练样本数: {config['data_params']['train_samples']}")
                    report_lines.append(f"  验证样本数: {config['data_params']['val_samples']}")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    report_lines.append("下一步:")
    report_lines.append("  1. 使用 single_point_evaluate.py 评估每个模型")
    report_lines.append("  2. 比较不同特征组合的性能")
    report_lines.append("  3. 分析特征重要性")
    report_lines.append("=" * 80)
    
    report_text = "\n".join(report_lines)
    print(report_text)
    
    # 保存报告
    report_path = os.path.join(summary_dir, f"ablation_report_{timestamp}.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"\n报告已保存到: {report_path}\n")


if __name__ == "__main__":
    main()
