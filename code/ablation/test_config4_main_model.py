"""
测试脚本：验证 Config 4 使用主模型配置后的行为
用于确认 data_procurer 差异是否是导致结果不一致的原因
"""

import os
import sys

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from ablation.ablation_study import AblationExperiment, get_experiment_configs

def test_config4_with_main_model():
    """
    测试 Config 4 使用主模型配置
    """
    print("="*80)
    print("测试 Config 4 使用主模型配置 (json_file_procurer + Transformer_V2_regressive)")
    print("="*80)
    
    # 获取实验配置
    experiment_configs = get_experiment_configs()
    config_4 = experiment_configs[4]
    
    # 创建实验实例
    experiment = AblationExperiment(4, config_4["description"], config_4)
    
    print("\n[INFO] 实验配置:")
    print(f"  - Description: {config_4['description']}")
    print(f"  - Features: {config_4['features']}")
    print(f"  - Model: {config_4['model']}")
    print(f"  - Batch size: {config_4['batch_size']}")
    print(f"  - Sequence size: {config_4['sequence_size']}")
    print(f"  - Epochs: {config_4['epochs']}")
    print(f"  - Split: {config_4['split']}")
    
    print("\n[INFO] 开始训练...")
    print("[INFO] Config 4 将使用主模型的 json_file_procurer 和 Transformer_V2_regressive")
    print("[INFO] 这样可以排除 data_procurer 差异的影响\n")
    
    try:
        # 运行训练
        pp = experiment.run_training()
        
        print("\n[SUCCESS] 训练完成!")
        print("\n[INFO] 开始评估...")
        
        # 运行评估（使用训练好的模型实例）
        metrics = experiment.run_evaluation(version="latest", pp_instance=pp)
        
        print("\n[SUCCESS] 评估完成!")
        print("\n" + "="*80)
        print("Config 4 (使用主模型配置) 的结果:")
        print("="*80)
        print(f"  Accuracy:  {metrics.get('accuracy', 'N/A')}%")
        print(f"  Precision: {metrics.get('precision', 'N/A')}%")
        print(f"  Recall:    {metrics.get('recall', 'N/A')}%")
        print(f"  F1-Score:  {metrics.get('f1_score', 'N/A')}%")
        print("="*80)
        
        print("\n[INFO] 对比参考值（主模型）:")
        print("  Accuracy:  81.77%")
        print("  Precision: 74.32%")
        
        print("\n[INFO] 对比参考值（之前的 Ablation Exp 4）:")
        print("  Accuracy:  76.27%")
        print("  Precision: 69.52%")
        
        # 计算差异
        if metrics.get('accuracy') and metrics.get('precision'):
            acc_diff_main = metrics['accuracy'] - 81.77
            prec_diff_main = metrics['precision'] - 74.32
            acc_diff_ablation = metrics['accuracy'] - 76.27
            prec_diff_ablation = metrics['precision'] - 69.52
            
            print("\n[ANALYSIS] 与主模型的差异:")
            print(f"  Accuracy:  {acc_diff_main:+.2f}%")
            print(f"  Precision: {prec_diff_main:+.2f}%")
            
            print("\n[ANALYSIS] 与之前 Ablation Exp 4 的差异:")
            print(f"  Accuracy:  {acc_diff_ablation:+.2f}%")
            print(f"  Precision: {prec_diff_ablation:+.2f}%")
            
            print("\n[CONCLUSION]")
            if abs(acc_diff_main) < 1.0 and abs(prec_diff_main) < 1.0:
                print("  ✓ 结果与主模型非常接近！")
                print("  ✓ 这证明 data_procurer 差异是导致之前结果不一致的主要原因")
            elif abs(acc_diff_ablation) > 3.0:
                print("  ✓ 结果明显优于之前的 Ablation Exp 4")
                print("  ✓ 这说明使用主模型的 data_procurer 确实有显著改善")
            else:
                print("  ⚠ 结果仍与主模型有一定差异")
                print("  ⚠ 可能还有其他因素影响结果（如评估方法、随机种子等）")
        
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    print("\n" + "="*80)
    print("Config 4 主模型配置测试")
    print("="*80)
    print("\n目的：验证 data_procurer 差异是否是导致结果不一致的原因")
    print("\n方法：让 Config 4 使用与主模型完全相同的配置")
    print("      - model_file: Transformer_V2_regressive")
    print("      - data_procurer_file: json_file_procurer")
    print("\n预期：如果结果接近主模型（81.77% / 74.32%），")
    print("      则证明 data_procurer 差异是主要原因\n")
    
    success = test_config4_with_main_model()
    
    if success:
        print("\n[INFO] 测试成功完成！")
    else:
        print("\n[ERROR] 测试失败！")
        sys.exit(1)
