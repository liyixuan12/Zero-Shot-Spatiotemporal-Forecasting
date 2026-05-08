"""
快速验证脚本：检查修改是否按预期工作
不执行实际训练，只验证配置逻辑
"""

import os
import sys

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

def verify_experiment_config():
    """验证实验配置是否正确加载"""
    print("="*80)
    print("验证实验配置")
    print("="*80)
    
    from ablation.ablation_study import get_experiment_configs
    
    configs = get_experiment_configs()
    
    print("\n[INFO] 成功加载实验配置")
    print(f"[INFO] 共有 {len(configs)} 个实验配置\n")
    
    # 验证 Config 4
    if 4 in configs:
        config_4 = configs[4]
        print("[✓] Config 4 存在")
        print(f"    Description: {config_4['description']}")
        print(f"    Features: {list(config_4['features'].keys())}")
        print(f"    Model: {config_4['model']}")
        
        # 检查关键特征
        features = config_4['features']
        expected_features = {
            'use_binary': False,
            'use_gps': True,
            'use_distance': True,
            'use_minute': True,
            'use_temporal': True,
        }
        
        all_correct = True
        for key, expected_value in expected_features.items():
            actual_value = features.get(key)
            if actual_value == expected_value:
                print(f"    [✓] {key}: {actual_value}")
            else:
                print(f"    [✗] {key}: {actual_value} (expected {expected_value})")
                all_correct = False
        
        if all_correct:
            print("\n[✓] Config 4 的特征配置正确")
        else:
            print("\n[✗] Config 4 的特征配置有误")
            return False
    else:
        print("[✗] Config 4 不存在")
        return False
    
    return True

def verify_special_handling():
    """验证 Experiment 4 的特殊处理逻辑"""
    print("\n" + "="*80)
    print("验证 Experiment 4 特殊处理逻辑")
    print("="*80)
    
    from ablation.ablation_study import AblationExperiment, get_experiment_configs
    
    configs = get_experiment_configs()
    config_4 = configs[4]
    
    # 创建实验实例
    exp_4 = AblationExperiment(4, config_4["description"], config_4)
    
    print("\n[INFO] 创建 Experiment 4 实例成功")
    print(f"[INFO] Experiment ID: {exp_4.experiment_id}")
    print(f"[INFO] Description: {exp_4.description}")
    
    # 检查 run_training 方法是否包含特殊处理
    import inspect
    source = inspect.getsource(exp_4.run_training)
    
    if "if self.experiment_id == 4:" in source:
        print("\n[✓] run_training() 包含 Experiment 4 特殊处理")
        if "json_file_procurer" in source:
            print("[✓] 使用 json_file_procurer")
        else:
            print("[✗] 未找到 json_file_procurer")
            return False
        
        if "Transformer_V2_regressive" in source:
            print("[✓] 使用 Transformer_V2_regressive")
        else:
            print("[✗] 未找到 Transformer_V2_regressive")
            return False
    else:
        print("[✗] run_training() 未包含 Experiment 4 特殊处理")
        return False
    
    # 检查 run_evaluation 方法
    source_eval = inspect.getsource(exp_4.run_evaluation)
    
    if "if self.experiment_id == 4:" in source_eval:
        print("\n[✓] run_evaluation() 包含 Experiment 4 特殊处理")
    else:
        print("[✗] run_evaluation() 未包含 Experiment 4 特殊处理")
        return False
    
    return True

def verify_data_procurer():
    """验证 data procurer 文件存在"""
    print("\n" + "="*80)
    print("验证 data procurer 文件")
    print("="*80)
    
    files_to_check = [
        ("data/json_file_procurer.py", "主模型 data procurer"),
        ("data/dynamic_multiuser.py", "主模型基类"),
        ("ablation/ablation_data_procurer.py", "Ablation data procurer"),
    ]
    
    all_exist = True
    for file_path, description in files_to_check:
        full_path = os.path.join(PROJECT_ROOT, file_path)
        if os.path.exists(full_path):
            print(f"[✓] {description}: {file_path}")
        else:
            print(f"[✗] {description} 不存在: {file_path}")
            all_exist = False
    
    return all_exist

def verify_model_files():
    """验证模型文件存在"""
    print("\n" + "="*80)
    print("验证模型文件")
    print("="*80)
    
    files_to_check = [
        ("models/Transformer_V2_regressive.py", "主模型"),
        ("models/ablation_transformer_wrapper.py", "Ablation wrapper"),
    ]
    
    all_exist = True
    for file_path, description in files_to_check:
        full_path = os.path.join(PROJECT_ROOT, file_path)
        if os.path.exists(full_path):
            print(f"[✓] {description}: {file_path}")
        else:
            print(f"[✗] {description} 不存在: {file_path}")
            all_exist = False
    
    return all_exist

def verify_test_script():
    """验证测试脚本存在"""
    print("\n" + "="*80)
    print("验证测试脚本")
    print("="*80)
    
    test_script = os.path.join(PROJECT_ROOT, "ablation/test_config4_main_model.py")
    
    if os.path.exists(test_script):
        print(f"[✓] 测试脚本存在: {test_script}")
        
        # 检查是否可执行
        try:
            with open(test_script, 'r') as f:
                content = f.read()
                if "def test_config4_with_main_model():" in content:
                    print("[✓] 测试函数定义正确")
                else:
                    print("[✗] 测试函数定义缺失")
                    return False
        except Exception as e:
            print(f"[✗] 读取测试脚本失败: {e}")
            return False
    else:
        print(f"[✗] 测试脚本不存在: {test_script}")
        return False
    
    return True

def main():
    """主验证流程"""
    print("\n" + "="*80)
    print("Config 4 主模型配置修改验证")
    print("="*80)
    print("\n目的：验证所有修改是否正确实施\n")
    
    results = []
    
    # 1. 验证实验配置
    results.append(("实验配置", verify_experiment_config()))
    
    # 2. 验证特殊处理逻辑
    results.append(("特殊处理逻辑", verify_special_handling()))
    
    # 3. 验证 data procurer 文件
    results.append(("Data procurer 文件", verify_data_procurer()))
    
    # 4. 验证模型文件
    results.append(("模型文件", verify_model_files()))
    
    # 5. 验证测试脚本
    results.append(("测试脚本", verify_test_script()))
    
    # 总结
    print("\n" + "="*80)
    print("验证总结")
    print("="*80)
    
    all_passed = True
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{status}: {name}")
        if not result:
            all_passed = False
    
    print("\n" + "="*80)
    if all_passed:
        print("✓ 所有验证通过！")
        print("\n下一步：运行测试脚本")
        print("  python ablation/test_config4_main_model.py")
    else:
        print("✗ 部分验证失败，请检查上述错误")
    print("="*80)
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
