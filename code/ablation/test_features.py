"""
快速验证消融实验特征维度
运行此脚本可以在不训练模型的情况下验证特征配置是否正确
"""

import os
import sys
import json

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 启用调试模式
os.environ["ABLATION_DEBUG"] = "True"

from ablation_study import get_experiment_configs
from presence_prediction import presence_prediction


def test_single_experiment(exp_id, config):
    """测试单个实验的特征配置"""
    print(f"\n{'='*80}")
    print(f"测试 Experiment {exp_id}: {config['description']}")
    print(f"{'='*80}")
    
    # 设置环境变量
    os.environ["ABLATION_EXPERIMENT_ID"] = str(exp_id)
    os.environ["ABLATION_FEATURES"] = json.dumps(config["features"])
    os.environ["ABLATION_MODEL_CONFIG"] = json.dumps(config["model"])
    
    print(f"\n特征配置: {config['features']}")
    print(f"模型配置: {config['model']}")
    
    # 使用presence_prediction来初始化数据处理器
    try:
        # 确定是否需要使用模型包装器
        model_config = config.get("model", {})
        use_wrapper = "positional_encoding" in model_config
        model_file = "ablation_transformer_wrapper" if use_wrapper else "Transformer_V2_regressive"
        
        print("\n创建presence_prediction实例...")
        pp = presence_prediction(
            model_file=model_file,
            data_procurer_file="ablation_data_procurer",
            data_storage_filename="imputed_54users_filtered.json",
            data_from_storage=True,
            batch_size=config.get("batch_size", 10),
            sequence_size=config.get("sequence_size", [16]),
            stride_size=config.get("stride_size", 1),
            logging_mode="minimal",  # 减少日志输出
            extrapolation="none",
            epochs=1,  # 只需要加载数据，不训练
            split=config.get("split", 20),
        )
        
        # 检查数据集
        datasets = pp.datasets
        
        # 检查数据集
        datasets = pp.datasets
        
        # 检查第一个用户的数据维度
        if datasets and len(datasets) > 0:
            user_0_data = datasets[0]  # 第一个用户的数据
            
            if user_0_data and len(user_0_data) > 0:
                user_0_train = user_0_data[0]  # 训练集
                
                if user_0_train is not None:
                    x_traj = user_0_train.tensors[0]
                    x_additional = user_0_train.tensors[1]
                    y = user_0_train.tensors[2]
                    
                    print(f"\n✅ 数据处理成功！")
                    print(f"   - x_traj 形状: {x_traj.shape} (特征维度: {x_traj.shape[-1]})")
                    print(f"   - x_additional 形状: {x_additional.shape} (特征维度: {x_additional.shape[-1]})")
                    print(f"   - y 形状: {y.shape}")
                    
                    # 验证预期维度
                    expected_dims = get_expected_dimensions(exp_id)
                    actual_dims = {
                        "x_traj": x_traj.shape[-1],
                        "x_additional": x_additional.shape[-1],
                    }
                    
                    print(f"\n预期维度: x_traj={expected_dims['x_traj']}, x_additional={expected_dims['x_additional']}")
                    
                    if actual_dims == expected_dims:
                        print("✅ 维度验证通过！")
                        return True
                    else:
                        print(f"❌ 维度不匹配！")
                        print(f"   实际: x_traj={actual_dims['x_traj']}, x_additional={actual_dims['x_additional']}")
                        print(f"   预期: x_traj={expected_dims['x_traj']}, x_additional={expected_dims['x_additional']}")
                        return False
                else:
                    print("❌ 训练数据集为空")
                    return False
            else:
                print("❌ 用户数据为空")
                return False
        else:
            print("❌ 数据集为空")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def get_expected_dimensions(exp_id):
    """获取预期的特征维度"""
    dimensions = {
        0: {"x_traj": 1, "x_additional": 1},   # 只有二进制
        1: {"x_traj": 1, "x_additional": 10},  # 二进制 + 时间特征
        2: {"x_traj": 1, "x_additional": 10},  # 二进制 + 时间特征 (Time2Vec在模型层)
        3: {"x_traj": 2, "x_additional": 10},  # GPS (long, lat) + 时间特征
        4: {"x_traj": 4, "x_additional": 10},  # GPS + distance + momentum + 时间特征
        5: {"x_traj": 4, "x_additional": 10},  # 与Exp 4相同（模型层差异）
        6: {"x_traj": 5, "x_additional": 10},  # Exp 4 + velocity
        7: {"x_traj": 5, "x_additional": 10},  # Exp 4 + angular
    }
    return dimensions.get(exp_id, {"x_traj": -1, "x_additional": -1})


def main():
    """主测试函数"""
    print("="*80)
    print("消融实验特征维度验证工具")
    print("="*80)
    
    # 获取实验配置
    experiment_configs = get_experiment_configs()
    
    # 询问用户要测试哪些实验
    print("\n请选择测试模式:")
    print("1. 测试所有实验")
    print("2. 测试单个实验（输入实验编号 0-7）")
    print("3. 测试多个实验（输入实验编号，用逗号分隔）")
    
    choice = input("\n请输入选择 (1/2/3): ").strip()
    
    experiments_to_test = []
    
    if choice == "1":
        experiments_to_test = list(range(8))
    elif choice == "2":
        exp_id = int(input("请输入实验编号 (0-7): ").strip())
        if 0 <= exp_id <= 7:
            experiments_to_test = [exp_id]
        else:
            print("无效的实验编号")
            return
    elif choice == "3":
        exp_ids = input("请输入实验编号（用逗号分隔）: ").strip().split(",")
        experiments_to_test = [int(x.strip()) for x in exp_ids if x.strip().isdigit() and 0 <= int(x.strip()) <= 7]
        if not experiments_to_test:
            print("无效的实验编号")
            return
    else:
        print("无效的选择")
        return
    
    # 运行测试
    results = {}
    for exp_id in experiments_to_test:
        config = experiment_configs[exp_id]
        success = test_single_experiment(exp_id, config)
        results[exp_id] = success
    
    # 打印总结
    print("\n" + "="*80)
    print("测试结果总结")
    print("="*80)
    
    passed = sum(1 for r in results.values() if r)
    total = len(results)
    
    for exp_id, success in results.items():
        status = "✅ 通过" if success else "❌ 失败"
        print(f"Experiment {exp_id}: {status}")
    
    print(f"\n总计: {passed}/{total} 个实验通过测试")
    
    if passed == total:
        print("\n🎉 所有实验的特征配置都正确！可以开始训练了。")
    else:
        print(f"\n⚠️ 有 {total - passed} 个实验需要修复。")


if __name__ == "__main__":
    main()
