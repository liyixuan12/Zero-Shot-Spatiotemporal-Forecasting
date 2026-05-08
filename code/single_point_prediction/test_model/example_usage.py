"""
单点预测简单示例
演示如何使用单点预测模型进行预测
"""

import torch
import numpy as np
from single_point_model import SinglePointPredictor, SimpleLogisticRegression


def example_single_prediction():
    """
    示例：使用单点特征进行单次预测
    """
    print("\n" + "="*80)
    print("单点预测示例")
    print("="*80 + "\n")
    
    # 假设我们有一个训练好的模型
    # 模型输入维度示例（完整配置）：
    # [longitude, latitude, distance_2_home, minute, is_holiday_0, is_holiday_1, 
    #  weekday_0, weekday_1, ..., weekday_6, timeslot]
    
    input_dim = 1 + 1 + 1 + 1 + 2 + 7 + 1  # = 14
    
    # 创建一个示例模型
    model = SinglePointPredictor(
        input_dim=input_dim,
        hidden_dims=[64, 32],
        dropout=0.3
    )
    
    model.eval()
    
    # 构造单个样本的特征
    # 示例场景：周一上午10点，在距离家5公里的办公室
    sample_features = torch.tensor([
        -122.4194,  # longitude (旧金山)
        37.7749,    # latitude
        5.0,        # distance_2_home (5公里)
        600.0,      # minute (10:00 AM = 600分钟)
        1.0, 0.0,   # is_holiday (不是假日)
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # weekday (周一)
        20.0        # timeslot (10:00 AM对应的时间槽)
    ], dtype=torch.float32).unsqueeze(0)  # 添加batch维度
    
    print("输入特征:")
    print(f"  位置: ({sample_features[0, 0]:.4f}, {sample_features[0, 1]:.4f})")
    print(f"  距离家: {sample_features[0, 2]:.1f} 公里")
    print(f"  时间: {int(sample_features[0, 3])} 分钟 (10:00 AM)")
    print(f"  星期: 周一")
    print(f"  是否假日: 否")
    print()
    
    # 进行预测
    with torch.no_grad():
        logits = model(sample_features)
        probability = torch.sigmoid(logits).item()
    
    print(f"预测结果:")
    print(f"  在场概率: {probability:.4f}")
    print(f"  预测标签: {'在场 (Present)' if probability > 0.5 else '不在场 (Not Present)'}")
    print()


def example_batch_prediction():
    """
    示例：批量预测多个时间点
    """
    print("="*80)
    print("批量预测示例")
    print("="*80 + "\n")
    
    input_dim = 14
    model = SinglePointPredictor(input_dim=input_dim, hidden_dims=[64, 32])
    model.eval()
    
    # 创建一天中不同时间的样本（假设都在同一位置）
    hours = [0, 6, 9, 12, 15, 18, 21, 23]
    batch_size = len(hours)
    
    # 构造批量特征
    batch_features = []
    for hour in hours:
        minute = hour * 60
        features = torch.tensor([
            -122.4194, 37.7749,  # GPS
            5.0,                  # distance
            float(minute),        # minute
            1.0, 0.0,            # is_holiday
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # weekday (周一)
            float(hour)          # timeslot
        ])
        batch_features.append(features)
    
    batch_tensor = torch.stack(batch_features)
    
    # 批量预测
    with torch.no_grad():
        logits = model(batch_tensor)
        probabilities = torch.sigmoid(logits).squeeze()
    
    print("一天中不同时间的在场概率:")
    print("-" * 40)
    for i, hour in enumerate(hours):
        prob = probabilities[i].item()
        bar = "█" * int(prob * 30)
        print(f"{hour:2d}:00  {prob:.4f}  {bar}")
    print()


def example_feature_comparison():
    """
    示例：比较不同位置的预测结果
    """
    print("="*80)
    print("特征影响示例：不同位置的预测")
    print("="*80 + "\n")
    
    input_dim = 14
    model = SinglePointPredictor(input_dim=input_dim, hidden_dims=[64, 32])
    model.eval()
    
    # 定义不同位置
    locations = [
        ("家", 0.0, -122.4194, 37.7749),
        ("办公室", 5.0, -122.4000, 37.7900),
        ("商场", 3.0, -122.4100, 37.7800),
        ("远处", 20.0, -122.3000, 37.8000),
    ]
    
    hour = 14  # 下午2点
    minute = hour * 60
    
    print(f"时间: {hour}:00 (下午2点)")
    print("比较不同位置的在场预测:\n")
    print(f"{'位置':<10} {'距离(km)':<12} {'在场概率':<12} {'预测':<15}")
    print("-" * 60)
    
    for name, distance, lon, lat in locations:
        features = torch.tensor([
            lon, lat,
            distance,
            float(minute),
            1.0, 0.0,  # 非假日
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # 周一
            float(hour)
        ], dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            logits = model(features)
            prob = torch.sigmoid(logits).item()
        
        prediction = "在场" if prob > 0.5 else "不在场"
        bar = "█" * int(prob * 20)
        print(f"{name:<10} {distance:<12.1f} {prob:<12.4f} {prediction:<15} {bar}")
    
    print()


def example_load_trained_model():
    """
    示例：加载训练好的模型进行预测
    """
    print("="*80)
    print("加载训练模型示例")
    print("="*80 + "\n")
    
    print("加载模型的代码示例：")
    print("-" * 40)
    print("""
# 1. 导入必要的模块
import torch
from single_point_model import SinglePointPredictor

# 2. 加载训练好的模型
model_path = "results/exp3_mlp_20260125_123456/best_model.ckpt"
input_dim = 14  # 根据实际特征数量调整

model = SinglePointPredictor.load_from_checkpoint(
    model_path,
    input_dim=input_dim,
    hidden_dims=[128, 64, 32],
    dropout=0.3
)
model.eval()

# 3. 准备输入特征
features = torch.tensor([
    -122.4194, 37.7749,  # GPS坐标
    5.0,                  # 距离家5公里
    600.0,                # 10:00 AM
    1.0, 0.0,            # 非假日
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # 周一
    20.0                  # 时间槽
], dtype=torch.float32).unsqueeze(0)

# 4. 进行预测
with torch.no_grad():
    logits = model(features)
    probability = torch.sigmoid(logits).item()
    
print(f"在场概率: {probability:.4f}")
print(f"预测: {'在场' if probability > 0.5 else '不在场'}")
    """)
    print()


def main():
    """
    运行所有示例
    """
    print("\n" + "="*80)
    print("单点预测模型使用示例")
    print("="*80)
    print("\n注意：这些示例使用随机初始化的模型，预测结果仅供演示。")
    print("实际使用时，请加载训练好的模型checkpoint。\n")
    
    # 运行示例
    example_single_prediction()
    example_batch_prediction()
    example_feature_comparison()
    example_load_trained_model()
    
    print("="*80)
    print("示例完成！")
    print("="*80)
    print("\n要训练实际模型，请运行:")
    print("  python single_point_prediction/single_point_train.py")
    print("\n要评估模型，请运行:")
    print("  python single_point_prediction/single_point_evaluate.py --model_path <path_to_checkpoint>")
    print()


if __name__ == "__main__":
    main()
