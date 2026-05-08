# 单点预测快速开始指南

## 概述

单点预测模块实现了基于单个时间点特征的在场预测，与传统的时间序列预测（使用过去16天预测未来1天）不同。

## 安装依赖

确保已安装所有必要的Python包：

```bash
pip install torch pytorch-lightning scikit-learn matplotlib numpy
```

## 目录结构

```
single_point_prediction/
├── README.md                       # 详细说明文档
├── QUICK_START.md                  # 本文件
├── single_point_model.py           # 模型定义
├── single_point_data_procurer.py   # 数据处理器
├── single_point_train.py           # 训练脚本
├── single_point_evaluate.py        # 评估脚本
├── run_ablation_study.py           # 批量实验脚本
└── results/                        # 结果输出目录
```

## 快速使用

### 1. 训练单个模型

最简单的方式 - 使用默认配置训练完整特征模型：

```bash
cd /Users/qili/Downloads/Code_0122
python single_point_prediction/single_point_train.py
```

### 2. 训练特定实验配置

选择不同的特征组合：

```bash
# 实验 0: 仅时间特征（基线）
python single_point_prediction/single_point_train.py --experiment_id 0

# 实验 1: 时间 + 距离
python single_point_prediction/single_point_train.py --experiment_id 1

# 实验 2: 时间 + 距离 + GPS
python single_point_prediction/single_point_train.py --experiment_id 2

# 实验 3: 完整配置（默认）
python single_point_prediction/single_point_train.py --experiment_id 3

# 实验 4: 完整 - GPS
python single_point_prediction/single_point_train.py --experiment_id 4

# 实验 5: 完整 - 时间上下文
python single_point_prediction/single_point_train.py --experiment_id 5
```

### 3. 使用逻辑回归（简单baseline）

```bash
python single_point_prediction/single_point_train.py --model_type logistic --experiment_id 3
```

### 4. 自定义训练参数

```bash
python single_point_prediction/single_point_train.py \
    --experiment_id 3 \
    --epochs 200 \
    --batch_size 1024 \
    --learning_rate 0.0005 \
    --hidden_dims 256 128 64 \
    --dropout 0.3 \
    --patience 30
```

### 5. 评估训练好的模型

```bash
# 评估验证集
python single_point_prediction/single_point_evaluate.py \
    --model_path single_point_prediction/results/exp3_mlp_YYYYMMDD_HHMMSS/best_model.ckpt \
    --eval_split validation

# 评估训练集和验证集
python single_point_prediction/single_point_evaluate.py \
    --model_path single_point_prediction/results/exp3_mlp_YYYYMMDD_HHMMSS/best_model.ckpt \
    --eval_split both
```

### 6. 运行完整消融实验

一次性运行所有实验配置：

```bash
python single_point_prediction/run_ablation_study.py
```

这将：
- 训练所有6个实验配置（Exp 0-5）
- 额外训练逻辑回归baseline
- 生成实验汇总报告
- 保存所有结果

## 实验配置说明

| 实验ID | 特征组合 | 说明 |
|--------|---------|------|
| 0 | 时间 | 仅使用时间特征（minute, weekday, holiday, timeslot） |
| 1 | 时间 + 距离 | 添加 distance_2_home |
| 2 | 时间 + 距离 + GPS | 添加 longitude, latitude |
| 3 | 完整配置 | 添加 momentum（动量） |
| 4 | 完整 - GPS | 有momentum但没有GPS坐标 |
| 5 | 完整 - 时间上下文 | 没有weekday和holiday |

## 查看结果

训练完成后，结果保存在：
```
single_point_prediction/results/exp{id}_{model_type}_{timestamp}/
├── best_model.ckpt          # 最佳模型
├── last_model.ckpt          # 最后一个epoch的模型
├── config.json              # 配置信息
└── logs/                    # 训练日志
    └── version_0/
        └── metrics.csv      # 训练指标
```

评估结果保存在：
```
single_point_prediction/results/exp{id}_{model_type}_{timestamp}/evaluation_{timestamp}/
├── evaluation_results.json       # 详细指标
├── val_roc_curve.png            # ROC曲线
└── val_confusion_matrix.png     # 混淆矩阵
```

## 预期性能

单点预测模型的性能通常会：
- **低于时间序列模型**: 因为没有利用历史模式
- **但具有优势**:
  - 实时性好（无需历史数据）
  - 训练速度快
  - 推理延迟低
  - 适合冷启动场景

## 与时间序列模型比较

| 特性 | 单点预测 | 时间序列预测 |
|------|---------|-------------|
| 输入 | 单个时间点 | 过去16天 |
| 模型 | 前馈神经网络/逻辑回归 | Transformer |
| 训练时间 | ~分钟级 | ~小时级 |
| 推理速度 | 毫秒级 | 秒级 |
| 准确率 | 中等 | 较高 |
| 冷启动 | ✓ 支持 | ✗ 需要历史数据 |

## 常见问题

### Q: 训练太慢了？
A: 尝试：
- 增大 `batch_size` (如 1024 或 2048)
- 减少 `hidden_dims` (如 [64, 32])
- 减少 `epochs`
- 使用 GPU: `--accelerator gpu`

### Q: 模型过拟合？
A: 尝试：
- 增大 `dropout` (如 0.5)
- 使用更简单的模型 (减少hidden_dims)
- 使用 `--model_type logistic`
- 增加正则化（修改代码中的weight_decay）

### Q: 正负样本不平衡？
A: 调整 `--pos_weight` 参数（默认2.0）
- 如果正样本太少，增大此值（如 5.0）
- 如果负样本太少，减小此值（如 1.0）

### Q: 想要添加自定义特征？
A: 修改 `single_point_data_procurer.py` 中的特征选择逻辑

## 下一步

1. 运行消融实验了解不同特征的贡献
2. 与 `ablation_new` 文件夹中的时间序列结果比较
3. 根据应用场景选择合适的模型
4. 尝试其他分类算法（如 XGBoost, Random Forest）

## 技术支持

如有问题，请查看：
- `README.md` - 详细技术文档
- 训练日志中的错误信息
- PyTorch Lightning 文档
