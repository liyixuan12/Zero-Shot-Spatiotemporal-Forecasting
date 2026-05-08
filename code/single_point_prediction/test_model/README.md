# 单点预测 (Single Point Prediction)

## 概述

与现有的基于时间序列的预测方法（使用过去16天预测未来1天）不同，本模块实现了**单点预测**功能。

## 核心区别

### 原有方法（时间序列预测）
- **输入**: 过去 N 天的时间序列数据（window_size = 16）
- **输出**: 未来 1 天的在场预测
- **模型**: Transformer（基于序列到序列）
- **特点**: 利用历史模式和趋势

### 单点预测方法
- **输入**: 当前时刻的特征（单个时间点）
- **输出**: 当前时刻的在场状态
- **模型**: 简单的前馈神经网络或分类器
- **特点**: 基于即时特征的实时判断

## 特征设计

单点预测使用以下特征（无需历史序列）：

### 空间特征
- `longitude`: 经度
- `latitude`: 纬度  
- `distance_2_home`: 距离家的距离

### 时间特征
- `minute`: 一天中的分钟数 (0-1439)
- `hour`: 小时 (0-23)
- `weekday`: 星期几 (0-6, one-hot编码)
- `is_holiday`: 是否假日 (2维, one-hot编码)
- `timeslot`: 时间段ID

### 可选特征
- `momentum`: 移动动量
- `bearing`: 移动方向角

## 文件结构

```
single_point_prediction/
├── README.md                    # 本文件
├── single_point_model.py        # 单点预测模型定义
├── single_point_data_procurer.py # 单点数据处理器
├── single_point_train.py        # 训练脚本
├── single_point_evaluate.py     # 评估脚本
└── results/                     # 结果输出目录
```

## 使用方法

### 1. 训练模型

```bash
python single_point_train.py --epochs 100 --batch_size 512
```

### 2. 评估模型

```bash
python single_point_evaluate.py --model_path results/best_model.pth
```

## 实验设计

可以通过配置文件选择不同的特征组合进行消融实验：

- **Exp 0**: 仅时间特征（基线）
- **Exp 1**: 时间 + 距离
- **Exp 2**: 时间 + 距离 + GPS
- **Exp 3**: 时间 + 距离 + GPS + momentum（完整配置）

## 优势

1. **实时性**: 无需等待历史数据积累
2. **简单性**: 模型结构简单，训练快速
3. **可解释性**: 特征与预测的关系更直接
4. **低延迟**: 推理速度快

## 局限性

1. **无时序信息**: 不能利用历史行为模式
2. **准确率可能较低**: 对于依赖历史模式的场景效果可能不如序列模型
3. **缺乏上下文**: 无法捕捉长期趋势

## 适用场景

- 需要实时快速响应的场景
- 历史数据不可用的冷启动场景
- 作为序列模型的baseline或补充
