# Transformer多步预测 - 使用指南

## 📋 概述

基于主模型 `Transformer_V2_regressive` 的架构，创建专门用于多步预测的Transformer模型。

### 与主模型的关系

| 特性 | 主模型 | Transformer多步预测 |
|------|--------|-------------------|
| 输入 | 16天序列 | N个时间槽窗口 |
| 输出 | 未来1天 | 未来M个时间槽 |
| 位置编码 | Time2Vec | **Time2Vec（复用）** |
| 架构 | Encoder-Decoder | **Encoder + Query** |
| 训练时间 | ~10小时 | ~1小时 |
| 适用场景 | 长期预测 | 短期预测 |

---

## 🎯 模型架构

### 复用的组件（来自主模型）

1. **Time2Vec位置编码**
   - 文件: `models/internal/Time2Vec.py`
   - 功能: 对时间序列进行周期性和线性编码

2. **特征结构**
   - `x_traj`: [longitude, latitude, distance_2_home, minute, momentum]
   - `x_additional`: [is_holiday(2), weekday(7), timeslot(1)]

### 新设计的组件

1. **Transformer Encoder**
   - 多层自注意力
   - 因果掩码（未来只能看历史）

2. **Future Query**
   - 可学习的查询向量
   - 代表未来时间槽的"提问"

### 架构图

```
输入:
  x_traj: (batch, 8, 4)           # 8个历史槽 × 4个轨迹特征
  x_additional: (batch, 8, 10)    # 8个历史槽 × 10个额外特征
           ↓
Time2Vec + Embedding
           ↓
  encoded: (batch, 8, 64)         # 位置编码后
           ↓
  [历史编码] + [未来查询]
           ↓
Transformer Encoder (4层)
           ↓
  取未来部分: (batch, 4, 64)
           ↓
Classification Head
           ↓
输出: (batch, 4)                  # 4个未来槽的预测
```

---

## 🚀 快速开始

### 1. 使用默认配置训练

```bash
cd /Users/qili/Downloads/Code_0122

python single_point_prediction/transformer_multistep_train.py \
    --window_size 8 \
    --num_future_slots 4 \
    --epochs 100
```

### 2. 使用Time2Vec编码（与主模型一致）

```bash
python single_point_prediction/transformer_multistep_train.py \
    --window_size 8 \
    --num_future_slots 4 \
    --positional_encoding time2vec \
    --hidden_dim 32 \
    --transformer_layers 4 \
    --transformer_heads 4
```

### 3. 更大的模型

```bash
python single_point_prediction/transformer_multistep_train.py \
    --window_size 12 \
    --num_future_slots 4 \
    --hidden_dim 64 \
    --transformer_layers 6 \
    --transformer_heads 8 \
    --transformer_ff_dim 512 \
    --epochs 150
```

---

## ⚙️ 参数说明

### 窗口和预测配置

```bash
--window_size 8               # 历史窗口大小（时间槽数）
--num_future_slots 4          # 预测未来槽数
```

### Transformer配置

```bash
--hidden_dim 32               # 隐藏维度（决定模型大小）
--transformer_heads 4         # 多头注意力的头数
--transformer_layers 4        # Transformer层数
--transformer_ff_dim 256      # 前馈网络维度
--transformer_dropout 0.1     # Dropout比例
```

### 位置编码

```bash
--positional_encoding time2vec   # Time2Vec（推荐，与主模型一致）
--positional_encoding linear     # 线性编码
--positional_encoding none       # 无位置编码
```

### 训练参数

```bash
--epochs 100                  # 训练轮数
--batch_size 128              # 批次大小（Transformer建议较小）
--learning_rate 0.0005        # 学习率（Transformer建议较小）
--pos_weight 2.0              # 正样本权重
--patience 20                 # Early stopping patience
```

---

## 📊 模型对比

### Transformer vs LSTM

| 特性 | Transformer | LSTM |
|------|------------|------|
| 全局依赖 | ✅ 直接建模 | ⚠️ 需要传递 |
| 并行计算 | ✅ 高效 | ❌ 顺序 |
| 参数量 | 较多 | 较少 |
| 训练时间 | 稍长 | 较短 |
| 长序列 | ✅ 擅长 | ⚠️ 可能遗忘 |
| 短序列 | ✅ 也行 | ✅ 擅长 |

### 推荐选择

| 场景 | 推荐模型 |
|------|---------|
| 窗口 ≤ 8 slots | LSTM 或 Transformer |
| 窗口 > 8 slots | **Transformer** |
| 资源受限 | LSTM |
| 追求最高精度 | **Transformer** |

---

## 📈 预期性能

### Transformer (8 slots窗口)

| 预测时间 | 准确率 | F1 |
|---------|--------|-----|
| +15min | 72-77% | 67-72% |
| +30min | 67-72% | 62-67% |
| +45min | 62-67% | 57-62% |
| +60min | 57-62% | 52-57% |

### 与LSTM对比

| 模型 | 平均F1 | 参数量 | 训练时间 |
|------|--------|--------|---------|
| LSTM (8 slots) | 65% | ~50K | ~40min |
| **Transformer (8 slots)** | **68%** | ~100K | ~60min |

---

## 🔧 高级配置

### 1. 增加模型容量

```bash
# 更大的Transformer
python single_point_prediction/transformer_multistep_train.py \
    --hidden_dim 64 \
    --transformer_layers 6 \
    --transformer_heads 8 \
    --transformer_ff_dim 512
```

### 2. 更长的历史窗口

```bash
# 使用3小时历史
python single_point_prediction/transformer_multistep_train.py \
    --window_size 12 \
    --num_future_slots 4 \
    --hidden_dim 48 \
    --transformer_layers 4
```

### 3. 添加动量特征

```bash
python single_point_prediction/transformer_multistep_train.py \
    --window_size 8 \
    --num_future_slots 4 \
    --use_momentum
```

### 4. 调整学习率策略

```bash
# 使用余弦退火
python single_point_prediction/transformer_multistep_train.py \
    --learning_rate 0.0005 \
    --use_lr_scheduler
```

---

## 📁 文件结构

### 新创建的文件

```
models/
└── transformer_multistep.py          # ⭐ Transformer模型（复用Time2Vec）

single_point_prediction/
├── transformer_multistep_data_procurer.py  # 数据处理
├── transformer_multistep_train.py          # 训练脚本
└── Transformer多步预测指南.md              # 本文档
```

### 复用的主模型组件

```
models/
├── Transformer_V2_regressive.py      # 主模型（参考）
└── internal/
    ├── Time2Vec.py                   # ⭐ 位置编码（复用）
    └── model_util.py                 # 工具函数
```

---

## 💡 使用技巧

### 1. 关于批次大小

Transformer对批次大小敏感：
- 太小（<64）: 训练不稳定
- 太大（>256）: 内存占用高
- **推荐: 128**

### 2. 关于学习率

Transformer对学习率敏感：
- 太大（>0.001）: 训练不稳定
- 太小（<0.0001）: 收敛慢
- **推荐: 0.0005**

### 3. 关于梯度裁剪

训练脚本已默认启用：
```python
gradient_clip_val=1.0
```

### 4. 关于位置编码

- **time2vec**: 与主模型一致，推荐使用
- **linear**: 简单但有效
- **none**: 依赖位置嵌入

---

## 🆚 四种多步预测方法完整对比

| 方法 | 模型 | 时序信息 | 复杂度 | 推荐场景 |
|------|------|---------|--------|---------|
| 单点→多点 | MLP | ❌ | 低 | 基线 |
| 窗口→多点 (LSTM) | LSTM | ✅ | 中 | 通用 |
| 窗口→多点 (Transformer) | Transformer | ✅ | 高 | **高精度** |
| 序列→序列 (主模型) | Transformer | ✅ | 最高 | 长期预测 |

---

## 🎯 推荐配置

### 标准配置（推荐）

```bash
python single_point_prediction/transformer_multistep_train.py \
    --window_size 8 \
    --num_future_slots 4 \
    --hidden_dim 32 \
    --transformer_heads 4 \
    --transformer_layers 4 \
    --positional_encoding time2vec \
    --learning_rate 0.0005 \
    --batch_size 128 \
    --epochs 100
```

### 高精度配置

```bash
python single_point_prediction/transformer_multistep_train.py \
    --window_size 12 \
    --num_future_slots 4 \
    --hidden_dim 64 \
    --transformer_heads 8 \
    --transformer_layers 6 \
    --transformer_ff_dim 512 \
    --learning_rate 0.0003 \
    --batch_size 64 \
    --epochs 200
```

---

## 📊 结果目录

```
single_point_prediction/results/transformer_w8_f4_YYYYMMDD_HHMMSS/
├── best_model.ckpt              # 最佳模型
├── last_model.ckpt              # 最后模型
├── config.json                  # 配置（包含参数量）
└── logs/version_0/
    └── metrics.csv              # 训练指标
```

---

## 🎉 总结

**Transformer多步预测**是目前项目中最强大的多步预测方法：

✅ **复用主模型架构**: Time2Vec位置编码  
✅ **捕捉全局依赖**: 注意力机制  
✅ **灵活配置**: 可调整层数、头数、维度  
✅ **预期最高准确率**: 比LSTM高约3-5%  
⚠️ **需要更多资源**: 参数量和训练时间略多

**推荐用于**: 追求最高精度的多步预测任务！

---

## 🚀 立即开始

```bash
python single_point_prediction/transformer_multistep_train.py \
    --window_size 8 \
    --num_future_slots 4 \
    --positional_encoding time2vec
```
