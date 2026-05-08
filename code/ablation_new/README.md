# 新消融实验 (New Ablation Study)

基于主模型 (`Transformer_V2_regressive`) 的特征结构设计的消融实验。

## 主模型特征结构

### x_traj (位置特征 - Future Unknown)

| 索引 | 特征名 | 描述 | 归一化方式 |
|------|--------|------|-----------|
| 0 | `long` | 用户当前位置经度 | ÷ 25000.0 |
| 1 | `lat` | 用户当前位置纬度 | ÷ 25000.0 |
| 2 | `distance_2_home` | 到家的距离（米） | ÷ 25000.0 |
| 3 | `minute` | 距离 08:00 的分钟数 | ÷ 765.0 |
| 4 | `momentum` (可选) | 距离变化率 | 无额外归一化 |

### x_additional (时间特征 - Future Known Covariates)

| 索引 | 特征名 | 描述 |
|------|--------|------|
| 0-1 | `is_holiday` | 是否节假日（2维 one-hot） |
| 2-8 | `weak_day` | 星期几（7维 one-hot） |
| 9 | `timeslot` | 时间槽位置（0~1 归一化） |

## 消融实验设计

### 增量添加实验 (Exp 0 → 4)

| 实验 | 描述 | x_traj 特征 | x_additional 特征 |
|------|------|-------------|-------------------|
| Exp 0 | 基线 | distance | timeslot |
| Exp 1 | + temporal | distance | is_holiday + weak_day + timeslot |
| Exp 2 | (同 Exp 1) | distance | is_holiday + weak_day + timeslot |
| Exp 3 | + GPS | long + lat + distance | is_holiday + weak_day + timeslot |
| Exp 4 | + minute [完整] | long + lat + distance + minute | is_holiday + weak_day + timeslot |

### 扩展实验 (Exp 5)

| 实验 | 描述 | x_traj 特征 | x_additional 特征 |
|------|------|-------------|-------------------|
| Exp 5 | + momentum | long + lat + distance + minute + momentum | 全部 |

### 消融验证实验 (Exp 6-7)

| 实验 | 描述 | 移除特征 | 目的 |
|------|------|----------|------|
| Exp 6 | - GPS | long, lat | 验证 GPS 坐标的重要性 |
| Exp 7 | - temporal | is_holiday, weak_day | 验证时间上下文的重要性 |

## 使用方法

### 1. 运行消融实验

```bash
cd /path/to/Code_0122
python ablation_new/ablation_study.py
```

### 2. 选择实验

运行后会提示选择：
- 输入 `1` 运行所有实验
- 输入 `2` 运行单个实验，然后输入实验编号 (0-7)
- 输入 `3` 运行多个实验，用逗号分隔实验编号

### 3. 查看结果

实验完成后：
- 结果会保存到 `ablation_new_results_YYYYMMDD_HHMMSS.json`
- 控制台会打印汇总表格和特征对比分析

## 文件结构

```
ablation_new/
├── README.md                    # 本说明文件
├── ablation_data_procurer.py    # 数据处理器（特征过滤逻辑）
└── ablation_study.py            # 主实验脚本

data/
└── ablation_new_data_procurer.py  # 数据处理器入口（供 presence_prediction 调用）
```

## 与原 ablation 文件夹的区别

| 方面 | 原 ablation | 新 ablation_new |
|------|-------------|-----------------|
| 数据处理 | 自定义特征派生（如 binary 从 distance 派生） | 直接使用主模型特征 |
| 模型 | 使用 wrapper 支持不同位置编码 | 直接使用 `Transformer_V2_regressive` |
| 特征结构 | 与主模型不完全一致 | 完全基于主模型 |
| 实验设计 | 侧重 Time2Vec 和二进制特征 | 侧重主模型各特征的贡献 |

## 配置参数

在 `ablation_study.py` 中可以修改通用训练参数：

```python
common_params = {
    "batch_size": 32,      # 批量大小
    "sequence_size": [16], # 序列长度（天）
    "stride_size": 1,      # 步长
    "epochs": 50,          # 训练轮数
    "split": 20,           # 验证集比例 (%)
}
```

## 调试模式

设置环境变量开启调试输出：

```bash
export ABLATION_NEW_DEBUG=True
python ablation_new/ablation_study.py
```
