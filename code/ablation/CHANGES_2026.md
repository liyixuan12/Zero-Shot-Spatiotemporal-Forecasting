# 消融实验代码修复说明（2026-01-17）

## 问题总结

根据论文描述，消融实验应该采用**渐进式添加特征**的方式，但原代码存在以下问题：

### 1. 特征配置不符合论文描述

**论文要求：**
- Exp 0: 只有二进制占用
- Exp 1: Exp 0 + 时间特征
- Exp 2: Exp 1 + Time2Vec
- Exp 3: Exp 2 + GPS坐标（替换二进制）
- Exp 4: Exp 3 + 距离 + 动量

**原代码问题：**
- Exp 1 设置了 `use_binary_only=False` 但没有任何其他空间特征，导致缺少输入
- Exp 1-2 没有明确继承前一个实验的特征

### 2. 数据处理逻辑不合理

**原代码问题：**
- 二进制特征计算在所有其他特征之后，逻辑混乱
- 没有清晰区分"只用二进制"和"用GPS坐标"两种模式
- 特征过滤顺序不符合实际数据结构

## 修复内容

### 修改1: `ablation/ablation_study.py` - 实验配置

**更新了所有8个实验的特征配置，确保：**

✅ **Experiment 0**: 
```python
"use_binary_only": True  # 只有二进制占用
"use_temporal": False    # 无时间特征
```

✅ **Experiment 1**: 
```python
"use_binary_only": True  # 保留二进制
"use_temporal": True     # 添加时间特征
```

✅ **Experiment 2**: 
```python
"use_binary_only": True  # 保留二进制
"use_temporal": True     # 保留时间特征
"use_time2vec": True     # 添加Time2Vec
```

✅ **Experiment 3**: 
```python
"use_binary_only": False # 改用GPS坐标
"use_gps": True          # 添加GPS
"use_temporal": True     # 保留时间特征
"use_time2vec": True     # 保留Time2Vec
```

✅ **Experiment 4**: 
```python
# 保留Exp 3所有特征
"use_distance": True     # 添加距离
"use_momentum": True     # 添加动量
```

✅ **Experiment 5**: 
```python
# 与Exp 4特征相同，但移除Time2Vec（模型层面）
"use_time2vec": False
"positional_encoding": "linear"  # 改用线性编码
```

✅ **Experiment 6-7**: 
```python
# 基于Exp 4，分别添加速度或角度
```

**关键改进：**
- 所有描述都明确标注 "Exp X + ..." 表明继承关系
- 特征配置清晰反映渐进式添加策略

### 修改2: `ablation/ablation_data_procurer.py` - 数据处理逻辑

**重写了 `_filter_features` 方法，分为4个清晰的步骤：**

#### 步骤1: 处理空间特征
```python
if features_config.get("use_binary_only", False):
    # Exp 0-2: 从distance创建二进制特征
    # 阈值：50米 = 0.002（归一化后）
    distance = x_traj[:, :, 2:3]
    binary_feature = (distance < 0.002).float()
else:
    # Exp 3+: 使用完整GPS + 其他特征
    if use_gps: add GPS coordinates
    if use_distance: add distance
    if use_momentum: add momentum
    if use_velocity: compute and add velocity
    if use_angular: compute and add angular
```

#### 步骤2: 合并x_traj特征
```python
new_x_traj = torch.cat(new_x_traj_list, dim=-1)
```

#### 步骤3: 处理x_additional特征（时间相关）
```python
if use_temporal:
    # 保留完整时间特征（holiday + weekday + timeslot）
else:
    # 只保留timeslot
```

#### 步骤4: 创建新数据集
```python
# 包含维度检查和调试输出
```

**关键改进：**
1. 清晰区分两种模式：`use_binary_only` vs `use_gps`
2. 二进制特征优先处理，避免逻辑冲突
3. 添加调试信息，便于验证特征维度

### 修改3: `ablation/README.md` - 文档更新

**更新了实验描述：**
- 所有实验标题明确标注继承关系（如 "Exp 0 + ..."）
- 实验配置详情中添加 "与Exp X的差异" 说明
- 添加渐进式特征添加策略说明
- 补充二进制特征计算方法

## 验证建议

### 1. 单元测试（推荐先运行）

创建一个测试脚本验证特征维度：

```python
import os
os.environ["ABLATION_DEBUG"] = "True"
os.environ["ABLATION_EXPERIMENT_ID"] = "0"

# 运行 Exp 0 并检查输出
# 预期：x_traj维度=1（只有二进制），x_additional维度=1（只有timeslot）
```

### 2. 运行单个实验

```bash
python ablation/ablation_study.py
# 选择选项2，输入0
```

**预期结果（Exp 0）：**
- 特征维度：x_traj=1, x_additional=1
- 模型能正常初始化和训练
- 无特征缺失警告

### 3. 运行完整消融实验

```bash
python ablation/ablation_study.py
# 选择选项1，运行所有实验
```

**预期特征维度：**
- Exp 0: x_traj=1 (binary), x_additional=1 (timeslot)
- Exp 1: x_traj=1 (binary), x_additional=10 (temporal)
- Exp 2: x_traj=1 (binary), x_additional=10 (temporal) + Time2Vec
- Exp 3: x_traj=2 (GPS), x_additional=10 (temporal) + Time2Vec
- Exp 4: x_traj=4 (GPS+dist+momentum), x_additional=10 + Time2Vec
- Exp 5: x_traj=4, x_additional=10 + Linear encoding
- Exp 6: x_traj=5 (Exp4+velocity), x_additional=10 + Time2Vec
- Exp 7: x_traj=5 (Exp4+angular), x_additional=10 + Time2Vec

## 与论文的对应关系

| 实验 | 论文描述 | 代码实现 | 状态 |
|------|---------|---------|------|
| Exp 0 | 只有二进制占用 | ✅ 从distance<50m生成 | 已修复 |
| Exp 1 | Exp 0 + 时间特征 | ✅ 二进制 + weekday/holiday | 已修复 |
| Exp 2 | Exp 1 + Time2Vec | ✅ 添加Time2Vec编码 | 已修复 |
| Exp 3 | Exp 2 + GPS坐标 | ✅ GPS替换二进制 | 已修复 |
| Exp 4 | Exp 3 + 距离+动量 | ✅ 添加工程特征 | 已修复 |
| Exp 5 | Exp 4 - Time2Vec | ✅ 改用线性编码 | 已修复 |
| Exp 6 | Exp 4 + 速度 | ✅ 计算速度特征 | 已修复 |
| Exp 7 | Exp 4 + 角度 | ✅ 计算角度特征 | 已修复 |

## 评估验证

✅ **确认评估在验证集上：**
- `ablation_study.py` 第104行：`evaluation_split="validation"`
- 数据分割：80% 训练 / 20% 验证
- 评估逻辑正确过滤数据集类型

## 其他注意事项

1. **调试模式**：设置 `export ABLATION_DEBUG=True` 可以看到详细的特征配置和维度信息

2. **GPU加速**：建议使用GPU运行，修改 `presence_prediction` 的 `accelerator` 参数

3. **Epoch调整**：当前设置50个epoch，可以根据收敛情况调整

4. **结果保存**：结果自动保存到 `ablation_results_YYYYMMDD_HHMMSS.json`

## 修改文件列表

- ✅ `ablation/ablation_study.py` - 实验配置
- ✅ `ablation/ablation_data_procurer.py` - 数据处理逻辑
- ✅ `ablation/README.md` - 文档说明
- ✅ `ablation/CHANGES_2026.md` - 本修改说明（新增）

## 下一步建议

1. 先运行 Experiment 0 验证二进制特征生成正确
2. 运行 Experiment 1-2 验证时间特征添加正确
3. 运行 Experiment 3-4 验证GPS和工程特征正确
4. 运行完整消融实验并比较结果
5. 根据结果绘制性能曲线（Precision/Recall vs Experiment ID）
