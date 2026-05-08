# 消融实验研究

本目录包含用于进行消融实验的代码，评估各种输入特征对模型性能的影响。

## 实验配置

根据论文描述，本消融实验包含8个不同的实验配置（渐进式添加特征）：

- **Experiment 0**: 仅使用二进制占用数据（在家 vs 不在家）
- **Experiment 1**: Exp 0 + 添加时间相关特征（工作日和节假日标志）
- **Experiment 2**: Exp 1 + 通过Time2Vec嵌入细化时间特征
- **Experiment 3**: Exp 2 + 加入精确的空间特征（GPS坐标）
- **Experiment 4**: Exp 3 + 添加距离用户家的距离和动量（推荐配置）
- **Experiment 5**: Exp 4 - 移除Time2Vec（消融研究）
- **Experiment 6**: Exp 4 + 添加速度特征
- **Experiment 7**: Exp 4 + 添加角度变化特征

## 文件说明

- `ablation_study.py`: 主实验脚本，用于运行所有消融实验
- `ablation_data_procurer.py`: 自定义数据处理器，支持根据实验配置选择不同的特征组合

## 使用方法

### 1. 运行所有实验

```bash
cd /Users/qili/Downloads/CMT/Code
python ablation/ablation_study.py
```

然后选择选项1来运行所有实验。

### 2. 运行单个实验

```bash
python ablation/ablation_study.py
```

然后选择选项2，输入实验编号（0-7）。

### 3. 运行多个实验

```bash
python ablation/ablation_study.py
```

然后选择选项3，输入实验编号（用逗号分隔，如：0,1,2）。

## 实验配置详情

### Experiment 0: 仅二进制占用数据
- **特征**: 只使用二进制占用数据（在家/不在家，从距离阈值计算）
- **模型**: 不使用位置编码

### Experiment 1: 添加时间特征
- **特征**: 二进制占用 + 工作日标志 + 节假日标志
- **模型**: 不使用位置编码
- **与Exp 0的差异**: 添加了时间相关特征

### Experiment 2: Time2Vec嵌入
- **特征**: 二进制占用 + 时间特征（weekday + holiday）
- **模型**: 使用Time2Vec位置编码
- **与Exp 1的差异**: 添加了Time2Vec来细化时间表示

### Experiment 3: GPS坐标
- **特征**: GPS坐标（long, lat）+ 时间特征
- **模型**: 使用Time2Vec位置编码
- **与Exp 2的差异**: 用精确GPS坐标替换二进制占用特征

### Experiment 4: 距离和动量（推荐）
- **特征**: GPS坐标 + 时间特征 + 距离家的距离 + 动量
- **模型**: 使用Time2Vec位置编码
- **与Exp 3的差异**: 添加了工程特征（距离和动量）

### Experiment 5: 移除Time2Vec
- **特征**: 与Experiment 4相同
- **模型**: 使用线性编码代替Time2Vec
- **与Exp 4的差异**: 消融Time2Vec以评估其重要性

### Experiment 6: 添加速度
- **特征**: Experiment 4的特征 + 速度特征
- **模型**: 使用Time2Vec位置编码
- **与Exp 4的差异**: 添加速度特征

### Experiment 7: 添加角度变化
- **特征**: Experiment 4的特征 + 角度变化特征
- **模型**: 使用Time2Vec位置编码
- **与Exp 4的差异**: 添加角度变化特征

## 结果

实验结果将保存在 `ablation_results_YYYYMMDD_HHMMSS.json` 文件中，包含每个实验的配置和评估结果。

## 注意事项

1. 确保数据文件 `data/local_data/storage/imputed_54users_filtered.json` 存在
2. 每个实验的训练可能需要较长时间，建议使用GPU加速
3. 实验配置中的epochs、batch_size等参数可以根据实际情况调整
4. 速度（velocity）和角度变化（angular changes）特征是通过计算相邻GPS坐标点之间的距离和方向变化得到的
5. **重要**: 实验设计遵循论文描述，采用渐进式添加特征的方式：
   - Exp 0-2: 从二进制特征开始，逐步添加时间特征和Time2Vec
   - Exp 3-4: 引入GPS坐标和工程特征（距离、动量）
   - Exp 5: 消融研究（移除Time2Vec）
   - Exp 6-7: 扩展研究（添加速度或角度）

## 技术细节

### 特征计算

- **二进制占用特征**: 从距离特征计算得出，距离家<50米则为"在家"(1)，否则为"不在家"(0)
- **速度（Velocity）**: 通过计算相邻时间点之间的GPS距离，除以时间间隔得到（单位：米/秒，归一化到0-1）
- **角度变化（Angular Changes）**: 通过计算连续三个GPS点形成的两个向量的夹角得到（单位：弧度，归一化到0-1）

### 数据处理器

`ablation_data_procurer.py` 继承自 `json_file_procurer`，并根据环境变量中的实验配置来过滤和组合特征。特征配置通过环境变量 `ABLATION_EXPERIMENT_ID` 和 `ABLATION_FEATURES` 传递。

**关键实现逻辑：**
1. 首先使用标准处理函数生成完整的特征集
2. 根据实验配置过滤所需特征：
   - `use_binary_only=True`: 从距离特征计算二进制占用
   - `use_gps=True`: 包含GPS坐标（long, lat）
   - `use_distance=True`: 包含到家的距离
   - `use_temporal=True`: 包含时间特征（weekday, holiday）
   - `use_momentum=True`: 包含动量特征
   - `use_velocity=True`: 计算并包含速度特征
   - `use_angular=True`: 计算并包含角度变化特征

### 模型配置

模型的位置编码配置通过环境变量 `ABLATION_MODEL_CONFIG` 传递，使用 `ablation_transformer_wrapper.py` 包装器动态设置：
- `positional_encoding=None`: 不使用位置编码（Exp 0-1）
- `positional_encoding="time2vec"`: 使用Time2Vec编码（Exp 2-4, 6-7）
- `positional_encoding="linear"`: 使用线性编码（Exp 5）

### 渐进式特征添加策略

根据论文描述，实验遵循以下策略：

**阶段1（Exp 0-2）：基础特征**
- 从最简单的二进制占用开始
- 逐步添加时间特征和时间编码
- 评估时间信息的重要性

**阶段2（Exp 3-4）：空间特征增强**
- 引入精确GPS坐标，替换二进制占用
- 添加工程特征（距离、动量）
- 评估空间信息的贡献

**阶段3（Exp 5）：消融研究**
- 移除Time2Vec评估其重要性
- 对比线性编码和Time2Vec的效果

**阶段4（Exp 6-7）：扩展研究**
- 分别测试速度和角度特征
- 评估运动学特征的额外价值
