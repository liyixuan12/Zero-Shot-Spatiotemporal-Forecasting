# 实施总结：Config 4 主模型配置验证

## 实施日期
2026-01-26

## 实施目的
验证 `data_procurer` 差异（`json_file_procurer` vs `ablation_data_procurer`）是否是导致 Ablation Experiment 4 与主模型结果不一致的根本原因。

## 背景问题

### 结果差异
| 指标 | Ablation Exp 4 | 主模型 | 差距 |
|------|---------------|--------|------|
| Accuracy | 76.27% | 81.77% | **-5.5%** |
| Precision | 69.52% | 74.32% | **-4.8%** |

### 已识别的差异点
1. **GPS 坐标处理**：相对坐标 vs 绝对坐标（已修复）
2. **minute 特征**：配置存在但未处理（已修复）
3. **data_procurer**：`ablation_data_procurer` vs `json_file_procurer`（本次验证重点）

## 实施内容

### 1. 修改 `ablation/ablation_study.py`

#### 修改位置 1：`run_training()` 方法

**修改前**：
```python
def run_training(self):
    # 所有实验都使用 ablation_data_procurer
    self._apply_feature_config()
    self._apply_model_config()
    
    model_config = self.config.get("model", {})
    use_wrapper = "positional_encoding" in model_config
    model_file = "ablation_transformer_wrapper" if use_wrapper else "Transformer_V2_regressive"
    pp = presence_prediction(
        model_file=model_file,
        data_procurer_file="ablation_data_procurer",
        ...
    )
```

**修改后**：
```python
def run_training(self):
    # Experiment 4 特殊处理：使用主模型配置
    if self.experiment_id == 4:
        print("[INFO] Experiment 4: Using main model configuration")
        pp = presence_prediction(
            model_file="Transformer_V2_regressive",      # 主模型
            data_procurer_file="json_file_procurer",     # 主模型的 data procurer
            ...
        )
    else:
        # 其他实验继续使用 ablation_data_procurer
        self._apply_feature_config()
        self._apply_model_config()
        ...
```

#### 修改位置 2：`run_evaluation()` 方法

同样的逻辑应用到评估方法，确保训练和评估使用相同的配置。

### 2. 增强 `ablation/ablation_data_procurer.py`

#### 添加 Tensor 一致性验证

在 `_filter_features()` 方法末尾添加验证代码：

```python
# 验证 Tensor 一致性
if (features_config.get("use_gps", False) and 
    features_config.get("use_distance", False) and 
    features_config.get("use_minute", False) and
    not features_config.get("use_binary", False) and
    not features_config.get("use_momentum", False) and
    not features_config.get("use_velocity", False) and
    not features_config.get("use_angular", False)):
    # 所有 4 个主要特征都保留，应该与原始 x_traj[:, :, :4] 一致
    if x_traj.shape[-1] >= 4:
        if torch.allclose(new_x_traj, x_traj[:, :, :4], atol=1e-7):
            print(f"[VERIFY] Tensor reconstruction is identical")
        else:
            max_diff = torch.max(torch.abs(new_x_traj - x_traj[:, :, :4])).item()
            print(f"[WARNING] Tensor differs! Max diff: {max_diff}")
```

**目的**：检测 tensor 重建过程是否引入数值差异。

### 3. 创建测试脚本

#### `ablation/test_config4_main_model.py`

功能：
- 单独运行 Config 4 使用主模型配置
- 自动对比结果与主模型和之前的 Ablation Exp 4
- 输出详细的分析结论

使用方法：
```bash
cd /Users/qili/Downloads/Code_0122
python ablation/test_config4_main_model.py
```

### 4. 创建文档

- `CONFIG4_MAIN_MODEL_TEST.md`：详细说明文档
- `IMPLEMENTATION_SUMMARY.md`：本总结文档

## 技术细节

### Config 4 配置对比

| 配置项 | 修改前 | 修改后 |
|--------|--------|--------|
| model_file | `ablation_transformer_wrapper` | `Transformer_V2_regressive` |
| data_procurer_file | `ablation_data_procurer` | `json_file_procurer` |
| 其他参数 | 相同 | 相同 |

### 数据处理流程对比

**主模型流程**：
```
json_file_procurer → dynamic_multiuser._process() 
→ data_processing_util.process_user() 
→ 直接返回 TensorDataset
```

**Ablation 流程（修改前）**：
```
ablation_data_procurer._process() 
→ data_processing_util.process_user() 
→ _filter_features() 重建 tensor
→ 返回新的 TensorDataset
```

**Ablation 流程（Config 4 修改后）**：
```
json_file_procurer → dynamic_multiuser._process() 
→ data_processing_util.process_user() 
→ 直接返回 TensorDataset
（与主模型完全相同）
```

## 验证方法

### 步骤 1：运行测试
```bash
python ablation/test_config4_main_model.py
```

### 步骤 2：分析结果

**情况 A：结果接近主模型（Accuracy ~81.77%, Precision ~74.32%）**
- **结论**：data_procurer 差异是主要原因
- **行动**：Config 4 继续使用 `json_file_procurer`

**情况 B：结果仍有明显差异**
- **结论**：还有其他因素影响（评估方法、随机种子等）
- **行动**：进一步调查其他差异点

## 影响范围

### 受影响的实验
- **Experiment 4**：现在使用主模型配置

### 不受影响的实验
- **Experiments 0-3, 5-7**：继续使用 `ablation_data_procurer` 进行特征选择

## 回退方案

如需回退到之前的行为：

1. 删除 `ablation_study.py` 中的 `if self.experiment_id == 4:` 特殊处理
2. 或者注释掉相关代码块

## 文件清单

### 修改的文件
1. `ablation/ablation_study.py`
   - 修改 `run_training()` 方法（约 50 行）
   - 修改 `run_evaluation()` 方法（约 40 行）

2. `ablation/ablation_data_procurer.py`
   - 修改 `_filter_features()` 方法（添加验证代码，约 20 行）

### 新增的文件
1. `ablation/test_config4_main_model.py`（约 150 行）
2. `ablation/CONFIG4_MAIN_MODEL_TEST.md`（约 200 行）
3. `ablation/IMPLEMENTATION_SUMMARY.md`（本文件）

## 预期收益

1. **明确根本原因**：确认 data_procurer 差异是否是主要问题
2. **提高结果一致性**：如果验证成功，Config 4 结果应接近主模型
3. **改进实验设计**：为其他实验提供参考

## 风险评估

### 低风险
- 修改仅影响 Experiment 4
- 其他实验行为不变
- 可以轻松回退

### 注意事项
- 需要重新训练 Experiment 4
- 训练时间约 50 epochs（根据配置）
- 确保有足够的计算资源

## 后续步骤

1. **立即执行**：运行测试脚本验证结果
2. **分析结果**：对比与主模型的差异
3. **文档更新**：根据验证结果更新实验报告
4. **决策**：
   - 如果成功：保留修改，更新其他相关文档
   - 如果失败：调查其他差异点（评估方法、随机种子等）

## 联系人
- 实施者：AI Assistant
- 审核者：待定
- 日期：2026-01-26

## 附录

### 主模型参考配置
```python
# Example_Regressive_Transformer_v2.py
test_presence_prediction = presence_prediction(
    model_file="Transformer_V2_regressive",
    data_procurer_file="json_file_procurer",
    data_storage_filename="imputed_54users_filtered.json",
    data_from_storage=True,
    batch_size=10,
    sequence_size=[16],
    stride_size=1,
    logging_mode="full",
    extrapolation="none",
    epochs=50,
    split=20,
)
```

### Config 4 特征配置
```python
4: {
    "description": "Exp 3 + distance [Best config]",
    "features": {
        "use_binary": False,
        "use_timeslot": True,
        "use_temporal": True,
        "use_gps": True,
        "use_distance": True,
        "use_minute": True,
        "use_velocity": False,
        "use_angular": False,
    },
    "model": {
        "positional_encoding": "time2vec",
    },
    "batch_size": 10,
    "sequence_size": [16],
    "stride_size": 1,
    "epochs": 50,
    "split": 20,
}
```
