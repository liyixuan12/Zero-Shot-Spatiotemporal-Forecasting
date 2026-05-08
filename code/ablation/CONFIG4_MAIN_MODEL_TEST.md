# Config 4 主模型配置测试说明

## 目的

验证 `data_procurer` 差异（`json_file_procurer` vs `ablation_data_procurer`）是否是导致 Ablation Experiment 4 与主模型结果不一致的根本原因。

## 问题背景

当前 Ablation Experiment 4 的结果与主模型存在显著差异：

| 指标 | Ablation Exp 4 | 主模型 | 差距 |
|------|---------------|--------|------|
| Accuracy | 76.27% | 81.77% | -5.5% |
| Precision | 69.52% | 74.32% | -4.8% |

## 修改内容

### 1. `ablation_study.py` 修改

为 Experiment 4 添加特殊处理，使其直接使用主模型的配置：

```python
# 在 run_training() 方法中
if self.experiment_id == 4:
    print("[INFO] Experiment 4: Using main model configuration")
    pp = presence_prediction(
        model_file="Transformer_V2_regressive",      # 直接使用主模型
        data_procurer_file="json_file_procurer",     # 使用主模型的 data procurer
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
else:
    # 其他实验继续使用 ablation_data_procurer
    ...
```

同样的修改也应用到 `run_evaluation()` 方法。

### 2. `ablation_data_procurer.py` 增强

添加 Tensor 一致性验证代码，用于检测 tensor 重建是否引入差异：

```python
# 在 _filter_features() 方法的最后
if (features_config.get("use_gps", False) and 
    features_config.get("use_distance", False) and 
    features_config.get("use_minute", False) and
    not features_config.get("use_binary", False) and
    not features_config.get("use_momentum", False)):
    # 验证重建后的 tensor 是否与原始一致
    if torch.allclose(new_x_traj, x_traj[:, :, :4], atol=1e-7):
        print(f"[VERIFY] Tensor reconstruction is identical")
    else:
        max_diff = torch.max(torch.abs(new_x_traj - x_traj[:, :, :4])).item()
        print(f"[WARNING] Tensor differs! Max diff: {max_diff}")
```

## 使用方法

### 方法 1：运行测试脚本

```bash
cd /Users/qili/Downloads/Code_0122
python ablation/test_config4_main_model.py
```

这个脚本会：
1. 运行 Config 4 使用主模型配置
2. 训练并评估模型
3. 对比结果与主模型和之前的 Ablation Exp 4
4. 输出详细的分析结论

### 方法 2：在 ablation_study.py 中单独运行 Experiment 4

```bash
cd /Users/qili/Downloads/Code_0122
python ablation/ablation_study.py
# 选择 "2. Run single experiment"
# 输入 experiment ID: 4
```

### 方法 3：在完整的 ablation study 中运行

```bash
cd /Users/qili/Downloads/Code_0122
python ablation/ablation_study.py
# 选择 "1. Run all experiments" 或 "3. Run multiple experiments"
```

## 预期结果

### 情况 1：结果接近主模型（理想情况）

如果 Config 4 使用主模型配置后的结果接近主模型（Accuracy ~81.77%, Precision ~74.32%），则：

**结论**：`data_procurer` 差异是导致之前结果不一致的主要原因。

**原因**：
- `ablation_data_procurer` 的 `_filter_features()` 在重建 tensor 时引入了差异
- 或者之前的 GPS 相对坐标和 minute 特征缺失问题

**建议**：
- Config 4 继续使用 `json_file_procurer` 以确保与主模型完全一致
- 其他实验（0-3, 5-7）继续使用 `ablation_data_procurer` 进行特征选择

### 情况 2：结果仍有差异

如果结果仍与主模型有明显差异，则：

**结论**：除了 `data_procurer` 外，还有其他因素影响结果。

**可能原因**：
1. **评估方法差异**：
   - 主模型：batch 级平均（PyTorch Lightning 自动计算）
   - Ablation：全局一次性计算（`_compute_detailed_metrics`）

2. **随机种子和初始化**：
   - 模型权重初始化的随机性
   - 数据 shuffle 的随机性

3. **训练过程差异**：
   - 数值稳定性
   - 优化器状态

**建议**：
- 检查评估方法是否一致
- 确保随机种子设置相同
- 增加训练轮数（epochs）以减少随机性影响

## 验证清单

- [ ] Config 4 使用主模型配置（`json_file_procurer` + `Transformer_V2_regressive`）
- [ ] 其他实验（0-3, 5-7）继续使用 `ablation_data_procurer`
- [ ] Tensor 一致性验证代码已添加
- [ ] 测试脚本可以正常运行
- [ ] 结果已对比分析

## 文件修改列表

1. `ablation/ablation_study.py`
   - `run_training()` 方法：添加 Experiment 4 特殊处理
   - `run_evaluation()` 方法：添加 Experiment 4 特殊处理

2. `ablation/ablation_data_procurer.py`
   - `_filter_features()` 方法：添加 Tensor 一致性验证

3. 新增文件：
   - `ablation/test_config4_main_model.py`：测试脚本
   - `ablation/CONFIG4_MAIN_MODEL_TEST.md`：本说明文档

## 回退方法

如果需要恢复到之前的行为（Config 4 使用 `ablation_data_procurer`），只需：

1. 在 `ablation_study.py` 中删除 `if self.experiment_id == 4:` 的特殊处理
2. 或者临时修改实验 ID（如将 Config 4 改为 Config 8）

## 联系信息

如有问题，请查看：
- 主模型训练脚本：`Example_Regressive_Transformer_v2.py`
- 主模型配置：`models/Transformer_V2_regressive.py`
- 数据处理：`data/json_file_procurer.py` → `data/dynamic_multiuser.py`
