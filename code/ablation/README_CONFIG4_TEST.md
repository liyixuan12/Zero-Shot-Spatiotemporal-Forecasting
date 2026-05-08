# Config 4 主模型配置测试 - 使用指南

## 快速开始

### 1. 验证修改是否正确
```bash
cd /Users/qili/Downloads/Code_0122
python -c "
import os
files = ['ablation/ablation_study.py', 'ablation/test_config4_main_model.py']
for f in files:
    print('✓' if os.path.exists(f) else '✗', f)
"
```

### 2. 运行 Config 4 测试
```bash
cd /Users/qili/Downloads/Code_0122
python ablation/test_config4_main_model.py
```

### 3. 或者在完整 ablation study 中运行
```bash
cd /Users/qili/Downloads/Code_0122
python ablation/ablation_study.py
# 选择 "2. Run single experiment"
# 输入: 4
```

## 修改说明

### 核心修改
1. **Experiment 4 现在使用主模型配置**
   - `model_file`: `Transformer_V2_regressive`（而非 `ablation_transformer_wrapper`）
   - `data_procurer_file`: `json_file_procurer`（而非 `ablation_data_procurer`）

2. **其他实验（0-3, 5-7）保持不变**
   - 继续使用 `ablation_data_procurer` 进行特征选择

### 为什么这样修改？

**问题**：Ablation Exp 4 结果与主模型差异显著
- Ablation: Accuracy 76.27%, Precision 69.52%
- 主模型: Accuracy 81.77%, Precision 74.32%
- 差距: -5.5% / -4.8%

**假设**：`data_procurer` 差异可能是主要原因
- `ablation_data_procurer` 在 `_filter_features()` 中重建 tensor
- 可能引入数值差异或内存布局变化

**验证方法**：让 Config 4 直接使用主模型的配置
- 如果结果接近主模型 → 证明 data_procurer 是主要问题
- 如果仍有差异 → 需要调查其他因素

## 预期结果

### 成功情况（理想）
```
Config 4 (使用主模型配置) 的结果:
  Accuracy:  ~81.77%  (接近主模型)
  Precision: ~74.32%  (接近主模型)

[CONCLUSION]
  ✓ 结果与主模型非常接近！
  ✓ 这证明 data_procurer 差异是导致之前结果不一致的主要原因
```

### 部分改善情况
```
Config 4 (使用主模型配置) 的结果:
  Accuracy:  ~79%  (介于之间)
  Precision: ~72%  (介于之间)

[CONCLUSION]
  ✓ 结果明显优于之前的 Ablation Exp 4
  ✓ 这说明使用主模型的 data_procurer 确实有显著改善
  ⚠ 但仍与主模型有一定差异，可能还有其他因素
```

### 无改善情况
```
Config 4 (使用主模型配置) 的结果:
  Accuracy:  ~76%  (与之前相同)
  Precision: ~69%  (与之前相同)

[CONCLUSION]
  ⚠ 结果与之前的 Ablation Exp 4 相似
  ⚠ data_procurer 不是主要问题
  ⚠ 需要调查其他因素：评估方法、随机种子、训练过程等
```

## 文件说明

### 修改的文件
1. **`ablation/ablation_study.py`**
   - 添加 Experiment 4 特殊处理逻辑
   - 影响：`run_training()` 和 `run_evaluation()` 方法

2. **`ablation/ablation_data_procurer.py`**
   - 添加 Tensor 一致性验证代码
   - 影响：`_filter_features()` 方法

### 新增的文件
1. **`ablation/test_config4_main_model.py`**
   - 独立测试脚本
   - 用途：单独运行 Config 4 并分析结果

2. **`ablation/CONFIG4_MAIN_MODEL_TEST.md`**
   - 详细技术文档
   - 包含：背景、实施细节、验证方法

3. **`ablation/IMPLEMENTATION_SUMMARY.md`**
   - 实施总结文档
   - 包含：修改内容、技术细节、后续步骤

4. **`ablation/README_CONFIG4_TEST.md`**
   - 本文件，使用指南

5. **`ablation/verify_modifications.py`**
   - 验证脚本
   - 用途：检查所有修改是否正确实施

## 常见问题

### Q1: 为什么只修改 Experiment 4？
A: 因为 Config 4 应该与主模型完全一致（相同的特征配置）。其他实验需要使用不同的特征组合，所以继续使用 `ablation_data_procurer`。

### Q2: 如果我想让其他实验也使用主模型配置怎么办？
A: 修改 `ablation_study.py` 中的条件判断：
```python
if self.experiment_id in [3, 4, 5]:  # 多个实验
    # 使用主模型配置
```

### Q3: 如何回退到之前的行为？
A: 在 `ablation_study.py` 中注释掉特殊处理：
```python
# if self.experiment_id == 4:
#     # 使用主模型配置
#     ...
# else:
    # 原来的逻辑
    self._apply_feature_config()
    ...
```

### Q4: 测试需要多长时间？
A: 取决于 epochs 设置：
- 当前配置：50 epochs
- 预计时间：根据硬件不同，可能需要几小时到一天

### Q5: 可以减少 epochs 来快速测试吗？
A: 可以，但结果可能不准确。建议：
- 快速测试：5-10 epochs（仅验证代码运行）
- 正式验证：50 epochs（与主模型一致）
- 完整训练：800 epochs（主模型默认值）

## 下一步行动

### 立即执行
1. ✓ 验证修改正确性（已完成）
2. → **运行测试脚本**
   ```bash
   python ablation/test_config4_main_model.py
   ```

### 分析结果后
3. 根据结果决定：
   - **如果成功**：更新文档，保留修改
   - **如果失败**：调查其他差异点

### 可选的深入分析
4. 对比评估方法
5. 检查随机种子设置
6. 分析训练过程的数值稳定性

## 技术支持

### 相关文档
- `CONFIG4_MAIN_MODEL_TEST.md` - 详细技术文档
- `IMPLEMENTATION_SUMMARY.md` - 实施总结
- `Example_Regressive_Transformer_v2.py` - 主模型训练脚本

### 关键代码位置
- 主模型配置：`Example_Regressive_Transformer_v2.py` line 9-23
- Experiment 4 特殊处理：`ablation_study.py` line 36-48
- Tensor 验证：`ablation_data_procurer.py` line 239-262

### 调试技巧
1. 启用调试模式：
   ```bash
   export ABLATION_DEBUG=True
   python ablation/test_config4_main_model.py
   ```

2. 检查 Tensor 一致性输出：
   ```
   [VERIFY] Tensor reconstruction is identical
   ```
   或
   ```
   [WARNING] Tensor differs! Max diff: X.XXX
   ```

## 总结

这次修改的核心目标是：**通过让 Config 4 使用主模型的完全相同配置，验证 data_procurer 差异是否是导致结果不一致的根本原因。**

如果验证成功，我们就找到了问题的根源；如果失败，我们可以排除这个因素，继续调查其他可能的原因。

**现在，请运行测试脚本开始验证！**

```bash
cd /Users/qili/Downloads/Code_0122
python ablation/test_config4_main_model.py
```
