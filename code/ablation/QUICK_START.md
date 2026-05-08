# 消融实验快速开始指南

## 问题已修复 ✅

根据论文要求，代码已经修正为**渐进式添加特征**的方式。

## 修复内容总结

### 1. 实验配置调整
- ✅ Exp 0-2: 从二进制特征开始，逐步添加时间特征和Time2Vec
- ✅ Exp 3: 引入GPS坐标（替换二进制）
- ✅ Exp 4: 添加距离和动量特征（推荐配置）
- ✅ Exp 5: 消融Time2Vec
- ✅ Exp 6-7: 分别添加速度和角度特征

### 2. 数据处理逻辑重构
- ✅ 修复二进制特征计算（从距离<50米判断是否在家）
- ✅ 分离"二进制模式"和"GPS模式"
- ✅ 正确处理时间特征的添加

### 3. 评估指标确认
- ✅ 确认在验证集上评估（`evaluation_split="validation"`）
- ✅ 数据分割比例：80%训练 / 20%验证

---

## 快速测试（3步）

### 步骤1: 验证特征维度（推荐先做）

```bash
cd /Users/qili/Downloads/Code
python ablation/test_features.py
```

**选择选项2，输入0**，测试Experiment 0是否正确。

**预期输出：**
```
✅ 数据处理成功！
   - x_traj 形状: torch.Size([N, 96, 1]) (特征维度: 1)
   - x_additional 形状: torch.Size([N, 96, 1]) (特征维度: 1)
   
预期维度: x_traj=1, x_additional=1
✅ 维度验证通过！
```

### 步骤2: 运行单个实验

```bash
python ablation/ablation_study.py
```

选择选项2，输入0，运行Experiment 0的完整训练。

### 步骤3: 运行完整消融实验

```bash
python ablation/ablation_study.py
```

选择选项1，运行所有8个实验（需要较长时间）。

---

## 预期特征维度

| 实验 | x_traj | 说明 | x_additional |
|------|--------|------|--------------|
| 0 | 1 | 二进制占用 | 1 (timeslot) |
| 1 | 1 | 二进制占用 | 10 (时间特征) |
| 2 | 1 | 二进制占用 | 10 + Time2Vec |
| 3 | 2 | GPS坐标 | 10 + Time2Vec |
| 4 | 4 | GPS+距离+动量 | 10 + Time2Vec |
| 5 | 4 | 同Exp 4 | 10 + Linear |
| 6 | 5 | Exp 4 + 速度 | 10 + Time2Vec |
| 7 | 5 | Exp 4 + 角度 | 10 + Time2Vec |

---

## 如果测试失败

### 问题1: 找不到数据文件

**错误信息：** `FileNotFoundError: imputed_54users_filtered.json`

**解决方案：** 确保文件在正确位置
```bash
ls data/local_data/storage/imputed_54users_filtered.json
```

### 问题2: 维度不匹配

**错误信息：** `❌ 维度不匹配！`

**解决方案：** 
1. 确认代码已更新（查看 `ablation/CHANGES_2026.md`）
2. 启用调试模式查看详细信息：
```bash
export ABLATION_DEBUG=True
python ablation/test_features.py
```

### 问题3: 导入错误

**错误信息：** `ModuleNotFoundError` 或 `ImportError`

**解决方案：** 确保在正确的目录运行
```bash
cd /Users/qili/Downloads/Code  # 项目根目录
python ablation/test_features.py
```

---

## 调试技巧

### 启用详细日志
```bash
export ABLATION_DEBUG=True
python ablation/test_features.py
```

### 查看特征配置
在运行时会输出类似：
```
[DEBUG] ablation_data_procurer: 实验ID=0, 特征配置={"use_binary_only": True, ...}
[DEBUG] Exp 0 特征维度: x_traj=1, x_additional=1
```

---

## 完整文档

详细的修改说明请查看：
- `ablation/CHANGES_2026.md` - 完整修复说明
- `ablation/README.md` - 实验配置详情

---

## 下一步

测试通过后，可以：
1. 运行完整消融实验（大约需要数小时）
2. 分析结果文件 `ablation_results_YYYYMMDD_HHMMSS.json`
3. 比较不同实验的性能指标（Precision/Recall）
4. 绘制性能曲线图
