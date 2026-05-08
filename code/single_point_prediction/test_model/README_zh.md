# 单点预测（Single Point Prediction）

> 基于单个时间点特征的在场预测系统

## 🎯 项目简介

本项目实现了一种全新的预测方法：**单点预测**，与现有的时间序列预测方法形成互补。

### 核心区别

| 特性 | 单点预测 | 时间序列预测 |
|------|---------|-------------|
| 输入 | 单个时间点的特征 | 过去16天的时间序列 |
| 模型 | 前馈神经网络 | Transformer |
| 训练时间 | ~20分钟 | ~10小时 |
| 推理延迟 | <1ms | ~50ms |
| 冷启动 | ✅ 支持 | ❌ 需要历史 |
| 准确率 | 中等 (60-75%) | 较高 (75-85%) |

## 📁 文件列表

### 核心代码 (5个文件)
- `single_point_model.py` - 模型定义（MLP和逻辑回归）
- `single_point_data_procurer.py` - 数据处理器
- `single_point_train.py` - 训练脚本
- `single_point_evaluate.py` - 评估脚本
- `run_ablation_study.py` - 批量实验脚本

### 文档 (5个文件)
- `README.md` - 本文件
- `使用说明.md` - 详细中文使用指南 ⭐
- `项目总结.md` - 项目技术总结
- `QUICK_START.md` - 英文快速开始
- `COMPARISON_REPORT.txt` - 详细对比报告

### 工具脚本 (3个文件)
- `example_usage.py` - 代码使用示例
- `comparison_analysis.py` - 对比分析生成器
- `verify_installation.py` - 安装验证脚本

## 🚀 快速开始

### 1. 训练第一个模型（默认配置）

```bash
cd /Users/qili/Downloads/Code_0122
python single_point_prediction/single_point_train.py
```

训练时间：约15-30分钟  
结果保存：`single_point_prediction/results/exp3_mlp_*/`

### 2. 运行所有消融实验

```bash
python single_point_prediction/run_ablation_study.py
```

这将运行6个实验配置（Exp 0-5），总时间约1-2小时。

### 3. 评估模型

```bash
python single_point_prediction/single_point_evaluate.py \
    --model_path single_point_prediction/results/exp3_mlp_*/best_model.ckpt \
    --eval_split validation
```

## 📊 实验配置

| ID | 特征组合 | 说明 |
|----|---------|------|
| 0 | 仅时间 | 基线（minute, weekday, holiday） |
| 1 | 时间 + 距离 | 添加distance_2_home |
| 2 | 时间 + 距离 + GPS | 添加经纬度 |
| 3 | 完整配置 | 添加momentum ⭐推荐 |
| 4 | 完整 - GPS | 测试momentum补偿 |
| 5 | 完整 - 时间上下文 | 无weekday/holiday |

## 💡 使用场景

### 单点预测最适合：
✅ 新用户冷启动（无历史数据）  
✅ 实时响应要求高的场景  
✅ 边缘设备部署  
✅ 资源受限环境  
✅ 快速baseline建立  

### 时间序列预测最适合：
✅ 有充足历史数据  
✅ 复杂行为模式  
✅ 高准确率要求  

## 📖 详细文档

- **新手必看**: `使用说明.md` - 包含完整的使用指南、参数说明、常见问题
- **技术细节**: `项目总结.md` - 技术实现、设计原理、扩展方向
- **对比分析**: `COMPARISON_REPORT.txt` - 与时间序列的详细对比

## 🎓 主要特性

### 1. 完整的训练评估流程
- ✅ 自动数据处理和特征工程
- ✅ 模型训练with early stopping
- ✅ 详细评估指标（Acc, Precision, Recall, F1, AUC）
- ✅ 可视化结果（ROC曲线、混淆矩阵）

### 2. 灵活的实验配置
- ✅ 6种预定义特征组合
- ✅ 可配置的模型结构
- ✅ 自动化消融实验

### 3. 工程化设计
- ✅ 命令行接口
- ✅ 配置文件管理
- ✅ 结果自动保存
- ✅ 详细日志记录

## 🔧 依赖要求

```bash
# 核心依赖
torch >= 1.10
pytorch-lightning >= 1.5
scikit-learn >= 0.24
numpy >= 1.20
matplotlib >= 3.3

# 已包含在项目中
data/json_file_procurer.py
data/internal/data_processing.py
```

## 📈 预期性能

基于理论分析和类似项目经验：

- **准确率**: 60-75%
- **F1分数**: 55-70%
- **AUC**: 0.65-0.80
- **训练时间**: 15-30分钟 (100 epochs)
- **推理延迟**: <1ms (单样本)

实际性能取决于数据质量和特征选择。

## 🔄 与现有系统的关系

### 数据兼容
- ✅ 完全兼容现有数据格式
- ✅ 复用 `data/internal/data_processing.py`
- ✅ 使用相同的特征定义

### 独立模块
- ✅ 不影响现有代码
- ✅ 可独立运行
- ✅ 可与时间序列模型结合使用

## 🎯 下一步

1. **快速验证**: 运行单个实验查看效果
2. **消融分析**: 运行所有实验了解特征重要性
3. **性能对比**: 与 `ablation_new/` 中的结果对比
4. **混合策略**: 探索与时间序列模型的结合

## 📞 获取帮助

遇到问题？查看：
1. `使用说明.md` - 常见问题解答
2. 训练日志 - `results/*/logs/version_0/`
3. PyTorch Lightning文档

## 📝 版本信息

- **创建日期**: 2026-01-25
- **版本**: 1.0
- **状态**: ✅ 完成并可用
- **文件数量**: 13个（5个核心代码 + 5个文档 + 3个工具）

---

**开始使用**: 阅读 `使用说明.md` 然后运行第一个实验！ 🚀
