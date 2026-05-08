# 文件同步说明

## 问题说明

`presence_prediction` 系统从 `data/` 和 `models/` 目录加载数据处理器和模型，而不是从 `ablation/` 目录。
因此，修复后的文件需要同步到正确的位置。

## 同步步骤

### 方法1：手动复制（推荐）

1. **复制数据处理器**：
   ```bash
   cp ablation/ablation_data_procurer.py data/ablation_data_procurer.py
   ```

2. **复制模型包装器**：
   ```bash
   cp ablation/ablation_model_wrapper.py models/ablation_transformer_wrapper.py
   ```
   注意：文件名必须是小写下划线格式：`ablation_transformer_wrapper.py`

### 方法2：使用同步脚本

运行以下Python脚本来同步文件：

```python
import shutil
import os

# 同步数据处理器
shutil.copy(
    "ablation/ablation_data_procurer.py",
    "data/ablation_data_procurer.py"
)

# 同步模型包装器（注意文件名）
shutil.copy(
    "ablation/ablation_model_wrapper.py",
    "models/ablation_transformer_wrapper.py"
)

print("文件同步完成！")
```

## 主要修复内容

1. **数据返回格式**：确保 `_process_user_with_features` 返回元组 `(train_dataset, val_dataset)` 而不是列表
2. **特征过滤逻辑**：添加了更稳健的边界检查和维度验证
3. **二进制特征处理**：修复了 Experiment 0 的二进制特征创建逻辑
4. **类名匹配**：确保模型包装器的类名与文件名匹配（`ablation_transformer_wrapper`）
5. **环境变量处理**：改进了JSON解析和None值处理
6. **调试支持**：添加了可选的调试模式（设置环境变量 `ABLATION_DEBUG=true`）

## 环境问题诊断

如果仍然遇到问题，可以启用调试模式：

```bash
export ABLATION_DEBUG=true
python ablation/ablation_study.py
```

这将打印详细的配置信息和处理过程，帮助诊断问题。

## 验证

同步后，可以运行以下命令验证文件是否正确：

```python
# 验证数据处理器
from data.ablation_data_procurer import ablation_data_procurer
print("数据处理器加载成功")

# 验证模型包装器
from models.ablation_transformer_wrapper import ablation_transformer_wrapper
print("模型包装器加载成功")
```
