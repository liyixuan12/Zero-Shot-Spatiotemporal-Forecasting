"""
新消融实验数据处理器 - 放在 data 目录下供 presence_prediction 调用
这是一个转发模块，实际实现在 ablation_new/ablation_data_procurer.py
"""

# 导入实际实现
import sys
import os

# 添加 ablation_new 目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "ablation_new"))

# 从 ablation_new 导入实际的数据处理器类
from ablation_data_procurer import ablation_new_data_procurer

# 重新导出，使 presence_prediction 可以找到它
__all__ = ['ablation_new_data_procurer']
