"""
消融实验模型包装器
根据实验配置动态设置模型参数
注意：此文件应复制到 models/ 目录下，并重命名为 ablation_transformer_wrapper.py
类名必须与文件名匹配（小写，下划线分隔）

模型参数规范（与主模型一致）：
- hidden_dim: 64
- transformer_linear_dim: 512
- transformer_layer_count: 4
"""

import os
import json
from models.Transformer_V2_regressive import Transformer_V2_regressive


class ablation_transformer_wrapper(Transformer_V2_regressive):
    """
    消融实验模型包装器
    根据环境变量中的配置自动设置positional_encoding等参数
    类名必须与文件名匹配：ablation_transformer_wrapper
    
    支持的模型配置参数：
    - positional_encoding: 位置编码类型 (time2vec, polar, linear, None)
    - hidden_dim: 隐藏层维度 (默认64)
    - transformer_linear_dim: Transformer前馈网络维度 (默认512)
    - transformer_layer_count: Transformer层数 (默认4)
    - prediction_total_length: 预测horizon长度，单位天 (默认1)
    """
    
    def __init__(self, *args, **kwargs):
        # 从环境变量读取模型配置
        model_config_str = os.environ.get("ABLATION_MODEL_CONFIG", "{}")
        model_config = json.loads(model_config_str) if model_config_str else {}
        
        # 调试信息：打印配置（仅在开发时使用）
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] AblationTransformerWrapper: 读取到模型配置: {model_config}")
        
        # 应用 positional_encoding 配置
        if "positional_encoding" in model_config:
            # 处理None值（当positional_encoding为None时）
            if model_config["positional_encoding"] == "None" or model_config["positional_encoding"] is None:
                kwargs["positional_encoding"] = None
            else:
                kwargs["positional_encoding"] = model_config["positional_encoding"]
        
        # 应用 hidden_dim 配置（默认64，与主模型规范一致）
        if "hidden_dim" in model_config:
            kwargs["hidden_dim"] = model_config["hidden_dim"]
        elif "hidden_dim" not in kwargs:
            kwargs["hidden_dim"] = 64  # 默认值与主模型规范一致
        
        # 应用 transformer_linear_dim 配置（默认512，与主模型规范一致）
        if "transformer_linear_dim" in model_config:
            kwargs["transformer_linear_dim"] = model_config["transformer_linear_dim"]
        elif "transformer_linear_dim" not in kwargs:
            kwargs["transformer_linear_dim"] = 512  # 默认值与主模型规范一致
        
        # 应用 transformer_layer_count 配置（默认4，与主模型规范一致）
        if "transformer_layer_count" in model_config:
            kwargs["transformer_layer_count"] = model_config["transformer_layer_count"]
        elif "transformer_layer_count" not in kwargs:
            kwargs["transformer_layer_count"] = 4  # 默认值与主模型规范一致
        
        # 应用 prediction_total_length 配置（预测 horizon，单位：天，默认1）
        if "prediction_total_length" in model_config:
            kwargs["prediction_total_length"] = model_config["prediction_total_length"]
        
        # 调试信息：打印最终参数
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] AblationTransformerWrapper: 最终参数 hidden_dim={kwargs.get('hidden_dim')}, "
                  f"transformer_linear_dim={kwargs.get('transformer_linear_dim')}, "
                  f"transformer_layer_count={kwargs.get('transformer_layer_count')}, "
                  f"prediction_total_length={kwargs.get('prediction_total_length', 'default(1)')}")
        
        # 调用父类初始化
        super().__init__(*args, **kwargs)
