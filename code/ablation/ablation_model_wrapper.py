"""
Ablation Study Model Wrapper
Dynamically sets model parameters based on experiment configuration.
Note: This file should be copied to the models/ directory and renamed to ablation_transformer_wrapper.py
Class name must match filename (lowercase, underscore separated)
"""

import os
import json
from models.Transformer_V2_regressive import Transformer_V2_regressive


class ablation_transformer_wrapper(Transformer_V2_regressive):
    """
    Ablation study model wrapper.
    Automatically sets positional_encoding and other parameters based on environment variable config.
    Class name must match filename: ablation_transformer_wrapper
    """
    
    def __init__(self, *args, **kwargs):
        # Read model config from environment variable
        model_config_str = os.environ.get("ABLATION_MODEL_CONFIG", "{}")
        model_config = json.loads(model_config_str) if model_config_str else {}
        
        # Debug info: print config (only for development)
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] AblationTransformerWrapper: loaded model config: {model_config}")
        
        # Apply config to kwargs
        if "positional_encoding" in model_config:
            # Handle None value (when positional_encoding is None)
            if model_config["positional_encoding"] == "None" or model_config["positional_encoding"] is None:
                kwargs["positional_encoding"] = None
            else:
                kwargs["positional_encoding"] = model_config["positional_encoding"]
        
        # Call parent class initialization
        super().__init__(*args, **kwargs)
