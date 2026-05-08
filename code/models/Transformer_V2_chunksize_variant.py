"""
Transformer_V2_regressive Chunk Size Variant

Inherits from main model, controls prediction_step_length via environment variable.
Used for comparing performance with different chunk sizes.
"""

import os
import json
import torch

from .Transformer_V2_regressive import Transformer_V2_regressive


class Transformer_V2_chunksize_variant(Transformer_V2_regressive):
    """
    Reads chunk_size config from CHUNK_SIZE_CONFIG environment variable.
    Only modifies prediction_step_length, all other params unchanged.
    """
    
    def __init__(
        self,
        future_unknown_feature_count,
        future_known_covariate_feature_count,
        input_dim_3,
        hidden_dim=10,
        classification_layers=1,
        positional_encoding="time2vec",
        add_day_feature=False,
        transformer_head_count=4,
        transformer_linear_dim=2048,
        transformer_layer_count=6,
        transformer_activiation_func="relu",
        transformer_layer_norm_first=False,
        transformer_dropout=0.1,
        use_combined_loss=False,
        secondary_loss_func=None,
        secondary_loss_weight=0.5,
        training_mode="auto-regressive",
        change_to_auto_regression=-1,
        prediction_step_length=(0, 26),
        prediction_total_length=1,
        use_mask="custom step",
        pos_weight=1,
        empty_slot_value=-1,
        use_optimizer="AdamW",
        optimizer_beta1=None,
        optimizer_beta2=None,
        weight_decay=None,
        fixed_learning_rate=0.001,
        log_LR=True,
        use_LR_scheduler=True,
        LR_scheduler_min=0.000000175,
        LR_scheduler_max=0.00009,
        LR_scheduler_convergence=0.000016,
        LR_increase_phase_percentage=0.05,
    ):
        # Read chunk_size from environment variable
        config_str = os.environ.get("CHUNK_SIZE_CONFIG", "{}")
        config = json.loads(config_str)
        chunk_size = config.get("chunk_size", 26)
        
        # Convert to prediction_step_length format (days, timeslots)
        prediction_step_length = (0, chunk_size)
        
        print(f"[Chunk Size Variant] chunk_size={chunk_size}, prediction_step_length={prediction_step_length}")
        
        if secondary_loss_func is None:
            secondary_loss_func = torch.nn.MSELoss
        
        super().__init__(
            future_unknown_feature_count=future_unknown_feature_count,
            future_known_covariate_feature_count=future_known_covariate_feature_count,
            input_dim_3=input_dim_3,
            hidden_dim=hidden_dim,
            classification_layers=classification_layers,
            positional_encoding=positional_encoding,
            add_day_feature=add_day_feature,
            transformer_head_count=transformer_head_count,
            transformer_linear_dim=transformer_linear_dim,
            transformer_layer_count=transformer_layer_count,
            transformer_activiation_func=transformer_activiation_func,
            transformer_layer_norm_first=transformer_layer_norm_first,
            transformer_dropout=transformer_dropout,
            use_combined_loss=use_combined_loss,
            secondary_loss_func=secondary_loss_func,
            secondary_loss_weight=secondary_loss_weight,
            training_mode=training_mode,
            change_to_auto_regression=change_to_auto_regression,
            prediction_step_length=prediction_step_length,
            prediction_total_length=prediction_total_length,
            use_mask=use_mask,
            pos_weight=pos_weight,
            empty_slot_value=empty_slot_value,
            use_optimizer=use_optimizer,
            optimizer_beta1=optimizer_beta1,
            optimizer_beta2=optimizer_beta2,
            weight_decay=weight_decay,
            fixed_learning_rate=fixed_learning_rate,
            log_LR=log_LR,
            use_LR_scheduler=use_LR_scheduler,
            LR_scheduler_min=LR_scheduler_min,
            LR_scheduler_max=LR_scheduler_max,
            LR_scheduler_convergence=LR_scheduler_convergence,
            LR_increase_phase_percentage=LR_increase_phase_percentage,
        )
        
        self.hparams["chunk_size"] = chunk_size
        self.chunk_size = chunk_size
