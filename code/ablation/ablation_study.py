"""
Ablation Study Script
Implements 8 different experiment configurations based on paper description,
evaluating the impact of various input features on model performance.
"""

import os
import sys
import json
import numpy as np
import torch
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Get project root directory and change to it (ensure relative paths work correctly)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

# Add project root to path
sys.path.insert(0, PROJECT_ROOT)

from presence_prediction import presence_prediction


class AblationExperiment:
    """Ablation experiment configuration class"""
    
    def __init__(self, experiment_id, description, config):
        self.experiment_id = experiment_id
        self.description = description
        self.config = config
    
    def run_training(self):
        """Run training"""
        print(f"\n{'='*80}")
        print(f"Starting Experiment {self.experiment_id}: {self.description}")
        print(f"{'='*80}\n")
        
        # Special handling for Experiment 4: Use main model's exact configuration
        if self.experiment_id == 4:
            print("[INFO] Experiment 4: Using main model configuration (json_file_procurer + Transformer_V2_regressive)")
            pp = presence_prediction(
                model_file="Transformer_V2_regressive",  # Direct main model
                data_procurer_file="json_file_procurer",  # Main model's data procurer
                data_storage_filename="imputed_54users_filtered.json",
                data_from_storage=True,
                batch_size=self.config.get("batch_size", 10),
                sequence_size=self.config.get("sequence_size", [16]),
                stride_size=self.config.get("stride_size", 1),
                logging_mode="full",
                extrapolation="none",
                epochs=self.config.get("epochs", 50),
                split=self.config.get("split", 20),
            )
        else:
            # Apply feature and model config to environment variables
            self._apply_feature_config()
            self._apply_model_config()
            
            # Create presence_prediction instance
            # Use custom data procurer and model wrapper
            # If model config has positional_encoding setting (including None), use wrapper
            model_config = self.config.get("model", {})
            use_wrapper = "positional_encoding" in model_config
            model_file = "ablation_transformer_wrapper" if use_wrapper else "Transformer_V2_regressive"
            pp = presence_prediction(
                model_file=model_file,
                data_procurer_file="ablation_data_procurer",  # Use ablation data procurer (must be in data directory)
                data_storage_filename="imputed_54users_filtered.json",
                data_from_storage=True,
                batch_size=self.config.get("batch_size", 10),
                sequence_size=self.config.get("sequence_size", [16]),
                stride_size=self.config.get("stride_size", 1),
                logging_mode="full",
                extrapolation="none",
                epochs=self.config.get("epochs", 50),
                split=self.config.get("split", 20),
            )
        
        # Run training
        pp.train()
        
        return pp
    
    def run_evaluation(self, version, pp_instance=None):
        """Run evaluation and return structured metrics"""
        print(f"\n{'='*80}")
        print(f"Evaluating Experiment {self.experiment_id}: {self.description}")
        print(f"{'='*80}\n")
        
        # Use passed instance or create new one
        if pp_instance is None:
            # Special handling for Experiment 4: Use main model's exact configuration
            if self.experiment_id == 4:
                print("[INFO] Experiment 4: Using main model configuration (json_file_procurer + Transformer_V2_regressive)")
                pp = presence_prediction(
                    model_file="Transformer_V2_regressive",  # Direct main model
                    data_procurer_file="json_file_procurer",  # Main model's data procurer
                    data_storage_filename="imputed_54users_filtered.json",
                    data_from_storage=True,
                    sequence_size=self.config.get("sequence_size", [16]),
                    stride_size=self.config.get("stride_size", 1),
                    extrapolation="none",
                    version=version,
                    split=self.config.get("split", 20),
                )
            else:
                # Apply feature and model config
                self._apply_feature_config()
                self._apply_model_config()
                
                model_config = self.config.get("model", {})
                use_wrapper = "positional_encoding" in model_config
                model_file = "ablation_transformer_wrapper" if use_wrapper else "Transformer_V2_regressive"
                pp = presence_prediction(
                    model_file=model_file,
                    data_procurer_file="ablation_data_procurer",
                    data_storage_filename="imputed_54users_filtered.json",
                    data_from_storage=True,
                    sequence_size=self.config.get("sequence_size", [16]),
                    stride_size=self.config.get("stride_size", 1),
                    extrapolation="none",
                    version=version,
                    split=self.config.get("split", 20),
                )
        else:
            pp = pp_instance
        
        # Compute detailed evaluation metrics
        metrics = self._compute_detailed_metrics(pp, evaluation_split="validation")
        
        return metrics
    
    def _compute_detailed_metrics(self, pp, evaluation_split="validation"):
        """
        Compute detailed evaluation metrics using both global and batch-averaged methods.
        
        This method provides two sets of metrics:
        1. Global calculation: Collects all predictions and labels, then computes metrics once.
           More stable and interpretable, recommended for final reporting.
        2. Batch-averaged calculation: Computes metrics per batch then averages.
           Same as PyTorch Lightning's default behavior during training.
        
        The comparison helps identify if performance differences are due to evaluation method.
        """
        import pytorch_lightning as pl
        from torch.utils.data import DataLoader, TensorDataset
        
        # Collect all predictions and labels (for global calculation)
        all_predictions = []
        all_labels = []
        
        # Collect per-batch metrics (for batch-averaged calculation)
        batch_accuracies = []
        batch_precisions = []
        batch_recalls = []
        batch_f1_scores = []
        batch_sample_counts = []  # Track sample count per batch for weighted average
        
        # Prepare model
        pp.model.to(pp.used_accelerator)
        pp.model.eval()
        
        # Get model's prediction length config
        prediction_total_length = getattr(pp.model, 'prediction_total_length', 1)
        sequence_size = self.config.get("sequence_size", [16])[0]
        batch_size = self.config.get("batch_size", 10)
        
        # Create sequenced batches same as training
        all_x_traj = []
        all_x_add = []
        all_targets = []
        
        for user_index in range(len(pp.datasets)):
            for dataset_type in range(len(pp.datasets[user_index])):
                if pp.datasets[user_index][dataset_type] is None:
                    continue
                if dataset_type == 0 and "training" not in evaluation_split:
                    continue
                if dataset_type == 1 and "validation" not in evaluation_split:
                    continue
                
                dataset = pp.datasets[user_index][dataset_type]
                if len(dataset) == 0:
                    continue
                
                # Get data
                x_traj, x_additional, labels = dataset.tensors
                
                # Create sequences of length sequence_size (same as training)
                n_days = x_traj.shape[0]
                if n_days < sequence_size:
                    continue
                
                # Generate sequences with stride 1
                for start_idx in range(n_days - sequence_size + 1):
                    end_idx = start_idx + sequence_size
                    seq_x_traj = x_traj[start_idx:end_idx]
                    seq_x_add = x_additional[start_idx:end_idx]
                    seq_labels = labels[start_idx:end_idx]
                    
                    all_x_traj.append(seq_x_traj)
                    all_x_add.append(seq_x_add)
                    all_targets.append(seq_labels)
        
        if len(all_x_traj) == 0:
            return {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "batch_avg_accuracy": None,
                "batch_avg_precision": None,
                "batch_avg_recall": None,
                "batch_avg_f1_score": None,
                "total_samples": 0,
                "positive_samples": 0,
                "negative_samples": 0,
                "error": "No valid data for evaluation"
            }
        
        # Stack all sequences
        all_x_traj = torch.stack(all_x_traj)
        all_x_add = torch.stack(all_x_add)
        all_targets = torch.stack(all_targets)
        
        # Create DataLoader
        eval_dataset = TensorDataset(all_x_traj, all_x_add, all_targets)
        eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)
        
        # Run validation using same logic as model's validation_step
        with torch.no_grad():
            for batch in eval_loader:
                x, x_add, target = batch
                x = x.to(pp.used_accelerator)
                x_add = x_add.to(pp.used_accelerator)
                target = target.to(pp.used_accelerator)
                
                # Same logic as validation_step
                pp.model.max_input_length = x.size(-3) - prediction_total_length
                pred = pp.model(
                    x[..., :-prediction_total_length, :, :],
                    x_add[..., :-prediction_total_length, :, :],
                    mode="auto-regressive",
                    remove_empty_trailing_slots=False,
                    roll_output=False,
                )
                
                # Target is last prediction_total_length days
                target_slice = target[..., -prediction_total_length:, :]
                mask = ~target_slice.isnan()
                
                # Apply sigmoid and threshold
                pred_probs = torch.sigmoid(pred)
                pred_squeezed = pred_probs.squeeze(-1)
                
                # Ensure shapes match
                if pred_squeezed.shape != target_slice.shape:
                    if len(pred_squeezed.shape) > len(target_slice.shape):
                        pred_squeezed = pred_squeezed.squeeze()
                
                # Apply mask and collect
                filtered_pred = pred_squeezed[mask]
                filtered_target = target_slice[mask]
                
                if filtered_pred.numel() == 0:
                    continue
                
                binary_pred = (filtered_pred > 0.5).float()
                
                # Convert to numpy for this batch
                batch_pred_np = binary_pred.cpu().numpy().flatten()
                batch_label_np = filtered_target.cpu().numpy().flatten()
                
                # Collect for global calculation
                all_predictions.extend(batch_pred_np.tolist())
                all_labels.extend(batch_label_np.tolist())
                
                # Compute per-batch metrics (same as PyTorch Lightning's behavior)
                if len(batch_pred_np) > 0:
                    batch_acc = accuracy_score(batch_label_np, batch_pred_np)
                    batch_prec = precision_score(batch_label_np, batch_pred_np, zero_division=0)
                    batch_rec = recall_score(batch_label_np, batch_pred_np, zero_division=0)
                    batch_f1 = f1_score(batch_label_np, batch_pred_np, zero_division=0)
                    
                    batch_accuracies.append(batch_acc)
                    batch_precisions.append(batch_prec)
                    batch_recalls.append(batch_rec)
                    batch_f1_scores.append(batch_f1)
                    batch_sample_counts.append(len(batch_pred_np))
        
        # Compute metrics using global calculation
        if len(all_predictions) == 0 or len(all_labels) == 0:
            return {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "batch_avg_accuracy": None,
                "batch_avg_precision": None,
                "batch_avg_recall": None,
                "batch_avg_f1_score": None,
                "total_samples": 0,
                "positive_samples": 0,
                "negative_samples": 0,
                "error": "No valid data for evaluation"
            }
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        # ==================== Global Calculation ====================
        # Compute all metrics globally (more accurate)
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
        f1 = f1_score(all_labels, all_predictions, zero_division=0)
        
        # ==================== Batch-Averaged Calculation ====================
        # Compute batch-averaged metrics (same as PyTorch Lightning default)
        if len(batch_accuracies) > 0:
            # Simple average (PyTorch Lightning default with on_epoch=True)
            batch_avg_accuracy = np.mean(batch_accuracies)
            batch_avg_precision = np.mean(batch_precisions)
            batch_avg_recall = np.mean(batch_recalls)
            batch_avg_f1 = np.mean(batch_f1_scores)
            
            # Also compute weighted average for reference
            total_batch_samples = sum(batch_sample_counts)
            weighted_avg_accuracy = sum(a * c for a, c in zip(batch_accuracies, batch_sample_counts)) / total_batch_samples
            weighted_avg_precision = sum(p * c for p, c in zip(batch_precisions, batch_sample_counts)) / total_batch_samples
        else:
            batch_avg_accuracy = None
            batch_avg_precision = None
            batch_avg_recall = None
            batch_avg_f1 = None
            weighted_avg_accuracy = None
            weighted_avg_precision = None
        
        # Sample distribution statistics
        total_samples = len(all_labels)
        positive_samples = int(np.sum(all_labels == 1))
        negative_samples = int(np.sum(all_labels == 0))
        
        # Prediction result statistics
        predicted_positive = int(np.sum(all_predictions == 1))
        predicted_negative = int(np.sum(all_predictions == 0))
        
        # Confusion matrix related
        true_positive = int(np.sum((all_predictions == 1) & (all_labels == 1)))
        true_negative = int(np.sum((all_predictions == 0) & (all_labels == 0)))
        false_positive = int(np.sum((all_predictions == 1) & (all_labels == 0)))
        false_negative = int(np.sum((all_predictions == 0) & (all_labels == 1)))
        
        metrics = {
            # Global calculation results (recommended for reporting)
            "accuracy": round(accuracy * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2),
            # Batch-averaged results (same as PyTorch Lightning)
            "batch_avg_accuracy": round(batch_avg_accuracy * 100, 2) if batch_avg_accuracy is not None else None,
            "batch_avg_precision": round(batch_avg_precision * 100, 2) if batch_avg_precision is not None else None,
            "batch_avg_recall": round(batch_avg_recall * 100, 2) if batch_avg_recall is not None else None,
            "batch_avg_f1_score": round(batch_avg_f1 * 100, 2) if batch_avg_f1 is not None else None,
            # Weighted average (for reference)
            "weighted_avg_accuracy": round(weighted_avg_accuracy * 100, 2) if weighted_avg_accuracy is not None else None,
            "weighted_avg_precision": round(weighted_avg_precision * 100, 2) if weighted_avg_precision is not None else None,
            # Sample statistics
            "total_samples": total_samples,
            "positive_samples": positive_samples,
            "negative_samples": negative_samples,
            "predicted_positive": predicted_positive,
            "predicted_negative": predicted_negative,
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            # Batch statistics
            "num_batches": len(batch_accuracies),
        }
        
        return metrics
    
    def _apply_feature_config(self):
        """Apply feature config to environment variables (for data procurer to read)"""
        feature_config = self.config.get("features", {})
        os.environ["ABLATION_EXPERIMENT_ID"] = str(self.experiment_id)
        os.environ["ABLATION_FEATURES"] = json.dumps(feature_config)
        # Set debug mode (optional)
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] Applying feature config: Experiment {self.experiment_id}, {feature_config}")
    
    def _apply_model_config(self):
        """Apply model config to environment variables"""
        model_config = self.config.get("model", {})
        # Handle None value, ensure correct JSON serialization
        if "positional_encoding" in model_config and model_config["positional_encoding"] is None:
            # Convert None to ensure JSON serialization works
            model_config_copy = model_config.copy()
            model_config_copy["positional_encoding"] = None  # JSON will serialize as null
        else:
            model_config_copy = model_config
        os.environ["ABLATION_MODEL_CONFIG"] = json.dumps(model_config_copy)
        # Set debug mode (optional)
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] Applying model config: {model_config_copy}")


def get_experiment_configs():
    """
    Get all experiment configurations.
    
    Ablation study design based on paper description:
    
    Phase 1: History-only baseline (Config 0-2)
    -----------------------------------------
    Configuration 0 serves as a history-only baseline that uses past binary 
    presence labels as input, to quantify the predictive power of occupancy 
    history alone. Configurations 1 and 2 extend this baseline with temporal 
    information.
    
    - Exp 0: Binary presence history only (at home vs not at home)
    - Exp 1: Exp 0 + temporal features (weekday and holiday flags)
    - Exp 2: Exp 1 + Time2Vec embedding
    
    Phase 2: Main model feature space (Config 3-7)
    ----------------------------------------------
    Starting from Configuration 3, we switch to the main model input 
    representation, which relies on spatial features in the relative 
    coordinate space and temporal covariates, and does NOT include binary 
    occupancy as an explicit input.
    
    - Exp 3: Spatial features (GPS) + temporal covariates (main model baseline)
    - Exp 4: Exp 3 + distance features [Best config, used for subsequent experiments]
    - Exp 5: Exp 4 - Time2Vec (ablation to verify Time2Vec importance)
    - Exp 6: Exp 4 + velocity
    - Exp 7: Exp 4 + angular changes
    
    Feature descriptions:
    - binary: Binary occupancy feature, derived from distance_2_home (at home=1, not at home=0)
    - temporal: Time context features, including weekday (7-dim one-hot) and holiday (2-dim one-hot)
    - timeslot: Timeslot feature, representing time position in a day
    - gps: GPS coordinate features (long, lat), using coordinates relative to home
    - distance: Distance to home feature (distance_2_home)
    - minute: Minute of day feature (same as main model)
    - velocity: Movement speed
    - angular: Angular changes
    """
    
    # Common training parameters (same as main model)
    common_params = {
        "batch_size": 10,  # Same as main model
        "sequence_size": [16],
        "stride_size": 1,
        "epochs": 50,  # Full training
        "split": 20,
    }
    
    experiments = {
        # ==========================================================
        # Phase 1: History-only baseline (Config 0-2)
        # Uses binary presence history as primary input
        # ==========================================================
        
        # ========== Exp 0: History-only baseline ==========
        # Binary presence history only - quantify predictive power of occupancy history alone
        0: {
            "description": "Binary presence history only (baseline)",
            "features": {
                "use_binary": True,      # Binary occupancy feature (history)
                "use_timeslot": True,    # Keep timeslot position
                "use_temporal": False,   # No weekday/holiday
                "use_gps": False,        # No GPS coordinates
                "use_distance": False,   # No distance
                "use_velocity": False,   # No velocity
                "use_angular": False,    # No angular changes
            },
            "model": {
                "positional_encoding": None,  # No positional encoding
            },
            **common_params,
        },
        
        # ========== Exp 1: + Temporal features ==========
        # Extend baseline with temporal information
        1: {
            "description": "Exp 0 + temporal features (weekday/holiday)",
            "features": {
                "use_binary": True,      # Keep binary occupancy
                "use_timeslot": True,    # Keep timeslot
                "use_temporal": True,    # Add weekday/holiday
                "use_gps": False,
                "use_distance": False,
                "use_velocity": False,
                "use_angular": False,
            },
            "model": {
                "positional_encoding": None,  # No positional encoding yet
            },
            **common_params,
        },
        
        # ========== Exp 2: + Time2Vec ==========
        # Further extend with Time2Vec embedding
        2: {
            "description": "Exp 1 + Time2Vec embedding",
            "features": {
                "use_binary": True,
                "use_timeslot": True,
                "use_temporal": True,
                "use_gps": False,
                "use_distance": False,
                "use_velocity": False,
                "use_angular": False,
            },
            "model": {
                "positional_encoding": "time2vec",  # Add Time2Vec
            },
            **common_params,
        },
        
        # ==========================================================
        # Phase 2: Main model feature space (Config 3-7)
        # Switch to spatial features, NO binary occupancy as explicit input
        # ==========================================================
        
        # ========== Exp 3: Main model baseline ==========
        # Spatial features (GPS) + temporal covariates, NO binary
        3: {
            "description": "Spatial (GPS) + temporal (main model baseline)",
            "features": {
                "use_binary": False,     # NO binary - switch to main model representation
                "use_timeslot": True,    # Keep timeslot
                "use_temporal": True,    # Keep temporal
                "use_gps": True,         # Add GPS coordinates
                "use_distance": False,   # No distance yet
                "use_minute": True,      # Minute feature (same as main model)
                "use_velocity": False,
                "use_angular": False,
            },
            "model": {
                "positional_encoding": "time2vec",
            },
            **common_params,
        },
        
        # ========== Exp 4: + Distance [Best config] ==========
        # Best-performing variant, used for all subsequent experiments
        # Feature set identical to main model
        4: {
            "description": "Exp 3 + distance [Best config]",
            "features": {
                "use_binary": False,     # NO binary - main model representation
                "use_timeslot": True,
                "use_temporal": True,
                "use_gps": True,
                "use_distance": True,    # Add distance
                "use_minute": True,      # Minute feature (same as main model)
                "use_velocity": False,
                "use_angular": False,
            },
            # Use default Time2Vec (Transformer_V2_regressive default)
            **common_params,
        },
        
        # ========== Exp 5: Ablation - Remove Time2Vec ==========
        # Verify Time2Vec importance
        5: {
            "description": "Exp 4 - Time2Vec (ablation verification)",
            "features": {
                "use_binary": False,     # NO binary
                "use_timeslot": True,
                "use_temporal": True,
                "use_gps": True,
                "use_distance": True,
                "use_minute": True,      # Minute feature (same as main model)
                "use_velocity": False,
                "use_angular": False,
            },
            "model": {
                "positional_encoding": None,  # Remove Time2Vec
            },
            **common_params,
        },
        
        # ========== Exp 6: + Velocity feature ==========
        # Explore whether velocity feature helps
        6: {
            "description": "Exp 4 + velocity",
            "features": {
                "use_binary": False,     # NO binary
                "use_timeslot": True,
                "use_temporal": True,
                "use_gps": True,
                "use_distance": True,
                "use_minute": True,      # Minute feature (same as main model)
                "use_velocity": True,    # Add velocity
                "use_angular": False,
            },
            "model": {
                "positional_encoding": "time2vec",
            },
            **common_params,
        },
        
        # ========== Exp 7: + Angular changes feature ==========
        # Explore whether angular changes feature helps
        7: {
            "description": "Exp 4 + angular changes",
            "features": {
                "use_binary": False,     # NO binary
                "use_timeslot": True,
                "use_temporal": True,
                "use_gps": True,
                "use_distance": True,
                "use_minute": True,      # Minute feature (same as main model)
                "use_velocity": False,
                "use_angular": True,     # Add angular changes
            },
            "model": {
                "positional_encoding": "time2vec",
            },
            **common_params,
        },
    }
    
    return experiments


def print_summary_table(results):
    """
    Print experiment results summary table.
    Shows both global calculation and batch-averaged metrics for comparison.
    """
    # ==================== Table 1: Global Calculation Results ====================
    print("\n" + "="*140)
    print("Experiment Results Summary - Global Calculation (Recommended for Reporting)")
    print("="*140)
    
    # Header
    header = f"{'Exp':^4} | {'Description':<45} | {'Accuracy':^10} | {'Precision':^10} | {'Recall':^10} | {'F1-Score':^10}"
    print(header)
    print("-"*140)
    
    # Collect valid results for computing best values
    valid_metrics = []
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        if "metrics" in result and result["metrics"] is not None:
            metrics = result["metrics"]
            if metrics.get("accuracy") is not None:
                valid_metrics.append((exp_id, metrics))
    
    # Find best metrics (global)
    best_accuracy = max((m["accuracy"] for _, m in valid_metrics), default=0)
    best_precision = max((m["precision"] for _, m in valid_metrics), default=0)
    best_recall = max((m["recall"] for _, m in valid_metrics), default=0)
    best_f1 = max((m["f1_score"] for _, m in valid_metrics), default=0)
    
    # Print results for each experiment
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        description = result.get("description", "N/A")[:45]
        
        if "error" in result:
            print(f"{exp_id:^4} | {description:<45} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10}")
        elif "metrics" in result and result["metrics"] is not None:
            metrics = result["metrics"]
            
            # Mark best values
            acc = metrics.get("accuracy")
            prec = metrics.get("precision")
            rec = metrics.get("recall")
            f1 = metrics.get("f1_score")
            
            acc_str = f"{acc:.2f}%" if acc is not None else "N/A"
            prec_str = f"{prec:.2f}%" if prec is not None else "N/A"
            rec_str = f"{rec:.2f}%" if rec is not None else "N/A"
            f1_str = f"{f1:.2f}%" if f1 is not None else "N/A"
            
            # Add asterisk for best values
            if acc == best_accuracy and acc is not None:
                acc_str = f"*{acc_str}"
            if prec == best_precision and prec is not None:
                prec_str = f"*{prec_str}"
            if rec == best_recall and rec is not None:
                rec_str = f"*{rec_str}"
            if f1 == best_f1 and f1 is not None:
                f1_str = f"*{f1_str}"
            
            print(f"{exp_id:^4} | {description:<45} | {acc_str:^10} | {prec_str:^10} | {rec_str:^10} | {f1_str:^10}")
        else:
            print(f"{exp_id:^4} | {description:<45} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10}")
    
    print("-"*140)
    print("Note: * indicates the best value for that metric")
    print("="*140)
    
    # ==================== Table 2: Batch-Averaged Results ====================
    print("\n" + "="*140)
    print("Experiment Results Summary - Batch-Averaged (Same as PyTorch Lightning Default)")
    print("="*140)
    
    header_batch = f"{'Exp':^4} | {'Description':<45} | {'Accuracy':^10} | {'Precision':^10} | {'Recall':^10} | {'F1-Score':^10}"
    print(header_batch)
    print("-"*140)
    
    # Find best batch-averaged metrics
    best_batch_accuracy = max((m.get("batch_avg_accuracy", 0) or 0 for _, m in valid_metrics), default=0)
    best_batch_precision = max((m.get("batch_avg_precision", 0) or 0 for _, m in valid_metrics), default=0)
    best_batch_recall = max((m.get("batch_avg_recall", 0) or 0 for _, m in valid_metrics), default=0)
    best_batch_f1 = max((m.get("batch_avg_f1_score", 0) or 0 for _, m in valid_metrics), default=0)
    
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        description = result.get("description", "N/A")[:45]
        
        if "error" in result:
            print(f"{exp_id:^4} | {description:<45} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10}")
        elif "metrics" in result and result["metrics"] is not None:
            metrics = result["metrics"]
            
            acc = metrics.get("batch_avg_accuracy")
            prec = metrics.get("batch_avg_precision")
            rec = metrics.get("batch_avg_recall")
            f1 = metrics.get("batch_avg_f1_score")
            
            acc_str = f"{acc:.2f}%" if acc is not None else "N/A"
            prec_str = f"{prec:.2f}%" if prec is not None else "N/A"
            rec_str = f"{rec:.2f}%" if rec is not None else "N/A"
            f1_str = f"{f1:.2f}%" if f1 is not None else "N/A"
            
            # Add asterisk for best values
            if acc == best_batch_accuracy and acc is not None:
                acc_str = f"*{acc_str}"
            if prec == best_batch_precision and prec is not None:
                prec_str = f"*{prec_str}"
            if rec == best_batch_recall and rec is not None:
                rec_str = f"*{rec_str}"
            if f1 == best_batch_f1 and f1 is not None:
                f1_str = f"*{f1_str}"
            
            print(f"{exp_id:^4} | {description:<45} | {acc_str:^10} | {prec_str:^10} | {rec_str:^10} | {f1_str:^10}")
        else:
            print(f"{exp_id:^4} | {description:<45} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10}")
    
    print("-"*140)
    print("Note: Batch-averaged metrics may be higher due to small batch effects")
    print("="*140)
    
    # ==================== Table 3: Comparison of Two Methods ====================
    print("\n" + "="*140)
    print("Comparison: Global vs Batch-Averaged (Difference = Batch - Global)")
    print("="*140)
    
    header_cmp = f"{'Exp':^4} | {'Description':<35} | {'Acc Diff':^10} | {'Prec Diff':^10} | {'Rec Diff':^10} | {'F1 Diff':^10} | {'Batches':^8}"
    print(header_cmp)
    print("-"*140)
    
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        description = result.get("description", "N/A")[:35]
        
        if "metrics" in result and result["metrics"] is not None:
            m = result["metrics"]
            
            # Calculate differences
            acc_g = m.get("accuracy")
            acc_b = m.get("batch_avg_accuracy")
            prec_g = m.get("precision")
            prec_b = m.get("batch_avg_precision")
            rec_g = m.get("recall")
            rec_b = m.get("batch_avg_recall")
            f1_g = m.get("f1_score")
            f1_b = m.get("batch_avg_f1_score")
            num_batches = m.get("num_batches", "N/A")
            
            acc_diff = f"{acc_b - acc_g:+.2f}%" if acc_g is not None and acc_b is not None else "N/A"
            prec_diff = f"{prec_b - prec_g:+.2f}%" if prec_g is not None and prec_b is not None else "N/A"
            rec_diff = f"{rec_b - rec_g:+.2f}%" if rec_g is not None and rec_b is not None else "N/A"
            f1_diff = f"{f1_b - f1_g:+.2f}%" if f1_g is not None and f1_b is not None else "N/A"
            
            print(f"{exp_id:^4} | {description:<35} | {acc_diff:^10} | {prec_diff:^10} | {rec_diff:^10} | {f1_diff:^10} | {num_batches:^8}")
        else:
            print(f"{exp_id:^4} | {description:<35} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10} | {'N/A':^8}")
    
    print("-"*140)
    print("Note: Positive difference means batch-averaged is higher than global")
    print("="*140)
    
    # ==================== Table 4: Detailed Sample Statistics ====================
    print("\n" + "="*120)
    print("Detailed Sample Statistics")
    print("="*120)
    header2 = f"{'Exp':^4} | {'Total':^10} | {'Pos':^8} | {'Neg':^8} | {'TP':^8} | {'TN':^8} | {'FP':^8} | {'FN':^8}"
    print(header2)
    print("-"*120)
    
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        if "metrics" in result and result["metrics"] is not None:
            m = result["metrics"]
            total = m.get("total_samples", "N/A")
            pos = m.get("positive_samples", "N/A")
            neg = m.get("negative_samples", "N/A")
            tp = m.get("true_positive", "N/A")
            tn = m.get("true_negative", "N/A")
            fp = m.get("false_positive", "N/A")
            fn = m.get("false_negative", "N/A")
            print(f"{exp_id:^4} | {total:^10} | {pos:^8} | {neg:^8} | {tp:^8} | {tn:^8} | {fp:^8} | {fn:^8}")
        else:
            print(f"{exp_id:^4} | {'N/A':^10} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8}")
    
    print("="*120)
    print("TP=True Positive, TN=True Negative, FP=False Positive, FN=False Negative")


def save_summary_metrics(results, experiment_configs, output_dir):
    """
    Save summary metrics to files.
    
    Args:
        results: Experiment results dictionary
        experiment_configs: Experiment configurations dictionary
        output_dir: Output directory path
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 1. Save detailed results in JSON format
    json_file = os.path.join(output_dir, f"ablation_results_{timestamp}.json")
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    
    # 2. Save human-readable summary metrics file
    txt_file = os.path.join(output_dir, f"summary_metrics_{timestamp}.txt")
    
    # Collect valid results for computing best values
    valid_metrics = []
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        if "metrics" in result and result["metrics"] is not None:
            metrics = result["metrics"]
            if metrics.get("accuracy") is not None:
                valid_metrics.append((exp_id, metrics))
    
    # Find best metrics
    best_accuracy = max((m["accuracy"] for _, m in valid_metrics), default=0)
    best_precision = max((m["precision"] for _, m in valid_metrics), default=0)
    best_recall = max((m["recall"] for _, m in valid_metrics), default=0)
    best_f1 = max((m["f1_score"] for _, m in valid_metrics), default=0)
    
    lines = []
    lines.append("=" * 120)
    lines.append("Experiment Results Summary (Summary Metrics)")
    lines.append("=" * 120)
    lines.append(f"{'Exp':^4} | {'Description':<45} | {'Accuracy':^10} | {'Precision':^10} | {'Recall':^10} | {'F1-Score':^10}")
    lines.append("-" * 120)
    
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        description = result.get("description", "N/A")[:45]
        
        if "error" in result:
            lines.append(f"{exp_id:^4} | {description:<45} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10}")
        elif "metrics" in result and result["metrics"] is not None:
            metrics = result["metrics"]
            
            acc = metrics.get("accuracy")
            prec = metrics.get("precision")
            rec = metrics.get("recall")
            f1 = metrics.get("f1_score")
            
            acc_str = f"{acc:.2f}%" if acc is not None else "N/A"
            prec_str = f"{prec:.2f}%" if prec is not None else "N/A"
            rec_str = f"{rec:.2f}%" if rec is not None else "N/A"
            f1_str = f"{f1:.2f}%" if f1 is not None else "N/A"
            
            # Add asterisk for best values
            if acc == best_accuracy and acc is not None:
                acc_str = f"*{acc_str}"
            if prec == best_precision and prec is not None:
                prec_str = f"*{prec_str}"
            if rec == best_recall and rec is not None:
                rec_str = f"*{rec_str}"
            if f1 == best_f1 and f1 is not None:
                f1_str = f"*{f1_str}"
            
            lines.append(f"{exp_id:^4} | {description:<45} | {acc_str:^10} | {prec_str:^10} | {rec_str:^10} | {f1_str:^10}")
        else:
            lines.append(f"{exp_id:^4} | {description:<45} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10}")
    
    lines.append("-" * 120)
    lines.append("Note: * indicates the best value for that metric")
    lines.append("=" * 120)
    
    # Add detailed sample statistics
    lines.append("")
    lines.append("=" * 120)
    lines.append("Detailed Sample Statistics")
    lines.append("=" * 120)
    lines.append(f"{'Exp':^4} | {'Total':^10} | {'Pos':^8} | {'Neg':^8} | {'TP':^8} | {'TN':^8} | {'FP':^8} | {'FN':^8}")
    lines.append("-" * 120)
    
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        if "metrics" in result and result["metrics"] is not None:
            m = result["metrics"]
            total = m.get("total_samples", "N/A")
            pos = m.get("positive_samples", "N/A")
            neg = m.get("negative_samples", "N/A")
            tp = m.get("true_positive", "N/A")
            tn = m.get("true_negative", "N/A")
            fp = m.get("false_positive", "N/A")
            fn = m.get("false_negative", "N/A")
            lines.append(f"{exp_id:^4} | {total:^10} | {pos:^8} | {neg:^8} | {tp:^8} | {tn:^8} | {fp:^8} | {fn:^8}")
        else:
            lines.append(f"{exp_id:^4} | {'N/A':^10} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8} | {'N/A':^8}")
    
    lines.append("=" * 120)
    lines.append("TP=True Positive, TN=True Negative, FP=False Positive, FN=False Negative")
    
    # Add feature comparison analysis
    lines.append("")
    lines.append("=" * 120)
    lines.append("Feature Ablation Analysis")
    lines.append("=" * 120)
    
    comparisons = [
        # Phase 1: History-only baseline (Exp 0 -> 2)
        ("Exp 0 -> 1", 0, 1, "+ temporal (weekday/holiday)", "Add time context"),
        ("Exp 1 -> 2", 1, 2, "+ Time2Vec embedding", "Add time embedding"),
        # Phase transition: switch to main model feature space
        ("Exp 2 -> 3", 2, 3, "Switch to spatial (no binary)", "Main model baseline"),
        ("Exp 3 -> 4", 3, 4, "+ distance", "Best config"),
        # Ablation verification phase
        ("Exp 4 -> 5", 4, 5, "- Time2Vec (ablation)", "Verify Time2Vec"),
        # Additional feature exploration
        ("Exp 4 -> 6", 4, 6, "+ velocity", "Explore velocity"),
        ("Exp 4 -> 7", 4, 7, "+ angular changes", "Explore angular"),
    ]
    
    lines.append(f"{'Comparison':^12} | {'Feature Change':^30} | {'Note':^18} | {'Accuracy Delta':^14} | {'F1-Score Delta':^14}")
    lines.append("-" * 120)
    
    for name, exp_a, exp_b, change_desc, explanation in comparisons:
        res_a = results.get(str(exp_a), results.get(exp_a, {})).get("metrics", {})
        res_b = results.get(str(exp_b), results.get(exp_b, {})).get("metrics", {})
        
        if res_a and res_b:
            acc_a = res_a.get("accuracy")
            acc_b = res_b.get("accuracy")
            f1_a = res_a.get("f1_score")
            f1_b = res_b.get("f1_score")
            
            if acc_a is not None and acc_b is not None:
                acc_delta = acc_b - acc_a
                acc_str = f"{'+' if acc_delta >= 0 else ''}{acc_delta:.2f}%"
            else:
                acc_str = "N/A"
            
            if f1_a is not None and f1_b is not None:
                f1_delta = f1_b - f1_a
                f1_str = f"{'+' if f1_delta >= 0 else ''}{f1_delta:.2f}%"
            else:
                f1_str = "N/A"
            
            lines.append(f"{name:^12} | {change_desc:<30} | {explanation:<18} | {acc_str:^14} | {f1_str:^14}")
        else:
            lines.append(f"{name:^12} | {change_desc:<30} | {explanation:<18} | {'N/A':^14} | {'N/A':^14}")
    
    lines.append("=" * 120)
    
    # Write to file
    with open(txt_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    
    print(f"\nResults saved to:")
    print(f"  - JSON detailed results: {json_file}")
    print(f"  - Summary metrics report: {txt_file}")
    
    return json_file, txt_file


def print_feature_comparison(results, experiment_configs):
    """
    Print feature comparison analysis.
    Analyze based on paper's ablation study design.
    """
    print("\n" + "="*120)
    print("Feature Ablation Analysis")
    print("="*120)
    
    # Compare key experiments (based on paper description)
    comparisons = [
        # Phase 1: History-only baseline (Exp 0 -> 2)
        ("Exp 0 -> 1", 0, 1, "+ temporal (weekday/holiday)", "Add time context"),
        ("Exp 1 -> 2", 1, 2, "+ Time2Vec embedding", "Add time embedding"),
        # Phase transition: switch to main model feature space
        ("Exp 2 -> 3", 2, 3, "Switch to spatial (no binary)", "Main model baseline"),
        ("Exp 3 -> 4", 3, 4, "+ distance", "Best config"),
        # Ablation verification phase
        ("Exp 4 -> 5", 4, 5, "- Time2Vec (ablation)", "Verify Time2Vec"),
        # Additional feature exploration
        ("Exp 4 -> 6", 4, 6, "+ velocity", "Explore velocity"),
        ("Exp 4 -> 7", 4, 7, "+ angular changes", "Explore angular"),
    ]
    
    print(f"{'Comparison':^12} | {'Feature Change':^30} | {'Note':^18} | {'Accuracy Delta':^14} | {'F1-Score Delta':^14}")
    print("-"*120)
    
    for name, exp_a, exp_b, change_desc, explanation in comparisons:
        # Support both string and integer keys
        res_a = results.get(str(exp_a), results.get(exp_a, {})).get("metrics", {})
        res_b = results.get(str(exp_b), results.get(exp_b, {})).get("metrics", {})
        
        if res_a and res_b:
            acc_a = res_a.get("accuracy")
            acc_b = res_b.get("accuracy")
            f1_a = res_a.get("f1_score")
            f1_b = res_b.get("f1_score")
            
            if acc_a is not None and acc_b is not None:
                acc_delta = acc_b - acc_a
                acc_str = f"{'+' if acc_delta >= 0 else ''}{acc_delta:.2f}%"
                # Mark significant changes
                if abs(acc_delta) >= 2:
                    acc_str = f"*{acc_str}"
            else:
                acc_str = "N/A"
            
            if f1_a is not None and f1_b is not None:
                f1_delta = f1_b - f1_a
                f1_str = f"{'+' if f1_delta >= 0 else ''}{f1_delta:.2f}%"
                if abs(f1_delta) >= 2:
                    f1_str = f"*{f1_str}"
            else:
                f1_str = "N/A"
            
            print(f"{name:^12} | {change_desc:<30} | {explanation:<18} | {acc_str:^14} | {f1_str:^14}")
        else:
            print(f"{name:^12} | {change_desc:<30} | {explanation:<18} | {'N/A':^14} | {'N/A':^14}")
    
    print("-"*120)
    print("Note: * indicates significant change (Delta >= 2%)")
    print("="*120)
    
    # Print key findings summary
    print("\nKey Findings:")
    print("-" * 60)
    
    # Check Exp 2 vs Exp 3 (Phase transition: history-based vs spatial-based)
    res_2 = results.get("2", results.get(2, {})).get("metrics", {})
    res_3 = results.get("3", results.get(3, {})).get("metrics", {})
    if res_2 and res_3:
        acc_2 = res_2.get("accuracy", 0)
        acc_3 = res_3.get("accuracy", 0)
        if acc_2 and acc_3:
            delta = acc_3 - acc_2
            if delta > 0:
                print(f"  1. Phase transition (history -> spatial): Exp 3 has {delta:.2f}% higher accuracy,")
                print(f"     confirming the value of spatial features over binary history alone.")
            else:
                print(f"  1. Phase transition shows spatial features underperform history-based (Delta = {delta:.2f}%)")
    
    # Check Exp 4 vs Exp 5 (Time2Vec importance)
    res_4 = results.get("4", results.get(4, {})).get("metrics", {})
    res_5 = results.get("5", results.get(5, {})).get("metrics", {})
    if res_4 and res_5:
        acc_4 = res_4.get("accuracy", 0)
        acc_5 = res_5.get("accuracy", 0)
        if acc_4 and acc_5:
            delta = acc_4 - acc_5
            if delta > 0:
                print(f"  2. Time2Vec contribution: Exp 4 has {delta:.2f}% higher accuracy than Exp 5,")
                print(f"     confirming Time2Vec embedding positively contributes to model performance.")
            else:
                print(f"  2. Time2Vec impact not significant or negative (Delta = {delta:.2f}%)")
    
    # Check Exp 6, 7 (value of additional features)
    res_6 = results.get("6", results.get(6, {})).get("metrics", {})
    res_7 = results.get("7", results.get(7, {})).get("metrics", {})
    if res_4 and res_6:
        acc_6 = res_6.get("accuracy", 0)
        if res_4.get("accuracy") and acc_6:
            delta = acc_6 - res_4.get("accuracy", 0)
            status = "helpful" if delta > 1 else "marginal" if delta > -1 else "negative impact"
            print(f"  3. Velocity feature: {status} (Delta = {delta:+.2f}%)")
    
    if res_4 and res_7:
        acc_7 = res_7.get("accuracy", 0)
        if res_4.get("accuracy") and acc_7:
            delta = acc_7 - res_4.get("accuracy", 0)
            status = "helpful" if delta > 1 else "marginal" if delta > -1 else "negative impact"
            print(f"  4. Angular changes feature: {status} (Delta = {delta:+.2f}%)")
    
    print("-" * 60)


def main():
    """Main function: Run all ablation experiments"""
    
    print("="*80)
    print("Ablation Study")
    print("="*80)
    print("\nPhase 1: History-only baseline (Config 0-2)")
    print("-" * 60)
    print("Exp 0: Binary presence history only (baseline)")
    print("Exp 1: Exp 0 + temporal features (weekday/holiday)")
    print("Exp 2: Exp 1 + Time2Vec embedding")
    print("-" * 60)
    print("\nPhase 2: Main model feature space (Config 3-7)")
    print("  (Switch to spatial features, NO binary occupancy)")
    print("-" * 60)
    print("Exp 3: Spatial (GPS) + temporal (main model baseline)")
    print("Exp 4: Exp 3 + distance [Best config]")
    print("Exp 5: Exp 4 - Time2Vec (ablation verification)")
    print("Exp 6: Exp 4 + velocity")
    print("Exp 7: Exp 4 + angular changes")
    print("-" * 60)
    print("\nFeature Description:")
    print("  - binary: Binary occupancy history (at home=1, not at home=0)")
    print("  - temporal: weekday (7-dim) + holiday (2-dim)")
    print("  - Time2Vec: Time embedding positional encoding")
    print("  - GPS: Longitude/latitude coordinates relative to home")
    print("  - distance: Distance to home")
    print("  - minute: Minute of day (same as main model)")
    print("  - velocity: Movement speed")
    print("  - angular: Angular changes")
    print("="*80)
    
    # Get experiment configs
    experiment_configs = get_experiment_configs()
    
    # Ask user which experiments to run
    print("\nSelect experiments to run:")
    print("1. Run all experiments")
    print("2. Run single experiment (enter experiment ID 0-7)")
    print("3. Run multiple experiments (enter IDs separated by comma, e.g., 0,1,2)")
    
    choice = input("\nEnter your choice (1/2/3): ").strip()
    
    experiments_to_run = []
    
    if choice == "1":
        experiments_to_run = list(range(8))
    elif choice == "2":
        exp_id = int(input("Enter experiment ID (0-7): ").strip())
        if 0 <= exp_id <= 7:
            experiments_to_run = [exp_id]
        else:
            print("Invalid experiment ID")
            return
    elif choice == "3":
        exp_ids = input("Enter experiment IDs (comma-separated): ").strip().split(",")
        experiments_to_run = [int(x.strip()) for x in exp_ids if x.strip().isdigit() and 0 <= int(x.strip()) <= 7]
        if not experiments_to_run:
            print("Invalid experiment IDs")
            return
    else:
        print("Invalid choice")
        return
    
    # Ask user to select training epochs
    print("\nSelect training epochs:")
    print("1. Quick validation (epochs=10)")
    print("2. Full training (epochs=50)")
    
    epoch_choice = input("\nEnter your choice (1/2): ").strip()
    
    if epoch_choice == "1":
        selected_epochs = 10
        print(f"\n[INFO] Using quick validation mode: epochs={selected_epochs}")
    elif epoch_choice == "2":
        selected_epochs = 50
        print(f"\n[INFO] Using full training mode: epochs={selected_epochs}")
    else:
        print("Invalid choice, using default epochs=50")
        selected_epochs = 50
    
    # Update epochs in experiment configs
    for exp_id in experiment_configs:
        experiment_configs[exp_id]["epochs"] = selected_epochs
    
    # Run experiments
    results = {}
    
    for exp_id in experiments_to_run:
        config = experiment_configs[exp_id]
        experiment = AblationExperiment(exp_id, config["description"], config)
        
        try:
            # Run training
            pp = experiment.run_training()
            
            # Get model version (get latest version from training results)
            version = "latest"
            
            # Run evaluation (pass trained pp instance to reuse model and data)
            metrics = experiment.run_evaluation(version, pp_instance=pp)
            
            results[exp_id] = {
                "description": config["description"],
                "config": config,
                "metrics": metrics,
            }
            
            # Print experiment metrics immediately (both methods)
            print(f"\n[OK] Experiment {exp_id} completed!")
            print(f"  === Global Calculation (Recommended) ===")
            print(f"    Accuracy:  {metrics.get('accuracy', 'N/A')}%")
            print(f"    Precision: {metrics.get('precision', 'N/A')}%")
            print(f"    Recall:    {metrics.get('recall', 'N/A')}%")
            print(f"    F1-Score:  {metrics.get('f1_score', 'N/A')}%")
            print(f"  === Batch-Averaged (PyTorch Lightning Style) ===")
            print(f"    Accuracy:  {metrics.get('batch_avg_accuracy', 'N/A')}%")
            print(f"    Precision: {metrics.get('batch_avg_precision', 'N/A')}%")
            print(f"    Recall:    {metrics.get('batch_avg_recall', 'N/A')}%")
            print(f"    F1-Score:  {metrics.get('batch_avg_f1_score', 'N/A')}%")
            print(f"  === Difference (Batch - Global) ===")
            acc_g, acc_b = metrics.get('accuracy'), metrics.get('batch_avg_accuracy')
            prec_g, prec_b = metrics.get('precision'), metrics.get('batch_avg_precision')
            if acc_g and acc_b:
                print(f"    Accuracy:  {acc_b - acc_g:+.2f}%")
            if prec_g and prec_b:
                print(f"    Precision: {prec_b - prec_g:+.2f}%")
            
        except Exception as e:
            print(f"\n[FAIL] Experiment {exp_id} failed: {str(e)}")
            import traceback
            traceback.print_exc()
            results[exp_id] = {
                "description": config["description"],
                "config": config,
                "error": str(e),
            }
    
    # Determine results save directory (ablation/results)
    ablation_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(ablation_dir, "results")
    
    # Save summary metrics to ablation/results directory
    save_summary_metrics(results, experiment_configs, results_dir)
    
    # Print summary table
    print_summary_table(results)
    
    # Print feature comparison analysis
    print_feature_comparison(results, experiment_configs)


if __name__ == "__main__":
    main()
