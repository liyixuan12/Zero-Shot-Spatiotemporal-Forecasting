"""
Ablation Study Script - Incremental Design (ablation_study_new.py)
Evaluates the impact of various input features on model performance based on the main model's data processing logic.

================================================================================
Experiment Design Principles:
================================================================================

1. Start from the weakest/cleanest baseline (Temporal Baseline, no Time2Vec)
2. Incrementally add features and model components to observe marginal contributions
3. Group ablation: Temporal vs Spatial vs Motion — which matters most?
4. Key single-feature ablation: Distance and GPS (avoid redundancy)
5. Momentum module: Operating-point / PR trade-off analysis (separate from main ablation)

================================================================================
Main Model Feature Structure:
================================================================================

- x_traj (future unknown): [long, lat, distance_2_home, minute, momentum(optional)]
- x_additional (future known): [is_holiday(2), weak_day(7), timeslot(1)]
- Model component: Time2Vec positional encoding

================================================================================
Experiment Design (Four Parts):
================================================================================

【Part 1: Incremental Build-up (Exp 0–3)】— 保持不变
  Gradually add features from the weakest baseline to the full configuration (including Time2Vec)

  Exp 0: Temporal Baseline (weakest, no Time2Vec)
         - x_traj: minute (placeholder); x_additional: timeslot + weekday + is_holiday
         - Pure temporal baseline, no spatial information

  Exp 1: + Distance
  Exp 2: + GPS
  Exp 3: + Time2Vec = Full Model (complete configuration)

【Part 2: Group Ablation — 成组移除：信息来源贡献】
  Answer: "Temporal vs Spatial vs Motion 这三类信息谁最关键"

  Exp 4: Full − Spatial group
         - Remove: distance + GPS
         - Remaining: temporal only (under full pipeline, with Time2Vec)
         - Purpose: 空间组整体贡献（应接近 Exp 0）

  Exp 5: Full − Temporal group
         - Remove: weekday + holiday + minute/timeslot + Time2Vec（全部时间相关）
         - Remaining: spatial only (distance + GPS)
         - Purpose: 时间组整体贡献、证明空间主导

【Part 3: Key Single-feature Ablation — 关键单特征消融】
  Keep only the 2 most important; avoid redundancy.

  Exp 6: Full − Distance
         - Remove: distance only
         - Purpose: 距离信号的重要性（最关键单消融）

  Exp 7: Full − GPS
         - Remove: lon/lat only
         - Purpose: GPS 边际贡献（第二关键单消融）

【Part 4: Momentum Module — PR Trade-off Analysis】✅ 单独放置，不混入主线
  Operating-point / PR trade-off; Recall↑ Precision↓.

  Exp 8: Full + Momentum
         - Add: momentum
         - Purpose: 展示 PR trade-off（Recall↑ Precision↓）

  Exp 9: (Optional) Full + Momentum − GPS
         - Features: Full + momentum but without GPS
         - Purpose: 验证 momentum 是否能部分替代 GPS / 在弱空间下更明显

================================================================================
Per-Experiment Outputs (in addition to reports):
  Each experiment runs ABLATION_SEEDS (default 3 seeds). Metrics reported as mean ± std.
  Per (exp, seed): preds_probs_Exp{id}_seed{seed}_{timestamp}.npz (y_true, y_prob, y_pred).

================================================================================
"""

import os
import sys
import json
import csv
import numpy as np
import torch
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Get project root directory and switch to it (ensure relative paths work correctly)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

# Add project root to path
sys.path.insert(0, PROJECT_ROOT)

from presence_prediction import presence_prediction

# Results directory
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# 0 = 不生成 csv，仅保存 npz
PREDS_CSV_MAX_SAMPLES = 0

# 每个实验跑的随机种子数量（可由 select_seed_mode() 交互覆盖）
ABLATION_SEEDS = [2]

# Data storage directory
DATA_STORAGE_DIR = os.path.join(PROJECT_ROOT, "data", "local_data", "storage")

# Global variable for selected data file
SELECTED_DATA_FILE = "imputed_54users_filtered.json"

# Global variable for batch size (interactive selection: 10 or 32)
SELECTED_BATCH_SIZE = 32

# Global variable for epochs (interactive selection: 10, 20, or 50)
SELECTED_EPOCHS = 10


def list_available_data_files():
    """List all available JSON data files in the storage directory"""
    if not os.path.exists(DATA_STORAGE_DIR):
        print(f"[WARNING] Data storage directory not found: {DATA_STORAGE_DIR}")
        return []
    
    json_files = [f for f in os.listdir(DATA_STORAGE_DIR) if f.endswith('.json')]
    json_files.sort()
    return json_files


def select_data_file():
    """Interactive data file selection"""
    global SELECTED_DATA_FILE
    
    print("\n" + "="*80)
    print("Data File Selection")
    print("="*80)
    
    available_files = list_available_data_files()
    
    if not available_files:
        print("[WARNING] No data files found. Using default: imputed_54users_filtered.json")
        return "imputed_54users_filtered.json"
    
    print("\nAvailable data files:")
    for i, filename in enumerate(available_files, 1):
        # Get file size
        filepath = os.path.join(DATA_STORAGE_DIR, filename)
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        
        # Mark default file
        default_mark = " [default]" if filename == "imputed_54users_filtered.json" else ""
        print(f"  {i}. {filename} ({size_mb:.2f} MB){default_mark}")
    
    print(f"\n  0. Use default (imputed_54users_filtered.json)")
    
    try:
        choice = input("\nSelect data file (enter number, or press Enter for default): ").strip()
        
        if choice == "" or choice == "0":
            SELECTED_DATA_FILE = "imputed_54users_filtered.json"
        elif choice.isdigit() and 1 <= int(choice) <= len(available_files):
            SELECTED_DATA_FILE = available_files[int(choice) - 1]
        else:
            print("Invalid choice. Using default.")
            SELECTED_DATA_FILE = "imputed_54users_filtered.json"
    except (ValueError, KeyboardInterrupt):
        print("\nUsing default data file.")
        SELECTED_DATA_FILE = "imputed_54users_filtered.json"
    
    print(f"\n>> Selected data file: {SELECTED_DATA_FILE}")
    print("="*80)
    
    return SELECTED_DATA_FILE


def select_batch_size():
    """Interactive batch size selection: 10 or 32"""
    global SELECTED_BATCH_SIZE
    
    print("\n" + "="*80)
    print("Batch Size Selection")
    print("="*80)
    print("  1. batch_size = 10")
    print("  2. batch_size = 32 [default]")
    print("  0. Use default (32)")
    
    try:
        choice = input("\nSelect batch size (1/2/0 or Enter for default): ").strip()
        if choice == "" or choice == "0" or choice == "2":
            SELECTED_BATCH_SIZE = 32
        elif choice == "1":
            SELECTED_BATCH_SIZE = 10
        else:
            print("Invalid choice. Using default: 32.")
            SELECTED_BATCH_SIZE = 32
    except (ValueError, KeyboardInterrupt):
        print("\nUsing default batch size: 32.")
        SELECTED_BATCH_SIZE = 32
    
    print(f"\n>> Selected batch_size: {SELECTED_BATCH_SIZE}")
    print("="*80)
    return SELECTED_BATCH_SIZE


def select_epochs():
    """Interactive epochs selection: 10, 20, or 50"""
    global SELECTED_EPOCHS
    
    print("\n" + "="*80)
    print("Epochs Selection")
    print("="*80)
    print("  1. epochs = 10 [default]")
    print("  2. epochs = 20")
    print("  3. epochs = 50")
    print("  0. Use default (10)")
    
    try:
        choice = input("\nSelect epochs (1/2/3/0 or Enter for default): ").strip()
        if choice == "" or choice == "0" or choice == "1":
            SELECTED_EPOCHS = 10
        elif choice == "2":
            SELECTED_EPOCHS = 20
        elif choice == "3":
            SELECTED_EPOCHS = 50
        else:
            print("Invalid choice. Using default: 10.")
            SELECTED_EPOCHS = 10
    except (ValueError, KeyboardInterrupt):
        print("\nUsing default epochs: 10.")
        SELECTED_EPOCHS = 10
    
    print(f"\n>> Selected epochs: {SELECTED_EPOCHS}")
    print("="*80)
    return SELECTED_EPOCHS


def select_seed_mode():
    """Interactive seed mode: 1 seed (default 2) or 3 seeds. Returns list of seeds."""
    print("\n" + "="*80)
    print("Seed Mode Selection")
    print("="*80)
    print("  1. Use 1 seed (default: 2)")
    print("  2. Use 3 seeds [2, 42, 123]")
    print("  0. Use default (1 seed = 2)")
    try:
        choice = input("\nSelect seed mode (1/2/0 or Enter for default): ").strip()
        if choice == "" or choice == "0" or choice == "1":
            custom = input("Use default seed=2? [Y/n]: ").strip().lower()
            if custom == "n":
                s = input("Enter single seed (integer): ").strip()
                seed = int(s) if s.isdigit() else 2
                seeds = [seed]
            else:
                seeds = [2]
            print(f"\n>> Using 1 seed: {seeds}")
        elif choice == "2":
            seeds = [2, 42, 123]
            print(f"\n>> Using 3 seeds: {seeds}")
        else:
            seeds = [2]
            print("\nInvalid choice. Using default: 1 seed = [2]")
        print("="*80)
        return seeds
    except (ValueError, KeyboardInterrupt):
        print("\nUsing default: 1 seed = [2]")
        print("="*80)
        return [2]


def select_num_datasets_for_comparison():
    """Interactive: number of datasets to compare (2 or 3). Returns 2 or 3."""
    print("\n" + "="*80)
    print("Dataset Comparison: Number of Datasets")
    print("="*80)
    print("  2. Compare 2 datasets")
    print("  3. Compare 3 datasets")
    try:
        choice = input("\nEnter 2 or 3: ").strip()
        if choice == "3":
            n = 3
        else:
            n = 2
        print(f"\n>> Comparing {n} datasets")
        print("="*80)
        return n
    except (ValueError, KeyboardInterrupt):
        print("\nUsing default: 2 datasets")
        print("="*80)
        return 2


def select_data_files_for_comparison(n):
    """Select n data files for comparison. Returns list of n filenames."""
    available = list_available_data_files()
    if not available:
        print("[WARNING] No data files found. Using default repeated.")
        return ["imputed_54users_filtered.json"] * n
    print("\n" + "="*80)
    print(f"Select {n} Data Files for Comparison")
    print("="*80)
    for i, f in enumerate(available, 1):
        fp = os.path.join(DATA_STORAGE_DIR, f)
        size_mb = os.path.getsize(fp) / (1024 * 1024)
        print(f"  {i}. {f} ({size_mb:.2f} MB)")
    selected = []
    for i in range(n):
        prompt = f"  Dataset {i+1} (enter number 1-{len(available)}): "
        try:
            c = input(prompt).strip()
            idx = int(c) if c.isdigit() and 1 <= int(c) <= len(available) else 1
            selected.append(available[idx - 1])
        except (ValueError, KeyboardInterrupt):
            selected.append(available[0])
    print(f"\n>> Selected: {selected}")
    print("="*80)
    return selected


class AblationExperiment:
    """Ablation Experiment Configuration Class"""
    
    def __init__(self, experiment_id, description, config):
        self.experiment_id = experiment_id
        self.description = description
        self.config = config
    
    def run_training(self, seed=None, data_storage_filename=None):
        """Run training. seed: random seed for this run. data_storage_filename: override SELECTED_DATA_FILE when provided."""
        if seed is not None:
            print(f"\n{'='*80}")
            print(f"Experiment {self.experiment_id} | seed={seed}")
            print(f"{'='*80}\n")
        else:
            print(f"\n{'='*80}")
            print(f"Starting Experiment {self.experiment_id}: {self.description}")
            print(f"{'='*80}\n")
        
        self._print_feature_config()
        self._apply_feature_config()
        
        model_config = self.config.get("model", {})
        model_file = "ablation_transformer_wrapper"
        data_file = data_storage_filename if data_storage_filename is not None else SELECTED_DATA_FILE
        
        print(f"  Model parameters: batch_size={self.config.get('batch_size', 32)}, "
              f"epochs={self.config.get('epochs', 10)}, "
              f"hidden_dim={self.config.get('hidden_dim', 64)}, "
              f"transformer_linear_dim={self.config.get('transformer_linear_dim', 512)}, "
              f"transformer_layer_count={self.config.get('transformer_layer_count', 4)}")
        if "positional_encoding" in model_config:
            print(f"  positional_encoding={model_config.get('positional_encoding')}")
        
        kwargs = dict(
            model_file=model_file,
            data_procurer_file="ablation_new_data_procurer",
            data_storage_filename=data_file,
            data_from_storage=True,
            batch_size=self.config.get("batch_size", 32),
            sequence_size=self.config.get("sequence_size", [16]),
            stride_size=self.config.get("stride_size", 1),
            logging_mode="full",
            extrapolation="none",
            epochs=self.config.get("epochs", 50),
            split=self.config.get("split", 20),
        )
        if seed is not None:
            kwargs["seed"] = seed
        
        pp = presence_prediction(**kwargs)
        pp.train()
        return pp
    
    def run_evaluation(self, version, pp_instance=None, data_storage_filename=None):
        """Run evaluation and return structured metrics. data_storage_filename: override SELECTED_DATA_FILE when provided."""
        print(f"\n{'='*80}")
        print(f"Evaluating Experiment {self.experiment_id}: {self.description}")
        print(f"{'='*80}\n")
        
        # Apply feature configuration
        self._apply_feature_config()
        
        # Use the provided instance or create a new one
        if pp_instance is None:
            # Always use the model wrapper to ensure model parameters are applied
            model_file = "ablation_transformer_wrapper"
            data_file = data_storage_filename if data_storage_filename is not None else SELECTED_DATA_FILE
            
            pp = presence_prediction(
                model_file=model_file,
                data_procurer_file="ablation_new_data_procurer",
                data_storage_filename=data_file,
                data_from_storage=True,
                sequence_size=self.config.get("sequence_size", [16]),
                stride_size=self.config.get("stride_size", 1),
                extrapolation="none",
                version=version,
                split=self.config.get("split", 20),
            )
        else:
            pp = pp_instance
        
        metrics, y_true, y_prob, y_pred = self._compute_detailed_metrics(pp, evaluation_split="validation")
        
        return metrics, y_true, y_prob, y_pred
    
    def _compute_detailed_metrics(self, pp, evaluation_split="validation"):
        """
        Compute detailed evaluation metrics (consistent with the main model's evaluation method)
        Use sliding window for predictions at multiple positions.
        Returns (metrics_dict, y_true, y_prob, y_pred). y_* are None when no valid data.
        """
        all_predictions = []
        all_labels = []
        all_probs = []
        
        pp.model.to(pp.used_accelerator)
        pp.model.eval()
        
        window_size = 16
        prediction_length = 1
        window_offset_step = 1
        
        prediction_total_length = getattr(pp.model, 'prediction_total_length', prediction_length)
        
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
                
                x_traj, x_additional, labels = dataset.tensors
                x_traj = x_traj.to(pp.used_accelerator)
                x_additional = x_additional.to(pp.used_accelerator)
                labels = labels.to(pp.used_accelerator)
                
                total_days = x_traj.shape[0]
                
                min_required_days = window_size + prediction_total_length
                if total_days < min_required_days:
                    continue
                
                max_offset = total_days - window_size - prediction_total_length
                
                with torch.no_grad():
                    for offset in range(0, max_offset + 1, window_offset_step):
                        try:
                            start_idx = offset
                            end_idx = offset + window_size
                            target_start = end_idx
                            target_end = target_start + prediction_total_length
                            
                            x_input = x_traj[start_idx:end_idx, :, :]
                            x_add_input = x_additional[start_idx:end_idx, :, :]
                            target = labels[target_start:target_end, :]
                            
                            pp.model.max_input_length = x_input.shape[0]
                            
                            outputs = pp.model(
                                x_input,
                                x_add_input,
                                mode="auto-regressive",
                                remove_empty_trailing_slots=False,
                                roll_output=False,
                            )
                            
                            if isinstance(outputs, tuple):
                                outputs = outputs[0]
                            
                            mask = ~target.isnan()
                            pred_probs = torch.sigmoid(outputs)
                            pred_squeezed = pred_probs.squeeze(-1)
                            
                            if pred_squeezed.shape != target.shape:
                                if len(pred_squeezed.shape) > len(target.shape):
                                    pred_squeezed = pred_squeezed.squeeze()
                                elif len(pred_squeezed.shape) < len(target.shape):
                                    target = target.squeeze()
                            
                            if mask.sum() == 0:
                                continue
                                
                            filtered_pred = pred_squeezed[mask]
                            filtered_target = target[mask]
                            
                            binary_pred = (filtered_pred > 0.5).float()
                            
                            pred_flat = binary_pred.cpu().numpy().flatten()
                            label_flat = filtered_target.cpu().numpy().flatten()
                            prob_flat = filtered_pred.cpu().numpy().flatten()
                            
                            all_predictions.extend(pred_flat.tolist())
                            all_labels.extend(label_flat.tolist())
                            all_probs.extend(prob_flat.tolist())
                            
                        except Exception as e:
                            continue
        
        if len(all_predictions) == 0 or len(all_labels) == 0:
            return {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "total_samples": 0,
                "error": "No valid data for evaluation"
            }, None, None, None
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
        f1 = f1_score(all_labels, all_predictions, zero_division=0)
        
        total_samples = len(all_labels)
        positive_samples = int(np.sum(all_labels == 1))
        negative_samples = int(np.sum(all_labels == 0))
        
        predicted_positive = int(np.sum(all_predictions == 1))
        predicted_negative = int(np.sum(all_predictions == 0))
        
        true_positive = int(np.sum((all_predictions == 1) & (all_labels == 1)))
        true_negative = int(np.sum((all_predictions == 0) & (all_labels == 0)))
        false_positive = int(np.sum((all_predictions == 1) & (all_labels == 0)))
        false_negative = int(np.sum((all_predictions == 0) & (all_labels == 1)))
        
        metrics = {
            "accuracy": round(accuracy * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "total_samples": total_samples,
            "positive_samples": positive_samples,
            "negative_samples": negative_samples,
            "predicted_positive": predicted_positive,
            "predicted_negative": predicted_negative,
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        }
        
        return metrics, all_labels, all_probs, all_predictions
    
    def _apply_feature_config(self):
        """Apply feature configuration to environment variables"""
        feature_config = self.config.get("features", {})
        os.environ["ABLATION_NEW_EXPERIMENT_ID"] = str(self.experiment_id)
        os.environ["ABLATION_NEW_FEATURES"] = json.dumps(feature_config)
        
        # Build model configuration with architecture parameters
        model_config = self.config.get("model", {}).copy()
        
        # Always include model architecture parameters (from common_params or config)
        if "hidden_dim" in self.config:
            model_config["hidden_dim"] = self.config["hidden_dim"]
        if "transformer_linear_dim" in self.config:
            model_config["transformer_linear_dim"] = self.config["transformer_linear_dim"]
        if "transformer_layer_count" in self.config:
            model_config["transformer_layer_count"] = self.config["transformer_layer_count"]
        
        # Always set model config (even if empty, wrapper will use defaults)
        os.environ["ABLATION_MODEL_CONFIG"] = json.dumps(model_config)
    
    def _print_feature_config(self):
        """Print the current experiment's feature configuration"""
        features = self.config.get("features", {})
        model_config = self.config.get("model", {})
        print("  Feature Configuration:")
        
        # x_traj features
        traj_features = []
        if features.get("use_long", False):
            traj_features.append("long")
        if features.get("use_lat", False):
            traj_features.append("lat")
        if features.get("use_distance", False):
            traj_features.append("distance")
        if features.get("use_minute", False):
            traj_features.append("minute")
        if features.get("use_momentum", False):
            traj_features.append("momentum")
        if features.get("use_bearing", False):
            traj_features.append("bearing")
        
        # x_additional features
        add_features = []
        if features.get("use_is_holiday", False):
            add_features.append("is_holiday")
        if features.get("use_weak_day", False):
            add_features.append("weekday")
        if features.get("use_timeslot", False):
            add_features.append("timeslot")
        
        # Time2Vec status
        has_time2vec = model_config.get("positional_encoding", "default") != None
        time2vec_status = "Enabled" if has_time2vec else "Disabled"
        
        print(f"    x_traj:       [{', '.join(traj_features) if traj_features else 'None'}]")
        print(f"    x_additional: [{', '.join(add_features) if add_features else 'None'}]")
        print(f"    Time2Vec:     {time2vec_status}")


def get_experiment_configs():
    """
    Get all experiment configurations.
    Part 1 (0–3): Incremental build-up. Part 2 (4–5): Group ablation. Part 3 (6–7): Single-feature. Part 4 (8–9): Momentum.
    """
    
    common_params = {
        "batch_size": SELECTED_BATCH_SIZE,
        "sequence_size": [16],
        "stride_size": 1,
        "epochs": SELECTED_EPOCHS,
        "split": 20,
        "hidden_dim": 64,
        "transformer_linear_dim": 512,
        "transformer_layer_count": 4,
    }
    
    experiments = {
        # ---------------------------------------------------------------------
        # Part 1: Incremental Build-up (Exp 0–3) — 保持不变
        # ---------------------------------------------------------------------
        0: {
            "description": "Temporal Baseline (time only, no spatial, no Time2Vec)",
            "phase": "Incremental",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": False,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            "model": {"positional_encoding": None},
            **common_params,
        },
        1: {
            "description": "+ Distance (add distance to home)",
            "phase": "Incremental",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            "model": {"positional_encoding": None},
            **common_params,
        },
        2: {
            "description": "+ GPS (add longitude/latitude)",
            "phase": "Incremental",
            "features": {
                "use_long": True,
                "use_lat": True,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            "model": {"positional_encoding": None},
            **common_params,
        },
        3: {
            "description": "+ Time2Vec = Full Model (complete config)",
            "phase": "Incremental",
            "features": {
                "use_long": True,
                "use_lat": True,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
        # ---------------------------------------------------------------------
        # Part 2: Group Ablation — Temporal vs Spatial vs Motion
        # ---------------------------------------------------------------------
        4: {
            "description": "Full − Spatial (temporal only, full pipeline)",
            "phase": "GroupAblation",
            "ablation_from": 3,
            "removed_feature": "spatial_group",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": False,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
        5: {
            "description": "Full − Temporal (spatial only: distance + GPS)",
            "phase": "GroupAblation",
            "ablation_from": 3,
            "removed_feature": "temporal_group",
            "features": {
                "use_long": True,
                "use_lat": True,
                "use_distance": True,
                "use_minute": False,
                "use_momentum": False,
                "use_is_holiday": False,
                "use_weak_day": False,
                "use_timeslot": False,
            },
            "model": {"positional_encoding": None},
            **common_params,
        },
        # ---------------------------------------------------------------------
        # Part 3: Key Single-feature Ablation
        # ---------------------------------------------------------------------
        6: {
            "description": "Full − Distance (ablation: remove distance only)",
            "phase": "SingleAblation",
            "ablation_from": 3,
            "removed_feature": "distance",
            "features": {
                "use_long": True,
                "use_lat": True,
                "use_distance": False,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
        7: {
            "description": "Full − GPS (ablation: remove lon/lat only)",
            "phase": "SingleAblation",
            "ablation_from": 3,
            "removed_feature": "GPS",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
        # ---------------------------------------------------------------------
        # Part 4: Momentum Module — PR trade-off (separate from main ablation)
        # ---------------------------------------------------------------------
        8: {
            "description": "Full + Momentum (PR trade-off: Recall↑ Precision↓)",
            "phase": "Momentum",
            "features": {
                "use_long": True,
                "use_lat": True,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": True,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
        9: {
            "description": "Full + Momentum − GPS (optional: momentum vs weak spatial)",
            "phase": "Momentum",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": True,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
    }
    
    return experiments


def print_experiment_design():
    """Print experiment design overview"""
    print("\n" + "="*100)
    print("Ablation Study Design Overview")
    print("="*100)
    
    print("\n[Part 1: Incremental Build-up] 保持不变")
    print("-"*100)
    print(f"{'Exp':^4} | {'Description':<50} | {'Added Feature/Component':^25}")
    print("-"*100)
    for exp_id, desc, added in [
        (0, "Temporal Baseline (minute placeholder, no spatial, no Time2Vec)", "Baseline"),
        (1, "+ Distance", "+ distance"),
        (2, "+ GPS", "+ long/lat"),
        (3, "+ Time2Vec = Full Model", "+ Time2Vec"),
    ]:
        print(f"{exp_id:^4} | {desc:<50} | {added:^25}")
    
    print("\n[Part 2: Group Ablation] Temporal vs Spatial vs Motion — 谁最关键")
    print("-"*100)
    print(f"{'Exp':^4} | {'Description':<50} | {'Removed':^25}")
    print("-"*100)
    for exp_id, desc, removed in [
        (4, "Full − Spatial (temporal only, full pipeline)", "- distance + GPS"),
        (5, "Full − Temporal (spatial only: distance + GPS)", "- temporal + Time2Vec"),
    ]:
        print(f"{exp_id:^4} | {desc:<50} | {removed:^25}")
    
    print("\n[Part 3: Key Single-feature Ablation] 最关键 2 条")
    print("-"*100)
    print(f"{'Exp':^4} | {'Description':<50} | {'Removed':^25}")
    print("-"*100)
    for exp_id, desc, removed in [
        (6, "Full − Distance", "- distance only"),
        (7, "Full − GPS", "- lon/lat only"),
    ]:
        print(f"{exp_id:^4} | {desc:<50} | {removed:^25}")
    
    print("\n[Part 4: Momentum Module] PR trade-off，单独放置")
    print("-"*100)
    print(f"{'Exp':^4} | {'Description':<50} | {'Purpose':^30}")
    print("-"*100)
    for exp_id, desc, purpose in [
        (8, "Full + Momentum", "Recall↑ Precision↓"),
        (9, "Full + Momentum − GPS (optional)", "Momentum 部分替代 GPS?"),
    ]:
        print(f"{exp_id:^4} | {desc:<50} | {purpose:^30}")
    
    print("="*100)


def generate_summary_table(results):
    """Generate experiment results summary table as string"""
    lines = []
    lines.append("="*120)
    lines.append("Experiment Results Summary (Summary Metrics)")
    lines.append("="*120)
    
    # Header
    header = f"{'Exp':^4} | {'Phase':^12} | {'Description':<40} | {'Accuracy':^12} | {'Precision':^12} | {'Recall':^12} | {'F1-Score':^12}"
    lines.append(header)
    lines.append("-"*120)
    
    # Collect valid results
    valid_metrics = []
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        if "metrics" in result and result["metrics"] is not None:
            metrics = result["metrics"]
            if metrics.get("accuracy") is not None:
                valid_metrics.append((exp_id, metrics))
    
    # Find best metrics
    best_accuracy = max((m["accuracy"] for _, m in valid_metrics), default=0)
    best_f1 = max((m["f1_score"] for _, m in valid_metrics), default=0)
    
    phase_map = {
        0: "Incremental", 1: "Incremental", 2: "Incremental", 3: "Incremental",
        4: "GroupAbl", 5: "GroupAbl",
        6: "SingleAbl", 7: "SingleAbl",
        8: "Momentum", 9: "Momentum",
    }
    
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        exp_id_int = int(exp_id)
        description = result.get("description", "N/A")[:40]
        phase = phase_map.get(exp_id_int, "Unknown")
        
        if "error" in result:
            lines.append(f"{exp_id:^4} | {phase:^12} | {description:<40} | {'ERROR':^12} | {'ERROR':^12} | {'ERROR':^12} | {'ERROR':^12}")
        elif "metrics" in result and result["metrics"] is not None:
            metrics = result["metrics"]
            acc, prec, rec, f1 = metrics.get("accuracy"), metrics.get("precision"), metrics.get("recall"), metrics.get("f1_score")
            acc_std = metrics.get("accuracy_std")
            prec_std = metrics.get("precision_std")
            rec_std = metrics.get("recall_std")
            f1_std = metrics.get("f1_score_std")
            
            def _fmt(v, s):
                if v is None: return "N/A"
                return f"{v:.2f}±{s:.2f}%" if s is not None else f"{v:.2f}%"
            acc_str = _fmt(acc, acc_std)
            prec_str = _fmt(prec, prec_std)
            rec_str = _fmt(rec, rec_std)
            f1_str = _fmt(f1, f1_std)
            
            if acc == best_accuracy and acc is not None:
                acc_str = f"*{acc_str}"
            if f1 == best_f1 and f1 is not None:
                f1_str = f"*{f1_str}"
            
            lines.append(f"{exp_id:^4} | {phase:^12} | {description:<40} | {acc_str:^12} | {prec_str:^12} | {rec_str:^12} | {f1_str:^12}")
        else:
            lines.append(f"{exp_id:^4} | {phase:^12} | {description:<40} | {'N/A':^12} | {'N/A':^12} | {'N/A':^12} | {'N/A':^12}")
    
    lines.append("-"*120)
    lines.append("Note: * = best for that metric. Values are mean ± std over {} seeds.".format(len(ABLATION_SEEDS)))
    lines.append("="*120)
    
    return "\n".join(lines)


def generate_incremental_analysis(results):
    """Generate incremental build-up analysis (Part 1: Exp 0–3) as string"""
    lines = []
    lines.append("="*100)
    lines.append("Part 1: Incremental Build-up Analysis")
    lines.append("="*100)
    
    incremental_steps = [
        ("Exp 0 -> 1", 0, 1, "+ Distance", "Add distance to home"),
        ("Exp 1 -> 2", 1, 2, "+ GPS", "Add longitude/latitude"),
        ("Exp 2 -> 3", 2, 3, "+ Time2Vec", "Add Time2Vec = Full Model"),
    ]
    
    lines.append(f"{'Step':^12} | {'Feature Change':^18} | {'Description':^22} | {'Acc Change':^18} | {'F1 Change':^18}")
    lines.append("-"*100)
    
    for name, exp_a, exp_b, change, explanation in incremental_steps:
        res_a = results.get(str(exp_a), results.get(exp_a, {})).get("metrics", {})
        res_b = results.get(str(exp_b), results.get(exp_b, {})).get("metrics", {})
        
        if res_a and res_b:
            acc_a = res_a.get("accuracy")
            acc_b = res_b.get("accuracy")
            f1_a = res_a.get("f1_score")
            f1_b = res_b.get("f1_score")
            
            if acc_a is not None and acc_b is not None:
                acc_delta = acc_b - acc_a
                acc_str = f"{acc_a:.1f}->{acc_b:.1f} ({'+' if acc_delta >= 0 else ''}{acc_delta:.2f})"
            else:
                acc_str = "N/A"
            
            if f1_a is not None and f1_b is not None:
                f1_delta = f1_b - f1_a
                f1_str = f"{f1_a:.1f}->{f1_b:.1f} ({'+' if f1_delta >= 0 else ''}{f1_delta:.2f})"
            else:
                f1_str = "N/A"
            
            lines.append(f"{name:^12} | {change:^18} | {explanation:^22} | {acc_str:^18} | {f1_str:^18}")
        else:
            lines.append(f"{name:^12} | {change:^18} | {explanation:^22} | {'N/A':^18} | {'N/A':^18}")
    
    lines.append("="*100)
    
    return "\n".join(lines)


def generate_ablation_analysis(results):
    """Generate Part 2 (group) + Part 3 (single-feature) ablation analysis as string"""
    lines = []
    lines.append("="*100)
    lines.append("Part 2 & 3: Group + Single-feature Ablation Analysis")
    lines.append("="*100)
    
    ablation_comparisons = [
        ("Exp 3 -> 4", 3, 4, "- Spatial group", "Spatial (distance+GPS) contribution"),
        ("Exp 3 -> 5", 3, 5, "- Temporal group", "Temporal+Time2Vec contribution"),
        ("Exp 3 -> 6", 3, 6, "- Distance", "Distance (key single) contribution"),
        ("Exp 3 -> 7", 3, 7, "- GPS", "GPS (key single) contribution"),
    ]
    
    lines.append(f"{'Comparison':^12} | {'Removed':^18} | {'Verification Target':^25} | {'Acc Change':^18} | {'Conclusion':^20}")
    lines.append("-"*100)
    
    res_full = results.get("3", results.get(3, {})).get("metrics", {})
    
    for name, exp_full, exp_ablate, removed, target in ablation_comparisons:
        res_ablate = results.get(str(exp_ablate), results.get(exp_ablate, {})).get("metrics", {})
        
        if res_full and res_ablate:
            acc_full = res_full.get("accuracy")
            acc_ablate = res_ablate.get("accuracy")
            
            if acc_full is not None and acc_ablate is not None:
                delta = acc_full - acc_ablate  # Positive value means performance drop after removal, i.e., feature contributes
                acc_str = f"{acc_full:.1f}->{acc_ablate:.1f} ({'-' if delta >= 0 else '+'}{abs(delta):.2f})"
                
                if delta > 2:
                    conclusion = f"Important (+{delta:.1f}%)"
                elif delta > 0.5:
                    conclusion = f"Helpful (+{delta:.1f}%)"
                elif delta > -0.5:
                    conclusion = "Negligible"
                else:
                    conclusion = f"Possibly redundant ({delta:.1f}%)"
            else:
                acc_str = "N/A"
                conclusion = "N/A"
            
            lines.append(f"{name:^12} | {removed:^18} | {target:^25} | {acc_str:^18} | {conclusion:^20}")
        else:
            lines.append(f"{name:^12} | {removed:^18} | {target:^25} | {'N/A':^18} | {'N/A':^20}")
    
    lines.append("="*100)
    
    return "\n".join(lines)


def generate_special_analysis(results):
    """Generate Part 4: Momentum / PR trade-off analysis as string"""
    lines = []
    lines.append("="*100)
    lines.append("Part 4: Momentum Module — PR Trade-off Analysis")
    lines.append("="*100)
    
    comparisons = [
        ("Exp 3 -> 8", 3, 8, "+ Momentum", "PR trade-off (Recall↑ Precision↓)"),
        ("Exp 8 -> 9", 8, 9, "- GPS (w/ momentum)", "Momentum 部分替代 GPS? 弱空间下更明显?"),
    ]
    
    lines.append(f"{'Comparison':^12} | {'Change':^22} | {'Purpose':^35} | {'Acc Change':^14} | {'Conclusion':^18}")
    lines.append("-"*110)
    
    for name, exp_a, exp_b, change, purpose in comparisons:
        res_a = results.get(str(exp_a), results.get(exp_a, {})).get("metrics", {})
        res_b = results.get(str(exp_b), results.get(exp_b, {})).get("metrics", {})
        
        if res_a and res_b:
            acc_a = res_a.get("accuracy")
            acc_b = res_b.get("accuracy")
            rec_a, rec_b = res_a.get("recall"), res_b.get("recall")
            prec_a, prec_b = res_a.get("precision"), res_b.get("precision")
            
            if acc_a is not None and acc_b is not None:
                delta = acc_b - acc_a
                acc_str = f"{acc_a:.1f}->{acc_b:.1f} ({'+' if delta >= 0 else ''}{delta:.2f})"
                if "3 -> 8" in name and rec_a is not None and rec_b is not None and prec_a is not None and prec_b is not None:
                    conclusion = f"R:{rec_a:.1f}->{rec_b:.1f} P:{prec_a:.1f}->{prec_b:.1f}"
                elif "8 -> 9" in name and delta > 0:
                    conclusion = "Momentum 可部分替代 GPS"
                elif "8 -> 9" in name and delta <= 0:
                    conclusion = "GPS 仍重要"
                else:
                    conclusion = f"Δ {delta:+.2f}%"
            else:
                acc_str = "N/A"
                conclusion = "N/A"
            lines.append(f"{name:^12} | {change:^22} | {purpose:^35} | {acc_str:^14} | {conclusion:^18}")
        else:
            lines.append(f"{name:^12} | {change:^22} | {purpose:^35} | {'N/A':^14} | {'N/A':^18}")
    
    lines.append("="*100)
    
    return "\n".join(lines)


def generate_key_findings(results):
    """Generate key findings summary as string"""
    lines = []
    lines.append("="*100)
    lines.append("Key Findings Summary")
    lines.append("="*100)
    
    findings = []
    res_0 = results.get("0", results.get(0, {})).get("metrics", {})
    res_3 = results.get("3", results.get(3, {})).get("metrics", {})
    
    if res_0 and res_0.get("accuracy"):
        findings.append(f"1. Temporal Baseline (Exp 0) Accuracy: {res_0['accuracy']:.2f}%")
    
    if res_3 and res_3.get("accuracy"):
        findings.append(f"2. Full Model (Exp 3) Accuracy: {res_3['accuracy']:.2f}%")
        if res_0 and res_0.get("accuracy"):
            findings.append(f"   -> vs baseline: {res_3['accuracy'] - res_0['accuracy']:+.2f}%")
    
    res_2 = results.get("2", results.get(2, {})).get("metrics", {})
    if res_2 and res_3 and res_2.get("accuracy") and res_3.get("accuracy"):
        c = res_3["accuracy"] - res_2["accuracy"]
        s = "Important" if c > 1 else "Helpful" if c > 0.5 else "Optional" if c > -0.5 else "Possibly redundant"
        findings.append(f"\n3. Time2Vec (Exp 2->3): {'+' if c >= 0 else ''}{c:.2f}% ({s})")
    
    # Part 2 & 3: group + single-feature contributions (Exp 3 vs 4,5,6,7)
    contribs = []
    for exp_id, label in [(4, "Spatial group"), (5, "Temporal group"), (6, "Distance"), (7, "GPS")]:
        r = results.get(str(exp_id), results.get(exp_id, {})).get("metrics", {})
        if res_3 and r and res_3.get("accuracy") and r.get("accuracy"):
            contribs.append((label, res_3["accuracy"] - r["accuracy"]))
    if contribs:
        contribs.sort(key=lambda x: x[1], reverse=True)
        findings.append("\n4. Group/Single Ablation (Temporal vs Spatial vs Motion):")
        for name, c in contribs:
            s = "Important" if c > 1.5 else "Helpful" if c > 0.5 else "Optional" if c > -0.5 else "Possibly redundant"
            findings.append(f"   {name}: {'+' if c >= 0 else ''}{c:.2f}% ({s})")
    
    # Part 4: Momentum PR trade-off (Exp 3 vs 8, optional 8 vs 9)
    res_8 = results.get("8", results.get(8, {})).get("metrics", {})
    if res_3 and res_8 and res_3.get("accuracy") and res_8.get("accuracy"):
        delta = res_8["accuracy"] - res_3["accuracy"]
        findings.append(f"\n5. Momentum (Exp 3->8) PR trade-off: Acc {'+' if delta >= 0 else ''}{delta:.2f}%; Recall↑ Precision↓")
    res_9 = results.get("9", results.get(9, {})).get("metrics", {})
    if res_8 and res_9 and res_8.get("accuracy") and res_9.get("accuracy"):
        d = res_9["accuracy"] - res_8["accuracy"]
        findings.append(f"6. Full+Momentum−GPS (Exp 9 vs 8): {'+' if d >= 0 else ''}{d:.2f}% — momentum 部分替代 GPS?")
    
    for finding in findings:
        lines.append(finding)
    
    lines.append("\n" + "="*100)
    
    return "\n".join(lines)


def aggregate_metrics(metrics_list):
    """
    Aggregate metrics over multiple seeds: mean ± std for accuracy, precision, recall, f1.
    Returns dict with e.g. accuracy (mean), accuracy_std, ...; other keys from first item.
    """
    valid = [m for m in metrics_list if m and m.get("error") is None and m.get("accuracy") is not None]
    if not valid:
        return metrics_list[0] if metrics_list else {}
    out = {}
    for k in ("accuracy", "precision", "recall", "f1_score"):
        vals = [m[k] for m in valid if m.get(k) is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 2)
            out[f"{k}_std"] = round(float(np.std(vals)), 2)
    for k, v in valid[0].items():
        if k not in out and not k.endswith("_std"):
            out[k] = v
    return out


def run_experiments_for_one_dataset(data_file, experiment_configs, experiments_to_run, seeds):
    """
    Run the given experiments on a single data file with the given seeds.
    Returns dict: exp_id -> { "description", "phase", "config", "metrics" (aggregated), "metrics_by_seed" }.
    """
    results = {}
    for exp_id in experiments_to_run:
        config = experiment_configs[exp_id]
        experiment = AblationExperiment(exp_id, config["description"], config)
        metrics_by_seed = {}
        for seed in seeds:
            try:
                pp = experiment.run_training(seed=seed, data_storage_filename=data_file)
                metrics, y_true, y_prob, y_pred = experiment.run_evaluation(
                    "latest", pp_instance=pp, data_storage_filename=data_file
                )
                metrics_by_seed[seed] = metrics
                acc = metrics.get("accuracy")
                print(f"\n[OK] Experiment {exp_id} seed={seed} (data={data_file}) completed! Accuracy: {acc}%")
            except Exception as e:
                print(f"\n[FAILED] Experiment {exp_id} seed={seed} (data={data_file}) failed: {str(e)}")
                import traceback
                traceback.print_exc()
                metrics_by_seed[seed] = {"error": str(e)}
        agg = aggregate_metrics([metrics_by_seed[s] for s in seeds])
        results[exp_id] = {
            "description": config["description"],
            "phase": config.get("phase", "Unknown"),
            "config": config,
            "metrics": agg,
            "metrics_by_seed": metrics_by_seed,
        }
        if agg.get("accuracy") is not None:
            std = agg.get("accuracy_std")
            print(f"\n[Exp {exp_id}] Data={data_file} Aggregated over {len(seeds)} seeds: Acc {agg['accuracy']}%" + (f" ± {std}" if std is not None else ""))
    return results


def format_comparison_table(results_by_dataset, metric_key="accuracy"):
    """
    results_by_dataset: { data_file: { exp_id: { "metrics": {...}, "description": ... } } }.
    Returns a string table: rows = experiments, columns = datasets; cell = metric (single value or mean±std).
    """
    data_files = list(results_by_dataset.keys())
    if not data_files:
        return "No data."
    all_exp_ids = set()
    for per_file in results_by_dataset.values():
        all_exp_ids.update(per_file.keys())
    exp_ids = sorted(all_exp_ids)
    # Short names for columns (filename only, or Dataset 1/2/3)
    col_labels = [os.path.basename(f) if len(os.path.basename(f)) <= 20 else f"DS{i+1}" for i, f in enumerate(data_files)]
    # Build header
    width_desc = 42
    width_cell = 14
    header = f"{'Exp':^4} | {'Description':<{width_desc}} |"
    for lbl in col_labels:
        header += f" {lbl[:width_cell]:^{width_cell}} |"
    lines = [header, "-" * len(header)]
    phase_map = {
        0: "Incremental", 1: "Incremental", 2: "Incremental", 3: "Incremental",
        4: "GroupAbl", 5: "GroupAbl", 6: "SingleAbl", 7: "SingleAbl",
        8: "Momentum", 9: "Momentum",
    }
    for exp_id in exp_ids:
        desc = ""
        for per_file in results_by_dataset.values():
            if exp_id in per_file:
                desc = (per_file[exp_id].get("description") or "N/A")[:width_desc]
                break
        row = f"{exp_id:^4} | {desc:<{width_desc}} |"
        for data_file in data_files:
            per_file = results_by_dataset.get(data_file, {})
            res = per_file.get(exp_id, {})
            metrics = res.get("metrics") or res
            val = metrics.get(metric_key)
            std = metrics.get(f"{metric_key}_std")
            if val is None:
                cell = "N/A"
            else:
                cell = f"{val:.2f}±{std:.2f}" if std is not None else f"{val:.2f}"
            row += f" {cell:^{width_cell}} |"
        lines.append(row)
    lines.append("-" * len(header))
    return "\n".join(lines)


def print_comparison_table(results_by_dataset, metric_key="accuracy"):
    """Print experiment × dataset comparison table (and optionally save)."""
    title = f"Experiment × Dataset Comparison ({metric_key})"
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(format_comparison_table(results_by_dataset, metric_key=metric_key))
    print("=" * 100)


def save_preds_per_experiment(exp_id, y_true, y_prob, y_pred, timestamp, seed=None):
    """
    Save per-experiment (and per-seed) predictions: preds_probs.npz.
    Returns list of saved file paths.
    """
    if y_true is None or y_prob is None or y_pred is None:
        return []
    os.makedirs(RESULTS_DIR, exist_ok=True)
    base = f"Exp{exp_id}_seed{seed}_{timestamp}" if seed is not None else f"Exp{exp_id}_{timestamp}"
    npz_path = os.path.join(RESULTS_DIR, f"preds_probs_{base}.npz")
    np.savez(npz_path, y_true=y_true, y_prob=y_prob, y_pred=y_pred)
    return [npz_path]


def save_analysis_report(results, timestamp):
    """Legacy: report file writing removed. Use comparison JSON from main() instead. Returns empty list."""
    return []


def print_summary_table(results):
    """Print experiment results summary table"""
    print(generate_summary_table(results))


def print_incremental_analysis(results):
    """Print incremental mainline analysis"""
    print(generate_incremental_analysis(results))


def print_ablation_analysis(results):
    """Print ablation validation analysis"""
    print(generate_ablation_analysis(results))


def print_special_analysis(results):
    """Print special experiment analysis"""
    print(generate_special_analysis(results))


def print_key_findings(results):
    """Print key findings summary"""
    print(generate_key_findings(results))


def main():
    """Main function: Run ablation experiments with multi-dataset comparison."""
    
    print("="*100)
    print("Ablation Study — Multi-Dataset Comparison")
    print("Part 1: Incremental | Part 2: Group abl | Part 3: Single-feature | Part 4: Momentum (PR trade-off)")
    print("="*100)
    
    seeds = select_seed_mode()
    n_datasets = select_num_datasets_for_comparison()
    data_files = select_data_files_for_comparison(n_datasets)
    select_batch_size()
    select_epochs()
    print_experiment_design()
    experiment_configs = get_experiment_configs()
    
    print("\nSelect experiments to run:")
    print("1. Run all experiments (0-9)")
    print("2. Part 1 only — Incremental build-up (0-3)")
    print("3. Part 2+3 only — Group + Single-feature ablation (4-7)")
    print("4. Part 4 only — Momentum / PR trade-off (8-9; Exp 9 optional)")
    print("5. Run a single experiment")
    print("6. Run multiple experiments (custom)")
    
    choice = input("\nEnter your choice (1-6): ").strip()
    
    experiments_to_run = []
    
    if choice == "1":
        experiments_to_run = list(range(10))
        print("Running all: Exp 0-9")
    elif choice == "2":
        experiments_to_run = list(range(4))
        print("Running Part 1: Exp 0-3")
    elif choice == "3":
        experiments_to_run = list(range(4, 8))
        print("Running Part 2+3: Exp 4-7")
    elif choice == "4":
        run_9 = input("Include Exp 9 (Full+Momentum−GPS)? [y/N]: ").strip().lower() == "y"
        experiments_to_run = [8, 9] if run_9 else [8]
        print("Running Part 4: Exp 8" + (" and 9" if run_9 else ""))
    elif choice == "5":
        exp_id = int(input("Enter experiment number (0-9): ").strip())
        if 0 <= exp_id <= 9:
            experiments_to_run = [exp_id]
        else:
            print("Invalid experiment number")
            return
    elif choice == "6":
        exp_ids = input("Enter experiment numbers (comma-separated, 0-9): ").strip().split(",")
        experiments_to_run = [int(x.strip()) for x in exp_ids if x.strip().isdigit() and 0 <= int(x.strip()) <= 9]
        if not experiments_to_run:
            print("Invalid experiment numbers")
            return
    else:
        print("Invalid choice")
        return
    
    print(f"\nSeeds: {seeds} | Datasets: {data_files} | Experiments: {experiments_to_run}")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_by_dataset = {}
    
    for data_file in data_files:
        print(f"\n{'#'*80}")
        print(f"# Running on dataset: {data_file}")
        print(f"{'#'*80}")
        results_by_dataset[data_file] = run_experiments_for_one_dataset(
            data_file, experiment_configs, experiments_to_run, seeds
        )
    
    print_comparison_table(results_by_dataset, metric_key="accuracy")
    print_comparison_table(results_by_dataset, metric_key="f1_score")
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    comparison_file = os.path.join(RESULTS_DIR, f"comparison_{timestamp}.json")
    with open(comparison_file, "w", encoding="utf-8") as f:
        json.dump(results_by_dataset, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nComparison saved to: {comparison_file}")


if __name__ == "__main__":
    main()
