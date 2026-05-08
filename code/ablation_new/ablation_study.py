"""
新消融实验脚本
基于主模型的数据处理逻辑，评估各种输入特征对模型性能的影响

主模型特征结构：
- x_traj (future unknown): [long, lat, distance_2_home, minute, momentum(可选)]
- x_additional (future known): [is_holiday(2), weak_day(7), timeslot(1)]

消融实验设计（增量式）：
- Exp 0: 仅 distance (基线 - 最简特征)
- Exp 1: distance + temporal (weekday/holiday)
- Exp 2: distance + temporal + timeslot
- Exp 3: distance + temporal + timeslot + GPS (long/lat)
- Exp 4: distance + temporal + timeslot + GPS + minute [完整配置]
- Exp 5: Exp 4 + momentum (添加动量特征)
- Exp 6: Exp 4 - GPS (消融验证 GPS 重要性)
- Exp 7: Exp 4 - temporal (消融验证时间特征重要性)
- Exp 8: Exp 5 - GPS (momentum但无GPS)
- Exp 9: Exp 8 + bearing (用方向角替代GPS)
- Exp 10: Exp 4 - Time2Vec (消融验证 Time2Vec 重要性)
- Exp 11: Exp 5 - Time2Vec (带momentum时消融Time2Vec)
"""

import os
import sys
import json
import numpy as np
import torch
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 获取项目根目录并切换到该目录（确保相对路径正确工作）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

# 添加项目根目录到路径
sys.path.insert(0, PROJECT_ROOT)

from presence_prediction import presence_prediction

# 数据存储目录
DATA_STORAGE_DIR = os.path.join(PROJECT_ROOT, "data", "local_data", "storage")

# 全局变量：选择的数据文件
SELECTED_DATA_FILE = "imputed_54users_filtered.json"


def list_available_data_files():
    """列出数据存储目录中所有可用的 JSON 数据文件"""
    if not os.path.exists(DATA_STORAGE_DIR):
        print(f"[WARNING] 数据存储目录不存在: {DATA_STORAGE_DIR}")
        return []
    
    json_files = [f for f in os.listdir(DATA_STORAGE_DIR) if f.endswith('.json')]
    json_files.sort()
    return json_files


def select_data_file():
    """交互式数据文件选择"""
    global SELECTED_DATA_FILE
    
    print("\n" + "="*80)
    print("数据文件选择")
    print("="*80)
    
    available_files = list_available_data_files()
    
    if not available_files:
        print("[WARNING] 未找到数据文件，使用默认: imputed_54users_filtered.json")
        return "imputed_54users_filtered.json"
    
    print("\n可用的数据文件:")
    for i, filename in enumerate(available_files, 1):
        # 获取文件大小
        filepath = os.path.join(DATA_STORAGE_DIR, filename)
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        
        # 标记默认文件
        default_mark = " [默认]" if filename == "imputed_54users_filtered.json" else ""
        print(f"  {i}. {filename} ({size_mb:.2f} MB){default_mark}")
    
    print(f"\n  0. 使用默认 (imputed_54users_filtered.json)")
    
    try:
        choice = input("\n选择数据文件（输入编号，或按 Enter 使用默认）: ").strip()
        
        if choice == "" or choice == "0":
            SELECTED_DATA_FILE = "imputed_54users_filtered.json"
        elif choice.isdigit() and 1 <= int(choice) <= len(available_files):
            SELECTED_DATA_FILE = available_files[int(choice) - 1]
        else:
            print("无效选择，使用默认文件。")
            SELECTED_DATA_FILE = "imputed_54users_filtered.json"
    except (ValueError, KeyboardInterrupt):
        print("\n使用默认数据文件。")
        SELECTED_DATA_FILE = "imputed_54users_filtered.json"
    
    print(f"\n>> 已选择数据文件: {SELECTED_DATA_FILE}")
    print("="*80)
    
    return SELECTED_DATA_FILE


class AblationExperiment:
    """消融实验配置类"""
    
    def __init__(self, experiment_id, description, config):
        self.experiment_id = experiment_id
        self.description = description
        self.config = config
    
    def run_training(self):
        """运行训练"""
        print(f"\n{'='*80}")
        print(f"开始运行 Experiment {self.experiment_id}: {self.description}")
        print(f"{'='*80}\n")
        
        # 应用特征配置到环境变量
        self._apply_feature_config()
        
        # 始终使用模型包装器以确保模型参数被应用
        model_config = self.config.get("model", {})
        model_file = "ablation_transformer_wrapper"
        
        # 打印模型配置信息
        print(f"  模型参数: hidden_dim={self.config.get('hidden_dim', 64)}, "
              f"transformer_linear_dim={self.config.get('transformer_linear_dim', 512)}, "
              f"transformer_layer_count={self.config.get('transformer_layer_count', 4)}")
        if "positional_encoding" in model_config:
            print(f"  positional_encoding={model_config.get('positional_encoding')}")
        
        # 创建 presence_prediction 实例
        pp = presence_prediction(
            model_file=model_file,  # 根据配置选择模型
            data_procurer_file="ablation_new_data_procurer",  # 使用新的数据处理器
            data_storage_filename=SELECTED_DATA_FILE,
            data_from_storage=True,
            batch_size=self.config.get("batch_size", 32),
            sequence_size=self.config.get("sequence_size", [16]),
            stride_size=self.config.get("stride_size", 1),
            logging_mode="full",
            extrapolation="none",
            epochs=self.config.get("epochs", 50),
            split=self.config.get("split", 20),
        )
        
        # 运行训练
        pp.train()
        
        return pp
    
    def run_evaluation(self, version, pp_instance=None):
        """运行评估并返回结构化的指标"""
        print(f"\n{'='*80}")
        print(f"评估 Experiment {self.experiment_id}: {self.description}")
        print(f"{'='*80}\n")
        
        # 应用特征配置
        self._apply_feature_config()
        
        # 使用传入的实例或创建新实例
        if pp_instance is None:
            # 始终使用模型包装器以确保模型参数被应用
            model_file = "ablation_transformer_wrapper"
            
            pp = presence_prediction(
                model_file=model_file,
                data_procurer_file="ablation_new_data_procurer",
                data_storage_filename=SELECTED_DATA_FILE,
                data_from_storage=True,
                sequence_size=self.config.get("sequence_size", [16]),
                stride_size=self.config.get("stride_size", 1),
                extrapolation="none",
                version=version,
                split=self.config.get("split", 20),
            )
        else:
            pp = pp_instance
        
        # 计算详细的评估指标
        metrics = self._compute_detailed_metrics(pp, evaluation_split="validation")
        
        return metrics
    
    def _compute_detailed_metrics(self, pp, evaluation_split="validation"):
        """
        计算详细的评估指标（与主模型评估方式一致）
        使用滑动窗口在多个位置进行预测
        
        返回包含 accuracy, precision, recall, f1 等指标的字典
        """
        # 收集所有预测和标签
        all_predictions = []
        all_labels = []
        
        # 准备模型
        pp.model.to(pp.used_accelerator)
        pp.model.eval()
        
        # 评估参数（与主模型一致）
        window_size = 16  # 输入窗口大小（天）
        prediction_length = 1  # 预测长度（天）
        window_offset_step = 1  # 窗口偏移步长（天）
        
        # 获取模型的预测长度配置
        prediction_total_length = getattr(pp.model, 'prediction_total_length', prediction_length)
        
        # 遍历所有用户的数据集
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
                
                # 获取数据
                x_traj, x_additional, labels = dataset.tensors
                x_traj = x_traj.to(pp.used_accelerator)
                x_additional = x_additional.to(pp.used_accelerator)
                labels = labels.to(pp.used_accelerator)
                
                total_days = x_traj.shape[0]
                
                # 检查数据维度是否足够
                min_required_days = window_size + prediction_total_length
                if total_days < min_required_days:
                    print(f"[WARNING] 用户 {user_index} 数据天数({total_days})不足，需要至少 {min_required_days} 天，跳过")
                    continue
                
                # 使用滑动窗口进行多次预测（与主模型评估一致）
                max_offset = total_days - window_size - prediction_total_length
                
                with torch.no_grad():
                    for offset in range(0, max_offset + 1, window_offset_step):
                        try:
                            # 提取窗口数据
                            # 输入：offset 到 offset + window_size
                            # 目标：offset + window_size 到 offset + window_size + prediction_length
                            start_idx = offset
                            end_idx = offset + window_size
                            target_start = end_idx
                            target_end = target_start + prediction_total_length
                            
                            x_input = x_traj[start_idx:end_idx, :, :]
                            x_add_input = x_additional[start_idx:end_idx, :, :]
                            target = labels[target_start:target_end, :]
                            
                            # 设置模型的 max_input_length
                            pp.model.max_input_length = x_input.shape[0]
                            
                            # 模型前向传播
                            outputs = pp.model(
                                x_input,
                                x_add_input,
                                mode="auto-regressive",
                                remove_empty_trailing_slots=False,
                                roll_output=False,
                            )
                            
                            # 处理输出
                            if isinstance(outputs, tuple):
                                outputs = outputs[0]
                            
                            # 创建掩码（过滤 NaN 标签）
                            mask = ~target.isnan()
                            
                            # 应用 sigmoid
                            pred_probs = torch.sigmoid(outputs)
                            
                            # 调整输出形状以匹配目标
                            pred_squeezed = pred_probs.squeeze(-1)
                            
                            # 确保形状匹配
                            if pred_squeezed.shape != target.shape:
                                if len(pred_squeezed.shape) > len(target.shape):
                                    pred_squeezed = pred_squeezed.squeeze()
                                elif len(pred_squeezed.shape) < len(target.shape):
                                    target = target.squeeze()
                            
                            # 应用掩码
                            if mask.sum() == 0:
                                continue
                                
                            filtered_pred = pred_squeezed[mask]
                            filtered_target = target[mask]
                            
                            # 转换为二进制预测
                            binary_pred = (filtered_pred > 0.5).float()
                            
                            # 展平并收集
                            pred_flat = binary_pred.cpu().numpy().flatten()
                            label_flat = filtered_target.cpu().numpy().flatten()
                            
                            all_predictions.extend(pred_flat.tolist())
                            all_labels.extend(label_flat.tolist())
                            
                        except Exception as e:
                            # 静默跳过单个窗口的错误
                            continue
        
        # 计算指标
        if len(all_predictions) == 0 or len(all_labels) == 0:
            return {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "total_samples": 0,
                "positive_samples": 0,
                "negative_samples": 0,
                "error": "无有效数据用于评估"
            }
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        # 计算各项指标
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
        f1 = f1_score(all_labels, all_predictions, zero_division=0)
        
        # 统计样本分布
        total_samples = len(all_labels)
        positive_samples = int(np.sum(all_labels == 1))
        negative_samples = int(np.sum(all_labels == 0))
        
        # 预测结果统计
        predicted_positive = int(np.sum(all_predictions == 1))
        predicted_negative = int(np.sum(all_predictions == 0))
        
        # 混淆矩阵相关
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
        
        return metrics
    
    def _apply_feature_config(self):
        """应用特征配置到环境变量（供数据处理器读取）"""
        feature_config = self.config.get("features", {})
        os.environ["ABLATION_NEW_EXPERIMENT_ID"] = str(self.experiment_id)
        os.environ["ABLATION_NEW_FEATURES"] = json.dumps(feature_config)
        
        # 构建模型配置（包含架构参数）
        model_config = self.config.get("model", {}).copy()
        
        # 始终包含模型架构参数（来自 common_params 或 config）
        if "hidden_dim" in self.config:
            model_config["hidden_dim"] = self.config["hidden_dim"]
        if "transformer_linear_dim" in self.config:
            model_config["transformer_linear_dim"] = self.config["transformer_linear_dim"]
        if "transformer_layer_count" in self.config:
            model_config["transformer_layer_count"] = self.config["transformer_layer_count"]
        
        # 始终设置模型配置（即使为空，wrapper 会使用默认值）
        os.environ["ABLATION_MODEL_CONFIG"] = json.dumps(model_config)
        
        # 设置调试模式（可选）
        if os.environ.get("ABLATION_NEW_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] 应用特征配置: Experiment {self.experiment_id}, {feature_config}")
            print(f"[DEBUG] 应用模型配置: {model_config}")


def get_experiment_configs():
    """
    获取所有实验配置
    
    基于主模型特征的消融实验设计：
    
    主模型特征：
    - x_traj: [long, lat, distance_2_home, minute, momentum(可选)]
    - x_additional: [is_holiday(2), weak_day(7), timeslot(1)]
    
    消融实验（增量式）：
    - Exp 0: 仅 distance (基线)
    - Exp 1: distance + temporal (weekday/holiday)
    - Exp 2: distance + temporal + timeslot
    - Exp 3: distance + temporal + timeslot + GPS
    - Exp 4: distance + temporal + timeslot + GPS + minute [完整配置]
    - Exp 5: Exp 4 + momentum
    - Exp 6: Exp 4 - GPS (消融验证)
    - Exp 7: Exp 4 - temporal (消融验证)
    - Exp 8: Exp 5 - GPS (momentum但无GPS)
    - Exp 9: Exp 8 + bearing (方向角替代GPS)
    """
    
    # 通用训练参数（与主模型保持一致）
    # 模型参数与主模型规范一致：
    # hidden_dim=64, transformer_linear_dim=512, transformer_layer_count=4
    common_params = {
        "batch_size": 32,
        "sequence_size": [16],
        "stride_size": 1,
        "epochs": 10,  # 快速验证用 10，正式实验改为 50
        "split": 20,
        # 模型架构参数（与主模型规范一致）
        "hidden_dim": 64,
        "transformer_linear_dim": 512,
        "transformer_layer_count": 4,
    }
    
    experiments = {
        # ========== Exp 0: 最简基线 ==========
        # 仅使用距离特征
        0: {
            "description": "仅使用 distance 特征 (基线)",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": True,
                "use_minute": False,
                "use_momentum": False,
                "use_is_holiday": False,
                "use_weak_day": False,
                "use_timeslot": True,  # 保留 timeslot 让模型知道预测位置
            },
            **common_params,
        },
        
        # ========== Exp 1: + 时间特征 ==========
        1: {
            "description": "Exp 0 + temporal (weekday/holiday)",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": True,
                "use_minute": False,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
        
        # ========== Exp 2: + timeslot ==========
        # (实际上 timeslot 已经在 Exp 0/1 中，这里确认)
        2: {
            "description": "Exp 1 + timeslot (确认)",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": True,
                "use_minute": False,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
        
        # ========== Exp 3: + GPS 坐标 ==========
        3: {
            "description": "Exp 2 + GPS (long/lat)",
            "features": {
                "use_long": True,
                "use_lat": True,
                "use_distance": True,
                "use_minute": False,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            **common_params,
        },
        
        # ========== Exp 4: + minute [主模型完整配置] ==========
        # 与主模型 (json_file_procurer + Transformer_V2_regressive) 完全一致
        4: {
            "description": "主模型完整配置 (long+lat+dist+min+temporal)",
            "features": {
                "use_long": True,
                "use_lat": True,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": False,  # 主模型默认不使用 momentum
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            },
            # 使用默认 Time2Vec (与主模型一致)
            **common_params,
        },
        
        # ========== Exp 5: + momentum ==========
        5: {
            "description": "Exp 4 + momentum",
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
        
        # ========== Exp 6: 消融 - GPS ==========
        6: {
            "description": "Exp 4 - GPS (消融验证)",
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
        
        # ========== Exp 7: 消融 - temporal ==========
        7: {
            "description": "Exp 4 - temporal (消融验证)",
            "features": {
                "use_long": True,
                "use_lat": True,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": False,
                "use_weak_day": False,
                "use_timeslot": True,
            },
            **common_params,
        },
        
        # ========== Exp 8: 完整配置 + momentum - GPS ==========
        8: {
            "description": "Exp 5 - GPS (momentum但无GPS)",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": True,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
                "use_bearing": False,
            },
            **common_params,
        },
        
        # ========== Exp 9: Exp 8 + bearing (用方向角替代GPS) ==========
        9: {
            "description": "Exp 8 + bearing (方向角替代GPS)",
            "features": {
                "use_long": False,
                "use_lat": False,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": True,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
                "use_bearing": True,
            },
            **common_params,
        },
        
        # ========== Exp 10: Exp 4 - Time2Vec (消融验证) ==========
        # 与 Exp 4 相同特征，但移除 Time2Vec 位置编码
        10: {
            "description": "Exp 4 - Time2Vec (消融验证)",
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
            "model": {
                "positional_encoding": None,  # 移除 Time2Vec
            },
            **common_params,
        },
        
        # ========== Exp 11: Exp 5 - Time2Vec (带momentum时消融Time2Vec) ==========
        # 与 Exp 5 相同特征（含momentum），但移除 Time2Vec
        11: {
            "description": "Exp 5 - Time2Vec (带momentum消融)",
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
            "model": {
                "positional_encoding": None,  # 移除 Time2Vec
            },
            **common_params,
        },
    }
    
    return experiments


def print_summary_table(results):
    """
    打印实验结果汇总表格
    """
    print("\n" + "="*120)
    print("实验结果汇总表 (Summary Metrics)")
    print("="*120)
    
    # 表头
    header = f"{'Exp':^4} | {'Description':<45} | {'Accuracy':^10} | {'Precision':^10} | {'Recall':^10} | {'F1-Score':^10}"
    print(header)
    print("-"*120)
    
    # 收集有效结果用于计算最佳值
    valid_metrics = []
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        if "metrics" in result and result["metrics"] is not None:
            metrics = result["metrics"]
            if metrics.get("accuracy") is not None:
                valid_metrics.append((exp_id, metrics))
    
    # 找出最佳指标
    best_accuracy = max((m["accuracy"] for _, m in valid_metrics), default=0)
    best_precision = max((m["precision"] for _, m in valid_metrics), default=0)
    best_recall = max((m["recall"] for _, m in valid_metrics), default=0)
    best_f1 = max((m["f1_score"] for _, m in valid_metrics), default=0)
    
    # 打印每个实验的结果
    for exp_id, result in sorted(results.items(), key=lambda x: int(x[0])):
        description = result.get("description", "N/A")[:45]
        
        if "error" in result:
            print(f"{exp_id:^4} | {description:<45} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10}")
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
            
            # 为最佳值添加星号标记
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
    
    print("-"*120)
    print("注: * 表示该指标的最佳值")
    print("="*120)


def print_feature_comparison(results, experiment_configs):
    """
    打印特征对比分析
    """
    print("\n" + "="*120)
    print("特征组合对比分析 (Feature Ablation Analysis)")
    print("="*120)
    
    # 对比关键实验
    comparisons = [
        # 增量添加阶段 (Exp 0 → 4)
        ("Exp 0 → 1", 0, 1, "+ temporal (weekday/holiday)", "添加时间上下文"),
        ("Exp 1 → 3", 1, 3, "+ GPS (long/lat)", "添加空间特征"),
        ("Exp 3 → 4", 3, 4, "+ minute", "添加分钟特征"),
        ("Exp 4 → 5", 4, 5, "+ momentum", "添加动量特征"),
        # 消融验证阶段
        ("Exp 4 → 6", 4, 6, "- GPS (ablation)", "验证GPS重要性"),
        ("Exp 4 → 7", 4, 7, "- temporal (ablation)", "验证时间特征重要性"),
        ("Exp 5 → 8", 5, 8, "- GPS (with momentum)", "验证GPS对momentum配置的影响"),
        ("Exp 8 → 9", 8, 9, "+ bearing", "验证方向角能否替代GPS"),
        # Time2Vec 消融验证
        ("Exp 4 → 10", 4, 10, "- Time2Vec (ablation)", "验证Time2Vec重要性"),
        ("Exp 5 → 11", 5, 11, "- Time2Vec (with momentum)", "验证Time2Vec对momentum配置的影响"),
    ]
    
    print(f"{'比较':^12} | {'特征变化':^30} | {'说明':^20} | {'Accuracy Δ':^12} | {'F1-Score Δ':^12}")
    print("-"*120)
    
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
            
            print(f"{name:^12} | {change_desc:<30} | {explanation:<20} | {acc_str:^12} | {f1_str:^12}")
        else:
            print(f"{name:^12} | {change_desc:<30} | {explanation:<20} | {'N/A':^12} | {'N/A':^12}")
    
    print("-"*120)
    print("注: * 表示显著变化 (Δ >= 2%)")
    print("="*120)
    
    # 打印关键发现总结
    print("\n关键发现 (Key Findings):")
    print("-" * 60)
    
    # 检查 Exp 4 vs Exp 6（GPS 的重要性）
    res_4 = results.get("4", results.get(4, {})).get("metrics", {})
    res_6 = results.get("6", results.get(6, {})).get("metrics", {})
    if res_4 and res_6:
        acc_4 = res_4.get("accuracy", 0)
        acc_6 = res_6.get("accuracy", 0)
        if acc_4 and acc_6:
            delta = acc_4 - acc_6
            if delta > 0:
                print(f"  1. GPS 特征贡献: Exp 4 比 Exp 6 准确率高 {delta:.2f}%")
            else:
                print(f"  1. GPS 特征影响不显著或负向（Δ = {delta:.2f}%）")
    
    # 检查 Exp 4 vs Exp 7（temporal 的重要性）
    res_7 = results.get("7", results.get(7, {})).get("metrics", {})
    if res_4 and res_7:
        acc_7 = res_7.get("accuracy", 0)
        if acc_4 and acc_7:
            delta = acc_4 - acc_7
            if delta > 0:
                print(f"  2. 时间特征贡献: Exp 4 比 Exp 7 准确率高 {delta:.2f}%")
            else:
                print(f"  2. 时间特征影响不显著或负向（Δ = {delta:.2f}%）")
    
    # 检查 Exp 5（momentum 的价值）
    res_5 = results.get("5", results.get(5, {})).get("metrics", {})
    if res_4 and res_5:
        acc_5 = res_5.get("accuracy", 0)
        if acc_4 and acc_5:
            delta = acc_5 - acc_4
            status = "有帮助" if delta > 1 else "帮助不大" if delta > -1 else "有负面影响"
            print(f"  3. 动量特征: {status} (Δ = {delta:+.2f}%)")
    
    # 检查 Exp 8（momentum + 无GPS 的表现）
    res_8 = results.get("8", results.get(8, {})).get("metrics", {})
    if res_5 and res_8:
        acc_8 = res_8.get("accuracy", 0)
        if acc_5 and acc_8:
            delta = acc_8 - acc_5
            if delta > 0:
                print(f"  4. Momentum配置下移除GPS: 性能提升 {delta:+.2f}%（GPS仍然无益）")
            else:
                print(f"  4. Momentum配置下移除GPS: 性能变化 {delta:+.2f}%")
    
    # 检查 Exp 9（bearing 方向角的效果）
    res_9 = results.get("9", results.get(9, {})).get("metrics", {})
    if res_8 and res_9:
        acc_9 = res_9.get("accuracy", 0)
        if acc_8 and acc_9:
            delta = acc_9 - acc_8
            if delta > 0.5:
                print(f"  5. 方向角(bearing)特征: 有帮助，性能提升 {delta:+.2f}%")
            elif delta > -0.5:
                print(f"  5. 方向角(bearing)特征: 影响不明显 (Δ = {delta:+.2f}%)")
            else:
                print(f"  5. 方向角(bearing)特征: 可能有负面影响 (Δ = {delta:+.2f}%)")
    
    # 检查 Exp 10（Time2Vec 的重要性 - 基础配置）
    res_10 = results.get("10", results.get(10, {})).get("metrics", {})
    if res_4 and res_10:
        acc_10 = res_10.get("accuracy", 0)
        if acc_4 and acc_10:
            delta = acc_4 - acc_10  # 注意：这里是 Exp4 - Exp10，正值表示 Time2Vec 有正向贡献
            if delta > 0.5:
                print(f"  6. Time2Vec 贡献 (基础配置): 有帮助，移除后性能下降 {delta:.2f}%")
            elif delta > -0.5:
                print(f"  6. Time2Vec 影响 (基础配置): 不明显 (Δ = {delta:+.2f}%)")
            else:
                print(f"  6. Time2Vec 可能有负面影响 (基础配置): 移除后性能提升 {-delta:.2f}%")
    
    # 检查 Exp 11（Time2Vec 的重要性 - 带 momentum）
    res_11 = results.get("11", results.get(11, {})).get("metrics", {})
    if res_5 and res_11:
        acc_11 = res_11.get("accuracy", 0)
        if acc_5 and acc_11:
            delta = acc_5 - acc_11  # Exp5 - Exp11
            if delta > 0.5:
                print(f"  7. Time2Vec 贡献 (带momentum): 有帮助，移除后性能下降 {delta:.2f}%")
            elif delta > -0.5:
                print(f"  7. Time2Vec 影响 (带momentum): 不明显 (Δ = {delta:+.2f}%)")
            else:
                print(f"  7. Time2Vec 可能有负面影响 (带momentum): 移除后性能提升 {-delta:.2f}%")
    
    print("-" * 60)


def main():
    """主函数：运行所有消融实验"""
    
    print("="*80)
    print("新消融实验研究 (New Ablation Study)")
    print("基于主模型特征结构")
    print("="*80)
    
    # 第一步：选择数据文件
    select_data_file()
    print("\n实验配置:")
    print("-" * 60)
    print("主模型特征:")
    print("  - x_traj: [long, lat, distance_2_home, minute, momentum]")
    print("  - x_additional: [is_holiday(2), weak_day(7), timeslot(1)]")
    print("-" * 60)
    print("消融实验设计:")
    print("Exp 0: 仅 distance (基线)")
    print("Exp 1: distance + temporal (weekday/holiday)")
    print("Exp 2: distance + temporal + timeslot")
    print("Exp 3: distance + temporal + timeslot + GPS")
    print("Exp 4: distance + temporal + timeslot + GPS + minute [完整配置]")
    print("Exp 5: Exp 4 + momentum")
    print("Exp 6: Exp 4 - GPS (消融验证)")
    print("Exp 7: Exp 4 - temporal (消融验证)")
    print("Exp 8: Exp 5 - GPS (momentum但无GPS)")
    print("Exp 9: Exp 8 + bearing (方向角替代GPS)")
    print("Exp 10: Exp 4 - Time2Vec (消融验证 Time2Vec)")
    print("Exp 11: Exp 5 - Time2Vec (带momentum消融Time2Vec)")
    print("="*80)
    
    # 获取实验配置
    experiment_configs = get_experiment_configs()
    
    # 询问用户要运行哪些实验
    print("\n请选择要运行的实验:")
    print("1. 运行所有实验 (0-11)")
    print("2. 运行单个实验（输入实验编号 0-11）")
    print("3. 运行多个实验（输入实验编号，用逗号分隔，如：0,1,2）")
    print("4. 仅运行 Time2Vec 消融实验 (10, 11)")
    
    choice = input("\n请输入选择 (1/2/3/4): ").strip()
    
    experiments_to_run = []
    
    if choice == "1":
        experiments_to_run = list(range(12))
    elif choice == "2":
        exp_id = int(input("请输入实验编号 (0-11): ").strip())
        if 0 <= exp_id <= 11:
            experiments_to_run = [exp_id]
        else:
            print("无效的实验编号")
            return
    elif choice == "3":
        exp_ids = input("请输入实验编号（用逗号分隔）: ").strip().split(",")
        experiments_to_run = [int(x.strip()) for x in exp_ids if x.strip().isdigit() and 0 <= int(x.strip()) <= 11]
        if not experiments_to_run:
            print("无效的实验编号")
            return
    elif choice == "4":
        experiments_to_run = [10, 11]
        print("将运行 Time2Vec 消融实验: Exp 10, Exp 11")
    else:
        print("无效的选择")
        return
    
    # 运行实验
    results = {}
    
    for exp_id in experiments_to_run:
        config = experiment_configs[exp_id]
        experiment = AblationExperiment(exp_id, config["description"], config)
        
        try:
            # 运行训练
            pp = experiment.run_training()
            
            # 获取模型版本
            version = "latest"
            
            # 运行评估（传入训练好的 pp 实例以复用模型和数据）
            metrics = experiment.run_evaluation(version, pp_instance=pp)
            
            results[exp_id] = {
                "description": config["description"],
                "config": config,
                "metrics": metrics,
            }
            
            # 即时打印该实验的指标
            print(f"\n✓ Experiment {exp_id} 完成！")
            print(f"  Accuracy:  {metrics.get('accuracy', 'N/A')}%")
            print(f"  Precision: {metrics.get('precision', 'N/A')}%")
            print(f"  Recall:    {metrics.get('recall', 'N/A')}%")
            print(f"  F1-Score:  {metrics.get('f1_score', 'N/A')}%")
            
        except Exception as e:
            print(f"\n✗ Experiment {exp_id} 失败: {str(e)}")
            import traceback
            traceback.print_exc()
            results[exp_id] = {
                "description": config["description"],
                "config": config,
                "error": str(e),
            }
    
    # 保存结果
    results_file = f"ablation_new_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"\n结果已保存到: {results_file}")
    
    # 打印汇总表格
    print_summary_table(results)
    
    # 打印特征对比分析
    print_feature_comparison(results, experiment_configs)


if __name__ == "__main__":
    main()
