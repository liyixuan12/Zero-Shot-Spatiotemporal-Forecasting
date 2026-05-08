"""
窗口多步预测数据处理器
生成历史窗口和未来时间槽标签

数据格式:
- 输入: 历史N个时间槽的特征序列 (window_size, features)
- 输出: 未来M个时间槽的标签 (num_future_slots,)

示例（window_size=8, num_future_slots=4）:
- 输入: t-7, t-6, t-5, t-4, t-3, t-2, t-1, t 的特征
- 输出: t+1, t+2, t+3, t+4 的标签（15min, 30min, 45min, 60min）
"""

import json
import os
import numpy as np
import torch

from data.json_file_procurer import json_file_procurer
from data.internal.data_processing import data_processing_util


class window_multistep_data_procurer(json_file_procurer):
    """
    窗口多步预测数据处理器
    """
    
    def _process(self, loaded_raw_data, **kwargs) -> list[tuple[torch.utils.data.TensorDataset]]:
        """
        处理数据为窗口多步预测格式
        """
        # 获取配置
        features_config_str = os.environ.get("WINDOW_MULTISTEP_FEATURES", "{}")
        window_size = int(os.environ.get("WINDOW_SIZE", "8"))
        num_future_slots = int(os.environ.get("NUM_FUTURE_SLOTS", "4"))
        
        try:
            features_config = json.loads(features_config_str) if features_config_str else {}
        except json.JSONDecodeError as e:
            print(f"[ERROR] 无法解析特征配置: {e}")
            features_config = {}
        
        # 默认配置
        default_config = {
            "use_long": True,
            "use_lat": True,
            "use_distance": True,
            "use_minute": True,
            "use_momentum": False,
            "use_bearing": False,
            "use_is_holiday": True,
            "use_weak_day": True,
            "use_timeslot": True,
        }
        
        for key, value in default_config.items():
            if key not in features_config:
                features_config[key] = value
        
        print(f"\n{'='*80}")
        print(f"窗口多步预测数据处理")
        print(f"{'='*80}")
        print(f"历史窗口: {window_size} 个时间槽 ({window_size * 15} 分钟)")
        print(f"预测目标: {num_future_slots} 个时间槽 ({num_future_slots * 15} 分钟)")
        print(f"特征配置: {features_config}")
        print(f"{'='*80}\n")
        
        # 加载原始数据
        json_data = json.loads(loaded_raw_data)
        
        all_datasets = []
        for index in range(0, len(json_data), 2):
            home_coordinate = json_data[index]['coordinate']
            user_data = json_data[index + 1]
            
            user_datasets = self._process_user_window(
                home_coordinate,
                user_data,
                features_config,
                window_size,
                num_future_slots,
                kwargs.get("split", 0.8)
            )
            
            all_datasets.append(user_datasets)
        
        return all_datasets
    
    def _process_user_window(
        self, 
        home_coordinate, 
        user_data, 
        features_config,
        window_size,
        num_future_slots,
        train_split=0.8
    ):
        """
        处理单个用户的数据为窗口格式
        """
        # 使用标准数据处理获取完整数据
        processed_datasets = data_processing_util.process_user(
            home_coordinate,
            user_data,
            min_date=None,
            max_date=None,
            extra_days=None,
            extrapolate_to=None,
            validation_split=train_split,
            enable_momentum=features_config.get("use_momentum", False),
            enable_bearing=features_config.get("use_bearing", False)
        )
        
        train_dataset, val_dataset = processed_datasets
        
        # 转换为窗口格式
        train_window = self._convert_to_window_format(
            train_dataset, features_config, window_size, num_future_slots, "训练集"
        )
        
        val_window = self._convert_to_window_format(
            val_dataset, features_config, window_size, num_future_slots, "验证集"
        )
        
        return (train_window, val_window)
    
    def _convert_to_window_format(
        self, 
        dataset, 
        features_config, 
        window_size,
        num_future_slots,
        dataset_name=""
    ):
        """
        将数据集转换为窗口格式
        
        Returns:
            TensorDataset: (window_features, future_labels)
                window_features: (N, window_size, feature_dim)
                future_labels: (N, num_future_slots)
        """
        if dataset is None or len(dataset) == 0:
            return torch.utils.data.TensorDataset(
                torch.empty(0, window_size, 1),
                torch.empty(0, num_future_slots)
            )
        
        x_traj, x_additional, labels = dataset.tensors
        
        days, timeslots_per_day, traj_features = x_traj.shape
        _, _, additional_features = x_additional.shape
        
        print(f"\n[INFO] 处理 {dataset_name}:")
        print(f"  原始形状: {days} 天 × {timeslots_per_day} 时间槽")
        
        # 展平为连续时间序列
        # (days, timeslots, features) -> (days * timeslots, features)
        total_timeslots = days * timeslots_per_day
        
        x_traj_flat = x_traj.reshape(total_timeslots, traj_features)
        x_additional_flat = x_additional.reshape(total_timeslots, additional_features)
        labels_flat = labels.reshape(total_timeslots)
        
        # 为每个时间点提取特征
        all_features = []
        for t in range(total_timeslots):
            features = self._extract_features_at_time(
                t, x_traj_flat, x_additional_flat, features_config
            )
            all_features.append(features)
        
        all_features = torch.stack(all_features)  # (total_timeslots, feature_dim)
        feature_dim = all_features.shape[1]
        
        # 创建窗口样本
        # 需要确保有足够的历史和未来数据
        min_start_idx = window_size - 1  # 需要window_size个历史点
        max_end_idx = total_timeslots - num_future_slots  # 需要num_future_slots个未来点
        
        window_samples = []
        future_labels = []
        
        for current_idx in range(min_start_idx, max_end_idx):
            # 历史窗口: [current_idx - window_size + 1, current_idx + 1)
            window_start = current_idx - window_size + 1
            window_end = current_idx + 1
            
            # 未来标签: [current_idx + 1, current_idx + 1 + num_future_slots)
            future_start = current_idx + 1
            future_end = future_start + num_future_slots
            
            # 提取窗口特征
            window_features = all_features[window_start:window_end]  # (window_size, feature_dim)
            
            # 提取未来标签
            future_label = labels_flat[future_start:future_end]  # (num_future_slots,)
            
            # 检查窗口特征是否包含NaN
            if torch.isnan(window_features).any():
                continue
            
            window_samples.append(window_features)
            future_labels.append(future_label)
        
        if len(window_samples) == 0:
            print(f"  警告: 没有有效样本！")
            return torch.utils.data.TensorDataset(
                torch.empty(0, window_size, feature_dim),
                torch.empty(0, num_future_slots)
            )
        
        X = torch.stack(window_samples)  # (N, window_size, feature_dim)
        y = torch.stack(future_labels)   # (N, num_future_slots)
        
        # 移除所有标签都是NaN的样本
        valid_mask = ~torch.isnan(y).all(dim=1)
        X = X[valid_mask]
        y = y[valid_mask]
        
        print(f"  有效样本数: {X.shape[0]}")
        print(f"  窗口形状: ({X.shape[1]}, {X.shape[2]}) = ({window_size} slots × {feature_dim} features)")
        print(f"  预测目标: {num_future_slots} 个时间槽")
        
        # 统计每个预测槽的信息
        for slot_idx in range(num_future_slots):
            slot_labels = y[:, slot_idx]
            valid_count = (~torch.isnan(slot_labels)).sum().item()
            if valid_count > 0:
                pos_ratio = slot_labels[~torch.isnan(slot_labels)].mean().item()
                minutes = (slot_idx + 1) * 15
                print(f"  +{minutes}min: 有效={valid_count}, 正样本比例={pos_ratio:.4f}")
        
        return torch.utils.data.TensorDataset(X, y)
    
    def _extract_features_at_time(
        self, 
        t, 
        x_traj_flat, 
        x_additional_flat, 
        features_config
    ):
        """提取t时刻的特征"""
        selected_features = []
        
        # x_traj 特征
        traj_feature_idx = 0
        
        if features_config.get("use_long", True):
            selected_features.append(x_traj_flat[t, traj_feature_idx:traj_feature_idx+1])
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        if features_config.get("use_lat", True):
            selected_features.append(x_traj_flat[t, traj_feature_idx:traj_feature_idx+1])
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        if features_config.get("use_distance", True):
            selected_features.append(x_traj_flat[t, traj_feature_idx:traj_feature_idx+1])
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        if features_config.get("use_minute", True):
            selected_features.append(x_traj_flat[t, traj_feature_idx:traj_feature_idx+1])
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        if features_config.get("use_momentum", False) and traj_feature_idx < x_traj_flat.shape[1]:
            selected_features.append(x_traj_flat[t, traj_feature_idx:traj_feature_idx+1])
            traj_feature_idx += 1
        
        if features_config.get("use_bearing", False) and traj_feature_idx < x_traj_flat.shape[1]:
            selected_features.append(x_traj_flat[t, traj_feature_idx:traj_feature_idx+1])
            traj_feature_idx += 1
        
        # x_additional 特征
        additional_feature_idx = 0
        
        if features_config.get("use_is_holiday", True):
            selected_features.append(x_additional_flat[t, additional_feature_idx:additional_feature_idx+2])
            additional_feature_idx += 2
        else:
            additional_feature_idx += 2
        
        if features_config.get("use_weak_day", True):
            selected_features.append(x_additional_flat[t, additional_feature_idx:additional_feature_idx+7])
            additional_feature_idx += 7
        else:
            additional_feature_idx += 7
        
        if features_config.get("use_timeslot", True):
            selected_features.append(x_additional_flat[t, additional_feature_idx:additional_feature_idx+1])
            additional_feature_idx += 1
        else:
            additional_feature_idx += 1
        
        return torch.cat(selected_features)
