"""
多时间槽预测数据处理器
生成未来时间槽的标签用于预测

示例：
- 当前时刻: t
- 特征: 当前时刻的特征
- 标签1: t+1时刻的在场状态（15分钟后）
- 标签2: t+2时刻的在场状态（30分钟后）
"""

import json
import os
import numpy as np
import torch
from datetime import datetime

from data.json_file_procurer import json_file_procurer
from data.internal.data_processing import data_processing_util


class multi_timeslot_data_procurer(json_file_procurer):
    """
    多时间槽预测数据处理器
    为每个当前时刻生成未来多个时间槽的标签
    """
    
    def _process(self, loaded_raw_data, **kwargs) -> list[tuple[torch.utils.data.TensorDataset]]:
        """
        处理数据为多时间槽预测格式
        
        Returns:
            list[tuple[TensorDataset]]: 每个用户的(训练集, 验证集)数据
        """
        # 获取配置
        features_config_str = os.environ.get("MULTI_TIMESLOT_FEATURES", "{}")
        num_future_slots = int(os.environ.get("NUM_FUTURE_SLOTS", "2"))
        
        try:
            features_config = json.loads(features_config_str) if features_config_str else {}
        except json.JSONDecodeError as e:
            print(f"[ERROR] 无法解析特征配置JSON: {features_config_str}, 错误: {e}")
            features_config = {}
        
        # 默认特征配置
        default_config = {
            "use_long": True,
            "use_lat": True,
            "use_distance": True,
            "use_minute": True,
            "use_hour": False,
            "use_momentum": False,
            "use_bearing": False,
            "use_is_holiday": True,
            "use_weak_day": True,
            "use_timeslot": True,
        }
        
        for key, value in default_config.items():
            if key not in features_config:
                features_config[key] = value
        
        print(f"[INFO] 多时间槽预测配置:")
        print(f"  - 预测未来时间槽数: {num_future_slots}")
        print(f"  - 预测时间范围: {num_future_slots * 15}分钟")
        print(f"  - 特征配置: {features_config}")
        
        # 加载原始数据
        json_data = json.loads(loaded_raw_data)
        
        all_datasets = []
        for index in range(0, len(json_data), 2):
            home_coordinate = json_data[index]['coordinate']
            user_data = json_data[index + 1]
            
            # 处理单个用户的数据
            user_datasets = self._process_user_multi_timeslot(
                home_coordinate,
                user_data,
                features_config,
                num_future_slots,
                kwargs.get("split", 0.8)
            )
            
            all_datasets.append(user_datasets)
        
        return all_datasets
    
    def _process_user_multi_timeslot(
        self, 
        home_coordinate, 
        user_data, 
        features_config,
        num_future_slots,
        train_split=0.8
    ):
        """
        处理单个用户的数据为多时间槽预测格式
        
        Args:
            home_coordinate: 家的坐标
            user_data: 用户的轨迹数据
            features_config: 特征配置
            num_future_slots: 预测未来的时间槽数量
            train_split: 训练集比例
            
        Returns:
            tuple: (训练集TensorDataset, 验证集TensorDataset)
        """
        # 首先使用标准数据处理获取完整数据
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
        
        # 转换为多时间槽预测格式
        train_multi_slot = self._convert_to_multi_timeslot(
            train_dataset, features_config, num_future_slots, "训练集"
        )
        
        val_multi_slot = self._convert_to_multi_timeslot(
            val_dataset, features_config, num_future_slots, "验证集"
        )
        
        return (train_multi_slot, val_multi_slot)
    
    def _convert_to_multi_timeslot(
        self, 
        dataset, 
        features_config, 
        num_future_slots,
        dataset_name=""
    ):
        """
        将数据集转换为多时间槽预测格式
        
        Args:
            dataset: TensorDataset with (x_traj, x_additional, labels)
            features_config: 特征配置
            num_future_slots: 预测未来的时间槽数量
            dataset_name: 数据集名称
            
        Returns:
            TensorDataset: (features, future_labels)
                features: (N, feature_dim)
                future_labels: (N, num_future_slots)
        """
        if dataset is None or len(dataset) == 0:
            return torch.utils.data.TensorDataset(
                torch.empty(0, 1),
                torch.empty(0, num_future_slots)
            )
        
        x_traj, x_additional, labels = dataset.tensors
        
        # 原始形状: (days, timeslots, features)
        days, timeslots, traj_features = x_traj.shape
        _, _, additional_features = x_additional.shape
        
        print(f"\n[INFO] 处理 {dataset_name}:")
        print(f"  原始形状: days={days}, timeslots={timeslots}")
        
        # 展平为时间点
        x_traj_flat = x_traj.reshape(-1, traj_features)
        x_additional_flat = x_additional.reshape(-1, additional_features)
        labels_flat = labels.reshape(-1)
        
        total_timepoints = len(labels_flat)
        
        # 提取当前时刻的特征
        feature_list = []
        for t in range(total_timepoints - num_future_slots):
            # 提取t时刻的特征
            features = self._extract_features_at_time(
                t, x_traj_flat, x_additional_flat, features_config
            )
            feature_list.append(features)
        
        if len(feature_list) == 0:
            return torch.utils.data.TensorDataset(
                torch.empty(0, 1),
                torch.empty(0, num_future_slots)
            )
        
        X = torch.stack(feature_list)
        
        # 生成未来时间槽的标签
        future_labels_list = []
        for t in range(total_timepoints - num_future_slots):
            # 提取t+1, t+2, ..., t+num_future_slots的标签
            future_labels = labels_flat[t+1:t+1+num_future_slots]
            future_labels_list.append(future_labels)
        
        y = torch.stack(future_labels_list)  # (N, num_future_slots)
        
        # 移除所有标签都是NaN的样本
        valid_mask = ~torch.isnan(y).all(dim=1)
        X = X[valid_mask]
        y = y[valid_mask]
        
        # 统计信息
        print(f"  有效样本数: {X.shape[0]}")
        print(f"  特征维度: {X.shape[1]}")
        print(f"  预测时间槽: {num_future_slots}")
        
        for slot_idx in range(num_future_slots):
            slot_labels = y[:, slot_idx]
            valid_count = (~torch.isnan(slot_labels)).sum().item()
            if valid_count > 0:
                pos_ratio = slot_labels[~torch.isnan(slot_labels)].mean().item()
                minutes = (slot_idx + 1) * 15
                print(f"  时间槽 +{minutes}min: 有效={valid_count}, 正样本比例={pos_ratio:.4f}")
        
        return torch.utils.data.TensorDataset(X, y)
    
    def _extract_features_at_time(
        self, 
        t, 
        x_traj_flat, 
        x_additional_flat, 
        features_config
    ):
        """
        提取t时刻的特征
        
        Args:
            t: 时间索引
            x_traj_flat: 展平后的轨迹特征 (N, traj_features)
            x_additional_flat: 展平后的额外特征 (N, additional_features)
            features_config: 特征配置
            
        Returns:
            features: 特征向量
        """
        selected_features = []
        
        # x_traj 特征: [long, lat, distance_2_home, minute, momentum, bearing]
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
            minute_feature = x_traj_flat[t, traj_feature_idx:traj_feature_idx+1]
            selected_features.append(minute_feature)
            
            if features_config.get("use_hour", False):
                hour_feature = (minute_feature / 60.0).floor()
                selected_features.append(hour_feature)
            
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        # momentum
        if features_config.get("use_momentum", False) and traj_feature_idx < x_traj_flat.shape[1]:
            selected_features.append(x_traj_flat[t, traj_feature_idx:traj_feature_idx+1])
            traj_feature_idx += 1
        
        # bearing
        if features_config.get("use_bearing", False) and traj_feature_idx < x_traj_flat.shape[1]:
            selected_features.append(x_traj_flat[t, traj_feature_idx:traj_feature_idx+1])
            traj_feature_idx += 1
        
        # x_additional 特征: [is_holiday(2), weak_day(7), timeslot(1)]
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
        
        # 合并特征
        features = torch.cat(selected_features)
        return features
