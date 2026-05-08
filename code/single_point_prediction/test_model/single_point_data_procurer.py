"""
单点预测数据处理器
将时间序列数据展平为单个时间点的特征向量

与时间序列预测的区别：
- 时间序列: (batch, sequence_length, features) -> (batch, prediction_length, 1)
- 单点预测: (batch, features) -> (batch, 1)
"""

import json
import os
import numpy as np
import torch
from datetime import datetime

from data.json_file_procurer import json_file_procurer
from data.internal.data_processing import data_processing_util


class single_point_data_procurer(json_file_procurer):
    """
    单点预测数据处理器
    将每个时间点作为独立样本，不保留序列结构
    """
    
    def _process(self, loaded_raw_data, **kwargs) -> list[tuple[torch.utils.data.TensorDataset]]:
        """
        处理数据为单点预测格式
        
        Returns:
            list[tuple[TensorDataset]]: 每个用户的(训练集, 验证集)数据
        """
        # 获取特征配置
        features_config_str = os.environ.get("SINGLE_POINT_FEATURES", "{}")
        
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
            "use_hour": False,  # 可选：小时特征
            "use_momentum": False,
            "use_bearing": False,
            "use_is_holiday": True,
            "use_weak_day": True,
            "use_timeslot": True,
        }
        
        for key, value in default_config.items():
            if key not in features_config:
                features_config[key] = value
        
        print(f"[INFO] 单点预测特征配置: {features_config}")
        
        # 加载原始数据
        json_data = json.loads(loaded_raw_data)
        
        all_datasets = []
        for index in range(0, len(json_data), 2):
            home_coordinate = json_data[index]['coordinate']
            user_data = json_data[index + 1]
            
            # 处理单个用户的数据
            user_datasets = self._process_user_single_point(
                home_coordinate,
                user_data,
                features_config,
                kwargs.get("split", 0.8)
            )
            
            all_datasets.append(user_datasets)
        
        return all_datasets
    
    def _process_user_single_point(self, home_coordinate, user_data, features_config, train_split=0.8):
        """
        处理单个用户的数据为单点预测格式
        
        Args:
            home_coordinate: 家的坐标
            user_data: 用户的轨迹数据
            features_config: 特征配置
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
        
        # 展平为单点数据
        train_single_point = self._flatten_to_single_points(
            train_dataset, features_config, "训练集"
        )
        
        val_single_point = self._flatten_to_single_points(
            val_dataset, features_config, "验证集"
        )
        
        return (train_single_point, val_single_point)
    
    def _flatten_to_single_points(self, dataset, features_config, dataset_name=""):
        """
        将时间序列数据集展平为单点数据集
        
        Args:
            dataset: TensorDataset with (x_traj, x_additional, labels)
                x_traj: (days, timeslots, traj_features)
                x_additional: (days, timeslots, additional_features)
                labels: (days, timeslots)
            features_config: 特征配置
            dataset_name: 数据集名称（用于日志）
            
        Returns:
            TensorDataset: (features, labels) 每个样本是单个时间点
        """
        if dataset is None or len(dataset) == 0:
            return torch.utils.data.TensorDataset(
                torch.empty(0, 1),
                torch.empty(0)
            )
        
        x_traj, x_additional, labels = dataset.tensors
        
        # 原始形状: (days, timeslots, features)
        days, timeslots, traj_features = x_traj.shape
        _, _, additional_features = x_additional.shape
        
        # 展平为 (days * timeslots, features)
        x_traj_flat = x_traj.reshape(-1, traj_features)  # (N, traj_features)
        x_additional_flat = x_additional.reshape(-1, additional_features)  # (N, additional_features)
        labels_flat = labels.reshape(-1)  # (N,)
        
        # 移除NaN标签的样本
        valid_mask = ~torch.isnan(labels_flat)
        x_traj_flat = x_traj_flat[valid_mask]
        x_additional_flat = x_additional_flat[valid_mask]
        labels_flat = labels_flat[valid_mask]
        
        # 根据配置选择特征
        selected_features = []
        feature_names = []
        
        # x_traj 特征: [long, lat, distance_2_home, minute, momentum(可选), bearing(可选)]
        traj_feature_idx = 0
        
        if features_config.get("use_long", True):
            selected_features.append(x_traj_flat[:, traj_feature_idx:traj_feature_idx+1])
            feature_names.append("longitude")
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        if features_config.get("use_lat", True):
            selected_features.append(x_traj_flat[:, traj_feature_idx:traj_feature_idx+1])
            feature_names.append("latitude")
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        if features_config.get("use_distance", True):
            selected_features.append(x_traj_flat[:, traj_feature_idx:traj_feature_idx+1])
            feature_names.append("distance_2_home")
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        if features_config.get("use_minute", True):
            minute_feature = x_traj_flat[:, traj_feature_idx:traj_feature_idx+1]
            selected_features.append(minute_feature)
            feature_names.append("minute")
            
            # 可选：添加小时特征（从分钟派生）
            if features_config.get("use_hour", False):
                hour_feature = (minute_feature / 60.0).floor()
                selected_features.append(hour_feature)
                feature_names.append("hour")
            
            traj_feature_idx += 1
        else:
            traj_feature_idx += 1
        
        # momentum (如果启用且存在)
        if features_config.get("use_momentum", False) and traj_feature_idx < traj_features:
            selected_features.append(x_traj_flat[:, traj_feature_idx:traj_feature_idx+1])
            feature_names.append("momentum")
            traj_feature_idx += 1
        
        # bearing (如果启用且存在)
        if features_config.get("use_bearing", False) and traj_feature_idx < traj_features:
            selected_features.append(x_traj_flat[:, traj_feature_idx:traj_feature_idx+1])
            feature_names.append("bearing")
            traj_feature_idx += 1
        
        # x_additional 特征: [is_holiday(2), weak_day(7), timeslot(1)]
        additional_feature_idx = 0
        
        if features_config.get("use_is_holiday", True):
            # is_holiday: 2维 one-hot
            selected_features.append(x_additional_flat[:, additional_feature_idx:additional_feature_idx+2])
            feature_names.extend(["is_holiday_0", "is_holiday_1"])
            additional_feature_idx += 2
        else:
            additional_feature_idx += 2
        
        if features_config.get("use_weak_day", True):
            # weak_day: 7维 one-hot
            selected_features.append(x_additional_flat[:, additional_feature_idx:additional_feature_idx+7])
            feature_names.extend([f"weekday_{i}" for i in range(7)])
            additional_feature_idx += 7
        else:
            additional_feature_idx += 7
        
        if features_config.get("use_timeslot", True):
            # timeslot: 1维
            selected_features.append(x_additional_flat[:, additional_feature_idx:additional_feature_idx+1])
            feature_names.append("timeslot")
            additional_feature_idx += 1
        else:
            additional_feature_idx += 1
        
        # 合并所有选中的特征
        if len(selected_features) == 0:
            raise ValueError("至少需要选择一个特征！")
        
        X = torch.cat(selected_features, dim=1)
        y = labels_flat
        
        print(f"[INFO] {dataset_name} 单点数据: {X.shape[0]} 个样本, {X.shape[1]} 个特征")
        print(f"[INFO] 特征列表: {feature_names}")
        print(f"[INFO] 正样本比例: {y.mean().item():.4f}")
        
        return torch.utils.data.TensorDataset(X, y)
