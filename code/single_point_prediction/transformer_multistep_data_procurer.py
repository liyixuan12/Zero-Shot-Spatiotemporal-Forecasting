"""
Transformer多步预测数据处理器
生成适配Transformer模型的窗口数据

数据格式与主模型兼容:
- x_traj: (batch, window_size, traj_features) - 轨迹特征
- x_additional: (batch, window_size, additional_features) - 额外特征
- y: (batch, num_future_slots) - 未来标签

特征结构（与主模型一致）:
- x_traj: [longitude, latitude, distance_2_home, minute, momentum(可选)]
- x_additional: [is_holiday(2), weekday(7), timeslot(1)]
"""

import json
import os
import logging
import numpy as np
import torch

from data.json_file_procurer import json_file_procurer
from data.internal.data_processing import data_processing_util


class transformer_multistep_data_procurer(json_file_procurer):
    """
    Transformer多步预测数据处理器
    生成与主模型格式兼容的窗口数据
    """
    
    def __init__(self, logger=None, from_storage=False, to_storage=False, 
                 storage_file="auto", store_readable=False):
        """
        初始化数据处理器
        
        Args:
            logger: 日志记录器，如果为None则创建一个简单的logger
            from_storage: 是否从存储加载数据
            to_storage: 是否将数据保存到存储
            storage_file: 存储文件名
            store_readable: 是否存储可读格式
        """
        if logger is None:
            logger = logging.getLogger(__name__)
            if not logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
                logger.addHandler(handler)
                logger.setLevel(logging.INFO)
        
        super().__init__(logger, from_storage, to_storage, storage_file, store_readable)
    
    def load(self, file_path, **kwargs):
        """
        简化的加载方法，直接从文件路径加载数据
        
        Args:
            file_path: 数据文件路径
        """
        self.logger.info(f"Loading data from {file_path}")
        
        with open(file_path, 'r') as f:
            self.raw_data = f.read()
        
        self.logger.info(f"Data loaded successfully")
        return self
    
    def process(self, **kwargs):
        """
        处理已加载的数据
        
        Args:
            **kwargs: 处理参数，如split
            
        Returns:
            处理后的数据集列表
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load() first.")
        
        return self._process(self.raw_data, **kwargs)
    
    def _process(self, loaded_raw_data, **kwargs) -> list[tuple[torch.utils.data.TensorDataset]]:
        """处理数据"""
        # 获取配置
        window_size = int(os.environ.get("TRANSFORMER_WINDOW_SIZE", "8"))
        num_future_slots = int(os.environ.get("TRANSFORMER_NUM_FUTURE_SLOTS", "4"))
        use_momentum = os.environ.get("TRANSFORMER_USE_MOMENTUM", "false").lower() == "true"
        
        print(f"\n{'='*80}")
        print(f"Transformer多步预测数据处理")
        print(f"{'='*80}")
        print(f"历史窗口: {window_size} 个时间槽 ({window_size * 15} 分钟)")
        print(f"预测目标: {num_future_slots} 个时间槽 ({num_future_slots * 15} 分钟)")
        print(f"使用动量: {use_momentum}")
        print(f"{'='*80}\n")
        
        # 加载原始数据
        json_data = json.loads(loaded_raw_data)
        
        all_datasets = []
        for index in range(0, len(json_data), 2):
            home_coordinate = json_data[index]['coordinate']
            user_data = json_data[index + 1]
            
            user_datasets = self._process_user_transformer(
                home_coordinate,
                user_data,
                window_size,
                num_future_slots,
                use_momentum,
                kwargs.get("split", 0.8)
            )
            
            all_datasets.append(user_datasets)
        
        return all_datasets
    
    def _process_user_transformer(
        self, 
        home_coordinate, 
        user_data,
        window_size,
        num_future_slots,
        use_momentum,
        train_split=0.8
    ):
        """处理单个用户的数据"""
        # 将训练集比例转换为验证集百分比（整数）
        # train_split=0.8 表示训练集80%，验证集20%
        validation_percentage = int((1 - train_split) * 100)
        
        # 使用标准数据处理
        processed_datasets = data_processing_util.process_user(
            home_coordinate,
            user_data,
            min_date=None,
            max_date=None,
            extra_days=0,
            extrapolate_to='none',
            validation_split_percentage=validation_percentage,
        )
        
        train_dataset, val_dataset = processed_datasets
        
        # 转换为Transformer格式
        train_transformer = self._convert_to_transformer_format(
            train_dataset, window_size, num_future_slots, "训练集"
        )
        
        val_transformer = self._convert_to_transformer_format(
            val_dataset, window_size, num_future_slots, "验证集"
        )
        
        return (train_transformer, val_transformer)
    
    def _convert_to_transformer_format(
        self, 
        dataset, 
        window_size,
        num_future_slots,
        dataset_name=""
    ):
        """
        转换为Transformer格式
        
        Returns:
            TensorDataset: (x_traj, x_additional, future_labels)
        """
        if dataset is None or len(dataset) == 0:
            return torch.utils.data.TensorDataset(
                torch.empty(0, window_size, 4),  # x_traj
                torch.empty(0, window_size, 10),  # x_additional
                torch.empty(0, num_future_slots)  # labels
            )
        
        x_traj, x_additional, labels = dataset.tensors
        
        days, timeslots_per_day, traj_features = x_traj.shape
        _, _, additional_features = x_additional.shape
        
        print(f"\n[INFO] 处理 {dataset_name}:")
        print(f"  原始形状: {days} 天 × {timeslots_per_day} 时间槽")
        print(f"  x_traj特征数: {traj_features}")
        print(f"  x_additional特征数: {additional_features}")
        
        # 展平为连续时间序列
        total_timeslots = days * timeslots_per_day
        
        x_traj_flat = x_traj.reshape(total_timeslots, traj_features)
        x_additional_flat = x_additional.reshape(total_timeslots, additional_features)
        labels_flat = labels.reshape(total_timeslots)
        
        # 创建窗口样本
        min_start_idx = window_size - 1
        max_end_idx = total_timeslots - num_future_slots
        
        x_traj_samples = []
        x_additional_samples = []
        future_labels_samples = []
        
        for current_idx in range(min_start_idx, max_end_idx):
            window_start = current_idx - window_size + 1
            window_end = current_idx + 1
            
            future_start = current_idx + 1
            future_end = future_start + num_future_slots
            
            # 提取窗口
            x_traj_window = x_traj_flat[window_start:window_end]
            x_additional_window = x_additional_flat[window_start:window_end]
            future_label = labels_flat[future_start:future_end]
            
            # 检查是否有NaN
            if torch.isnan(x_traj_window).any() or torch.isnan(x_additional_window).any():
                continue
            
            x_traj_samples.append(x_traj_window)
            x_additional_samples.append(x_additional_window)
            future_labels_samples.append(future_label)
        
        if len(x_traj_samples) == 0:
            print(f"  警告: 没有有效样本！")
            return torch.utils.data.TensorDataset(
                torch.empty(0, window_size, traj_features),
                torch.empty(0, window_size, additional_features),
                torch.empty(0, num_future_slots)
            )
        
        X_traj = torch.stack(x_traj_samples)
        X_additional = torch.stack(x_additional_samples)
        y = torch.stack(future_labels_samples)
        
        # 移除所有标签都是NaN的样本
        valid_mask = ~torch.isnan(y).all(dim=1)
        X_traj = X_traj[valid_mask]
        X_additional = X_additional[valid_mask]
        y = y[valid_mask]
        
        print(f"  有效样本数: {X_traj.shape[0]}")
        print(f"  x_traj形状: {X_traj.shape}")
        print(f"  x_additional形状: {X_additional.shape}")
        
        # 统计每个预测槽的信息
        for slot_idx in range(num_future_slots):
            slot_labels = y[:, slot_idx]
            valid_count = (~torch.isnan(slot_labels)).sum().item()
            if valid_count > 0:
                pos_ratio = slot_labels[~torch.isnan(slot_labels)].mean().item()
                minutes = (slot_idx + 1) * 15
                print(f"  +{minutes}min: 有效={valid_count}, 正样本比例={pos_ratio:.4f}")
        
        return torch.utils.data.TensorDataset(X_traj, X_additional, y)
