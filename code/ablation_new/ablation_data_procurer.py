"""
新消融实验数据处理器
基于主模型 (data_processing_util.process_user) 的数据处理逻辑
支持根据实验配置选择不同的特征组合

主模型特征结构：
- x_traj (future unknown): [long, lat, distance_2_home, minute, momentum(可选), bearing(可选)]
- x_additional (future known): [is_holiday(2), weak_day(7), timeslot(1)]

消融实验设计：
- Exp 0: 仅 distance (基线)
- Exp 1: distance + temporal (weekday/holiday)
- Exp 2: distance + temporal + timeslot
- Exp 3: distance + temporal + timeslot + GPS
- Exp 4: distance + temporal + timeslot + GPS + minute [完整配置]
- Exp 5: Exp 4 + momentum
- Exp 6: Exp 4 - GPS (消融验证)
- Exp 7: Exp 4 - temporal (消融验证)
- Exp 8: Exp 5 - GPS (momentum但无GPS)
- Exp 9: Exp 8 + bearing (用方向角替代GPS)
"""

import json
import os
import numpy as np
import torch

from data.json_file_procurer import json_file_procurer
from data.internal.data_processing import data_processing_util


class ablation_new_data_procurer(json_file_procurer):
    """
    新消融实验数据处理器
    完全基于主模型的数据处理逻辑
    """
    
    def _process(self, loaded_raw_data, **kwargs) -> list[tuple[torch.utils.data.TensorDataset]]:
        # 获取消融实验配置
        exp_id = os.environ.get("ABLATION_NEW_EXPERIMENT_ID")
        features_config_str = os.environ.get("ABLATION_NEW_FEATURES", "{}")
        
        # 调试信息
        if os.environ.get("ABLATION_NEW_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] ablation_new_data_procurer: 实验ID={exp_id}, 特征配置={features_config_str}")
        
        if exp_id is None:
            # 如果没有设置实验ID，使用默认配置（Experiment 4 - 完整配置）
            features_config = {
                "use_long": True,
                "use_lat": True,
                "use_distance": True,
                "use_minute": True,
                "use_momentum": False,
                "use_is_holiday": True,
                "use_weak_day": True,
                "use_timeslot": True,
            }
            if os.environ.get("ABLATION_NEW_DEBUG", "False").lower() == "true":
                print(f"[DEBUG] 使用默认特征配置 (Exp 4): {features_config}")
        else:
            try:
                features_config = json.loads(features_config_str) if features_config_str else {}
            except json.JSONDecodeError as e:
                print(f"[ERROR] 无法解析特征配置JSON: {features_config_str}, 错误: {e}")
                features_config = {
                    "use_long": True,
                    "use_lat": True,
                    "use_distance": True,
                    "use_minute": True,
                    "use_momentum": False,
                    "use_is_holiday": True,
                    "use_weak_day": True,
                    "use_timeslot": True,
                }
        
        # 加载原始数据
        json_data = json.loads(loaded_raw_data)
        
        all_datasets = []
        for index in range(0, len(json_data), 2):
            # 分割原始数据
            home_coordinate = json_data[index]['coordinate']
            user_data = json_data[index + 1]
            
            extra_days = None
            if kwargs.get("extra", None) is not None:
                extra_days = kwargs.get("days", None) - 1 if kwargs.get("days", None) is not None else 0
            
            extrapolation = kwargs.get("extrapolate", None)
            
            # 使用自定义处理函数
            user_datasets = self._process_user_with_features(
                home_coordinate,
                user_data,
                features_config,
                min_date=None,
                max_date=None,
                extra_days=extra_days,
                extrapolate_to=extrapolation,
                validation_split_percentage=kwargs.get("split", None),
            )
            # 将元组转换为列表
            all_datasets.append(list(user_datasets))
        
        return all_datasets
    
    def _process_user_with_features(
        self,
        home_coordinate,
        user_data,
        features_config,
        min_date=None,
        max_date=None,
        extra_days=0,
        extrapolate_to="now",
        validation_split_percentage=0,
    ):
        """
        根据特征配置处理用户数据
        使用主模型的 process_user 函数获取完整数据，然后根据配置过滤特征
        
        注意：
        - 与主模型保持一致的参数设置
        - momentum 特征使用自定义的改进计算方法（只在每天内部计算）
        """
        # 使用主模型的标准处理获取完整数据
        # 与主模型 dynamic_multiuser._process() 保持一致
        # 注意：不使用 add_temporal_features，因为我们自己计算改进的 momentum
        train_dataset, val_dataset = data_processing_util.process_user(
            home_coordinate,
            user_data,
            min_date=min_date,
            max_date=max_date,
            extra_days=extra_days,
            extrapolate_to=extrapolate_to,
            validation_split_percentage=validation_split_percentage,
            count_interpolation=True,  # 主模型使用 True
            add_temporal_features=False,  # 不使用主模型的 momentum，我们自己计算
            generate_location=True,
            normalize=True,
            add_timeslot_feature=True,
        )
        
        # 根据配置修改数据集
        train_dataset = self._filter_features(train_dataset, features_config)
        if val_dataset is not None:
            val_dataset = self._filter_features(val_dataset, features_config)
        
        return (train_dataset, val_dataset)
    
    def _filter_features(self, dataset, features_config):
        """
        根据特征配置过滤数据集
        
        主模型原始特征索引：
        - x_traj: [long(0), lat(1), distance_2_home(2), minute(3), momentum(4, 可选)]
        - x_additional: [is_holiday(0:2), weak_day(2:9), timeslot(9:10)]
        """
        x_traj, x_additional, y = dataset.tensors
        
        # ========== 处理 x_traj 特征 ==========
        new_x_traj_list = []
        
        # long (经度)
        if features_config.get("use_long", False) and x_traj.shape[-1] > 0:
            new_x_traj_list.append(x_traj[:, :, 0:1])
        
        # lat (纬度)
        if features_config.get("use_lat", False) and x_traj.shape[-1] > 1:
            new_x_traj_list.append(x_traj[:, :, 1:2])
        
        # distance_2_home (到家距离)
        if features_config.get("use_distance", False) and x_traj.shape[-1] > 2:
            new_x_traj_list.append(x_traj[:, :, 2:3])
        
        # minute (分钟)
        if features_config.get("use_minute", False) and x_traj.shape[-1] > 3:
            new_x_traj_list.append(x_traj[:, :, 3:4])
        
        # momentum (动量) - 使用改进的计算方法
        if features_config.get("use_momentum", False):
            # 自定义 momentum 计算：只在每天内部计算，不跨天
            momentum = self._compute_intraday_momentum(x_traj[:, :, 2:3])  # 基于 distance
            new_x_traj_list.append(momentum)
        
        # bearing (方向角) - 基于 long/lat 计算相对于家的方向
        if features_config.get("use_bearing", False) and x_traj.shape[-1] > 1:
            bearing = self._compute_bearing(x_traj[:, :, 0:1], x_traj[:, :, 1:2])  # long, lat
            new_x_traj_list.append(bearing)
        
        # 合并 x_traj 特征
        if new_x_traj_list:
            new_x_traj = torch.cat(new_x_traj_list, dim=-1)
        else:
            # 至少需要一个特征作为占位符
            print("[WARNING] 没有选择任何 x_traj 特征，使用 distance 作为默认")
            new_x_traj = x_traj[:, :, 2:3]  # 使用 distance 作为默认
        
        # ========== 处理 x_additional 特征 ==========
        new_x_additional_list = []
        
        # is_holiday (2维 one-hot)
        if features_config.get("use_is_holiday", False) and x_additional.shape[-1] >= 2:
            new_x_additional_list.append(x_additional[:, :, 0:2])
        
        # weak_day (7维 one-hot)
        if features_config.get("use_weak_day", False) and x_additional.shape[-1] >= 9:
            new_x_additional_list.append(x_additional[:, :, 2:9])
        
        # timeslot (1维)
        if features_config.get("use_timeslot", False) and x_additional.shape[-1] >= 10:
            new_x_additional_list.append(x_additional[:, :, 9:10])
        
        # 合并 x_additional 特征
        if new_x_additional_list:
            new_x_additional = torch.cat(new_x_additional_list, dim=-1)
        else:
            # Spatial-only 实验（如 Full − Temporal）：无任何时间特征，用常数 0 占位
            # 至少需 1 维以满足模型输入；无时间信息
            s0, s1 = x_additional.shape[0], x_additional.shape[1]
            new_x_additional = torch.zeros((s0, s1, 1), dtype=x_additional.dtype, device=x_additional.device)
            if os.environ.get("ABLATION_NEW_DEBUG", "False").lower() == "true":
                print("[DEBUG] x_additional 全关 → spatial-only 占位 (zeros [days, slots, 1])")
        
        # ========== 验证维度一致性 ==========
        assert new_x_traj.shape[0] == new_x_additional.shape[0] == y.shape[0], \
            f"Day dimension mismatch: x_traj={new_x_traj.shape[0]}, x_additional={new_x_additional.shape[0]}, y={y.shape[0]}"
        assert new_x_traj.shape[1] == new_x_additional.shape[1] == y.shape[1], \
            f"Slot dimension mismatch: x_traj={new_x_traj.shape[1]}, x_additional={new_x_additional.shape[1]}, y={y.shape[1]}"
        
        # 打印特征维度信息（调试）
        if os.environ.get("ABLATION_NEW_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] 特征维度: x_traj={new_x_traj.shape[-1]}, x_additional={new_x_additional.shape[-1]}")
        
        return torch.utils.data.TensorDataset(new_x_traj, new_x_additional, y)
    
    def _compute_intraday_momentum(self, distance_tensor):
        """
        计算改进的 momentum 特征（只在每天内部计算，不跨天）
        
        Args:
            distance_tensor: shape [days, slots, 1]，归一化后的距离
        
        Returns:
            momentum_tensor: shape [days, slots, 1]，momentum 特征
            
        改进点：
        1. 只在每天内部计算差分，不跨天
        2. 每天第一个时间槽的 momentum 设为 0
        3. 归一化到合理范围
        """
        days, slots, _ = distance_tensor.shape
        
        # 创建 momentum 张量
        momentum = torch.zeros_like(distance_tensor)
        
        # 对每天单独计算 diff（避免跨天计算）
        # momentum[d, t] = distance[d, t] - distance[d, t-1]
        # momentum[d, 0] = 0（每天第一个时间槽没有前一个时间点）
        if slots > 1:
            # 当前时刻距离 - 上一时刻距离
            momentum[:, 1:, :] = distance_tensor[:, 1:, :] - distance_tensor[:, :-1, :]
        
        # 归一化 momentum 到 [-1, 1] 范围
        # 原始 distance 已经归一化到 [0, 1]，所以 diff 的范围大约是 [-1, 1]
        # 但实际值通常很小，可以适当放大
        # 使用 tanh 进行软归一化，保留符号并压缩到 [-1, 1]
        scale_factor = 100.0  # 放大因子，使小的变化更明显
        momentum = torch.tanh(momentum * scale_factor)
        
        # 处理 NaN 值（如果有的话）
        momentum = torch.nan_to_num(momentum, nan=0.0)
        
        return momentum
    
    def _compute_bearing(self, long_tensor, lat_tensor):
        """
        计算方向角特征（相对于家的方向）
        
        Args:
            long_tensor: shape [days, slots, 1]，归一化后的经度
            lat_tensor: shape [days, slots, 1]，归一化后的纬度
        
        Returns:
            bearing_tensor: shape [days, slots, 1]，方向角特征（归一化到 [0, 1]）
            
        说明：
        - 使用 atan2(lat, long) 计算方向角
        - 原始 bearing 范围是 [-π, π]
        - 归一化到 [0, 1] 范围
        - 由于 long/lat 已经归一化，home 位置大约在数据的中心附近
        - bearing 表示"在家的哪个方向"
        """
        # 计算相对于数据中心（近似 home 位置）的方向
        # 假设归一化后 home 位置在 (0.5, 0.5) 或数据均值附近
        # 使用简化方法：直接用归一化后的坐标计算方向
        
        # 计算相对位置（减去中心点 0.5）
        delta_long = long_tensor - 0.5
        delta_lat = lat_tensor - 0.5
        
        # 计算方向角 (atan2 返回 [-π, π])
        bearing = torch.atan2(delta_lat, delta_long)
        
        # 归一化到 [0, 1] 范围
        # bearing ∈ [-π, π] -> [0, 1]
        bearing_normalized = (bearing + np.pi) / (2 * np.pi)
        
        # 处理 NaN 值（如果有的话，例如当 delta_long 和 delta_lat 都为 0）
        bearing_normalized = torch.nan_to_num(bearing_normalized, nan=0.5)  # NaN 设为 0.5（无方向）
        
        return bearing_normalized
    
    def _set_data_headers(self):
        """设置数据头（用于日志记录）"""
        data_headers = [
            ["Long", "Lat", "Distance", "Minute", "Momentum"],
            ["Not Holiday", "Is Holiday", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Timeslot"],
            ["Label"],
        ]
        return data_headers
