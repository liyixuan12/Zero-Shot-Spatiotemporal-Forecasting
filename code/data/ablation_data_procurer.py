"""
消融实验自定义数据处理器
支持根据实验配置选择不同的特征组合

根据论文描述的消融实验设计：

Phase 1: History-only baseline (Config 0-2)
-------------------------------------------
Configuration 0 serves as a history-only baseline that uses past binary 
presence labels as input. Configurations 1 and 2 extend this baseline 
with temporal information.

- Exp 0: 仅使用二进制占用历史（在家 vs 不在家）
- Exp 1: Exp 0 + 时间相关特征（weekday 和 holiday 标志）
- Exp 2: Exp 1 + Time2Vec 嵌入

Phase 2: Main model feature space (Config 3-7)
----------------------------------------------
Starting from Configuration 3, we switch to the main model input 
representation, which relies on spatial features and does NOT include 
binary occupancy as an explicit input.

- Exp 3: 空间特征 (GPS) + 时间协变量（主模型基线）
- Exp 4: Exp 3 + 距离特征 [最佳配置]
- Exp 5: Exp 4 - Time2Vec（消融验证）
- Exp 6: Exp 4 + 速度（velocity）
- Exp 7: Exp 4 + 角度变化（angular changes）

特征组成：
- x_traj (future unknown): 位置相关特征
  - binary: 二进制占用历史（在家=1，不在家=0），仅用于 Phase 1
  - gps: GPS坐标 (long, lat)，归一化后（÷ 25000.0）
  - distance: distance_2_home - 用户到家的距离（÷ 25000.0）
  - minute: 时间分钟值（与主模型一致）
  - velocity: 移动速度（额外特征）
  - angular: 角度变化（额外特征）

- x_additional (future known covariates): 时间相关特征
  - temporal: is_holiday(2维), weekday(7维)
  - timeslot: 时间槽位置(1维)
"""

import json
import os
import numpy as np
import pandas as pd
import torch

from data.json_file_procurer import json_file_procurer
from data.internal.data_processing import data_processing_util
from data.internal.utils.data_utils import compute_dist


class ablation_data_procurer(json_file_procurer):
    """
    消融实验数据处理器
    根据实验配置选择不同的特征组合
    """
    
    def _process(self, loaded_raw_data, **kwargs) -> list[tuple[torch.utils.data.TensorDataset]]:
        # 获取消融实验配置
        exp_id = os.environ.get("ABLATION_EXPERIMENT_ID")
        features_config_str = os.environ.get("ABLATION_FEATURES", "{}")
        
        # 调试信息
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] ablation_data_procurer: 实验ID={exp_id}, 特征配置={features_config_str}")
        
        if exp_id is None:
            # 如果没有设置实验ID，使用默认配置（Experiment 4 - 最佳配置）
            # 注意：Exp 4 属于 Phase 2，不使用 binary 特征，与主模型特征一致
            features_config = {
                "use_binary": False,     # Phase 2 不使用 binary
                "use_timeslot": True,
                "use_temporal": True,
                "use_gps": True,
                "use_distance": True,
                "use_minute": True,      # minute 特征，与主模型一致
                "use_velocity": False,
                "use_angular": False,
            }
            if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
                print(f"[DEBUG] 使用默认特征配置 (Exp 4): {features_config}")
        else:
            try:
                features_config = json.loads(features_config_str) if features_config_str else {}
            except json.JSONDecodeError as e:
                print(f"[ERROR] 无法解析特征配置JSON: {features_config_str}, 错误: {e}")
                # 使用 Exp 4 配置作为 fallback
                features_config = {
                    "use_binary": False,     # Phase 2 不使用 binary
                    "use_timeslot": True,
                    "use_temporal": True,
                    "use_gps": True,
                    "use_distance": True,
                    "use_minute": True,      # minute 特征，与主模型一致
                    "use_velocity": False,
                    "use_angular": False,
                }
        
        # 加载原始数据
        json_data = json.loads(loaded_raw_data)
        
        all_datasets = []
        for index in range(0, len(json_data), 2):
            # 分割原始数据
            home_coordinate = json_data[index]['coordinate']
            user_data = json_data[index + 1]
            
            extra_days = None
            if kwargs.get("extra", None) != None:
                extra_days = kwargs.get("days", None) - 1 if kwargs.get("days", None) != None else 0
            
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
            # 将元组转换为列表，因为验证逻辑期望 list[list[TensorDataset, TensorDataset]]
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
        """
        # 使用标准处理获取完整数据
        # 注意：不再使用 momentum 特征（已从实验配置中移除）
        train_dataset, val_dataset = data_processing_util.process_user(
            home_coordinate,
            user_data,
            min_date=min_date,
            max_date=max_date,
            extra_days=extra_days,
            extrapolate_to=extrapolate_to,
            validation_split_percentage=validation_split_percentage,
            add_temporal_features=False,  # 不使用 momentum
            generate_location=True,
            normalize=True,
            add_timeslot_feature=True,
        )
        
        # 根据配置修改数据集
        train_dataset = self._filter_features(train_dataset, features_config, home_coordinate)
        if val_dataset is not None:
            val_dataset = self._filter_features(val_dataset, features_config, home_coordinate)
        
        return (train_dataset, val_dataset)
    
    def _filter_features(self, dataset, features_config, home_coordinate):
        """
        根据特征配置过滤数据集
        
        论文要求的特征组合：
        
        Phase 1: History-only baseline (使用 binary)
        - Exp 0: binary + timeslot
        - Exp 1: binary + timeslot + temporal (weekday/holiday)
        - Exp 2: Exp 1 + Time2Vec (在模型层面)
        
        Phase 2: Main model feature space (不使用 binary)
        - Exp 3: GPS (long/lat) + temporal + timeslot
        - Exp 4: Exp 3 + distance [Best config]
        - Exp 5: Exp 4 - Time2Vec
        - Exp 6: Exp 4 + velocity
        - Exp 7: Exp 4 + angular
        
        原始特征索引：
        - x_traj: [long(0), lat(1), distance_2_home(2), minute(3)]
        - x_additional: [is_holiday(0:2), weekday(2:9), timeslot(9:10)]
        """
        x_traj, x_additional, y = dataset.tensors
        
        new_x_traj_list = []
        
        # ========== 1. 二进制占用特征 (仅 Phase 1 使用) ==========
        # 从 distance_2_home 派生：在家=1，不在家=0
        if features_config.get("use_binary", False):
            if x_traj.shape[-1] > 2:
                distance = x_traj[:, :, 2:3]  # distance_2_home 是第3个特征
                # 归一化后的 home_cutoff: 50米 / 25000 = 0.002
                home_cutoff_normalized = 0.002
                binary_feature = (distance < home_cutoff_normalized).float()
                new_x_traj_list.append(binary_feature)
            else:
                print("[WARNING] 无法从 distance 创建二进制特征")
                new_x_traj_list.append(torch.zeros(x_traj.shape[0], x_traj.shape[1], 1))
        
        # ========== 2. GPS 坐标特征 (Phase 2 使用) ==========
        # 按照原模型设计：直接使用归一化后的 long 和 lat
        # x_traj 中的 long/lat 已经归一化（÷ 25000.0）
        if features_config.get("use_gps", False) and x_traj.shape[-1] > 1:
            # long: x_traj[:, :, 0] - 用户当前位置的经度（÷ 25000.0）
            # lat:  x_traj[:, :, 1] - 用户当前位置的纬度（÷ 25000.0）
            new_x_traj_list.append(x_traj[:, :, 0:1])  # long
            new_x_traj_list.append(x_traj[:, :, 1:2])  # lat
        
        # ========== 3. 距离特征 ==========
        if features_config.get("use_distance", False) and x_traj.shape[-1] > 2:
            new_x_traj_list.append(x_traj[:, :, 2:3])  # distance_2_home
        
        # ========== 4. Minute 特征 (与主模型一致) ==========
        # minute 是 x_traj 的第4个特征 (索引3)
        if features_config.get("use_minute", False) and x_traj.shape[-1] > 3:
            new_x_traj_list.append(x_traj[:, :, 3:4])  # minute
        
        # ========== 5. 速度和角度变化特征 ==========
        if features_config.get("use_velocity", False) or features_config.get("use_angular", False):
            if x_traj.shape[-1] >= 2:
                velocity, angular = self._compute_velocity_and_angular(x_traj, home_coordinate)
                
                if features_config.get("use_velocity", False):
                    new_x_traj_list.append(velocity)
                if features_config.get("use_angular", False):
                    new_x_traj_list.append(angular)
        
        # ========== 合并 x_traj 特征 ==========
        if new_x_traj_list:
            new_x_traj = torch.cat(new_x_traj_list, dim=-1)
        else:
            # 至少需要一个特征
            print("[WARNING] 没有选择任何 x_traj 特征，使用占位符")
            new_x_traj = torch.zeros(x_traj.shape[0], x_traj.shape[1], 1)
        
        # ========== 处理 x_additional 特征 ==========
        # x_additional 原始结构: [is_holiday(0:2), weekday(2:9), timeslot(9:10)]
        new_x_additional_list = []
        
        # 时间上下文特征 (weekday + holiday)
        if features_config.get("use_temporal", False):
            if x_additional.shape[-1] >= 9:
                # is_holiday (2维) + weekday (7维)
                new_x_additional_list.append(x_additional[:, :, 0:9])
        
        # 时间槽特征
        if features_config.get("use_timeslot", False):
            if x_additional.shape[-1] >= 10:
                new_x_additional_list.append(x_additional[:, :, 9:10])
            elif x_additional.shape[-1] > 0:
                # 如果格式不标准，取最后一个特征
                new_x_additional_list.append(x_additional[:, :, -1:])
        
        # 合并 x_additional 特征
        if new_x_additional_list:
            new_x_additional = torch.cat(new_x_additional_list, dim=-1)
        else:
            # 至少需要一个特征作为占位符
            new_x_additional = torch.zeros(x_additional.shape[0], x_additional.shape[1], 1)
        
        # ========== 验证维度一致性 ==========
        assert new_x_traj.shape[0] == new_x_additional.shape[0] == y.shape[0], \
            f"Day dimension mismatch: x_traj={new_x_traj.shape[0]}, x_additional={new_x_additional.shape[0]}, y={y.shape[0]}"
        assert new_x_traj.shape[1] == new_x_additional.shape[1] == y.shape[1], \
            f"Slot dimension mismatch: x_traj={new_x_traj.shape[1]}, x_additional={new_x_additional.shape[1]}, y={y.shape[1]}"
        
        # 打印特征维度信息（调试）
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] 特征维度: x_traj={new_x_traj.shape[-1]}, x_additional={new_x_additional.shape[-1]}")
        
        return torch.utils.data.TensorDataset(new_x_traj, new_x_additional, y)
    
    def _compute_velocity_and_angular(self, x_traj, home_coordinate):
        """
        计算速度和角度变化
        x_traj: [days, slots, features] 其中features包含 [long, lat, distance, minute, ...]
        """
        # 提取GPS坐标
        long = x_traj[:, :, 0].numpy()
        lat = x_traj[:, :, 1].numpy()
        
        # 计算速度（相邻时间点之间的距离变化率）
        # 假设时间间隔是15分钟（从代码中推断）
        time_interval_minutes = 15
        time_interval_seconds = time_interval_minutes * 60
        
        # 计算相邻点之间的距离
        velocity = np.zeros_like(long)
        angular = np.zeros_like(long)
        
        for day_idx in range(long.shape[0]):
            for slot_idx in range(1, long.shape[1]):
                # 计算距离（使用球面距离）
                prev_pos = np.array([lat[day_idx, slot_idx-1], long[day_idx, slot_idx-1]])
                curr_pos = np.array([lat[day_idx, slot_idx], long[day_idx, slot_idx]])
                
                # 计算距离（米）
                dist = compute_dist(
                    prev_pos[None, :],
                    curr_pos[None, :],
                    spherical_dist=True
                )[0]
                
                # 速度 = 距离 / 时间（米/秒）
                velocity[day_idx, slot_idx] = dist / time_interval_seconds if time_interval_seconds > 0 else 0
                
                # 计算角度变化（方向变化）
                if slot_idx > 1:
                    prev_prev_pos = np.array([lat[day_idx, slot_idx-2], long[day_idx, slot_idx-2]])
                    
                    # 计算两个向量的角度
                    vec1 = curr_pos - prev_pos
                    vec2 = prev_pos - prev_prev_pos
                    
                    # 计算角度（弧度）
                    if np.linalg.norm(vec1) > 0 and np.linalg.norm(vec2) > 0:
                        cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                        cos_angle = np.clip(cos_angle, -1.0, 1.0)
                        angle = np.arccos(cos_angle)
                        angular[day_idx, slot_idx] = angle
                    else:
                        angular[day_idx, slot_idx] = 0
        
        # 归一化速度和角度
        # 速度归一化：假设最大速度为100 km/h = 27.78 m/s
        max_velocity = 27.78
        velocity = np.clip(velocity / max_velocity, 0, 1)
        
        # 角度归一化：最大角度为π（180度）
        max_angular = np.pi
        angular = angular / max_angular
        
        # 转换为tensor
        velocity_tensor = torch.from_numpy(velocity).float().unsqueeze(-1)
        angular_tensor = torch.from_numpy(angular).float().unsqueeze(-1)
        
        return velocity_tensor, angular_tensor
    
    def _set_data_headers(self):
        """设置数据头（用于日志记录）"""
        data_headers = [
            ["Long", "Lat", "Home-Distance", "SD-Home-Distance"],
            ["Not Holiday", "Is Holiday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Timeslot"],
            ["Label"],
        ]
        return data_headers
