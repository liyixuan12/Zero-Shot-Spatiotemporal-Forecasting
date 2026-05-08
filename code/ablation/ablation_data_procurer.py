"""
Ablation Study Custom Data Procurer
Supports selecting different feature combinations based on experiment configuration.
Note: This file should be copied to the data/ directory and renamed to ablation_data_procurer.py
Class name must match filename (lowercase, underscore separated)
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
    Ablation study data procurer.
    Selects different feature combinations based on experiment configuration.
    """
    
    def _process(self, loaded_raw_data, **kwargs) -> list[tuple[torch.utils.data.TensorDataset]]:
        # Get ablation experiment configuration
        exp_id = os.environ.get("ABLATION_EXPERIMENT_ID")
        features_config_str = os.environ.get("ABLATION_FEATURES", "{}")
        
        # Debug info
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            print(f"[DEBUG] ablation_data_procurer: exp_id={exp_id}, feature_config={features_config_str}")
        
        if exp_id is None:
            # If experiment ID is not set, use default config (Experiment 4 - incremental mode)
            features_config = {
                "use_binary_only": True,  # Keep binary feature
                "use_gps": True,
                "use_distance": True,
                "use_temporal": True,
                "use_time2vec": True,
                "use_momentum": True,
                "use_velocity": False,
                "use_angular": False,
            }
            if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
                print(f"[DEBUG] Using default feature config: {features_config}")
        else:
            try:
                features_config = json.loads(features_config_str) if features_config_str else {}
            except json.JSONDecodeError as e:
                print(f"[ERROR] Failed to parse feature config JSON: {features_config_str}, error: {e}")
                # Use default config as fallback (incremental mode)
                features_config = {
                    "use_binary_only": True,  # Keep binary feature
                    "use_gps": True,
                    "use_distance": True,
                    "use_temporal": True,
                    "use_time2vec": True,
                    "use_momentum": True,
                    "use_velocity": False,
                    "use_angular": False,
                }
        
        # Load raw data
        json_data = json.loads(loaded_raw_data)
        
        all_datasets = []
        for index in range(0, len(json_data), 2):
            # Split raw data
            home_coordinate = json_data[index]['coordinate']
            user_data = json_data[index + 1]
            
            extra_days = None
            if kwargs.get("extra", None) != None:
                extra_days = kwargs.get("days", None) - 1 if kwargs.get("days", None) != None else 0
            
            extrapolation = kwargs.get("extrapolate", None)
            
            # Use custom processing function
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
            # Convert tuple to list, as validation logic expects list[list[TensorDataset, TensorDataset]]
            # instead of list[tuple[TensorDataset, TensorDataset]]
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
        Process user data based on feature configuration.
        """
        # First use standard processing function to get base data
        # But we need custom feature selection, so need to re-implement processing logic
        # For simplicity, we use standard processing, then filter features based on config
        
        # Use standard processing to get complete data
        # 关键：与主模型 dynamic_multiuser.py 的调用方式保持一致
        train_dataset, val_dataset = data_processing_util.process_user(
            home_coordinate,
            user_data,
            min_date=min_date,
            max_date=max_date,
            extra_days=extra_days,
            extrapolate_to=extrapolate_to,
            validation_split_percentage=validation_split_percentage,
            add_temporal_features=features_config.get("use_momentum", False),  # 主模型默认False
            generate_location=True,
            normalize=True,
            add_timeslot_feature=True,
            count_interpolation=True,  # 与主模型一致
        )
        
        # Modify dataset based on config
        train_dataset = self._filter_features(train_dataset, features_config, home_coordinate)
        if val_dataset is not None:
            val_dataset = self._filter_features(val_dataset, features_config, home_coordinate)
        
        # Return tuple format, as required by data procurer
        return (train_dataset, val_dataset)
    
    def _filter_features(self, dataset, features_config, home_coordinate):
        """
        Filter dataset based on feature configuration.
        Progressive feature addition as required by paper (incremental mode):
        - Exp 0: Binary occupancy feature only
        - Exp 1-2: Binary + temporal features (+ Time2Vec)
        - Exp 3+: Binary + GPS + temporal + other features (incremental addition)
        
        主模型 x_traj 特征顺序: [long, lat, distance_2_home, minute]
        主模型 x_additional 特征: [is_holiday(2), weekday(7), timeslot(1)] = 10维
        """
        # Get tensors from dataset
        x_traj, x_additional, y = dataset.tensors
        
        # x_traj original feature order: [long, lat, distance_2_home, minute, momentum (optional)]
        # x_additional: [is_holiday (2), weekday (7), timeslot (1)] = 10 features total
        
        # Build new feature tensor based on config
        new_x_traj_list = []
        
        # ===== Step 1: Process spatial features (incremental mode) =====
        
        # 1.1 Binary occupancy feature (at home vs not at home) - as base feature
        if features_config.get("use_binary", False):
            # Create binary feature from distance_2_home (at home=1, not at home=0)
            # distance_2_home is at index 2
            if x_traj.shape[-1] > 2:
                distance = x_traj[:, :, 2:3]  # distance_2_home
                # Data is already normalized (divided by 25000), home_cutoff=50m corresponds to 0.002
                home_cutoff_normalized = 0.002  # 50m / 25000
                binary_feature = (distance < home_cutoff_normalized).float()
                new_x_traj_list.append(binary_feature)
            else:
                # Fallback: create a placeholder
                print("[WARNING] Cannot create binary feature from distance, using placeholder")
                binary_feature = torch.zeros(x_traj.shape[0], x_traj.shape[1], 1)
                new_x_traj_list.append(binary_feature)
        
        # 1.2 GPS coordinate features
        # 关键修复：使用绝对坐标（与主模型一致），而非相对坐标
        if features_config.get("use_gps", False) and x_traj.shape[-1] > 1:
            # 直接使用绝对坐标（已归一化 /25000），与主模型完全一致
            new_x_traj_list.append(x_traj[:, :, 0:1])  # long (绝对坐标)
            new_x_traj_list.append(x_traj[:, :, 1:2])  # lat (绝对坐标)
        
        # 1.3 Distance feature
        if features_config.get("use_distance", False) and x_traj.shape[-1] > 2:
            new_x_traj_list.append(x_traj[:, :, 2:3])  # distance_2_home
        
        # 1.4 Minute feature - index 3 (与主模型一致，关键修复！)
        if features_config.get("use_minute", False) and x_traj.shape[-1] > 3:
            new_x_traj_list.append(x_traj[:, :, 3:4])  # minute
        
        # 1.5 Momentum feature - index 4 (if exists)
        if features_config.get("use_momentum", False) and x_traj.shape[-1] > 4:
            new_x_traj_list.append(x_traj[:, :, 4:5])  # momentum
        
        # 1.6 Compute velocity and angular changes (if needed)
        if features_config.get("use_velocity", False) or features_config.get("use_angular", False):
            velocity, angular = self._compute_velocity_and_angular(x_traj, home_coordinate)
            
            if features_config.get("use_velocity", False):
                new_x_traj_list.append(velocity)
            if features_config.get("use_angular", False):
                new_x_traj_list.append(angular)
        
        # ===== Step 2: Merge x_traj features =====
        if new_x_traj_list:
            new_x_traj = torch.cat(new_x_traj_list, dim=-1)
        else:
            # If no features selected, create placeholder (this shouldn't happen)
            print("[WARNING] No x_traj features selected, using placeholder")
            new_x_traj = torch.zeros(x_traj.shape[0], x_traj.shape[1], 1)
        
        # ===== Step 3: Process x_additional features (temporal related) =====
        # x_additional features: [is_holiday (2), weekday (7), timeslot (1)] = 10 features total
        if features_config.get("use_temporal", False):
            # Keep temporal features (holiday and weekday)
            new_x_additional = x_additional
        else:
            # Don't include temporal features, only keep timeslot (if needed)
            # timeslot is the last feature (index 9)
            if x_additional.shape[-1] >= 10:
                # Standard format: keep timeslot (last feature)
                new_x_additional = x_additional[:, :, -1:]  # Keep only timeslot
            elif x_additional.shape[-1] > 0:
                # If fewer than 10 features, only keep last feature
                new_x_additional = x_additional[:, :, -1:]
            else:
                # If no features, create placeholder
                new_x_additional = torch.zeros(x_additional.shape[0], x_additional.shape[1], 1)
        
        # ===== Step 4: Create new dataset =====
        # Ensure dimension consistency
        assert new_x_traj.shape[0] == new_x_additional.shape[0] == y.shape[0], \
            f"Day dimension mismatch: x_traj={new_x_traj.shape[0]}, x_additional={new_x_additional.shape[0]}, y={y.shape[0]}"
        assert new_x_traj.shape[1] == new_x_additional.shape[1] == y.shape[1], \
            f"Slot dimension mismatch: x_traj={new_x_traj.shape[1]}, x_additional={new_x_additional.shape[1]}, y={y.shape[1]}"
        
        # Output debug info
        if os.environ.get("ABLATION_DEBUG", "False").lower() == "true":
            exp_id = os.environ.get("ABLATION_EXPERIMENT_ID", "?")
            print(f"[DEBUG] Exp {exp_id} feature dimensions: x_traj={new_x_traj.shape[-1]}, x_additional={new_x_additional.shape[-1]}")
        
        # Verify Tensor consistency for experiments that preserve all features
        # This helps identify if tensor reconstruction introduces any differences
        if (features_config.get("use_gps", False) and 
            features_config.get("use_distance", False) and 
            features_config.get("use_minute", False) and
            not features_config.get("use_binary", False) and
            not features_config.get("use_momentum", False) and
            not features_config.get("use_velocity", False) and
            not features_config.get("use_angular", False)):
            # All 4 main features preserved, should match original x_traj[:, :, :4]
            if x_traj.shape[-1] >= 4:
                if torch.allclose(new_x_traj, x_traj[:, :, :4], atol=1e-7):
                    exp_id = os.environ.get("ABLATION_EXPERIMENT_ID", "?")
                    print(f"[VERIFY] Exp {exp_id}: Tensor reconstruction is identical to original (max diff < 1e-7)")
                else:
                    exp_id = os.environ.get("ABLATION_EXPERIMENT_ID", "?")
                    max_diff = torch.max(torch.abs(new_x_traj - x_traj[:, :, :4])).item()
                    print(f"[WARNING] Exp {exp_id}: Tensor reconstruction differs from original!")
                    print(f"[WARNING] Max difference: {max_diff}")
                    print(f"[WARNING] This may affect model training results")
        
        new_dataset = torch.utils.data.TensorDataset(new_x_traj, new_x_additional, y)
        
        return new_dataset
    
    def _compute_velocity_and_angular(self, x_traj, home_coordinate):
        """
        Compute velocity and angular changes.
        x_traj: [days, slots, features] where features contain [long, lat, distance, minute, ...]
        """
        # Extract GPS coordinates
        long = x_traj[:, :, 0].numpy()
        lat = x_traj[:, :, 1].numpy()
        
        # Compute velocity (distance change rate between adjacent time points)
        # Assume time interval is 15 minutes (inferred from code)
        time_interval_minutes = 15
        time_interval_seconds = time_interval_minutes * 60
        
        # Compute distance between adjacent points
        velocity = np.zeros_like(long)
        angular = np.zeros_like(long)
        
        for day_idx in range(long.shape[0]):
            for slot_idx in range(1, long.shape[1]):
                # Compute distance (using spherical distance)
                prev_pos = np.array([lat[day_idx, slot_idx-1], long[day_idx, slot_idx-1]])
                curr_pos = np.array([lat[day_idx, slot_idx], long[day_idx, slot_idx]])
                
                # Compute distance (meters)
                dist = compute_dist(
                    prev_pos[None, :],
                    curr_pos[None, :],
                    spherical_dist=True
                )[0]
                
                # Velocity = distance / time (m/s)
                velocity[day_idx, slot_idx] = dist / time_interval_seconds if time_interval_seconds > 0 else 0
                
                # Compute angular change (direction change)
                if slot_idx > 1:
                    prev_prev_pos = np.array([lat[day_idx, slot_idx-2], long[day_idx, slot_idx-2]])
                    
                    # Compute angle between two vectors
                    vec1 = curr_pos - prev_pos
                    vec2 = prev_pos - prev_prev_pos
                    
                    # Compute angle (radians)
                    if np.linalg.norm(vec1) > 0 and np.linalg.norm(vec2) > 0:
                        cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                        cos_angle = np.clip(cos_angle, -1.0, 1.0)
                        angle = np.arccos(cos_angle)
                        angular[day_idx, slot_idx] = angle
                    else:
                        angular[day_idx, slot_idx] = 0
        
        # Normalize velocity and angular
        # Velocity normalization: assume max velocity is 100 km/h = 27.78 m/s
        max_velocity = 27.78
        velocity = np.clip(velocity / max_velocity, 0, 1)
        
        # Angular normalization: max angle is pi (180 degrees)
        max_angular = np.pi
        angular = angular / max_angular
        
        # Convert to tensor
        velocity_tensor = torch.from_numpy(velocity).float().unsqueeze(-1)
        angular_tensor = torch.from_numpy(angular).float().unsqueeze(-1)
        
        return velocity_tensor, angular_tensor
    
    def _set_data_headers(self):
        """Set data headers (for logging)"""
        data_headers = [
            ["Long", "Lat", "Home-Distance", "SD-Home-Distance"],
            ["Not Holiday", "Is Holiday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Timeslot"],
            ["Label"],
        ]
        return data_headers
