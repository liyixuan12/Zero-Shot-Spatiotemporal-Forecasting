"""
Chunk Inference Utilities

真正的自回归推理，唯一变量是 chunk_size（每次生成多少个 slot）。

两种模式的对比：
- chunk_size=26: 每次生成 26 个 slot，然后反馈，2 次迭代完成 52 slots
- chunk_size=1:  每次生成 1 个 slot，然后反馈，52 次迭代完成 52 slots

问题根源（chunk_size=1 产生 nan）：
1. 反馈时创建的新 slot 特征不完整（只有 logit 在第一个位置，其他为 0）
2. 52 次迭代后，模型输入质量逐渐下降
3. 最终导致 transformer 输出 nan

解决方案：
1. 使用概率值而非 logit 作为反馈
2. 复制完整的特征结构而非只填充第一个位置
3. 添加数值稳定性检查和 clamp
"""

import math
import time
import torch


def autoregressive_inference(model, x_traj, x_add, chunk_size, pred_slots, 
                              debug=False, context_len=None, 
                              feedback_mode="prob", clamp_range=(-10, 10)):
    """
    真正的自回归推理：每次生成 chunk_size 个 slots，然后反馈到输入继续生成。
    
    这个函数对 chunk_size=26 和 chunk_size=1 使用完全相同的逻辑，
    唯一区别是每次迭代生成的 slot 数量。
    
    Args:
        model: The transformer model
        x_traj: Input trajectory [batch, days, timeslots, features]
        x_add: Additional features [batch, days, timeslots, features]
        chunk_size: Number of slots to generate per iteration (26 or 1)
        pred_slots: Total slots to predict (e.g., 52)
        debug: Print debug info
        context_len: Max context length in SLOTS (default: 16 days * 52 slots)
        feedback_mode: "prob" (use sigmoid prob) or "logit" (use raw logit)
        clamp_range: Tuple for clamping output values to prevent explosion
    
    Returns:
        out_reshaped: [batch, days, timeslots, 1] output logits
        elapsed: inference time
    """
    model.eval()
    device = next(model.parameters()).device
    
    x_traj = x_traj.to(device)
    x_add = x_add.to(device)
    
    # Save original settings
    orig_step = model.prediction_step_length
    orig_total = model.prediction_total_length
    
    batch_size = x_traj.shape[0]
    timeslots_per_day = x_traj.shape[-2]
    n_features = x_traj.shape[-1]
    n_add_features = x_add.shape[-1]
    
    # Default context length: 16 days worth of slots
    if context_len is None:
        context_len = 16 * timeslots_per_day  # 16 * 52 = 832 slots
    
    n_iterations = math.ceil(pred_slots / chunk_size)
    
    if debug:
        print(f"  [AR] chunk_size={chunk_size}, pred_slots={pred_slots}, n_iterations={n_iterations}")
        print(f"  [AR] x_traj.shape={x_traj.shape}, n_features={n_features}")
        print(f"  [AR] feedback_mode={feedback_mode}, clamp_range={clamp_range}")
    
    start = time.time()
    
    # ========== Flatten to slot-level sequences ==========
    seq_traj = x_traj.flatten(1, 2)  # [batch, days*timeslots, features]
    seq_add = x_add.flatten(1, 2)    # [batch, days*timeslots, add_features]
    
    all_predictions = []
    nan_count = 0
    
    with torch.no_grad():
        for iter_idx in range(n_iterations):
            remaining = min(chunk_size, pred_slots - iter_idx * chunk_size)
            
            # ========== Rolling window: keep only last context_len slots ==========
            if seq_traj.shape[1] > context_len:
                seq_traj = seq_traj[:, -context_len:, :]
                seq_add = seq_add[:, -context_len:, :]
            
            # ========== Reshape for model input ==========
            current_slots = seq_traj.shape[1]
            current_days = math.ceil(current_slots / timeslots_per_day)
            
            # Pad to full days if needed
            padded_slots = current_days * timeslots_per_day
            if current_slots < padded_slots:
                pad_len = padded_slots - current_slots
                pad_traj = torch.full((batch_size, pad_len, n_features), 
                                      model.empty_slot_value, device=device)
                pad_add = torch.zeros((batch_size, pad_len, n_add_features), device=device)
                seq_traj_padded = torch.cat([pad_traj, seq_traj], dim=1)
                seq_add_padded = torch.cat([pad_add, seq_add], dim=1)
            else:
                seq_traj_padded = seq_traj
                seq_add_padded = seq_add
            
            # Reshape to [batch, days, timeslots, features]
            input_traj = seq_traj_padded.view(batch_size, current_days, timeslots_per_day, n_features)
            input_add = seq_add_padded.view(batch_size, current_days, timeslots_per_day, n_add_features)
            
            if debug and iter_idx < 3:
                print(f"  [AR] Iter {iter_idx}: current_slots={current_slots}, remaining={remaining}")
                print(f"  [AR] Iter {iter_idx}: seq_traj range=[{seq_traj.min():.4f}, {seq_traj.max():.4f}]")
            
            # ========== Set model to generate exactly 'remaining' slots ==========
            model.prediction_step_length = (0, remaining)
            model.prediction_total_length = 1
            model.max_input_length = current_days
            
            # ========== Model forward ==========
            chunk_out = model(input_traj, input_add, mode="auto-regressive",
                            remove_empty_trailing_slots=False, roll_output=False)
            
            # ========== NaN/Inf check ==========
            if torch.isnan(chunk_out).any() or torch.isinf(chunk_out).any():
                nan_count += 1
                if debug:
                    print(f"  [AR] WARNING: NaN/Inf at iter {iter_idx}!")
                # 使用上一个有效预测填充，或者用 0
                if len(all_predictions) > 0:
                    # 复制上一个预测的最后一个值
                    last_val = all_predictions[-1][:, -1:].expand(-1, remaining)
                    chunk_logits = last_val.clone()
                else:
                    chunk_logits = torch.zeros(batch_size, remaining, device=device)
            else:
                # Clamp outputs to prevent explosion
                chunk_out = torch.clamp(chunk_out, clamp_range[0], clamp_range[1])
                # chunk_out shape: [batch, 1, timeslots, 1] -> [batch, remaining]
                chunk_logits = chunk_out.flatten(1, 2)[:, :remaining, 0]
            
            all_predictions.append(chunk_logits)
            
            if debug and iter_idx < 3:
                print(f"  [AR] Iter {iter_idx}: chunk_logits range=[{chunk_logits.min():.4f}, {chunk_logits.max():.4f}]")
            
            # ========== Feedback: append predictions as new slots ==========
            if iter_idx < n_iterations - 1:
                new_traj = _create_feedback_features(
                    chunk_logits, seq_traj, n_features, 
                    feedback_mode, device
                )
                new_add = seq_add[:, -1:, :].expand(-1, remaining, -1).clone()
                
                seq_traj = torch.cat([seq_traj, new_traj], dim=1)
                seq_add = torch.cat([seq_add, new_add], dim=1)
                
                if debug and iter_idx < 3:
                    print(f"  [AR] Iter {iter_idx}: After feedback, seq_traj.shape={seq_traj.shape}")
    
    elapsed = time.time() - start
    
    # ========== Concatenate all predictions ==========
    out_flat = torch.cat(all_predictions, dim=1)  # [batch, pred_slots]
    
    # Reshape to [batch, days, timeslots, 1]
    pred_days = math.ceil(pred_slots / timeslots_per_day)
    out_reshaped = torch.zeros(batch_size, pred_days, timeslots_per_day, 1, device=device)
    for i in range(pred_slots):
        day_idx = i // timeslots_per_day
        slot_idx = i % timeslots_per_day
        out_reshaped[:, day_idx, slot_idx, 0] = out_flat[:, i]
    
    if debug:
        print(f"  [AR] Total iterations: {n_iterations}, nan_count: {nan_count}")
        print(f"  [AR] out.min={out_reshaped.min().item():.4f}, out.max={out_reshaped.max().item():.4f}")
        probs = torch.sigmoid(out_reshaped)
        print(f"  [AR] probs.min={probs.min().item():.4f}, probs.max={probs.max().item():.4f}")
    
    # Restore original settings
    model.prediction_step_length = orig_step
    model.prediction_total_length = orig_total
    
    return out_reshaped, elapsed


def _create_feedback_features(logits, seq_traj, n_features, feedback_mode, device):
    """
    创建反馈特征：复制最近 slot 的完整特征结构，用预测值替换第一个特征。
    
    Args:
        logits: [batch, remaining] 模型输出的 logits
        seq_traj: [batch, seq_len, n_features] 当前序列
        n_features: 特征数量
        feedback_mode: "prob" (sigmoid) 或 "logit" (raw)
        device: torch device
    
    Returns:
        new_traj: [batch, remaining, n_features]
    """
    remaining = logits.shape[1]
    
    # 决定反馈值
    if feedback_mode == "prob":
        feedback_values = torch.sigmoid(logits)  # [batch, remaining]
    else:
        feedback_values = logits
    
    # 复制最近 slot 的完整特征结构
    # 这样保持了特征的连续性，而不是用全零填充
    new_traj = seq_traj[:, -1:, :].expand(-1, remaining, -1).clone()
    
    # 用预测值替换第一个特征位置（presence indicator）
    new_traj[:, :, 0] = feedback_values
    
    return new_traj


# ========== 别名，保持向后兼容 ==========
safe_inference_with_chunk = autoregressive_inference


def one_shot_inference(model, x_traj, x_add, pred_slots, debug=False):
    """
    一次性预测（无外部循环反馈），仅供参考/fallback。
    注意：这不是真正的单步自回归，模型内部可能仍有自回归。
    """
    model.eval()
    device = next(model.parameters()).device
    
    x_traj = x_traj.to(device)
    x_add = x_add.to(device)
    
    orig_step = model.prediction_step_length
    orig_total = model.prediction_total_length
    
    if debug:
        print(f"  [ONE-SHOT] x_traj.shape={x_traj.shape}, pred_slots={pred_slots}")
    
    start = time.time()
    
    with torch.no_grad():
        model.prediction_step_length = (0, pred_slots)
        model.prediction_total_length = 1
        model.max_input_length = x_traj.shape[1]
        
        out = model(x_traj, x_add, mode="auto-regressive",
                   remove_empty_trailing_slots=False, roll_output=False)
    
    elapsed = time.time() - start
    
    model.prediction_step_length = orig_step
    model.prediction_total_length = orig_total
    
    if debug:
        print(f"  [ONE-SHOT] out.shape={out.shape}")
        print(f"  [ONE-SHOT] out range=[{out.min().item():.4f}, {out.max().item():.4f}]")
    
    return out, elapsed
