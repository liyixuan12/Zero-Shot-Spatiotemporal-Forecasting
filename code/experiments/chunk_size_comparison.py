"""
Generation Chunk Size Inference Comparison

Compare chunk_size=26 vs chunk_size=1 at inference time.
Automatically finds checkpoint or trains a quick model.

Usage:
    # 交互模式（推荐）
    python experiments/chunk_size_comparison.py -i                 # Interactive mode with menu
    python experiments/chunk_size_comparison.py --interactive      # Same as -i
    
    # 命令行模式
    python experiments/chunk_size_comparison.py                    # Auto mode (20 epochs if training)
    python experiments/chunk_size_comparison.py --quick            # Quick test mode (5 epochs if training)
    python experiments/chunk_size_comparison.py --test             # Same as --quick
    python experiments/chunk_size_comparison.py --ckpt /path/to/model.ckpt  # Specify checkpoint
    python experiments/chunk_size_comparison.py --train            # Force train new model (20 epochs)
    python experiments/chunk_size_comparison.py --train --quick    # Force train with 5 epochs
    python experiments/chunk_size_comparison.py --epochs 10        # Custom epochs count
    python experiments/chunk_size_comparison.py --slots 26         # Predict 26 slots instead of 52
"""

import os
import sys
import json
import time
import math
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for cluster
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# PyTorch 2.6+ 安全加载设置
# 方案1: 允许常见的类
try:
    from torch.nn.modules.loss import MSELoss, BCEWithLogitsLoss, L1Loss, CrossEntropyLoss
    torch.serialization.add_safe_globals([MSELoss, BCEWithLogitsLoss, L1Loss, CrossEntropyLoss])
except (ImportError, AttributeError):
    pass

# 方案2: Monkey-patch torch.load 默认使用 weights_only=False
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from presence_prediction import presence_prediction
from experiments.chunk_inference_utils import autoregressive_inference


def find_checkpoint():
    """Find the best available checkpoint for Transformer_V2_regressive"""
    # Only search in Transformer_V2_regressive directory
    search_dir = os.path.join(PROJECT_ROOT, "training_results", "Transformer_V2_regressive")
    
    if os.path.exists(search_dir):
        for root, dirs, files in os.walk(search_dir):
            for f in files:
                if f.endswith(".ckpt") and "best" in f.lower():
                    return os.path.join(root, f)
        
        # Fallback: any .ckpt
        for root, dirs, files in os.walk(search_dir):
            for f in files:
                if f.endswith(".ckpt"):
                    return os.path.join(root, f)
    
    return None


def train_model(epochs=20):
    """Train a quick model for comparison"""
    print(f"\n{'='*60}")
    print(f"Training model ({epochs} epochs)...")
    print(f"{'='*60}\n")
    
    pp = presence_prediction(
        model_file="Transformer_V2_regressive",
        data_procurer_file="json_file_procurer",
        data_storage_filename="imputed_54users_filtered.json",
        data_from_storage=True,
        batch_size=10,
        sequence_size=[16],
        stride_size=1,
        logging_mode="full",
        extrapolation="none",
        epochs=epochs,
        split=20,
    )
    
    pp.train()
    
    return pp


def load_model(checkpoint_path=None):
    """Load model from checkpoint or train new one"""
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        # Extract version from path
        parts = checkpoint_path.split('/')
        version = None
        for p in parts:
            if p.startswith('version_'):
                version = p.replace('version_', '')
                break
        
        print(f"Loading checkpoint: {checkpoint_path}")
        
        pp = presence_prediction(
            model_file="Transformer_V2_regressive",
            data_procurer_file="json_file_procurer",
            data_storage_filename="imputed_54users_filtered.json",
            data_from_storage=True,
            sequence_size=[16],
            stride_size=1,
            extrapolation="none",
            version=version,
            split=20,
        )
        return pp
    
    # No checkpoint - train new model
    print("No checkpoint found. Training new model...")
    return train_model(epochs=20)


def inference_with_chunk(model, x_traj, x_add, chunk_size, pred_slots, debug=False, context_len=None):
    """
    Run autoregressive inference with specified chunk_size.
    
    两种模式使用完全相同的自回归逻辑，唯一区别是 chunk_size：
    - chunk_size=26: 每次生成 26 个 slot，反馈，2 次迭代
    - chunk_size=1:  每次生成 1 个 slot，反馈，52 次迭代
    
    Args:
        model: The transformer model
        x_traj: Input trajectory [batch, days, timeslots, features]
        x_add: Additional features [batch, days, timeslots, features]
        chunk_size: Number of slots to generate per iteration (26 or 1)
        pred_slots: Total slots to predict (e.g., 52)
        debug: Print debug info
        context_len: Max context length in SLOTS
    """
    # 两种 chunk_size 使用完全相同的自回归推理逻辑
    out, elapsed = autoregressive_inference(
        model, x_traj, x_add, chunk_size, pred_slots,
        debug=debug, 
        context_len=context_len,
        feedback_mode="prob",  # 使用概率作为反馈，更稳定
        clamp_range=(-10, 10)  # 限制输出范围
    )
    
    return out, elapsed


def run_comparison(pp, pred_slots=96):
    """Run comparison experiment"""
    model = pp.model
    model.to(pp.used_accelerator)
    model.eval()
    
    results = {"chunk_26": {"probs": [], "preds": [], "targets": [], "times": []},
               "chunk_1": {"probs": [], "preds": [], "targets": [], "times": []}}
    
    window_size = 16
    sample_count = 0
    
    print(f"\nPrediction: {pred_slots} slots (~{pred_slots*15/60:.1f} hours)")
    
    for user_idx in range(len(pp.datasets)):
        if pp.datasets[user_idx][1] is None:
            continue
        
        dataset = pp.datasets[user_idx][1]
        if len(dataset) == 0:
            continue
        
        x_traj, x_add, labels = dataset.tensors
        slots_per_day = labels.shape[1]  # 或 x_traj.shape[1]
        total_days = x_traj.shape[0]
        
        if total_days < window_size + 1:
            continue
        
        max_offset = total_days - window_size - 1
        offsets = range(0, max_offset + 1, max(1, max_offset // 5))
        
        for offset in offsets:
            x_in = x_traj[offset:offset + window_size].unsqueeze(0)
            x_add_in = x_add[offset:offset + window_size].unsqueeze(0)
            
            target_start = offset + window_size
            avail_slots = min(pred_slots, (total_days - target_start) * slots_per_day)
            if avail_slots < pred_slots:
                continue
            
            target = labels[target_start:].flatten()[:pred_slots].cpu().numpy()
            
            for chunk_size, key in [(26, "chunk_26"), (1, "chunk_1")]:
                # 第一个样本时打印调试信息
                debug = (sample_count == 0)
                out, t = inference_with_chunk(model, x_in, x_add_in, chunk_size, pred_slots, debug=debug)
                probs = torch.sigmoid(out).squeeze().cpu().numpy().flatten()[:pred_slots]
                preds = (probs > 0.5).astype(float)
                
                if debug:
                    print(f"  [DEBUG] {key}: probs.shape after flatten={probs.shape}, probs[:5]={probs[:5]}")
                
                results[key]["probs"].append(probs)
                results[key]["preds"].append(preds)
                results[key]["targets"].append(target)
                results[key]["times"].append(t)
            
            sample_count += 1
            if sample_count % 10 == 0:
                print(f"  Processed {sample_count} samples...")
    
    print(f"Total: {sample_count} samples")
    return results, pred_slots


def analyze(results, pred_slots, output_dir):
    """Analyze and report results"""
    
    print("\n" + "=" * 70)
    print("RESULTS: Chunk Size Comparison")
    print("=" * 70)
    
    summary = {}
    
    for key in ["chunk_26", "chunk_1"]:
        all_probs = np.vstack(results[key]["probs"])
        all_preds = np.vstack(results[key]["preds"])
        all_targets = np.vstack(results[key]["targets"])
        times = results[key]["times"]
        
        mask = ~np.isnan(all_targets)
        p_flat = all_preds[mask]
        t_flat = all_targets[mask]
        prob_flat = all_probs[mask]
        
        # Metrics
        acc = accuracy_score(t_flat, p_flat) * 100
        prec = precision_score(t_flat, p_flat, zero_division=0) * 100
        rec = recall_score(t_flat, p_flat, zero_division=0) * 100
        f1 = f1_score(t_flat, p_flat, zero_division=0) * 100
        
        # Probability stats
        prob_mean = prob_flat.mean()
        prob_std = prob_flat.std()
        
        # Prediction distribution
        pred_pos = (p_flat == 1).sum()
        pred_neg = (p_flat == 0).sum()
        target_pos = (t_flat == 1).sum()
        target_neg = (t_flat == 0).sum()
        
        summary[key] = {
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "avg_time_ms": np.mean(times) * 1000,
            "prob_mean": prob_mean, "prob_std": prob_std,
            "pred_pos": int(pred_pos), "pred_neg": int(pred_neg),
            "target_pos": int(target_pos), "target_neg": int(target_neg),
        }
        
        # Step-wise metrics
        stepwise = {"slot": [], "accuracy": [], "f1": []}
        for i in range(pred_slots):
            p_col = all_preds[:, i]
            t_col = all_targets[:, i]
            m = ~np.isnan(t_col)
            if m.sum() > 0:
                stepwise["slot"].append(i + 1)
                stepwise["accuracy"].append(accuracy_score(t_col[m], p_col[m]) * 100)
                stepwise["f1"].append(f1_score(t_col[m], p_col[m], zero_division=0) * 100)
        summary[key]["stepwise"] = stepwise
    
    # Print results
    print(f"\n{'Config':<12} | {'Acc':>8} | {'Prec':>8} | {'Rec':>8} | {'F1':>8} | {'Time(ms)':>10} | {'Prob Mean':>10}")
    print("-" * 85)
    for key in ["chunk_26", "chunk_1"]:
        s = summary[key]
        print(f"{key:<12} | {s['accuracy']:>7.2f}% | {s['precision']:>7.2f}% | {s['recall']:>7.2f}% | {s['f1']:>7.2f}% | {s['avg_time_ms']:>10.2f} | {s['prob_mean']:>10.4f}")
    print("-" * 85)
    
    # Difference
    d = {m: summary["chunk_1"][m] - summary["chunk_26"][m] for m in ["accuracy", "precision", "recall", "f1"]}
    print(f"\nDiff (chunk_1 - chunk_26): Acc={d['accuracy']:+.2f}%, Prec={d['precision']:+.2f}%, Rec={d['recall']:+.2f}%, F1={d['f1']:+.2f}%")
    
    speedup = summary["chunk_26"]["avg_time_ms"] / summary["chunk_1"]["avg_time_ms"]
    print(f"Speed: chunk_26 is {1/speedup:.1f}x faster than chunk_1")
    
    # Prediction distribution
    print(f"\nPrediction distribution:")
    for key in ["chunk_26", "chunk_1"]:
        s = summary[key]
        print(f"  {key}: pred={s['pred_pos']} pos / {s['pred_neg']} neg, target={s['target_pos']} pos / {s['target_neg']} neg")
    
    print("=" * 70)
    
    # Plot 1: Accuracy and F1 comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for key, ls in [("chunk_26", "-"), ("chunk_1", "--")]:
        sw = summary[key]["stepwise"]
        axes[0].plot(sw["slot"], sw["accuracy"], ls, label=key, linewidth=2)
        axes[1].plot(sw["slot"], sw["f1"], ls, label=key, linewidth=2)
    
    axes[0].set_xlabel("Prediction Step"); axes[0].set_ylabel("Accuracy (%)"); axes[0].set_title("Accuracy vs Step")
    axes[1].set_xlabel("Prediction Step"); axes[1].set_ylabel("F1 (%)"); axes[1].set_title("F1 vs Step")
    for ax in axes:
        ax.legend(); ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(os.path.join(output_dir, f"chunk_comparison_{ts}.png"), dpi=150)
    plt.close()
    
    # Plot 2: ΔF1 (chunk_1 - chunk_26)
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    sw_26 = summary["chunk_26"]["stepwise"]
    sw_1 = summary["chunk_1"]["stepwise"]
    
    # 计算差异
    delta_f1 = np.array(sw_1["f1"]) - np.array(sw_26["f1"])
    slots = sw_1["slot"]
    
    # 绘制差异曲线
    ax.plot(slots, delta_f1, 'b-', linewidth=2, label='ΔF1 (chunk_1 - chunk_26)')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5, label='Zero line')
    
    # 填充正负区域
    ax.fill_between(slots, 0, delta_f1, where=(delta_f1 >= 0), 
                     color='green', alpha=0.2, label='chunk_1 better')
    ax.fill_between(slots, 0, delta_f1, where=(delta_f1 < 0), 
                     color='red', alpha=0.2, label='chunk_26 better')
    
    ax.set_xlabel("Prediction Step")
    ax.set_ylabel("ΔF1 (%)")
    ax.set_title("F1 Difference: chunk_1 - chunk_26")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"chunk_comparison_delta_f1_{ts}.png"), dpi=150)
    plt.close()
    
    print(f"\nΔF1 statistics:")
    print(f"  Mean: {delta_f1.mean():+.2f}%")
    print(f"  Std:  {delta_f1.std():.2f}%")
    print(f"  Min:  {delta_f1.min():+.2f}% (at step {slots[delta_f1.argmin()]})")
    print(f"  Max:  {delta_f1.max():+.2f}% (at step {slots[delta_f1.argmax()]})")
    
    # Save JSON
    with open(os.path.join(output_dir, f"chunk_comparison_{ts}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    
    print(f"\nResults saved to: {output_dir}/chunk_comparison_{ts}.*")
    
    return summary


def interactive_mode():
    """Interactive mode: choose options via menu"""
    print("=" * 60)
    print("Chunk Size Comparison - Interactive Mode")
    print("=" * 60)
    
    # 1. Choose model source
    print("\n[1/3] Choose Model Source:")
    print("  1. Auto-find checkpoint (recommended)")
    print("  2. Train new model - Quick test (5 epochs)")
    print("  3. Train new model - Full training (20 epochs)")
    print("  4. Train new model - Custom epochs")
    print("  5. Specify checkpoint path")
    
    while True:
        choice = input("\nSelect [1-5]: ").strip()
        if choice in ['1', '2', '3', '4', '5']:
            break
        print("Invalid choice, please try again!")
    
    ckpt_path = None
    epochs = 20
    force_train = False
    
    if choice == '1':
        # Auto-find
        ckpt = find_checkpoint()
        if ckpt:
            print(f"\nFound checkpoint: {ckpt}")
            ckpt_path = ckpt
        else:
            print("\nNo checkpoint found. Will train new model (20 epochs)")
            force_train = True
            epochs = 20
    elif choice == '2':
        force_train = True
        epochs = 5
        print(f"\nWill train new model: {epochs} epochs (quick test)")
    elif choice == '3':
        force_train = True
        epochs = 20
        print(f"\nWill train new model: {epochs} epochs (full training)")
    elif choice == '4':
        while True:
            try:
                epochs = int(input("\nEnter number of epochs: ").strip())
                if epochs > 0:
                    break
                print("Epochs must be greater than 0!")
            except ValueError:
                print("Please enter a valid number!")
        force_train = True
        print(f"\nWill train new model: {epochs} epochs")
    elif choice == '5':
        ckpt_path = input("\nEnter checkpoint path: ").strip()
        if not os.path.exists(ckpt_path):
            print(f"Warning: Path does not exist {ckpt_path}")
            return
    
    # 2. Choose prediction slots
    print("\n[2/3] Choose Prediction Slots:")
    print("  1. 52 slots (8:00 AM - 8:45 PM, default)")
    print("  2. 26 slots (8:00 AM - 2:15 PM, half day)")
    print("  3. Custom")
    
    while True:
        choice = input("\nSelect [1-3]: ").strip()
        if choice in ['1', '2', '3']:
            break
        print("Invalid choice, please try again!")
    
    if choice == '1':
        pred_slots = 52
    elif choice == '2':
        pred_slots = 26
    else:
        while True:
            try:
                pred_slots = int(input("\nEnter number of slots: ").strip())
                if pred_slots > 0:
                    break
                print("Number of slots must be greater than 0!")
            except ValueError:
                print("Please enter a valid number!")
    
    print(f"\nPrediction slots: {pred_slots} slots (~{pred_slots*15/60:.1f} hours)")
    
    # 3. Confirmation
    print("\n[3/3] Configuration Summary:")
    if force_train:
        print(f"  - Model: Train new model ({epochs} epochs)")
    else:
        print(f"  - Model: Use checkpoint {ckpt_path}")
    print(f"  - Prediction slots: {pred_slots}")
    
    confirm = input("\nConfirm and start? [Y/n]: ").strip().lower()
    if confirm and confirm not in ['y', 'yes']:
        print("Cancelled")
        return
    
    # Run experiment
    print("\n" + "=" * 60)
    print("Starting experiment...")
    print("=" * 60)
    
    # Get model
    if force_train:
        pp = train_model(epochs)
    else:
        pp = load_model(ckpt_path)
    
    # Run comparison
    results, slots = run_comparison(pp, pred_slots)
    
    # Analyze
    output_dir = os.path.join(PROJECT_ROOT, "experiments", "results")
    analyze(results, slots, output_dir)
    
    print("\nExperiment completed!")


def main():
    parser = argparse.ArgumentParser(description="Chunk Size Comparison")
    parser.add_argument("--ckpt", type=str, help="Checkpoint path")
    parser.add_argument("--train", action="store_true", help="Force train new model")
    parser.add_argument("--epochs", type=int, help="Training epochs (overrides --quick/--test)")
    parser.add_argument("--slots", type=int, default=52, help="Prediction slots (default: 52 = 8AM-8:45PM)")
    parser.add_argument("--quick", "--test", action="store_true", dest="quick", 
                        help="Quick test mode: train with 5 epochs (default: 20 epochs)")
    parser.add_argument("-i", "--interactive", action="store_true", 
                        help="Interactive mode: choose options via menu")
    args = parser.parse_args()
    
    # 交互模式
    if args.interactive:
        interactive_mode()
        return
    
    # 确定训练轮数
    if args.epochs is not None:
        epochs = args.epochs
    elif args.quick:
        epochs = 5
    else:
        epochs = 20
    
    mode_str = "QUICK TEST MODE (5 epochs)" if args.quick and args.epochs is None else f"FULL MODE ({epochs} epochs)"
    
    print("=" * 60)
    print(f"Chunk Size Comparison: chunk_26 vs chunk_1")
    print(f"Mode: {mode_str}")
    print("=" * 60)
    
    # Get model
    if args.train:
        pp = train_model(epochs)
    elif args.ckpt:
        pp = load_model(args.ckpt)
    else:
        ckpt = find_checkpoint()
        if ckpt:
            print(f"Found checkpoint: {ckpt}")
            pp = load_model(ckpt)
        else:
            print(f"No checkpoint found. Training new model ({epochs} epochs)...")
            pp = train_model(epochs)
    
    # Run comparison
    results, slots = run_comparison(pp, args.slots)
    
    # Analyze
    output_dir = os.path.join(PROJECT_ROOT, "experiments", "results")
    analyze(results, slots, output_dir)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
