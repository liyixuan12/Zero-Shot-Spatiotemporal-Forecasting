"""
Decision Tree Baseline — User-Split × Horizon Comparison (H=1 vs H=3)
======================================================================
用户划分版：80% 用户训练，20% 未见用户测试。
作为 Transformer Exp 8 (Full + Momentum) user-split 的 baseline 对比。

非交互式脚本：
  - 3 split seeds: [2, 42, 123]  (用户分组 + DT random_state)
  - 2 horizons: H=1 day vs H=3 days
  - 数据集: discrete_bert_v2_IAR.json

输出：
  - 终端打印 H=1 vs H=3 对比表
  - JSON + TXT 保存到 results/
======================================================================
"""

import os
import sys
import json
import numpy as np
import torch

from datetime import datetime
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import TensorDataset

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from data.internal.data_processing import data_processing_util

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "local_data", "storage",
                         "discrete_bert_v2_IAR.json")

SPLIT_SEEDS = [2, 42, 123]
HORIZONS = [1, 3]
WINDOW_SIZE = 16
TEST_RATIO = 0.2
WINDOW_STRIDE = 5  # stride for sliding-window offset to reduce memory

# Exp 8: Full + Momentum
FEATURES_CONFIG = {
    "use_long": True,
    "use_lat": True,
    "use_distance": True,
    "use_minute": True,
    "use_momentum": True,
    "use_is_holiday": True,
    "use_weak_day": True,
    "use_timeslot": True,
}


# ---------------------------------------------------------------------------
# Feature helpers (same as run_exp8_horizon_usersplit.py)
# ---------------------------------------------------------------------------

def compute_intraday_momentum(distance_tensor):
    """Intra-day momentum: diff of distance within each day, tanh-normalised."""
    days, slots, _ = distance_tensor.shape
    momentum = torch.zeros_like(distance_tensor)
    if slots > 1:
        momentum[:, 1:, :] = distance_tensor[:, 1:, :] - distance_tensor[:, :-1, :]
    scale_factor = 100.0
    momentum = torch.tanh(momentum * scale_factor)
    momentum = torch.nan_to_num(momentum, nan=0.0)
    return momentum


def filter_features(dataset, features_config):
    """Filter a TensorDataset according to *features_config*."""
    x_traj, x_additional, y = dataset.tensors

    new_x_traj_list = []
    if features_config.get("use_long", False) and x_traj.shape[-1] > 0:
        new_x_traj_list.append(x_traj[:, :, 0:1])
    if features_config.get("use_lat", False) and x_traj.shape[-1] > 1:
        new_x_traj_list.append(x_traj[:, :, 1:2])
    if features_config.get("use_distance", False) and x_traj.shape[-1] > 2:
        new_x_traj_list.append(x_traj[:, :, 2:3])
    if features_config.get("use_minute", False) and x_traj.shape[-1] > 3:
        new_x_traj_list.append(x_traj[:, :, 3:4])
    if features_config.get("use_momentum", False):
        momentum = compute_intraday_momentum(x_traj[:, :, 2:3])
        new_x_traj_list.append(momentum)

    if new_x_traj_list:
        new_x_traj = torch.cat(new_x_traj_list, dim=-1)
    else:
        new_x_traj = x_traj[:, :, 2:3]

    new_x_additional_list = []
    if features_config.get("use_is_holiday", False) and x_additional.shape[-1] >= 2:
        new_x_additional_list.append(x_additional[:, :, 0:2])
    if features_config.get("use_weak_day", False) and x_additional.shape[-1] >= 9:
        new_x_additional_list.append(x_additional[:, :, 2:9])
    if features_config.get("use_timeslot", False) and x_additional.shape[-1] >= 10:
        new_x_additional_list.append(x_additional[:, :, 9:10])

    if new_x_additional_list:
        new_x_additional = torch.cat(new_x_additional_list, dim=-1)
    else:
        s0, s1 = x_additional.shape[0], x_additional.shape[1]
        new_x_additional = torch.zeros((s0, s1, 1), dtype=x_additional.dtype)

    return TensorDataset(new_x_traj, new_x_additional, y)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_users(data_path):
    """Load and process every user. Returns list of TensorDatasets."""
    print(f"Loading raw data from: {data_path}")
    with open(data_path, "r") as f:
        raw_data = f.read()

    json_data = json.loads(raw_data)
    n_users = len(json_data) // 2
    print(f"Found {n_users} users in data file.")

    all_user_datasets = []
    for idx in range(0, len(json_data), 2):
        user_idx = idx // 2
        home_coordinate = json_data[idx]["coordinate"]
        user_data = json_data[idx + 1]

        train_dataset, _ = data_processing_util.process_user(
            home_coordinate,
            user_data,
            min_date=None,
            max_date=None,
            extra_days=0,
            extrapolate_to="none",
            validation_split_percentage=0,
            count_interpolation=True,
            add_temporal_features=True,
            generate_location=True,
            normalize=False,
            add_timeslot_feature=True,
        )

        filtered = filter_features(train_dataset, FEATURES_CONFIG)
        n_days = filtered.tensors[0].shape[0]
        print(f"  User {user_idx}: {n_days} days, "
              f"x_traj={filtered.tensors[0].shape}, "
              f"x_add={filtered.tensors[1].shape}")
        all_user_datasets.append(filtered)

    return all_user_datasets


# ---------------------------------------------------------------------------
# User splitting
# ---------------------------------------------------------------------------

def split_users(n_users, seed, test_ratio=TEST_RATIO):
    """Return (train_indices, test_indices) as sorted lists."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_users)
    n_test = max(1, int(n_users * test_ratio))
    test_indices = sorted(perm[:n_test].tolist())
    train_indices = sorted(perm[n_test:].tolist())
    return train_indices, test_indices


# ---------------------------------------------------------------------------
# Sliding-window sample builder
# ---------------------------------------------------------------------------

def build_samples_for_users(user_datasets, user_indices, horizon):
    """
    Build (X, y) from the given users' full data using sliding windows.

    For each valid window offset per user:
      - Input: flatten x_traj + x_additional for the 16-day window
      - Target: for each non-NaN timeslot in next H days → one sample
        with extra features: target_day_offset, target_timeslot_index
    """
    X_list, y_list = [], []

    for uid in user_indices:
        dataset = user_datasets[uid]
        x_traj, x_add, labels = dataset.tensors
        x_traj_np = x_traj.numpy()
        x_add_np = x_add.numpy()
        labels_np = labels.numpy()

        n_days = x_traj_np.shape[0]
        timeslots = x_traj_np.shape[1]

        min_required = WINDOW_SIZE + horizon
        if n_days < min_required:
            continue

        combined = np.concatenate([x_traj_np, x_add_np], axis=-1)

        for offset in range(0, n_days - WINDOW_SIZE - horizon + 1, WINDOW_STRIDE):
            window_flat = combined[offset:offset + WINDOW_SIZE].reshape(-1)

            target_start = offset + WINDOW_SIZE
            target_end = target_start + horizon
            target_block = labels_np[target_start:target_end]

            for d in range(horizon):
                for s in range(timeslots):
                    label_val = target_block[d, s]
                    if np.isnan(label_val):
                        continue
                    sample = np.concatenate([
                        window_flat,
                        [float(d) / max(horizon - 1, 1)],
                        [float(s) / max(timeslots - 1, 1)],
                    ])
                    X_list.append(sample)
                    y_list.append(label_val)

    X = np.array(X_list, dtype=np.float32) if X_list else np.empty((0,))
    y = np.array(y_list, dtype=np.float32) if y_list else np.empty((0,))
    return X, y


# ---------------------------------------------------------------------------
# Train & evaluate
# ---------------------------------------------------------------------------

def train_and_evaluate(X_train, y_train, X_test, y_test, seed):
    """Train a DecisionTreeClassifier, evaluate on test set, return metrics."""
    if len(X_train) == 0 or len(X_test) == 0:
        return {
            "accuracy": None, "precision": None,
            "recall": None, "f1_score": None,
            "total_samples": 0,
            "error": "No valid data",
        }

    clf = DecisionTreeClassifier(
        random_state=seed, class_weight="balanced",
        max_features="sqrt", max_depth=30,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    tp = int(np.sum((y_pred == 1) & (y_test == 1)))
    tn = int(np.sum((y_pred == 0) & (y_test == 0)))
    fp = int(np.sum((y_pred == 1) & (y_test == 0)))
    fn = int(np.sum((y_pred == 0) & (y_test == 1)))

    return {
        "accuracy":  round(accuracy  * 100, 2),
        "precision": round(precision * 100, 2),
        "recall":    round(recall    * 100, 2),
        "f1_score":  round(f1        * 100, 2),
        "total_samples":     len(y_test),
        "train_samples":     len(y_train),
        "positive_samples":  int(np.sum(y_test == 1)),
        "negative_samples":  int(np.sum(y_test == 0)),
        "true_positive": tp, "true_negative": tn,
        "false_positive": fp, "false_negative": fn,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_across_seeds(results_list):
    """Compute mean +/- std for each metric across seeds."""
    keys = ["accuracy", "precision", "recall", "f1_score"]
    agg = {}
    for k in keys:
        vals = [r["metrics"][k] for r in results_list
                if r["metrics"].get(k) is not None]
        if vals:
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 2)
            agg[f"{k}_std"]  = round(float(np.std(vals)),  2)
        else:
            agg[f"{k}_mean"] = None
            agg[f"{k}_std"]  = None
    return agg


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def format_comparison_table(results_h1, agg_h1, results_h3, agg_h3):
    """Generate H=1 vs H=3 user-split comparison table string."""
    lines = []
    lines.append("=" * 100)
    lines.append("Decision Tree Baseline — Horizon Comparison (User Split)")
    lines.append(f"Dataset: discrete_bert_v2_IAR.json  |  Window: {WINDOW_SIZE} days  |  "
                 f"User split: {1-TEST_RATIO:.0%} train / {TEST_RATIO:.0%} test")
    lines.append(f"Split seeds: {SPLIT_SEEDS}")
    lines.append("=" * 100)

    # Aggregated comparison
    lines.append("")
    lines.append(f"Aggregated Results (mean +/- std across {len(SPLIT_SEEDS)} user splits)")
    lines.append("-" * 100)
    header = f"{'Metric':<12} | {'H=1 day':^24} | {'H=3 days':^24} | {'Delta':^12}"
    lines.append(header)
    lines.append("-" * 100)

    metric_keys = [
        ("Accuracy",  "accuracy"),
        ("Precision", "precision"),
        ("Recall",    "recall"),
        ("F1-Score",  "f1_score"),
    ]

    for label, key in metric_keys:
        v1 = agg_h1.get(f"{key}_mean")
        s1 = agg_h1.get(f"{key}_std")
        v3 = agg_h3.get(f"{key}_mean")
        s3 = agg_h3.get(f"{key}_std")

        def _fmt(v, s):
            if v is None:
                return "N/A"
            return f"{v:.2f} +/- {s:.2f}%" if s is not None else f"{v:.2f}%"

        cell1 = _fmt(v1, s1)
        cell3 = _fmt(v3, s3)

        if v1 is not None and v3 is not None:
            delta = v3 - v1
            delta_str = f"{'+' if delta >= 0 else ''}{delta:.2f}%"
        else:
            delta_str = "N/A"

        lines.append(f"{label:<12} | {cell1:^24} | {cell3:^24} | {delta_str:^12}")

    lines.append("-" * 100)

    # Per-seed details for H=1
    lines.append("")
    lines.append("Per-seed details — H=1 day:")
    seed_hdr = (f"{'Seed':^6} | {'#Train':^7} | {'#Test':^6} | "
                f"{'Accuracy':^10} | {'Precision':^10} | {'Recall':^10} | "
                f"{'F1':^10} | {'Samples':^10}")
    lines.append(seed_hdr)
    lines.append("-" * len(seed_hdr))
    for r in results_h1:
        m = r["metrics"]
        if "error" in m:
            lines.append(f"{r['seed']:^6} | {r['n_train']:^7} | {r['n_test']:^6} | "
                         f"{'ERR':^10} | {'ERR':^10} | {'ERR':^10} | "
                         f"{'ERR':^10} | {'N/A':^10}")
        else:
            lines.append(
                f"{r['seed']:^6} | {r['n_train']:^7} | {r['n_test']:^6} | "
                f"{m.get('accuracy','N/A'):^10} | {m.get('precision','N/A'):^10} | "
                f"{m.get('recall','N/A'):^10} | {m.get('f1_score','N/A'):^10} | "
                f"{m.get('total_samples','N/A'):^10}"
            )

    # Per-seed details for H=3
    lines.append("")
    lines.append("Per-seed details — H=3 days:")
    lines.append(seed_hdr)
    lines.append("-" * len(seed_hdr))
    for r in results_h3:
        m = r["metrics"]
        if "error" in m:
            lines.append(f"{r['seed']:^6} | {r['n_train']:^7} | {r['n_test']:^6} | "
                         f"{'ERR':^10} | {'ERR':^10} | {'ERR':^10} | "
                         f"{'ERR':^10} | {'N/A':^10}")
        else:
            lines.append(
                f"{r['seed']:^6} | {r['n_train']:^7} | {r['n_test']:^6} | "
                f"{m.get('accuracy','N/A'):^10} | {m.get('precision','N/A'):^10} | "
                f"{m.get('recall','N/A'):^10} | {m.get('f1_score','N/A'):^10} | "
                f"{m.get('total_samples','N/A'):^10}"
            )

    lines.append("=" * 100)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Run one horizon across all seeds
# ---------------------------------------------------------------------------

def run_all_seeds_for_horizon(all_user_datasets, horizon):
    """
    For a given horizon, train+evaluate across all SPLIT_SEEDS.
    Returns (per_seed_results_list, aggregated_dict).
    """
    n_users = len(all_user_datasets)
    all_results = []

    for seed in SPLIT_SEEDS:
        print(f"\n{'#' * 90}")
        print(f"#  H={horizon} day{'s' if horizon > 1 else ''}  |  Split seed: {seed}")
        print(f"{'#' * 90}")

        train_indices, test_indices = split_users(n_users, seed)
        n_train_users = len(train_indices)
        n_test_users = len(test_indices)
        print(f"  Train users: {n_train_users}  |  Test users: {n_test_users}")
        print(f"  Train indices: {train_indices}")
        print(f"  Test  indices: {test_indices}")

        # Build samples from train and test user groups
        print(f"  Building train samples ...")
        X_train, y_train = build_samples_for_users(
            all_user_datasets, train_indices, horizon
        )
        print(f"  Building test samples ...")
        X_test, y_test = build_samples_for_users(
            all_user_datasets, test_indices, horizon
        )
        print(f"  Train samples: {len(y_train)}  |  Test samples: {len(y_test)}")

        # Train and evaluate
        print(f"  Training DT (H={horizon}, seed={seed}) ...")
        metrics = train_and_evaluate(X_train, y_train, X_test, y_test, seed)

        print(f"  [H={horizon} Seed={seed}] Acc={metrics.get('accuracy')}%  "
              f"P={metrics.get('precision')}%  R={metrics.get('recall')}%  "
              f"F1={metrics.get('f1_score')}%")

        all_results.append({
            "seed": seed,
            "horizon": horizon,
            "n_train": n_train_users,
            "n_test": n_test_users,
            "train_indices": train_indices,
            "test_indices": test_indices,
            "metrics": metrics,
        })

    agg = aggregate_across_seeds(all_results)
    return all_results, agg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 100)
    print("Decision Tree Baseline — User-Split × Horizon Comparison")
    print(f"  H=1 day vs H=3 days  |  Split seeds: {SPLIT_SEEDS}  |  "
          f"Test ratio: {TEST_RATIO}")
    print(f"  Window: {WINDOW_SIZE} days  |  Dataset: discrete_bert_v2_IAR.json")
    print("=" * 100)

    # 1. Load ALL users once
    all_user_datasets = load_all_users(DATA_FILE)
    n_users = len(all_user_datasets)
    print(f"\nTotal users loaded: {n_users}")

    # 2. H=1
    print(f"\n{'=' * 100}")
    print(">>> Running H=1 day ...")
    print(f"{'=' * 100}")
    results_h1, agg_h1 = run_all_seeds_for_horizon(all_user_datasets, horizon=1)

    # 3. H=3
    print(f"\n{'=' * 100}")
    print(">>> Running H=3 days ...")
    print(f"{'=' * 100}")
    results_h3, agg_h3 = run_all_seeds_for_horizon(all_user_datasets, horizon=3)

    # 4. Print comparison
    table = format_comparison_table(results_h1, agg_h1, results_h3, agg_h3)
    print("\n")
    print(table)

    # 5. Save
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = os.path.join(RESULTS_DIR,
                             f"dt_baseline_horizon_usersplit_{timestamp}.json")
    payload = {
        "experiment": "Decision Tree Baseline — User Split",
        "dataset": "discrete_bert_v2_IAR.json",
        "split_seeds": SPLIT_SEEDS,
        "horizons": HORIZONS,
        "window_size": WINDOW_SIZE,
        "test_ratio": TEST_RATIO,
        "features_config": FEATURES_CONFIG,
        "n_users": n_users,
        "H1": {"aggregated": agg_h1, "per_seed": results_h1},
        "H3": {"aggregated": agg_h3, "per_seed": results_h3},
        "timestamp": timestamp,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[Saved] JSON: {json_path}")

    txt_path = os.path.join(RESULTS_DIR,
                            f"dt_baseline_horizon_usersplit_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(f"[Saved] TXT:  {txt_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
