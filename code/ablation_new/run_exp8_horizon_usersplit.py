"""
Exp 8: Full + Momentum — User-Split Generalization × Horizon Comparison
========================================================================
非交互式脚本，运行 Exp 8 (Full + Momentum) 的 用户级泛化实验：
  - 3 split seeds: [2, 42, 123]  — 每个 seed 产生不同的 train/test 用户划分
  - 2 horizons: H=1 day vs H=3 days
  - 在 train 用户上训练，在 test 用户（完全未见过）上评估

数据集: discrete_bert_v2_IAR.json

输出：
  - 终端打印 H=1 vs H=3 对比表（Accuracy / Precision / Recall / F1，mean ± std）
  - JSON 文件：完整详细结果
  - TXT 文件：可读的对比摘要
========================================================================
"""

import os
import sys
import json
import warnings
import numpy as np
import torch
import pytorch_lightning as pl

from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from data.internal.data_processing import data_processing_util
from data.internal.global_ts_dataset import global_timeseries_dataset
from models.ablation_transformer_wrapper import ablation_transformer_wrapper
from models.internal.model_util import model_util

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "local_data", "storage",
                         "discrete_bert_v2_IAR.json")

SPLIT_SEEDS = [2, 42, 123]
HORIZONS = [1, 3]
TEST_RATIO = 0.2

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

# Training hyper-parameters
BATCH_SIZE = 32
EPOCHS = 20
SEQUENCE_SIZE = 16
STRIDE_SIZE = 1
HIDDEN_DIM = 64
TRANSFORMER_LINEAR_DIM = 512
TRANSFORMER_LAYER_COUNT = 4


# ---------------------------------------------------------------------------
# Feature filtering helpers (reused from user_split_generalization.py)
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
    """
    Filter a TensorDataset according to *features_config*.
    Mirrors ablation_new_data_procurer._filter_features().
    """
    x_traj, x_additional, y = dataset.tensors

    # ---------- x_traj ----------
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

    # ---------- x_additional ----------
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
    """
    Load and process every user from the JSON storage file.
    Returns a list of TensorDatasets, one per user (all days, no temporal split).
    """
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
            normalize=False,  # avoid using full-timeline statistics; model does not require per-user normalization for this ablation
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
# Splitting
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
# Training
# ---------------------------------------------------------------------------

def build_dataloaders(user_datasets, user_indices, batch_size, window_size, stride):
    """
    Build a DataLoader for the given user indices using global_timeseries_dataset.
    """
    selected = [user_datasets[i] for i in user_indices]
    gts = global_timeseries_dataset(
        selected,
        window_size=window_size,
        stride=stride,
        window_size_compensation="padding",
    )
    if len(gts) == 0:
        return None, 0
    dl = DataLoader(gts, batch_size=batch_size, shuffle=True,
                    num_workers=0, pin_memory=False)
    return dl, len(gts)


def train_model(user_datasets, train_indices, seed, horizon):
    """
    Train an ablation_transformer_wrapper on the given train users
    with the specified prediction horizon.
    Returns the trained model and the accelerator string.
    """
    pl.seed_everything(seed, workers=True)

    # Set model config env var — includes prediction_total_length for horizon
    model_config = {
        "hidden_dim": HIDDEN_DIM,
        "transformer_linear_dim": TRANSFORMER_LINEAR_DIM,
        "transformer_layer_count": TRANSFORMER_LAYER_COUNT,
        "prediction_total_length": horizon,
        # positional_encoding is NOT set → default "time2vec" from parent class
    }
    os.environ["ABLATION_MODEL_CONFIG"] = json.dumps(model_config)

    # Also set feature env vars (for consistency)
    os.environ["ABLATION_NEW_EXPERIMENT_ID"] = "8"
    os.environ["ABLATION_NEW_FEATURES"] = json.dumps(FEATURES_CONFIG)

    # Derive feature dimensions from the first train user
    sample = user_datasets[train_indices[0]]
    feature_dims = [t.size(-1) for t in sample.tensors[:-1]]
    while len(feature_dims) < 3:
        feature_dims.append(None)

    # Create model
    model = ablation_transformer_wrapper(*feature_dims)
    print(f"  Model created — feature_dims={feature_dims}, "
          f"prediction_total_length={model.prediction_total_length}")

    # Build train DataLoader
    train_dl, n_train_samples = build_dataloaders(
        user_datasets, train_indices, BATCH_SIZE, SEQUENCE_SIZE, STRIDE_SIZE
    )
    if train_dl is None:
        raise RuntimeError("No training samples could be generated.")
    print(f"  Training samples: {n_train_samples}  (batches: {len(train_dl)})")

    # Determine accelerator
    if torch.cuda.is_available():
        accelerator = "cuda"
        precision = "medium"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        accelerator = "mps"
        precision = "highest"
    else:
        accelerator = "cpu"
        precision = "highest"
    torch.set_float32_matmul_precision(precision)

    # Lightning Trainer
    log_dir = os.path.join(PROJECT_ROOT, "training_results",
                           "user_split_horizon")
    os.makedirs(log_dir, exist_ok=True)

    last_ckpt = ModelCheckpoint(
        filename="conclusion-{epoch:0>7}",
        every_n_epochs=1,
        monitor=None,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    trainer = pl.Trainer(
        enable_progress_bar=True,
        deterministic=True,
        max_epochs=EPOCHS,
        log_every_n_steps=1,
        accelerator=accelerator,
        devices="auto",
        default_root_dir=log_dir,
        callbacks=[last_ckpt, lr_monitor],
        logger=CSVLogger(save_dir=log_dir),
        num_sanity_val_steps=0,
    )

    model_util.set_batch_count(len(train_dl))

    # Suppress harmless warnings
    warnings.filterwarnings("ignore", ".*does not have many workers.*")
    warnings.filterwarnings("ignore", ".*Experiment logs directory.*")
    warnings.filterwarnings(
        "ignore",
        ".*You defined a `validation_step` but have no `val_dataloader`.*",
    )
    warnings.filterwarnings("ignore", ".*mean of empty slice.*")

    trainer.fit(model, train_dataloaders=train_dl)

    used_accelerator = (
        str(type(trainer.accelerator).__name__)
        .lower()
        .replace("accelerator", "")
    )

    return model, used_accelerator


# ---------------------------------------------------------------------------
# Evaluation on test users
# ---------------------------------------------------------------------------

def evaluate_on_test_users(model, user_datasets, test_indices, device_str):
    """
    Sliding-window evaluation on *test* users.
    Mirrors AblationExperiment._compute_detailed_metrics().
    Returns a metrics dict.
    """
    model.to(device_str)
    model.eval()

    window_size = 16
    prediction_total_length = getattr(model, "prediction_total_length", 1)
    window_offset_step = 1

    all_predictions = []
    all_labels = []
    all_probs = []

    for uid in test_indices:
        dataset = user_datasets[uid]
        if dataset is None or len(dataset) == 0:
            continue

        x_traj, x_additional, labels = dataset.tensors
        x_traj = x_traj.to(device_str)
        x_additional = x_additional.to(device_str)
        labels = labels.to(device_str)

        total_days = x_traj.shape[0]
        min_required = window_size + prediction_total_length
        if total_days < min_required:
            continue

        max_offset = total_days - window_size - prediction_total_length

        with torch.no_grad():
            for offset in range(0, max_offset + 1, window_offset_step):
                try:
                    start_idx = offset
                    end_idx = offset + window_size
                    target_start = end_idx
                    target_end = target_start + prediction_total_length

                    x_input = x_traj[start_idx:end_idx, :, :]
                    x_add_input = x_additional[start_idx:end_idx, :, :]
                    target = labels[target_start:target_end, :]

                    model.max_input_length = x_input.shape[0]

                    outputs = model(
                        x_input,
                        x_add_input,
                        mode="auto-regressive",
                        remove_empty_trailing_slots=False,
                        roll_output=False,
                    )

                    if isinstance(outputs, tuple):
                        outputs = outputs[0]

                    mask = ~target.isnan()
                    pred_probs = torch.sigmoid(outputs)
                    pred_squeezed = pred_probs.squeeze(-1)

                    if pred_squeezed.shape != target.shape:
                        if len(pred_squeezed.shape) > len(target.shape):
                            pred_squeezed = pred_squeezed.squeeze()
                        elif len(pred_squeezed.shape) < len(target.shape):
                            target = target.squeeze()

                    if mask.sum() == 0:
                        continue

                    filtered_pred = pred_squeezed[mask]
                    filtered_target = target[mask]
                    binary_pred = (filtered_pred > 0.5).float()

                    all_predictions.extend(binary_pred.cpu().numpy().flatten().tolist())
                    all_labels.extend(filtered_target.cpu().numpy().flatten().tolist())
                    all_probs.extend(filtered_pred.cpu().numpy().flatten().tolist())
                except Exception:
                    continue

    if len(all_predictions) == 0 or len(all_labels) == 0:
        return {
            "accuracy": None, "precision": None,
            "recall": None, "f1_score": None,
            "total_samples": 0,
            "error": "No valid data for evaluation",
        }

    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, zero_division=0)
    recall = recall_score(all_labels, all_predictions, zero_division=0)
    f1 = f1_score(all_labels, all_predictions, zero_division=0)

    tp = int(np.sum((all_predictions == 1) & (all_labels == 1)))
    tn = int(np.sum((all_predictions == 0) & (all_labels == 0)))
    fp = int(np.sum((all_predictions == 1) & (all_labels == 0)))
    fn = int(np.sum((all_predictions == 0) & (all_labels == 1)))

    return {
        "accuracy":  round(accuracy  * 100, 2),
        "precision": round(precision * 100, 2),
        "recall":    round(recall    * 100, 2),
        "f1_score":  round(f1        * 100, 2),
        "total_samples":     len(all_labels),
        "positive_samples":  int(np.sum(all_labels == 1)),
        "negative_samples":  int(np.sum(all_labels == 0)),
        "true_positive": tp, "true_negative": tn,
        "false_positive": fp, "false_negative": fn,
    }


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def aggregate_across_seeds(all_results):
    """Compute mean +/- std for each metric across seeds."""
    keys = ["accuracy", "precision", "recall", "f1_score"]
    agg = {}
    for k in keys:
        vals = [r["metrics"][k] for r in all_results
                if r["metrics"].get(k) is not None]
        if vals:
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 2)
            agg[f"{k}_std"]  = round(float(np.std(vals)),  2)
        else:
            agg[f"{k}_mean"] = None
            agg[f"{k}_std"]  = None
    return agg


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def format_comparison_table(results_h1, agg_h1, results_h3, agg_h3):
    """Generate H=1 vs H=3 user-split comparison table."""
    lines = []
    lines.append("=" * 100)
    lines.append("Exp 8: Full + Momentum — User-Split Generalization × Horizon Comparison")
    lines.append(f"Dataset: discrete_bert_v2_IAR.json")
    lines.append(f"Split seeds: {SPLIT_SEEDS}  |  Test ratio: {TEST_RATIO}")
    lines.append(f"Training: batch_size={BATCH_SIZE}, epochs={EPOCHS}, "
                 f"sequence_size={SEQUENCE_SIZE}, stride={STRIDE_SIZE}")
    lines.append("=" * 100)

    # --- Aggregated comparison ---
    lines.append("")
    lines.append("Aggregated Results (mean +/- std across {0} user splits)".format(
        len(SPLIT_SEEDS)))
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

    # --- Per-seed details for H=1 ---
    lines.append("")
    lines.append("Per-seed details — H=1 day:")
    seed_header = (f"{'Seed':^6} | {'#Train':^7} | {'#Test':^6} | "
                   f"{'Accuracy':^10} | {'Precision':^10} | {'Recall':^10} | "
                   f"{'F1':^10} | {'Samples':^10}")
    lines.append(seed_header)
    lines.append("-" * len(seed_header))
    for r in results_h1:
        m = r["metrics"]
        if "error" in m:
            lines.append(f"{r['seed']:^6} | {r['n_train']:^7} | {r['n_test']:^6} | "
                         f"{'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10} | "
                         f"{'ERROR':^10} | {'N/A':^10}")
        else:
            lines.append(
                f"{r['seed']:^6} | {r['n_train']:^7} | {r['n_test']:^6} | "
                f"{m.get('accuracy', 'N/A'):^10} | {m.get('precision', 'N/A'):^10} | "
                f"{m.get('recall', 'N/A'):^10} | {m.get('f1_score', 'N/A'):^10} | "
                f"{m.get('total_samples', 'N/A'):^10}"
            )

    # --- Per-seed details for H=3 ---
    lines.append("")
    lines.append("Per-seed details — H=3 days:")
    lines.append(seed_header)
    lines.append("-" * len(seed_header))
    for r in results_h3:
        m = r["metrics"]
        if "error" in m:
            lines.append(f"{r['seed']:^6} | {r['n_train']:^7} | {r['n_test']:^6} | "
                         f"{'ERROR':^10} | {'ERROR':^10} | {'ERROR':^10} | "
                         f"{'ERROR':^10} | {'N/A':^10}")
        else:
            lines.append(
                f"{r['seed']:^6} | {r['n_train']:^7} | {r['n_test']:^6} | "
                f"{m.get('accuracy', 'N/A'):^10} | {m.get('precision', 'N/A'):^10} | "
                f"{m.get('recall', 'N/A'):^10} | {m.get('f1_score', 'N/A'):^10} | "
                f"{m.get('total_samples', 'N/A'):^10}"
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
        n_train = len(train_indices)
        n_test = len(test_indices)
        print(f"  Train users: {n_train}  |  Test users: {n_test}")
        print(f"  Train indices: {train_indices}")
        print(f"  Test  indices: {test_indices}")

        # Train
        print(f"\n  --- Training (H={horizon}, seed={seed}) ---")
        model, used_accelerator = train_model(
            all_user_datasets, train_indices, seed, horizon
        )

        # Evaluate on test users
        print(f"\n  --- Evaluating on {n_test} test users ---")
        metrics = evaluate_on_test_users(
            model, all_user_datasets, test_indices, used_accelerator
        )

        print(f"\n  [H={horizon} Seed={seed}] Results:")
        print(f"    Accuracy:  {metrics.get('accuracy')}%")
        print(f"    Precision: {metrics.get('precision')}%")
        print(f"    Recall:    {metrics.get('recall')}%")
        print(f"    F1-Score:  {metrics.get('f1_score')}%")
        print(f"    Samples:   {metrics.get('total_samples')}")

        all_results.append({
            "seed": seed,
            "horizon": horizon,
            "n_train": n_train,
            "n_test": n_test,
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
    print("Exp 8: Full + Momentum — User-Split Generalization × Horizon Comparison")
    print(f"  H=1 day vs H=3 days  |  Split seeds: {SPLIT_SEEDS}  |  Test ratio: {TEST_RATIO}")
    print(f"  batch_size={BATCH_SIZE}, epochs={EPOCHS}, "
          f"sequence_size={SEQUENCE_SIZE}, stride={STRIDE_SIZE}")
    print(f"  Dataset: discrete_bert_v2_IAR.json")
    print("=" * 100)

    # ------------------------------------------------------------------
    # 1. Load ALL users once (shared across horizons and seeds)
    # ------------------------------------------------------------------
    all_user_datasets = load_all_users(DATA_FILE)
    n_users = len(all_user_datasets)
    print(f"\nTotal users loaded: {n_users}")

    # ------------------------------------------------------------------
    # 2. Run H=1
    # ------------------------------------------------------------------
    print(f"\n{'=' * 100}")
    print(">>> Running H=1 day ...")
    print(f"{'=' * 100}")
    results_h1, agg_h1 = run_all_seeds_for_horizon(all_user_datasets, horizon=1)

    # ------------------------------------------------------------------
    # 3. Run H=3
    # ------------------------------------------------------------------
    print(f"\n{'=' * 100}")
    print(">>> Running H=3 days ...")
    print(f"{'=' * 100}")
    results_h3, agg_h3 = run_all_seeds_for_horizon(all_user_datasets, horizon=3)

    # ------------------------------------------------------------------
    # 4. Print comparison table
    # ------------------------------------------------------------------
    table = format_comparison_table(results_h1, agg_h1, results_h3, agg_h3)
    print("\n")
    print(table)

    # ------------------------------------------------------------------
    # 5. Save results
    # ------------------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # JSON
    json_path = os.path.join(RESULTS_DIR,
                             f"exp8_horizon_usersplit_{timestamp}.json")
    payload = {
        "experiment": "Exp 8: Full + Momentum — User-Split Generalization × Horizon",
        "dataset": "discrete_bert_v2_IAR.json",
        "split_seeds": SPLIT_SEEDS,
        "horizons": HORIZONS,
        "test_ratio": TEST_RATIO,
        "training_params": {
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "sequence_size": SEQUENCE_SIZE,
            "stride_size": STRIDE_SIZE,
            "hidden_dim": HIDDEN_DIM,
            "transformer_linear_dim": TRANSFORMER_LINEAR_DIM,
            "transformer_layer_count": TRANSFORMER_LAYER_COUNT,
        },
        "features_config": FEATURES_CONFIG,
        "n_users": n_users,
        "H1": {
            "aggregated": agg_h1,
            "per_seed": results_h1,
        },
        "H3": {
            "aggregated": agg_h3,
            "per_seed": results_h3,
        },
        "timestamp": timestamp,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[Saved] JSON: {json_path}")

    # TXT
    txt_path = os.path.join(RESULTS_DIR,
                            f"exp8_horizon_usersplit_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(f"[Saved] TXT:  {txt_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
