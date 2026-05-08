"""
User-Split Generalization Experiment
================================================================================
使用 Exp 8 配置 (Full + Momentum) 在 discrete_bert_v2_IAR.json 数据集上
进行用户级别的泛化实验。

实验设计：
- 将用户分为 train (80%) / test (20%) 两组
- 在 train 用户上训练模型
- 在 test 用户（完全未见过）上评估模型
- 使用 5 个不同的 split seed: [42, 123, 2024, 7, 999]
- 报告 mean ± std across 5 splits

配置 (Exp 8 = Full + Momentum):
- x_traj: [long, lat, distance, minute, momentum]
- x_additional: [is_holiday(2), weak_day(7), timeslot(1)]
- Model: Time2Vec positional encoding, hidden_dim=64,
         transformer_linear_dim=512, transformer_layer_count=4
- Training: batch_size=32, epochs=20, sequence_size=16, stride=1

用法:
    python ablation_new/user_split_generalization.py
================================================================================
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

SPLIT_SEEDS = [42, 123, 2024, 7, 999]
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

# Training hyper-parameters (same as ablation_study_new common_params)
BATCH_SIZE = 32
EPOCHS = 20
SEQUENCE_SIZE = 16
STRIDE_SIZE = 1
HIDDEN_DIM = 64
TRANSFORMER_LINEAR_DIM = 512
TRANSFORMER_LAYER_COUNT = 4

# ---------------------------------------------------------------------------
# Feature filtering helpers (reused from ablation_data_procurer)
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

        # Process with same parameters as ablation_data_procurer
        train_dataset, _ = data_processing_util.process_user(
            home_coordinate,
            user_data,
            min_date=None,
            max_date=None,
            extra_days=0,
            extrapolate_to="none",
            validation_split_percentage=0,   # keep ALL days
            count_interpolation=True,
            add_temporal_features=False,      # momentum computed separately
            generate_location=True,
            normalize=True,
            add_timeslot_feature=True,
        )

        # Apply feature filtering (Exp 8 features)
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


def train_model(user_datasets, train_indices, seed):
    """
    Train an ablation_transformer_wrapper on the given train users.
    Returns the trained model and the accelerator string.
    """
    # Ensure reproducibility
    pl.seed_everything(seed, workers=True)

    # Set model config env var (Time2Vec positional encoding)
    model_config = {
        "hidden_dim": HIDDEN_DIM,
        "transformer_linear_dim": TRANSFORMER_LINEAR_DIM,
        "transformer_layer_count": TRANSFORMER_LAYER_COUNT,
        # positional_encoding is NOT set → default "time2vec" from parent class
    }
    os.environ["ABLATION_MODEL_CONFIG"] = json.dumps(model_config)

    # Derive feature dimensions from the first train user
    sample = user_datasets[train_indices[0]]
    feature_dims = [t.size(-1) for t in sample.tensors[:-1]]
    # Pad to 3 dims if needed (model expects 3 positional args)
    while len(feature_dims) < 3:
        feature_dims.append(None)

    # Create model
    model = ablation_transformer_wrapper(*feature_dims)
    print(f"  Model created — feature_dims={feature_dims}")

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
                           "user_split_generalization")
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

    # Tell model_util the batch count so the LR scheduler can shape its curve
    model_util.set_batch_count(len(train_dl))

    # Suppress harmless warnings
    warnings.filterwarnings("ignore", ".*does not have many workers.*")
    warnings.filterwarnings("ignore", ".*Experiment logs directory.*")
    warnings.filterwarnings(
        "ignore",
        ".*You defined a `validation_step` but have no `val_dataloader`.*",
    )
    warnings.filterwarnings("ignore", ".*mean of empty slice.*")

    # Train
    trainer.fit(model, train_dataloaders=train_dl)

    # Resolve used_accelerator string for .to() calls during evaluation
    used_accelerator = (
        str(type(trainer.accelerator).__name__)
        .lower()
        .replace("accelerator", "")
    )

    return model, used_accelerator


# ---------------------------------------------------------------------------
# Evaluation on test users
# ---------------------------------------------------------------------------

def evaluate_on_test_users(model, user_datasets, test_indices, device):
    """
    Sliding-window evaluation on *test* users.
    Mirrors AblationExperiment._compute_detailed_metrics().
    Returns a metrics dict.
    """
    model.to(device)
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
        x_traj = x_traj.to(device)
        x_additional = x_additional.to(device)
        labels = labels.to(device)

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
# Aggregation & reporting
# ---------------------------------------------------------------------------

def aggregate_across_seeds(all_results):
    """Compute mean ± std for each metric across seeds."""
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


def generate_report(all_results, agg, timestamp):
    """
    Generate human-readable report text.
    """
    lines = []
    lines.append("=" * 110)
    lines.append("User-Split Generalization Experiment — Exp 8: Full + Momentum")
    lines.append("Dataset: discrete_bert_v2_IAR.json")
    lines.append(f"Date: {timestamp}")
    lines.append(f"Split seeds: {SPLIT_SEEDS}    Test ratio: {TEST_RATIO}")
    lines.append(f"Training: batch_size={BATCH_SIZE}, epochs={EPOCHS}, "
                 f"sequence_size={SEQUENCE_SIZE}, stride={STRIDE_SIZE}")
    lines.append("=" * 110)

    # Per-seed results table
    lines.append("")
    header = (f"{'Seed':^8} | {'#Train':^8} | {'#Test':^7} | "
              f"{'Accuracy':^12} | {'Precision':^12} | {'Recall':^12} | {'F1-Score':^12} | "
              f"{'Samples':^10}")
    lines.append(header)
    lines.append("-" * len(header))

    def _f(v):
        return f"{v:.2f}%" if v is not None else "N/A"

    for r in all_results:
        m = r["metrics"]
        lines.append(
            f"{r['seed']:^8} | {r['n_train']:^8} | {r['n_test']:^7} | "
            f"{_f(m.get('accuracy')):^12} | {_f(m.get('precision')):^12} | "
            f"{_f(m.get('recall')):^12} | {_f(m.get('f1_score')):^12} | "
            f"{str(m.get('total_samples', 'N/A')):^10}"
        )

    lines.append("-" * len(header))

    # Aggregated results
    lines.append("")
    lines.append("=" * 80)
    lines.append("Aggregated Results (mean +/- std across 5 user splits)")
    lines.append("=" * 80)
    for k in ["accuracy", "precision", "recall", "f1_score"]:
        m = agg.get(f"{k}_mean")
        s = agg.get(f"{k}_std")
        if m is not None and s is not None:
            lines.append(f"  {k:>12s}:  {m:.2f}% +/- {s:.2f}%")
        else:
            lines.append(f"  {k:>12s}:  N/A")
    lines.append("=" * 80)

    # Per-seed detailed sample stats
    lines.append("")
    lines.append("=" * 100)
    lines.append("Detailed Sample Statistics (per seed)")
    lines.append("=" * 100)
    det_header = (f"{'Seed':^8} | {'Total':^10} | {'Pos':^8} | {'Neg':^8} | "
                  f"{'TP':^8} | {'TN':^8} | {'FP':^8} | {'FN':^8}")
    lines.append(det_header)
    lines.append("-" * len(det_header))
    for r in all_results:
        m = r["metrics"]
        lines.append(
            f"{r['seed']:^8} | {m.get('total_samples', 'N/A'):^10} | "
            f"{m.get('positive_samples', 'N/A'):^8} | {m.get('negative_samples', 'N/A'):^8} | "
            f"{m.get('true_positive', 'N/A'):^8} | {m.get('true_negative', 'N/A'):^8} | "
            f"{m.get('false_positive', 'N/A'):^8} | {m.get('false_negative', 'N/A'):^8}"
        )
    lines.append("=" * 100)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 100)
    print("User-Split Generalization Experiment")
    print("Exp 8: Full + Momentum  |  Dataset: discrete_bert_v2_IAR.json")
    print(f"Split seeds: {SPLIT_SEEDS}  |  Test ratio: {TEST_RATIO}")
    print(f"batch_size={BATCH_SIZE}, epochs={EPOCHS}, "
          f"sequence_size={SEQUENCE_SIZE}, stride={STRIDE_SIZE}")
    print("=" * 100)

    # ------------------------------------------------------------------
    # 1. Load and process ALL users once
    # ------------------------------------------------------------------
    all_user_datasets = load_all_users(DATA_FILE)
    n_users = len(all_user_datasets)
    print(f"\nTotal users loaded: {n_users}")

    # ------------------------------------------------------------------
    # 2. Run experiment for each split seed
    # ------------------------------------------------------------------
    all_results = []

    for seed in SPLIT_SEEDS:
        print(f"\n{'#' * 100}")
        print(f"# Split seed: {seed}")
        print(f"{'#' * 100}")

        train_indices, test_indices = split_users(n_users, seed)
        n_train = len(train_indices)
        n_test = len(test_indices)
        print(f"  Train users: {n_train}  |  Test users: {n_test}")
        print(f"  Train indices: {train_indices}")
        print(f"  Test  indices: {test_indices}")

        # Train
        print(f"\n  --- Training (seed={seed}) ---")
        model, used_accelerator = train_model(
            all_user_datasets, train_indices, seed
        )

        # Evaluate on test users
        print(f"\n  --- Evaluating on {n_test} test users ---")
        metrics = evaluate_on_test_users(
            model, all_user_datasets, test_indices, used_accelerator
        )

        print(f"\n  [Seed {seed}] Results:")
        print(f"    Accuracy:  {metrics.get('accuracy')}%")
        print(f"    Precision: {metrics.get('precision')}%")
        print(f"    Recall:    {metrics.get('recall')}%")
        print(f"    F1-Score:  {metrics.get('f1_score')}%")
        print(f"    Samples:   {metrics.get('total_samples')}")

        all_results.append({
            "seed": seed,
            "n_train": n_train,
            "n_test": n_test,
            "train_indices": train_indices,
            "test_indices": test_indices,
            "metrics": metrics,
        })

    # ------------------------------------------------------------------
    # 3. Aggregate and report
    # ------------------------------------------------------------------
    agg = aggregate_across_seeds(all_results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n{'=' * 100}")
    print("FINAL AGGREGATED RESULTS  (mean +/- std across 5 user splits)")
    print(f"{'=' * 100}")
    for k in ["accuracy", "precision", "recall", "f1_score"]:
        m = agg.get(f"{k}_mean")
        s = agg.get(f"{k}_std")
        if m is not None and s is not None:
            print(f"  {k:>12s}:  {m:.2f}% +/- {s:.2f}%")
        else:
            print(f"  {k:>12s}:  N/A")
    print(f"{'=' * 100}")

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)

    report_text = generate_report(all_results, agg, timestamp)
    txt_path = os.path.join(RESULTS_DIR,
                            f"user_split_generalization_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\nReport saved to: {txt_path}")

    # JSON with full details
    json_payload = {
        "experiment": "User-Split Generalization — Exp 8 Full + Momentum",
        "dataset": "discrete_bert_v2_IAR.json",
        "split_seeds": SPLIT_SEEDS,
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
        "aggregated": agg,
        "per_seed": all_results,
        "timestamp": timestamp,
    }
    json_path = os.path.join(RESULTS_DIR,
                             f"user_split_generalization_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2, ensure_ascii=False, default=str)
    print(f"JSON  saved to: {json_path}")


if __name__ == "__main__":
    main()
