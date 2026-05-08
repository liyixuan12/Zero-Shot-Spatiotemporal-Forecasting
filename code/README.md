# Code — Setup & Usage

This directory contains all code, experiments, and pretrained checkpoints for the thesis.
For a project overview and headline results, see the [top-level README](../README.md).

---

## 1. Environment

We recommend Python 3.10.

### Using Conda (recommended)

```bash
conda create -n deepSpatiotemp python=3.10 -y
conda activate deepSpatiotemp
pip install -r requirements.txt
```

### Using venv

```bash
python3.10 -m venv deepSpatiotemp
source deepSpatiotemp/bin/activate
pip install -r requirements.txt
```

### Dependencies

| Package | Version |
|---|---|
| torch | 2.4.0 |
| pytorch-lightning | 2.4.0 |
| numpy | 2.2.3 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.10.1 |
| holidays | 0.68 |
| requests | 2.32.3 |

A CUDA-capable GPU is recommended for training (CPU works but will be slow).

---

## 2. Data

The pre-processed mobility datasets are **not committed** (privacy + GitHub size limits).

Place the JSON files into `data/local_data/storage/`. Three datasets are referenced in the experiments:

| Filename | Used by |
|---|---|
| `discrete_bert_v2_IAR.json` | main multi-day horizon experiments (Exp 0–9) |
| `65_3_filtered.json` | second dataset for the ablation comparison |
| `imputed_54users_filtered.json` | cross-user generalization experiments |

See [`data/local_data/storage/README.md`](data/local_data/storage/README.md) for the expected schema.

---

## 3. Running the Pipeline

### 3.1 Train the main model

```bash
python Example_Regressive_Transformer_v2.py
```

Edit the `action`, `version`, and constructor arguments inside that script to switch between training, evaluation, and dataset.
Hyperparameters are configured in `models/Transformer_V2_regressive.py` (`__init__`).

### 3.2 Run the new ablation study (10 configurations)

```bash
python ablation_new/ablation_study.py
```

You will be prompted to:

- Run **all** experiments
- Run a **single** experiment by ID (0–9)
- Run **multiple** experiments by comma-separated IDs

Results are saved as JSON + TXT under `ablation_new/results/` with a timestamp.

See [`ablation_new/README.md`](ablation_new/README.md) for the full experiment matrix and feature mapping.

### 3.3 Reproduce the headline experiments

| Experiment | Script | Output (under `ablation_new/results/`) |
|---|---|---|
| Horizon comparison (H=1 vs H=3, Exp 8) | `python ablation_new/run_exp8_horizon.py` | `exp8_horizon_comparison_*.{json,txt}` |
| Horizon comparison, user-split (Exp 8) | `python ablation_new/run_exp8_horizon_usersplit.py` | `exp8_horizon_usersplit_*.{json,txt}` |
| Decision-Tree baseline (temporal split) | `python ablation_new/run_dt_baseline_horizon.py` | `dt_baseline_horizon_*.{json,txt}` |
| Decision-Tree baseline (user-split) | `python ablation_new/run_dt_baseline_horizon_usersplit.py` | `dt_baseline_horizon_usersplit_*.{json,txt}` |
| Random-Forest baselines | `python ablation_new/run_rf_baseline_horizon{,_usersplit}.py` | `rf_baseline_horizon_*.{json,txt}` |
| Transformer vs DT comparison | `python ablation_new/generate_dt_vs_transformer_comparison.py` | `dt_vs_transformer_comparison_*.{json,txt}` |
| Significance test (Exp 3 vs Exp 8) | `python ablation_new/significance_exp3_vs_exp8.py` | console output |
| Cross-user generalization (5-seed) | `python ablation_new/user_split_generalization.py` | `user_split_generalization_*.{json,txt}` |

### 3.4 Short-horizon (15–60 min) Transformer

```bash
cd single_point_prediction
python transformer_multistep_train.py
```

A pretrained checkpoint (47 epochs, 419k samples) is provided at:

```
single_point_prediction/results/transformer_w8_f4_20260125_200808/
├── best_model.ckpt    ← use this for inference
├── last.ckpt
├── config.json
├── analysis_report.md
└── logs/version_0/{hparams.yaml, metrics.csv}
```

### 3.5 Original ablation (Time2Vec study)

```bash
python ablation/ablation_study.py
```

See [`ablation/README.md`](ablation/README.md) for details on the 8 progressive feature configurations.

---

## 4. Directory Layout

```
code/
├── Example_Regressive_Transformer_v2.py   ← entry script (train / evaluate)
├── presence_prediction.py                 ← orchestrator (data + model + Lightning)
├── requirements.txt
│
├── models/
│   ├── Transformer_V2_regressive.py       ← main model
│   ├── Transformer_V2_chunksize_variant.py
│   ├── transformer_multistep.py
│   ├── ablation_transformer_wrapper.py    ← wrapper exposing config via env vars
│   └── internal/                          ← Time2Vec, polar embedding, model utils
│
├── data/
│   ├── json_file_procurer.py              ← loads pre-stored JSON
│   ├── dynamic_multiuser.py               ← multi-user data procurer
│   ├── dynamic_singleuser.py
│   ├── ablation_data_procurer.py          ← old ablation feature filter
│   ├── ablation_new_data_procurer.py      ← new ablation entry
│   ├── template.py                        ← DataProcurer base
│   ├── internal/                          ← processing & dataset (PyTorch)
│   └── local_data/storage/                ← put dataset JSON files here
│
├── helpers/
│   ├── my_logging.py
│   └── profiling/
│
├── evaluations/                           ← (gitignored) eval output dir
├── experiments/
│   ├── chunk_inference_utils.py
│   └── chunk_size_comparison.py
│
├── ablation/                              ← original 8-config ablation study
│   ├── ablation_study.py
│   ├── ablation_data_procurer.py
│   ├── ablation_model_wrapper.py
│   ├── README.md, CHANGES_2026.md, ...
│   ├── test_features.py, verify_modifications.py
│   └── test_config4_main_model.py
│
├── ablation_new/                          ← new ablation aligned with main model
│   ├── ablation_study.py, ablation_study_new.py
│   ├── ablation_data_procurer.py
│   ├── run_exp{3,8}_horizon{,_usersplit}.py
│   ├── run_{dt,rf}_baseline_horizon{,_usersplit}.py
│   ├── generate_comparison_summary.py
│   ├── generate_dt_vs_transformer_comparison.py
│   ├── significance_exp3_vs_exp8.py
│   ├── user_split_generalization.py
│   ├── thesis_defense_QA.{md,html}
│   ├── figures/                           ← paper figures (PDF + PNG)
│   ├── results/                           ← all experiment results
│   └── README.md
│
├── single_point_prediction/               ← short-horizon Transformer
│   ├── transformer_multistep_train.py
│   ├── transformer_multistep_data_procurer.py
│   ├── cluster/                           ← scheduler scripts
│   ├── test_model/                        ← inference tests & figures
│   └── results/transformer_w8_f4_20260125_200808/  ← pretrained checkpoint
│
└── training_results/                      ← Lightning checkpoint output (gitignored)
```

---

## 5. Tips & Troubleshooting

- **Logging mode** — `Example_Regressive_Transformer_v2.py` uses `logging_mode="full"` which generates plots + text logs.
  On headless servers without matplotlib backends, switch to `"text"`.
- **Batch size** — adapt to your GPU memory. The reference batch size used in the thesis ablations is `32` (set via `common_params` in `ablation_new/ablation_study.py`).
- **Reproducibility** — `presence_prediction.deterministic = True` enables PyTorch's deterministic mode. Most reported results use seeds `[2, 42, 123]` (or `[42, 123, 2024, 7, 999]` for user-split generalization).
- **Debug mode for ablations** — `export ABLATION_NEW_DEBUG=True` enables verbose feature-filter output.

---

## 6. Citation

See the [top-level README](../README.md#citation) for the BibTeX entry.
