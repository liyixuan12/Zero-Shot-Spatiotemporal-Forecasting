# Zero-Shot Spatiotemporal Forecasting via Transformers

> Master's thesis repository for Transformer-based forecasting of user presence and mobility patterns from sparse, privacy-preserving mobility traces.

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Lightning" src="https://img.shields.io/badge/PyTorch%20Lightning-2.4-792EE5?logo=lightning&logoColor=white">
  <img alt="Thesis" src="https://img.shields.io/badge/Thesis-Completed-success">
  <img alt="Paper" src="https://img.shields.io/badge/Paper-Accepted%2C%20camera--ready%20pending-yellow">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-blue">
</p>

---

## Overview

This repository contains the code, experiments, pretrained checkpoint, and thesis materials for:

> **Zero-Shot Spatiotemporal Forecasting via Transformers**

The project studies whether Transformer architectures can forecast future user presence and mobility behavior from sparse multi-user traces, with a focus on transfer to unseen users. The models combine spatiotemporal trajectory features, calendar covariates, engineered mobility signals, and positional encodings to predict future presence over both short and multi-day horizons.

This work also supports the accepted research paper:

> **Deep Spatiotemporal Forecasting from Privacy-Preserving Mobility Traces**  
> Philipp Froehlich, Amine Chouchane, Qi Li, Sarra Ben Hamdene, Deniz Dagtekin, Benjamin Dauth, and Heinz Koeppl  
> **Status:** accepted; camera-ready version pending.

Publication metadata and the final citation will be added once the camera-ready version is available.

---

## 中文简介

本仓库是我的硕士毕业论文项目，研究方向是**基于 Transformer 的时空序列预测**。简单来说，本项目希望根据用户历史移动轨迹、时间上下文和位置相关特征，预测用户未来是否会出现在某个地点，并进一步评估模型能否泛化到训练阶段从未见过的新用户。

项目主要包含以下工作：

- 设计并实现了用于移动轨迹预测的 Transformer 模型，结合 Time2Vec、GPS、到家距离、节假日、星期、时间槽和移动趋势等特征。
- 完成短期预测和多日预测两类任务，预测范围覆盖 **15 分钟到 3 天**。
- 通过消融实验分析不同特征对模型效果的贡献，验证空间特征和时间上下文的重要性。
- 对比 Decision Tree / Random Forest 等传统机器学习基线，证明 Transformer 在跨用户泛化场景下有更明显优势。
- 相关研究成果论文 **Deep Spatiotemporal Forecasting from Privacy-Preserving Mobility Traces** 已接收，目前等待终稿。

对非技术读者可以理解为：这是一个面向**隐私保护移动数据的用户行为预测系统**，核心能力是从稀疏轨迹中学习人的出行规律，并在新用户、长时间跨度和数据不完整的情况下保持可用预测效果。

---

## Highlights

- Transformer-based forecasting for sparse, privacy-preserving mobility traces.
- Evaluation across short-horizon, multi-day, temporal-split, and unseen-user settings.
- Feature ablations covering GPS coordinates, distance-to-home, calendar context, Time2Vec, and momentum.
- Cross-user generalization experiments showing usable performance on users not seen during training.
- Reproducible PyTorch Lightning pipeline with deterministic seeds and saved experiment outputs.

---

## Key Results

| Setting | Main Result |
|---|---:|
| Short-horizon presence prediction, 15 min | **F1 = 96.51%** |
| Short-horizon presence prediction, 60 min | **F1 = 91.49%** |
| Multi-day temporal split, H=1 day | **F1 = 83.19%** |
| Multi-day temporal split, H=3 days | **F1 = 79.31%** |
| Cross-user generalization, 5 user splits | **F1 = 77.44 ± 3.41%** |

The Transformer model consistently outperforms decision-tree baselines, with the largest gains observed in the harder user-split setting.

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── docs/
│   ├── Paper.pdf             # Master's thesis
│   └── Defence_Qi_Li.pdf     # Defense slides
│
└── code/
    ├── README.md             # Setup and reproduction guide
    ├── requirements.txt
    ├── Example_Regressive_Transformer_v2.py
    ├── presence_prediction.py
    │
    ├── models/               # Transformer models and Time2Vec modules
    ├── data/                 # Data loading and feature engineering
    ├── helpers/              # Logging and profiling helpers
    ├── experiments/          # Chunk-size and inference utilities
    │
    ├── ablation/             # Original ablation experiments
    ├── ablation_new/         # Main ablation and baseline experiments
    │   ├── results/          # JSON/TXT experiment outputs
    │   └── figures/          # Generated paper/thesis figures
    │
    └── single_point_prediction/
        └── results/transformer_w8_f4_20260125_200808/
            └── best_model.ckpt
```

---

## Quickstart

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>/code

conda create -n deepSpatiotemp python=3.10 -y
conda activate deepSpatiotemp
pip install -r requirements.txt

# Place the required JSON datasets under:
# code/data/local_data/storage/

python Example_Regressive_Transformer_v2.py
```

For full setup, dataset preparation, and experiment reproduction instructions, see [`code/README.md`](code/README.md).

---

## Method

The main model is `Transformer_V2_regressive`, implemented as a PyTorch Lightning module. It supports autoregressive and teacher-forcing training, step-wise attention masking, optional Time2Vec positional encoding, class-imbalance handling, and configurable feature groups for ablation experiments.

Each sample is represented as spatiotemporal sequences with two input streams:

| Stream | Features | Role |
|---|---|---|
| `x_traj` | longitude, latitude, distance-to-home, minute-of-day, momentum | trajectory and mobility state |
| `x_additional` | holiday indicator, weekday, normalized timeslot | future-known calendar covariates |

---

## Main Experiments

### Transformer vs. Decision-Tree Baseline

| Setting | Transformer F1 | Decision Tree F1 | Delta |
|---|---:|---:|---:|
| Temporal split, H=1 day | **83.19%** | 77.93% | **+5.26** |
| Temporal split, H=3 days | **79.31%** | 76.73% | **+2.58** |
| User split, H=1 day | **78.43%** | 70.46% | **+7.97** |
| User split, H=3 days | **74.24%** | 66.84% | **+7.40** |

### Cross-User Generalization

| Metric | Mean ± Std |
|---|---:|
| Accuracy | 75.78 ± 4.13% |
| Precision | 72.01 ± 4.23% |
| Recall | 83.95 ± 3.87% |
| **F1** | **77.44 ± 3.41%** |

### Short-Horizon Single-Point Prediction

| Horizon | Accuracy | F1 | Precision | Recall |
|---:|---:|---:|---:|---:|
| 15 min | **97.02%** | **96.51%** | 96.34% | 96.69% |
| 30 min | 95.28% | 94.51% | 93.73% | 95.31% |
| 45 min | 93.93% | 92.96% | 91.91% | 94.04% |
| 60 min | 92.64% | 91.49% | 90.17% | 92.86% |

---

## Documents

- [Master's Thesis](docs/Paper.pdf)
- [Defense Slides](docs/Defence_Qi_Li.pdf)
- [Defense Q&A](code/ablation_new/thesis_defense_QA.md)
- [Full Ablation Comparison Table](code/ablation_new/results/comparison_table.md)

---

## Data Availability

The mobility datasets are not included in this repository because they contain personal location traces and exceed GitHub's single-file size limit.

To reproduce the experiments, place the required preprocessed JSON files under:

```text
code/data/local_data/storage/
```

See [`code/data/local_data/storage/README.md`](code/data/local_data/storage/README.md) for the expected schema.

---

## Citation

Please cite the thesis as:

```bibtex
@mastersthesis{li2026zeroshotspatiotemporal,
  author = {Qi Li},
  title  = {Zero-Shot Spatiotemporal Forecasting via Transformers},
  school = {Technische Universit{\"a}t Darmstadt},
  year   = {2026}
}
```

The related paper citation will be added after the camera-ready version is finalized:

```bibtex
@inproceedings{froehlich2026deepspatiotemporal,
  author = {Froehlich, Philipp and Chouchane, Amine and Li, Qi and Ben Hamdene, Sarra and Dagtekin, Deniz and Dauth, Benjamin and Koeppl, Heinz},
  title  = {Deep Spatiotemporal Forecasting from Privacy-Preserving Mobility Traces},
  note   = {Accepted, camera-ready version pending},
  year   = {2026}
}
```
