# Figure 2 — Formal Task Representation

## 内容

- **输入张量结构**：`x_traj` (B, 16, 26, F_traj)、`x_additional` (B, 16, 26, 10)
- **多用户设置**：User 1 … User U → Global dataset → DataLoader → Batch (B=32, mixed users)
- **特征分块**：Temporal / Spatial / Motion 在张量上的划分（S/T/M 颜色条与图例）

## 生成图片

```bash
# 在项目根目录执行（首次运行可能较慢，因 matplotlib 加载字体）
python ablation_new/figures/figure2_formal_task_representation.py
```

输出文件（保存在本目录）：

- `figure2_formal_task_representation.png`（用于论文/演示）
- `figure2_formal_task_representation.pdf`（矢量图）

## 依赖

- Python 3
- matplotlib
