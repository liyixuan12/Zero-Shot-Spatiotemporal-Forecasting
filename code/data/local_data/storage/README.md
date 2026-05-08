# Dataset Storage

This folder is the **expected location for the pre-processed mobility datasets** consumed by the training and evaluation pipeline. The data files themselves are **not** distributed in this repository for two reasons:

1. **Privacy** — they contain personal location traces collected only from users who explicitly consented to data submission for the thesis.
2. **Size** — each file exceeds GitHub's 100 MB single-file limit (~100 MB each, ~300 MB total).

---

## Expected files

Place the following JSON files into this folder before running any experiment:

| Filename | Size | Used by |
|---|---:|---|
| `discrete_bert_v2_IAR.json` | ~108 MB | main horizon experiments, ablation_new (Exp 0–9) |
| `65_3_filtered.json` | ~100 MB | second dataset for the dual-dataset ablation comparison |
| `imputed_54users_filtered.json` | ~98 MB | cross-user generalization (5-seed user split) |

---

## Loading mechanism

`code/data/json_file_procurer.py` resolves the filename to this directory (or treats it as an absolute path if not found here):

```python
file_path = f"presence_prediction/data/local_data/storage/{filename}"
if not os.path.exists(file_path):
    file_path = filename  # fallback to absolute path
```

So you can either:

- **Place the files here**, or
- Pass an **absolute path** as `data_storage_filename=` when constructing `presence_prediction(...)`.

---

## Schema (high level)

Each JSON is a list of per-user records. After processing by
`data/internal/data_processing.py` and `data/internal/global_ts_dataset.py`, every
training sample becomes two tensors aligned on a 26-slot/day grid spanning 16 days:

| Tensor | Shape | Stream | Features (max) |
|---|---|---|---|
| `x_traj`       | `(B, 16, 26, F_traj)` | future-unknown | longitude, latitude, distance-to-home, minute-of-day, momentum |
| `x_additional` | `(B, 16, 26, 10)`     | future-known   | is-holiday (2-d one-hot), weekday (7-d one-hot), normalized timeslot |

Normalization constants used at load time (see `data/internal/data_processing.py`):

| Feature | Divisor |
|---|---|
| `long`, `lat`, `distance_2_home` | 25,000.0 |
| `minute` (relative to 08:00) | 765.0 |
| `momentum` | none |

---

## Requesting access

If you are an academic reviewer who needs access for reproducing the experiments, please open an issue on the repository describing your affiliation and intended use.
