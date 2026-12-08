# brain-hydra

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markschatza/brain-hydra/blob/main/notebooks/brain_hydra_colab.ipynb)

Bidirectional Mamba-2 (**Hydra**) neural decoding and foundation modeling for **Kernel Flow2 Time-Domain fNIRS (TD-fNIRS)** on OpenNeuro [`ds006545`](https://openneuro.org/datasets/ds006545) (49 subjects × 2 sessions, strict 5-fold subject-grouped CV).

| Model | Fold AUC (Mean ± SD) | OOF Acc | Day 1 ↔ Day 2 ICC |
| :--- | :---: | :---: | :---: |
| **Brain-Hydra (4L Mamba-2, `bf16`)** | **0.7553 ± 0.0279** | **68.78%** | 0.379 |
| Brain-Transformer (4L, matched `bf16`) | 0.7365 ± 0.0295 | 66.94% | 0.233 |
| DTOF Moments (Linear, all 6) | 0.7145 ± 0.0186 | 66.19% | **0.602** |
| MBLL `HbO+HbR` (Linear baseline) | 0.5913 ± 0.0142 | 57.48% | 0.365 |

![brain-hydra headline results](assets/hero.png)

## Overview

- **Cohort & Task:** 49 participants × 2 sessions on separate days (98 runs total, `task-audio`: alternating 20 s `Story` speech clips and 20 s `Noise` clips).
- **Native Raw Physics Input:** Full, un-averaged `3.76 Hz` time series across `35` canonical Flow2 optical modules × `3` source-detector depth bins (`<15 mm` scalp, `15–28 mm` mid-cortex, `>=28 mm` deep cortex) × `6` raw DTOF moments (`sum`, `mean`, `variance` at `690 nm` and `905 nm`).
- **Architecture (`src/brain_hydra/`):**
  - `SpatialPodEncoder`: Encodes active `(pod, depth)` slots per timestep with 3D optode coordinates, validity masks (no zero-filling dead channels), spatial self-attention across the 35 modules, and multi-query attention pooling.
  - `HydraMixer` / `HydraBlock`: Pure-PyTorch Bidirectional Mamba-2 quasiseparable matrix mixer (Hwang et al., NeurIPS 2024) + Pre-RMSNorm + SwiGLU FFN, running natively in `bfloat16` on both AMD ROCm and NVIDIA CUDA.
  - `BrainTransformerClassifier`: Parameter-aligned Pre-RMSNorm SDPA Transformer sharing the exact same `SpatialPodEncoder` and temporal attention readout for controlled ablations.

## Setup

```bash
uv venv .venv
# Install PyTorch (ROCm 7.2 example; or standard CUDA wheel)
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/rocm7.2
uv pip install --python .venv/bin/python -e .
```

Download `ds006545` from OpenNeuro's public AWS S3 mirror (defaults to `~/datasets/ds006545`, or set `BRAIN_HYDRA_DATA_DIR` / `--data-dir`) and cache the full `3.76 Hz` multi-depth pod time series:

```bash
.venv/bin/python scripts/download_ds006545.py --mode full --workers 8
.venv/bin/python scripts/extract_multidepth_timeseries.py
```

Run unit tests and the `bfloat16` Hydra vs. Transformer 5-fold ablation:

```bash
.venv/bin/python tests/test_hydra.py
.venv/bin/python -u scripts/train_ablation.py
```

---

## Results (`ds006545`, 5-Fold Unseen-Subject CV)

All models are evaluated on the exact same 5-fold subject-grouped split ([`results/subject_folds.json`](results/subject_folds.json), both sessions of every test subject held out, zero leakage).

### 1. `Story` vs. `Noise` Decoding (`ts_filt`, full `3.76 Hz`, `[-4s, +24s]`)

| Model | Precision | Params | Fold AUC (Mean ± SD) | Calibrated OOF AUC | OOF Acc | Day 1 ↔ Day 2 `r` / `ICC(2,1)` | 5-Fold Train Time (RX 7900 GRE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Brain-Hydra** | `bf16` | 1.13M | **0.7553 ± 0.0279** | **0.7512** | **68.78%** | **0.388 / 0.379** | 414.0 s (`1.38 s/ep`) |
| Transformer (Param-Matched, `mlp_ratio=4.145`) | `bf16` | 1.13M | 0.7327 ± 0.0367 | 0.7257 | 67.89% | 0.190 / 0.181 | 254.3 s (`0.85 s/ep`) |
| Transformer (`mlp_ratio=2.0`) | `bf16` | 712K | 0.7365 ± 0.0295 | 0.7303 | 66.94% | 0.240 / 0.233 | **249.1 s (`0.83 s/ep`)** |
| Full-Trajectory Linear (`24×1s`) | `fp64` | 15.1K | 0.7284 ± 0.0349 | 0.7221 | 67.14% | 0.471 / 0.469 | — |

### 2. Whole-Pod Dropout Stress Test (`0% → 60%` modules killed at test time)

| Dead Pods | Brain-Hydra (`1.13M`) AUC / Acc | Transformer (`1.13M`) AUC / Acc | Transformer (`712K`) AUC / Acc |
| :---: | :---: | :---: | :---: |
| `0%` | **0.7512** / **68.78%** | 0.7257 / 67.89% | 0.7303 / 66.94% |
| `20%` | **0.7334** / **67.39%** | 0.7126 / 66.49% | 0.7155 / 65.37% |
| `40%` | **0.7085** / **65.18%** | 0.6916 / 64.24% | 0.6985 / 64.48% |
| `60%` | **0.6743** / **62.49%** | 0.6610 / 61.82% | 0.6686 / 61.90% |

### 3. Input Filtering Check (`float32` Brain-Hydra)

| Signal Variant | Fold AUC (Mean ± SD) | OOF Acc | Day 1 ↔ Day 2 `r` / `ICC(2,1)` |
| :--- | :---: | :---: | :---: |
| `ts_filt` (`0.01–0.20 Hz` hemodynamic band) | **0.7320 ± 0.0319** | **66.39%** | **0.565 / 0.555** |
| `ts_hp` (`>0.01 Hz` un-smoothed full spectrum) | 0.7240 ± 0.0245 | 65.78% | 0.335 / 0.335 |

### 4. Speed & VRAM Scaling Microbenchmark (RX 7900 GRE, `bf16`, 4 temporal layers, `d_model=128`)

| Batch × Seq Len | Hydra (Pure-PyTorch Dense) | Transformer (Fused SDPA) |
| :---: | :---: | :---: |
| `B=32, T=106` | `21.31 ms` / `592.3 MB` | **`3.93 ms` / `158.0 MB`** |
| `B=16, T=256` | `30.78 ms` / `1198.1 MB` | **`4.24 ms` / `176.7 MB`** |
| `B=8, T=512` | `57.30 ms` / `2064.6 MB` | **`4.81 ms` / `178.2 MB`** |
| `B=4, T=1024` | `108.46 ms` / `4316.8 MB` | **`5.79 ms` / `178.2 MB`** |

*(Note: Our pure-PyTorch `HydraMixer` currently materializes the $T \times T$ quasiseparable matrix, which is fast enough for `T = 106` clips but scales $O(T^2)$ in memory; switching to chunked SSD / Triton kernels will restore $O(T)$ scaling for full-run `T = 1,720+` training.)*
