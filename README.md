# brain-hydra

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markschatza/brain-hydra/blob/main/notebooks/brain_hydra_colab.ipynb)

Bidirectional Mamba-2 (**Hydra**) with exact **Chunked $O(T)$ State-Space Duality (SSD)** for **Kernel Flow2 Time-Domain fNIRS (TD-fNIRS)** neural decoding on OpenNeuro [`ds006545`](https://openneuro.org/datasets/ds006545) (49 subjects × 2 sessions = 98 runs, strict 5-fold unseen-subject CV with zero test leakage).

| Model (`Story` vs. `Noise`, `[-4s, +24s]` @ `3.76 Hz`) | Params | Fold AUC (Mean ± SD) | Calibrated OOF AUC | OOF Acc |
| :--- | :---: | :---: | :---: | :---: |
| **Ensembled Param-Matched Transformer (`4×5` Inner-CV, `bf16`)** | 1.13M | **0.7804 ± 0.0458** | **0.7743** | **69.93%** |
| **Ensembled Brain-Hydra (`4×5` Inner-CV, `bf16`)** | 1.13M | 0.7629 ± 0.0383 | 0.7583 | 69.18% |
| **Single-Model Brain-Hydra (`bf16`)** | 1.13M | 0.7553 ± 0.0279 | 0.7512 | 68.78% |
| Compact Transformer (`mlp_ratio=2.0`, `bf16`) | 712K | 0.7365 ± 0.0295 | 0.7303 | 66.94% |
| Param-Matched Transformer (`mlp_ratio=4.145`, `bf16`) | 1.13M | 0.7327 ± 0.0367 | 0.7257 | 67.89% |
| Full-Trajectory Linear (`24×1s`, `fp64`) | 15.1K | 0.7284 ± 0.0349 | 0.7221 | 67.14% |

> **Key Takeaway:** On single models, **Brain-Hydra** outperforms a parameter-matched SDPA Transformer by **+0.0226 Fold AUC** (`0.7553` vs `0.7327`) with tighter cross-fold variance and higher Day 1 ↔ Day 2 reliability (`ICC = 0.379` vs `0.181`). Training a 4-fold inner-subject CV ensemble over all 39 training subjects per outer fold lifts **Brain-Hydra** to **0.7629** and reduces the Transformer's higher single-model variance to reach **0.7804 Fold AUC** (**69.93%** OOF accuracy).

![Benchmark progression](assets/benchmark_progression.png)

---

## Overview & Native Raw Physics Input

- **Cohort & Task:** 49 participants × 2 sessions on separate days (`task-audio`: alternating 20 s `Story` speech clips and 20 s `Noise` clips separated by ~10 s `Silence`).
- **Native TD-fNIRS Input:** Full, un-averaged `3.76 Hz` time series across `35` canonical Flow2 optical modules × `3` source–detector depth bins (`<15 mm` scalp, `15–28 mm` mid-cortex, `>=28 mm` deep cortex) × `6` raw DTOF moments (`sum`, `mean`, `variance` at `690 nm` and `905 nm`) — `630` channels per frame, standardized strictly per-run (zero cross-subject leakage).
- **Architecture (`src/brain_hydra/`):**
  - `SpatialPodEncoder`: Encodes active `(pod, depth)` slots per frame with 3D optode coordinates, validity masks (no zero-filling dead channels), SDPA spatial self-attention across the 35 modules, and multi-query attention pooling.
  - `HydraMixer` / `HydraBlock`: Pure-PyTorch Bidirectional Mamba-2 quasiseparable matrix mixer ([Hwang et al., NeurIPS 2024](https://arxiv.org/abs/2407.04620)) with **exact Chunked $O(T)$ SSD** (`chunk_size=64`), Pre-RMSNorm, and SwiGLU FFN running natively in `bfloat16` on both AMD ROCm and NVIDIA CUDA.
  - `BrainTransformerClassifier`: Parameter-matched Pre-RMSNorm SDPA Transformer sharing the identical `SpatialPodEncoder` and temporal attention readout.

---

## Chunked $O(T)$ SSD Scaling (`T = 106 → 2,048`)

`HydraMixer` uses exact intra-chunk + inter-chunk State-Space Duality (`chunk_size = 64`), verified numerically equivalent to the $O(T^2)$ dense matrix mixer (`atol < 1e-4` in `tests/test_hydra.py`). On an **AMD Radeon RX 7900 GRE (`bf16`, 4 temporal layers, `d_model=128`)**:

| Batch × Seq Len | Chunked SSD Hydra $O(T)$ | Dense Hydra $O(T^2)$ | Fused SDPA Transformer |
| :---: | :---: | :---: | :---: |
| `B=32, T=106` | `22.04 ms` / `530.6 MB` | `18.91 ms` / `517.7 MB` | **`4.62 ms` / `191.7 MB`** |
| `B=16, T=256` | `20.39 ms` / `548.5 MB` | `33.04 ms` / `1013.4 MB` | **`4.93 ms` / `216.4 MB`** |
| `B=8, T=512` | `20.17 ms` / `548.7 MB` | `52.98 ms` / `1718.4 MB` | **`5.52 ms` / `216.6 MB`** |
| `B=4, T=1024` | `20.55 ms` / `549.1 MB` | `98.66 ms` / `4779.5 MB` | **`6.46 ms` / `217.6 MB`** |
| `B=2, T=2048` | **`21.54 ms` / `550.5 MB`** | `172.65 ms` / `7224.5 MB` | **`8.40 ms` / `221.8 MB`** |

At `T = 2,048` (~9 minutes at `3.76 Hz`), Chunked SSD Hydra is **8.0× faster** and uses **13.1× less VRAM** than Dense Hydra while keeping constant ~550 MB memory.

![Chunked O(T) scaling benchmark](assets/scaling_benchmark.png)

---

## Hardware Fault Tolerance & Cortical Interpretability

### Whole-Pod Dropout Stress Test (`0% → 60%` modules masked at test time)

| Dead Pods | Ensembled Transformer (`4×5`) AUC | Ensembled Brain-Hydra (`4×5`) AUC | Single Brain-Hydra AUC | Single Transformer AUC |
| :---: | :---: | :---: | :---: | :---: |
| `0%` | **0.7743** | 0.7583 | 0.7512 | 0.7257 |
| `20%` | **0.7675** | 0.7509 | 0.7334 | 0.7126 |
| `40%` | **0.7575** | 0.7372 | 0.7085 | 0.6916 |
| `60%` | **0.7173** | 0.7015 | 0.6743 | 0.6610 |

![Whole-pod dropout curve](assets/pod_dropout_curve.png)

### Learned Temporal Attention & 2D Scalp Pod Importance

Brain-Hydra's temporal attention suppresses the pre-stimulus `[-4 s, 0 s]` baseline and ramps smoothly through the `0–20 s` auditory stimulation and post-stimulus hemodynamic plateau. Leave-one-pod-out ablation on the 35 canonical Flow2 modules highlights bilateral temporal/auditory and prefrontal modules (`M025`, `M003`, `M024`, `M014`, `M027`, `M004`) as highest-leverage.

![Temporal attention and 2D scalp pod importance](assets/temporal_and_scalp_map.png)

---

## Ablations & Methodological Audit

- **Model Size, Augmentations & Auxiliary Supervision (`scripts/train_story_noise_sweep.py`, `bs=64`):** `hydra_med` (`493K`, `0.7111`) > `hydra_base` (`1.13M`, `0.7101`) > `hydra_small` (`282K`, `0.6878`). Adding cross-subject Mixup + amplitude jitter (`0.6839`) or frame-level 3-class `Silence/Noise/Story` supervision (`0.7062`) did not beat standard pod-dropout + temporal jitter + Gaussian noise on `bs=32` (`0.7553` single / `0.7629` ensemble).
- **Self-Supervised Pretraining (`scripts/train_ssl_hydra.py`):** Naive MAE collapsed onto global Mayer waves (`0.5975` Fold AUC). Switching to a cortical-residual reconstruction target fixed collapse (`0.7082 ± 0.0347` Fold AUC, `0.381` ICC), but on 31 training subjects per fold, pure supervised training remained stronger (`0.7553`).
- **Full-Run Schedule-Leakage Audit (`scripts/train_fullrun.py`):** Feeding entire ~7.5-minute continuous runs (`T ≈ 1,756`) produced `0.9905` Fold AUC (Epoch 1 `val_auc = 1.0000`) for `fullrun_transformer` and `0.8561` for `fullrun_hydra`. Inspecting all 98 runs showed `ds006545` uses a fixed alternating `['Story', 'Noise', 'Story', 'Noise', ...]` schedule at `[~10 s, ~40 s, ~70 s, ...]`, allowing full-run models with positional encodings or boundary cues to memorize wall-clock stimulus order instead of neural activity. We therefore **exclude** full-run task numbers from our `Story vs. Noise` leaderboard and use strictly baseline-subtracted `[-4 s, +24 s]` clip decoding.

---

## Quickstart & Reproducibility

```bash
uv venv .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/rocm7.2
uv pip install --python .venv/bin/python -e .

# Download OpenNeuro ds006545 & build 3.76 Hz multi-depth cache
.venv/bin/python scripts/download_ds006545.py --mode full --workers 8
.venv/bin/python scripts/extract_multidepth_timeseries.py

# Unit tests & benchmarks
.venv/bin/pytest -v
.venv/bin/python scripts/benchmark_scaling.py
.venv/bin/python -u scripts/train_ablation.py
.venv/bin/python -u scripts/train_final_ensemble.py
MPLBACKEND=Agg .venv/bin/python scripts/plot_results.py
```
