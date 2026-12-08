# brain-hydra

Bidirectional Mamba-2 (**Hydra**) neural decoding and self-supervised foundation modeling for **Kernel Flow2 Time-Domain fNIRS (TD-fNIRS)** on OpenNeuro [`ds006545`](https://openneuro.org/datasets/ds006545) (`Reliability-Dubois2024`).

## Dataset

- **Cohort:** 49 participants × 2 sessions on separate days (98 runs total, `task-audio`).
- **Signals:** Raw DTOF statistical moments (`sum`, `mean`, `variance` at 690 nm and 905 nm) across 35 canonical Flow2 optical modules (`M000`–`M033`, `M038`) sampled at ~3.76 Hz.
- **Task (`*_events.tsv`):** Passive auditory paradigm alternating 20 s `Story` (speech) and 20 s `Noise` blocks separated by ~10 s `Silence` blocks.

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
# Or install directly:
uv pip install --python .venv/bin/python numpy scipy pandas scikit-learn h5py tqdm
```

Download `ds006545` directly from OpenNeuro's public AWS S3 mirror (defaults to `~/datasets/ds006545`, or set `BRAIN_HYDRA_DATA_DIR` / `--data-dir`):

```bash
.venv/bin/python scripts/download_ds006545.py --mode full --workers 8
```

## Model 1: Leak-Free Logistic Regression Baseline

Extract pod-level HRF-lagged block features (both MBLL-derived `HbO`/`HbR` and raw DTOF moments) and evaluate 5-fold Subject-Grouped CV (`Story` vs. `Noise` and 3-class `Story / Noise / Silence`):

```bash
.venv/bin/python scripts/extract_features.py
.venv/bin/python scripts/train_logreg_baseline.py
```

## Results

### Model 1: Leak-Free 5-Fold Subject-Grouped Logistic Regression (`ds006545`, 49 subjects × 2 sessions)

**Binary `Story` vs. `Noise` (1,470 blocks: 784 `Story`, 686 `Noise`)**

| Feature Set | OOF ROC-AUC | Fold AUC (Mean ± SD) | OOF Accuracy | Day 1 ↔ Day 2 `r` / `ICC(2,1)` |
| :--- | :---: | :---: | :---: | :---: |
| **DTOF Moments (all 6)** | **0.7152** | **0.7145 ± 0.0186** | **66.19%** | **0.599 / 0.602** |
| DTOF Moments (all 6 + short-reg) | 0.7100 | 0.7147 ± 0.0076 | 65.65% | 0.379 / 0.380 |
| Moment: `variance`-only (690+905) | 0.7091 | 0.7116 ± 0.0232 | 65.92% | 0.513 / 0.512 |
| Moment: `mean`-only (690+905) | 0.6659 | 0.6675 ± 0.0195 | 63.88% | 0.564 / 0.541 |
| Moment: `sum`-only (690+905) | 0.5932 | 0.5943 ± 0.0140 | 57.82% | 0.345 / 0.337 |
| `HbO+HbR` (MBLL from `sum`) | 0.5903 | 0.5913 ± 0.0142 | 57.48% | 0.368 / 0.365 |
| `HbO+HbR` (MBLL + short-reg) | 0.5535 | 0.5619 ± 0.0314 | 54.08% | -0.151 / -0.152 |

**3-Class `Story` / `Noise` / `Silence` (2,940 blocks)**

| Feature Set | OOF Accuracy | Fold Acc (Mean ± SD) | OOF Macro-F1 |
| :--- | :---: | :---: | :---: |
| **DTOF Moments (all 6 + short-reg)** | **53.10%** | **53.17% ± 2.62%** | **0.4611** |
| DTOF Moments (all 6) | 52.96% | 53.08% ± 3.41% | 0.4531 |
| `HbO+HbR` (MBLL) | 49.52% | 49.51% ± 1.09% | 0.3514 |

Key takeaway: deeper late-photon DTOF moments (`sum` 0.5932 → `mean` 0.6659 → `variance` 0.7091 → all 6 `0.7152` ROC-AUC) dramatically outperform standard `sum`-derived `HbO+HbR` (`0.5903`) and raise cross-session Day 1 ↔ Day 2 reliability from `ICC = 0.365` to `0.602`.
