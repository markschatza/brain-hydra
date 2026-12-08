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

*Pending full feature extraction and baseline evaluation.*
