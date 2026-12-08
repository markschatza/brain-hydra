# brain-hydra

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markschatza/brain-hydra/blob/main/notebooks/brain_hydra_colab.ipynb)

PyTorch speech vs noise classifier for Kernel Flow2 TD-fNIRS.

![Story vs Noise benchmark](assets/benchmark_progression.png)

| Model (5 fold held out subjects) | Single Model AUC (Acc) | 4x5 Ensemble AUC (Acc) |
| :--- | :---: | :---: |
| Brain-Hydra (1.13M, Mamba-2) | **0.755 ± 0.028** (68.8%) | 0.763 ± 0.038 (69.2%) |
| Brain-Transformer (1.13M, matched) | 0.733 ± 0.037 (67.9%) | **0.780 ± 0.046** (69.9%) |
| Linear DTOF baseline (15K) | 0.728 ± 0.035 (67.1%) | - |

- **Single model:** Brain-Hydra beats the parameter matched Transformer (+0.023 AUC) with 2.1x higher Day 1 to Day 2 consistency (`0.379` vs `0.181` ICC).
- **4x5 ensemble:** Ensembling lifts Brain-Hydra to `0.763` AUC and lifts the Transformer to `0.780` AUC by averaging out single run variance.
- **Input:** Uses raw DTOF moments across 3 depth bins, processed in 64 frame chunks so memory scales linearly (O(T)) with recording length.

---

## Architecture & Data

- **Dataset:** OpenNeuro `ds006545` (49 subjects, 2 sessions each). Classifies 20 s speech vs noise clips across 5 fold held out subjects.
- **Input ([dataset.py](src/brain_hydra/dataset.py)):** Bandpass filtered `3.76 Hz` TD-fNIRS time series. Source-detector pairs are spatially averaged into 35 Flow2 modules across 3 depth bins and 6 raw DTOF moments (`sum`, `mean`, `variance` at 690 nm and 905 nm), standardized per run.
- **Spatial encoder ([model.py](src/brain_hydra/model.py)):** Embeds each module with its 3D coordinates, masks out dropped channels instead of zero filling, and runs spatial attention across active modules at every frame.
- **Temporal model ([hydra.py](src/brain_hydra/hydra.py), [test_hydra.py](tests/test_hydra.py)):** Pure PyTorch bidirectional Mamba-2 ([Hwang et al., NeurIPS 2024](https://arxiv.org/abs/2407.09941)) compared against a parameter matched Transformer using the exact same spatial encoder and readout.

---

## Quickstart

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
