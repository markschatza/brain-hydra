# brain-hydra (`brain-age` branch)

Brain Age prediction pipeline for **Kernel Flow2 Time-Domain fNIRS (TD-fNIRS)** on OpenNeuro [`ds006545`](https://openneuro.org/datasets/ds006545) (49 subjects spanning ages **15–74 years** × 2 sessions = 98 runs, strict 5-fold age-stratified unseen-subject CV with zero test leakage).

| Model (Unseen-Subject 5-Fold CV, `N = 49`) | Subject MAE (Years ↓) | Pearson `r` (↑) | `R²` (↑) | Age `≥ 45` ROC-AUC | Day 1 ↔ Day 2 `r` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge Linear (`ts_hp` Spectral + FC)** | **8.00 yrs** | **0.735** | **0.534** | 0.850 | **0.925** |
| Ridge Linear (`ts_hp` Spectral Only) | 8.06 yrs | 0.732 | 0.530 | 0.847 | 0.912 |
| Ridge Linear (`ts_filt` Hemodynamic + FC) | 8.22 yrs | 0.716 | 0.510 | **0.859** | 0.917 |
| Hybrid Ensemble (`Ridge + Brain-Hydra`) | 8.61 yrs | 0.693 | 0.477 | 0.815 | — |
| **Window Brain-Hydra (`493K`, `ts_filt`)** | 9.67 yrs | 0.531 | 0.262 | — | 0.896 |
| Window Transformer (`494K`, matched) | 9.73 yrs | 0.573 | 0.264 | — | 0.828 |
| **Ensembled Brain-Hydra (`4×5` Inner-CV)** | 9.88 yrs | 0.592 | 0.344 | 0.756 | 0.919 |
| Ensembled Transformer (`4×5` Inner-CV) | 9.94 yrs | 0.579 | 0.332 | 0.719 | 0.905 |
| Full-Run Chunked $O(T)$ Brain-Hydra (`T ≈ 1,756`) | 9.89 yrs | 0.533 | 0.246 | — | 0.885 |
| Full-Run Transformer (`T ≈ 1,756`) | 10.08 yrs | 0.489 | 0.169 | — | 0.815 |
| Dummy Mean Baseline | 12.55 yrs | -0.075 | -0.003 | 0.490 | — |

> **Key Takeaway:** Brain Age on Kernel Flow2 TD-fNIRS is **remarkably strong and reproducible** (`MAE = 8.00 yrs`, **`r = 0.735`**, **`R² = 0.534`**, Day 1 ↔ Day 2 **`r = 0.925`**). Ridge regression over un-standardized physical optical amplitude (`log RMS`), deep-to-shallow depth gradients, spectral bandpower (`0.01–1.50 Hz`), and functional connectivity beats pure temporal neural models (`MAE = 9.67–9.88 yrs`, `r = 0.592`) because per-run channel standardization (`ts / run_std`) removes absolute optical scattering and vascular pulse amplitude cues across age. Between neural architectures, **Brain-Hydra** outperforms the parameter-matched Transformer on full-run (`9.89` vs `10.08 yrs`), ensemble (`9.88` vs `9.94 yrs`, `r = 0.592` vs `0.579`), and Day 1 ↔ Day 2 reliability (`r = 0.919` vs `0.905`).

![Brain Age progression](assets/brain_age_progression.png)

---

## Predicted vs. Chronological Age & Test-Retest Reliability

Chronological age targets come from `participants.tsv` 5-year bins (`15-19` → `70-74`, midpoint `17..72` yrs, cohort mean `43.94 ± 14.61` yrs), split with strict age-stratified subject grouping ([`results/brain_age_folds.json`](results/brain_age_folds.json)). A standalone linear binary classifier (`LogisticRegression`) on `Age ≥ 45 vs. < 45` also reaches **0.833 ROC-AUC** (**79.6% accuracy**).

![Brain Age scatter](assets/brain_age_scatter.png)

---

## Hardware Fault Tolerance & Scalp Importance

Because biological Brain Age is reflected in global cerebrovascular/cortical state rather than a focal auditory region, **Ensembled Brain-Hydra** maintains stable MAE even under **60% whole-pod dropout** (`9.88 → 9.75 yrs` vs. Transformer `9.94 → 9.95 yrs`).

![Brain Age dropout and scalp map](assets/brain_age_dropout_and_scalp.png)

---

## Side-by-Side Comparison: `main` (`Story vs. Noise`) vs. `brain-age`

| Dimension | `main` (`Story` vs. `Noise` Task Decoding) | `brain-age` (Brain Age Prediction) |
| :--- | :--- | :--- |
| **Target & CV** | 1,470 trials across 49 subjects (5-fold subject CV) | 49 subjects, ages `17–72` yrs, 98 runs (5-fold age-stratified CV) |
| **Best Linear Model** | `0.7284` Fold AUC (`67.14%` Acc) | **`8.00 yrs` MAE, `r = 0.735`, `R² = 0.534`** (`Age ≥ 45 AUC = 0.850`) |
| **Best Single Neural** | **Brain-Hydra `0.7553` AUC** (vs Transformer `0.7327`) | **Window Brain-Hydra `9.67 yrs` MAE** (Full-run Hydra `9.89` vs Trans `10.08`) |
| **Best `4×5` Ensemble** | **Ensembled Transformer `0.7804` AUC** (`69.93%` Acc) vs Hydra `0.7629` | **Ensembled Brain-Hydra `9.88 yrs` MAE, `r = 0.592`** vs Trans `9.94 yrs`, `r = 0.579` |
| **Day 1 ↔ Day 2 Reliability** | `r = 0.388 / ICC = 0.379` (Hydra single) | **`r = 0.925` (Ridge)** / **`r = 0.919` (Ensembled Hydra)** |
| **Dominant Signal Cue** | Localized temporal/prefrontal hemodynamic trajectory (`ts_filt`) | Global optical amplitude (`log RMS`), depth gradient, cardiac/vascular power (`ts_hp`) |

---

## Quickstart (`brain-age`)

```bash
.venv/bin/pytest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u scripts/train_brain_age_linear.py
.venv/bin/python -u scripts/train_brain_age_neural.py
MPLBACKEND=Agg .venv/bin/python scripts/plot_brain_age.py
```
