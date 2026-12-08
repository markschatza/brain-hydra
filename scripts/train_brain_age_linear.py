#!/usr/bin/env python3
"""Brain Age Linear / Ridge baselines (strict 5-fold age-stratified subject CV, zero leakage)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from brain_hydra.age_dataset import (
    DEFAULT_PARTICIPANTS_TSV,
    extract_run_age_features,
    load_participant_ages,
    make_age_stratified_folds,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"
FOLDS_PATH = ROOT / "results" / "brain_age_folds.json"
RESULTS_PATH = ROOT / "results" / "brain_age_linear.json"


def icc_2_1(y1: np.ndarray, y2: np.ndarray) -> float:
    n = len(y1)
    k = 2
    Y = np.column_stack([y1, y2])
    mean_subj = Y.mean(axis=1, keepdims=True)
    mean_sess = Y.mean(axis=0, keepdims=True)
    grand = Y.mean()
    ss_subj = k * np.sum((mean_subj - grand) ** 2)
    ss_sess = n * np.sum((mean_sess - grand) ** 2)
    ss_tot = np.sum((Y - grand) ** 2)
    ss_err = ss_tot - ss_subj - ss_sess
    ms_subj = ss_subj / max(n - 1, 1)
    ms_sess = ss_sess / max(k - 1, 1)
    ms_err = ss_err / max((n - 1) * (k - 1), 1)
    denom = ms_subj + (k - 1) * ms_err + k * (ms_sess - ms_err) / n
    return float((ms_subj - ms_err) / denom) if denom != 0 else 0.0


def evaluate_predictions(df_runs: pd.DataFrame, oof_preds: np.ndarray, folds_arr: np.ndarray) -> dict:
    y_run = df_runs["age"].to_numpy()
    run_mae = float(mean_absolute_error(y_run, oof_preds))
    run_rmse = float(np.sqrt(mean_squared_error(y_run, oof_preds)))
    run_r = float(np.corrcoef(y_run, oof_preds)[0, 1]) if np.std(oof_preds) > 1e-8 else 0.0
    run_r2 = float(r2_score(y_run, oof_preds))

    df_eval = df_runs.copy()
    df_eval["pred"] = oof_preds
    subj_df = df_eval.groupby("participant_id", as_index=False).agg(
        age=("age", "first"),
        pred=("pred", "mean"),
        fold=("fold", "first"),
    )
    y_sub = subj_df["age"].to_numpy()
    p_sub = subj_df["pred"].to_numpy()
    sub_mae = float(mean_absolute_error(y_sub, p_sub))
    sub_rmse = float(np.sqrt(mean_squared_error(y_sub, p_sub)))
    sub_r = float(np.corrcoef(y_sub, p_sub)[0, 1]) if np.std(p_sub) > 1e-8 else 0.0
    sub_r2 = float(r2_score(y_sub, p_sub))

    y_bin = (y_sub >= 45.0).astype(int)
    bin_auc = float(roc_auc_score(y_bin, p_sub)) if np.std(p_sub) > 1e-8 else 0.5
    bin_acc = float(accuracy_score(y_bin, p_sub >= 45.0))

    fold_maes, fold_rs = [], []
    for f in range(5):
        m = subj_df["fold"].to_numpy() == f
        fold_maes.append(float(mean_absolute_error(y_sub[m], p_sub[m])))
        r_f = float(np.corrcoef(y_sub[m], p_sub[m])[0, 1]) if np.std(p_sub[m]) > 1e-8 else 0.0
        fold_rs.append(r_f)

    # Day 1 <-> Day 2 test-retest reliability
    s1 = df_eval[df_eval["session_id"] == "ses-1"].set_index("participant_id")["pred"]
    s2 = df_eval[df_eval["session_id"] == "ses-2"].set_index("participant_id")["pred"]
    common = s1.index.intersection(s2.index)
    v1, v2 = s1.loc[common].to_numpy(), s2.loc[common].to_numpy()
    ses_r = float(np.corrcoef(v1, v2)[0, 1]) if (np.std(v1) > 1e-8 and np.std(v2) > 1e-8) else 0.0
    ses_icc = icc_2_1(v1, v2)
    ses_mad = float(np.mean(np.abs(v1 - v2)))

    return {
        "subject": {
            "mae": sub_mae,
            "rmse": sub_rmse,
            "pearson_r": sub_r,
            "r2": sub_r2,
            "fold_mae_mean": float(np.mean(fold_maes)),
            "fold_mae_std": float(np.std(fold_maes)),
            "fold_r_mean": float(np.mean(fold_rs)),
            "fold_r_std": float(np.std(fold_rs)),
            "binary_45_auc": bin_auc,
            "binary_45_acc": bin_acc,
        },
        "run": {
            "mae": run_mae,
            "rmse": run_rmse,
            "pearson_r": run_r,
            "r2": run_r2,
        },
        "reliability": {
            "session_r": ses_r,
            "session_icc": ses_icc,
            "session_mad": ses_mad,
        },
        "oof_run_preds": oof_preds.tolist(),
        "oof_subject_table": subj_df.to_dict(orient="records"),
    }


def run_ridge_cv(X: np.ndarray, df_runs: pd.DataFrame, folds_arr: np.ndarray) -> tuple[dict, list[float]]:
    y = df_runs["age"].to_numpy()
    groups = df_runs["participant_id"].to_numpy()
    oof_preds = np.zeros(len(df_runs), dtype=np.float64)
    alphas = np.logspace(0, 6, 25)
    chosen_alphas = []

    for f in range(5):
        tr_idx = np.where(folds_arr != f)[0]
        te_idx = np.where(folds_arr == f)[0]
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx])), "Subject leakage!"

        X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
        X_te = X[te_idx]

        # Drop columns that are completely NaN in training fold
        valid_cols = np.any(np.isfinite(X_tr), axis=0)
        X_tr = X_tr[:, valid_cols]
        X_te = X_te[:, valid_cols]

        gkf = GroupKFold(n_splits=4)
        best_alpha = 100.0
        best_mae = float("inf")
        for alpha in alphas:
            in_preds = np.zeros(len(tr_idx), dtype=np.float64)
            for itr, ival in gkf.split(X_tr, y_tr, g_tr):
                pipe = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=float(alpha))),
                ])
                pipe.fit(X_tr[itr], y_tr[itr])
                in_preds[ival] = pipe.predict(X_tr[ival])
            mae = float(mean_absolute_error(y_tr, in_preds))
            if mae < best_mae:
                best_mae = mae
                best_alpha = float(alpha)

        chosen_alphas.append(best_alpha)
        final_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=best_alpha)),
        ])
        final_pipe.fit(X_tr, y_tr)
        oof_preds[te_idx] = final_pipe.predict(X_te)

    return evaluate_predictions(df_runs, oof_preds, folds_arr), chosen_alphas


def main() -> None:
    t0 = time.perf_counter()
    ages_map = load_participant_ages(DEFAULT_PARTICIPANTS_TSV)
    sub_to_fold = make_age_stratified_folds(ages_map, n_splits=5)
    with open(FOLDS_PATH, "w") as f:
        json.dump(sub_to_fold, f, indent=2)
    print(f"Saved age-stratified 5-fold split -> {FOLDS_PATH}", flush=True)

    with open(META_PATH) as f:
        meta = json.load(f)

    rows = []
    X_filt_list, X_hp_spec_list, X_hp_fc_list = [], [], []
    for r in meta["runs"]:
        pid = r["participant_id"]
        age = ages_map[pid]
        npz = np.load(CACHE_DIR / r["file"], allow_pickle=True)
        counts = npz["pod_counts"]
        f_filt = extract_run_age_features(npz["ts_filt"].astype(np.float32), counts)
        f_hp = extract_run_age_features(npz["ts_hp"].astype(np.float32), counts)
        X_filt_list.append(np.concatenate([f_filt["spectral"], f_filt["fc"]]))
        X_hp_spec_list.append(f_hp["spectral"])
        X_hp_fc_list.append(np.concatenate([f_hp["spectral"], f_hp["fc"]]))
        rows.append({
            "participant_id": pid,
            "session_id": r["session_id"],
            "age": age,
            "age_group": 1 if age >= 45.0 else 0,
            "fold": sub_to_fold[pid],
        })

    df_runs = pd.DataFrame(rows)
    folds_arr = df_runs["fold"].to_numpy()
    groups = df_runs["participant_id"].to_numpy()
    y = df_runs["age"].to_numpy()

    # 1. Dummy mean baseline
    oof_dummy = np.zeros(len(df_runs), dtype=np.float64)
    for f in range(5):
        tr = folds_arr != f
        te = folds_arr == f
        oof_dummy[te] = np.mean(y[tr])
    dummy_res = evaluate_predictions(df_runs, oof_dummy, folds_arr)

    # 2. Ridge baselines
    X_filt = np.stack(X_filt_list, axis=0)
    X_hp_spec = np.stack(X_hp_spec_list, axis=0)
    X_hp_fc = np.stack(X_hp_fc_list, axis=0)

    res_filt, al_filt = run_ridge_cv(X_filt, df_runs, folds_arr)
    res_filt["alphas"] = al_filt
    res_hp_spec, al_hp = run_ridge_cv(X_hp_spec, df_runs, folds_arr)
    res_hp_spec["alphas"] = al_hp
    res_hp_fc, al_fc = run_ridge_cv(X_hp_fc, df_runs, folds_arr)
    res_hp_fc["alphas"] = al_fc

    # 3. Binary LogisticRegression (age >= 45 vs < 45) on X_hp_fc
    y_bin_run = df_runs["age_group"].to_numpy()
    oof_bin_prob = np.zeros(len(df_runs), dtype=np.float64)
    for f in range(5):
        tr_idx = np.where(folds_arr != f)[0]
        te_idx = np.where(folds_arr == f)[0]
        X_tr, X_te = X_hp_fc[tr_idx], X_hp_fc[te_idx]
        valid_cols = np.any(np.isfinite(X_tr), axis=0)
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=1000)),
        ])
        pipe.fit(X_tr[:, valid_cols], y_bin_run[tr_idx])
        oof_bin_prob[te_idx] = pipe.predict_proba(X_te[:, valid_cols])[:, 1]

    df_bin = df_runs.copy()
    df_bin["prob"] = oof_bin_prob
    sub_bin = df_bin.groupby("participant_id", as_index=False).agg(y=("age_group", "first"), prob=("prob", "mean"))
    logreg_bin = {
        "subject_auc": float(roc_auc_score(sub_bin["y"], sub_bin["prob"])),
        "subject_acc": float(accuracy_score(sub_bin["y"], sub_bin["prob"] >= 0.5)),
        "run_auc": float(roc_auc_score(y_bin_run, oof_bin_prob)),
        "run_acc": float(accuracy_score(y_bin_run, oof_bin_prob >= 0.5)),
    }

    out = {
        "n_subjects": int(df_runs["participant_id"].nunique()),
        "n_runs": int(len(df_runs)),
        "models": {
            "dummy_mean": dummy_res,
            "ridge_ts_filt": res_filt,
            "ridge_ts_hp_spectral": res_hp_spec,
            "ridge_ts_hp_plus_fc": res_hp_fc,
        },
        "logreg_age45": logreg_bin,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== Brain Age Linear Baselines (N=49 Subjects, 5-Fold Age-Stratified CV) ===", flush=True)
    for k, m in out["models"].items():
        s = m["subject"]
        rel = m["reliability"]
        print(
            f"  {k:22s} | Subj MAE={s['mae']:.2f} yrs | r={s['pearson_r']:.3f} | R2={s['r2']:.3f} "
            f"| Age>=45 AUC={s['binary_45_auc']:.3f} | Ses1-2 r={rel['session_r']:.3f}",
            flush=True,
        )
    print(f"  logreg_age45           | Subj AUC={logreg_bin['subject_auc']:.3f} | Acc={logreg_bin['subject_acc']:.3f}", flush=True)
    print(f"Saved -> {RESULTS_PATH} in {out['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
