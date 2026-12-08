#!/usr/bin/env python3
"""Train and evaluate leak-free 5-fold Subject-Grouped Logistic Regression baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
C_GRID = np.logspace(-4, 2, 13)


def make_subject_folds(meta_df: pd.DataFrame, n_splits: int = 5) -> dict[str, int]:
    """Deterministically assign each unique participant_id to one of 5 folds."""
    subjects = sorted(meta_df["participant_id"].unique())
    gkf = GroupKFold(n_splits=n_splits)
    dummy_x = np.zeros((len(subjects), 1))
    dummy_y = np.zeros(len(subjects))
    sub_to_fold: dict[str, int] = {}
    for fold_idx, (_, test_idx) in enumerate(gkf.split(dummy_x, dummy_y, groups=subjects)):
        for i in test_idx:
            sub_to_fold[subjects[i]] = fold_idx
    return sub_to_fold


def icc_2_1(y1: np.ndarray, y2: np.ndarray) -> float:
    """Compute two-way random-effects single-measure absolute agreement ICC(2,1)."""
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


def eval_binary_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    sessions: np.ndarray,
    n_splits: int = 5,
) -> dict:
    """Evaluate binary LogisticRegression with inner GroupKFold C tuning and strict zero leakage."""
    oof_probs = np.zeros(len(y), dtype=np.float64)
    oof_logits = np.zeros(len(y), dtype=np.float64)
    fold_aucs = []
    fold_accs = []
    coefs = []
    chosen_cs = []

    for f in range(n_splits):
        tr_mask = folds != f
        te_mask = folds == f
        assert set(groups[tr_mask]).isdisjoint(set(groups[te_mask])), "Subject leakage detected!"

        X_tr, y_tr, g_tr = X[tr_mask], y[tr_mask], groups[tr_mask]
        X_te, y_te = X[te_mask], y[te_mask]

        inner_gkf = GroupKFold(n_splits=4)
        best_c = float(C_GRID[0])
        best_inner_auc = -1.0
        for c in C_GRID:
            inner_probs = np.zeros(len(y_tr), dtype=np.float64)
            for itr, ival in inner_gkf.split(X_tr, y_tr, groups=g_tr):
                pipe = Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=float(c), max_iter=2000, solver="lbfgs")),
                    ]
                )
                pipe.fit(X_tr[itr], y_tr[itr])
                inner_probs[ival] = pipe.predict_proba(X_tr[ival])[:, 1]
            auc = roc_auc_score(y_tr, inner_probs)
            if auc > best_inner_auc:
                best_inner_auc = auc
                best_c = float(c)

        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=best_c, max_iter=2000, solver="lbfgs")),
            ]
        )
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]
        logits = pipe.decision_function(X_te)
        oof_probs[te_mask] = probs
        oof_logits[te_mask] = logits
        fold_aucs.append(float(roc_auc_score(y_te, probs)))
        fold_accs.append(float(accuracy_score(y_te, probs >= 0.5)))
        coefs.append(pipe.named_steps["clf"].coef_[0])
        chosen_cs.append(best_c)

    df_eval = pd.DataFrame(
        {
            "participant_id": groups,
            "session_id": sessions,
            "y": y,
            "logit": oof_logits,
        }
    )
    ses_margins = {}
    for ses in ["ses-1", "ses-2"]:
        sub_df = df_eval[df_eval["session_id"] == ses]
        story_m = sub_df[sub_df["y"] == 1].groupby("participant_id")["logit"].mean()
        noise_m = sub_df[sub_df["y"] == 0].groupby("participant_id")["logit"].mean()
        ses_margins[ses] = story_m - noise_m
    common = ses_margins["ses-1"].index.intersection(ses_margins["ses-2"].index)
    v1 = ses_margins["ses-1"].loc[common].to_numpy()
    v2 = ses_margins["ses-2"].loc[common].to_numpy()
    pearson_r = float(np.corrcoef(v1, v2)[0, 1]) if len(common) > 2 else 0.0
    icc_val = icc_2_1(v1, v2) if len(common) > 2 else 0.0

    return {
        "oof_auc": float(roc_auc_score(y, oof_probs)),
        "oof_acc": float(accuracy_score(y, oof_probs >= 0.5)),
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "chosen_cs": chosen_cs,
        "mean_coef": np.mean(coefs, axis=0),
        "ses1_ses2_pearson_r": pearson_r,
        "ses1_ses2_icc": icc_val,
        "n_reliability_subjects": int(len(common)),
    }


def eval_multiclass_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    n_splits: int = 5,
) -> dict:
    """Evaluate 3-class Story / Noise / Silence LogisticRegression."""
    oof_preds = np.zeros(len(y), dtype=np.int64)
    fold_accs = []
    fold_f1s = []
    for f in range(n_splits):
        tr_mask = folds != f
        te_mask = folds == f
        assert set(groups[tr_mask]).isdisjoint(set(groups[te_mask])), "Subject leakage detected!"
        X_tr, y_tr, g_tr = X[tr_mask], y[tr_mask], groups[tr_mask]
        X_te, y_te = X[te_mask], y[te_mask]

        inner_gkf = GroupKFold(n_splits=4)
        best_c = float(C_GRID[0])
        best_f1 = -1.0
        for c in C_GRID:
            inner_preds = np.zeros(len(y_tr), dtype=np.int64)
            for itr, ival in inner_gkf.split(X_tr, y_tr, groups=g_tr):
                pipe = Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=float(c), max_iter=2000, solver="lbfgs")),
                    ]
                )
                pipe.fit(X_tr[itr], y_tr[itr])
                inner_preds[ival] = pipe.predict(X_tr[ival])
            f1 = f1_score(y_tr, inner_preds, average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_c = float(c)

        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=best_c, max_iter=2000, solver="lbfgs")),
            ]
        )
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        oof_preds[te_mask] = preds
        fold_accs.append(float(accuracy_score(y_te, preds)))
        fold_f1s.append(float(f1_score(y_te, preds, average="macro")))

    return {
        "oof_acc": float(accuracy_score(y, oof_preds)),
        "oof_macro_f1": float(f1_score(y, oof_preds, average="macro")),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "fold_f1_mean": float(np.mean(fold_f1s)),
        "fold_f1_std": float(np.std(fold_f1s)),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(CACHE_DIR / "blocks_meta.csv")
    data = np.load(CACHE_DIR / "pod_blocks.npz")
    modules = [str(m) for m in data["modules"]]
    centroids = data["centroids"]

    sub_to_fold = make_subject_folds(meta_df, n_splits=5)
    with open(RESULTS_DIR / "subject_folds.json", "w") as f:
        json.dump(sub_to_fold, f, indent=2)

    folds_all = meta_df["participant_id"].map(sub_to_fold).to_numpy()
    groups_all = meta_df["participant_id"].to_numpy()
    sessions_all = meta_df["session_id"].to_numpy()

    bin_mask = meta_df["trial_type"].isin(["Story", "Noise"]).to_numpy()
    y_bin = (meta_df.loc[bin_mask, "trial_type"] == "Story").astype(np.int64).to_numpy()
    g_bin = groups_all[bin_mask]
    f_bin = folds_all[bin_mask]
    s_bin = sessions_all[bin_mask]

    def flat(arr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        a = arr[mask] if mask is not None else arr
        return a.reshape(a.shape[0], -1)

    feature_sets_bin = {
        "HbO+HbR (MBLL)": flat(data["hb"], bin_mask),
        "HbO+HbR (MBLL + short-reg)": flat(data["hb_scr"], bin_mask),
        "DTOF Moments (all 6)": flat(data["mom"], bin_mask),
        "DTOF Moments (all 6 + short-reg)": flat(data["mom_scr"], bin_mask),
        "Moment: sum-only (690+905)": flat(data["mom"][:, :, [0, 3]], bin_mask),
        "Moment: mean-only (690+905)": flat(data["mom"][:, :, [1, 4]], bin_mask),
        "Moment: variance-only (690+905)": flat(data["mom"][:, :, [2, 5]], bin_mask),
    }

    print("=== Binary Classification: Story vs. Noise (5-fold Subject-Grouped CV) ===")
    bin_results = {}
    for name, X in feature_sets_bin.items():
        res = eval_binary_cv(X, y_bin, g_bin, f_bin, s_bin)
        mean_coef = res.pop("mean_coef")
        bin_results[name] = res
        print(
            f"{name:34s} | AUC={res['oof_auc']:.4f} ({res['fold_auc_mean']:.4f}±{res['fold_auc_std']:.4f}) "
            f"| Acc={res['oof_acc']:.4f} | Day1-2 r={res['ses1_ses2_pearson_r']:.3f}, ICC={res['ses1_ses2_icc']:.3f}"
        )
        if name == "HbO+HbR (MBLL)":
            w_pod = np.linalg.norm(mean_coef.reshape(len(modules), 2), axis=1)
            top_idx = np.argsort(w_pod)[::-1][:8]
            print("  Top 8 weighted pods for HbO+HbR (MBLL):")
            top_pods_info = []
            for idx in top_idx:
                x, y_c, z = centroids[idx]
                print(f"    {modules[idx]}: |w|={w_pod[idx]:.3f}, coords=({x:6.1f}, {y_c:6.1f}, {z:6.1f}) mm")
                top_pods_info.append(
                    {"module": modules[idx], "weight_norm": float(w_pod[idx]), "x": float(x), "y": float(y_c), "z": float(z)}
                )
            res["top_pods"] = top_pods_info

    label_map = {"Silence": 0, "Noise": 1, "Story": 2}
    y_tri = meta_df["trial_type"].map(label_map).to_numpy()
    print("\n=== 3-Class Classification: Story / Noise / Silence (5-fold Subject-Grouped CV) ===")
    tri_results = {}
    for name, key in [
        ("HbO+HbR (MBLL)", "hb"),
        ("HbO+HbR (MBLL + short-reg)", "hb_scr"),
        ("DTOF Moments (all 6)", "mom"),
        ("DTOF Moments (all 6 + short-reg)", "mom_scr"),
    ]:
        res = eval_multiclass_cv(flat(data[key]), y_tri, groups_all, folds_all)
        tri_results[name] = res
        print(
            f"{name:34s} | Acc={res['oof_acc']:.4f} ({res['fold_acc_mean']:.4f}±{res['fold_acc_std']:.4f}) "
            f"| Macro-F1={res['oof_macro_f1']:.4f}"
        )

    out = {"binary_story_vs_noise": bin_results, "three_class": tri_results}
    with open(RESULTS_DIR / "logreg_baseline.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {RESULTS_DIR / 'logreg_baseline.json'}")


if __name__ == "__main__":
    main()
