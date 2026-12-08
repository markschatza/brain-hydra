#!/usr/bin/env python3
"""Train and evaluate Multi-Depth + Full-Trajectory Logistic Regression ablations."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"
RESULTS_DIR = ROOT / "results"
FOLDS_PATH = RESULTS_DIR / "subject_folds.json"

C_GRID = np.logspace(-5, 1, 13)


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


def prepare_split_features(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Impute, standardize, and apply exact thin-SVD reduction when D > N."""
    imp = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(imp.fit_transform(X_tr)).astype(np.float64, copy=False)
    X_te_s = scaler.transform(imp.transform(X_te)).astype(np.float64, copy=False)
    if X_tr_s.shape[1] > X_tr_s.shape[0]:
        U, s, Vt = np.linalg.svd(X_tr_s, full_matrices=False)
        Z_tr = U * s
        Z_te = X_te_s @ Vt.T
        return Z_tr, Z_te
    return X_tr_s, X_te_s


def eval_binary_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    sessions: np.ndarray,
    n_splits: int = 5,
) -> dict:
    """Evaluate binary LogisticRegression with inner GroupKFold C tuning and zero leakage."""
    oof_probs = np.zeros(len(y), dtype=np.float64)
    oof_logits = np.zeros(len(y), dtype=np.float64)
    fold_aucs = []
    fold_accs = []
    chosen_cs = []

    for f in range(n_splits):
        tr_mask = folds != f
        te_mask = folds == f
        assert set(groups[tr_mask]).isdisjoint(set(groups[te_mask])), "Subject leakage detected!"

        X_tr, y_tr, g_tr = X[tr_mask], y[tr_mask], groups[tr_mask]
        X_te, y_te = X[te_mask], y[te_mask]

        # Precompute inner fold representations once per inner split
        inner_gkf = GroupKFold(n_splits=4)
        inner_splits = []
        for itr, ival in inner_gkf.split(X_tr, y_tr, groups=g_tr):
            Z_itr, Z_ival = prepare_split_features(X_tr[itr], X_tr[ival])
            inner_splits.append((Z_itr, y_tr[itr], Z_ival, ival))

        best_c = float(C_GRID[0])
        best_inner_auc = -1.0
        for c in C_GRID:
            inner_probs = np.zeros(len(y_tr), dtype=np.float64)
            for Z_itr, y_itr, Z_ival, ival in inner_splits:
                clf = LogisticRegression(C=float(c), max_iter=1000, tol=1e-3, solver="lbfgs")
                clf.fit(Z_itr, y_itr)
                inner_probs[ival] = clf.predict_proba(Z_ival)[:, 1]
            auc = roc_auc_score(y_tr, inner_probs)
            if auc > best_inner_auc:
                best_inner_auc = auc
                best_c = float(c)

        Z_tr, Z_te = prepare_split_features(X_tr, X_te)
        clf = LogisticRegression(C=best_c, max_iter=1000, tol=1e-3, solver="lbfgs")
        clf.fit(Z_tr, y_tr)
        probs = clf.predict_proba(Z_te)[:, 1]
        logits = clf.decision_function(Z_te)
        oof_probs[te_mask] = probs
        oof_logits[te_mask] = logits
        fold_aucs.append(float(roc_auc_score(y_te, probs)))
        fold_accs.append(float(accuracy_score(y_te, probs >= 0.5)))
        chosen_cs.append(best_c)

    df_eval = pd.DataFrame(
        {"participant_id": groups, "session_id": sessions, "y": y, "logit": oof_logits}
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
        "n_features": int(X.shape[1]),
        "oof_auc": float(roc_auc_score(y, oof_probs)),
        "oof_acc": float(accuracy_score(y, oof_probs >= 0.5)),
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "chosen_cs": chosen_cs,
        "ses1_ses2_pearson_r": pearson_r,
        "ses1_ses2_icc": icc_val,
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
        inner_splits = []
        for itr, ival in inner_gkf.split(X_tr, y_tr, groups=g_tr):
            Z_itr, Z_ival = prepare_split_features(X_tr[itr], X_tr[ival])
            inner_splits.append((Z_itr, y_tr[itr], Z_ival, ival))

        best_c = float(C_GRID[0])
        best_f1 = -1.0
        for c in C_GRID:
            inner_preds = np.zeros(len(y_tr), dtype=np.int64)
            for Z_itr, y_itr, Z_ival, ival in inner_splits:
                clf = LogisticRegression(C=float(c), max_iter=1000, tol=1e-3, solver="lbfgs")
                clf.fit(Z_itr, y_itr)
                inner_preds[ival] = clf.predict(Z_ival)
            f1 = f1_score(y_tr, inner_preds, average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_c = float(c)

        Z_tr, Z_te = prepare_split_features(X_tr, X_te)
        clf = LogisticRegression(C=best_c, max_iter=1000, tol=1e-3, solver="lbfgs")
        clf.fit(Z_tr, y_tr)
        preds = clf.predict(Z_te)
        oof_preds[te_mask] = preds
        fold_accs.append(float(accuracy_score(y_te, preds)))
        fold_f1s.append(float(f1_score(y_te, preds, average="macro")))

    return {
        "n_features": int(X.shape[1]),
        "oof_acc": float(accuracy_score(y, oof_preds)),
        "oof_macro_f1": float(f1_score(y, oof_preds, average="macro")),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "fold_f1_mean": float(np.mean(fold_f1s)),
        "fold_f1_std": float(np.std(fold_f1s)),
    }


def extract_windows_from_cache(meta: dict) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load all 98 cached runs and extract baseline-subtracted window representations."""
    meta_rows = []
    feats: dict[str, list[np.ndarray]] = {
        "single_depth_hrf_5_20": [],     # (35, 6) -> 210
        "multidepth_hrf_5_20": [],       # (35, 3, 6) -> 630
        "multidepth_hrf_5_24": [],       # (35, 3, 6) -> 630
        "multidepth_bins_0_20_4s": [],   # (5, 35, 3, 6) -> 3150
        "multidepth_bins_0_24_4s": [],   # (6, 35, 3, 6) -> 3780
        "multidepth_traj_0_24_1s": [],   # (24, 35, 3, 6) -> 15120
        "tri_hrf_safe": [],              # (35, 3, 6) -> 630
        "tri_bins_safe": [],             # (3, 35, 3, 6) -> 1890
    }

    for run_info in meta["runs"]:
        npz = np.load(CACHE_DIR / run_info["file"], allow_pickle=True)
        ts = npz["ts_filt"]          # (T, 35, 3, 6)
        counts = npz["pod_counts"]   # (35, 3)
        tm = npz["time"]             # (T,)
        onsets = npz["events_onset"]
        durs = npz["events_duration"]
        ttypes = npz["events_trial_type"]

        c_med = counts[None, :, 1:2].astype(np.float64)
        c_lng = counts[None, :, 2:3].astype(np.float64)
        denom = np.maximum(c_med + c_lng, 1.0)
        ts_med = np.nan_to_num(ts[:, :, 1, :], nan=0.0)
        ts_lng = np.nan_to_num(ts[:, :, 2, :], nan=0.0)
        ts_single = ((ts_med * c_med + ts_lng * c_lng) / denom).astype(np.float32)
        zero_long = (counts[:, 1] + counts[:, 2]) == 0
        ts_single[:, zero_long, :] = np.nan

        for idx, (onset, dur, tt) in enumerate(zip(onsets, durs, ttypes)):
            onset = float(onset)
            dur = float(dur)
            tt = str(tt)

            base_mask = (tm >= max(float(tm[0]), onset - 4.0)) & (tm < onset)
            if not np.any(base_mask):
                continue
            base_multi = np.mean(ts[base_mask], axis=0)
            base_single = np.mean(ts_single[base_mask], axis=0)

            def mean_win(arr: np.ndarray, t0: float, t1: float) -> np.ndarray:
                m = (tm >= onset + t0) & (tm <= onset + t1)
                if not np.any(m):
                    nearest = int(np.argmin(np.abs(tm - (onset + 0.5 * (t0 + t1)))))
                    return arr[nearest]
                return np.mean(arr[m], axis=0)

            act_end = min(dur, 20.0) if tt in ("Story", "Noise") else min(dur, 9.0)
            act_start = 5.0 if tt in ("Story", "Noise") else 4.0
            feats["single_depth_hrf_5_20"].append((mean_win(ts_single, act_start, act_end) - base_single).astype(np.float32))
            feats["multidepth_hrf_5_20"].append((mean_win(ts, act_start, act_end) - base_multi).astype(np.float32))
            feats["multidepth_hrf_5_24"].append((mean_win(ts, 5.0, 24.0) - base_multi).astype(np.float32))

            bins_20 = np.stack([mean_win(ts, s, s + 4.0) - base_multi for s in range(0, 20, 4)], axis=0)
            feats["multidepth_bins_0_20_4s"].append(bins_20.astype(np.float32))

            bins_24 = np.stack([mean_win(ts, s, s + 4.0) - base_multi for s in range(0, 24, 4)], axis=0)
            feats["multidepth_bins_0_24_4s"].append(bins_24.astype(np.float32))

            traj_24 = np.stack([mean_win(ts, float(s), float(s + 1)) - base_multi for s in range(24)], axis=0)
            feats["multidepth_traj_0_24_1s"].append(traj_24.astype(np.float32))

            feats["tri_hrf_safe"].append((mean_win(ts, 4.0, min(dur, 9.0)) - base_multi).astype(np.float32))
            bins_9 = np.stack([mean_win(ts, float(s), float(s + 3)) - base_multi for s in range(0, 9, 3)], axis=0)
            feats["tri_bins_safe"].append(bins_9.astype(np.float32))

            meta_rows.append(
                {
                    "participant_id": run_info["participant_id"],
                    "session_id": run_info["session_id"],
                    "trial_idx": idx,
                    "trial_type": tt,
                }
            )

    meta_df = pd.DataFrame(meta_rows)
    arrays = {k: np.stack(v, axis=0) for k, v in feats.items()}
    return meta_df, arrays


def main() -> None:
    t0 = time.perf_counter()
    with open(META_PATH) as f:
        meta = json.load(f)
    with open(FOLDS_PATH) as f:
        sub_to_fold = json.load(f)

    print("Loading 98 cached runs and slicing windows...", flush=True)
    meta_df, arrays = extract_windows_from_cache(meta)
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

    experiments = [
        ("1. Single-depth (>=15mm) HRF +5..+20s", flat(arrays["single_depth_hrf_5_20"], bin_mask)),
        ("2. Multi-depth (3 bins) HRF +5..+20s", flat(arrays["multidepth_hrf_5_20"], bin_mask)),
        ("3. Multi-depth HRF + tail +5..+24s", flat(arrays["multidepth_hrf_5_24"], bin_mask)),
        ("4. Multi-depth + 5x4s bins (0..+20s)", flat(arrays["multidepth_bins_0_20_4s"], bin_mask)),
        ("5. Multi-depth + 6x4s bins (0..+24s)", flat(arrays["multidepth_bins_0_24_4s"], bin_mask)),
        ("6. Multi-depth + 24x1s traj (0..+24s)", flat(arrays["multidepth_traj_0_24_1s"], bin_mask)),
    ]

    print("\n=== Binary Story vs. Noise: Multi-Depth & Temporal Trajectory Ablations ===", flush=True)
    bin_results = {}
    for name, X in experiments:
        res = eval_binary_cv(X, y_bin, g_bin, f_bin, s_bin)
        bin_results[name] = res
        print(
            f"{name:40s} ({res['n_features']:5d}d) | AUC={res['oof_auc']:.4f} "
            f"({res['fold_auc_mean']:.4f}±{res['fold_auc_std']:.4f}) | Acc={res['oof_acc']:.4f} "
            f"| Day1-2 r={res['ses1_ses2_pearson_r']:.3f}, ICC={res['ses1_ses2_icc']:.3f}",
            flush=True,
        )

    best_key = max(bin_results, key=lambda k: bin_results[k]["oof_auc"])
    print("\n=== Depth-Bin Control Ablation (using 6x4s bins 0..+24s) ===", flush=True)
    arr_24 = arrays["multidepth_bins_0_24_4s"][bin_mask]
    depth_controls = {
        "Depth: short-only (<15mm)": flat(arr_24[:, :, :, [0], :]),
        "Depth: medium-only (15-28mm)": flat(arr_24[:, :, :, [1], :]),
        "Depth: long-only (>=28mm)": flat(arr_24[:, :, :, [2], :]),
        "Depth: medium+long (>=15mm)": flat(arr_24[:, :, :, [1, 2], :]),
        "Depth: all 3 bins": flat(arr_24),
    }
    depth_results = {}
    for name, X in depth_controls.items():
        res = eval_binary_cv(X, y_bin, g_bin, f_bin, s_bin)
        depth_results[name] = res
        print(
            f"{name:40s} ({res['n_features']:5d}d) | AUC={res['oof_auc']:.4f} "
            f"({res['fold_auc_mean']:.4f}±{res['fold_auc_std']:.4f}) | Acc={res['oof_acc']:.4f} "
            f"| Day1-2 r={res['ses1_ses2_pearson_r']:.3f}, ICC={res['ses1_ses2_icc']:.3f}",
            flush=True,
        )

    label_map = {"Silence": 0, "Noise": 1, "Story": 2}
    y_tri = meta_df["trial_type"].map(label_map).to_numpy()
    print("\n=== 3-Class Story / Noise / Silence (0..+9s safe non-overlapping windows) ===", flush=True)
    tri_results = {}
    for name, arr in [
        ("Multi-depth HRF (+4..+9s)", arrays["tri_hrf_safe"]),
        ("Multi-depth 3x3s bins (0..+9s)", arrays["tri_bins_safe"]),
    ]:
        res = eval_multiclass_cv(flat(arr), y_tri, groups_all, folds_all)
        tri_results[name] = res
        print(
            f"{name:40s} ({res['n_features']:5d}d) | Acc={res['oof_acc']:.4f} "
            f"({res['fold_acc_mean']:.4f}±{res['fold_acc_std']:.4f}) | Macro-F1={res['oof_macro_f1']:.4f}",
            flush=True,
        )

    out = {
        "best_binary_experiment": best_key,
        "binary_ablations": bin_results,
        "depth_controls": depth_results,
        "three_class": tri_results,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    with open(RESULTS_DIR / "logreg_multidepth.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {RESULTS_DIR / 'logreg_multidepth.json'} in {out['elapsed_seconds']:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
