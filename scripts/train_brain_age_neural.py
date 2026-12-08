#!/usr/bin/env python3
"""Neural Brain Age Ladder: Signal Check -> Window vs Full-Run -> 4x5 Ensemble -> Hybrid -> Dropout & Scalp Map."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from brain_hydra import BrainAgeRegressor
from brain_hydra.age_dataset import DEFAULT_PARTICIPANTS_TSV, BrainAgeRunDataset

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"
FOLDS_PATH = ROOT / "results" / "brain_age_folds.json"
LINEAR_PATH = ROOT / "results" / "brain_age_linear.json"
RESULTS_PATH = ROOT / "results" / "brain_age_results.json"

CFG = {"d_pod": 40, "d_model": 96, "n_layers": 3, "headdim": 32, "dropout": 0.30}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def evaluate_predictions(df_runs: pd.DataFrame, oof_preds: np.ndarray) -> dict:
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
        fold_rs.append(float(np.corrcoef(y_sub[m], p_sub[m])[0, 1]) if np.std(p_sub[m]) > 1e-8 else 0.0)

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


def find_matched_mlp_ratio(target_params: int, centroids: torch.Tensor) -> float:
    lo, hi = 1.0, 8.0
    best_ratio = 4.0
    best_diff = float("inf")
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        m = BrainAgeRegressor(
            backbone="transformer",
            n_pods=35,
            n_depths=3,
            n_moments=6,
            d_pod=CFG["d_pod"],
            d_model=CFG["d_model"],
            n_layers=CFG["n_layers"],
            n_attn_heads=4,
            mlp_ratio=mid,
            dropout=CFG["dropout"],
            centroids=centroids,
        )
        n_p = sum(p.numel() for p in m.parameters())
        diff = abs(n_p - target_params)
        if diff < best_diff:
            best_diff = diff
            best_ratio = mid
        if n_p < target_params:
            lo = mid
        else:
            hi = mid
    return round(best_ratio, 4)


def augment_age_batch(
    x: torch.Tensor,
    vm: torch.Tensor,
    y_z: torch.Tensor,
    pod_drop_prob: float = 0.20,
    amp_jitter: bool = True,
    noise_std: float = 0.05,
    mixup_prob: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, P, D, M = x.shape
    if pod_drop_prob > 0:
        keep_pod = (torch.rand(B, P, 1, device=x.device) >= pod_drop_prob).float()
        vm = vm * keep_pod
        x = x * keep_pod[:, None, :, :, None]
    if amp_jitter:
        scale = torch.empty((B, 1, 1, 1, 1), device=x.device).uniform_(0.85, 1.15)
        x = x * scale
    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x) * vm[:, None, :, :, None]
    if mixup_prob > 0 and B > 1:
        do_mix = (torch.rand(B, device=x.device) < mixup_prob).float()
        lam = torch.distributions.Beta(0.3, 0.3).sample((B,)).to(x.device)
        lam = torch.where(do_mix > 0, lam, torch.ones_like(lam))
        perm = torch.randperm(B, device=x.device)
        vm = vm * vm[perm]
        lam_x = lam.view(B, 1, 1, 1, 1)
        x = (lam_x * x + (1.0 - lam_x) * x[perm]) * vm[:, None, :, :, None]
        y_z = lam * y_z + (1.0 - lam) * y_z[perm]
    return x, vm, y_z


def build_det_windows(
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    t_runs: np.ndarray,
    run_indices: np.ndarray,
    win_len: int = 256,
    n_crops: int = 12,
    pod_keep_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    xs, vms, r_ids = [], [], []
    for ri in run_indices:
        t_len = int(t_runs[ri])
        starts = np.linspace(0, max(0, t_len - win_len), n_crops, dtype=int)
        vm = masks_gpu[ri]
        if pod_keep_mask is not None:
            vm = vm * pod_keep_mask
        for s in starts:
            w = runs_gpu[ri, s : s + win_len]
            if pod_keep_mask is not None:
                w = w * pod_keep_mask[None, :, :, None]
            xs.append(w)
            vms.append(vm)
            r_ids.append(int(ri))
    return torch.stack(xs, dim=0), torch.stack(vms, dim=0), np.array(r_ids, dtype=np.int64)


@torch.no_grad()
def predict_window_runs(
    model: BrainAgeRegressor,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    t_runs: np.ndarray,
    run_indices: np.ndarray,
    mu: float,
    sd: float,
    device: torch.device,
    pod_keep_mask: torch.Tensor | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    xs, vms, r_ids = build_det_windows(
        runs_gpu, masks_gpu, t_runs, run_indices, win_len=256, n_crops=12, pod_keep_mask=pod_keep_mask
    )
    preds = []
    for start in range(0, len(xs), batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = model(xs[start : start + batch_size], vms[start : start + batch_size])
        preds.append(p.float().cpu().numpy())
    p_win = np.concatenate(preds) * sd + mu
    run_preds = np.zeros(len(run_indices), dtype=np.float64)
    for k, ri in enumerate(run_indices):
        run_preds[k] = float(np.mean(p_win[r_ids == ri]))
    return run_preds


@torch.no_grad()
def predict_fullrun_runs(
    model: BrainAgeRegressor,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    run_indices: np.ndarray,
    mu: float,
    sd: float,
    device: torch.device,
    pod_keep_mask: torch.Tensor | None = None,
    batch_size: int = 8,
) -> np.ndarray:
    model.eval()
    preds = []
    for start in range(0, len(run_indices), batch_size):
        b_idx = torch.tensor(run_indices[start : start + batch_size], dtype=torch.long, device=device)
        x = runs_gpu[b_idx]
        vm = masks_gpu[b_idx]
        if pod_keep_mask is not None:
            vm = vm * pod_keep_mask[None, :, :]
            x = x * pod_keep_mask[None, None, :, :, None]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = model(x, vm)
        preds.append(p.float().cpu().numpy())
    return np.concatenate(preds) * sd + mu


def subject_mae_for_runs(df_runs: pd.DataFrame, run_indices: np.ndarray, run_preds: np.ndarray) -> float:
    sub_df = df_runs.iloc[run_indices].copy()
    sub_df["pred"] = run_preds
    g = sub_df.groupby("participant_id", as_index=False).agg(age=("age", "first"), pred=("pred", "mean"))
    return float(mean_absolute_error(g["age"], g["pred"]))


def train_single_window_model(
    backbone: str,
    mlp_ratio: float,
    ds: BrainAgeRunDataset,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    ages_gpu: torch.Tensor,
    df_runs: pd.DataFrame,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int = 60,
    batch_size: int = 32,
) -> tuple[dict, float, float, int, float]:
    set_seed(seed)
    mu = float(df_runs.iloc[tr_idx]["age"].mean())
    sd = float(df_runs.iloc[tr_idx]["age"].std())
    y_z_gpu = (ages_gpu - mu) / sd

    model = BrainAgeRegressor(
        backbone=backbone,
        n_pods=35, n_depths=3, n_moments=6,
        d_pod=CFG["d_pod"], d_model=CFG["d_model"], n_layers=CFG["n_layers"],
        headdim=CFG["headdim"], n_attn_heads=4, mlp_ratio=mlp_ratio,
        dropout=CFG["dropout"], centroids=ds.centroids,
    ).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val_mae = float("inf")
    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    win_len = 256
    crops_per_run = 8

    for ep in range(1, epochs + 1):
        model.train()
        # Sample 8 random T=256 crops per training run each epoch
        r_list = np.repeat(tr_idx, crops_per_run)
        np.random.shuffle(r_list)
        xs_ep, vms_ep, ys_ep = [], [], []
        for ri in r_list:
            t_len = int(ds.t_runs[ri])
            s = int(np.random.randint(0, max(1, t_len - win_len + 1)))
            xs_ep.append(runs_gpu[ri, s : s + win_len])
            vms_ep.append(masks_gpu[ri])
            ys_ep.append(y_z_gpu[ri])
        X_ep = torch.stack(xs_ep, dim=0)
        VM_ep = torch.stack(vms_ep, dim=0)
        Y_ep = torch.stack(ys_ep, dim=0)

        for start in range(0, len(X_ep), batch_size):
            xb, vmb, yb = augment_age_batch(
                X_ep[start : start + batch_size],
                VM_ep[start : start + batch_size],
                Y_ep[start : start + batch_size],
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb, vmb)
                loss = F.smooth_l1_loss(pred.float(), yb, beta=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        val_preds = predict_window_runs(model, runs_gpu, masks_gpu, ds.t_runs, val_idx, mu, sd, device)
        val_mae = subject_mae_for_runs(df_runs, val_idx, val_preds)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    return best_state, mu, sd, n_params, best_val_mae


def train_single_fullrun_model(
    backbone: str,
    mlp_ratio: float,
    ds: BrainAgeRunDataset,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    ages_gpu: torch.Tensor,
    df_runs: pd.DataFrame,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int = 80,
    batch_size: int = 4,
) -> tuple[dict, float, float, int, float]:
    set_seed(seed)
    mu = float(df_runs.iloc[tr_idx]["age"].mean())
    sd = float(df_runs.iloc[tr_idx]["age"].std())
    y_z_gpu = (ages_gpu - mu) / sd

    model = BrainAgeRegressor(
        backbone=backbone,
        n_pods=35, n_depths=3, n_moments=6,
        d_pod=CFG["d_pod"], d_model=CFG["d_model"], n_layers=CFG["n_layers"],
        headdim=CFG["headdim"], n_attn_heads=4, mlp_ratio=mlp_ratio,
        dropout=CFG["dropout"], centroids=ds.centroids,
    ).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val_mae = float("inf")
    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(tr_idx)
        for start in range(0, len(perm), batch_size):
            b_idx = torch.tensor(perm[start : start + batch_size], dtype=torch.long, device=device)
            xb, vmb, yb = augment_age_batch(runs_gpu[b_idx], masks_gpu[b_idx], y_z_gpu[b_idx])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb, vmb)
                loss = F.smooth_l1_loss(pred.float(), yb, beta=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        val_preds = predict_fullrun_runs(model, runs_gpu, masks_gpu, val_idx, mu, sd, device)
        val_mae = subject_mae_for_runs(df_runs, val_idx, val_preds)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    return best_state, mu, sd, n_params, best_val_mae


def run_5fold_single(
    name: str,
    paradigm: str,
    backbone: str,
    mlp_ratio: float,
    ds: BrainAgeRunDataset,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    ages_gpu: torch.Tensor,
    df_runs: pd.DataFrame,
    folds_arr: np.ndarray,
    groups_arr: np.ndarray,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    oof_preds = np.zeros(len(df_runs), dtype=np.float64)
    n_params = 0

    for f in range(5):
        tr_all_idx = np.where(folds_arr != f)[0]
        te_idx = np.where(folds_arr == f)[0]
        assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

        tr_subs = sorted(set(groups_arr[tr_all_idx]))
        rng = np.random.default_rng(42 + 100 + f)
        val_subs = set(rng.choice(tr_subs, size=8, replace=False).tolist())
        val_mask = np.array([g in val_subs for g in groups_arr[tr_all_idx]])
        tr_idx = tr_all_idx[~val_mask]
        val_idx = tr_all_idx[val_mask]

        if paradigm == "window":
            st, mu, sd, n_params, _ = train_single_window_model(
                backbone, mlp_ratio, ds, runs_gpu, masks_gpu, ages_gpu, df_runs, tr_idx, val_idx, device, seed=42 + f
            )
        else:
            st, mu, sd, n_params, _ = train_single_fullrun_model(
                backbone, mlp_ratio, ds, runs_gpu, masks_gpu, ages_gpu, df_runs, tr_idx, val_idx, device, seed=42 + f
            )

        model = BrainAgeRegressor(
            backbone=backbone, n_pods=35, n_depths=3, n_moments=6,
            d_pod=CFG["d_pod"], d_model=CFG["d_model"], n_layers=CFG["n_layers"],
            headdim=CFG["headdim"], n_attn_heads=4, mlp_ratio=mlp_ratio,
            dropout=CFG["dropout"], centroids=ds.centroids,
        ).to(device)
        model.load_state_dict({k: v.to(device) for k, v in st.items()})
        if paradigm == "window":
            oof_preds[te_idx] = predict_window_runs(model, runs_gpu, masks_gpu, ds.t_runs, te_idx, mu, sd, device)
        else:
            oof_preds[te_idx] = predict_fullrun_runs(model, runs_gpu, masks_gpu, te_idx, mu, sd, device)

    res = evaluate_predictions(df_runs, oof_preds)
    res["name"] = name
    res["paradigm"] = paradigm
    res["backbone"] = backbone
    res["n_params"] = n_params
    res["elapsed_seconds"] = float(time.perf_counter() - t0)
    s = res["subject"]
    print(
        f"  {name:22s} ({n_params/1e3:5.1f}K) | Subj MAE={s['mae']:.2f} yrs | r={s['pearson_r']:.3f} | R2={s['r2']:.3f} "
        f"| Ses1-2 r={res['reliability']['session_r']:.3f} | {res['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return res


def run_4x5_ensemble(
    name: str,
    paradigm: str,
    backbone: str,
    mlp_ratio: float,
    ds: BrainAgeRunDataset,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    ages_gpu: torch.Tensor,
    df_runs: pd.DataFrame,
    folds_arr: np.ndarray,
    groups_arr: np.ndarray,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    print(f"\n=== Training 4x5 Inner-CV {name} ({paradigm}) ===", flush=True)
    oof_preds = np.zeros(len(df_runs), dtype=np.float64)
    n_params = 0
    saved_folds: list[tuple[np.ndarray, list[tuple[dict, float, float]]]] = []

    template = BrainAgeRegressor(
        backbone=backbone, n_pods=35, n_depths=3, n_moments=6,
        d_pod=CFG["d_pod"], d_model=CFG["d_model"], n_layers=CFG["n_layers"],
        headdim=CFG["headdim"], n_attn_heads=4, mlp_ratio=mlp_ratio,
        dropout=CFG["dropout"], centroids=ds.centroids,
    ).to(device)

    for f in range(5):
        tr_all_idx = np.where(folds_arr != f)[0]
        te_idx = np.where(folds_arr == f)[0]
        assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

        gkf = GroupKFold(n_splits=4)
        inner_models: list[tuple[dict, float, float]] = []
        te_pred_sum = np.zeros(len(te_idx), dtype=np.float64)

        for inner_f, (in_tr_rel, in_val_rel) in enumerate(gkf.split(tr_all_idx, groups=groups_arr[tr_all_idx])):
            in_tr_idx = tr_all_idx[in_tr_rel]
            in_val_idx = tr_all_idx[in_val_rel]
            assert set(groups_arr[in_tr_idx]).isdisjoint(set(groups_arr[in_val_idx]))
            sd_seed = 1000 + f * 10 + inner_f
            if paradigm == "window":
                st, mu, sd, n_params, _ = train_single_window_model(
                    backbone, mlp_ratio, ds, runs_gpu, masks_gpu, ages_gpu, df_runs, in_tr_idx, in_val_idx, device, seed=sd_seed
                )
            else:
                st, mu, sd, n_params, _ = train_single_fullrun_model(
                    backbone, mlp_ratio, ds, runs_gpu, masks_gpu, ages_gpu, df_runs, in_tr_idx, in_val_idx, device, seed=sd_seed
                )
            template.load_state_dict({k: v.to(device) for k, v in st.items()})
            if paradigm == "window":
                te_pred_sum += predict_window_runs(template, runs_gpu, masks_gpu, ds.t_runs, te_idx, mu, sd, device)
            else:
                te_pred_sum += predict_fullrun_runs(template, runs_gpu, masks_gpu, te_idx, mu, sd, device)
            inner_models.append((st, mu, sd))

        oof_preds[te_idx] = te_pred_sum / 4.0
        saved_folds.append((te_idx, inner_models))
        print(f"  Fold {f}: Subj MAE={subject_mae_for_runs(df_runs, te_idx, oof_preds[te_idx]):.2f} yrs", flush=True)

    res = evaluate_predictions(df_runs, oof_preds)
    res["name"] = name
    res["paradigm"] = paradigm
    res["backbone"] = backbone
    res["n_params"] = n_params

    # Whole-pod dropout stress test (0%, 20%, 40%, 60% across 5 seeds)
    dropout_curve = {}
    for drop_pct in [0, 20, 40, 60]:
        seeds = [0] if drop_pct == 0 else [0, 1, 2, 3, 4]
        maes_s, rs_s = [], []
        for sd_idx in seeds:
            keep = torch.ones((35, 3), dtype=torch.float32, device=device)
            if drop_pct > 0:
                rng_d = np.random.default_rng(sd_idx + drop_pct * 100)
                drop_pods = rng_d.choice(35, size=round(drop_pct / 100.0 * 35), replace=False)
                keep[drop_pods, :] = 0.0
            oof_d = np.zeros(len(df_runs), dtype=np.float64)
            for te_idx, inner_models in saved_folds:
                p_sum = np.zeros(len(te_idx), dtype=np.float64)
                for st, mu, sd in inner_models:
                    template.load_state_dict({k: v.to(device) for k, v in st.items()})
                    if paradigm == "window":
                        p_sum += predict_window_runs(template, runs_gpu, masks_gpu, ds.t_runs, te_idx, mu, sd, device, pod_keep_mask=keep)
                    else:
                        p_sum += predict_fullrun_runs(template, runs_gpu, masks_gpu, te_idx, mu, sd, device, pod_keep_mask=keep)
                oof_d[te_idx] = p_sum / 4.0
            ev = evaluate_predictions(df_runs, oof_d)
            maes_s.append(ev["subject"]["mae"])
            rs_s.append(ev["subject"]["pearson_r"])
        dropout_curve[str(drop_pct)] = {
            "mae_mean": float(np.mean(maes_s)),
            "mae_std": float(np.std(maes_s)),
            "r_mean": float(np.mean(rs_s)),
            "r_std": float(np.std(rs_s)),
        }
    res["dropout_curve"] = dropout_curve

    # Leave-one-pod-out importance for Brain-Hydra
    if backbone == "hydra":
        base_mae = res["subject"]["mae"]
        pod_mae_inc = []
        for p_idx in range(35):
            keep = torch.ones((35, 3), dtype=torch.float32, device=device)
            keep[p_idx, :] = 0.0
            oof_p = np.zeros(len(df_runs), dtype=np.float64)
            for te_idx, inner_models in saved_folds:
                p_sum = np.zeros(len(te_idx), dtype=np.float64)
                for st, mu, sd in inner_models:
                    template.load_state_dict({k: v.to(device) for k, v in st.items()})
                    if paradigm == "window":
                        p_sum += predict_window_runs(template, runs_gpu, masks_gpu, ds.t_runs, te_idx, mu, sd, device, pod_keep_mask=keep)
                    else:
                        p_sum += predict_fullrun_runs(template, runs_gpu, masks_gpu, te_idx, mu, sd, device, pod_keep_mask=keep)
                oof_p[te_idx] = p_sum / 4.0
            ev_p = evaluate_predictions(df_runs, oof_p)
            pod_mae_inc.append(ev_p["subject"]["mae"] - base_mae)
        with open(META_PATH) as f:
            meta = json.load(f)
        res["interpretability"] = {
            "modules": meta["modules"],
            "centroids": meta["centroids"],
            "pod_mae_increase": pod_mae_inc,
        }

    res["elapsed_seconds"] = float(time.perf_counter() - t0)
    s = res["subject"]
    print(
        f"  => {name:22s} | Subj MAE={s['mae']:.2f} yrs | r={s['pearson_r']:.3f} | R2={s['r2']:.3f} "
        f"| Age>=45 AUC={s['binary_45_auc']:.3f} | Ses1-2 r={res['reliability']['session_r']:.3f}",
        flush=True,
    )
    return res


def main() -> None:
    device = torch.device("cuda")
    with open(FOLDS_PATH) as f:
        sub_to_fold = json.load(f)

    print("=== Step 1: Signal Check (ts_hp vs ts_filt) on Window Brain-Hydra ===", flush=True)
    sig_results = {}
    for sig_key in ("ts_hp", "ts_filt"):
        ds_s = BrainAgeRunDataset(CACHE_DIR, META_PATH, DEFAULT_PARTICIPANTS_TSV, signal_key=sig_key)
        ds_s.meta_df["fold"] = ds_s.meta_df["participant_id"].map(sub_to_fold)
        runs_gpu = ds_s.runs.to(device)
        masks_gpu = ds_s.masks.to(device)
        ages_gpu = ds_s.ages.to(device)
        folds_arr = ds_s.meta_df["fold"].to_numpy()
        groups_arr = ds_s.meta_df["participant_id"].to_numpy()
        sig_results[sig_key] = run_5fold_single(
            f"window_hydra_{sig_key}", "window", "hydra", 2.0,
            ds_s, runs_gpu, masks_gpu, ages_gpu, ds_s.meta_df, folds_arr, groups_arr, device,
        )

    best_sig = min(("ts_hp", "ts_filt"), key=lambda k: sig_results[k]["subject"]["mae"])
    print(f"\n=> Winning Brain Age signal: {best_sig}", flush=True)

    ds = BrainAgeRunDataset(CACHE_DIR, META_PATH, DEFAULT_PARTICIPANTS_TSV, signal_key=best_sig)
    ds.meta_df["fold"] = ds.meta_df["participant_id"].map(sub_to_fold)
    runs_gpu = ds.runs.to(device)
    masks_gpu = ds.masks.to(device)
    ages_gpu = ds.ages.to(device)
    folds_arr = ds.meta_df["fold"].to_numpy()
    groups_arr = ds.meta_df["participant_id"].to_numpy()

    tmp_h = BrainAgeRegressor(
        backbone="hydra", n_pods=35, n_depths=3, n_moments=6,
        d_pod=CFG["d_pod"], d_model=CFG["d_model"], n_layers=CFG["n_layers"],
        headdim=CFG["headdim"], dropout=CFG["dropout"], centroids=ds.centroids,
    )
    hydra_params = sum(p.numel() for p in tmp_h.parameters())
    matched_mlp = find_matched_mlp_ratio(hydra_params, ds.centroids)
    print(f"Target Hydra params={hydra_params:,}, matched Transformer mlp_ratio={matched_mlp}", flush=True)

    print("\n=== Step 2: Controlled Single-Model Neural Ladder ===", flush=True)
    models_out = {
        "window_hydra": sig_results[best_sig],
        "window_transformer": run_5fold_single(
            "window_transformer", "window", "transformer", matched_mlp,
            ds, runs_gpu, masks_gpu, ages_gpu, ds.meta_df, folds_arr, groups_arr, device,
        ),
        "fullrun_hydra": run_5fold_single(
            "fullrun_hydra", "fullrun", "hydra", 2.0,
            ds, runs_gpu, masks_gpu, ages_gpu, ds.meta_df, folds_arr, groups_arr, device,
        ),
        "fullrun_transformer": run_5fold_single(
            "fullrun_transformer", "fullrun", "transformer", matched_mlp,
            ds, runs_gpu, masks_gpu, ages_gpu, ds.meta_df, folds_arr, groups_arr, device,
        ),
    }

    best_paradigm = (
        "fullrun"
        if models_out["fullrun_hydra"]["subject"]["mae"] < models_out["window_hydra"]["subject"]["mae"]
        else "window"
    )
    print(f"\n=> Winning Neural Paradigm for 4x5 Ensemble: {best_paradigm}", flush=True)

    models_out["ensemble_hydra"] = run_4x5_ensemble(
        "ensemble_hydra", best_paradigm, "hydra", 2.0,
        ds, runs_gpu, masks_gpu, ages_gpu, ds.meta_df, folds_arr, groups_arr, device,
    )
    models_out["ensemble_transformer"] = run_4x5_ensemble(
        "ensemble_transformer", best_paradigm, "transformer", matched_mlp,
        ds, runs_gpu, masks_gpu, ages_gpu, ds.meta_df, folds_arr, groups_arr, device,
    )

    # Strictly OOF Hybrid Check: 50/50 blend of best Ridge + Ensembled Brain-Hydra
    if LINEAR_PATH.exists():
        with open(LINEAR_PATH) as f:
            lin = json.load(f)
        ridge_preds = np.array(lin["models"]["ridge_ts_hp_plus_fc"]["oof_run_preds"], dtype=np.float64)
        hydra_preds = np.array(models_out["ensemble_hydra"]["oof_run_preds"], dtype=np.float64)
        hybrid_preds = 0.5 * ridge_preds + 0.5 * hydra_preds
        models_out["hybrid_ridge_hydra"] = evaluate_predictions(ds.meta_df, hybrid_preds)
        models_out["hybrid_ridge_hydra"]["name"] = "hybrid_ridge_hydra"
        s = models_out["hybrid_ridge_hydra"]["subject"]
        print(
            f"\n  hybrid_ridge_hydra     | Subj MAE={s['mae']:.2f} yrs | r={s['pearson_r']:.3f} | R2={s['r2']:.3f} "
            f"| Age>=45 AUC={s['binary_45_auc']:.3f}",
            flush=True,
        )

    out = {
        "best_signal_key": best_sig,
        "best_paradigm": best_paradigm,
        "signal_ablation": {"ts_hp": sig_results["ts_hp"]["subject"], "ts_filt": sig_results["ts_filt"]["subject"]},
        "models": models_out,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Brain Age neural results -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
