#!/usr/bin/env python3
"""5-Fold Cortical-Residual SSL Pretraining & Joint SSL for Brain-Hydra on ds006545."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Subset

from brain_hydra import BrainHydraClassifier, BrainHydraMAE
from brain_hydra.dataset import MultiDepthAudioDataset, UnlabeledRunWindowDataset

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"
SSL_CKPT_DIR = ROOT / "cache" / "ssl_checkpoints"
FOLDS_PATH = ROOT / "results" / "subject_folds.json"
RESULTS_PATH = ROOT / "results" / "ssl_hydra_results.json"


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


def apply_train_augmentations(
    x: torch.Tensor,
    vm: torch.Tensor,
    pod_drop_prob: float = 0.20,
    shift_frames: int = 2,
    noise_std: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU-only augmentations (zero CPU-GPU syncs)."""
    B, T, P, D, M = x.shape
    if pod_drop_prob > 0:
        keep_pod = (torch.rand(B, P, 1, device=x.device) >= pod_drop_prob).float()
        vm_aug = vm * keep_pod
        x = x * keep_pod[:, None, :, :, None]
    else:
        vm_aug = vm

    if shift_frames > 0:
        shifts = torch.randint(-shift_frames, shift_frames + 1, (B, 1), device=x.device)
        t_idx = torch.arange(T, device=x.device).unsqueeze(0) - shifts
        t_idx = t_idx.clamp(0, T - 1).view(B, T, 1, 1, 1).expand(B, T, P, D, M)
        x = torch.gather(x, dim=1, index=t_idx)

    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x) * vm_aug[:, None, :, :, None]
    return x, vm_aug


@torch.no_grad()
def eval_mae(
    mae: BrainHydraMAE,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
    seed: int = 999,
) -> tuple[float, float]:
    mae.eval()
    cpu_state = torch.get_rng_state()
    gpu_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)

    losses = []
    sse, sum_y, sum_y2, count = 0.0, 0.0, 0.0, 0
    for x, vm in loader:
        x = x.to(device, non_blocking=True)
        vm = vm.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            loss, recon, target, loss_mask = mae.forward_with_target(x, vm)
        losses.append(float(loss.item()))
        yt = target[loss_mask]
        yp = recon[loss_mask]
        sse += float(torch.sum((yt - yp) ** 2).item())
        sum_y += float(torch.sum(yt).item())
        sum_y2 += float(torch.sum(yt ** 2).item())
        count += int(yt.numel())

    torch.set_rng_state(cpu_state)
    if gpu_state is not None:
        torch.cuda.set_rng_state(gpu_state, device)

    sst = max(sum_y2 - (sum_y ** 2) / max(count, 1), 1e-12)
    r2 = 1.0 - (sse / sst)
    return float(np.mean(losses)), float(r2)


@torch.no_grad()
def predict_classifier(
    model: BrainHydraClassifier,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
    pod_drop_rate: float = 0.0,
    drop_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(drop_seed)
    all_logits, all_labels = [], []
    for x, vm, y in loader:
        if pod_drop_rate > 0:
            B, _, P, _, _ = x.shape
            keep = (torch.rand((B, P, 1), generator=gen) >= pod_drop_rate).float()
            vm = vm * keep
            x = x * keep[:, None, :, :, None]
        x = x.to(device, non_blocking=True)
        vm = vm.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            logits = model(x, vm)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def make_classifier(centroids: torch.Tensor, device: torch.device, use_compile: bool = False) -> nn.Module:
    m = BrainHydraClassifier(
        n_pods=35, n_depths=3, n_moments=6, d_pod=48, d_model=128,
        n_layers=4, d_state=16, headdim=32, expand=2, conv_kernel=5,
        dropout=0.25, centroids=centroids,
    ).to(device)
    return torch.compile(m) if use_compile else m


def make_mae(centroids: torch.Tensor, device: torch.device) -> BrainHydraMAE:
    return BrainHydraMAE(
        n_pods=35, n_depths=3, n_moments=6, d_pod=48, d_model=128,
        n_layers=4, d_state=16, headdim=32, expand=2, conv_kernel=5,
        dropout=0.25, centroids=centroids, cortical_residual=True,
    ).to(device)


def run_fold_pretrain_ft(
    f: int,
    ds: MultiDepthAudioDataset,
    folds_arr: np.ndarray,
    groups_arr: np.ndarray,
    device: torch.device,
    pretrain_epochs: int = 30,
    finetune_epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    use_bf16: bool = True,
) -> dict:
    set_seed(42 + f)
    tr_all_idx = np.where(folds_arr != f)[0]
    te_idx = np.where(folds_arr == f)[0]
    assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

    tr_subjects_all = sorted(set(groups_arr[tr_all_idx]))
    rng = np.random.default_rng(42 + 100 + f)
    val_subs = set(rng.choice(tr_subjects_all, size=8, replace=False).tolist())
    tr_subs = set(tr_subjects_all) - val_subs
    te_subs = set(groups_arr[te_idx])
    assert tr_subs.isdisjoint(val_subs) and tr_subs.isdisjoint(te_subs) and val_subs.isdisjoint(te_subs)

    t_p1 = time.perf_counter()
    ssl_tr_ds = UnlabeledRunWindowDataset(
        CACHE_DIR, META_PATH, allowed_subjects=tr_subs, signal_key="ts_filt",
        window_len=128, crops_per_run=12, deterministic=False,
    )
    ssl_val_ds = UnlabeledRunWindowDataset(
        CACHE_DIR, META_PATH, allowed_subjects=val_subs, signal_key="ts_filt",
        window_len=128, deterministic=True,
    )
    ssl_tr_loader = DataLoader(ssl_tr_ds, batch_size=batch_size, shuffle=True)
    ssl_val_loader = DataLoader(ssl_val_ds, batch_size=64, shuffle=False)

    mae = make_mae(ds.centroids, device)
    opt_mae = torch.optim.AdamW(mae.parameters(), lr=lr, weight_decay=0.05)
    sched_mae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_mae, T_max=pretrain_epochs, eta_min=1e-5)

    best_r2 = -1e9
    best_mae_state = copy.deepcopy(mae.state_dict())
    for _ in range(1, pretrain_epochs + 1):
        mae.train()
        for x, vm in ssl_tr_loader:
            x, vm = x.to(device, non_blocking=True), vm.to(device, non_blocking=True)
            opt_mae.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                loss, _, _ = mae(x, vm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mae.parameters(), 1.0)
            opt_mae.step()
        sched_mae.step()
        _, val_r2 = eval_mae(mae, ssl_val_loader, device, use_bf16=use_bf16)
        if val_r2 > best_r2:
            best_r2 = val_r2
            best_mae_state = copy.deepcopy(mae.state_dict())

    backbone_state = {k: v for k, v in best_mae_state.items() if k.startswith(("spatial.", "layers.", "final_norm."))}
    torch.save(backbone_state, SSL_CKPT_DIR / f"fold_{f}_cr.pt")
    p1_dt = time.perf_counter() - t_p1

    t_p2 = time.perf_counter()
    val_mask_sub = np.array([g in val_subs for g in groups_arr[tr_all_idx]])
    tr_idx = tr_all_idx[~val_mask_sub]
    val_idx = tr_all_idx[val_mask_sub]
    tr_loader = DataLoader(Subset(ds, tr_idx.tolist()), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(ds, val_idx.tolist()), batch_size=64, shuffle=False)
    te_loader = DataLoader(Subset(ds, te_idx.tolist()), batch_size=64, shuffle=False)

    clf = make_classifier(ds.centroids, device)
    incompat = clf.load_state_dict(backbone_state, strict=False)
    assert len(incompat.unexpected_keys) == 0
    assert all(k.startswith(("time_attn.", "head.")) for k in incompat.missing_keys)

    # Full parity lr=1e-3 with 5-epoch warmup on pretrained backbone
    backbone_params = [p for n, p in clf.named_parameters() if not n.startswith(("time_attn.", "head."))]
    head_params = [p for n, p in clf.named_parameters() if n.startswith(("time_attn.", "head."))]
    opt_ft = torch.optim.AdamW(
        [{"params": backbone_params, "lr": lr}, {"params": head_params, "lr": lr}],
        weight_decay=0.05,
    )
    warmup_eps = 5

    def bb_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_eps:
            return float(ep_idx + 1) / float(warmup_eps)
        prog = float(ep_idx - warmup_eps) / float(max(1, finetune_epochs - warmup_eps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def head_lambda(ep_idx: int) -> float:
        prog = float(ep_idx) / float(max(1, finetune_epochs))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched_ft = torch.optim.lr_scheduler.LambdaLR(opt_ft, [bb_lambda, head_lambda])
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = -1.0
    best_clf_state = copy.deepcopy(clf.state_dict())
    best_ep = 0
    for ep in range(1, finetune_epochs + 1):
        clf.train()
        for x, vm, y in tr_loader:
            x, vm, y = x.to(device, non_blocking=True), vm.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x_aug, vm_aug = apply_train_augmentations(x, vm, pod_drop_prob=0.20, shift_frames=2, noise_std=0.05)
            opt_ft.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                logits = clf(x_aug, vm_aug)
                loss = criterion(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
            opt_ft.step()
        sched_ft.step()

        val_logits, val_y = predict_classifier(clf, val_loader, device, use_bf16=use_bf16)
        val_auc = float(roc_auc_score(val_y, val_logits))
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_clf_state = copy.deepcopy(clf.state_dict())
            best_ep = ep

    clf.load_state_dict(best_clf_state)
    val_logits, val_y = predict_classifier(clf, val_loader, device, use_bf16=use_bf16)
    cal = LogisticRegression(C=1.0).fit(val_logits.reshape(-1, 1), val_y)
    te_logits, te_y = predict_classifier(clf, te_loader, device, use_bf16=use_bf16)
    te_cal_probs = cal.predict_proba(te_logits.reshape(-1, 1))[:, 1]
    p2_dt = time.perf_counter() - t_p2

    return {
        "fold": f,
        "ssl_val_r2": float(best_r2),
        "val_auc": float(best_val_auc),
        "best_ep": best_ep,
        "test_auc": float(roc_auc_score(te_y, te_logits)),
        "test_acc": float(accuracy_score(te_y, te_cal_probs >= 0.5)),
        "te_idx": te_idx,
        "te_logits": te_logits,
        "te_cal_probs": te_cal_probs,
        "best_state": best_clf_state,
        "cal": cal,
        "elapsed_s": p1_dt + p2_dt,
    }


def run_fold_joint_ssl(
    f: int,
    ds: MultiDepthAudioDataset,
    clips_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    labels_gpu: torch.Tensor,
    folds_arr: np.ndarray,
    groups_arr: np.ndarray,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    lambda_ssl: float = 0.15,
    use_bf16: bool = True,
    use_compile: bool = False,
) -> dict:
    set_seed(42 + f)
    tr_all_idx = np.where(folds_arr != f)[0]
    te_idx = np.where(folds_arr == f)[0]
    assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

    tr_subjects_all = sorted(set(groups_arr[tr_all_idx]))
    rng = np.random.default_rng(42 + 100 + f)
    val_subs = set(rng.choice(tr_subjects_all, size=8, replace=False).tolist())
    tr_subs = set(tr_subjects_all) - val_subs
    te_subs = set(groups_arr[te_idx])
    assert tr_subs.isdisjoint(val_subs) and tr_subs.isdisjoint(te_subs) and val_subs.isdisjoint(te_subs)

    t0 = time.perf_counter()
    ssl_tr_ds = UnlabeledRunWindowDataset(
        CACHE_DIR, META_PATH, allowed_subjects=tr_subs, signal_key="ts_filt",
        window_len=128, crops_per_run=12, deterministic=False,
    )
    # Pre-extract strided 128-frame windows into contiguous GPU tensors (zero Python loops!)
    ssl_wins, ssl_vms = [], []
    for ts_r, vm_r in ssl_tr_ds.runs:
        t_run = ts_r.shape[0]
        for s in range(0, max(1, t_run - 128 + 1), 64):
            if s + 128 <= t_run:
                w = ts_r[s : s + 128]
                w = (w - w.mean(dim=0, keepdim=True)) * vm_r[None, :, :, None]
                ssl_wins.append(w.to(torch.bfloat16))
                ssl_vms.append(vm_r)
    ssl_x_gpu = torch.stack(ssl_wins, dim=0).to(device)
    ssl_vm_gpu = torch.stack(ssl_vms, dim=0).to(device)
    n_ssl_wins = len(ssl_x_gpu)

    val_mask_sub = np.array([g in val_subs for g in groups_arr[tr_all_idx]])
    tr_idx_t = torch.tensor(tr_all_idx[~val_mask_sub], dtype=torch.long, device=device)
    val_idx_t = torch.tensor(tr_all_idx[val_mask_sub], dtype=torch.long, device=device)
    te_idx_t = torch.tensor(te_idx, dtype=torch.long, device=device)

    # Share spatial, layers, final_norm between Classifier and MAE
    clf = make_classifier(ds.centroids, device, use_compile=False)
    mae = make_mae(ds.centroids, device)
    mae.spatial = clf.spatial
    mae.layers = clf.layers
    mae.final_norm = clf.final_norm
    clf_fwd = torch.compile(clf) if use_compile else clf
    mae_fwd = torch.compile(mae) if use_compile else mae

    all_params = list(clf.parameters()) + list(mae.recon_head.parameters()) + [mae.time_mask_token]
    opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = -1.0
    best_clf_state = copy.deepcopy(clf.state_dict())
    best_ep = 0
    n_tr = len(tr_idx_t)

    for ep in range(1, epochs + 1):
        clf.train()
        mae.train()
        perm = tr_idx_t[torch.randperm(n_tr, device=device)]
        for start in range(0, n_tr, batch_size):
            b_idx = perm[start : start + batch_size]
            x = clips_gpu[b_idx]
            vm = masks_gpu[b_idx]
            y = labels_gpu[b_idx]
            x_aug, vm_aug = apply_train_augmentations(x, vm, pod_drop_prob=0.20, shift_frames=2, noise_std=0.05)
            u_idx = torch.randint(0, n_ssl_wins, (len(b_idx),), device=device)
            x_u, vm_u = ssl_x_gpu[u_idx].float(), ssl_vm_gpu[u_idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                logits = clf_fwd(x_aug, vm_aug)
                sup_loss = criterion(logits.float(), y)
                ssl_loss, _, _ = mae_fwd(x_u, vm_u)
                loss = sup_loss + lambda_ssl * ssl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
        sched.step()

        clf.eval()
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            val_logits = clf(clips_gpu[val_idx_t], masks_gpu[val_idx_t]).float().cpu().numpy()
        val_y = labels_gpu[val_idx_t].cpu().numpy()
        val_auc = float(roc_auc_score(val_y, val_logits))
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_clf_state = copy.deepcopy(clf.state_dict())
            best_ep = ep

    clf.load_state_dict(best_clf_state)
    clf.eval()
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        val_logits = clf(clips_gpu[val_idx_t], masks_gpu[val_idx_t]).float().cpu().numpy()
        te_logits = clf(clips_gpu[te_idx_t], masks_gpu[te_idx_t]).float().cpu().numpy()
    val_y = labels_gpu[val_idx_t].cpu().numpy()
    te_y = labels_gpu[te_idx_t].cpu().numpy()
    cal = LogisticRegression(C=1.0).fit(val_logits.reshape(-1, 1), val_y)
    te_cal_probs = cal.predict_proba(te_logits.reshape(-1, 1))[:, 1]

    return {
        "fold": f,
        "val_auc": float(best_val_auc),
        "best_ep": best_ep,
        "test_auc": float(roc_auc_score(te_y, te_logits)),
        "test_acc": float(accuracy_score(te_y, te_cal_probs >= 0.5)),
        "te_idx": te_idx,
        "te_logits": te_logits,
        "te_cal_probs": te_cal_probs,
        "best_state": best_clf_state,
        "cal": cal,
        "elapsed_s": time.perf_counter() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pretrain_ft", "joint_ssl"], default="joint_ssl")
    parser.add_argument("--fold0-probe", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on NVIDIA CUDA, off on ROCm)")
    args = parser.parse_args()

    use_bf16 = not args.no_bf16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    SSL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    with open(FOLDS_PATH) as f:
        sub_to_fold = json.load(f)

    ds = MultiDepthAudioDataset(CACHE_DIR, META_PATH, signal_key="ts_filt")
    clips_gpu = ds.clips.to(device)
    masks_gpu = ds.masks.to(device)
    labels_gpu = ds.labels.to(device)
    meta_df = ds.meta_df
    folds_arr = meta_df["participant_id"].map(sub_to_fold).to_numpy()
    groups_arr = meta_df["participant_id"].to_numpy()
    sessions_arr = meta_df["session_id"].to_numpy()

    if args.fold0_probe:
        print(f"=== Fold-0 Probe ({gpu_name}, bf16={use_bf16}) ===", flush=True)
        r_ft = run_fold_pretrain_ft(0, ds, folds_arr, groups_arr, device, use_bf16=use_bf16)
        print(
            f"  [pretrain_ft] Fold 0: SSL R2={r_ft['ssl_val_r2']:.4f} | "
            f"val_auc={r_ft['val_auc']:.4f} (ep {r_ft['best_ep']}) -> test AUC={r_ft['test_auc']:.4f}, "
            f"Acc={r_ft['test_acc']:.4f} ({r_ft['elapsed_s']:.1f}s)",
            flush=True,
        )
        r_jt = run_fold_joint_ssl(0, ds, clips_gpu, masks_gpu, labels_gpu, folds_arr, groups_arr, device, use_bf16=use_bf16)
        print(
            f"  [joint_ssl]   Fold 0: val_auc={r_jt['val_auc']:.4f} (ep {r_jt['best_ep']}) -> "
            f"test AUC={r_jt['test_auc']:.4f}, Acc={r_jt['test_acc']:.4f} ({r_jt['elapsed_s']:.1f}s)",
            flush=True,
        )
        return

    print(f"=== 5-Fold Cortical-Residual SSL ({args.mode}, {gpu_name}, bf16={use_bf16}) ===", flush=True)
    t_start = time.perf_counter()
    oof_logits = np.zeros(len(ds), dtype=np.float64)
    oof_cal_probs = np.zeros(len(ds), dtype=np.float64)
    fold_aucs, fold_accs, best_eps = [], [], []
    fold_models = []

    for f in range(5):
        res = (
            run_fold_pretrain_ft(f, ds, folds_arr, groups_arr, device, use_bf16=use_bf16)
            if args.mode == "pretrain_ft"
            else run_fold_joint_ssl(
                f, ds, clips_gpu, masks_gpu, labels_gpu, folds_arr, groups_arr, device,
                use_bf16=use_bf16, use_compile=args.compile,
            )
        )
        te_idx = res["te_idx"]
        oof_logits[te_idx] = res["te_logits"]
        oof_cal_probs[te_idx] = res["te_cal_probs"]
        fold_aucs.append(res["test_auc"])
        fold_accs.append(res["test_acc"])
        best_eps.append(res["best_ep"])
        fold_models.append((res["best_state"], res["cal"], te_idx))
        print(
            f"  [{args.mode}] Fold {f}: val_auc={res['val_auc']:.4f} (ep {res['best_ep']:2d}) -> "
            f"test AUC={res['test_auc']:.4f}, Acc={res['test_acc']:.4f} ({res['elapsed_s']:.1f}s)",
            flush=True,
        )

    total_elapsed = float(time.perf_counter() - t_start)
    y_all = ds.labels.numpy()
    oof_auc_cal = float(roc_auc_score(y_all, oof_cal_probs))
    oof_acc_cal = float(accuracy_score(y_all, oof_cal_probs >= 0.5))

    df_eval = pd.DataFrame(
        {"participant_id": groups_arr, "session_id": sessions_arr, "y": y_all, "logit": oof_logits}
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
    pearson_r = float(np.corrcoef(v1, v2)[0, 1])
    icc_val = icc_2_1(v1, v2)

    dropout_curve = {}
    for rate in [0.0, 0.2, 0.4, 0.6]:
        seed_aucs, seed_accs = [], []
        n_seeds = 1 if rate == 0.0 else 5
        for s_idx in range(n_seeds):
            d_probs = np.zeros(len(ds), dtype=np.float64)
            for state, cal, te_idx in fold_models:
                m_eval = make_classifier(ds.centroids, device)
                m_eval.load_state_dict(state)
                te_loader = DataLoader(Subset(ds, te_idx.tolist()), batch_size=64, shuffle=False)
                logits, _ = predict_classifier(
                    m_eval, te_loader, device, use_bf16=use_bf16, pod_drop_rate=rate, drop_seed=1000 + s_idx
                )
                d_probs[te_idx] = cal.predict_proba(logits.reshape(-1, 1))[:, 1]
            seed_aucs.append(float(roc_auc_score(y_all, d_probs)))
            seed_accs.append(float(accuracy_score(y_all, d_probs >= 0.5)))
        dropout_curve[f"{int(rate * 100)}%"] = {
            "auc_mean": float(np.mean(seed_aucs)),
            "auc_std": float(np.std(seed_aucs)),
            "acc_mean": float(np.mean(seed_accs)),
            "acc_std": float(np.std(seed_accs)),
        }

    out = {
        "device": gpu_name,
        "mode": args.mode,
        "bf16": use_bf16,
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "oof_auc_calibrated": oof_auc_cal,
        "oof_acc_calibrated": oof_acc_cal,
        "best_epochs": best_eps,
        "ses1_ses2_pearson_r": pearson_r,
        "ses1_ses2_icc": icc_val,
        "pod_dropout_stress_test": dropout_curve,
        "elapsed_seconds": total_elapsed,
        "naive_mae_reference": {
            "ssl_val_r2_mean": 0.2265,
            "fold_auc_mean": 0.5975,
            "fold_auc_std": 0.0303,
            "oof_auc_calibrated": 0.5918,
            "oof_acc_calibrated": 0.5721,
            "ses1_ses2_icc": -0.039,
        },
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"\n=> SSL ({args.mode}): Fold AUC={out['fold_auc_mean']:.4f}±{out['fold_auc_std']:.4f} | "
        f"OOF AUC={oof_auc_cal:.4f}, Acc={oof_acc_cal:.4f} | Day1-2 r={pearson_r:.3f}, ICC={icc_val:.3f} | "
        f"{total_elapsed:.1f}s",
        flush=True,
    )
    print("   Whole-pod dropout stress test:", dropout_curve, flush=True)


if __name__ == "__main__":
    main()
