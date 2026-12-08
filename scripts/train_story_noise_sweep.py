#!/usr/bin/env python3
"""Clip-level Story vs. Noise sweep: Levers A (model size), B (augs+mixup), C (frame 3-class aux)."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from brain_hydra import BrainHydraClassifier
from brain_hydra.dataset import MultiDepthAudioDataset

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"
FOLDS_PATH = ROOT / "results" / "subject_folds.json"
RESULTS_PATH = ROOT / "results" / "story_noise_sweep.json"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment_batch(
    x: torch.Tensor,
    vm: torch.Tensor,
    y: torch.Tensor,
    frame_targets: torch.Tensor,
    pod_drop_prob: float = 0.20,
    shift_frames: int = 2,
    noise_std: float = 0.05,
    amp_jitter: bool = False,
    mixup_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU-only augmentations + optional amplitude jitter and Mixup."""
    B, T, P, D, M = x.shape
    if pod_drop_prob > 0:
        keep_pod = (torch.rand(B, P, 1, device=x.device) >= pod_drop_prob).float()
        vm = vm * keep_pod
        x = x * keep_pod[:, None, :, :, None]

    if amp_jitter:
        scale = torch.empty((B, 1, 1, 1, 1), device=x.device).uniform_(0.80, 1.25)
        x = x * scale

    if shift_frames > 0:
        shifts = torch.randint(-shift_frames, shift_frames + 1, (B, 1), device=x.device)
        t_idx = torch.arange(T, device=x.device).unsqueeze(0) - shifts
        t_idx = t_idx.clamp(0, T - 1).view(B, T, 1, 1, 1).expand(B, T, P, D, M)
        x = torch.gather(x, dim=1, index=t_idx)

    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x) * vm[:, None, :, :, None]

    if mixup_prob > 0:
        do_mix = (torch.rand(B, device=x.device) < mixup_prob).float()
        beta_dist = torch.distributions.Beta(0.3, 0.3)
        lam = beta_dist.sample((B,)).to(x.device)
        lam = torch.where(do_mix > 0, lam, torch.ones_like(lam))
        perm = torch.randperm(B, device=x.device)
        vm = vm * vm[perm]
        lam_x = lam.view(B, 1, 1, 1, 1)
        x = (lam_x * x + (1.0 - lam_x) * x[perm]) * vm[:, None, :, :, None]
        y = lam * y + (1.0 - lam) * y[perm]
        lam_f = lam.view(B, 1, 1)
        frame_targets = lam_f * frame_targets + (1.0 - lam_f) * frame_targets[perm]

    return x, vm, y, frame_targets


def run_config(
    name: str,
    cfg: dict,
    ds: MultiDepthAudioDataset,
    clips_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    labels_gpu: torch.Tensor,
    frame_targets_gpu: torch.Tensor,
    folds_arr: np.ndarray,
    groups_arr: np.ndarray,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> dict:
    t0 = time.perf_counter()
    oof_logits = np.zeros(len(ds), dtype=np.float64)
    oof_cal_probs = np.zeros(len(ds), dtype=np.float64)
    fold_aucs, fold_accs, best_eps = [], [], []
    n_params = 0

    use_aux = cfg.get("use_frame_aux", False)
    for f in range(5):
        set_seed(42 + f)
        tr_all_idx = np.where(folds_arr != f)[0]
        te_idx = np.where(folds_arr == f)[0]
        assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

        tr_subjects = sorted(set(groups_arr[tr_all_idx]))
        rng = np.random.default_rng(42 + 100 + f)
        val_subs = set(rng.choice(tr_subjects, size=8, replace=False).tolist())
        val_mask_sub = np.array([g in val_subs for g in groups_arr[tr_all_idx]])
        tr_idx_t = torch.tensor(tr_all_idx[~val_mask_sub], dtype=torch.long, device=device)
        val_idx_t = torch.tensor(tr_all_idx[val_mask_sub], dtype=torch.long, device=device)
        te_idx_t = torch.tensor(te_idx, dtype=torch.long, device=device)

        model = BrainHydraClassifier(
            n_pods=35,
            n_depths=3,
            n_moments=6,
            d_pod=cfg["d_pod"],
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            d_state=16,
            headdim=cfg["headdim"],
            expand=2,
            conv_kernel=5,
            dropout=cfg["dropout"],
            centroids=ds.centroids,
            use_frame_aux=use_aux,
        ).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_val_auc = -1.0
        best_state = copy.deepcopy(model.state_dict())
        best_ep = 0
        n_tr = len(tr_idx_t)

        for ep in range(1, epochs + 1):
            model.train()
            perm = tr_idx_t[torch.randperm(n_tr, device=device)]
            for start in range(0, n_tr, batch_size):
                b_idx = perm[start : start + batch_size]
                x, vm, y, ft = augment_batch(
                    clips_gpu[b_idx],
                    masks_gpu[b_idx],
                    labels_gpu[b_idx],
                    frame_targets_gpu[b_idx],
                    pod_drop_prob=cfg.get("pod_drop", 0.20),
                    shift_frames=2,
                    noise_std=0.05,
                    amp_jitter=cfg.get("amp_jitter", False),
                    mixup_prob=cfg.get("mixup_prob", 0.0),
                )
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, frame_logits = model.forward_with_aux(x, vm)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), y)
                    if use_aux and frame_logits is not None:
                        log_probs = F.log_softmax(frame_logits.float(), dim=-1)
                        frame_ce = -(ft * log_probs).sum(dim=-1).mean()
                        loss = loss + 0.30 * frame_ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                val_logits = model(clips_gpu[val_idx_t], masks_gpu[val_idx_t]).float().cpu().numpy()
            val_y = labels_gpu[val_idx_t].cpu().numpy()
            val_auc = float(roc_auc_score(val_y, val_logits))
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = copy.deepcopy(model.state_dict())
                best_ep = ep

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            val_logits = model(clips_gpu[val_idx_t], masks_gpu[val_idx_t]).float().cpu().numpy()
            te_logits = model(clips_gpu[te_idx_t], masks_gpu[te_idx_t]).float().cpu().numpy()
        val_y = labels_gpu[val_idx_t].cpu().numpy()
        te_y = labels_gpu[te_idx_t].cpu().numpy()
        cal = LogisticRegression(C=1.0).fit(val_logits.reshape(-1, 1), val_y)
        te_cal_probs = cal.predict_proba(te_logits.reshape(-1, 1))[:, 1]
        oof_logits[te_idx] = te_logits
        oof_cal_probs[te_idx] = te_cal_probs

        fold_aucs.append(float(roc_auc_score(te_y, te_logits)))
        fold_accs.append(float(accuracy_score(te_y, te_cal_probs >= 0.5)))
        best_eps.append(best_ep)

    y_all = ds.labels.numpy()
    res = {
        "name": name,
        "cfg": cfg,
        "n_params": n_params,
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "oof_auc_calibrated": float(roc_auc_score(y_all, oof_cal_probs)),
        "oof_acc_calibrated": float(accuracy_score(y_all, oof_cal_probs >= 0.5)),
        "best_epochs": best_eps,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    print(
        f"  {name:24s} ({n_params/1e3:6.1f}K) | Fold AUC={res['fold_auc_mean']:.4f}±{res['fold_auc_std']:.4f} "
        f"| OOF AUC={res['oof_auc_calibrated']:.4f} | Acc={res['oof_acc_calibrated']:.4f} | {res['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return res


def main() -> None:
    device = torch.device("cuda")
    with open(FOLDS_PATH) as f:
        sub_to_fold = json.load(f)

    ds = MultiDepthAudioDataset(CACHE_DIR, META_PATH, signal_key="ts_filt")
    clips_gpu = ds.clips.to(device)
    masks_gpu = ds.masks.to(device)
    labels_gpu = ds.labels.to(device)
    folds_arr = ds.meta_df["participant_id"].map(sub_to_fold).to_numpy()
    groups_arr = ds.meta_df["participant_id"].to_numpy()

    # Build one-hot frame targets: Silence=0 (t<0 or t>20), Noise=1, Story=2 (0<=t<=20)
    T = ds.clips.shape[1]
    N = len(ds)
    active_t = torch.tensor((ds.time_grid >= 0.0) & (ds.time_grid <= 20.0), device=device)
    frame_cls = torch.zeros((N, T), dtype=torch.long, device=device)
    for i in range(N):
        lbl = 2 if labels_gpu[i].item() > 0.5 else 1
        frame_cls[i, active_t] = lbl
    frame_targets_gpu = F.one_hot(frame_cls, num_classes=3).float()

    results = {}
    print("=== Lever A: Model-Size Right-Sizing ===", flush=True)
    lever_a_cfgs = {
        "hydra_small": {"d_pod": 32, "d_model": 64, "n_layers": 3, "headdim": 16, "dropout": 0.30},
        "hydra_med": {"d_pod": 40, "d_model": 96, "n_layers": 3, "headdim": 32, "dropout": 0.28},
        "hydra_base": {"d_pod": 48, "d_model": 128, "n_layers": 4, "headdim": 32, "dropout": 0.25},
    }
    for k, cfg in lever_a_cfgs.items():
        results[k] = run_config(k, cfg, ds, clips_gpu, masks_gpu, labels_gpu, frame_targets_gpu, folds_arr, groups_arr, device)

    best_a_key = max(lever_a_cfgs.keys(), key=lambda k: results[k]["fold_auc_mean"])
    best_a_cfg = dict(lever_a_cfgs[best_a_key])
    print(f"\n=> Best Lever A size: {best_a_key} (Fold AUC={results[best_a_key]['fold_auc_mean']:.4f})", flush=True)

    print("\n=== Lever B: Subject-Invariance Augs (Amp Jitter + Mixup) ===", flush=True)
    cfg_b = {**best_a_cfg, "pod_drop": 0.25, "amp_jitter": True, "mixup_prob": 0.50}
    results["best_plus_augs"] = run_config(
        f"{best_a_key}+augs", cfg_b, ds, clips_gpu, masks_gpu, labels_gpu, frame_targets_gpu, folds_arr, groups_arr, device
    )

    print("\n=== Lever C: Frame 3-Class (Silence/Noise/Story) Aux Supervision ===", flush=True)
    use_b = results["best_plus_augs"]["fold_auc_mean"] >= results[best_a_key]["fold_auc_mean"]
    base_for_c = cfg_b if use_b else best_a_cfg
    cfg_c = {**base_for_c, "use_frame_aux": True}
    results["best_plus_frame_aux"] = run_config(
        f"{best_a_key}+aux", cfg_c, ds, clips_gpu, masks_gpu, labels_gpu, frame_targets_gpu, folds_arr, groups_arr, device
    )

    best_overall = max(results.keys(), key=lambda k: results[k]["fold_auc_mean"])
    out = {"best_key": best_overall, "best_cfg": results[best_overall]["cfg"], "experiments": results}
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved sweep results -> {RESULTS_PATH} (best={best_overall}: {results[best_overall]['fold_auc_mean']:.4f})", flush=True)


if __name__ == "__main__":
    main()
