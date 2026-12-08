#!/usr/bin/env python3
"""Lever D: Full-Run Continuous Decoding (T ~ 1,720) — Chunked O(T) Brain-Hydra vs Param-Matched Transformer."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from brain_hydra import BrainFullRunClassifier
from brain_hydra.dataset import FullRunAudioDataset

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"
FOLDS_PATH = ROOT / "results" / "subject_folds.json"
SWEEP_PATH = ROOT / "results" / "story_noise_sweep.json"
RESULTS_PATH = ROOT / "results" / "fullrun_results.json"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_matched_mlp_ratio(target_params: int, cfg: dict, centroids: torch.Tensor) -> float:
    """Binary search mlp_ratio so Transformer matches Hydra parameter count within +-2%."""
    lo, hi = 1.0, 8.0
    best_ratio = 4.0
    best_diff = float("inf")
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        m = BrainFullRunClassifier(
            backbone="transformer",
            n_pods=35,
            n_depths=3,
            n_moments=6,
            d_pod=cfg["d_pod"],
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_attn_heads=4,
            mlp_ratio=mid,
            dropout=cfg["dropout"],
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


def augment_runs(
    x: torch.Tensor,
    vm: torch.Tensor,
    pod_drop_prob: float = 0.20,
    shift_frames: int = 2,
    noise_std: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU augmentations for full-run tensors (B, T, P, D, M)."""
    B, T, P, D, M = x.shape
    if pod_drop_prob > 0:
        keep_pod = (torch.rand(B, P, 1, device=x.device) >= pod_drop_prob).float()
        vm = vm * keep_pod
        x = x * keep_pod[:, None, :, :, None]

    scale = torch.empty((B, 1, 1, 1, 1), device=x.device).uniform_(0.80, 1.25)
    x = x * scale

    if shift_frames > 0:
        shifts = torch.randint(-shift_frames, shift_frames + 1, (B, 1), device=x.device)
        t_idx = (torch.arange(T, device=x.device).unsqueeze(0) - shifts).clamp(0, T - 1)
        x = torch.gather(x, dim=1, index=t_idx.view(B, T, 1, 1, 1).expand(B, T, P, D, M))

    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x) * vm[:, None, :, :, None]

    return x, vm


@torch.no_grad()
def eval_runs(
    model: BrainFullRunClassifier,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    run_blocks: list[list[tuple[int, int, float]]],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate all Story/Noise blocks in the given run indices."""
    model.eval()
    logits_all, labels_all = [], []
    for start in range(0, len(indices), batch_size):
        b_idx = indices[start : start + batch_size]
        idx_t = torch.tensor(b_idx, dtype=torch.long, device=device)
        blocks_sub = [run_blocks[int(i)] for i in b_idx]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            b_logits, b_labels, _ = model.forward_run(runs_gpu[idx_t], masks_gpu[idx_t], blocks_sub)
        logits_all.append(b_logits.float().cpu().numpy())
        labels_all.append(b_labels.float().cpu().numpy())
    return np.concatenate(logits_all), np.concatenate(labels_all)


def run_backbone(
    name: str,
    backbone: str,
    cfg: dict,
    ds: FullRunAudioDataset,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    flabels_gpu: torch.Tensor,
    folds_arr: np.ndarray,
    groups_arr: np.ndarray,
    device: torch.device,
    mlp_ratio: float = 2.0,
    epochs: int = 80,
    batch_size: int = 4,
    grad_accum: int = 1,
    lr: float = 1e-3,
) -> dict:
    t0 = time.perf_counter()
    total_blocks = sum(len(b) for b in ds.run_blocks)
    run_block_offsets = []
    cur = 0
    for b in ds.run_blocks:
        run_block_offsets.append((cur, cur + len(b)))
        cur += len(b)

    oof_logits = np.zeros(total_blocks, dtype=np.float64)
    oof_cal_probs = np.zeros(total_blocks, dtype=np.float64)
    oof_labels = np.zeros(total_blocks, dtype=np.float64)
    fold_aucs, fold_accs, best_eps = [], [], []
    n_params = 0

    for f in range(5):
        set_seed(42 + f)
        tr_all_idx = np.where(folds_arr != f)[0]
        te_idx = np.where(folds_arr == f)[0]
        assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

        tr_subjects = sorted(set(groups_arr[tr_all_idx]))
        rng = np.random.default_rng(42 + 100 + f)
        val_subs = set(rng.choice(tr_subjects, size=8, replace=False).tolist())
        val_mask_sub = np.array([g in val_subs for g in groups_arr[tr_all_idx]])
        tr_idx = tr_all_idx[~val_mask_sub]
        val_idx = tr_all_idx[val_mask_sub]

        model = BrainFullRunClassifier(
            backbone=backbone,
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
            n_attn_heads=4,
            mlp_ratio=mlp_ratio,
            dropout=cfg["dropout"],
            centroids=ds.centroids,
        ).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_val_auc = -1.0
        best_state = copy.deepcopy(model.state_dict())
        best_ep = 0

        for ep in range(1, epochs + 1):
            model.train()
            perm = np.random.permutation(tr_idx)
            opt.zero_grad(set_to_none=True)
            step_count = 0
            n_steps = int(np.ceil(len(perm) / batch_size))
            for start in range(0, len(perm), batch_size):
                b_idx = perm[start : start + batch_size]
                idx_t = torch.tensor(b_idx, dtype=torch.long, device=device)
                x, vm = augment_runs(runs_gpu[idx_t], masks_gpu[idx_t], pod_drop_prob=0.20)
                blocks_sub = [ds.run_blocks[int(i)] for i in b_idx]
                fl_sub = flabels_gpu[idx_t]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    b_logits, b_labels, f_logits = model.forward_run(x, vm, blocks_sub)
                    loss_block = F.binary_cross_entropy_with_logits(b_logits.float(), b_labels)
                    loss_frame = F.cross_entropy(
                        f_logits.float().reshape(-1, 3), fl_sub.reshape(-1), ignore_index=-100
                    )
                    loss = (loss_block + 0.30 * loss_frame) / grad_accum
                loss.backward()
                step_count += 1
                if step_count % grad_accum == 0 or step_count == n_steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step()

            val_logits, val_y = eval_runs(model, runs_gpu, masks_gpu, ds.run_blocks, val_idx, device)
            val_auc = float(roc_auc_score(val_y, val_logits))
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = copy.deepcopy(model.state_dict())
                best_ep = ep

        model.load_state_dict(best_state)
        val_logits, val_y = eval_runs(model, runs_gpu, masks_gpu, ds.run_blocks, val_idx, device)
        te_logits, te_y = eval_runs(model, runs_gpu, masks_gpu, ds.run_blocks, te_idx, device)
        cal = LogisticRegression(C=1.0).fit(val_logits.reshape(-1, 1), val_y)
        te_cal_probs = cal.predict_proba(te_logits.reshape(-1, 1))[:, 1]

        pos = 0
        for ri in te_idx:
            s_off, e_off = run_block_offsets[int(ri)]
            nb = e_off - s_off
            oof_logits[s_off:e_off] = te_logits[pos : pos + nb]
            oof_cal_probs[s_off:e_off] = te_cal_probs[pos : pos + nb]
            oof_labels[s_off:e_off] = te_y[pos : pos + nb]
            pos += nb

        fold_aucs.append(float(roc_auc_score(te_y, te_logits)))
        fold_accs.append(float(accuracy_score(te_y, te_cal_probs >= 0.5)))
        best_eps.append(best_ep)
        print(
            f"    Fold {f}: val_auc={best_val_auc:.4f} (ep {best_ep}) | test_auc={fold_aucs[-1]:.4f} | test_acc={fold_accs[-1]:.4f}",
            flush=True,
        )

    res = {
        "name": name,
        "backbone": backbone,
        "cfg": cfg,
        "mlp_ratio": mlp_ratio,
        "n_params": n_params,
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "oof_auc_calibrated": float(roc_auc_score(oof_labels, oof_cal_probs)),
        "oof_acc_calibrated": float(accuracy_score(oof_labels, oof_cal_probs >= 0.5)),
        "best_epochs": best_eps,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    print(
        f"  => {name:22s} ({n_params/1e3:6.1f}K) | Fold AUC={res['fold_auc_mean']:.4f}±{res['fold_auc_std']:.4f} "
        f"| OOF AUC={res['oof_auc_calibrated']:.4f} | Acc={res['oof_acc_calibrated']:.4f} | {res['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return res


def main() -> None:
    device = torch.device("cuda")
    with open(FOLDS_PATH) as f:
        sub_to_fold = json.load(f)

    if SWEEP_PATH.exists():
        with open(SWEEP_PATH) as f:
            sweep = json.load(f)
        best_cfg = sweep["best_cfg"]
    else:
        best_cfg = {"d_pod": 48, "d_model": 128, "n_layers": 4, "headdim": 32, "dropout": 0.25}

    cfg = {
        "d_pod": best_cfg["d_pod"],
        "d_model": best_cfg["d_model"],
        "n_layers": best_cfg["n_layers"],
        "headdim": best_cfg["headdim"],
        "dropout": best_cfg["dropout"],
    }
    print(f"Using architecture config: {cfg}", flush=True)

    ds = FullRunAudioDataset(CACHE_DIR, META_PATH, signal_key="ts_filt")
    runs_gpu = ds.runs.to(device)
    masks_gpu = ds.masks.to(device)
    flabels_gpu = ds.frame_labels.to(device)
    folds_arr = ds.meta_df["participant_id"].map(sub_to_fold).to_numpy()
    groups_arr = ds.meta_df["participant_id"].to_numpy()

    tmp_hydra = BrainFullRunClassifier(
        backbone="hydra",
        n_pods=35,
        n_depths=3,
        n_moments=6,
        d_pod=cfg["d_pod"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        headdim=cfg["headdim"],
        dropout=cfg["dropout"],
        centroids=ds.centroids,
    )
    hydra_params = sum(p.numel() for p in tmp_hydra.parameters())
    matched_mlp = find_matched_mlp_ratio(hydra_params, cfg, ds.centroids)
    print(f"Target Hydra params={hydra_params:,}, matched Transformer mlp_ratio={matched_mlp}", flush=True)

    results = {}
    for name, backbone, mlp_r in [
        ("fullrun_hydra", "hydra", 2.0),
        ("fullrun_transformer", "transformer", matched_mlp),
    ]:
        print(f"\n=== Running {name} (T={ds.max_t}) ===", flush=True)
        try:
            results[name] = run_backbone(
                name, backbone, cfg, ds, runs_gpu, masks_gpu, flabels_gpu, folds_arr, groups_arr, device,
                mlp_ratio=mlp_r, batch_size=4, grad_accum=1,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  OOM at batch_size=4 for {name}, falling back to batch_size=2 + grad_accum=2", flush=True)
            results[name] = run_backbone(
                name, backbone, cfg, ds, runs_gpu, masks_gpu, flabels_gpu, folds_arr, groups_arr, device,
                mlp_ratio=mlp_r, batch_size=2, grad_accum=2,
            )

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full-run results -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
