#!/usr/bin/env python3
"""Head-to-head bfloat16 ablation: Brain-Hydra vs. Standard Transformer on ds006545."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Subset

from brain_hydra import BrainHydraClassifier, BrainTransformerClassifier
from brain_hydra.dataset import MultiDepthAudioDataset
from brain_hydra.hydra import HydraBlock
from brain_hydra.model import TransformerBlock

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"
FOLDS_PATH = ROOT / "results" / "subject_folds.json"
RESULTS_PATH = ROOT / "results" / "ablation_hydra_vs_transformer.json"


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
    B, T, P, D, M = x.shape
    if pod_drop_prob > 0:
        keep_pod = (torch.rand(B, P, 1, device=x.device) >= pod_drop_prob).float()
        vm_aug = vm * keep_pod
        x = x * keep_pod[:, None, :, :, None]
    else:
        vm_aug = vm

    if shift_frames > 0:
        shifts = torch.randint(-shift_frames, shift_frames + 1, (B,), device=x.device)
        if torch.any(shifts != 0):
            x_shifted = x.clone()
            for i in range(B):
                s = int(shifts[i].item())
                if s > 0:
                    x_shifted[i, s:] = x[i, :-s]
                    x_shifted[i, :s] = x[i, :1]
                elif s < 0:
                    x_shifted[i, :s] = x[i, -s:]
                    x_shifted[i, s:] = x[i, -1:]
            x = x_shifted

    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x) * vm_aug[:, None, :, :, None]
    return x, vm_aug


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
    pod_drop_rate: float = 0.0,
    drop_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(drop_seed)
    all_logits, all_labels, all_attn = [], [], []
    for x, vm, y in loader:
        if pod_drop_rate > 0:
            B, _, P, _, _ = x.shape
            keep = (torch.rand((B, P, 1), generator=gen) >= pod_drop_rate).float()
            vm = vm * keep
            x = x * keep[:, None, :, :, None]
        x = x.to(device, non_blocking=True)
        vm = vm.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            logits, _, attn = model(x, vm, return_extras=True)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())
        all_attn.append(attn.float().cpu().numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels), np.concatenate(all_attn)


def make_model(
    backbone: str,
    centroids: torch.Tensor,
    device: torch.device,
    mlp_ratio: float = 2.0,
    use_compile: bool = False,
) -> nn.Module:
    cls = BrainHydraClassifier if backbone == "hydra" else BrainTransformerClassifier
    m = cls(
        n_pods=35,
        n_depths=3,
        n_moments=6,
        d_pod=48,
        d_model=128,
        n_layers=4,
        d_state=16,
        headdim=32,
        expand=2,
        conv_kernel=5,
        n_attn_heads=4,
        mlp_ratio=mlp_ratio,
        dropout=0.25,
        centroids=centroids,
    ).to(device)
    return torch.compile(m) if use_compile else m


def train_backbone(
    backbone: str,
    dataset: MultiDepthAudioDataset,
    sub_to_fold: dict[str, int],
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    mlp_ratio: float = 2.0,
    use_bf16: bool = True,
    use_compile: bool = False,
    seed: int = 42,
) -> dict:
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    meta_df = dataset.meta_df
    folds_arr = meta_df["participant_id"].map(sub_to_fold).to_numpy()
    groups_arr = meta_df["participant_id"].to_numpy()
    sessions_arr = meta_df["session_id"].to_numpy()

    oof_logits = np.zeros(len(dataset), dtype=np.float64)
    oof_cal_probs = np.zeros(len(dataset), dtype=np.float64)
    oof_attn = np.zeros((len(dataset), dataset.clips.shape[1]), dtype=np.float64)
    fold_aucs, fold_accs, best_epochs = [], [], []
    fold_models = []
    n_params = 0

    for f in range(5):
        set_seed(seed + f)
        tr_all_idx = np.where(folds_arr != f)[0]
        te_idx = np.where(folds_arr == f)[0]
        assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

        tr_subjects = sorted(set(groups_arr[tr_all_idx]))
        rng = np.random.default_rng(seed + 100 + f)
        val_subs = set(rng.choice(tr_subjects, size=8, replace=False).tolist())
        val_mask_sub = np.array([g in val_subs for g in groups_arr[tr_all_idx]])
        tr_idx = tr_all_idx[~val_mask_sub]
        val_idx = tr_all_idx[val_mask_sub]
        assert set(groups_arr[tr_idx]).isdisjoint(set(groups_arr[val_idx])), "Inner val leakage!"

        tr_loader = DataLoader(Subset(dataset, tr_idx.tolist()), batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(Subset(dataset, val_idx.tolist()), batch_size=64, shuffle=False)
        te_loader = DataLoader(Subset(dataset, te_idx.tolist()), batch_size=64, shuffle=False)

        model = make_model(backbone, dataset.centroids, device, mlp_ratio=mlp_ratio, use_compile=use_compile)
        n_params = int(sum(p.numel() for p in model.parameters()))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        criterion = nn.BCEWithLogitsLoss()

        best_val_auc = -1.0
        best_state = copy.deepcopy(model.state_dict())
        best_ep = 0

        for ep in range(1, epochs + 1):
            model.train()
            for x, vm, y in tr_loader:
                x = x.to(device, non_blocking=True)
                vm = vm.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                x_aug, vm_aug = apply_train_augmentations(x, vm, pod_drop_prob=0.20, shift_frames=2, noise_std=0.05)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                    logits = model(x_aug, vm_aug)
                    loss = criterion(logits.float(), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            val_logits, val_y, _ = predict_loader(model, val_loader, device, use_bf16=use_bf16)
            val_auc = float(roc_auc_score(val_y, val_logits))
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = copy.deepcopy(model.state_dict())
                best_ep = ep

        model.load_state_dict(best_state)
        val_logits, val_y, _ = predict_loader(model, val_loader, device, use_bf16=use_bf16)
        cal = LogisticRegression(C=1.0).fit(val_logits.reshape(-1, 1), val_y)

        te_logits, te_y, te_attn = predict_loader(model, te_loader, device, use_bf16=use_bf16)
        te_cal_probs = cal.predict_proba(te_logits.reshape(-1, 1))[:, 1]
        oof_logits[te_idx] = te_logits
        oof_cal_probs[te_idx] = te_cal_probs
        oof_attn[te_idx] = te_attn

        f_auc = float(roc_auc_score(te_y, te_logits))
        f_acc = float(accuracy_score(te_y, te_cal_probs >= 0.5))
        fold_aucs.append(f_auc)
        fold_accs.append(f_acc)
        best_epochs.append(best_ep)
        fold_models.append((copy.deepcopy(best_state), cal, te_idx))
        print(
            f"  [{backbone}] Fold {f}: val_auc={best_val_auc:.4f} (ep {best_ep:2d}) -> test AUC={f_auc:.4f}, Acc={f_acc:.4f}",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = float(time.perf_counter() - t0)

    y_all = dataset.labels.numpy()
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
            d_probs = np.zeros(len(dataset), dtype=np.float64)
            for state, cal, te_idx in fold_models:
                m_eval = make_model(backbone, dataset.centroids, device, mlp_ratio=mlp_ratio)
                m_eval.load_state_dict(state)
                te_loader = DataLoader(Subset(dataset, te_idx.tolist()), batch_size=64, shuffle=False)
                logits, _, _ = predict_loader(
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

    return {
        "backbone": backbone,
        "bf16": use_bf16,
        "n_params": n_params,
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "oof_auc_calibrated": oof_auc_cal,
        "oof_acc_calibrated": oof_acc_cal,
        "best_epochs": best_epochs,
        "ses1_ses2_pearson_r": pearson_r,
        "ses1_ses2_icc": icc_val,
        "pod_dropout_stress_test": dropout_curve,
        "mean_temporal_attention": oof_attn.mean(axis=0).tolist(),
        "elapsed_seconds": elapsed,
        "seconds_per_epoch": elapsed / (5 * epochs),
    }


def benchmark_temporal_scaling(
    device: torch.device,
    use_bf16: bool = True,
    backbones: tuple[str, ...] = ("hydra", "transformer"),
    mlp_ratio: float = 2.0,
) -> list[dict]:
    """Microbenchmark forward+backward speed and peak VRAM across T."""
    configs = [(32, 106), (16, 256), (8, 512), (4, 1024)]
    rows = []
    for B, T in configs:
        entry = {"B": B, "T": T}
        for backbone in backbones:
            layers = nn.ModuleList(
                [
                    HydraBlock(d_model=128, d_state=16, headdim=32, expand=2, conv_kernel=5, dropout=0.1)
                    if backbone == "hydra"
                    else TransformerBlock(d_model=128, n_heads=4, mlp_ratio=mlp_ratio, dropout=0.1)
                    for _ in range(4)
                ]
            ).to(device)
            x = torch.randn(B, T, 128, device=device, requires_grad=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            # Warmup
            for _ in range(10):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                    y = x
                    for lyr in layers:
                        y = lyr(y)
                    loss = y.pow(2).mean()
                loss.backward()
                layers.zero_grad(set_to_none=True)
                x.grad = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                    y = x
                    for lyr in layers:
                        y = lyr(y)
                    loss = y.pow(2).mean()
                loss.backward()
                layers.zero_grad(set_to_none=True)
                x.grad = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_step = ((time.perf_counter() - t0) / 30.0) * 1000.0
            vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
            entry[f"{backbone}_ms_per_step"] = round(ms_step, 2)
            entry[f"{backbone}_peak_vram_mb"] = round(vram_mb, 1)
        rows.append(entry)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal-key", choices=["ts_filt", "ts_hp"], default="ts_filt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on NVIDIA CUDA, off on ROCm)")
    parser.add_argument("--only-matched-transformer", action="store_true")
    parser.add_argument("--matched-mlp-ratio", type=float, default=4.145)
    args = parser.parse_args()

    use_bf16 = not args.no_bf16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Ablation on device={device} ({gpu_name}), bf16={use_bf16}, signal={args.signal_key}", flush=True)

    with open(FOLDS_PATH) as f:
        sub_to_fold = json.load(f)

    ds = MultiDepthAudioDataset(CACHE_DIR, META_PATH, signal_key=args.signal_key)

    if args.only_matched_transformer:
        with open(RESULTS_PATH) as f:
            out = json.load(f)
        print(f"\n=== Running Option A: Param-Matched Transformer (mlp_ratio={args.matched_mlp_ratio}) ===", flush=True)
        matched_res = train_backbone(
            "transformer", ds, sub_to_fold, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            mlp_ratio=args.matched_mlp_ratio, use_bf16=use_bf16,
        )
        matched_scaling = benchmark_temporal_scaling(
            device, use_bf16=use_bf16, backbones=("transformer",), mlp_ratio=args.matched_mlp_ratio
        )
        out["transformer_matched"] = matched_res
        out["scaling_transformer_matched"] = matched_scaling
        with open(RESULTS_PATH, "w") as f:
            json.dump(out, f, indent=2)
        print(
            f"\n=> transformer_matched ({matched_res['n_params']} params): "
            f"Fold AUC={matched_res['fold_auc_mean']:.4f}±{matched_res['fold_auc_std']:.4f}, "
            f"OOF AUC={matched_res['oof_auc_calibrated']:.4f}, Acc={matched_res['oof_acc_calibrated']:.4f}, "
            f"Day1-2 ICC={matched_res['ses1_ses2_icc']:.3f}, {matched_res['elapsed_seconds']:.1f}s",
            flush=True,
        )
        return
    hydra_res = train_backbone(
        "hydra", ds, sub_to_fold, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        use_bf16=use_bf16, use_compile=args.compile,
    )
    trans_res = train_backbone(
        "transformer", ds, sub_to_fold, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        use_bf16=use_bf16, use_compile=args.compile,
    )

    print("\n=== Sequence Scaling Microbenchmark (4 temporal layers, d_model=128, bfloat16) ===", flush=True)
    scaling = benchmark_temporal_scaling(device, use_bf16=use_bf16)
    for row in scaling:
        print(
            f"  B={row['B']:2d}, T={row['T']:4d} | Hydra: {row['hydra_ms_per_step']:6.2f} ms ({row['hydra_peak_vram_mb']:6.1f} MB) "
            f"| Transformer: {row['transformer_ms_per_step']:6.2f} ms ({row['transformer_peak_vram_mb']:6.1f} MB)",
            flush=True,
        )

    out = {
        "device": gpu_name,
        "signal_key": args.signal_key,
        "bf16": use_bf16,
        "hydra": hydra_res,
        "transformer": trans_res,
        "scaling_benchmark": scaling,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved ablation results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
