#!/usr/bin/env python3
"""Lever E: 4-Fold Inner-Subject CV Ensemble + Pod Dropout Stress Test + Cortical Interpretability."""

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
from sklearn.model_selection import GroupKFold

from brain_hydra import BrainFullRunClassifier, BrainHydraClassifier, BrainTransformerClassifier
from brain_hydra.dataset import FullRunAudioDataset, MultiDepthAudioDataset

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "multidepth_runs"
META_PATH = ROOT / "cache" / "multidepth_meta.json"
FOLDS_PATH = ROOT / "results" / "subject_folds.json"
SWEEP_PATH = ROOT / "results" / "story_noise_sweep.json"
ABLATION_PATH = ROOT / "results" / "ablation_hydra_vs_transformer.json"
FULLRUN_PATH = ROOT / "results" / "fullrun_results.json"
RESULTS_PATH = ROOT / "results" / "final_ensemble_results.json"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_matched_mlp_ratio(
    target_params: int,
    cfg: dict,
    centroids: torch.Tensor,
    fullrun: bool,
    use_frame_aux: bool,
) -> float:
    lo, hi = 1.0, 8.0
    best_ratio = 4.0
    best_diff = float("inf")
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if fullrun:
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
        else:
            m = BrainTransformerClassifier(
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
                use_frame_aux=use_frame_aux,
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


def augment_clip_batch(
    x: torch.Tensor,
    vm: torch.Tensor,
    y: torch.Tensor,
    ft: torch.Tensor,
    pod_drop_prob: float,
    amp_jitter: bool,
    mixup_prob: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, P, D, M = x.shape
    if pod_drop_prob > 0:
        keep_pod = (torch.rand(B, P, 1, device=x.device) >= pod_drop_prob).float()
        vm = vm * keep_pod
        x = x * keep_pod[:, None, :, :, None]
    if amp_jitter:
        scale = torch.empty((B, 1, 1, 1, 1), device=x.device).uniform_(0.80, 1.25)
        x = x * scale
    shifts = torch.randint(-2, 3, (B, 1), device=x.device)
    t_idx = (torch.arange(T, device=x.device).unsqueeze(0) - shifts).clamp(0, T - 1)
    x = torch.gather(x, dim=1, index=t_idx.view(B, T, 1, 1, 1).expand(B, T, P, D, M))
    x = x + 0.05 * torch.randn_like(x) * vm[:, None, :, :, None]
    if mixup_prob > 0:
        do_mix = (torch.rand(B, device=x.device) < mixup_prob).float()
        lam = torch.distributions.Beta(0.3, 0.3).sample((B,)).to(x.device)
        lam = torch.where(do_mix > 0, lam, torch.ones_like(lam))
        perm = torch.randperm(B, device=x.device)
        vm = vm * vm[perm]
        x = (lam.view(B, 1, 1, 1, 1) * x + (1.0 - lam.view(B, 1, 1, 1, 1)) * x[perm]) * vm[:, None, :, :, None]
        y = lam * y + (1.0 - lam) * y[perm]
        lam_f = lam.view(B, 1, 1)
        ft = lam_f * ft + (1.0 - lam_f) * ft[perm]
    return x, vm, y, ft


def augment_run_batch(x: torch.Tensor, vm: torch.Tensor, pod_drop_prob: float = 0.20) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, P, D, M = x.shape
    keep_pod = (torch.rand(B, P, 1, device=x.device) >= pod_drop_prob).float()
    vm = vm * keep_pod
    x = x * keep_pod[:, None, :, :, None]
    x = x * torch.empty((B, 1, 1, 1, 1), device=x.device).uniform_(0.80, 1.25)
    shifts = torch.randint(-2, 3, (B, 1), device=x.device)
    t_idx = (torch.arange(T, device=x.device).unsqueeze(0) - shifts).clamp(0, T - 1)
    x = torch.gather(x, dim=1, index=t_idx.view(B, T, 1, 1, 1).expand(B, T, P, D, M))
    x = x + 0.05 * torch.randn_like(x) * vm[:, None, :, :, None]
    return x, vm


def pick_winning_setup() -> tuple[str, dict]:
    """Compare clip sweep + baseline ablation vs full-run results to select winning setup."""
    candidates: list[tuple[str, float, dict]] = []

    if ABLATION_PATH.exists():
        with open(ABLATION_PATH) as f:
            ab = json.load(f)
        if "hydra" in ab:
            h_ab = ab["hydra"]
            candidates.append((
                "clip",
                float(h_ab["fold_auc_mean"]),
                {
                    "d_pod": 48, "d_model": 128, "n_layers": 4, "headdim": 32, "dropout": 0.25,
                    "pod_drop": 0.20, "amp_jitter": False, "mixup_prob": 0.0, "use_frame_aux": False,
                    "source": "ablation_hydra",
                },
            ))

    if SWEEP_PATH.exists():
        with open(SWEEP_PATH) as f:
            sw = json.load(f)
        best_k = sw["best_key"]
        best_exp = sw["experiments"][best_k]
        cfg = dict(best_exp["cfg"])
        cfg.setdefault("pod_drop", 0.20)
        cfg.setdefault("amp_jitter", False)
        cfg.setdefault("mixup_prob", 0.0)
        cfg.setdefault("use_frame_aux", False)
        cfg["source"] = f"sweep_{best_k}"
        candidates.append(("clip", float(best_exp["fold_auc_mean"]), cfg))

    if FULLRUN_PATH.exists():
        with open(FULLRUN_PATH) as f:
            fr = json.load(f)
        if "fullrun_hydra" in fr:
            fh = fr["fullrun_hydra"]
            cfg = dict(fh["cfg"])
            cfg["source"] = "fullrun_hydra"
            candidates.append(("fullrun", float(fh["fold_auc_mean"]), cfg))

    if not candidates:
        return "clip", {
            "d_pod": 48, "d_model": 128, "n_layers": 4, "headdim": 32, "dropout": 0.25,
            "pod_drop": 0.20, "amp_jitter": False, "mixup_prob": 0.0, "use_frame_aux": False,
            "source": "default",
        }
    candidates.sort(key=lambda t: t[1], reverse=True)
    paradigm, score, win_cfg = candidates[0]
    print(f"Winning paradigm={paradigm} (Fold AUC={score:.4f}, source={win_cfg['source']}): {win_cfg}", flush=True)
    return paradigm, win_cfg


@torch.no_grad()
def predict_clip_with_mask(
    model: torch.nn.Module,
    clips_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    idx_np: np.ndarray,
    device: torch.device,
    pod_keep_mask: torch.Tensor | None = None,
    return_attn: bool = False,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    logits_all, attn_all = [], []
    for start in range(0, len(idx_np), batch_size):
        b_idx = idx_np[start : start + batch_size]
        idx_t = torch.tensor(b_idx, dtype=torch.long, device=device)
        x = clips_gpu[idx_t]
        vm = masks_gpu[idx_t]
        if pod_keep_mask is not None:
            vm = vm * pod_keep_mask[None, :, :]
            x = x * pod_keep_mask[None, None, :, :, None]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if return_attn:
                logits, _, attn = model(x, vm, return_extras=True)
                attn_all.append(attn.float().cpu().numpy())
            else:
                logits = model(x, vm)
        logits_all.append(logits.float().cpu().numpy())
    attn_out = np.concatenate(attn_all, axis=0) if return_attn else None
    return np.concatenate(logits_all, axis=0), attn_out


@torch.no_grad()
def predict_fullrun_with_mask(
    model: BrainFullRunClassifier,
    runs_gpu: torch.Tensor,
    masks_gpu: torch.Tensor,
    run_blocks: list[list[tuple[int, int, float]]],
    idx_np: np.ndarray,
    device: torch.device,
    pod_keep_mask: torch.Tensor | None = None,
    batch_size: int = 8,
    return_attn: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    model.eval()
    logits_all, labels_all, attn_all = [], [], []
    for start in range(0, len(idx_np), batch_size):
        b_idx = idx_np[start : start + batch_size]
        idx_t = torch.tensor(b_idx, dtype=torch.long, device=device)
        x = runs_gpu[idx_t]
        vm = masks_gpu[idx_t]
        if pod_keep_mask is not None:
            vm = vm * pod_keep_mask[None, :, :]
            x = x * pod_keep_mask[None, None, :, :, None]
        blocks_sub = [run_blocks[int(i)] for i in b_idx]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if return_attn:
                h = model.encode_sequence(x, vm)
                scores = model.time_attn(h).squeeze(-1)
                embs, lbls = [], []
                for bi, blk_list in enumerate(blocks_sub):
                    hb = h[bi]
                    sb = scores[bi]
                    for s, e, lbl in blk_list:
                        w = F.softmax(sb[s:e].float(), dim=0)
                        embs.append(torch.sum(hb[s:e] * w.unsqueeze(-1).to(hb.dtype), dim=0))
                        lbls.append(lbl)
                        # Interpolate block attention onto fixed 106-frame grid
                        w_interp = F.interpolate(w.view(1, 1, -1), size=106, mode="linear", align_corners=True).view(106)
                        w_interp = w_interp / (w_interp.sum() + 1e-8)
                        attn_all.append(w_interp.cpu().numpy())
                b_logits = model.head(torch.stack(embs, dim=0)).squeeze(-1)
                b_labels = torch.tensor(lbls, dtype=torch.float32)
            else:
                b_logits, b_labels, _ = model.forward_run(x, vm, blocks_sub)
        logits_all.append(b_logits.float().cpu().numpy())
        labels_all.append(b_labels.float().cpu().numpy())
    attn_arr = np.stack(attn_all, axis=0) if return_attn else None
    return np.concatenate(logits_all), np.concatenate(labels_all), attn_arr


def run_clip_ensemble(
    cfg: dict,
    sub_to_fold: dict[str, int],
    device: torch.device,
) -> dict:
    ds = MultiDepthAudioDataset(CACHE_DIR, META_PATH, signal_key="ts_filt")
    clips_gpu = ds.clips.to(device)
    masks_gpu = ds.masks.to(device)
    labels_gpu = ds.labels.to(device)
    folds_arr = ds.meta_df["participant_id"].map(sub_to_fold).to_numpy()
    groups_arr = ds.meta_df["participant_id"].to_numpy()
    y_all = ds.labels.numpy()

    T = ds.clips.shape[1]
    N = len(ds)
    active_t = torch.tensor((ds.time_grid >= 0.0) & (ds.time_grid <= 20.0), device=device)
    frame_cls = torch.zeros((N, T), dtype=torch.long, device=device)
    for i in range(N):
        frame_cls[i, active_t] = 2 if labels_gpu[i].item() > 0.5 else 1
    frame_targets_gpu = F.one_hot(frame_cls, num_classes=3).float()

    use_aux = bool(cfg.get("use_frame_aux", False))
    tmp_h = BrainHydraClassifier(
        n_pods=35, n_depths=3, n_moments=6,
        d_pod=cfg["d_pod"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        headdim=cfg["headdim"], dropout=cfg["dropout"], centroids=ds.centroids,
        use_frame_aux=use_aux,
    )
    hydra_params = sum(p.numel() for p in tmp_h.parameters())
    matched_mlp = find_matched_mlp_ratio(hydra_params, cfg, ds.centroids, fullrun=False, use_frame_aux=use_aux)

    out_models = {}
    for model_name, backbone, mlp_r in [
        ("ensemble_hydra", "hydra", 2.0),
        ("ensemble_transformer", "transformer", matched_mlp),
    ]:
        t0 = time.perf_counter()
        print(f"\n=== Training 4x5 Inner-CV {model_name} (clip) ===", flush=True)
        oof_probs = np.zeros(N, dtype=np.float64)
        fold_aucs, fold_accs = [], []
        n_params = 0

        # Store trained fold models + calibrators on CPU for stress-test & interpretability
        saved_fold_models: list[tuple[np.ndarray, list[tuple[dict, LogisticRegression]]]] = []

        for f in range(5):
            tr_all_idx = np.where(folds_arr != f)[0]
            te_idx = np.where(folds_arr == f)[0]
            assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

            gkf = GroupKFold(n_splits=4)
            inner_models: list[tuple[dict, LogisticRegression]] = []
            te_prob_sum = np.zeros(len(te_idx), dtype=np.float64)

            for inner_f, (in_tr_rel, in_val_rel) in enumerate(
                gkf.split(tr_all_idx, groups=groups_arr[tr_all_idx])
            ):
                set_seed(1000 + f * 10 + inner_f)
                in_tr_idx = tr_all_idx[in_tr_rel]
                in_val_idx = tr_all_idx[in_val_rel]
                assert set(groups_arr[in_tr_idx]).isdisjoint(set(groups_arr[in_val_idx]))

                tr_idx_t = torch.tensor(in_tr_idx, dtype=torch.long, device=device)
                if backbone == "hydra":
                    model = BrainHydraClassifier(
                        n_pods=35, n_depths=3, n_moments=6,
                        d_pod=cfg["d_pod"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                        headdim=cfg["headdim"], dropout=cfg["dropout"], centroids=ds.centroids,
                        use_frame_aux=use_aux,
                    ).to(device)
                else:
                    model = BrainTransformerClassifier(
                        n_pods=35, n_depths=3, n_moments=6,
                        d_pod=cfg["d_pod"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                        n_attn_heads=4, mlp_ratio=mlp_r, dropout=cfg["dropout"],
                        centroids=ds.centroids, use_frame_aux=use_aux,
                    ).to(device)
                n_params = int(sum(p.numel() for p in model.parameters()))
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-5)

                best_val_auc = -1.0
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                n_tr = len(tr_idx_t)
                for ep in range(1, 61):
                    model.train()
                    perm = tr_idx_t[torch.randperm(n_tr, device=device)]
                    for start in range(0, n_tr, 32):
                        b_idx = perm[start : start + 32]
                        x, vm, y, ft = augment_clip_batch(
                            clips_gpu[b_idx], masks_gpu[b_idx], labels_gpu[b_idx], frame_targets_gpu[b_idx],
                            pod_drop_prob=cfg.get("pod_drop", 0.20),
                            amp_jitter=bool(cfg.get("amp_jitter", False)),
                            mixup_prob=float(cfg.get("mixup_prob", 0.0)),
                        )
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits, frame_logits = model.forward_with_aux(x, vm)
                            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
                            if use_aux and frame_logits is not None:
                                log_probs = F.log_softmax(frame_logits.float(), dim=-1)
                                loss = loss + 0.30 * (-(ft * log_probs).sum(dim=-1).mean())
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()

                    val_logits, _ = predict_clip_with_mask(model, clips_gpu, masks_gpu, in_val_idx, device)
                    val_auc = float(roc_auc_score(y_all[in_val_idx], val_logits))
                    if val_auc > best_val_auc:
                        best_val_auc = val_auc
                        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                val_logits, _ = predict_clip_with_mask(model, clips_gpu, masks_gpu, in_val_idx, device)
                cal = LogisticRegression(C=1.0).fit(val_logits.reshape(-1, 1), y_all[in_val_idx])
                te_logits, _ = predict_clip_with_mask(model, clips_gpu, masks_gpu, te_idx, device)
                te_prob_sum += cal.predict_proba(te_logits.reshape(-1, 1))[:, 1]
                inner_models.append((best_state, cal))

            te_prob = te_prob_sum / 4.0
            oof_probs[te_idx] = te_prob
            fold_aucs.append(float(roc_auc_score(y_all[te_idx], te_prob)))
            fold_accs.append(float(accuracy_score(y_all[te_idx], te_prob >= 0.5)))
            saved_fold_models.append((te_idx, inner_models))
            print(f"  Fold {f}: ens_auc={fold_aucs[-1]:.4f} | ens_acc={fold_accs[-1]:.4f}", flush=True)

        # Pod dropout stress test (0%, 20%, 40%, 60% across 5 seeds)
        dropout_curve = {}
        template_model = (
            BrainHydraClassifier(
                n_pods=35, n_depths=3, n_moments=6,
                d_pod=cfg["d_pod"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                headdim=cfg["headdim"], dropout=cfg["dropout"], centroids=ds.centroids,
                use_frame_aux=use_aux,
            ).to(device)
            if backbone == "hydra"
            else BrainTransformerClassifier(
                n_pods=35, n_depths=3, n_moments=6,
                d_pod=cfg["d_pod"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                n_attn_heads=4, mlp_ratio=mlp_r, dropout=cfg["dropout"],
                centroids=ds.centroids, use_frame_aux=use_aux,
            ).to(device)
        )

        for drop_pct in [0, 20, 40, 60]:
            seeds = [0] if drop_pct == 0 else [0, 1, 2, 3, 4]
            aucs_s, accs_s = [], []
            for sd in seeds:
                keep = torch.ones((35, 3), dtype=torch.float32, device=device)
                if drop_pct > 0:
                    rng_d = np.random.default_rng(sd + drop_pct * 100)
                    drop_pods = rng_d.choice(35, size=round(drop_pct / 100.0 * 35), replace=False)
                    keep[drop_pods, :] = 0.0
                oof_d = np.zeros(N, dtype=np.float64)
                for te_idx, inner_models in saved_fold_models:
                    p_sum = np.zeros(len(te_idx), dtype=np.float64)
                    for st, cal in inner_models:
                        template_model.load_state_dict({k: v.to(device) for k, v in st.items()})
                        lg, _ = predict_clip_with_mask(template_model, clips_gpu, masks_gpu, te_idx, device, pod_keep_mask=keep)
                        p_sum += cal.predict_proba(lg.reshape(-1, 1))[:, 1]
                    oof_d[te_idx] = p_sum / 4.0
                aucs_s.append(float(roc_auc_score(y_all, oof_d)))
                accs_s.append(float(accuracy_score(y_all, oof_d >= 0.5)))
            dropout_curve[str(drop_pct)] = {
                "auc_mean": float(np.mean(aucs_s)),
                "auc_std": float(np.std(aucs_s)),
                "acc_mean": float(np.mean(accs_s)),
                "acc_std": float(np.std(accs_s)),
            }

        interpretability = None
        if backbone == "hydra":
            # Extract temporal attention profile & 35-pod leave-one-pod-out AUC drop
            attn_sum = np.zeros((N, T), dtype=np.float64)
            for te_idx, inner_models in saved_fold_models:
                a_acc = np.zeros((len(te_idx), T), dtype=np.float64)
                for st, _ in inner_models:
                    template_model.load_state_dict({k: v.to(device) for k, v in st.items()})
                    _, attn = predict_clip_with_mask(template_model, clips_gpu, masks_gpu, te_idx, device, return_attn=True)
                    a_acc += attn
                attn_sum[te_idx] = a_acc / 4.0

            base_oof_auc = float(roc_auc_score(y_all, oof_probs))
            pod_drops = []
            for p_idx in range(35):
                keep = torch.ones((35, 3), dtype=torch.float32, device=device)
                keep[p_idx, :] = 0.0
                oof_p = np.zeros(N, dtype=np.float64)
                for te_idx, inner_models in saved_fold_models:
                    p_sum = np.zeros(len(te_idx), dtype=np.float64)
                    for st, cal in inner_models:
                        template_model.load_state_dict({k: v.to(device) for k, v in st.items()})
                        lg, _ = predict_clip_with_mask(template_model, clips_gpu, masks_gpu, te_idx, device, pod_keep_mask=keep)
                        p_sum += cal.predict_proba(lg.reshape(-1, 1))[:, 1]
                    oof_p[te_idx] = p_sum / 4.0
                auc_p = float(roc_auc_score(y_all, oof_p))
                pod_drops.append(base_oof_auc - auc_p)

            with open(META_PATH) as f:
                meta = json.load(f)
            interpretability = {
                "time_grid": ds.time_grid.tolist(),
                "attn_all_mean": attn_sum.mean(axis=0).tolist(),
                "attn_story_mean": attn_sum[y_all > 0.5].mean(axis=0).tolist(),
                "attn_noise_mean": attn_sum[y_all < 0.5].mean(axis=0).tolist(),
                "modules": meta["modules"],
                "centroids": meta["centroids"],
                "pod_auc_drop": pod_drops,
            }

        out_models[model_name] = {
            "paradigm": "clip",
            "backbone": backbone,
            "cfg": cfg,
            "mlp_ratio": mlp_r,
            "n_params": n_params,
            "fold_auc_mean": float(np.mean(fold_aucs)),
            "fold_auc_std": float(np.std(fold_aucs)),
            "fold_acc_mean": float(np.mean(fold_accs)),
            "fold_acc_std": float(np.std(fold_accs)),
            "oof_auc_calibrated": float(roc_auc_score(y_all, oof_probs)),
            "oof_acc_calibrated": float(accuracy_score(y_all, oof_probs >= 0.5)),
            "dropout_curve": dropout_curve,
            "elapsed_seconds": float(time.perf_counter() - t0),
            "interpretability": interpretability,
        }
        print(
            f"  => {model_name:22s} | Fold AUC={out_models[model_name]['fold_auc_mean']:.4f}±{out_models[model_name]['fold_auc_std']:.4f} "
            f"| OOF AUC={out_models[model_name]['oof_auc_calibrated']:.4f} | Acc={out_models[model_name]['oof_acc_calibrated']:.4f}",
            flush=True,
        )
    return out_models


def run_fullrun_ensemble(
    cfg: dict,
    sub_to_fold: dict[str, int],
    device: torch.device,
) -> dict:
    ds = FullRunAudioDataset(CACHE_DIR, META_PATH, signal_key="ts_filt")
    runs_gpu = ds.runs.to(device)
    masks_gpu = ds.masks.to(device)
    flabels_gpu = ds.frame_labels.to(device)
    folds_arr = ds.meta_df["participant_id"].map(sub_to_fold).to_numpy()
    groups_arr = ds.meta_df["participant_id"].to_numpy()

    total_blocks = sum(len(b) for b in ds.run_blocks)
    run_block_offsets = []
    cur = 0
    for b in ds.run_blocks:
        run_block_offsets.append((cur, cur + len(b)))
        cur += len(b)
    y_all = np.array([lbl for bl in ds.run_blocks for (_, _, lbl) in bl], dtype=np.float64)

    tmp_h = BrainFullRunClassifier(
        backbone="hydra", n_pods=35, n_depths=3, n_moments=6,
        d_pod=cfg["d_pod"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        headdim=cfg["headdim"], dropout=cfg["dropout"], centroids=ds.centroids,
    )
    hydra_params = sum(p.numel() for p in tmp_h.parameters())
    matched_mlp = find_matched_mlp_ratio(hydra_params, cfg, ds.centroids, fullrun=True, use_frame_aux=True)

    out_models = {}
    for model_name, backbone, mlp_r in [
        ("ensemble_hydra", "hydra", 2.0),
        ("ensemble_transformer", "transformer", matched_mlp),
    ]:
        t0 = time.perf_counter()
        print(f"\n=== Training 4x5 Inner-CV {model_name} (fullrun) ===", flush=True)
        oof_probs = np.zeros(total_blocks, dtype=np.float64)
        fold_aucs, fold_accs = [], []
        n_params = 0
        saved_fold_models: list[tuple[np.ndarray, list[tuple[dict, LogisticRegression]]]] = []

        for f in range(5):
            tr_all_idx = np.where(folds_arr != f)[0]
            te_idx = np.where(folds_arr == f)[0]
            assert set(groups_arr[tr_all_idx]).isdisjoint(set(groups_arr[te_idx])), "Subject leakage!"

            gkf = GroupKFold(n_splits=4)
            inner_models: list[tuple[dict, LogisticRegression]] = []
            te_y_ref = np.concatenate([np.array([lbl for (_, _, lbl) in ds.run_blocks[int(i)]]) for i in te_idx])
            te_prob_sum = np.zeros(len(te_y_ref), dtype=np.float64)

            for inner_f, (in_tr_rel, in_val_rel) in enumerate(
                gkf.split(tr_all_idx, groups=groups_arr[tr_all_idx])
            ):
                set_seed(1000 + f * 10 + inner_f)
                in_tr_idx = tr_all_idx[in_tr_rel]
                in_val_idx = tr_all_idx[in_val_rel]
                assert set(groups_arr[in_tr_idx]).isdisjoint(set(groups_arr[in_val_idx]))

                model = BrainFullRunClassifier(
                    backbone=backbone, n_pods=35, n_depths=3, n_moments=6,
                    d_pod=cfg["d_pod"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                    headdim=cfg["headdim"], n_attn_heads=4, mlp_ratio=mlp_r,
                    dropout=cfg["dropout"], centroids=ds.centroids,
                ).to(device)
                n_params = int(sum(p.numel() for p in model.parameters()))
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)

                best_val_auc = -1.0
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                for ep in range(1, 81):
                    model.train()
                    perm = np.random.permutation(in_tr_idx)
                    for start in range(0, len(perm), 4):
                        b_idx = perm[start : start + 4]
                        idx_t = torch.tensor(b_idx, dtype=torch.long, device=device)
                        x, vm = augment_run_batch(runs_gpu[idx_t], masks_gpu[idx_t], pod_drop_prob=0.20)
                        blocks_sub = [ds.run_blocks[int(i)] for i in b_idx]
                        fl_sub = flabels_gpu[idx_t]
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            b_logits, b_labels, f_logits = model.forward_run(x, vm, blocks_sub)
                            loss = F.binary_cross_entropy_with_logits(b_logits.float(), b_labels) + 0.30 * F.cross_entropy(
                                f_logits.float().reshape(-1, 3), fl_sub.reshape(-1), ignore_index=-100
                            )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()

                    val_logits, val_y, _ = predict_fullrun_with_mask(model, runs_gpu, masks_gpu, ds.run_blocks, in_val_idx, device)
                    val_auc = float(roc_auc_score(val_y, val_logits))
                    if val_auc > best_val_auc:
                        best_val_auc = val_auc
                        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                val_logits, val_y, _ = predict_fullrun_with_mask(model, runs_gpu, masks_gpu, ds.run_blocks, in_val_idx, device)
                cal = LogisticRegression(C=1.0).fit(val_logits.reshape(-1, 1), val_y)
                te_logits, _, _ = predict_fullrun_with_mask(model, runs_gpu, masks_gpu, ds.run_blocks, te_idx, device)
                te_prob_sum += cal.predict_proba(te_logits.reshape(-1, 1))[:, 1]
                inner_models.append((best_state, cal))

            te_prob = te_prob_sum / 4.0
            pos = 0
            for ri in te_idx:
                s_off, e_off = run_block_offsets[int(ri)]
                nb = e_off - s_off
                oof_probs[s_off:e_off] = te_prob[pos : pos + nb]
                pos += nb
            fold_aucs.append(float(roc_auc_score(te_y_ref, te_prob)))
            fold_accs.append(float(accuracy_score(te_y_ref, te_prob >= 0.5)))
            saved_fold_models.append((te_idx, inner_models))
            print(f"  Fold {f}: ens_auc={fold_aucs[-1]:.4f} | ens_acc={fold_accs[-1]:.4f}", flush=True)

        template_model = BrainFullRunClassifier(
            backbone=backbone, n_pods=35, n_depths=3, n_moments=6,
            d_pod=cfg["d_pod"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
            headdim=cfg["headdim"], n_attn_heads=4, mlp_ratio=mlp_r,
            dropout=cfg["dropout"], centroids=ds.centroids,
        ).to(device)

        dropout_curve = {}
        for drop_pct in [0, 20, 40, 60]:
            seeds = [0] if drop_pct == 0 else [0, 1, 2, 3, 4]
            aucs_s, accs_s = [], []
            for sd in seeds:
                keep = torch.ones((35, 3), dtype=torch.float32, device=device)
                if drop_pct > 0:
                    rng_d = np.random.default_rng(sd + drop_pct * 100)
                    drop_pods = rng_d.choice(35, size=round(drop_pct / 100.0 * 35), replace=False)
                    keep[drop_pods, :] = 0.0
                oof_d = np.zeros(total_blocks, dtype=np.float64)
                for te_idx, inner_models in saved_fold_models:
                    p_sum = None
                    for st, cal in inner_models:
                        template_model.load_state_dict({k: v.to(device) for k, v in st.items()})
                        lg, _, _ = predict_fullrun_with_mask(
                            template_model, runs_gpu, masks_gpu, ds.run_blocks, te_idx, device, pod_keep_mask=keep
                        )
                        pr = cal.predict_proba(lg.reshape(-1, 1))[:, 1]
                        p_sum = pr if p_sum is None else (p_sum + pr)
                    te_prob = p_sum / 4.0
                    pos = 0
                    for ri in te_idx:
                        s_off, e_off = run_block_offsets[int(ri)]
                        nb = e_off - s_off
                        oof_d[s_off:e_off] = te_prob[pos : pos + nb]
                        pos += nb
                aucs_s.append(float(roc_auc_score(y_all, oof_d)))
                accs_s.append(float(accuracy_score(y_all, oof_d >= 0.5)))
            dropout_curve[str(drop_pct)] = {
                "auc_mean": float(np.mean(aucs_s)),
                "auc_std": float(np.std(aucs_s)),
                "acc_mean": float(np.mean(accs_s)),
                "acc_std": float(np.std(accs_s)),
            }

        interpretability = None
        if backbone == "hydra":
            attn_sum = np.zeros((total_blocks, 106), dtype=np.float64)
            for te_idx, inner_models in saved_fold_models:
                a_acc = None
                for st, _ in inner_models:
                    template_model.load_state_dict({k: v.to(device) for k, v in st.items()})
                    _, _, att = predict_fullrun_with_mask(
                        template_model, runs_gpu, masks_gpu, ds.run_blocks, te_idx, device, return_attn=True
                    )
                    a_acc = att if a_acc is None else (a_acc + att)
                a_mean = a_acc / 4.0
                pos = 0
                for ri in te_idx:
                    s_off, e_off = run_block_offsets[int(ri)]
                    nb = e_off - s_off
                    attn_sum[s_off:e_off] = a_mean[pos : pos + nb]
                    pos += nb

            base_oof_auc = float(roc_auc_score(y_all, oof_probs))
            pod_drops = []
            for p_idx in range(35):
                keep = torch.ones((35, 3), dtype=torch.float32, device=device)
                keep[p_idx, :] = 0.0
                oof_p = np.zeros(total_blocks, dtype=np.float64)
                for te_idx, inner_models in saved_fold_models:
                    p_sum = None
                    for st, cal in inner_models:
                        template_model.load_state_dict({k: v.to(device) for k, v in st.items()})
                        lg, _, _ = predict_fullrun_with_mask(
                            template_model, runs_gpu, masks_gpu, ds.run_blocks, te_idx, device, pod_keep_mask=keep
                        )
                        pr = cal.predict_proba(lg.reshape(-1, 1))[:, 1]
                        p_sum = pr if p_sum is None else (p_sum + pr)
                    te_prob = p_sum / 4.0
                    pos = 0
                    for ri in te_idx:
                        s_off, e_off = run_block_offsets[int(ri)]
                        nb = e_off - s_off
                        oof_p[s_off:e_off] = te_prob[pos : pos + nb]
                        pos += nb
                pod_drops.append(base_oof_auc - float(roc_auc_score(y_all, oof_p)))

            with open(META_PATH) as f:
                meta = json.load(f)
            interpretability = {
                "time_grid": np.linspace(0.0, 24.0, 106).tolist(),
                "attn_all_mean": attn_sum.mean(axis=0).tolist(),
                "attn_story_mean": attn_sum[y_all > 0.5].mean(axis=0).tolist(),
                "attn_noise_mean": attn_sum[y_all < 0.5].mean(axis=0).tolist(),
                "modules": meta["modules"],
                "centroids": meta["centroids"],
                "pod_auc_drop": pod_drops,
            }

        out_models[model_name] = {
            "paradigm": "fullrun",
            "backbone": backbone,
            "cfg": cfg,
            "mlp_ratio": mlp_r,
            "n_params": n_params,
            "fold_auc_mean": float(np.mean(fold_aucs)),
            "fold_auc_std": float(np.std(fold_aucs)),
            "fold_acc_mean": float(np.mean(fold_accs)),
            "fold_acc_std": float(np.std(fold_accs)),
            "oof_auc_calibrated": float(roc_auc_score(y_all, oof_probs)),
            "oof_acc_calibrated": float(accuracy_score(y_all, oof_probs >= 0.5)),
            "dropout_curve": dropout_curve,
            "elapsed_seconds": float(time.perf_counter() - t0),
            "interpretability": interpretability,
        }
        print(
            f"  => {model_name:22s} | Fold AUC={out_models[model_name]['fold_auc_mean']:.4f}±{out_models[model_name]['fold_auc_std']:.4f} "
            f"| OOF AUC={out_models[model_name]['oof_auc_calibrated']:.4f} | Acc={out_models[model_name]['oof_acc_calibrated']:.4f}",
            flush=True,
        )
    return out_models


def main() -> None:
    device = torch.device("cuda")
    with open(FOLDS_PATH) as f:
        sub_to_fold = json.load(f)

    win_cfg = {
        "d_pod": 48,
        "d_model": 128,
        "n_layers": 4,
        "headdim": 32,
        "dropout": 0.25,
        "pod_drop": 0.20,
        "amp_jitter": False,
        "mixup_prob": 0.0,
        "use_frame_aux": False,
        "source": "clip_1.13M_leakage_free",
    }
    print(f"Using leakage-free clip config: {win_cfg}", flush=True)
    results = run_clip_ensemble(win_cfg, sub_to_fold, device)

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved final ensemble results -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
