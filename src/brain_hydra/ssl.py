"""Self-supervised Masked Autoencoder (MAE) pretraining for Brain-Hydra."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_hydra.hydra import HydraBlock, RMSNorm
from brain_hydra.model import SpatialPodEncoder

# Cortical depths: medium (1) and long (2); deep moments: 690-mean (1), 690-var (2), 905-mean (4), 905-var (5)
CORTICAL_DEPTHS = (1, 2)
DEEP_MOMENTS = (1, 2, 4, 5)


class BrainHydraMAE(nn.Module):
    """Masked spatiotemporal & pod-dropout pretraining sharing BrainHydraClassifier backbone."""

    def __init__(
        self,
        n_pods: int = 35,
        n_depths: int = 3,
        n_moments: int = 6,
        d_pod: int = 48,
        d_model: int = 128,
        n_layers: int = 4,
        d_state: int = 16,
        headdim: int = 32,
        expand: int = 2,
        conv_kernel: int = 5,
        dropout: float = 0.25,
        centroids: torch.Tensor | None = None,
        cortical_residual: bool = True,
    ) -> None:
        super().__init__()
        self.n_pods = n_pods
        self.n_depths = n_depths
        self.n_moments = n_moments
        self.cortical_residual = cortical_residual
        self.out_depths = len(CORTICAL_DEPTHS) if cortical_residual else n_depths
        self.out_moments = len(DEEP_MOMENTS) if cortical_residual else n_moments

        # Attribute names match BrainHydraClassifier 1-to-1 for clean weight transfer
        self.spatial = SpatialPodEncoder(
            n_pods=n_pods,
            n_depths=n_depths,
            n_moments=n_moments,
            d_pod=d_pod,
            d_model=d_model,
            dropout=dropout,
            centroids=centroids,
        )
        self.layers = nn.ModuleList(
            [
                HydraBlock(
                    d_model=d_model,
                    d_state=d_state,
                    headdim=headdim,
                    expand=expand,
                    conv_kernel=conv_kernel,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

        self.time_mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_pods * self.out_depths * self.out_moments),
        )

    def forward_with_target(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        pod_mask_ratio: float = 0.35,
        time_mask_ratio: float = 0.30,
        span_min: int = 16,
        span_max: int = 24,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask random active pods + contiguous temporal spans and return (loss, recon, target, loss_mask)."""
        B, T, P, D, M = x.shape
        device = x.device

        orig_valid_pd = valid_mask > 0.5  # (B, P, D)
        active_pods = orig_valid_pd.any(dim=-1)  # (B, P)

        # 1. Spatial pod masking (~35% of active pods dropped for the window)
        pod_masked = torch.zeros((B, P), dtype=torch.bool, device=device)
        for i in range(B):
            act_idx = torch.nonzero(active_pods[i], as_tuple=False).squeeze(-1)
            n_act = int(act_idx.numel())
            if n_act > 4:
                n_drop = max(1, int(round(n_act * pod_mask_ratio)))
                perm = torch.randperm(n_act, device=device)[:n_drop]
                pod_masked[i, act_idx[perm]] = True

        keep_pod = (~pod_masked).to(x.dtype)
        vm_vis = valid_mask * keep_pod.unsqueeze(-1)
        x_vis = x * keep_pod[:, None, :, None, None]

        # 2. Contiguous temporal span masking (~30% of frames in 16-24 frame spans)
        time_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
        target_masked_frames = max(1, int(round(T * time_mask_ratio)))
        for i in range(B):
            while int(time_mask[i].sum().item()) < target_masked_frames:
                span_len = int(torch.randint(span_min, span_max + 1, (1,), device=device).item())
                start = int(torch.randint(0, max(1, T - span_len + 1), (1,), device=device).item())
                time_mask[i, start : start + span_len] = True

        h = self.spatial(x_vis, vm_vis)  # (B, T, d_model)
        mask_tok = self.time_mask_token.to(h.dtype).expand(B, T, -1)
        h = torch.where(time_mask.unsqueeze(-1), mask_tok, h)

        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)

        recon = self.recon_head(h).view(B, T, P, self.out_depths, self.out_moments)
        target_f = x.float()
        if self.cortical_residual:
            # Subtract per-frame global active-pod mean to remove common-mode systemic waves
            v_f = orig_valid_pd[:, None, :, :, None].float()
            global_mean = (target_f * v_f).sum(dim=2, keepdim=True) / v_f.sum(dim=2, keepdim=True).clamp(min=1.0)
            target_f = (target_f - global_mean)[:, :, :, CORTICAL_DEPTHS, :][:, :, :, :, DEEP_MOMENTS]
            valid_sub = orig_valid_pd[:, :, CORTICAL_DEPTHS]
        else:
            valid_sub = orig_valid_pd

        loss_mask = (
            valid_sub[:, None, :, :, None]
            & (pod_masked[:, None, :, None, None] | time_mask[:, :, None, None, None])
        ).expand(B, T, P, self.out_depths, self.out_moments)

        recon_f = recon.float()
        if torch.any(loss_mask):
            loss = F.smooth_l1_loss(recon_f[loss_mask], target_f[loss_mask], beta=0.5)
        else:
            loss = recon_f.sum() * 0.0
        return loss, recon_f, target_f, loss_mask

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        pod_mask_ratio: float = 0.35,
        time_mask_ratio: float = 0.30,
        span_min: int = 16,
        span_max: int = 24,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss, recon_f, _, loss_mask = self.forward_with_target(
            x, valid_mask, pod_mask_ratio, time_mask_ratio, span_min, span_max
        )
        return loss, recon_f, loss_mask
