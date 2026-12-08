"""Spatial 3D-Pod Encoder + Bidirectional Hydra / Transformer Classifiers for TD-fNIRS."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_hydra.hydra import HydraBlock, RMSNorm, SwiGLU


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding along the temporal axis."""

    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]].to(x.dtype)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention (SDPA) + SwiGLU block."""

    def __init__(self, d_model: int, n_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.25) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.out_proj(attn))
        x = x + self.ffn(self.norm2(x))
        return x


class SpatialPodEncoder(nn.Module):
    """Encodes variable surviving (pod, depth) channels at each frame using fast SDPA."""

    def __init__(
        self,
        n_pods: int = 35,
        n_depths: int = 3,
        n_moments: int = 6,
        d_pod: int = 48,
        d_model: int = 128,
        n_spatial_heads: int = 4,
        n_queries: int = 4,
        dropout: float = 0.2,
        centroids: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.n_spatial_heads = n_spatial_heads
        self.head_dim = d_pod // n_spatial_heads
        self.n_queries = n_queries
        self.d_pod = d_pod
        self.dropout = dropout

        in_dim = n_depths * n_moments + n_depths
        self.pod_in = nn.Sequential(
            nn.Linear(in_dim, d_pod),
            nn.LayerNorm(d_pod),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pod_emb = nn.Embedding(n_pods, d_pod)
        self.coord_proj = nn.Linear(3, d_pod)
        if centroids is None:
            centroids = torch.zeros(n_pods, 3, dtype=torch.float32)
        else:
            c = centroids.float()
            c = (c - c.mean(dim=0, keepdim=True)) / (c.std(dim=0, keepdim=True) + 1e-6)
            centroids = c
        self.register_buffer("centroids_norm", centroids)

        self.spatial_norm = nn.LayerNorm(d_pod)
        self.spatial_qkv = nn.Linear(d_pod, 3 * d_pod, bias=False)
        self.spatial_out = nn.Linear(d_pod, d_pod, bias=False)
        self.spatial_drop = nn.Dropout(dropout)

        self.spatial_queries = nn.Parameter(torch.randn(1, n_queries, d_pod) * 0.02)
        self.pool_q = nn.Linear(d_pod, d_pod, bias=False)
        self.pool_kv = nn.Linear(d_pod, 2 * d_pod, bias=False)
        self.pool_out = nn.Linear(d_pod, d_pod, bias=False)

        self.out_proj = nn.Sequential(
            nn.Linear(n_queries * d_pod, d_model),
            RMSNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Encode (B, T, P, D, M) + valid_mask (B, P, D) -> (B, T, d_model)."""
        B, T, P, D, M = x.shape
        BT = B * T
        H, Dh = self.n_spatial_heads, self.head_dim

        vm = valid_mask[:, None, :, :].expand(B, T, P, D)
        x_masked = (x * vm.unsqueeze(-1)).reshape(BT, P, D * M)
        vm_flat = vm.reshape(BT, P, D)
        pod_feats = torch.cat([x_masked, vm_flat], dim=-1)

        h = self.pod_in(pod_feats)
        pod_ids = torch.arange(P, device=x.device)
        pos = self.pod_emb(pod_ids) + self.coord_proj(self.centroids_norm.to(h.dtype))
        h = h + pos.unsqueeze(0)

        # Additive attention mask: 0 for active pods, -1e4 for dead pods
        active_pods = vm_flat.sum(dim=-1) > 0  # (BT, P)
        attn_bias = (~active_pods).to(h.dtype).mul(-1e4).view(BT, 1, 1, P)

        h_norm = self.spatial_norm(h)
        qkv = self.spatial_qkv(h_norm).view(BT, P, 3, H, Dh).permute(2, 0, 3, 1, 4)
        attn_out = F.scaled_dot_product_attention(
            qkv[0], qkv[1], qkv[2],
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(BT, P, self.d_pod)
        h = h + self.spatial_drop(self.spatial_out(attn_out))

        q_in = self.spatial_queries.to(h.dtype).expand(BT, -1, -1)
        q_p = self.pool_q(q_in).view(BT, self.n_queries, H, Dh).transpose(1, 2)
        kv_p = self.pool_kv(h).view(BT, P, 2, H, Dh).permute(2, 0, 3, 1, 4)
        pooled = F.scaled_dot_product_attention(
            q_p, kv_p[0], kv_p[1],
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        pooled = self.pool_out(pooled.transpose(1, 2).contiguous().view(BT, self.n_queries, self.d_pod))
        pooled = pooled.reshape(B, T, -1)
        return self.out_proj(pooled)


class BrainSequenceClassifier(nn.Module):
    """Shared SpatialPodEncoder + Temporal Backbone ('hydra' or 'transformer') + Attention Readout."""

    def __init__(
        self,
        backbone: str = "hydra",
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
        n_attn_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.25,
        centroids: torch.Tensor | None = None,
        use_frame_aux: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.spatial = SpatialPodEncoder(
            n_pods=n_pods,
            n_depths=n_depths,
            n_moments=n_moments,
            d_pod=d_pod,
            d_model=d_model,
            dropout=dropout,
            centroids=centroids,
        )
        if backbone == "hydra":
            self.pos_enc = nn.Identity()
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
        elif backbone == "transformer":
            self.pos_enc = SinusoidalPositionalEncoding(d_model)
            self.layers = nn.ModuleList(
                [
                    TransformerBlock(d_model=d_model, n_heads=n_attn_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                    for _ in range(n_layers)
                ]
            )
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.final_norm = RMSNorm(d_model)
        self.time_attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.frame_head = nn.Linear(d_model, 3) if use_frame_aux else None

    def encode_sequence(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.spatial(x, valid_mask))
        for layer in self.layers:
            h = layer(h)
        return self.final_norm(h)

    def forward_with_aux(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.encode_sequence(x, valid_mask)
        attn_scores = self.time_attn(h).squeeze(-1)
        attn_weights = F.softmax(attn_scores.float(), dim=-1).to(h.dtype)
        emb = torch.sum(h * attn_weights.unsqueeze(-1), dim=1)
        logits = self.head(emb).squeeze(-1)
        frame_logits = self.frame_head(h) if self.frame_head is not None else None
        return logits, frame_logits

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        return_extras: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode_sequence(x, valid_mask)

        attn_scores = self.time_attn(h).squeeze(-1)
        attn_weights = F.softmax(attn_scores.float(), dim=-1).to(h.dtype)
        emb = torch.sum(h * attn_weights.unsqueeze(-1), dim=1)
        logits = self.head(emb).squeeze(-1)

        if return_extras:
            return logits, emb, attn_weights
        return logits


class BrainHydraClassifier(BrainSequenceClassifier):
    """Spatial 3D-Pod Encoder + Bidirectional Hydra Classifier."""

    def __init__(self, **kwargs) -> None:
        super().__init__(backbone="hydra", **kwargs)


class BrainTransformerClassifier(BrainSequenceClassifier):
    """Spatial 3D-Pod Encoder + Standard Self-Attention Transformer Classifier."""

    def __init__(self, **kwargs) -> None:
        super().__init__(backbone="transformer", **kwargs)


class BrainFullRunClassifier(BrainSequenceClassifier):
    """Full-run (T ~ 1,720) continuous sequence decoder with per-block attention pooling."""

    def __init__(self, **kwargs) -> None:
        kwargs["use_frame_aux"] = True
        super().__init__(**kwargs)

    def forward_run(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        blocks_per_run: list[list[tuple[int, int, float]]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode full runs (B, T, ...) and pool each Story/Noise block interval."""
        h = self.encode_sequence(x, valid_mask)  # (B, T, d_model)
        frame_logits = self.frame_head(h)         # (B, T, 3)

        embs = []
        labels = []
        for b_idx, blk_list in enumerate(blocks_per_run):
            hb = h[b_idx]  # (T, d_model)
            scores_b = self.time_attn(hb).squeeze(-1)  # (T,)
            for s, e, lbl in blk_list:
                w = F.softmax(scores_b[s:e].float(), dim=0).to(hb.dtype)
                embs.append(torch.sum(hb[s:e] * w.unsqueeze(-1), dim=0))
                labels.append(lbl)

        block_embs = torch.stack(embs, dim=0)
        block_logits = self.head(block_embs).squeeze(-1)
        block_labels = torch.tensor(labels, dtype=torch.float32, device=x.device)
        return block_logits, block_labels, frame_logits
