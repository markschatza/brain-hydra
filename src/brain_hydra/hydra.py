"""Pure-PyTorch Bidirectional Hydra (Quasiseparable Mamba-2 Matrix Mixer)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig_dtype) * self.weight


def _strictly_lower_ss_mixer(
    u: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
    log_a: torch.Tensor,
) -> torch.Tensor:
    """Exact strictly-lower-triangular semiseparable mixer in float32.

    Args:
        u: (batch, heads, seq_len, headdim)
        B: (batch, heads, seq_len, d_state)
        C: (batch, heads, seq_len, d_state)
        dt: (batch, heads, seq_len)
        log_a: (batch, heads, seq_len) strictly negative decay steps
    Returns:
        y: (batch, heads, seq_len, headdim)
    """
    orig_dtype = u.dtype
    T = u.shape[2]
    uf = u.float()
    Bf = B.float()
    Cf = C.float()
    dtf = dt.float()
    laf = log_a.float()

    # cs[..., i] = sum_{k=0..i} log_a_k; diff[..., i, j] = sum_{k=j+1..i} log_a_k
    cs = torch.cumsum(laf, dim=-1)
    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    mask = torch.tril(torch.ones((T, T), device=u.device, dtype=torch.bool), diagonal=-1)
    L = torch.exp(diff.masked_fill(~mask, -60.0)) * mask

    CB = torch.einsum("bhtn,bhsn->bhts", Cf, Bf)
    M = L * CB
    u_scaled = uf * dtf.unsqueeze(-1)
    y = torch.einsum("bhts,bhsp->bhtp", M, u_scaled)
    return y.to(orig_dtype)


class HydraMixer(nn.Module):
    """Bidirectional Mamba-2 (Hydra) quasiseparable matrix mixer (Hwang et al. 2024)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        headdim: int = 32,
        expand: int = 2,
        conv_kernel: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.headdim = headdim
        self.d_inner = expand * d_model
        if self.d_inner % headdim != 0:
            raise ValueError(f"d_inner ({self.d_inner}) must be divisible by headdim ({headdim})")
        self.n_heads = self.d_inner // headdim

        hn = self.n_heads * self.d_state
        self.conv_dim = self.d_inner + 4 * hn
        proj_dim = self.d_inner + self.conv_dim + 2 * self.n_heads
        self.in_proj = nn.Linear(d_model, proj_dim, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=self.conv_dim,
            bias=True,
        )

        # Initialize A in [1, 16] and dt_bias in [0.005, 0.1]
        A_init = torch.empty(self.n_heads).uniform_(1.0, 16.0)
        self.A_log_fwd = nn.Parameter(torch.log(A_init))
        self.A_log_bwd = nn.Parameter(torch.log(A_init.clone()))

        dt_init = torch.exp(
            torch.empty(self.n_heads).uniform_(math.log(0.005), math.log(0.1))
        )
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        self.dt_bias_fwd = nn.Parameter(inv_dt)
        self.dt_bias_bwd = nn.Parameter(inv_dt.clone())

        self.D = nn.Parameter(torch.ones(self.n_heads))
        self.norm = RMSNorm(self.d_inner)
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        B_sz, T, _ = x.shape
        H, P, N = self.n_heads, self.headdim, self.d_state
        hn = H * N

        proj = self.in_proj(x)
        z, conv_in, dt_fwd_raw, dt_bwd_raw = torch.split(
            proj, [self.d_inner, self.conv_dim, H, H], dim=-1
        )

        conv_out = F.silu(self.conv1d(conv_in.transpose(1, 2)).transpose(1, 2))
        u_flat, B_fwd, C_fwd, B_bwd, C_bwd = torch.split(
            conv_out, [self.d_inner, hn, hn, hn, hn], dim=-1
        )

        u = u_flat.view(B_sz, T, H, P).permute(0, 2, 1, 3)  # (B, H, T, P)
        B_f = B_fwd.view(B_sz, T, H, N).permute(0, 2, 1, 3)
        C_f = C_fwd.view(B_sz, T, H, N).permute(0, 2, 1, 3)
        B_b = B_bwd.view(B_sz, T, H, N).permute(0, 2, 1, 3)
        C_b = C_bwd.view(B_sz, T, H, N).permute(0, 2, 1, 3)

        dt_f = F.softplus(dt_fwd_raw + self.dt_bias_fwd).permute(0, 2, 1)  # (B, H, T)
        dt_b = F.softplus(dt_bwd_raw + self.dt_bias_bwd).permute(0, 2, 1)
        log_a_f = -torch.exp(self.A_log_fwd)[None, :, None] * dt_f
        log_a_b = -torch.exp(self.A_log_bwd)[None, :, None] * dt_b

        y_fwd = _strictly_lower_ss_mixer(u, B_f, C_f, dt_f, log_a_f)

        y_bwd_rev = _strictly_lower_ss_mixer(
            torch.flip(u, dims=[2]),
            torch.flip(B_b, dims=[2]),
            torch.flip(C_b, dims=[2]),
            torch.flip(dt_b, dims=[2]),
            torch.flip(log_a_b, dims=[2]),
        )
        y_bwd = torch.flip(y_bwd_rev, dims=[2])

        y = y_fwd + y_bwd + self.D[None, :, None, None] * u
        y = y.permute(0, 2, 1, 3).reshape(B_sz, T, self.d_inner)
        y = self.norm(y) * F.silu(z)
        return self.out_proj(self.drop(y))


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, mlp_ratio: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class HydraBlock(nn.Module):
    """Pre-RMSNorm HydraMixer + SwiGLU block with residual connections."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        headdim: int = 32,
        expand: int = 2,
        conv_kernel: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = HydraMixer(
            d_model=d_model,
            d_state=d_state,
            headdim=headdim,
            expand=expand,
            conv_kernel=conv_kernel,
            dropout=dropout,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, mlp_ratio=2.0, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
