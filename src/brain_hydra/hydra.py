"""Pure-PyTorch Bidirectional Hydra (Chunked O(T) Quasiseparable Mamba-2 Matrix Mixer)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_TRIL_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _get_strict_tril_mask(T: int, device: torch.device) -> torch.Tensor:
    key = (T, device)
    mask = _TRIL_CACHE.get(key)
    if mask is None:
        mask = torch.tril(torch.ones((T, T), device=device, dtype=torch.bool), diagonal=-1)
        _TRIL_CACHE[key] = mask
    return mask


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


def _dense_strictly_lower_ss_mixer(
    u: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
    log_a: torch.Tensor,
) -> torch.Tensor:
    """Exact O(T^2) dense strictly-lower-triangular semiseparable mixer (reference)."""
    orig_dtype = u.dtype
    T = u.shape[1]
    mask = _get_strict_tril_mask(T, u.device)

    cs = torch.cumsum(log_a.float(), dim=-1)
    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    L = (torch.exp(diff.masked_fill(~mask, -60.0)) * mask).to(orig_dtype)

    CB = torch.bmm(C, B.transpose(1, 2))
    M = L * CB
    u_scaled = u * dt.to(orig_dtype).unsqueeze(-1)
    return torch.bmm(M, u_scaled)


def _chunked_strictly_lower_ss_mixer(
    u: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
    log_a: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact O(T) chunked SSD strictly-lower-triangular semiseparable mixer.

    Args:
        u: (batch_heads, seq_len, headdim)
        B: (batch_heads, seq_len, d_state)
        C: (batch_heads, seq_len, d_state)
        dt: (batch_heads, seq_len)
        log_a: (batch_heads, seq_len) strictly negative decay steps
        chunk_size: chunk length Q
    """
    orig_dtype = u.dtype
    BH, T, P = u.shape
    N = B.shape[2]
    Q = chunk_size

    if T <= Q:
        return _dense_strictly_lower_ss_mixer(u, B, C, dt, log_a)

    pad_len = (Q - (T % Q)) % Q
    if pad_len > 0:
        u = F.pad(u, (0, 0, 0, pad_len))
        B = F.pad(B, (0, 0, 0, pad_len))
        C = F.pad(C, (0, 0, 0, pad_len))
        dt = F.pad(dt, (0, pad_len))
        log_a = F.pad(log_a, (0, pad_len))

    T_pad = u.shape[1]
    K = T_pad // Q

    u_c = u.view(BH, K, Q, P)
    B_c = B.view(BH, K, Q, N)
    C_c = C.view(BH, K, Q, N)
    dt_c = dt.view(BH, K, Q)
    la_c = log_a.float().view(BH, K, Q)

    # Intra-chunk cumulative log-decay: cs[b, k, l] = sum_{m=0..l} la_c[b, k, m]
    cs = torch.cumsum(la_c, dim=-1)  # (BH, K, Q)

    # 1. Intra-chunk diagonal block (batched over BH * K)
    mask_Q = _get_strict_tril_mask(Q, u.device)
    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)  # (BH, K, Q, Q)
    L_diag = (torch.exp(diff.masked_fill(~mask_Q, -60.0)) * mask_Q).to(orig_dtype).view(BH * K, Q, Q)

    C_bk = C_c.view(BH * K, Q, N)
    B_bk = B_c.view(BH * K, Q, N)
    x_bk = (u_c * dt_c.to(orig_dtype).unsqueeze(-1)).view(BH * K, Q, P)
    M_diag = L_diag * torch.bmm(C_bk, B_bk.transpose(1, 2))
    Y_diag = torch.bmm(M_diag, x_bk).view(BH, K, Q, P)

    # 2. Local chunk end states S_local: (BH, K, N, P)
    decay_to_end = torch.exp(cs[..., -1:] - cs).to(orig_dtype)  # (BH, K, Q), <= 1.0
    B_scaled = B_c * decay_to_end.unsqueeze(-1)
    x_c = u_c * dt_c.to(orig_dtype).unsqueeze(-1)
    S_local = torch.einsum("bkln,bklp->bknp", B_scaled, x_c)  # (BH, K, N, P)

    # 3. Inter-chunk state passing via exact K x K decay matrix
    g = cs[..., -1]  # (BH, K)
    g_pad = torch.cat([torch.zeros((BH, 1), device=u.device, dtype=g.dtype), g[:, :-1]], dim=-1)
    G_cs = torch.cumsum(g_pad, dim=-1)        # sum_{m=0}^{c-1} g_m
    G_cs_shift = torch.cumsum(g, dim=-1)      # sum_{m=0}^{r} g_m
    # For c > r: G_cs[c] - G_cs_shift[r] = sum_{m=r+1}^{c-1} g_m (exact 0 for c == r+1)
    mask_K = _get_strict_tril_mask(K, u.device)
    G_diff = G_cs.unsqueeze(-1) - G_cs_shift.unsqueeze(-2)  # (BH, K, K)
    G_seg = (torch.exp(G_diff.masked_fill(~mask_K, -60.0)) * mask_K).to(orig_dtype)

    H_prev = torch.einsum("bkj,bjnp->bknp", G_seg, S_local)  # (BH, K, N, P)

    # 4. Inter-chunk off-diagonal contribution
    decay_from_start = torch.exp(cs).to(orig_dtype).unsqueeze(-1)  # (BH, K, Q, 1)
    Y_off = decay_from_start * torch.einsum("bkln,bknp->bklp", C_c, H_prev)

    Y = (Y_diag + Y_off).reshape(BH, T_pad, P)
    return Y[:, :T, :]


class HydraMixer(nn.Module):
    """Bidirectional Mamba-2 (Hydra) quasiseparable matrix mixer (Hwang et al. 2024)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        headdim: int = 32,
        expand: int = 2,
        conv_kernel: int = 5,
        chunk_size: int = 64,
        use_chunked: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.headdim = headdim
        self.chunk_size = chunk_size
        self.use_chunked = use_chunked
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

        u = u_flat.view(B_sz, T, H, P).permute(0, 2, 1, 3).reshape(B_sz * H, T, P)
        B_f = B_fwd.view(B_sz, T, H, N).permute(0, 2, 1, 3).reshape(B_sz * H, T, N)
        C_f = C_fwd.view(B_sz, T, H, N).permute(0, 2, 1, 3).reshape(B_sz * H, T, N)
        B_b = B_bwd.view(B_sz, T, H, N).permute(0, 2, 1, 3).reshape(B_sz * H, T, N)
        C_b = C_bwd.view(B_sz, T, H, N).permute(0, 2, 1, 3).reshape(B_sz * H, T, N)

        dt_f = F.softplus(dt_fwd_raw + self.dt_bias_fwd).permute(0, 2, 1).reshape(B_sz * H, T)
        dt_b = F.softplus(dt_bwd_raw + self.dt_bias_bwd).permute(0, 2, 1).reshape(B_sz * H, T)
        a_f = -torch.exp(self.A_log_fwd).repeat(B_sz).unsqueeze(-1)
        a_b = -torch.exp(self.A_log_bwd).repeat(B_sz).unsqueeze(-1)
        log_a_f = a_f * dt_f.float()
        log_a_b = a_b * dt_b.float()

        u_both = torch.cat([u, torch.flip(u, dims=[1])], dim=0)
        B_both = torch.cat([B_f, torch.flip(B_b, dims=[1])], dim=0)
        C_both = torch.cat([C_f, torch.flip(C_b, dims=[1])], dim=0)
        dt_both = torch.cat([dt_f, torch.flip(dt_b, dims=[1])], dim=0)
        la_both = torch.cat([log_a_f, torch.flip(log_a_b, dims=[1])], dim=0)

        if self.use_chunked:
            y_both = _chunked_strictly_lower_ss_mixer(
                u_both, B_both, C_both, dt_both, la_both, chunk_size=self.chunk_size
            )
        else:
            y_both = _dense_strictly_lower_ss_mixer(u_both, B_both, C_both, dt_both, la_both)

        y_fwd, y_bwd_rev = y_both.chunk(2, dim=0)
        y_bwd = torch.flip(y_bwd_rev, dims=[1])

        u_4d = u.view(B_sz, H, T, P)
        y_4d = (y_fwd + y_bwd).view(B_sz, H, T, P) + self.D[None, :, None, None].to(u.dtype) * u_4d
        y = y_4d.permute(0, 2, 1, 3).reshape(B_sz, T, self.d_inner)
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
        chunk_size: int = 64,
        use_chunked: bool = True,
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
            chunk_size=chunk_size,
            use_chunked=use_chunked,
            dropout=dropout,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, mlp_ratio=2.0, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
