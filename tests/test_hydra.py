"""Unit tests verifying Hydra & Transformer bidirectionality, gradients, and bfloat16."""

from __future__ import annotations

import torch

from brain_hydra import (
    BrainFullRunClassifier,
    BrainHydraClassifier,
    BrainHydraMAE,
    BrainTransformerClassifier,
    HydraMixer,
)
from brain_hydra.hydra import _chunked_strictly_lower_ss_mixer, _dense_strictly_lower_ss_mixer


def test_chunked_equals_dense() -> None:
    torch.manual_seed(7)
    for T in (64, 106, 200):
        u = torch.randn(4, T, 32)
        B = torch.randn(4, T, 16)
        C = torch.randn(4, T, 16)
        dt = torch.rand(4, T) * 0.1 + 0.01
        log_a = -dt * torch.rand(4, 1) * 4.0
        y_dense = _dense_strictly_lower_ss_mixer(u, B, C, dt, log_a)
        y_chunk = _chunked_strictly_lower_ss_mixer(u, B, C, dt, log_a, chunk_size=64)
        assert torch.allclose(y_chunk, y_dense, atol=1e-4, rtol=1e-3), (
            f"Chunked vs dense mismatch at T={T}: max_diff={(y_chunk - y_dense).abs().max().item()}"
        )


def test_hydra_bidirectionality() -> None:
    torch.manual_seed(0)
    mixer = HydraMixer(d_model=64, d_state=16, headdim=16, expand=2, dropout=0.0).eval()
    x1 = torch.randn(2, 32, 64)
    x2 = x1.clone()
    x2[:, 25, :] += 5.0

    y1 = mixer(x1)
    y2 = mixer(x2)
    assert (y1[:, 10, :] - y2[:, 10, :]).abs().max().item() > 1e-4, "Backward path inactive!"

    x3 = x1.clone()
    x3[:, 5, :] += 5.0
    y3 = mixer(x3)
    assert (y1[:, 20, :] - y3[:, 20, :]).abs().max().item() > 1e-4, "Forward path inactive!"


def test_backbones_and_bf16() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for cls in (BrainHydraClassifier, BrainTransformerClassifier):
        torch.manual_seed(0)
        model = cls(d_pod=32, d_model=64, n_layers=2, headdim=16, dropout=0.1).to(device)
        x = torch.randn(4, 106, 35, 3, 6, device=device)
        vm = (torch.rand(4, 35, 3, device=device) > 0.2).float()
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, emb, attn = model(x, vm, return_extras=True)
            loss = logits.pow(2).mean()
        assert logits.shape == (4,)
        assert emb.shape == (4, 64)
        assert attn.shape == (4, 106)
        assert torch.isfinite(logits).all()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"


def test_mae_and_weight_transfer() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    mae = BrainHydraMAE(d_pod=32, d_model=64, n_layers=2, headdim=16, dropout=0.1).to(device)
    x = torch.randn(4, 128, 35, 3, 6, device=device)
    vm = torch.ones(4, 35, 3, device=device)
    vm[:, -3:, :] = 0.0  # 3 dead pods
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss, recon, target, loss_mask = mae.forward_with_target(x, vm)
    assert torch.isfinite(loss)
    assert recon.shape == (4, 128, 35, 2, 4)
    assert target.shape == recon.shape
    assert not torch.any(loss_mask[:, :, -3:, :, :])
    loss.backward()

    clf = BrainHydraClassifier(d_pod=32, d_model=64, n_layers=2, headdim=16, dropout=0.1).to(device)
    backbone_state = {
        k: v for k, v in mae.state_dict().items() if k.startswith(("spatial.", "layers.", "final_norm."))
    }
    incompatible = clf.load_state_dict(backbone_state, strict=False)
    assert len(incompatible.unexpected_keys) == 0, f"Unexpected keys: {incompatible.unexpected_keys}"
    assert all(k.startswith(("time_attn.", "head.")) for k in incompatible.missing_keys), (
        f"Unexpected missing keys: {incompatible.missing_keys}"
    )


def test_fullrun_classifier() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for backbone in ("hydra", "transformer"):
        torch.manual_seed(0)
        model = BrainFullRunClassifier(
            backbone=backbone, d_pod=32, d_model=64, n_layers=2, headdim=16, dropout=0.1
        ).to(device)
        x = torch.randn(2, 256, 35, 3, 6, device=device)
        vm = (torch.rand(2, 35, 3, device=device) > 0.2).float()
        blocks = [
            [(10, 80, 1.0), (120, 190, 0.0)],
            [(15, 85, 0.0), (130, 200, 1.0)],
        ]
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_logits, b_labels, f_logits = model.forward_run(x, vm, blocks)
            loss = b_logits.pow(2).mean() + f_logits.pow(2).mean() * 0.1
        assert b_logits.shape == (4,)
        assert b_labels.shape == (4,)
        assert f_logits.shape == (2, 256, 3)
        assert torch.isfinite(b_logits).all()
        assert torch.isfinite(f_logits).all()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"


if __name__ == "__main__":
    test_hydra_bidirectionality()
    test_backbones_and_bf16()
    test_mae_and_weight_transfer()
    test_fullrun_classifier()
    print("All Brain-Hydra, Transformer, FullRun, and MAE SSL unit tests (including bfloat16) passed.")
