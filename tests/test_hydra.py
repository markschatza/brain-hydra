"""Unit tests verifying Hydra & Transformer bidirectionality, gradients, and bfloat16."""

from __future__ import annotations

import torch

from brain_hydra import BrainHydraClassifier, BrainTransformerClassifier, HydraMixer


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


if __name__ == "__main__":
    test_hydra_bidirectionality()
    test_backbones_and_bf16()
    print("All Brain-Hydra and Transformer unit tests (including bfloat16) passed.")
