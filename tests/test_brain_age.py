"""Unit tests for Brain Age dataset, age-stratified folds, and BrainAgeRegressor."""

from __future__ import annotations

import torch

from brain_hydra import BrainAgeRegressor
from brain_hydra.age_dataset import make_age_stratified_folds, parse_age_midpoint


def test_age_parsing_and_folds() -> None:
    assert parse_age_midpoint("35-39") == 37.0
    assert parse_age_midpoint("15-19") == 17.0
    ages = {f"sub-{i:02d}": 17.0 + (i % 12) * 5.0 for i in range(49)}
    folds = make_age_stratified_folds(ages, n_splits=5)
    assert len(folds) == 49
    for f in range(5):
        te = {s for s, fld in folds.items() if fld == f}
        tr = {s for s, fld in folds.items() if fld != f}
        assert len(te) in (9, 10)
        assert tr.isdisjoint(te)


def test_brain_age_regressor_bf16() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for backbone in ("hydra", "transformer"):
        for T in (256, 512):
            torch.manual_seed(0)
            model = BrainAgeRegressor(
                backbone=backbone, d_pod=32, d_model=64, n_layers=2, headdim=16, dropout=0.1
            ).to(device)
            x = torch.randn(2, T, 35, 3, 6, device=device)
            vm = (torch.rand(2, 35, 3, device=device) > 0.2).float()
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred, emb, attn = model(x, vm, return_extras=True)
                loss = pred.pow(2).mean()
            assert pred.shape == (2,)
            assert emb.shape == (2, 64)
            assert attn.shape == (2, T)
            assert torch.isfinite(pred).all()
            loss.backward()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"
