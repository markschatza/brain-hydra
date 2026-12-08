"""Brain Age Regression models sharing SpatialPodEncoder and Hydra/Transformer backbones."""

from __future__ import annotations

import torch
import torch.nn as nn

from brain_hydra.model import BrainSequenceClassifier


class BrainAgeRegressor(BrainSequenceClassifier):
    """Predicts continuous Brain Age from multi-depth TD-fNIRS sequences."""

    def __init__(self, backbone: str = "hydra", **kwargs) -> None:
        kwargs["use_frame_aux"] = False
        super().__init__(backbone=backbone, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        return_extras: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return super().forward(x, valid_mask, return_extras=return_extras)
