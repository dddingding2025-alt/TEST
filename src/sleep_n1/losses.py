from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class N1AwareFocalLoss(nn.Module):
    def __init__(self, n_classes: int = 5, n1_weight: float = 2.0, gamma: float = 2.0):
        super().__init__()
        weights = torch.ones(n_classes, dtype=torch.float32)
        weights[1] = n1_weight
        self.register_buffer("weights", weights)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(logits, dim=-1)
        prob = log_prob.exp()
        focal = (1.0 - prob).pow(self.gamma)
        loss = F.nll_loss(focal * log_prob, target, weight=self.weights)
        return loss


class LogitAdjustedLoss(nn.Module):
    def __init__(self, class_counts: list[int] | torch.Tensor, tau: float = 1.0):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp_min(1.0)
        prior = counts / counts.sum()
        self.register_buffer("adjustment", tau * prior.log())

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adjustment, target)


def build_stage_loss(name: str, n1_weight: float = 2.0, focal_gamma: float = 2.0) -> nn.Module:
    if name == "cross_entropy":
        return nn.CrossEntropyLoss()
    if name == "n1_focal":
        return N1AwareFocalLoss(n1_weight=n1_weight, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss: {name}")
