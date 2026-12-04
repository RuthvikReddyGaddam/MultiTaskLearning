# losses/TopologyLoss.py
from typing import Optional
import torch
import torch.nn as nn


class TopologyLoss(nn.Module):
    """
    Topology-aware loss penalizing false positive and false negative pixels
    weighted by distance to instance boundaries using signed distance functions (SDF).

    Weight formulation:
      w(x) = 1.0 + a * exp(-k * (|x| / s)^2)
    where |x| is the absolute distance from the nearest instance boundary.
    At cleaved touching boundaries where nuclei are touching, |x| is small (<= 1.0),
    so the weight peaks at 1 + a, strongly penalizing touching and merging errors.
    As |x| increases deeper into the interior or far background, w(x) smoothly decays
    to 1.0.
    """
    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        a: float = 3.0,
        k: float = 1.0,
        s: float = 2.0,
        smooth: float = 1e-8,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.a = float(a)
        self.k = float(k)
        self.s = max(float(s), 1e-6)
        self.smooth = float(smooth)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        sdf: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if logits.shape[1] > 1:
            probs = torch.softmax(logits, dim=1)[:, 1:].sum(dim=1, keepdim=True)
        else:
            probs = torch.sigmoid(logits)

        if target.ndim == 3:
            target_fg = (target > 0).float().unsqueeze(1)
        else:
            target_fg = (target > 0).float()

        if sdf.ndim == 3:
            sdf = sdf.unsqueeze(1)

        # Soft false positive and false negative probabilities
        fp = probs - (target_fg * probs)
        fn = target_fg - (target_fg * probs)

        # Distance from instance boundary: |sdf|
        dist = torch.abs(sdf)

        # Gaussian distance weight: 1 + a * exp(-k * (dist / s)^2)
        weight = 1.0 + self.a * torch.exp(-self.k * ((dist / self.s) ** 2))

        pixel_loss = (self.alpha * fn * weight) + (self.beta * fp * weight) + self.smooth
        if mask is not None:
            m = mask if mask.ndim == 4 else mask.unsqueeze(1)
            m = m.to(device=pixel_loss.device, dtype=pixel_loss.dtype)
            return (pixel_loss * m).sum() / m.expand_as(pixel_loss).sum().clamp_min(1.0)

        return pixel_loss.mean()
