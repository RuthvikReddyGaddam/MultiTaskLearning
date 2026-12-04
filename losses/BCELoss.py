
# losses/BCELoss.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):
    """Binary Cross Entropy with Logits and optional masking."""

    def __init__(self, pos_weight=None):
        super().__init__()
        self.register_buffer("pos_weight", (
            torch.as_tensor(pos_weight, dtype=torch.float32)
            if pos_weight is not None else None
        ))

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor = None
    ) -> torch.Tensor:

        # Ensure target is strictly binary {0.0, 1.0} to prevent negative BCE on instance ID masks
        target = (target > 0).to(dtype=logits.dtype)

        loss = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=self.pos_weight,
            reduction="none"
        )

        if mask is not None:
            mask = mask.to(device=loss.device, dtype=loss.dtype)
            valid_sum = mask.expand_as(loss).sum()
            if valid_sum.item() < 0.5:
                return logits.sum() * 0.0
            return (loss * mask).sum() / valid_sum

        return loss.mean()
