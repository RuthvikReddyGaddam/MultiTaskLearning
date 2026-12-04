import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Binary or Multiclass Soft Dice Loss.
    Supports:
      - Per-sample or batch-aggregated Dice (`batch_dice=True` aggregates across B, H, W).
      - Foreground-only multiclass Dice (`include_background=False`).
      - Skipping classes absent from the current batch (`ignore_empty_classes=True`),
        preventing absent-class noise from capping rare-class Dice (e.g. MoNuSAC Neutrophil/Macrophage).
      - Both one-hot [B, C, H, W] and integer [B, H, W] targets.
    """
    def __init__(
        self,
        smooth: float = 1e-6,
        include_background: bool = True,
        batch_dice: bool = False,
        ignore_empty_classes: bool = False,
    ):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background
        self.batch_dice = batch_dice
        self.ignore_empty_classes = ignore_empty_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if logits.shape[1] == 1:
            if targets.ndim == logits.ndim - 1:
                targets = targets.unsqueeze(1)
            probs = torch.sigmoid(logits)
            targets_oh = targets.float()
        else:
            probs = torch.softmax(logits, dim=1)
            if targets.ndim == logits.ndim - 1:
                num_classes = logits.shape[1]
                targets_oh = F.one_hot(targets.long().clamp(0, num_classes - 1), num_classes=num_classes)
                targets_oh = targets_oh.permute(0, 3, 1, 2).to(dtype=probs.dtype)
            else:
                targets_oh = targets.to(dtype=probs.dtype)

            if not self.include_background:
                probs = probs[:, 1:]
                targets_oh = targets_oh[:, 1:]

        if mask is not None:
            m = mask if mask.ndim == logits.ndim else mask.unsqueeze(1)
            m = m.to(device=probs.device, dtype=probs.dtype)
            if m.sum().item() < 0.5:
                return logits.sum() * 0.0
            probs = probs * m
            targets_oh = targets_oh * m

        spatial_dims = tuple(range(2, logits.ndim))
        reduce_dims = (0,) + spatial_dims if self.batch_dice else spatial_dims

        intersection = (probs * targets_oh).sum(dim=reduce_dims)
        gt_sum = targets_oh.sum(dim=reduce_dims)
        pred_sum = probs.sum(dim=reduce_dims)
        denominator = pred_sum + gt_sum

        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)

        if self.ignore_empty_classes:
            present = gt_sum > 0.5
            if not present.any():
                return logits.sum() * 0.0
            return 1.0 - dice[present].mean()

        return 1.0 - dice.mean()
