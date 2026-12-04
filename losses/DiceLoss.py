
import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, include_background=True):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits, targets, mask=None):
        assert logits.shape == targets.shape, (
            "Logits and targets must have the same shape"
        )

        # Binary or multiclass probabilities
        if logits.shape[1] == 1:
            probs = torch.sigmoid(logits)
        else:
            probs = torch.softmax(logits, dim=1)

            if not self.include_background:
                probs = probs[:, 1:]
                targets = targets[:, 1:]

        targets = targets.float()

        if mask is not None:
            m = mask if mask.ndim == logits.ndim else mask.unsqueeze(1)
            m = m.to(device=probs.device, dtype=probs.dtype)
            if m.sum().item() < 0.5:
                return logits.sum() * 0.0
            probs = probs * m
            targets = targets * m

        # Sum over spatial dimensions
        dims = tuple(range(2, logits.ndim))

        intersection = (probs * targets).sum(dim=dims)
        denominator = probs.sum(dim=dims) + targets.sum(dim=dims)

        dice = (2 * intersection + self.smooth) / (
            denominator + self.smooth
        )

        return 1.0 - dice.mean()
