from typing import Optional
import torch
import torch.nn as nn

class PredictionHead(nn.Module):
    def __init__(self, in_channels=64, num_classes=1, kernel_size=1, **kwargs):
        super().__init__()
        out_classes = kwargs.get("out_classes", num_classes)
        self.seg_head = nn.Conv2d(in_channels=in_channels, out_channels=out_classes, kernel_size=kernel_size)

    def forward(self, x, *args, **kwargs):
        seg_map = self.seg_head(x)
        return seg_map


class FlowHead(nn.Module):
    """
    Two-layer prediction head for 2D flow regression (Fx, Fy) with Tanh bounding.
    Architecture:
      Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1) -> ReLU -> Conv2d(hidden_channels, num_classes, kernel_size=1) -> Tanh()
    Guarantees output flow vectors are strictly bounded in [-1.0, 1.0].
    """
    def __init__(
        self,
        in_channels: int = 64,
        num_classes: int = 2,
        hidden_channels: Optional[int] = None,
        kernel_size: int = 3,
        **kwargs,
    ):
        super().__init__()
        out_classes = kwargs.get("out_classes", num_classes)
        mid_channels = hidden_channels if hidden_channels is not None else in_channels
        k = kernel_size if kernel_size is not None else 3
        pad = k // 2
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=k, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_classes, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, x, *args, **kwargs):
        return self.head(x)


# Compatibility aliases
AtrousSpatialPyramidHead = PredictionHead
MultiTaskPredictionHead = PredictionHead
HVPredictionHead = FlowHead
JRegPredictionHead = PredictionHead