from typing import Optional
import torch
import torch.nn as nn


def _resolve_num_groups(channels: int, max_groups: int = 8) -> int:
    num_groups = min(max_groups, max(1, channels // 8))
    while num_groups > 1 and channels % num_groups != 0:
        num_groups -= 1
    return num_groups


class SegmentationHead(nn.Module):
    """
    Normalized multi-layer prediction head for segmentation and pixel-wise classification:
      num_layers x [Conv2d(3x3, pad=1, bias=False) -> GroupNorm -> ReLU] -> Conv2d(1x1, num_classes)
    """
    def __init__(
        self,
        in_channels: int = 64,
        num_classes: int = 1,
        num_layers: int = 1,
        hidden_channels: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        out_classes = int(kwargs.get("out_classes", num_classes))
        mid_channels = int(hidden_channels) if hidden_channels is not None else int(in_channels)
        n_layers = max(1, int(num_layers))

        layers = []
        c_in = int(in_channels)
        for _ in range(n_layers):
            layers.extend([
                nn.Conv2d(c_in, mid_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_resolve_num_groups(mid_channels), mid_channels),
                nn.ReLU(inplace=True),
            ])
            c_in = mid_channels
        layers.append(nn.Conv2d(c_in, out_classes, kernel_size=1, bias=True))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class FlowHead(nn.Module):
    """
    Normalized multi-layer prediction head for 2D unit flow regression (dy, dx):
      num_layers x [Conv2d(3x3, pad=1, bias=False) -> GroupNorm -> ReLU] -> Conv2d(1x1, 2) -> Tanh()
    Guarantees output flow vectors are strictly bounded in [-1.0, 1.0].
    """
    def __init__(
        self,
        in_channels: int = 64,
        num_classes: int = 2,
        num_layers: int = 1,
        hidden_channels: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        out_classes = int(kwargs.get("out_classes", num_classes))
        mid_channels = int(hidden_channels) if hidden_channels is not None else int(in_channels)
        n_layers = max(1, int(num_layers))

        layers = []
        c_in = int(in_channels)
        for _ in range(n_layers):
            layers.extend([
                nn.Conv2d(c_in, mid_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_resolve_num_groups(mid_channels), mid_channels),
                nn.ReLU(inplace=True),
            ])
            c_in = mid_channels
        layers.append(nn.Conv2d(c_in, out_classes, kernel_size=1, bias=True))
        layers.append(nn.Tanh())
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# Clean compatibility alias
PredictionHead = SegmentationHead
