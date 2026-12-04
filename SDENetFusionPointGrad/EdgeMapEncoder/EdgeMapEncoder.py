import torch
import torch.nn as nn
from SDENetFusionPointGrad.EdgeMapEncoder.EdgeMap import (
    ColorStructureTensor,
    color_structure_tensor_edges,
    edges_from_grads,
    remap_edges,
)

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.basic_block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                stride=stride,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels)
        )

        if in_channels != out_channels or stride != 1:
            self.identity = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.identity = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.identity(x)

        out = self.basic_block(x)
        out = out + identity
        out = self.relu(out)

        return out


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.basic_block1 = BasicBlock(
            in_channels,
            out_channels,
            stride=stride
        )

        self.basic_block2 = BasicBlock(
            out_channels,
            out_channels,
            stride=1
        )

    def forward(self, x):
        x = self.basic_block1(x)
        x = self.basic_block2(x)
        return x


class EdgeMapEncoder(nn.Module):
    FEATURE_NAMES = ("skip_l3", "skip_l2", "skip_l1", "bottleneck")

    def __init__(
        self,
        in_channels=3,
        out_channels=(64, 128, 128, 256),
    ):
        super().__init__()

        self.cst = ColorStructureTensor(in_channels=in_channels)

        blocks = {}
        blocks[self.FEATURE_NAMES[0]] = ResidualBlock(
            in_channels=in_channels,
            out_channels=out_channels[0],
            stride=1,
        )

        for index, name in enumerate(self.FEATURE_NAMES[1:], start=1):
            blocks[name] = ResidualBlock(
                in_channels=out_channels[index - 1],
                out_channels=out_channels[index],
                stride=2,
            )

        self.edge_encoder_blocks = nn.ModuleDict(blocks)

    def get_edge_map(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pure PyTorch calculation of Color Structure Tensor edge maps.
        Input:  [B, C, H, W] tensor on device.
        Output: [B, 3, H, W] tensor containing (Jxx, Jyy, Jxy) on device.
        """
        if isinstance(x, torch.Tensor):
            if x.ndim == 3:
                x = x.unsqueeze(0)
            return self.cst(x, return_stack=True)

        # Fallback for numpy array
        x_t = torch.from_numpy(x).float()
        if x_t.ndim == 3:
            x_t = x_t.permute(2, 0, 1).unsqueeze(0)
        return self.cst(x_t, return_stack=True)

    def forward(self, x):
        edge_features = {}
        x = self.get_edge_map(x)

        for name, block in self.edge_encoder_blocks.items():
            x = block(x)
            edge_features[name] = x

        return edge_features


if __name__ == "__main__":
    import cv2
    import matplotlib.pyplot as plt

    dummy_input = torch.rand(
        2,
        3,
        256,
        256,
        dtype=torch.float32,
    )

    encoder = EdgeMapEncoder(
        in_channels=3,
        out_channels=(64, 128, 128, 256),
    )

    skips = encoder(dummy_input)

    print("---Edge Encoder Layer Output Shapes ---")
    print(f"Input Shape:        {dummy_input.shape}")
    print(f"Skip 256 Level:     {skips['skip_l3'].shape}")
    print(f"Skip 128 Level:     {skips['skip_l2'].shape}")
    print(f"Skip 64 Level:      {skips['skip_l1'].shape}")
    print(f"Bottleneck Output:  {skips['bottleneck'].shape}")

    edge_tensor = encoder.get_edge_map(dummy_input)
    print(f"Edge Tensor Shape:   {edge_tensor.shape}")
    print("Vectorized EdgeMapEncoder executed successfully!")