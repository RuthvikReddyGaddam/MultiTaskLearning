# SDENetFusionPointGrad/EdgeMapEncoder/EdgeMap.py
"""
Color Structure Tensor (CST) Edge Extraction in PyTorch.
Vectorized implementation supporting batched 4D tensors [B, C, H, W] directly on GPU/CPU
using 2D depthwise convolutions for Sobel derivatives and Gaussian window integration.
"""

from typing import Tuple, Union, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ColorStructureTensor(nn.Module):
    """
    Pure PyTorch vectorized Color Structure Tensor (CST) edge feature extractor.
    Operates directly on [B, C, H, W] tensors on device (CUDA / CPU) with zero CPU transfers.
    
    1. Computes spatial derivatives (Ix, Iy) across all channels using 3x3 Sobel filters.
    2. Computes structure tensor outer product components (Jxx, Jyy, Jxy) summed across color channels.
    3. Applies 3x3 Gaussian smoothing across tensor components.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.in_channels = in_channels

        # Sobel derivative kernels (OpenCV BORDER_DEFAULT / BORDER_REFLECT_101 equivalent)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        # 3x3 Gaussian kernel (sigma=0 in OpenCV)
        gaussian = (
            torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            ).view(1, 1, 3, 3)
            / 16.0
        )

        self.register_buffer("sobel_x", sobel_x.repeat(in_channels, 1, 1, 1), persistent=False)
        self.register_buffer("sobel_y", sobel_y.repeat(in_channels, 1, 1, 1), persistent=False)
        self.register_buffer("gaussian", gaussian.repeat(3, 1, 1, 1), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        return_stack: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: Input image tensor [B, C, H, W] or [C, H, W].
            return_stack: If True, returns stacked [B, 3, H, W] containing (Jxx, Jyy, Jxy).
                          If False, returns tuple (trace, Jxx, Jyy, Jxy).
        """
        orig_ndim = x.ndim
        if orig_ndim == 3:
            x = x.unsqueeze(0)

        b, c, h, w = x.shape

        # Dynamically adapt Sobel buffers if input channel count differs from initialized
        if c != self.in_channels:
            sobel_x = self.sobel_x[:1].repeat(c, 1, 1, 1)
            sobel_y = self.sobel_y[:1].repeat(c, 1, 1, 1)
        else:
            sobel_x = self.sobel_x
            sobel_y = self.sobel_y

        # 1. Spatial derivatives via depthwise 3x3 convolution with reflection padding
        padded_x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        Ix = F.conv2d(padded_x, sobel_x, groups=c)
        Iy = F.conv2d(padded_x, sobel_y, groups=c)

        # 2. Color Structure Tensor components summed over color channels
        Jxx = torch.sum(Ix ** 2, dim=1, keepdim=True)
        Jyy = torch.sum(Iy ** 2, dim=1, keepdim=True)
        Jxy = torch.sum(Ix * Iy, dim=1, keepdim=True)

        # 3. Local window Gaussian integration (depthwise over 3 tensor channels)
        J = torch.cat([Jxx, Jyy, Jxy], dim=1)
        padded_J = F.pad(J, (1, 1, 1, 1), mode="reflect")
        J_blurred = F.conv2d(padded_J, self.gaussian, groups=3)

        if return_stack:
            return J_blurred.squeeze(0) if orig_ndim == 3 else J_blurred

        Jxx_b = J_blurred[:, 0:1]
        Jyy_b = J_blurred[:, 1:2]
        Jxy_b = J_blurred[:, 2:3]
        trace = Jxx_b + Jyy_b

        if orig_ndim == 3:
            return trace.squeeze(0), Jxx_b.squeeze(0), Jyy_b.squeeze(0), Jxy_b.squeeze(0)
        return trace, Jxx_b, Jyy_b, Jxy_b


def color_structure_tensor_edges(
    img: Union[torch.Tensor, np.ndarray],
) -> Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Vectorized computation of spatial derivatives and Color Structure Tensor components in PyTorch.
    Supports:
      - torch.Tensor: [B, C, H, W], [C, H, W], or [H, W, C]
      - np.ndarray:   [H, W, C] or [H, W]
    Returns (trace, Jxx, Jyy, Jxy) in the same framework (Tensor or ndarray) as the input.
    """
    if isinstance(img, torch.Tensor):
        x = img.float()
        orig_ndim = x.ndim
        if orig_ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 3:
            if x.shape[-1] in (1, 3, 4) and x.shape[0] not in (1, 3, 4):
                x = x.permute(2, 0, 1).unsqueeze(0)
            else:
                x = x.unsqueeze(0)

        cst = ColorStructureTensor(in_channels=x.shape[1]).to(device=x.device, dtype=x.dtype)
        trace, Jxx, Jyy, Jxy = cst(x, return_stack=False)

        if orig_ndim <= 3:
            return trace.squeeze(0), Jxx.squeeze(0), Jyy.squeeze(0), Jxy.squeeze(0)
        return trace, Jxx, Jyy, Jxy

    elif isinstance(img, np.ndarray):
        img_np = img.astype(np.float32)
        if img_np.ndim == 2:
            img_t = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)
        elif img_np.ndim == 3:
            img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
        else:
            img_t = torch.from_numpy(img_np)

        cst = ColorStructureTensor(in_channels=img_t.shape[1])
        with torch.no_grad():
            trace, Jxx, Jyy, Jxy = cst(img_t, return_stack=False)

        return (
            trace.squeeze().cpu().numpy(),
            Jxx.squeeze().cpu().numpy(),
            Jyy.squeeze().cpu().numpy(),
            Jxy.squeeze().cpu().numpy(),
        )
    else:
        raise TypeError(f"Unsupported input type for color_structure_tensor_edges: {type(img)}")


def edges_from_grads(
    img: Union[torch.Tensor, np.ndarray],
) -> Union[torch.Tensor, np.ndarray]:
    """
    Computes gradient magnitude edges across color channels using vectorized PyTorch operations.
    Smooths input with Gaussian filter, computes Sobel spatial derivatives, and sums magnitudes.
    """
    if isinstance(img, torch.Tensor):
        x = img.float()
        orig_ndim = x.ndim
        if orig_ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 3:
            if x.shape[-1] in (1, 3, 4) and x.shape[0] not in (1, 3, 4):
                x = x.permute(2, 0, 1).unsqueeze(0)
            else:
                x = x.unsqueeze(0)

        c = x.shape[1]
        gaussian = (
            torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32, device=x.device).view(1, 1, 3, 3) / 16.0
        ).repeat(c, 1, 1, 1)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=x.device
        ).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32, device=x.device
        ).view(1, 1, 3, 3).repeat(c, 1, 1, 1)

        x_smooth = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), gaussian, groups=c)
        Ix = F.conv2d(F.pad(x_smooth, (1, 1, 1, 1), mode="reflect"), sobel_x, groups=c)
        Iy = F.conv2d(F.pad(x_smooth, (1, 1, 1, 1), mode="reflect"), sobel_y, groups=c)

        grad_mag = torch.sqrt(torch.sum(Ix**2 + Iy**2, dim=1, keepdim=True))
        if orig_ndim <= 3:
            return grad_mag.squeeze(0)
        return grad_mag

    elif isinstance(img, np.ndarray):
        img_np = img.astype(np.float32)
        if img_np.ndim == 2:
            img_t = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)
        elif img_np.ndim == 3:
            img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
        else:
            img_t = torch.from_numpy(img_np)

        with torch.no_grad():
            res = edges_from_grads(img_t)
        return res.squeeze().cpu().numpy()
    else:
        raise TypeError(f"Unsupported input type for edges_from_grads: {type(img)}")


def remap_edges(
    img: Union[torch.Tensor, np.ndarray],
) -> Union[torch.Tensor, np.ndarray]:
    """Normalizes edge map to [0, 1] range."""
    if isinstance(img, torch.Tensor):
        image = img.float()
        if image.ndim >= 2:
            min_val = image.amin(dim=(-2, -1), keepdim=True)
            max_val = image.amax(dim=(-2, -1), keepdim=True)
        else:
            min_val = image.min()
            max_val = image.max()
        return (image - min_val) / (max_val - min_val + 1e-8)
    elif isinstance(img, np.ndarray):
        image = img.astype(np.float32).copy()
        min_value = float(image.min())
        max_value = float(image.max())
        return (image - min_value) / (max_value - min_value + 1e-8)
    else:
        raise TypeError(f"Unsupported input type for remap_edges: {type(img)}")


__all__ = [
    "ColorStructureTensor",
    "color_structure_tensor_edges",
    "edges_from_grads",
    "remap_edges",
]
