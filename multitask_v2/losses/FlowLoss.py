# losses/FlowLoss.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowLoss(nn.Module):
    """
    Medial-Axis Flow Vector Loss for 2D flow prediction in (y, x) convention (Fy, Fx).
    Combines:
        1. Foreground L1 coordinate error: |F_pred - F_gt|
        2. Magnitude-weighted cosine angular error: (1 - cos(theta)) * |F_gt|
        3. Vector norm error (magnitude penalty): ||F_pred|| - ||F_gt||
        4. Background flow suppression: |F_pred| on background

    Args:
        l1_weight: Weight for coordinate L1 loss (default: 1.0).
        norm_weight: Weight for vector norm / magnitude loss (default: 1.0).
        cosine_weight: Weight for magnitude-weighted angular cosine loss (default: 0.5).
        bg_weight: Weight for background flow suppression (default: 0.5).
        min_flow_magnitude: Minimum GT magnitude threshold to determine foreground if fg_mask is None.
        eps: Numerical stability constant.
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        norm_weight: float = 1.0,
        cosine_weight: float = 0.5,
        bg_weight: float = 0.5,
        min_flow_magnitude: float = 1e-4,
        eps: float = 1e-6,
        **kwargs,
    ):
        super().__init__()

        # Support backward-compatibility with mse_weight / msge_weight kwargs if passed
        self.l1_weight = float(kwargs.get("mse_weight", l1_weight))
        self.norm_weight = float(kwargs.get("norm_weight", norm_weight))
        self.cosine_weight = float(kwargs.get("cosine_weight", cosine_weight))
        self.bg_weight = float(kwargs.get("bg_weight", bg_weight))
        self.min_flow_magnitude = min_flow_magnitude
        self.eps = eps

    def forward(
        self,
        pred_flow: torch.Tensor,
        gt_flow: torch.Tensor,
        mask: torch.Tensor = None,
        fg_mask: torch.Tensor = None,
        return_components: bool = False,
    ) -> torch.Tensor:

        if pred_flow.shape != gt_flow.shape:
            raise ValueError(f"Predicted shape {pred_flow.shape} and GT flow shape {gt_flow.shape} must match.")

        if pred_flow.ndim != 4 or pred_flow.shape[1] != 2:
            raise ValueError("Expected flow shape [B, 2, H, W].")

        # --------------------------------------------------
        # 1. Magnitudes & Foreground / Background Masks
        # --------------------------------------------------
        pred_mag = torch.sqrt((pred_flow ** 2).sum(dim=1, keepdim=True) + self.eps ** 2)
        gt_mag = torch.sqrt((gt_flow ** 2).sum(dim=1, keepdim=True) + self.eps ** 2)

        if fg_mask is not None:
            if fg_mask.ndim == 3:
                fg_mask = fg_mask.unsqueeze(1)
            raw_fg = (fg_mask > 0.5).to(dtype=pred_flow.dtype)
        else:
            raw_fg = (gt_mag > self.min_flow_magnitude).to(dtype=pred_flow.dtype)

        if mask is not None:
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)

            if mask.shape != pred_flow[:, :1].shape:
                raise ValueError("Mask must have shape [B, 1, H, W] or [B, H, W].")

            valid_mask = (mask > 0.5).to(dtype=pred_flow.dtype)
            fg = raw_fg * valid_mask
            bg = (1.0 - raw_fg) * valid_mask
        else:
            fg = raw_fg
            bg = (1.0 - raw_fg)

        fg_count = fg.sum().clamp_min(1.0)
        bg_count = bg.sum().clamp_min(1.0)

        # --------------------------------------------------
        # 2. Foreground Coordinate L1 Loss
        # --------------------------------------------------
        # |F_y_pred - F_y_gt| + |F_x_pred - F_x_gt|
        l1_err = torch.abs(pred_flow - gt_flow).sum(dim=1, keepdim=True)
        l1_loss = (l1_err * fg).sum() / fg_count

        # --------------------------------------------------
        # 3. Vector Norm Loss (Magnitude Penalty)
        # --------------------------------------------------
        # Penalizes magnitude difference: ||pred_flow|| - ||gt_flow||
        norm_err = torch.abs(pred_mag - gt_mag)
        norm_loss = (norm_err * fg).sum() / fg_count

        # --------------------------------------------------
        # 4. Foreground Magnitude-Weighted Cosine Angular Loss
        # --------------------------------------------------
        if self.cosine_weight > 0.0:
            pred_unit = F.normalize(pred_flow, p=2, dim=1, eps=self.eps)
            gt_unit = F.normalize(gt_flow, p=2, dim=1, eps=self.eps)

            cos_sim = (pred_unit * gt_unit).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
            angular_err = 1.0 - cos_sim

            # Weight by GT magnitude so zero-magnitude points at the exact medial skeleton don't explode
            ang_weight = fg * gt_mag
            ang_weight_count = ang_weight.sum().clamp_min(1.0)
            cosine_loss = (angular_err * ang_weight).sum() / ang_weight_count
        else:
            cosine_loss = torch.tensor(0.0, device=pred_flow.device, dtype=pred_flow.dtype)

        # --------------------------------------------------
        # 5. Background Flow Magnitude Suppression (L1 penalty)
        # --------------------------------------------------
        if self.bg_weight > 0.0:
            bg_loss = (pred_mag * bg).sum() / bg_count
        else:
            bg_loss = torch.tensor(0.0, device=pred_flow.device, dtype=pred_flow.dtype)

        # --------------------------------------------------
        # 6. Combined Flow Loss
        # --------------------------------------------------
        total_loss = (
            self.l1_weight * l1_loss
            + self.norm_weight * norm_loss
            + self.cosine_weight * cosine_loss
            + self.bg_weight * bg_loss
        )

        if return_components:
            return total_loss, {
                "flow_l1": l1_loss.detach(),
                "flow_norm": norm_loss.detach(),
                "flow_cosine": cosine_loss.detach(),
                "flow_bg": bg_loss.detach(),
            }

        return total_loss
