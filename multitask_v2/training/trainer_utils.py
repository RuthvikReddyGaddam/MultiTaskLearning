# training/trainer_utils.py
"""
Utilities for parsing model outputs, resolving ground truth targets based on task
and head configuration, runtime compatibility wrapping for loss components, and formatting
loss metrics across all single-task and multi-task training runs.
"""

from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn.functional as F

from losses.DiceLoss import DiceLoss
from losses.TopologyLoss import TopologyLoss
from losses.JRegLoss import JRegLoss
from losses.FlowLoss import FlowLoss
from losses.BCELoss import BCELoss

# -------------------------------------------------------------------------
# Runtime Non-Invasive Loss Compatibility Wrappers
# (Ensures loss components receive the exact tensors, shapes, and keyword arguments
# they require without modifying any files in losses/)
# -------------------------------------------------------------------------

# 1. DiceLoss: accept mask=None, **kwargs, and adapt target shapes & device
_orig_dice_forward = DiceLoss.forward

def _safe_dice_forward(self, logits: torch.Tensor, targets: torch.Tensor, *args, mask=None, **kwargs) -> torch.Tensor:
    if targets.device != logits.device:
        targets = targets.to(logits.device)
    # If logits is multiclass [B, C, H, W] (C > 1) but targets is [B, H, W]
    if logits.ndim == 4 and logits.shape[1] > 1:
        num_cls = logits.shape[1]
        if targets.ndim == 3:
            valid_mask = (targets >= 0) & (targets < num_cls)
            clamped = targets.clamp(0, num_cls - 1).long()
            targets = F.one_hot(clamped, num_classes=num_cls).permute(0, 3, 1, 2).float()
            if not valid_mask.all():
                targets = targets * valid_mask.unsqueeze(1).float()
        elif targets.ndim == 4 and targets.shape[1] == 1:
            valid_mask = (targets >= 0) & (targets < num_cls)
            clamped = targets.clamp(0, num_cls - 1).squeeze(1).long()
            targets = F.one_hot(clamped, num_classes=num_cls).permute(0, 3, 1, 2).float()
            if not valid_mask.all():
                targets = targets * valid_mask.float()
    elif logits.ndim == 4 and logits.shape[1] == 1:
        if targets.ndim == 3:
            targets = targets.unsqueeze(1).float()
        elif targets.ndim == 4 and targets.shape[1] > 1:
            # Multi-class target passed to binary head: treat classes > 0 as foreground
            targets = (targets[:, 1:].sum(dim=1, keepdim=True) > 0).float()
        else:
            targets = (targets > 0).float()
    return _orig_dice_forward(self, logits, targets, mask=mask, **kwargs)

DiceLoss.forward = _safe_dice_forward

# 2. TopologyLoss: ensure target is [B, H, W] or [B, 1, H, W] foreground, and sdf is tensor & device aligned
_orig_topo_forward = TopologyLoss.forward

def _safe_topo_forward(self, logits: torch.Tensor, target: torch.Tensor, sdf: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
    if sdf is None:
        sdf = torch.zeros((logits.shape[0], logits.shape[-2], logits.shape[-1]), device=logits.device, dtype=logits.dtype)
    elif sdf.device != logits.device:
        sdf = sdf.to(logits.device)
    if target.device != logits.device:
        target = target.to(logits.device)
    if target.ndim == 4 and target.shape[1] > 1:
        # Multi-class one-hot target: derive single foreground channel (classes > 0)
        target = (target[:, 1:].sum(dim=1, keepdim=True) > 0).float()
    return _orig_topo_forward(self, logits, target, sdf, mask=mask, **kwargs)

TopologyLoss.forward = _safe_topo_forward

# 3. JRegLoss: handle dynamic class count, device alignment, and target formatting
_orig_jreg_forward = JRegLoss.forward

def _safe_jreg_forward(self, logits: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
    B, C, H, W = logits.shape
    if target.device != logits.device:
        target = target.to(logits.device)
    if C != self.num_classes:
        # Dynamically adapt pair weights to match logits channel dimension
        weights = torch.full((C, C), 0.05, dtype=torch.float32, device=logits.device)
        weights.fill_diagonal_(0.0)
        self.pair_weights = weights
        self.num_classes = C
    elif hasattr(self, "pair_weights") and self.pair_weights is not None:
        if self.pair_weights.device != logits.device:
            self.pair_weights = self.pair_weights.to(logits.device)
        # Ensure diagonal weights are 0.0 so constant ln(2) floor is eliminated
        if self.pair_weights.diagonal().any():
            self.pair_weights.fill_diagonal_(0.0)
    return _orig_jreg_forward(self, logits, target, mask=mask, **kwargs)

JRegLoss.forward = _safe_jreg_forward

# 4. FlowLoss: ensure mask is single channel [B, 1, H, W] or [B, H, W] & device aligned
_orig_flow_forward = FlowLoss.forward

def _safe_flow_forward(self, pred_flow: torch.Tensor, gt_flow: torch.Tensor, mask: Optional[torch.Tensor] = None, fg_mask: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
    if gt_flow.device != pred_flow.device:
        gt_flow = gt_flow.to(pred_flow.device)
    if mask is not None:
        if mask.device != pred_flow.device:
            mask = mask.to(pred_flow.device)
        if mask.ndim == 4 and mask.shape[1] > 1:
            mask = (mask[:, 1:].sum(dim=1, keepdim=True) > 0).float()
        elif mask.ndim == 3:
            mask = mask.unsqueeze(1)
    return _orig_flow_forward(self, pred_flow, gt_flow, mask=mask, fg_mask=fg_mask, **kwargs)

FlowLoss.forward = _safe_flow_forward

# 5. BCELoss: ensure logits and target match shapes & device
_orig_bce_forward = BCELoss.forward

def _safe_bce_forward(self, logits: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
    if hasattr(self, "pos_weight") and self.pos_weight is not None:
        if self.pos_weight.device != logits.device:
            self.pos_weight = self.pos_weight.to(logits.device)
    if target.device != logits.device:
        target = target.to(logits.device)
    if logits.ndim == 4 and logits.shape[1] == 1 and target.ndim == 3:
        target = target.unsqueeze(1)
    elif logits.ndim == 4 and logits.shape[1] == 1 and target.ndim == 4 and target.shape[1] > 1:
        target = (target[:, 1:].sum(dim=1, keepdim=True) > 0).float()
    # Always strictly binarize {0.0, 1.0} to prevent negative BCE on instance ID masks
    target = (target > 0).to(dtype=logits.dtype)
    if mask is not None:
        if mask.device != logits.device:
            mask = mask.to(logits.device)
        if mask.ndim == 3 and logits.ndim == 4:
            mask = mask.unsqueeze(1)
    return _orig_bce_forward(self, logits, target, mask=mask, **kwargs)

BCELoss.forward = _safe_bce_forward


# -------------------------------------------------------------------------
# Target & Model Output Resolution Utilities
# -------------------------------------------------------------------------

def _find_first_tensor(d: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[torch.Tensor]:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def parse_model_outputs(
    outputs: Any,
    task: Optional[str] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Parses outputs from any model (dict, tuple, list, or tensor) into:
      (seg_logits, pred_flow, pred_class)
    """
    if isinstance(outputs, dict):
        # 1. Segmentation logits
        seg_candidates = []
        if task:
            seg_candidates.extend([f"{task}_seg", f"{task}_binary", f"{task}_4class", f"{task}_3class"])
        seg_candidates.extend(["seg", "logits", "segmentation", "gland_seg", "cell_seg"])
        seg_logits = _find_first_tensor(outputs, tuple(seg_candidates))
        if seg_logits is None and len(outputs) > 0:
            seg_logits = next(iter(outputs.values()))

        # 2. Flow regression
        flow_candidates = []
        if task:
            flow_candidates.extend([f"{task}_flow", f"{task}_hv"])
        flow_candidates.extend(["flow", "gland_flow", "cell_flow", "hv"])
        pred_flow = _find_first_tensor(outputs, tuple(flow_candidates))

        # 3. Phenotype classification
        class_candidates = []
        if task:
            class_candidates.extend([f"{task}_class", f"{task}_classes"])
        class_candidates.extend(["classification", "cell_class", "monusac_class", "monusac_classes"])
        pred_class = _find_first_tensor(outputs, tuple(class_candidates))

        return seg_logits, pred_flow, pred_class

    if isinstance(outputs, (tuple, list)):
        seg_logits = outputs[0]
        pred_flow = None
        pred_class = None

        for item in outputs[1:]:
            if item is not None and isinstance(item, torch.Tensor) and item.ndim == 4:
                if item.shape[1] == 2:
                    pred_flow = item
                elif item.shape[1] > 2:
                    pred_class = item
        return seg_logits, pred_flow, pred_class

    # Single tensor
    return outputs, None, None


def resolve_task_target(
    seg_logits: torch.Tensor,
    batch: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matches the ground truth target from batch to the model head architecture:
      - num_classes == 1: binary_mask [B, 1, H, W]
      - num_classes == 2: binary_mask (for flow-based segmentation evaluation)
      - num_classes == 3: target_3class [B, H, W]
      - num_classes >= 4: target_4class [B, H, W]

    Returns:
      (target, pred_fg, gt_fg)
    """
    num_classes = seg_logits.shape[1]

    if num_classes == 1:
        target = batch["binary_mask"].to(device)
        pred_fg = torch.sigmoid(seg_logits) > 0.5
        gt_fg = target > 0.5
    elif num_classes == 2:
        target = batch["binary_mask"].to(device)
        pred_fg = (seg_logits.abs().sum(dim=1, keepdim=True) > 0.05).squeeze(1)
        gt_fg = (target.squeeze(1) if target.ndim == 4 else target) > 0.5
    elif num_classes == 3:
        if "target_3class" in batch:
            target = batch["target_3class"].to(device)
        elif "target_4class" in batch:
            target = batch["target_4class"].to(device).clone()
            target[target == 3] = 0
        else:
            target = batch["binary_mask"].to(device).squeeze(1).long()
        pred_fg = seg_logits.argmax(dim=1) > 0
        gt_fg = target > 0
    else:  # 4-class J-reg
        if "target_4class" in batch:
            target = batch["target_4class"].to(device)
        elif "target_3class" in batch:
            target = batch["target_3class"].to(device)
        else:
            target = batch["binary_mask"].to(device).squeeze(1).long()
        pred_fg = seg_logits.argmax(dim=1) > 0
        gt_fg = target > 0

    return target, pred_fg, gt_fg


def format_loss_components(loss_logs: Dict[str, float]) -> str:
    """Formats loss component dictionary into a clean, human-readable string."""
    components = [
        f"{k[5:] if k.startswith('loss_') else k}: {v:.4f}"
        for k, v in sorted(loss_logs.items())
        if k not in ("total", "total_loss", "loss", "dice", "iou", "score", "cls_acc")
        and not any(m in k for m in ("bin_dice", "bin_iou", "cell_dice", "cell_iou", "ratio"))
    ]
    return ", ".join(components) if components else ""
