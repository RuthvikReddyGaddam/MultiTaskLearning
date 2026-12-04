# datasets/multitask_collate.py

from typing import List, Dict, Any, Optional
import torch
import torch.nn.functional as F


def compute_4class_target(
    instance_masks: torch.Tensor,
    gap_kernel_size: int = 5,
    gap_exclusion_radius: int = 1,
    touching_radius: int = 1,
    touching_connectivity: int = 4,
    kernel_size: Optional[int] = None,
    **kwargs,
) -> torch.Tensor:
    """
    Vectorized GPU-compatible computation converting [B, 1, H, W] (or [B, H, W])
    instance ID masks into the exact J4 4-class semantic masks:
      0: Background (Outside cells/glands)
      1: Cell Interior (M_cell, non-touching cell body pixels)
      2: Touching Region (Cell pixels directly adjacent to / within touching_radius of a different instance)
      3: Gap (Background pixels in narrow spaces between cells via Bottom-Hat: Closing(M) - M)

    Args:
        instance_masks: [B, 1, H, W] or [B, H, W] integer instance masks.
        gap_kernel_size: Morphological closing kernel size for bottom-hat transform (default: 5).
        gap_exclusion_radius: Pixel buffer around gaps to enforce mutual exclusivity (default: 1).
        touching_radius: Pixel radius to expand the touching contact interface (default: 1).
        touching_connectivity: 4 or 8 connectivity for seam detection (default: 4).
        kernel_size: Backward-compatible alias for gap_kernel_size.

    Returns:
        target_4class: [B, H, W] long tensor with values in {0, 1, 2, 3}.
    """
    if kernel_size is not None:
        gap_kernel_size = kernel_size

    if instance_masks.ndim == 4:
        inst = instance_masks.long()
    else:
        inst = instance_masks.unsqueeze(1).long()

    fg = (inst > 0).float()

    # 1. Morphological Bottom-Hat Transform on background:
    # Gap pixels are BACKGROUND pixels in narrow valleys/crevices between cells:
    # BTH(M) = Closing(M) - M (strictly where inst == 0)
    k_gap = max(1, int(gap_kernel_size))
    if k_gap % 2 == 0:
        k_gap += 1
    pad = k_gap // 2
    dilated = F.max_pool2d(fg, kernel_size=k_gap, stride=1, padding=pad)
    closed = -F.max_pool2d(-dilated, kernel_size=k_gap, stride=1, padding=pad)
    gap_mask = ((closed - fg) > 0.5) & (inst == 0)

    # 2. Touching Region (Class 2):
    # FOREGROUND pixels that touch a DIFFERENT cell instance in their neighborhood.
    # Note: Isolated cells have NO touching region.
    shifts = [
        F.pad(inst[:, :, 1:, :], (0, 0, 0, 1), value=0),      # up
        F.pad(inst[:, :, :-1, :], (0, 0, 1, 0), value=0),     # down
        F.pad(inst[:, :, :, 1:], (0, 1, 0, 0), value=0),      # left
        F.pad(inst[:, :, :, :-1], (1, 0, 0, 0), value=0),     # right
    ]
    if touching_connectivity == 8:
        shifts += [
            F.pad(inst[:, :, 1:, 1:], (0, 1, 0, 1), value=0),     # up-left
            F.pad(inst[:, :, 1:, :-1], (1, 0, 0, 1), value=0),    # up-right
            F.pad(inst[:, :, :-1, 1:], (0, 1, 1, 0), value=0),    # down-left
            F.pad(inst[:, :, :-1, :-1], (1, 0, 1, 0), value=0),   # down-right
        ]

    seam_touching = torch.zeros_like(inst, dtype=torch.bool)
    is_fg = (inst > 0)
    for s in shifts:
        seam_touching |= (is_fg & (s > 0) & (inst != s))

    # Expand touching region by touching_radius within the foreground
    if touching_radius > 1:
        k_touch = 2 * touching_radius + 1
        pad_t = touching_radius
        touching_expanded = F.max_pool2d(seam_touching.float(), kernel_size=k_touch, stride=1, padding=pad_t) > 0.5
        touching_mask = touching_expanded & is_fg
    else:
        touching_mask = seam_touching

    # Strict Mutual Exclusivity:
    # If a region has a gap, it cannot be touching.
    if gap_exclusion_radius > 0:
        k_excl = 2 * gap_exclusion_radius + 1
        pad_e = gap_exclusion_radius
        gap_zone = F.max_pool2d(gap_mask.float(), kernel_size=k_excl, stride=1, padding=pad_e) > 0.5
        touching_mask = touching_mask & (~gap_zone) & is_fg

    # 3. Cell Interior (Class 1):
    # Foreground pixels that are NOT touching another instance.
    interior_mask = is_fg & (~touching_mask)

    # Safety check: ensure small instances touching others do not completely disappear
    target_4class = torch.zeros_like(inst, dtype=torch.long)
    target_4class[interior_mask] = 1
    target_4class[touching_mask] = 2
    target_4class[gap_mask] = 3

    return target_4class.squeeze(1)


def compute_3class_target(
    instance_masks: torch.Tensor,
    boundary_width: int = 1,
) -> torch.Tensor:
    """
    Computes 3-class target map [B, H, W]:
      0: Background (bg)
      1: Foreground / Interior (fg)
      2: Border from eroding instances (border)
    """
    if instance_masks.ndim == 4:
        inst = instance_masks.long()
    else:
        inst = instance_masks.unsqueeze(1).long()

    # Detect boundary of instances: pixels whose 4-neighbor differs from current instance
    shifts = [
        F.pad(inst[:, :, 1:, :], (0, 0, 0, 1), value=0),      # up
        F.pad(inst[:, :, :-1, :], (0, 0, 1, 0), value=0),     # down
        F.pad(inst[:, :, :, 1:], (0, 1, 0, 0), value=0),      # left
        F.pad(inst[:, :, :, :-1], (1, 0, 0, 0), value=0),     # right
    ]
    is_fg = (inst > 0)
    boundary = torch.zeros_like(inst, dtype=torch.bool)
    for s in shifts:
        boundary |= (is_fg & (inst != s))

    if boundary_width > 1:
        k_b = 2 * boundary_width + 1
        boundary = (F.max_pool2d(boundary.float(), kernel_size=k_b, stride=1, padding=boundary_width) > 0.5) & is_fg

    interior = is_fg & (~boundary)
    target_3class = torch.zeros_like(inst, dtype=torch.long)
    target_3class[interior] = 1
    target_3class[boundary] = 2
    return target_3class.squeeze(1)


class MultiTaskCollateFn:
    """
    Collate function for multi-task learning across GLaS, MoNuSeg, and MoNuSAC,
    providing 4-class boundary/gap target maps via Bottom-Hat transform:
      0: Background
      1: Interior
      2: Boundary
      3: Gap

    Handles missing target maps gracefully:
      - 'class_map':  Padded with ignore_index (-1) for GLaS and MoNuSeg.
      - 'class_mask': Padded with 0.0 for GLaS and MoNuSeg.

    Supplies boolean indicator masks for routing features to decoupled model heads:
      - 'is_gland':    [B] bool (True for GLaS)
      - 'is_cell_seg': [B] bool (True for MoNuSeg and MoNuSAC)
      - 'is_cell_cls': [B] bool (True for MoNuSAC)
      - 'is_monuseg':  [B] bool (True for MoNuSeg)
      - 'is_monusac':  [B] bool (True for MoNuSAC)
    """
    def __init__(
        self,
        ignore_index: int = -1,
        num_classes: int = 5,
        check_equal_split: bool = True,
        gap_kernel_size: int = 5,
        gap_exclusion_radius: int = 1,
        touching_radius: int = 1,
        touching_connectivity: int = 4,
        boundary_width: int = 1,
        **kwargs,
    ):
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.check_equal_split = check_equal_split
        self.gap_kernel_size = gap_kernel_size
        self.gap_exclusion_radius = gap_exclusion_radius
        self.touching_radius = touching_radius
        self.touching_connectivity = touching_connectivity
        self.boundary_width = boundary_width

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)
        if B == 0:
            return {}

        # Always group into GLaS (512x512) and Cell (256x256: MoNuSeg + MoNuSAC) sub-batches
        task_id_map = {"glas": 0, "monuseg": 1, "monusac": 2}
        gland_items = []
        cell_items = []
        for b in batch:
            tid = b.get("task_id", task_id_map.get(str(b.get("task_name", "")).lower(), 0))
            if int(tid) == 0:
                gland_items.append(b)
            else:
                cell_items.append(b)

        out: Dict[str, Any] = {"mixed_resolution": True}
        if gland_items:
            out["gland"] = self._collate_uniform(gland_items)
        if cell_items:
            out["cell"] = self._collate_uniform(cell_items)
        return out

    def _collate_uniform(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)
        if B == 0:
            return {}

        # 1. Images: [B, 3, H, W]
        images = torch.stack([b["image"] for b in batch], dim=0)

        # 2. Binary masks: [B, 1, H, W] strictly in {0.0, 1.0}
        binary_masks = torch.stack([(b["binary_mask"] > 0).float() for b in batch], dim=0)

        # 2b. Per-instance boundary masks: [B, 1, H, W] strictly in {0.0, 1.0}
        _, _, H, W = images.shape
        boundary_list = []
        for b in batch:
            bm = b.get("boundary_mask")
            if bm is not None:
                if bm.ndim == 2:
                    bm = bm.unsqueeze(0)
                boundary_list.append((bm > 0).float())
            else:
                boundary_list.append(torch.zeros((1, H, W), dtype=torch.float32))
        boundary_masks = torch.stack(boundary_list, dim=0)

        # 3. Target masks: [B, H, W]
        if all("target_4class" in b for b in batch):
            target_4class = torch.stack([b["target_4class"] for b in batch], dim=0)
        elif all("instance_mask" in b for b in batch):
            inst_masks = torch.stack([b["instance_mask"] for b in batch], dim=0)
            target_4class = compute_4class_target(
                inst_masks,
                gap_kernel_size=self.gap_kernel_size,
                gap_exclusion_radius=self.gap_exclusion_radius,
                touching_radius=self.touching_radius,
                touching_connectivity=self.touching_connectivity,
            )
        else:
            target_4class = binary_masks.squeeze(1).long()

        if all("target_3class" in b for b in batch):
            target_3class = torch.stack([b["target_3class"] for b in batch], dim=0)
        elif all("instance_mask" in b for b in batch):
            inst_masks = torch.stack([b["instance_mask"] for b in batch], dim=0)
            target_3class = compute_3class_target(
                inst_masks,
                boundary_width=self.boundary_width,
            )
        else:
            target_3class = binary_masks.squeeze(1).long()

        # 4. Flow maps [B, 2, H, W] and SDFs [B, H, W]
        _, _, H, W = images.shape
        if all("hv_map" in b and b["hv_map"] is not None for b in batch):
            hv_maps = torch.stack([b["hv_map"] for b in batch], dim=0)
        else:
            hv_maps = torch.zeros((B, 2, H, W), dtype=torch.float32)

        sdf_list = []
        for b in batch:
            s = b.get("sdf")
            if s is not None:
                if s.ndim == 2:
                    s = s.unsqueeze(0)
                sdf_list.append(s.float())
            else:
                sdf_list.append(torch.zeros((1, H, W), dtype=torch.float32))
        sdfs = torch.stack(sdf_list, dim=0)

        # 5. Class maps: [B, H, W]
        class_maps_list = []
        for b in batch:
            if "class_map" in b and b["class_map"] is not None:
                class_maps_list.append(b["class_map"])
            elif "class_mask" in b and b["class_mask"] is not None:
                cm = b["class_mask"]
                if cm.ndim == 3 and cm.shape[0] == self.num_classes:
                    class_maps_list.append(cm.argmax(dim=0))
                else:
                    class_maps_list.append(cm.squeeze().long())
            else:
                class_maps_list.append(torch.full((H, W), self.ignore_index, dtype=torch.long))
        class_maps = torch.stack(class_maps_list, dim=0)

        # 6. Task IDs: [B]
        task_id_map = {"glas": 0, "monuseg": 1, "monusac": 2}
        task_ids = torch.tensor([
            b.get("task_id", task_id_map.get(str(b.get("task_name", "")).lower(), 0))
            for b in batch
        ], dtype=torch.long)

        # 7. Boolean indicator masks
        is_gland = (task_ids == 0)
        is_monuseg = (task_ids == 1)
        is_monusac = (task_ids == 2)
        is_cell_seg = is_monuseg | is_monusac
        is_cell_cls = is_monusac

        # 8. 5-Channel class mask: [B, 5, H, W]
        if any("class_mask" in b and b["class_mask"] is not None for b in batch):
            class_masks = torch.zeros((B, self.num_classes, H, W), dtype=torch.float32)
            for i, b in enumerate(batch):
                if "class_mask" in b and b["class_mask"] is not None:
                    class_masks[i] = b["class_mask"]
        else:
            class_masks = None

        # 9. Loss masks: [B, 1, H, W] indicating valid original GT vs padded reflection
        loss_mask_list = []
        for b in batch:
            lm = b.get("loss_mask") if b.get("loss_mask") is not None else b.get("mask")
            if lm is not None:
                if lm.ndim == 2:
                    lm = lm.unsqueeze(0)
                loss_mask_list.append(lm.float())
            else:
                loss_mask_list.append(torch.ones((1, H, W), dtype=torch.float32))
        loss_masks = torch.stack(loss_mask_list, dim=0)

        return {
            "image": images,                     # [B, 3, H, W]
            "target_4class": target_4class,     # [B, H, W] {0: bg, 1: inside, 2: boundary, 3: gap}
            "target_3class": target_3class,     # [B, H, W] {0: bg, 1: inside, 2: boundary}
            "binary_mask": binary_masks,         # [B, 1, H, W]
            "boundary_mask": boundary_masks,     # [B, 1, H, W]
            "mask": loss_masks,                  # Loss weighting mask (valid original GT)
            "loss_mask": loss_masks,             # Explicit loss mask
            "hv_map": hv_maps,                   # [B, 2, H, W]
            "sdf": sdfs,                         # [B, 1, H, W]
            "class_map": class_maps,             # [B, H, W] (-1 for non-MoNuSAC)
            "class_mask": class_masks,           # [B, 5, H, W]
            "task_id": task_ids,                 # [B]
            "task_ids": task_ids,                # [B] alias
            "is_gland": is_gland,               # [B] bool
            "is_cell_seg": is_cell_seg,         # [B] bool
            "is_cell_cls": is_cell_cls,         # [B] bool
            "is_monuseg": is_monuseg,           # [B] bool
            "is_monusac": is_monusac,           # [B] bool
            "patch_names": [b.get("patch_name", f"patch_{i}") for i, b in enumerate(batch)],
        }


__all__ = ["compute_4class_target", "compute_3class_target", "MultiTaskCollateFn"]
