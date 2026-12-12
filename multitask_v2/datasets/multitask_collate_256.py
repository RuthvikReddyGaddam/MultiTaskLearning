# datasets/multitask_collate_256.py
"""
Independent uniform-resolution collate function for 256x256 multi-task batches
(GLaS 256x256 + MoNuSeg 256x256 + MoNuSAC 256x256).

Stacks all samples into a single unified [B, 3, H, W] batch (`mixed_resolution=False`)
while preserving per-sample `hv_map` flow targets for cell tasks and zeroing them
only for flow-free gland samples.
"""

from typing import List, Dict, Any, Optional, Tuple
import torch

from datasets.multitask_collate import compute_4class_target, compute_3class_target


class Uniform256MultiTaskCollateFn:
    """
    Collate function for uniform 256x256 multi-task training/validation across
    GLaS, MoNuSeg, and MoNuSAC.
    """

    def __init__(
        self,
        ignore_index: int = -1,
        num_classes: int = 5,
        expected_size: Optional[Tuple[int, int]] = (256, 256),
        gap_kernel_size: int = 5,
        gap_exclusion_radius: int = 1,
        touching_radius: int = 1,
        touching_connectivity: int = 4,
        boundary_width: int = 1,
    ):
        self.ignore_index = int(ignore_index)
        self.num_classes = int(num_classes)
        self.expected_size = tuple(expected_size) if expected_size is not None else None
        self.gap_kernel_size = int(gap_kernel_size)
        self.gap_exclusion_radius = int(gap_exclusion_radius)
        self.touching_radius = int(touching_radius)
        self.touching_connectivity = int(touching_connectivity)
        self.boundary_width = int(boundary_width)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)
        if B == 0:
            return {}

        shapes = {tuple(b["image"].shape[-2:]) for b in batch}
        if len(shapes) != 1:
            raise ValueError(
                f"[Uniform256MultiTaskCollateFn] All samples in a uniform batch must share "
                f"spatial size, got {sorted(shapes)}."
            )
        H, W = next(iter(shapes))
        if self.expected_size is not None and (H, W) != self.expected_size:
            raise ValueError(
                f"[Uniform256MultiTaskCollateFn] Expected spatial size {self.expected_size}, "
                f"got {(H, W)}."
            )

        # 1. Images [B, 3, H, W] and binary masks [B, 1, H, W]
        images = torch.stack([b["image"] for b in batch], dim=0)
        binary_masks = torch.stack([(b["binary_mask"] > 0).float() for b in batch], dim=0)

        # 2. Boundary masks [B, 1, H, W]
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

        # 3. 4-class and 3-class J-reg targets [B, H, W]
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
            target_3class = compute_3class_target(inst_masks, boundary_width=self.boundary_width)
        else:
            target_3class = binary_masks.squeeze(1).long()

        # 4. Per-sample Flow maps [B, 2, H, W] — preserve cell flows even when GLaS has None
        hv_maps = torch.zeros((B, 2, H, W), dtype=torch.float32)
        for i, b in enumerate(batch):
            hv = b.get("hv_map")
            if hv is None:
                hv = b.get("flow")
            if hv is not None:
                if hv.ndim == 3 and hv.shape[-1] == 2 and hv.shape[0] != 2:
                    hv = hv.permute(2, 0, 1)
                hv_maps[i] = hv.float()

        # 5. Signed distance fields [B, 1, H, W]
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

        # 6. Class maps [B, H, W] (-1 ignore_index for GLaS and MoNuSeg)
        class_maps_list = []
        for b in batch:
            if b.get("class_map") is not None:
                class_maps_list.append(b["class_map"])
            elif b.get("class_mask") is not None:
                cm = b["class_mask"]
                if cm.ndim == 3 and cm.shape[0] == self.num_classes:
                    class_maps_list.append(cm.argmax(dim=0))
                else:
                    class_maps_list.append(cm.squeeze().long())
            else:
                class_maps_list.append(torch.full((H, W), self.ignore_index, dtype=torch.long))
        class_maps = torch.stack(class_maps_list, dim=0)

        # 7. Task IDs and boolean routing masks
        task_id_map = {"glas": 0, "monuseg": 1, "monusac": 2}
        task_ids = torch.tensor(
            [b.get("task_id", task_id_map.get(str(b.get("task_name", "")).lower(), 0)) for b in batch],
            dtype=torch.long,
        )
        is_gland = task_ids == 0
        is_monuseg = task_ids == 1
        is_monusac = task_ids == 2
        is_cell_seg = is_monuseg | is_monusac
        is_cell_cls = is_monusac

        # 8. Optional 5-channel phenotype mask [B, 5, H, W]
        if any(b.get("class_mask") is not None for b in batch):
            class_masks = torch.zeros((B, self.num_classes, H, W), dtype=torch.float32)
            for i, b in enumerate(batch):
                if b.get("class_mask") is not None:
                    class_masks[i] = b["class_mask"]
        else:
            class_masks = None

        # 9. Valid tissue loss masks [B, 1, H, W]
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
            "mixed_resolution": False,
            "image": images,
            "target_4class": target_4class,
            "target_3class": target_3class,
            "binary_mask": binary_masks,
            "boundary_mask": boundary_masks,
            "mask": loss_masks,
            "loss_mask": loss_masks,
            "hv_map": hv_maps,
            "sdf": sdfs,
            "class_map": class_maps,
            "class_mask": class_masks,
            "task_id": task_ids,
            "task_ids": task_ids,
            "is_gland": is_gland,
            "is_cell_seg": is_cell_seg,
            "is_cell_cls": is_cell_cls,
            "is_monuseg": is_monuseg,
            "is_monusac": is_monusac,
            "patch_names": [b.get("patch_name", f"patch_{i}") for i, b in enumerate(batch)],
        }


__all__ = ["Uniform256MultiTaskCollateFn"]
