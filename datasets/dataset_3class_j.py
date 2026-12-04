# datasets/dataset_3class_j.py
"""
Dedicated Dataset and DataLoader for 3-Class J-Regularization Segmentation.
Supports GLaS, MoNuSeg, and MoNuSAC.
Target schema:
  0: Background
  1: Interior Core
  2: Touching Boundary
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from datasets.utils import load_patch_paths, create_monusac_class_maps
from datasets.multitask_collate import compute_3class_target
from datasets.transforms import get_train_transform
from datasets.monusac_sampler import ClassBalancedMoNuSACDataset


class JReg3ClassDataset(Dataset):
    """
    Dedicated Dataset for 3-Class J-Reg Segmentation.
    """
    def __init__(
        self,
        data_dir: Union[str, Path],
        task: str = "glas",
        target_size: Optional[int] = None,
        patch_size: Optional[int] = None,
        augment: bool = True,
        transform: Optional[Any] = None,
        **kwargs,
    ):
        self.data_dir = Path(data_dir)
        self.task = str(task).lower()
        self.target_size = patch_size or target_size
        self.augment = augment
        self.transform = transform

        if self.transform is None and self.augment:
            self.transform = get_train_transform()

        self.samples: List[tuple] = load_patch_paths(self.data_dir)
        if len(self.samples) == 0:
            raise RuntimeError(f"[JReg3ClassDataset] No patch files found in {self.data_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, mask_path, _ = self.samples[idx]

        # 1. Load image [H, W, 3] -> [3, H, W] float32 in [0, 1]
        image_np = np.load(img_path)
        img_t = torch.from_numpy(image_np).permute(2, 0, 1).float()
        if img_t.max() > 1.0:
            img_t = img_t / 255.0

        # 2. Load precomputed 3-class target [H, W] int64
        t3_path = self.data_dir / "targets_3class" / img_path.name
        if t3_path.exists():
            target_3class = torch.from_numpy(np.load(t3_path)).long()
        else:
            inst_mask = np.load(mask_path)
            if inst_mask.ndim == 3:
                combined = np.zeros(inst_mask.shape[1:], dtype=np.int64)
                offset = 0
                for ch in range(inst_mask.shape[0]):
                    ch_m = inst_mask[ch]
                    fg = ch_m > 0
                    if np.any(fg):
                        combined[fg] = ch_m[fg].astype(np.int64) + offset
                        offset += int(ch_m.max())
                inst_mask = combined
            target_3class = compute_3class_target(torch.from_numpy(inst_mask).unsqueeze(0)).squeeze(0)

        # 3. Load precomputed binary mask [1, H, W] float32
        bin_path = self.data_dir / "binary_masks" / img_path.name
        if bin_path.exists():
            raw_mask = torch.from_numpy(np.load(bin_path))
            if raw_mask.ndim == 3:
                binary_mask = (raw_mask > 0).any(axis=0).float().unsqueeze(0)
            else:
                binary_mask = (raw_mask > 0).float().unsqueeze(0)
        else:
            binary_mask = (target_3class > 0).float().unsqueeze(0)

        # 4. SDF signed distance map [1, H, W] float32
        sdf_path = self.data_dir / "sdfs" / img_path.name
        if sdf_path.exists():
            sdf = torch.from_numpy(np.load(sdf_path)).float().unsqueeze(0)
        else:
            sdf = torch.zeros_like(binary_mask)

        # 5. Loss mask [1, H, W] float32
        loss_mask_path = self.data_dir / "loss_masks" / img_path.name
        if loss_mask_path.exists():
            loss_mask = torch.from_numpy(np.load(loss_mask_path)).float().unsqueeze(0)
        else:
            loss_mask = torch.ones_like(binary_mask)

        # 6. Load precomputed phenotype class map if available (MoNuSAC) [H, W] int64
        cls_path = self.data_dir / "class_maps" / img_path.name
        if cls_path.exists():
            class_map = torch.from_numpy(np.load(cls_path)).long()
        elif self.task == "monusac":
            inst_np = np.load(mask_path) if mask_path.exists() else None
            if inst_np is not None and inst_np.ndim == 3:
                _, _, class_map_2d = create_monusac_class_maps(inst_np)
                class_map = torch.from_numpy(class_map_2d).long()
            else:
                class_map = torch.zeros((img_t.shape[-2], img_t.shape[-1]), dtype=torch.long)
        else:
            class_map = None

        # 7. Pad smaller patches to target_size before augmentation
        H, W = img_t.shape[-2:]
        if self.target_size is not None and (H < self.target_size or W < self.target_size):
            pad_h = max(0, self.target_size - H)
            pad_w = max(0, self.target_size - W)
            pad_tuple = (0, pad_w, 0, pad_h)
            img_t = F.pad(img_t, pad_tuple, value=0.0)
            target_3class = F.pad(target_3class.unsqueeze(0), pad_tuple, value=0).squeeze(0)
            binary_mask = F.pad(binary_mask, pad_tuple, value=0.0)
            sdf = F.pad(sdf, pad_tuple, value=100.0)
            loss_mask = F.pad(loss_mask, pad_tuple, value=0.0)
            if class_map is not None:
                class_map = F.pad(class_map.unsqueeze(0), pad_tuple, value=-1).squeeze(0)

        item = {
            "image": img_t,
            "target": target_3class,
            "target_3class": target_3class,
            "binary_mask": binary_mask,
            "sdf": sdf,
            "loss_mask": loss_mask,
            "task": self.task,
            "id": img_path.stem,
        }
        if class_map is not None:
            item["class_map"] = class_map

        # Apply spatial/geometric augmentations if configured
        if self.transform is not None:
            item = self.transform(item)
            item["target"] = item["target_3class"]

        # Ensure spatial size aligns with target_size (for larger inputs)
        if self.target_size is not None:
            h, w = item["image"].shape[-2:]
            if h != self.target_size or w != self.target_size:
                item["image"] = F.interpolate(
                    item["image"].unsqueeze(0),
                    size=(self.target_size, self.target_size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                item["target_3class"] = F.interpolate(
                    item["target_3class"].unsqueeze(0).unsqueeze(0).float(),
                    size=(self.target_size, self.target_size),
                    mode="nearest",
                ).squeeze(0).squeeze(0).long()
                item["target"] = item["target_3class"]
                item["binary_mask"] = F.interpolate(
                    item["binary_mask"].unsqueeze(0),
                    size=(self.target_size, self.target_size),
                    mode="nearest",
                ).squeeze(0)
                item["sdf"] = F.interpolate(
                    item["sdf"].unsqueeze(0),
                    size=(self.target_size, self.target_size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                item["loss_mask"] = F.interpolate(
                    item["loss_mask"].unsqueeze(0),
                    size=(self.target_size, self.target_size),
                    mode="nearest",
                ).squeeze(0)
                if "class_map" in item and item["class_map"] is not None:
                    item["class_map"] = F.interpolate(
                        item["class_map"].unsqueeze(0).unsqueeze(0).float(),
                        size=(self.target_size, self.target_size),
                        mode="nearest",
                    ).squeeze(0).squeeze(0).long()

        return item


def collate_3class(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    images = torch.stack([b["image"] for b in batch], dim=0)
    targets = torch.stack([b["target_3class"] for b in batch], dim=0)
    binary_masks = torch.stack([b["binary_mask"] for b in batch], dim=0)
    sdfs = torch.stack([b["sdf"] for b in batch], dim=0)
    loss_masks = torch.stack([b["loss_mask"] for b in batch], dim=0)
    ids = [b["id"] for b in batch]

    out = {
        "image": images,
        "target": targets,
        "target_3class": targets,
        "binary_mask": binary_masks,
        "sdf": sdfs,
        "loss_mask": loss_masks,
        "mask": loss_masks,
        "ids": ids,
    }
    if all("class_map" in b and b["class_map"] is not None for b in batch):
        out["class_map"] = torch.stack([b["class_map"] for b in batch], dim=0)
    return out


def create_3class_dataloader(
    config: Dict[str, Any],
    shuffle: bool = True,
    drop_last: bool = True,
    is_val: bool = False,
) -> DataLoader:
    dataset_cfg = config.get("dataset", {})
    training_cfg = config.get("training", {})

    if is_val:
        data_dir = dataset_cfg.get("val_data_dir", dataset_cfg.get("data_dir"))
    else:
        data_dir = dataset_cfg.get("data_dir")

    if data_dir is None:
        raise ValueError("[create_3class_dataloader] `dataset.data_dir` must be provided in config.")

    task = config.get("model", {}).get("task") or dataset_cfg.get("name", "glas")
    patch_size = dataset_cfg.get("patch_size", 512)
    batch_size = training_cfg.get("batch_size", 4)
    num_workers = dataset_cfg.get("num_workers", 2)
    pin_memory = dataset_cfg.get("pin_memory", True)

    dataset = JReg3ClassDataset(
        data_dir=data_dir,
        task=task,
        patch_size=patch_size,
        augment=(not is_val) and training_cfg.get("augment", True),
    )

    if not is_val and str(task).lower() == "monusac" and dataset_cfg.get("class_balance_monusac", False):
        dataset = ClassBalancedMoNuSACDataset(
            dataset,
            patches_per_class=int(dataset_cfg.get("patches_per_class", 160)),
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(not is_val) and shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_3class,
        drop_last=(not is_val) and drop_last,
    )
    return loader
