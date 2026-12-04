# datasets/dataset_phenotype.py
"""
Dedicated Dataset and DataLoader for MoNuSAC Nuclear Segmentation and Phenotype Classification.
Phenotype labels:
  0: Background
  1: Epithelial
  2: Lymphocyte
  3: Macrophage
  4: Neutrophil
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from datasets.utils import load_patch_paths, create_monusac_class_maps
from datasets.multitask_collate import compute_4class_target
from datasets.transforms import get_train_transforms
from datasets.monusac_sampler import ClassBalancedMoNuSACDataset


class PhenotypeClassificationDataset(Dataset):
    """
    Dedicated Dataset for MoNuSAC Phenotype Classification and Segmentation.
    """
    def __init__(
        self,
        data_dir: Union[str, Path],
        task: str = "monusac",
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
            self.transform = get_train_transforms()

        if self.target_size is None:
            if "512" in self.data_dir.name:
                self.target_size = 512
            elif "384" in self.data_dir.name:
                self.target_size = 384
            elif "256" in self.data_dir.name:
                self.target_size = 256

        self.samples: List[tuple] = load_patch_paths(self.data_dir)
        if len(self.samples) == 0:
            raise RuntimeError(f"[PhenotypeDataset] No patch files found in {self.data_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, mask_path, _ = self.samples[idx]

        # 1. Load image [H, W, 3] -> [3, H, W] float32 in [0, 1]
        image_np = np.load(img_path)
        img_t = torch.from_numpy(image_np).permute(2, 0, 1).float()
        if img_t.max() > 1.0:
            img_t = img_t / 255.0

        # 2. Load precomputed phenotype class map [H, W] int64 {0, 1, 2, 3, 4}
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
            class_map = torch.zeros((img_t.shape[-2], img_t.shape[-1]), dtype=torch.long)

        # 3. Load precomputed 4-class target [H, W] int64
        t4_path = self.data_dir / "targets_4class" / img_path.name
        if t4_path.exists():
            target_4class = torch.from_numpy(np.load(t4_path)).long()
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
            target_4class = compute_4class_target(torch.from_numpy(inst_mask).unsqueeze(0)).squeeze(0)

        # 3b. Load precomputed 3-class target [H, W] int64 if present on disk
        t3_path = self.data_dir / "targets_3class" / img_path.name
        if t3_path.exists():
            target_3class = torch.from_numpy(np.load(t3_path)).long()
        else:
            target_3class = None

        # 4. Load precomputed binary mask [1, H, W] float32 {0.0, 1.0}
        bin_path = self.data_dir / "binary_masks" / img_path.name
        if bin_path.exists():
            raw_mask = torch.from_numpy(np.load(bin_path))
            if raw_mask.ndim == 3:
                binary_mask = (raw_mask > 0).any(axis=0).float().unsqueeze(0)
            else:
                binary_mask = (raw_mask > 0).float().unsqueeze(0)
        else:
            binary_mask = (target_4class > 0).float().unsqueeze(0)

        # 4b. Load precomputed HV flow map [2, H, W] float32 if present on disk
        hv_path = self.data_dir / "hv_maps" / img_path.name
        if hv_path.exists():
            hv_map = torch.from_numpy(np.load(hv_path)).float()
            if hv_map.ndim == 3 and hv_map.shape[-1] == 2:
                hv_map = hv_map.permute(2, 0, 1)
            elif hv_map.ndim == 3 and hv_map.shape[0] == 3:
                hv_map = hv_map[1:]
        else:
            hv_map = None

        # 5. Load precomputed SDF map [1, H, W] float32
        sdf_path = self.data_dir / "sdfs" / img_path.name
        if sdf_path.exists():
            sdf = torch.from_numpy(np.load(sdf_path)).float().unsqueeze(0)
        else:
            try:
                from create_datasets.utils import compute_instance_sdf
                inst_mask = np.load(mask_path)
                if inst_mask.ndim == 3:
                    inst_mask = inst_mask.max(axis=0)
                sdf_np = compute_instance_sdf(inst_mask)
                sdf = torch.from_numpy(sdf_np).float().unsqueeze(0)
            except Exception:
                sdf = torch.zeros_like(binary_mask)

        # 6. Load precomputed loss_mask [1, H, W] float32 (indicates original GT vs padded reflection)
        lm_path = self.data_dir / "loss_masks" / img_path.name
        if lm_path.exists():
            loss_mask = torch.from_numpy(np.load(lm_path)).float().unsqueeze(0)
        else:
            loss_mask = torch.ones_like(binary_mask)

        # 7. Spatial resizing / padding to target_size if needed
        H, W = img_t.shape[-2:]
        if self.target_size is not None and (H != self.target_size or W != self.target_size):
            pad_h = max(0, self.target_size - H)
            pad_w = max(0, self.target_size - W)
            if pad_h > 0 or pad_w > 0:
                pad_tuple = (0, pad_w, 0, pad_h)
                img_t = F.pad(img_t, pad_tuple, value=0.0)
                class_map = F.pad(class_map.unsqueeze(0), pad_tuple, value=-1).squeeze(0)
                target_4class = F.pad(target_4class.unsqueeze(0), pad_tuple, value=0).squeeze(0)
                if target_3class is not None:
                    target_3class = F.pad(target_3class.unsqueeze(0), pad_tuple, value=0).squeeze(0)
                binary_mask = F.pad(binary_mask, pad_tuple, value=0.0)
                if hv_map is not None:
                    hv_map = F.pad(hv_map, pad_tuple, value=0.0)
                sdf = F.pad(sdf, pad_tuple, value=100.0)
                loss_mask = F.pad(loss_mask, pad_tuple, value=0.0)

        # 8. FP32 Data Augmentation using torchvision v2
        if self.transform is not None:
            img_t, target_4class, binary_mask, class_map, sdf, loss_mask, target_3class = self.transform(
                img_t, target_4class, binary_mask, class_map, sdf, loss_mask, target_3class
            )

        item = {
            "image": img_t,
            "binary_mask": binary_mask,
            "target_4class": target_4class,
            "class_map": class_map,
            "sdf": sdf,
            "loss_mask": loss_mask,
            "mask": loss_mask,
            "task": "monusac",
        }
        if target_3class is not None:
            item["target_3class"] = target_3class
        if hv_map is not None:
            item["hv_map"] = hv_map
        return item


def create_phenotype_dataloader(config: Dict[str, Any], is_val: bool = False) -> DataLoader:
    """Creates a DataLoader for MoNuSAC Phenotype Classification from config."""
    d_cfg = config.get("dataset", {})
    t_cfg = config.get("training", {})

    if is_val:
        data_dir = d_cfg.get("val_data_dir", d_cfg.get("data_dir"))
    else:
        data_dir = d_cfg.get("data_dir")
    if not data_dir:
        raise ValueError("[create_phenotype_dataloader] dataset.data_dir is required in config.")

    task = config.get("model", {}).get("task") or d_cfg.get("name", "monusac")
    target_size = d_cfg.get("image_size", d_cfg.get("patch_size", 512))
    batch_size = t_cfg.get("batch_size", 4)
    num_workers = d_cfg.get("num_workers", 2)
    pin_memory = d_cfg.get("pin_memory", True)

    dataset = PhenotypeClassificationDataset(
        data_dir=data_dir,
        task=task,
        target_size=target_size,
        augment=not is_val,
    )

    if not is_val and str(task).lower() == "monusac" and d_cfg.get("class_balance_monusac", False):
        dataset = ClassBalancedMoNuSACDataset(
            dataset,
            patches_per_class=int(d_cfg.get("patches_per_class", 160)),
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not is_val,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=not is_val,
    )

