# datasets/dataset_multitask.py
"""
Dedicated Dataset and DataLoader for Multi-Task Learning.
Combines GLaS, MoNuSeg, and MoNuSAC under the strict 2:1:1 batch contract:
  - B/2 GLaS (gland segmentation)
  - B/4 MoNuSeg (nuclear segmentation)
  - B/4 MoNuSAC (nuclear segmentation + phenotype classification)
"""

from pathlib import Path
from typing import Optional, Union, Dict, Any, List
import torch
from torch.utils.data import Dataset, DataLoader

from datasets.dataset_4class_j import JReg4ClassDataset
from datasets.dataset_flow import apply_flow_spatial_transform
from datasets.dataset_phenotype import PhenotypeClassificationDataset
from datasets.monusac_sampler import ClassBalancedMoNuSACDataset
from datasets.multitask_sampler import EqualTaskBatchSampler
from datasets.multitask_collate import MultiTaskCollateFn
from datasets.multitask_augment import MultiTaskSpatialAugmentor
from datasets.utils import resolve_patch_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _apply_flow_spatial_augment(
    sample: Dict[str, Any],
    hflip: Optional[bool] = None,
    vflip: Optional[bool] = None,
    k_rot: Optional[int] = None,
) -> Dict[str, Any]:
    """Applies flip/rot90 spatial augmentation with HV vector sign/channel correction."""
    if hflip is None:
        hflip = bool(torch.rand(1).item() > 0.5)
    if vflip is None:
        vflip = bool(torch.rand(1).item() > 0.5)
    if k_rot is None:
        k_rot = int(torch.randint(0, 4, (1,)).item())
    return apply_flow_spatial_transform(sample, hflip=hflip, vflip=vflip, k_rot=k_rot)


class MultiTaskDataset(Dataset):
    """
    Unified multi-task dataset combining:
      - Task 0: GLaS (Gland segmentation)
      - Task 1: MoNuSeg (Nuclear segmentation) [Optional if subsets excludes it]
      - Task 2: MoNuSAC (Nuclear segmentation + phenotype classification)
    """
    def __init__(
        self,
        glas_dataset: Dataset,
        monusac_dataset: Dataset,
        monuseg_dataset: Optional[Dataset] = None,
        spatial_augmentor: Optional[MultiTaskSpatialAugmentor] = None,
        flow_augment: bool = False,
    ):
        self.glas_dataset = glas_dataset
        self.monusac_dataset = monusac_dataset
        self.monuseg_dataset = monuseg_dataset
        self.spatial_augmentor = spatial_augmentor
        self.flow_augment = flow_augment

        self.has_monuseg = monuseg_dataset is not None
        if self.has_monuseg:
            self.subsets = ["glas", "monuseg", "monusac"]
            self.lengths = [
                len(self.glas_dataset),
                len(self.monuseg_dataset),
                len(self.monusac_dataset),
            ]
            self.offsets = [
                0,
                self.lengths[0],
                self.lengths[0] + self.lengths[1],
            ]
        else:
            self.subsets = ["glas", "monusac"]
            self.lengths = [
                len(self.glas_dataset),
                len(self.monusac_dataset),
            ]
            self.offsets = [
                0,
                self.lengths[0],
            ]
        self.total_len = sum(self.lengths)

    def __len__(self) -> int:
        return self.total_len

    def get_dataset_lengths(self) -> List[int]:
        return list(self.lengths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.has_monuseg:
            if idx < self.offsets[1]:
                sample = self.glas_dataset[idx]
                sample["task_id"] = 0
                sample["dataset_name"] = "glas"
            elif idx < self.offsets[2]:
                local_idx = idx - self.offsets[1]
                sample = self.monuseg_dataset[local_idx]
                sample["task_id"] = 1
                sample["dataset_name"] = "monuseg"
            else:
                local_idx = idx - self.offsets[2]
                sample = self.monusac_dataset[local_idx]
                sample["task_id"] = 2
                sample["dataset_name"] = "monusac"
        else:
            if idx < self.offsets[1]:
                sample = self.glas_dataset[idx]
                sample["task_id"] = 0
                sample["dataset_name"] = "glas"
            else:
                local_idx = idx - self.offsets[1]
                sample = self.monusac_dataset[local_idx]
                sample["task_id"] = 2
                sample["dataset_name"] = "monusac"

        if self.flow_augment:
            sample = _apply_flow_spatial_augment(sample)
        if self.spatial_augmentor is not None:
            sample = self.spatial_augmentor(sample)

        return sample


def create_multitask_dataloader(config: Dict[str, Any]) -> DataLoader:
    """
    Creates the official multi-task DataLoader.
    If config["dataset"]["subsets"] is ['glas', 'monusac'], excludes MoNuSeg and enforces
    strict 1:1 batch sampling between GLaS and MoNuSAC.
    Otherwise (default), enforces 2:1:1 batch sampling (half GLaS, quarter MoNuSeg, quarter MoNuSAC)
    and batch size multiple of 4 (e.g. 4, 8, 16).
    """
    d_cfg = config.get("dataset", {})
    t_cfg = config.get("training", {})

    batch_size = int(t_cfg.get("batch_size", 8))
    raw_subsets = d_cfg.get("subsets")
    if raw_subsets is not None:
        subsets = [s.lower().strip() for s in raw_subsets]
    else:
        subsets = ["glas", "monuseg", "monusac"]

    include_monuseg = "monuseg" in subsets
    if not include_monuseg:
        if "glas" not in subsets or "monusac" not in subsets:
            raise ValueError(f"[MultiTaskDataLoader] Unsupported subsets configuration: {subsets}")
        if batch_size % 2 != 0:
            raise ValueError(
                f"[MultiTaskDataLoader] Contract Violation: batch_size ({batch_size}) must be an even number "
                f"to guarantee 1:1 task sampling between GLaS and MoNuSAC."
            )
    else:
        if batch_size % 4 != 0:
            raise ValueError(
                f"[MultiTaskDataLoader] Contract Violation: batch_size ({batch_size}) must be a multiple of 4 "
                f"to guarantee 2:1:1 task sampling (half GLaS, quarter MoNuSeg, quarter MoNuSAC)."
            )

    num_workers = int(d_cfg.get("num_workers", 4))
    pin_memory = bool(d_cfg.get("pin_memory", True))
    patch_size = int(d_cfg.get("patch_size", 512))
    approach = str(config.get("model", {}).get("approach", "4class_j")).lower().strip()
    is_flow = "flow" in approach

    # Resolve patch directories
    glas_dir = d_cfg.get("glas_dir") or resolve_patch_dir(config, "glas", patch_size=patch_size)
    monusac_dir = d_cfg.get("monusac_dir") or resolve_patch_dir(config, "monusac", patch_size=patch_size)
    glas_ds = JReg4ClassDataset(glas_dir, task="glas", target_size=patch_size, augment=False)
    monusac_ds = PhenotypeClassificationDataset(monusac_dir, task="monusac", target_size=patch_size, augment=False)

    if d_cfg.get("class_balance_monusac", True):
        monusac_ds = ClassBalancedMoNuSACDataset(
            monusac_ds,
            patches_per_class=int(d_cfg.get("patches_per_class", 80)),
        )

    if include_monuseg:
        monuseg_dir = d_cfg.get("monuseg_dir") or resolve_patch_dir(config, "monuseg", patch_size=patch_size)
        monuseg_ds = JReg4ClassDataset(monuseg_dir, task="monuseg", target_size=patch_size, augment=False)
    else:
        monuseg_ds = None

    if is_flow:
        spatial_aug = MultiTaskSpatialAugmentor(
            p_hflip=0.0,
            p_vflip=0.0,
            p_rot90=0.0,
            p_affine=0.0,
            p_elastic=0.0,
        )
    else:
        spatial_aug = MultiTaskSpatialAugmentor(p_flip=0.5, p_rot90=0.5)

    dataset = MultiTaskDataset(
        glas_dataset=glas_ds,
        monusac_dataset=monusac_ds,
        monuseg_dataset=monuseg_ds,
        spatial_augmentor=spatial_aug,
        flow_augment=is_flow,
    )

    batch_sampler = EqualTaskBatchSampler(
        dataset_lengths=dataset.get_dataset_lengths(),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    collate_fn = MultiTaskCollateFn(target_size=(patch_size, patch_size))

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def create_multitask_val_dataloader(config: Dict[str, Any]) -> Optional[DataLoader]:
    """
    Creates the official multi-task validation DataLoader enforcing balanced batch sampling
    over the validation splits of active subsets.
    """
    d_cfg = config.get("dataset", {})
    t_cfg = config.get("training", {})

    raw_subsets = d_cfg.get("subsets")
    if raw_subsets is not None:
        subsets = [s.lower().strip() for s in raw_subsets]
    else:
        subsets = ["glas", "monuseg", "monusac"]
    include_monuseg = "monuseg" in subsets

    patch_size = int(d_cfg.get("patch_size", 512))
    glas_val = d_cfg.get("glas_val_dir") or (PROJECT_ROOT / "data" / f"glas_val_patch_{patch_size}")
    monusac_val = d_cfg.get("monusac_val_dir") or (PROJECT_ROOT / "data" / f"monusac_val_patch_{patch_size}")

    glas_val = Path(glas_val)
    monusac_val = Path(monusac_val)

    if not (glas_val.exists() and monusac_val.exists()):
        return None

    if include_monuseg:
        monuseg_val = d_cfg.get("monuseg_val_dir") or (PROJECT_ROOT / "data" / f"monuseg_val_patch_{patch_size}")
        monuseg_val = Path(monuseg_val)
        if not monuseg_val.exists():
            return None
    else:
        monuseg_val = None

    batch_size = int(t_cfg.get("batch_size", 4))
    if include_monuseg:
        if batch_size % 4 != 0:
            batch_size = 4
    else:
        if batch_size % 2 != 0:
            batch_size = 4

    num_workers = int(d_cfg.get("num_workers", 2))
    pin_memory = bool(d_cfg.get("pin_memory", True))

    glas_ds = JReg4ClassDataset(glas_val, task="glas", target_size=patch_size, augment=False)
    monusac_ds = PhenotypeClassificationDataset(monusac_val, task="monusac", target_size=patch_size, augment=False)
    if include_monuseg:
        monuseg_ds = JReg4ClassDataset(monuseg_val, task="monuseg", target_size=patch_size, augment=False)
    else:
        monuseg_ds = None

    dataset = MultiTaskDataset(
        glas_dataset=glas_ds,
        monusac_dataset=monusac_ds,
        monuseg_dataset=monuseg_ds,
        spatial_augmentor=None,
        flow_augment=False,
    )

    batch_sampler = EqualTaskBatchSampler(
        dataset_lengths=dataset.get_dataset_lengths(),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    collate_fn = MultiTaskCollateFn(target_size=(patch_size, patch_size))

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

