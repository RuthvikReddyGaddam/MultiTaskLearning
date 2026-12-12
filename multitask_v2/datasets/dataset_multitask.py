# datasets/dataset_multitask.py
"""
Self-Contained Multi-Task Dataset and DataLoader for `multitask_v2`.
Combines GLaS, MoNuSeg, and MoNuSAC under the strict 2:1:1 batch contract:
  - B/2 GLaS (gland segmentation, e.g. 512x512)
  - B/4 MoNuSeg (nuclear segmentation + flow, e.g. 256x256)
  - B/4 MoNuSAC (nuclear segmentation + flow + 5-class phenotype, e.g. 256x256)

Supports both uniform-resolution and mixed-resolution (512px GLaS / 256px Cells) training.
"""

from pathlib import Path
from typing import Optional, Union, Dict, Any, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from datasets.monusac_sampler import ClassBalancedMoNuSACDataset
from datasets.multitask_sampler import EqualTaskBatchSampler
from datasets.multitask_collate import MultiTaskCollateFn
from datasets.multitask_augment import MultiTaskSpatialAugmentor
from datasets.utils import resolve_patch_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class MultiTaskPatchDataset(Dataset):
    """
    Self-contained patch loader for GLaS, MoNuSeg, and MoNuSAC patch directories.
    Exposes `.data_dir` and `.samples` for compatibility with ClassBalancedMoNuSACDataset.
    """
    def __init__(
        self,
        data_dir: Union[str, Path],
        task: str = "glas",
        target_size: Optional[int] = None,
        load_flow: bool = True,
        use_full_boundary_jreg: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.task = str(task).lower().strip()
        self.target_size = int(target_size) if target_size is not None else None
        self.load_flow = bool(load_flow)
        self.use_full_boundary_jreg = bool(use_full_boundary_jreg)

        self.images_dir = self.data_dir / "images"
        self.binary_dir = self.data_dir / "binary_masks"
        self.instance_dir = self.data_dir / "instance_masks"
        self.boundary_dir = self.data_dir / "boundary_masks"
        self.target4_dir = self.data_dir / "targets_4class"
        self.target3_dir = self.data_dir / "targets_3class"
        self.hv_dir = self.data_dir / "hv_maps"
        self.sdf_dir = self.data_dir / "sdfs"
        self.loss_mask_dir = self.data_dir / "loss_masks"

        if not self.images_dir.exists():
            raise FileNotFoundError(f"[MultiTaskPatchDataset] images directory not found: {self.images_dir}")

        image_files = sorted(self.images_dir.glob("*.npy"))
        if not image_files:
            image_files = sorted(self.images_dir.glob("*.png"))
        self.samples: List[Tuple[Path, str]] = [(p, p.stem) for p in image_files]

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_npy_optional(directory: Path, stem: str) -> Optional[np.ndarray]:
        p = directory / f"{stem}.npy"
        if p.exists():
            return np.load(p)
        return None

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, stem = self.samples[idx]

        # 1. Image -> [3, H, W] float32 in [0, 1]
        if img_path.suffix == ".npy":
            img = np.load(img_path)
        else:
            from PIL import Image
            img = np.asarray(Image.open(img_path).convert("RGB"))
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        if img.shape[0] == 3 and img.shape[-1] != 3:
            img_t = torch.from_numpy(np.ascontiguousarray(img)).float()
        else:
            img_t = torch.from_numpy(np.ascontiguousarray(img[..., :3])).permute(2, 0, 1).float()
        if img_t.max() > 1.0:
            img_t = img_t / 255.0
        _, H, W = img_t.shape

        # 2. Instance mask & MoNuSAC 5-class semantic map
        inst_np = self._load_npy_optional(self.instance_dir, stem)
        class_map_t = None
        class_mask_t = None
        if self.task == "monusac" and inst_np is not None and inst_np.ndim == 3 and inst_np.shape[0] == 4:
            # inst_np is [4, H, W] -> class_map in {0: bg, 1: Epi, 2: Lym, 3: Neu, 4: Mac}
            class_map_np = np.zeros((H, W), dtype=np.int64)
            for c_idx in range(4):
                class_map_np[inst_np[c_idx] > 0] = c_idx + 1
            class_map_t = torch.from_numpy(class_map_np).long()
            class_mask_t = F.one_hot(class_map_t, num_classes=5).permute(2, 0, 1).float()
            bin_from_inst = (inst_np.sum(axis=0) > 0).astype(np.float32)
            # Build unified 2D instance mask
            unified_inst = np.zeros((H, W), dtype=np.int64)
            next_id = 1
            for c_idx in range(4):
                for uid in np.unique(inst_np[c_idx]):
                    if uid > 0:
                        unified_inst[inst_np[c_idx] == uid] = next_id
                        next_id += 1
            inst_t = torch.from_numpy(unified_inst).long()
        elif inst_np is not None:
            inst_t = torch.from_numpy(np.ascontiguousarray(inst_np)).long()
            if inst_t.ndim == 3:
                inst_t = inst_t[0]
            bin_from_inst = (inst_t.numpy() > 0).astype(np.float32)
        else:
            inst_t = None
            bin_from_inst = None

        # 3. Binary mask [1, H, W]
        bin_np = self._load_npy_optional(self.binary_dir, stem)
        if bin_np is not None:
            if bin_np.ndim == 3:
                bin_np = (bin_np.sum(axis=0) > 0) if bin_np.shape[0] in (1, 4) else (bin_np[..., 0] > 0)
            bin_t = torch.from_numpy((bin_np > 0).astype(np.float32)).unsqueeze(0)
        elif bin_from_inst is not None:
            bin_t = torch.from_numpy(bin_from_inst).unsqueeze(0)
        else:
            bin_t = torch.zeros((1, H, W), dtype=torch.float32)

        # 4. 4-class and 3-class J-reg targets [H, W]
        t4_np = self._load_npy_optional(self.target4_dir, stem)
        t4_t = torch.from_numpy(np.ascontiguousarray(t4_np)).long() if t4_np is not None else bin_t.squeeze(0).long()
        t3_np = self._load_npy_optional(self.target3_dir, stem)
        t3_t = torch.from_numpy(np.ascontiguousarray(t3_np)).long() if t3_np is not None else bin_t.squeeze(0).long()

        # 5. Flow (HV/Eikonal) map [2, H, W]
        hv_t = None
        if self.load_flow:
            hv_np = self._load_npy_optional(self.hv_dir, stem)
            if hv_np is not None:
                if hv_np.ndim == 3 and hv_np.shape[-1] == 2 and hv_np.shape[0] != 2:
                    hv_np = np.transpose(hv_np, (2, 0, 1))
                hv_t = torch.from_numpy(np.ascontiguousarray(hv_np)).float()

        # 6. SDF [1, H, W]
        sdf_np = self._load_npy_optional(self.sdf_dir, stem)
        if sdf_np is not None:
            sdf_t = torch.from_numpy(np.ascontiguousarray(sdf_np)).float()
            if sdf_t.ndim == 2:
                sdf_t = sdf_t.unsqueeze(0)
        else:
            sdf_t = torch.zeros((1, H, W), dtype=torch.float32)

        # 7. Boundary mask [1, H, W] (per-instance boundaries)
        bm_np = self._load_npy_optional(self.boundary_dir, stem)
        if bm_np is not None:
            if bm_np.ndim == 3:
                bm_np = (bm_np.sum(axis=0) > 0) if bm_np.shape[0] in (1, 4) else (bm_np[..., 0] > 0)
            bm_t = torch.from_numpy((bm_np > 0).astype(np.float32)).unsqueeze(0)
        else:
            bm_t = torch.zeros((1, H, W), dtype=torch.float32)

        # When full-boundary J-Reg is enabled (e.g. GLaS), guarantee Class 2 = full per-instance boundary
        # while preserving Class 0 (background) and Class 3 (inter-instance gap in background).
        if self.use_full_boundary_jreg and bm_np is not None:
            fg_bool = bin_t.squeeze(0) > 0.5
            bm_bool = bm_t.squeeze(0) > 0.5
            t3_t = torch.zeros((H, W), dtype=torch.long)
            t3_t[fg_bool & (~bm_bool)] = 1
            t3_t[bm_bool] = 2

            t4_t = t4_t.clone()
            t4_t[fg_bool & (~bm_bool)] = 1
            t4_t[bm_bool] = 2

        # 8. Loss mask [1, H, W]
        lm_np = self._load_npy_optional(self.loss_mask_dir, stem)
        if lm_np is not None:
            lm_t = torch.from_numpy(np.ascontiguousarray(lm_np)).float()
            if lm_t.ndim == 2:
                lm_t = lm_t.unsqueeze(0)
        else:
            lm_t = torch.ones((1, H, W), dtype=torch.float32)

        sample: Dict[str, Any] = {
            "image": img_t,
            "binary_mask": bin_t,
            "boundary_mask": bm_t,
            "target_4class": t4_t,
            "target_3class": t3_t,
            "sdf": sdf_t,
            "loss_mask": lm_t,
            "mask": lm_t,
            "patch_name": stem,
            "task_name": self.task,
        }
        if inst_t is not None:
            sample["instance_mask"] = inst_t
        if hv_t is not None:
            sample["hv_map"] = hv_t
            sample["flow"] = hv_t
        if class_map_t is not None:
            sample["class_map"] = class_map_t
        if class_mask_t is not None:
            sample["class_mask"] = class_mask_t

        return sample


class MultiTaskDataset(Dataset):
    """
    Unified multi-task dataset combining:
      - Task 0: GLaS (Gland segmentation, e.g. 512px)
      - Task 1: MoNuSeg (Nuclear segmentation + flow, e.g. 256px) [Optional]
      - Task 2: MoNuSAC (Nuclear segmentation + flow + phenotype, e.g. 256px)
    """
    def __init__(
        self,
        glas_dataset: Dataset,
        monusac_dataset: Dataset,
        monuseg_dataset: Optional[Dataset] = None,
        spatial_augmentor: Optional[MultiTaskSpatialAugmentor] = None,
    ):
        self.glas_dataset = glas_dataset
        self.monusac_dataset = monusac_dataset
        self.monuseg_dataset = monuseg_dataset
        self.spatial_augmentor = spatial_augmentor

        self.has_monuseg = monuseg_dataset is not None
        if self.has_monuseg:
            self.subsets = ["glas", "monuseg", "monusac"]
            self.lengths = [len(self.glas_dataset), len(self.monuseg_dataset), len(self.monusac_dataset)]
            self.offsets = [0, self.lengths[0], self.lengths[0] + self.lengths[1]]
        else:
            self.subsets = ["glas", "monusac"]
            self.lengths = [len(self.glas_dataset), len(self.monusac_dataset)]
            self.offsets = [0, self.lengths[0]]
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
                sample = self.monuseg_dataset[idx - self.offsets[1]]
                sample["task_id"] = 1
                sample["dataset_name"] = "monuseg"
            else:
                sample = self.monusac_dataset[idx - self.offsets[2]]
                sample["task_id"] = 2
                sample["dataset_name"] = "monusac"
        else:
            if idx < self.offsets[1]:
                sample = self.glas_dataset[idx]
                sample["task_id"] = 0
                sample["dataset_name"] = "glas"
            else:
                sample = self.monusac_dataset[idx - self.offsets[1]]
                sample["task_id"] = 2
                sample["dataset_name"] = "monusac"

        if self.spatial_augmentor is not None:
            sample = self.spatial_augmentor(sample)
            # Sync hv_map with vector-rotated flow if present
            if "flow" in sample and sample["flow"] is not None:
                sample["hv_map"] = sample["flow"]

        return sample


def create_multitask_dataloader(config: Dict[str, Any]) -> DataLoader:
    """
    Creates the multi-task training DataLoader.
    Supports both uniform resolution (`patch_size`) and mixed resolution
    (`glas_patch_size: 512`, `cell_patch_size: 256`).
    """
    d_cfg = config.get("dataset", config.get("data", {}))
    t_cfg = config.get("training", {})

    batch_size = int(t_cfg.get("batch_size", 10))
    raw_subsets = d_cfg.get("subsets")
    subsets = [s.lower().strip() for s in raw_subsets] if raw_subsets is not None else ["glas", "monuseg", "monusac"]
    include_monuseg = "monuseg" in subsets

    default_ratio = [1, 2, 2] if include_monuseg else [1, 1]
    raw_ratio = d_cfg.get("task_ratio")
    task_ratio = [int(r) for r in raw_ratio] if raw_ratio is not None else default_ratio
    ratio_sum = sum(task_ratio)
    if batch_size % ratio_sum != 0:
        ratio_str = ":".join(str(r) for r in task_ratio)
        raise ValueError(
            f"[MultiTaskDataLoader] batch_size ({batch_size}) must be a multiple of {ratio_sum} for {ratio_str} sampling."
        )

    num_workers = int(d_cfg.get("num_workers", 4))
    pin_memory = bool(d_cfg.get("pin_memory", True))
    default_ps = int(d_cfg.get("patch_size", 512))
    glas_patch_size = int(d_cfg.get("glas_patch_size", default_ps))
    cell_patch_size = int(d_cfg.get("cell_patch_size", d_cfg.get("patch_size", 256)))

    enable_cell_flow = bool(config.get("model", {}).get("enable_cell_flow", False))
    approach = str(config.get("model", {}).get("approach", "")).lower().strip()
    load_cell_flow = enable_cell_flow or ("flow" in approach)

    glas_dir = Path(d_cfg.get("glas_dir") or (PROJECT_ROOT / "data" / f"glas_train_patch_{glas_patch_size}"))
    monusac_dir = Path(d_cfg.get("monusac_dir") or (PROJECT_ROOT / "data" / f"monusac_train_patch_{cell_patch_size}"))

    glas_loss_cfg = config.get("loss", {}).get("glas", {})
    glas_approach = str(glas_loss_cfg.get("approach", approach)).lower().strip()
    num_gland_cls = int(config.get("model", {}).get("heads", {}).get("segmentation", {}).get("num_gland_classes", 1))
    glas_jreg_enabled = (
        float(glas_loss_cfg.get("j_reg_weight", glas_loss_cfg.get("j_weight", 0.0))) > 0.0
        or "3class" in glas_approach
        or "4class" in glas_approach
        or num_gland_cls in (3, 4)
    )
    glas_full_boundary = bool(d_cfg.get("glas_use_full_boundary", glas_jreg_enabled))

    # GLaS (flow-free) & MoNuSAC (flow + phenotype)
    glas_ds = MultiTaskPatchDataset(
        glas_dir,
        task="glas",
        target_size=glas_patch_size,
        load_flow=False,
        use_full_boundary_jreg=glas_full_boundary,
    )
    monusac_ds = MultiTaskPatchDataset(monusac_dir, task="monusac", target_size=cell_patch_size, load_flow=load_cell_flow)

    seed = int(config.get("experiment", {}).get("seed", config.get("seed", 42)))
    import torch.distributed as dist
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    if d_cfg.get("class_balance_monusac", True):
        # Shared deterministic generator so all DDP ranks have identical MoNuSAC active indices
        sac_gen = torch.Generator()
        sac_gen.manual_seed(seed)
        monusac_ds = ClassBalancedMoNuSACDataset(
            monusac_ds,
            patches_per_class=int(d_cfg.get("patches_per_class", 120)),
            generator=sac_gen,
            verbose=(rank == 0),
        )

    if include_monuseg:
        monuseg_dir = Path(d_cfg.get("monuseg_dir") or (PROJECT_ROOT / "data" / f"monuseg_train_patch_{cell_patch_size}"))
        monuseg_ds = MultiTaskPatchDataset(monuseg_dir, task="monuseg", target_size=cell_patch_size, load_flow=load_cell_flow)
    else:
        monuseg_ds = None

    aug_kwargs: Dict[str, Any] = {}
    for aug_key in (
        "p_affine",
        "p_elastic",
        "p_jitter",
        "affine_degrees",
        "affine_translate",
        "affine_scale",
        "jitter_brightness",
        "jitter_contrast",
        "jitter_saturation",
        "jitter_hue",
        "p_noise",
    ):
        if aug_key in d_cfg:
            aug_kwargs[aug_key] = d_cfg[aug_key]

    spatial_aug = MultiTaskSpatialAugmentor(
        p_hflip=0.5,
        p_vflip=0.5,
        p_rot90=0.5,
        color_jitter=bool(d_cfg.get("color_jitter", True)),
        **aug_kwargs,
    )

    dataset = MultiTaskDataset(
        glas_dataset=glas_ds,
        monusac_dataset=monusac_ds,
        monuseg_dataset=monuseg_ds,
        spatial_augmentor=spatial_aug,
    )

    batch_sampler = EqualTaskBatchSampler(
        dataset_lengths=dataset.get_dataset_lengths(),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        rank=rank,
        world_size=world_size,
        seed=seed,
        task_ratio=task_ratio,
    )

    collate_fn = MultiTaskCollateFn(target_size=(glas_patch_size, glas_patch_size))

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def create_multitask_val_dataloader(config: Dict[str, Any]) -> Optional[DataLoader]:
    """Creates the multi-task validation DataLoader (supports mixed-resolution 512px GLaS / 256px Cells)."""
    d_cfg = config.get("dataset", config.get("data", {}))
    t_cfg = config.get("training", {})

    raw_subsets = d_cfg.get("subsets")
    subsets = [s.lower().strip() for s in raw_subsets] if raw_subsets is not None else ["glas", "monuseg", "monusac"]
    include_monuseg = "monuseg" in subsets

    default_ps = int(d_cfg.get("patch_size", 512))
    glas_patch_size = int(d_cfg.get("glas_patch_size", default_ps))
    cell_patch_size = int(d_cfg.get("cell_patch_size", d_cfg.get("patch_size", 256)))

    glas_val = Path(d_cfg.get("glas_val_dir") or (PROJECT_ROOT / "data" / f"glas_val_patch_{glas_patch_size}"))
    monusac_val = Path(d_cfg.get("monusac_val_dir") or (PROJECT_ROOT / "data" / f"monusac_val_patch_{cell_patch_size}"))
    if not (glas_val.exists() and monusac_val.exists()):
        return None

    if include_monuseg:
        monuseg_val = Path(d_cfg.get("monuseg_val_dir") or (PROJECT_ROOT / "data" / f"monuseg_val_patch_{cell_patch_size}"))
        if not monuseg_val.exists():
            return None
    else:
        monuseg_val = None

    default_ratio = [1, 2, 2] if include_monuseg else [1, 1]
    raw_ratio = d_cfg.get("task_ratio")
    task_ratio = [int(r) for r in raw_ratio] if raw_ratio is not None else default_ratio
    ratio_sum = sum(task_ratio)
    batch_size = int(t_cfg.get("batch_size", ratio_sum * 2))
    if batch_size % ratio_sum != 0:
        batch_size = ratio_sum * 2

    num_workers = int(d_cfg.get("num_workers", 2))
    pin_memory = bool(d_cfg.get("pin_memory", True))
    enable_cell_flow = bool(config.get("model", {}).get("enable_cell_flow", False))
    approach = str(config.get("model", {}).get("approach", "")).lower().strip()
    load_cell_flow = enable_cell_flow or ("flow" in approach)

    glas_loss_cfg = config.get("loss", {}).get("glas", {})
    glas_approach = str(glas_loss_cfg.get("approach", approach)).lower().strip()
    num_gland_cls = int(config.get("model", {}).get("heads", {}).get("segmentation", {}).get("num_gland_classes", 1))
    glas_jreg_enabled = (
        float(glas_loss_cfg.get("j_reg_weight", glas_loss_cfg.get("j_weight", 0.0))) > 0.0
        or "3class" in glas_approach
        or "4class" in glas_approach
        or num_gland_cls in (3, 4)
    )
    glas_full_boundary = bool(d_cfg.get("glas_use_full_boundary", glas_jreg_enabled))

    glas_ds = MultiTaskPatchDataset(
        glas_val,
        task="glas",
        target_size=glas_patch_size,
        load_flow=False,
        use_full_boundary_jreg=glas_full_boundary,
    )
    monusac_ds = MultiTaskPatchDataset(monusac_val, task="monusac", target_size=cell_patch_size, load_flow=load_cell_flow)
    monuseg_ds = (
        MultiTaskPatchDataset(monuseg_val, task="monuseg", target_size=cell_patch_size, load_flow=load_cell_flow)
        if include_monuseg
        else None
    )

    dataset = MultiTaskDataset(
        glas_dataset=glas_ds,
        monusac_dataset=monusac_ds,
        monuseg_dataset=monuseg_ds,
        spatial_augmentor=None,
    )

    import torch.distributed as dist
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    batch_sampler = EqualTaskBatchSampler(
        dataset_lengths=dataset.get_dataset_lengths(),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        rank=rank,
        world_size=world_size,
        task_ratio=task_ratio,
    )

    collate_fn = MultiTaskCollateFn(target_size=(glas_patch_size, glas_patch_size))

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
