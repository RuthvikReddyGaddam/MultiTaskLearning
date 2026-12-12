# datasets/dataset_multitask_256.py
"""
Independent Uniform 256x256 Multi-Task DataLoader Builder for `multitask_v2`.

Combines 256x256 adaptive-stride GLaS patches, 256x256 MoNuSeg patches, and
256x256 MoNuSAC patches into single unified `[B, 3, 256, 256]` batches under
a configurable task ratio (default `2:1:1`, `batch_size=16`).
"""

from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import torch
from torch.utils.data import DataLoader

from datasets.dataset_multitask import MultiTaskPatchDataset, MultiTaskDataset
from datasets.monusac_sampler import ClassBalancedMoNuSACDataset
from datasets.multitask_augment import MultiTaskSpatialAugmentor
from datasets.multitask_collate_256 import Uniform256MultiTaskCollateFn
from datasets.multitask_sampler import EqualTaskBatchSampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_256_setup(config: Dict[str, Any], is_train: bool) -> Tuple[Dict[str, Any], int, int, int, list, bool]:
    d_cfg = config.get("dataset", config.get("data", {}))
    t_cfg = config.get("training", {})

    raw_subsets = d_cfg.get("subsets")
    subsets = [s.lower().strip() for s in raw_subsets] if raw_subsets is not None else ["glas", "monuseg", "monusac"]
    include_monuseg = "monuseg" in subsets

    default_ratio = [2, 1, 1] if include_monuseg else [1, 1]
    raw_ratio = d_cfg.get("task_ratio")
    task_ratio = [int(r) for r in raw_ratio] if raw_ratio is not None else default_ratio
    ratio_sum = sum(task_ratio)

    default_bs = 16 if include_monuseg else 8
    batch_size = int(t_cfg.get("batch_size", default_bs))
    if batch_size % ratio_sum != 0:
        if is_train:
            ratio_str = ":".join(str(r) for r in task_ratio)
            raise ValueError(
                f"[MultiTask256DataLoader] batch_size ({batch_size}) must be a multiple of "
                f"{ratio_sum} for {ratio_str} sampling."
            )
        batch_size = ratio_sum * 4

    default_ps = int(d_cfg.get("patch_size", 256))
    glas_patch_size = int(d_cfg.get("glas_patch_size", default_ps))
    cell_patch_size = int(d_cfg.get("cell_patch_size", default_ps))
    if glas_patch_size != cell_patch_size:
        raise ValueError(
            f"[MultiTask256DataLoader] Uniform 256 loader requires glas_patch_size == cell_patch_size, "
            f"got glas_patch_size={glas_patch_size}, cell_patch_size={cell_patch_size}."
        )

    return d_cfg, batch_size, glas_patch_size, cell_patch_size, task_ratio, include_monuseg


def _build_datasets_256(
    config: Dict[str, Any],
    glas_dir: Path,
    monusac_dir: Path,
    monuseg_dir: Optional[Path],
    patch_size: int,
    is_train: bool,
) -> Tuple[MultiTaskDataset, int, int]:
    d_cfg = config.get("dataset", config.get("data", {}))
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
        glas_dir,
        task="glas",
        target_size=patch_size,
        load_flow=False,
        use_full_boundary_jreg=glas_full_boundary,
    )
    monusac_ds = MultiTaskPatchDataset(
        monusac_dir,
        task="monusac",
        target_size=patch_size,
        load_flow=load_cell_flow,
    )

    seed = int(config.get("experiment", {}).get("seed", config.get("seed", 42)))
    import torch.distributed as dist
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    if is_train and d_cfg.get("class_balance_monusac", True):
        sac_gen = torch.Generator()
        sac_gen.manual_seed(seed)
        monusac_ds = ClassBalancedMoNuSACDataset(
            monusac_ds,
            patches_per_class=int(d_cfg.get("patches_per_class", 120)),
            generator=sac_gen,
            verbose=(rank == 0),
        )

    monuseg_ds = (
        MultiTaskPatchDataset(
            monuseg_dir,
            task="monuseg",
            target_size=patch_size,
            load_flow=load_cell_flow,
        )
        if monuseg_dir is not None
        else None
    )

    spatial_aug = None
    if is_train:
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
    return dataset, rank, world_size


def create_multitask_256_dataloader(config: Dict[str, Any]) -> DataLoader:
    """Creates the uniform 256x256 multi-task training DataLoader (default 2:1:1 ratio, batch_size=16)."""
    d_cfg, batch_size, glas_ps, _, task_ratio, include_monuseg = _resolve_256_setup(config, is_train=True)

    glas_dir = Path(d_cfg.get("glas_dir") or (PROJECT_ROOT / "data" / f"glas_train_patch_{glas_ps}_adaptive"))
    monusac_dir = Path(d_cfg.get("monusac_dir") or (PROJECT_ROOT / "data" / f"monusac_train_patch_{glas_ps}_adaptive"))
    monuseg_dir = (
        Path(d_cfg.get("monuseg_dir") or (PROJECT_ROOT / "data" / f"monuseg_train_patch_{glas_ps}_adaptive"))
        if include_monuseg
        else None
    )

    dataset, rank, world_size = _build_datasets_256(
        config=config,
        glas_dir=glas_dir,
        monusac_dir=monusac_dir,
        monuseg_dir=monuseg_dir,
        patch_size=glas_ps,
        is_train=True,
    )

    seed = int(config.get("experiment", {}).get("seed", config.get("seed", 42)))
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

    collate_fn = Uniform256MultiTaskCollateFn(expected_size=(glas_ps, glas_ps))
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=int(d_cfg.get("num_workers", 4)),
        pin_memory=bool(d_cfg.get("pin_memory", True)),
    )


def create_multitask_256_val_dataloader(config: Dict[str, Any]) -> Optional[DataLoader]:
    """Creates the uniform 256x256 multi-task validation DataLoader."""
    d_cfg, batch_size, glas_ps, _, task_ratio, include_monuseg = _resolve_256_setup(config, is_train=False)

    glas_val = Path(d_cfg.get("glas_val_dir") or (PROJECT_ROOT / "data" / f"glas_val_patch_{glas_ps}_adaptive"))
    monusac_val = Path(d_cfg.get("monusac_val_dir") or (PROJECT_ROOT / "data" / f"monusac_val_patch_{glas_ps}_adaptive"))
    if not (glas_val.exists() and monusac_val.exists()):
        return None

    monuseg_val = None
    if include_monuseg:
        monuseg_val = Path(d_cfg.get("monuseg_val_dir") or (PROJECT_ROOT / "data" / f"monuseg_val_patch_{glas_ps}_adaptive"))
        if not monuseg_val.exists():
            return None

    dataset, rank, world_size = _build_datasets_256(
        config=config,
        glas_dir=glas_val,
        monusac_dir=monusac_val,
        monuseg_dir=monuseg_val,
        patch_size=glas_ps,
        is_train=False,
    )

    batch_sampler = EqualTaskBatchSampler(
        dataset_lengths=dataset.get_dataset_lengths(),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        rank=rank,
        world_size=world_size,
        task_ratio=task_ratio,
    )

    collate_fn = Uniform256MultiTaskCollateFn(expected_size=(glas_ps, glas_ps))
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=int(d_cfg.get("num_workers", 2)),
        pin_memory=bool(d_cfg.get("pin_memory", True)),
    )


__all__ = ["create_multitask_256_dataloader", "create_multitask_256_val_dataloader"]
