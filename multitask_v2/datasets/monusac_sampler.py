# datasets/monusac_sampler.py
"""
Class-Balanced Rare-Class Oversampling Wrapper for MoNuSAC.
Mitigates severe class imbalance (especially Macrophage and Neutrophil scarcity)
by maintaining 4 class-specific patch pools and drawing an equal number of
patches per class each epoch via circular shuffle queues.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import torch
from torch.utils.data import Dataset

from datasets.utils import CLASS_NAMES, compute_or_load_patch_class_stats


class ClassBalancedMoNuSACDataset(Dataset):
    """
    Wraps a MoNuSAC base dataset (e.g., PhenotypeClassificationDataset, JReg4ClassDataset,
    JReg3ClassDataset, BinarySegmentationDataset, or FlowRegressionDataset) to provide
    epoch-level 1:1:1:1 class-balanced sampling across:
      0: Epithelial
      1: Lymphocyte
      2: Neutrophil
      3: Macrophage
    """

    def __init__(
        self,
        base_dataset: Dataset,
        patches_per_class: int = 120,
        generator: Optional[torch.Generator] = None,
        force_recompute_stats: bool = False,
        verbose: bool = True,
    ):
        if not hasattr(base_dataset, "data_dir") or not hasattr(base_dataset, "samples"):
            raise ValueError(
                "[ClassBalancedMoNuSACDataset] base_dataset must expose `data_dir` and `samples` attributes."
            )
        if len(base_dataset) == 0:
            raise ValueError("[ClassBalancedMoNuSACDataset] base_dataset is empty.")

        self.base_dataset = base_dataset
        self.data_dir = Path(base_dataset.data_dir)
        self.samples = base_dataset.samples
        self.task = getattr(base_dataset, "task", "monusac")
        self.patches_per_class = max(1, int(patches_per_class))
        self.generator = generator

        self.patch_stats: Dict[str, Dict[str, Any]] = compute_or_load_patch_class_stats(
            self.data_dir,
            force_recompute=force_recompute_stats,
        )

        # Build 4 class pools from base_dataset.samples
        self.class_pools: List[List[int]] = [[] for _ in range(4)]
        for idx, sample in enumerate(self.samples):
            patch_name = Path(sample[0]).stem
            stat = self.patch_stats.get(patch_name, {})
            for cls_idx in stat.get("classes_present", []):
                if 0 <= int(cls_idx) < 4:
                    self.class_pools[int(cls_idx)].append(idx)

        all_indices = list(range(len(self.base_dataset)))
        for cls_idx in range(4):
            if len(self.class_pools[cls_idx]) == 0:
                if verbose:
                    print(
                        f"[ClassBalancedMoNuSACDataset] Warning: Pool for {CLASS_NAMES[cls_idx]} "
                        f"is empty. Falling back to all {len(all_indices)} patches."
                    )
                self.class_pools[cls_idx] = list(all_indices)

        # Circular shuffle queues and pointers per class
        self._queues: List[List[int]] = [[] for _ in range(4)]
        self._ptrs: List[int] = [0, 0, 0, 0]
        self.active_indices: List[int] = []

        self.resample()
        if verbose:
            self.print_class_distribution()

    def _draw_from_class(self, cls_idx: int, count: int) -> List[int]:
        pool = self.class_pools[cls_idx]
        drawn: List[int] = []
        while len(drawn) < count:
            if self._ptrs[cls_idx] >= len(self._queues[cls_idx]):
                perm = torch.randperm(len(pool), generator=self.generator).tolist()
                self._queues[cls_idx] = [pool[i] for i in perm]
                self._ptrs[cls_idx] = 0
            need = count - len(drawn)
            avail = len(self._queues[cls_idx]) - self._ptrs[cls_idx]
            take = min(need, avail)
            start = self._ptrs[cls_idx]
            drawn.extend(self._queues[cls_idx][start : start + take])
            self._ptrs[cls_idx] += take
        return drawn

    def resample(self) -> List[int]:
        """Draws `patches_per_class` patches per class and randomly interleaves them."""
        selected: List[int] = []
        for cls_idx in range(4):
            selected.extend(self._draw_from_class(cls_idx, self.patches_per_class))
        perm = torch.randperm(len(selected), generator=self.generator).tolist()
        self.active_indices = [selected[i] for i in perm]
        return self.active_indices

    def get_class_distribution(self) -> Dict[str, Any]:
        """Returns pool sizes and active-epoch class patch/pixel distributions."""
        pool_sizes = {CLASS_NAMES[i]: len(self.class_pools[i]) for i in range(4)}
        active_patch_counts = {CLASS_NAMES[i]: 0 for i in range(4)}
        active_class_pixels = {CLASS_NAMES[i]: 0 for i in range(4)}

        for idx in self.active_indices:
            patch_name = Path(self.samples[idx][0]).stem
            stat = self.patch_stats.get(patch_name, {})
            for cls_idx in stat.get("classes_present", []):
                if 0 <= int(cls_idx) < 4:
                    active_patch_counts[CLASS_NAMES[int(cls_idx)]] += 1
            cls_pixels = stat.get("class_pixels", [])
            for i in range(min(4, len(cls_pixels))):
                active_class_pixels[CLASS_NAMES[i]] += int(cls_pixels[i])

        total_fg = sum(active_class_pixels.values())
        active_pixel_ratios = {
            name: (px / total_fg if total_fg > 0 else 0.0)
            for name, px in active_class_pixels.items()
        }

        return {
            "patches_per_class": self.patches_per_class,
            "total_active_patches": len(self.active_indices),
            "base_dataset_size": len(self.base_dataset),
            "pool_sizes": pool_sizes,
            "active_patch_counts": active_patch_counts,
            "active_class_pixels": active_class_pixels,
            "active_pixel_ratios": active_pixel_ratios,
        }

    def print_class_distribution(self) -> None:
        """Prints a formatted summary of class pools and active epoch distribution."""
        dist = self.get_class_distribution()
        print(
            f"[ClassBalancedMoNuSACDataset] Base: {dist['base_dataset_size']} patches -> "
            f"Active Epoch: {dist['total_active_patches']} patches ({self.patches_per_class}/class)"
        )
        for name in CLASS_NAMES:
            pool_n = dist["pool_sizes"][name]
            act_n = dist["active_patch_counts"][name]
            px_pct = dist["active_pixel_ratios"][name] * 100.0
            print(
                f"  - {name:<11s}: pool={pool_n:>3d} patches | "
                f"active_presence={act_n:>3d} patches | fg_pixels={px_pct:5.2f}%"
            )

    def __len__(self) -> int:
        return len(self.active_indices)

    def __getitem__(self, idx: int) -> Any:
        return self.base_dataset[self.active_indices[idx]]


__all__ = ["ClassBalancedMoNuSACDataset"]
