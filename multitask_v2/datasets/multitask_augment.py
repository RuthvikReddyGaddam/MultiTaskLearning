# datasets/multitask_augment.py

from typing import Dict, Any, Optional
import torch
from datasets.transforms import get_train_transforms, TorchvisionTrainTransform


class MultiTaskSpatialAugmentor:
    """
    Synchronous spatial and appearance augmentation for multi-task pathology patches
    powered by torchvision v2 transforms.
    Transforms:
      - 'image':          [3, H, W] float32 in [0, 1]
      - 'binary_mask':    [1, H, W] float32 binary mask
      - 'mask':           [1, H, W] float32 valid loss mask (if loss_mask present)
      - 'loss_mask':      [1, H, W] float32 valid tissue mask
      - 'instance_mask':  [1, H, W] or [H, W] int64 instance mask
      - 'sdf':            [1, H, W] float32 signed distance map
      - 'class_mask':     Optional [5, H, W] float32 multi-class mask
      - 'class_map':      Optional [H, W] int64 multi-class semantic map
      - 'target_4class':  [H, W] int64 4-class target
      - 'target_3class':  [H, W] int64 3-class target
    """
    def __init__(
        self,
        p_hflip: float = 0.5,
        p_vflip: float = 0.5,
        p_rot90: float = 0.5,
        p_flip: Optional[float] = None,
        color_jitter: bool = True,
        min_valid_pixels: int = 64,
        **kwargs,
    ):
        if p_flip is not None:
            p_hflip = p_flip
            p_vflip = p_flip

        self.min_valid_pixels = int(min_valid_pixels)
        p_jitter = float(kwargs.pop("p_jitter", 0.80)) if color_jitter else 0.0

        self.transform = get_train_transforms(
            p_hflip=p_hflip,
            p_vflip=p_vflip,
            p_rot90=p_rot90,
            p_jitter=p_jitter,
            **kwargs,
        )
        safe_kwargs = dict(kwargs)
        safe_kwargs["p_affine"] = 0.0
        safe_kwargs["p_elastic"] = 0.0
        self.safe_transform = get_train_transforms(
            p_hflip=p_hflip,
            p_vflip=p_vflip,
            p_rot90=p_rot90,
            p_jitter=p_jitter,
            **safe_kwargs,
        )

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        orig_sample = {
            k: (v.clone() if torch.is_tensor(v) else v)
            for k, v in sample.items()
        }
        has_loss_mask = "loss_mask" in orig_sample and orig_sample["loss_mask"] is not None
        orig_valid = float((orig_sample["loss_mask"] > 0.5).sum().item()) if has_loss_mask else 0.0

        sample = self.transform(sample)

        if (
            has_loss_mask
            and orig_valid >= self.min_valid_pixels
            and float((sample["loss_mask"] > 0.5).sum().item()) < self.min_valid_pixels
        ):
            sample = self.safe_transform(orig_sample)

        if "loss_mask" in sample and sample["loss_mask"] is not None:
            sample["mask"] = sample["loss_mask"]
            if "class_map" in sample and sample["class_map"] is not None:
                invalid = sample["loss_mask"].squeeze(0) < 0.5
                sample["class_map"] = sample["class_map"].masked_fill(invalid, -1)

        return sample
