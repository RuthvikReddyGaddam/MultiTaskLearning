# datasets/transforms.py
"""
Torchvision v2 Transforms for Histopathology Patches.
Converts ground-truth patches and images into torchvision tv_tensors (Image, Mask),
applies synchronous spatial and appearance augmentations, and returns proper PyTorch tensors
for training.
"""

from typing import Dict, Any, Union, Tuple, Optional
import math
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as Fv2
from torchvision.transforms import InterpolationMode


class TorchvisionTrainTransform:
    """
    Standard patch-level training augmentations using torchvision v2.
    Synchronously transforms Image and ground truth Mask/Target tensors:
      - Geometric: Random horizontal/vertical flip, random discrete 90-degree rotations,
                   random affine (translation, scaling, rotation, shear), and elastic tissue deformation.
      - Appearance (Image only): ColorJitter, sharpness adjustment, autocontrast, and Gaussian blur.
    Supports both tuple/varargs signatures:
      img, target_4class, binary_mask, sdf = transform(img, target_4class, binary_mask, sdf)
    and dictionary signatures:
      sample = transform(sample)
    """
    def __init__(
        self,
        p_hflip: float = 0.5,
        p_vflip: float = 0.5,
        p_rot90: float = 0.5,
        p_affine: float = 0.45,
        p_elastic: float = 0.25,
        p_jitter: float = 0.80,
        affine_degrees: float = 15.0,
        affine_translate: float = 0.08,
        affine_scale: Tuple[float, float] = (0.85, 1.15),
        jitter_brightness: float = 0.35,
        jitter_contrast: float = 0.35,
        jitter_saturation: float = 0.35,
        jitter_hue: float = 0.08,
        p_noise: float = 0.25,
        noise_std: Tuple[float, float] = (0.01, 0.03),
        **kwargs,
    ):
        transforms_list = [
            # --------------------------------------------------
            # 1. Basic geometric augmentation
            # --------------------------------------------------
            v2.RandomHorizontalFlip(p=p_hflip),
            v2.RandomVerticalFlip(p=p_vflip),
        ]

        if p_rot90 > 0:
            transforms_list.append(
                v2.RandomApply(
                    [
                        v2.RandomChoice([
                            v2.RandomRotation((90, 90)),
                            v2.RandomRotation((180, 180)),
                            v2.RandomRotation((270, 270)),
                        ])
                    ],
                    p=p_rot90,
                )
            )

        if p_affine > 0:
            transforms_list.append(
                v2.RandomApply(
                    [
                        v2.RandomAffine(
                            degrees=float(affine_degrees),
                            translate=(float(affine_translate), float(affine_translate)),
                            scale=(float(affine_scale[0]), float(affine_scale[1])),
                            shear=(-5, 5),
                            interpolation=InterpolationMode.BILINEAR,
                            fill={
                                tv_tensors.Image: 1.0,
                                tv_tensors.Mask: 0,
                            },
                        )
                    ],
                    p=p_affine,
                )
            )

        if p_elastic > 0:
            transforms_list.append(
                v2.RandomApply(
                    [
                        v2.ElasticTransform(
                            alpha=20.0,
                            sigma=5.0,
                            interpolation=InterpolationMode.BILINEAR,
                            fill={
                                tv_tensors.Image: 1.0,
                                tv_tensors.Mask: 0,
                            },
                        )
                    ],
                    p=p_elastic,
                )
            )

        self.p_hflip = float(p_hflip)
        self.p_vflip = float(p_vflip)
        self.p_rot90 = float(p_rot90)
        self.p_affine = float(p_affine)
        self.affine_degrees = float(affine_degrees)
        self.affine_translate = float(affine_translate)
        self.affine_scale = (float(affine_scale[0]), float(affine_scale[1]))
        self.p_noise = float(p_noise) if p_jitter > 0 else 0.0
        self.noise_std = (float(noise_std[0]), float(noise_std[1]))

        # Appearance-only RGB pipeline (no H&E stain deconvolution; applied to image only)
        appearance_list = []
        if p_jitter > 0:
            appearance_list.extend([
                v2.RandomApply(
                    [
                        v2.ColorJitter(
                            brightness=float(jitter_brightness),
                            contrast=float(jitter_contrast),
                            saturation=float(jitter_saturation),
                            hue=float(jitter_hue),
                        )
                    ],
                    p=min(1.0, max(float(p_jitter), 0.50)),
                ),
                v2.RandomAdjustSharpness(
                    sharpness_factor=1.5,
                    p=0.25,
                ),
                v2.RandomAutocontrast(p=0.15),
                v2.RandomApply(
                    [
                        v2.GaussianBlur(
                            kernel_size=3,
                            sigma=(0.1, 1.0),
                        )
                    ],
                    p=0.15,
                ),
            ])
        self.appearance_pipeline = v2.Compose(appearance_list) if appearance_list else None

        # --------------------------------------------------
        # 2. Appearance augmentations (applied to Image only)
        # --------------------------------------------------
        if appearance_list:
            transforms_list.extend(appearance_list)

        self.pipeline = v2.Compose(transforms_list)

    def _apply_gaussian_noise(self, img_t: torch.Tensor) -> torch.Tensor:
        if self.p_noise > 0 and torch.rand(1).item() < self.p_noise:
            lo, hi = self.noise_std
            std = lo + (hi - lo) * torch.rand(1).item()
            img_t = img_t + torch.randn_like(img_t) * std
        return img_t

    @staticmethod
    def _affine_tensor(
        t: torch.Tensor,
        angle: float,
        translate: list,
        scale: float,
        interpolation: InterpolationMode,
        fill_val: float,
    ) -> torch.Tensor:
        was_2d = (t.ndim == 2)
        orig_dtype = t.dtype
        work = t.unsqueeze(0) if was_2d else t
        if interpolation == InterpolationMode.BILINEAR and not work.is_floating_point():
            work = work.float()
        fill = [float(fill_val)] if work.is_floating_point() else [int(fill_val)]
        warped = Fv2.affine(
            work,
            angle=angle,
            translate=translate,
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=interpolation,
            fill=fill,
        )
        if was_2d:
            warped = warped.squeeze(0)
        if orig_dtype in (torch.int64, torch.int32, torch.uint8):
            warped = warped.to(orig_dtype)
        return warped

    def _prepare_image(self, img: torch.Tensor) -> tv_tensors.Image:
        """Converts raw image tensor to tv_tensors.Image with float32 in [0, 1]."""
        if not isinstance(img, tv_tensors.Image):
            if img.dtype == torch.uint8 or img.max() > 1.0:
                img = img.float() / 255.0
            else:
                img = img.float()
            return tv_tensors.Image(img)
        return img

    def __call__(self, *args, **kwargs) -> Any:
        # Dictionary input signature: sample = transform(sample) or transform(**kwargs)
        if (len(args) == 1 and isinstance(args[0], dict)) or (len(args) == 0 and len(kwargs) > 0):
            sample = args[0] if len(args) == 1 else kwargs
            if "image" not in sample:
                return sample

            mask_keys = [
                k for k in sample
                if k in (
                    "binary_mask",
                    "boundary_mask",
                    "mask",
                    "target_4class",
                    "target_3class",
                    "class_map",
                    "class_mask",
                    "sdf",
                    "instance_mask",
                    "loss_mask",
                    "valid_mask",
                ) and sample[k] is not None
            ]

            # Exact vector-preserving D4 spatial augmentation when 2D flow field [2, H, W] is present
            if "flow" in sample and sample["flow"] is not None:
                img_t = self._prepare_image(sample["image"]).as_subclass(torch.Tensor).float()
                flow_t = sample["flow"].float()
                spatial_keys = mask_keys

                # 1. Horizontal flip: dx -> -dx
                if self.p_hflip > 0 and torch.rand(1).item() < self.p_hflip:
                    img_t = torch.flip(img_t, dims=[-1])
                    flow_t = torch.flip(flow_t, dims=[-1]).clone()
                    flow_t[1] = -flow_t[1]
                    for k in spatial_keys:
                        sample[k] = torch.flip(sample[k], dims=[-1])

                # 2. Vertical flip: dy -> -dy
                if self.p_vflip > 0 and torch.rand(1).item() < self.p_vflip:
                    img_t = torch.flip(img_t, dims=[-2])
                    flow_t = torch.flip(flow_t, dims=[-2]).clone()
                    flow_t[0] = -flow_t[0]
                    for k in spatial_keys:
                        sample[k] = torch.flip(sample[k], dims=[-2])

                # 3. Discrete 90-degree CCW rotation (k in {1, 2, 3})
                if self.p_rot90 > 0 and torch.rand(1).item() < self.p_rot90:
                    k_rot = int(torch.randint(1, 4, (1,)).item())
                    img_t = torch.rot90(img_t, k=k_rot, dims=(-2, -1))
                    flow_rot = torch.rot90(flow_t, k=k_rot, dims=(-2, -1))
                    dy, dx = flow_rot[0], flow_rot[1]
                    if k_rot == 1:
                        flow_t = torch.stack([-dx, dy], dim=0)
                    elif k_rot == 2:
                        flow_t = torch.stack([-dy, -dx], dim=0)
                    else:
                        flow_t = torch.stack([dx, -dy], dim=0)
                    for k in spatial_keys:
                        sample[k] = torch.rot90(sample[k], k=k_rot, dims=(-2, -1))

                # 4. Continuous vector-preserving similarity affine (rotation + isotropic scale + translation)
                if self.p_affine > 0 and torch.rand(1).item() < self.p_affine:
                    _, H_img, W_img = img_t.shape
                    angle_deg = (2.0 * torch.rand(1).item() - 1.0) * self.affine_degrees
                    scale_lo, scale_hi = self.affine_scale
                    scale_val = scale_lo + (scale_hi - scale_lo) * torch.rand(1).item()
                    tx = int(round((2.0 * torch.rand(1).item() - 1.0) * self.affine_translate * W_img))
                    ty = int(round((2.0 * torch.rand(1).item() - 1.0) * self.affine_translate * H_img))
                    translate_xy = [tx, ty]

                    img_t = self._affine_tensor(
                        img_t, angle_deg, translate_xy, scale_val, InterpolationMode.BILINEAR, 1.0
                    )
                    flow_t = self._affine_tensor(
                        flow_t, angle_deg, translate_xy, scale_val, InterpolationMode.BILINEAR, 0.0
                    )
                    for k in spatial_keys:
                        interp = InterpolationMode.BILINEAR if k == "sdf" else InterpolationMode.NEAREST
                        sample[k] = self._affine_tensor(
                            sample[k], angle_deg, translate_xy, scale_val, interp, 0
                        )

                    # Fv2.affine(angle=+alpha) rotates clockwise in image (y-down, x-right) coordinates:
                    # dy' = dy*cos(a) + dx*sin(a),  dx' = -dy*sin(a) + dx*cos(a)
                    rad = math.radians(angle_deg)
                    c_a = math.cos(rad)
                    s_a = math.sin(rad)
                    dy, dx = flow_t[0], flow_t[1]
                    flow_t = torch.stack([dy * c_a + dx * s_a, -dy * s_a + dx * c_a], dim=0)

                    # Zero background flow and re-normalize foreground unit vectors after bilinear warp
                    fg_mask = None
                    if "binary_mask" in sample and sample["binary_mask"] is not None:
                        fg_mask = sample["binary_mask"].squeeze(0) > 0.5
                    elif "instance_mask" in sample and sample["instance_mask"] is not None:
                        fg_mask = sample["instance_mask"].squeeze(0) > 0

                    norms = torch.sqrt(flow_t[0] ** 2 + flow_t[1] ** 2)
                    if fg_mask is not None:
                        flow_t = flow_t * fg_mask.float().unsqueeze(0)
                        valid_fg = fg_mask & (norms > 1e-4)
                    else:
                        valid_fg = norms > 1e-4
                    if valid_fg.any():
                        flow_t[0, valid_fg] = flow_t[0, valid_fg] / norms[valid_fg]
                        flow_t[1, valid_fg] = flow_t[1, valid_fg] / norms[valid_fg]
                    flow_t = torch.nan_to_num(flow_t, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)

                # 5. Appearance-only RGB jitter + mild Gaussian noise (no H&E stain augmentation)
                if self.appearance_pipeline is not None:
                    img_t = self.appearance_pipeline(tv_tensors.Image(img_t)).as_subclass(torch.Tensor).float()
                img_t = self._apply_gaussian_noise(img_t)

                sample["image"] = torch.nan_to_num(img_t, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                sample["flow"] = flow_t.contiguous()
                for k in spatial_keys:
                    if k in ("target_4class", "target_3class", "class_map", "instance_mask"):
                        sample[k] = sample[k].long().contiguous()
                    else:
                        sample[k] = sample[k].float().contiguous()
                return sample

            img_tv = self._prepare_image(sample["image"])
            inputs: Dict[str, Any] = {"image": img_tv}
            for k in mask_keys:
                inputs[k] = tv_tensors.Mask(sample[k])

            out = self.pipeline(inputs)

            # Convert back to standard torch.Tensors with exact expected dtypes
            img_out = self._apply_gaussian_noise(out["image"].as_subclass(torch.Tensor).float())
            sample["image"] = torch.nan_to_num(img_out, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            for k in mask_keys:
                t = out[k].as_subclass(torch.Tensor)
                if k in ("target_4class", "target_3class", "class_map", "instance_mask"):
                    sample[k] = t.long()
                else:
                    sample[k] = t.float()
            return sample

        # Positional arguments signature: img, *masks = transform(img, *masks)
        if len(args) == 0:
            return None

        img_tv = self._prepare_image(args[0])
        tv_args = [img_tv]

        for m in args[1:]:
            if m is not None:
                tv_args.append(tv_tensors.Mask(m))
            else:
                tv_args.append(None)

        valid_indices = [i for i, x in enumerate(tv_args) if x is not None]
        to_transform = [tv_args[i] for i in valid_indices]

        transformed = self.pipeline(*to_transform)
        if not isinstance(transformed, (list, tuple)):
            transformed = [transformed]

        res = list(args)
        for idx, val in zip(valid_indices, transformed):
            t = val.as_subclass(torch.Tensor)
            if idx == 0:
                res[0] = torch.nan_to_num(t.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            else:
                orig_dtype = args[idx].dtype
                if orig_dtype in (torch.int64, torch.int32, torch.uint8):
                    res[idx] = t.long()
                else:
                    res[idx] = t.float()

        if len(res) == 1:
            return res[0]
        return tuple(res)


class TorchvisionTestTransform:
    """
    Deterministic evaluation/test transforms without random augmentations.
    Ensures input image is converted to float32 in [0, 1].
    """
    def _prepare_image(self, img: torch.Tensor) -> torch.Tensor:
        if img.dtype == torch.uint8 or img.max() > 1.0:
            return img.float() / 255.0
        return img.float()

    def __call__(self, *args, **kwargs) -> Any:
        if len(args) == 1 and isinstance(args[0], dict):
            sample = args[0]
            if "image" in sample:
                sample["image"] = self._prepare_image(sample["image"])
            return sample
        if len(args) == 0:
            return None
        res = list(args)
        res[0] = self._prepare_image(res[0])
        if len(res) == 1:
            return res[0]
        return tuple(res)


def get_train_transforms(**kwargs) -> TorchvisionTrainTransform:
    """Returns the training torchvision v2 transform pipeline."""
    return TorchvisionTrainTransform(**kwargs)


def get_test_transforms(**kwargs) -> TorchvisionTestTransform:
    """Returns the test/evaluation transform pipeline."""
    return TorchvisionTestTransform(**kwargs)


# Backward compatibility aliases
get_train_transform = get_train_transforms
get_test_transform = get_test_transforms
