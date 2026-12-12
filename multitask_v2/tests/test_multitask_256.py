import copy
import glob
import os
import re
import unittest
from pathlib import Path

import numpy as np
import torch

from create_datasets.utils import get_patch_starts as create_get_patch_starts
from datasets.dataset_multitask_256 import (
    create_multitask_256_dataloader,
    create_multitask_256_val_dataloader,
)
from datasets.multitask_collate_256 import Uniform256MultiTaskCollateFn
from losses.Loss import build_loss
from models.concat_downsample_attention import ThreeEncoderTwoDecoderModel, TwoEncoderTwoDecoderModel
from scripts.build_models import build_model
from utils.config import load_config
from utils.test_utils import get_patch_starts as test_get_patch_starts

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CFG_512_ADAPTIVE = (
    "configs/adaptive_stride/glas_512/3datasets/2enc_geom/glas_j4_cell_flow/"
    "mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive.yaml"
)

GLAS_256_CONFIGS = [
    "configs/adaptive_stride/glas_256/3datasets/3enc/glas_bin_cell_flow/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive.yaml",
    "configs/adaptive_stride/glas_256/3datasets/3enc/glas_bin_cell_flow/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive.yaml",
    "configs/adaptive_stride/glas_256/3datasets/3enc/glas_bin_cell_flow/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive.yaml",
    "configs/adaptive_stride/glas_256/3datasets/3enc/glas_bin_cell_flow/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive.yaml",
    "configs/adaptive_stride/glas_256/3datasets/3enc/glas_j4_cell_flow/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive.yaml",
    "configs/adaptive_stride/glas_256/3datasets/3enc/glas_j4_cell_flow/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive.yaml",
    "configs/adaptive_stride/glas_256/3datasets/3enc/glas_j4_cell_flow/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive.yaml",
    "configs/adaptive_stride/glas_256/3datasets/3enc/glas_j4_cell_flow/mt_3enc_glas256_j4_topo_cell_flow_cls_jreg_static_lr_adaptive.yaml",
]


def _shrink_cfg(cfg):
    c = copy.deepcopy(cfg)
    enc_key = "image_encoder" if "image_encoder" in c["model"] else "encoder"
    c["model"][enc_key]["encoder_channels"] = [16, 32, 32, 64]
    if "edgemap_encoder" in c["model"]:
        c["model"]["edgemap_encoder"]["encoder_channels"] = [16, 32, 32, 64]
    if "geometric_encoder" in c["model"]:
        c["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
    for dec_key in ("gland_decoder", "cell_decoder", "decoder"):
        if dec_key in c["model"]:
            c["model"][dec_key]["decoder_channels"] = [64, 32, 32, 16]
            c["model"][dec_key]["skip_channels"] = [32, 32, 16]
            c["model"][dec_key]["embed_dim"] = 32
            c["model"][dec_key]["pooled_sizes"] = [[4, 4], [4, 4], [8, 8], [8, 8]]
    return c


class TestAdaptiveStrideAnd256Pipeline(unittest.TestCase):
    def test_adaptive_get_patch_starts_exact_values_and_invariants(self):
        self.assertEqual(create_get_patch_starts(200, 256, None), [0])
        self.assertEqual(create_get_patch_starts(256, 256, None), [0])
        self.assertEqual(create_get_patch_starts(522, 256, None), [0, 133, 266])
        self.assertEqual(create_get_patch_starts(775, 256, None), [0, 173, 346, 519])
        self.assertEqual(create_get_patch_starts(755, 512, None), [0, 243])
        self.assertEqual(create_get_patch_starts(1000, 256, None), [0, 248, 496, 744])
        self.assertEqual(create_get_patch_starts(1024, 256, None), [0, 256, 512, 768])

        for dim_len in (257, 430, 522, 589, 775, 1000, 1280):
            for p_size in (256, 512):
                starts = create_get_patch_starts(dim_len, p_size, None)
                self.assertEqual(starts[0], 0)
                if dim_len > p_size:
                    self.assertEqual(starts[-1], dim_len - p_size)
                    expected_n = int(np.ceil(dim_len / p_size))
                    self.assertEqual(len(starts), expected_n)
                    for a, b in zip(starts[:-1], starts[1:]):
                        self.assertLessEqual(b - a, p_size)
                # Matches inference get_patch_starts when stride=None
                self.assertEqual(starts, test_get_patch_starts(dim_len, p_size, stride=None))

        # Explicit positive stride preserves fixed sliding behavior
        self.assertEqual(create_get_patch_starts(1000, 256, 128), [0, 128, 256, 384, 512, 640, 744])
        with self.assertRaises(ValueError):
            create_get_patch_starts(1000, 256, 0)
        with self.assertRaises(ValueError):
            create_get_patch_starts(1000, 256, -16)

    def test_generated_adaptive_patch_directories(self):
        expected_dirs = {
            "glas_train_patch_512_adaptive": (264, (512, 512)),
            "glas_val_patch_512_adaptive": (64, (512, 512)),
            "glas_train_patch_256_adaptive": (792, (256, 256)),
            "glas_val_patch_256_adaptive": (192, (256, 256)),
            "monuseg_train_patch_256_adaptive": (480, (256, 256)),
            "monuseg_val_patch_256_adaptive": (112, (256, 256)),
        }
        for d_name, (expected_cnt, expected_shape) in expected_dirs.items():
            img_paths = sorted(glob.glob(str(PROJECT_ROOT / "data" / d_name / "images" / "*.npy")))
            self.assertEqual(len(img_paths), expected_cnt, f"Unexpected count in {d_name}")
            arr = np.load(img_paths[0], mmap_mode="r")
            self.assertEqual(arr.shape[:2], expected_shape)

        # Verify zero padding in GLaS 256 adaptive (both train and val)
        for d_name in ("glas_train_patch_256_adaptive", "glas_val_patch_256_adaptive"):
            lm_paths = sorted(glob.glob(str(PROJECT_ROOT / "data" / d_name / "loss_masks" / "*.npy")))
            self.assertGreater(len(lm_paths), 0)
            for p in lm_paths:
                lm = np.load(p)
                self.assertEqual(float(lm.min()), 1.0, f"Unexpected padding in {d_name}/{os.path.basename(p)}")

        # Verify adaptive coordinates on GLaS 256 train_1 (522x775)
        t1_files = sorted(glob.glob(str(PROJECT_ROOT / "data" / "glas_train_patch_256_adaptive" / "images" / "train_1_y*.npy")))
        coords = []
        for f in t1_files:
            m = re.match(r"^train_1_y(\d+)_x(\d+)\.npy$", os.path.basename(f))
            if m:
                coords.append((int(m.group(1)), int(m.group(2))))
        self.assertEqual(sorted(set(y for y, _ in coords)), [0, 133, 266])
        self.assertEqual(sorted(set(x for _, x in coords)), [0, 173, 346, 519])

        # Verify adaptive coordinates on MoNuSeg 256 (1000x1000)
        ms_files = sorted(
            glob.glob(str(PROJECT_ROOT / "data" / "monuseg_train_patch_256_adaptive" / "images" / "TCGA-18-5592-01Z-00-DX1_y*.npy"))
        )
        ms_coords = []
        for f in ms_files:
            m = re.match(r"^.*_y(\d+)_x(\d+)\.npy$", os.path.basename(f))
            if m:
                ms_coords.append((int(m.group(1)), int(m.group(2))))
        self.assertEqual(sorted(set(y for y, _ in ms_coords)), [0, 248, 496, 744])
        self.assertEqual(sorted(set(x for _, x in ms_coords)), [0, 248, 496, 744])

        # Verify MoNuSAC 256 adaptive directories + cached stats exist and load
        for d_name in ("monusac_train_patch_256_adaptive", "monusac_val_patch_256_adaptive"):
            sac_imgs = sorted(glob.glob(str(PROJECT_ROOT / "data" / d_name / "images" / "*.npy")))
            self.assertGreater(len(sac_imgs), 0, f"{d_name} is empty")
            self.assertEqual(np.load(sac_imgs[0], mmap_mode="r").shape[:2], (256, 256))
        self.assertTrue((PROJECT_ROOT / "data" / "monusac_train_patch_256_adaptive" / "patch_class_stats.json").exists())

    def test_uniform_collate_preserves_cell_flow_with_flow_free_glas(self):
        collate = Uniform256MultiTaskCollateFn(expected_size=(256, 256))
        glas_item = {
            "image": torch.rand(3, 256, 256),
            "binary_mask": torch.ones(1, 256, 256),
            "target_4class": torch.ones(256, 256, dtype=torch.long),
            "target_3class": torch.ones(256, 256, dtype=torch.long),
            "sdf": torch.zeros(1, 256, 256),
            "loss_mask": torch.ones(1, 256, 256),
            "task_id": 0,
            "patch_name": "glas_0",
        }
        monuseg_flow = torch.full((2, 256, 256), 0.75)
        monuseg_item = {
            "image": torch.rand(3, 256, 256),
            "binary_mask": torch.ones(1, 256, 256),
            "target_4class": torch.ones(256, 256, dtype=torch.long),
            "target_3class": torch.ones(256, 256, dtype=torch.long),
            "hv_map": monuseg_flow,
            "sdf": torch.zeros(1, 256, 256),
            "loss_mask": torch.ones(1, 256, 256),
            "task_id": 1,
            "patch_name": "monuseg_0",
        }
        monusac_flow = torch.full((2, 256, 256), -0.5)
        monusac_cls = torch.full((256, 256), 2, dtype=torch.long)
        monusac_item = {
            "image": torch.rand(3, 256, 256),
            "binary_mask": torch.ones(1, 256, 256),
            "target_4class": torch.ones(256, 256, dtype=torch.long),
            "target_3class": torch.ones(256, 256, dtype=torch.long),
            "hv_map": monusac_flow,
            "class_map": monusac_cls,
            "sdf": torch.zeros(1, 256, 256),
            "loss_mask": torch.ones(1, 256, 256),
            "task_id": 2,
            "patch_name": "monusac_0",
        }

        out = collate([glas_item, monuseg_item, glas_item, monusac_item])
        self.assertFalse(out["mixed_resolution"])
        self.assertEqual(out["image"].shape, (4, 3, 256, 256))
        self.assertTrue(torch.allclose(out["hv_map"][0], torch.zeros(2, 256, 256)))
        self.assertTrue(torch.allclose(out["hv_map"][1], monuseg_flow))
        self.assertTrue(torch.allclose(out["hv_map"][2], torch.zeros(2, 256, 256)))
        self.assertTrue(torch.allclose(out["hv_map"][3], monusac_flow))
        self.assertTrue((out["class_map"][0] == -1).all())
        self.assertTrue((out["class_map"][1] == -1).all())
        self.assertTrue((out["class_map"][3] == 2).all())

        # Mixed spatial shapes must fail loudly
        bad_item = copy.deepcopy(glas_item)
        bad_item["image"] = torch.rand(3, 128, 128)
        with self.assertRaises(ValueError):
            collate([glas_item, bad_item])

    def test_dataloader_256_batch_ratio_and_shapes(self):
        cfg = load_config(str(PROJECT_ROOT / GLAS_256_CONFIGS[0]))
        cfg["dataset"]["num_workers"] = 0
        cfg["dataset"]["pin_memory"] = False
        loader = create_multitask_256_dataloader(cfg)
        val_loader = create_multitask_256_val_dataloader(cfg)
        self.assertIsNotNone(val_loader)

        batch = next(iter(loader))
        self.assertFalse(batch["mixed_resolution"])
        self.assertEqual(batch["image"].shape, (16, 3, 256, 256))
        self.assertEqual(batch["image"].dtype, torch.float32)
        tids = batch["task_ids"]
        self.assertEqual(int((tids == 0).sum().item()), 8)
        self.assertEqual(int((tids == 1).sum().item()), 4)
        self.assertEqual(int((tids == 2).sum().item()), 4)
        # Verify real non-zero flow preserved on cell samples while GLaS is zero
        self.assertEqual(float(batch["hv_map"][tids == 0].abs().max().item()), 0.0)
        self.assertGreater(float(batch["hv_map"][tids != 0].abs().max().item()), 0.0)

        val_batch = next(iter(val_loader))
        self.assertFalse(val_batch["mixed_resolution"])
        self.assertEqual(val_batch["image"].shape[1:], (3, 256, 256))

    def test_configs_slurm_files_and_forward_backward_smoke(self):
        # 1. Verify 512px adaptive config & SLURM job (uses train_multitask.py, 2enc_geom, 1:2:2, bs=10)
        cfg512_path = PROJECT_ROOT / CFG_512_ADAPTIVE
        self.assertTrue(cfg512_path.exists())
        cfg512 = load_config(str(cfg512_path))
        self.assertEqual(cfg512["dataset"]["glas_patch_size"], 512)
        self.assertEqual(cfg512["dataset"]["task_ratio"], [1, 2, 2])
        self.assertEqual(cfg512["training"]["batch_size"], 10)
        self.assertTrue(cfg512["dataset"]["glas_dir"].endswith("glas_train_patch_512_adaptive"))

        slurm512_path = PROJECT_ROOT / CFG_512_ADAPTIVE.replace("configs/", "jobs/").replace(".yaml", ".slurm")
        self.assertTrue(slurm512_path.exists())
        slurm512_txt = slurm512_path.read_text(encoding="utf-8")
        self.assertIn("scripts/train_multitask.py", slurm512_txt)
        self.assertNotIn("scripts/train_multitask_256.py", slurm512_txt)
        self.assertIn(CFG_512_ADAPTIVE, slurm512_txt)

        model512 = build_model(_shrink_cfg(cfg512))
        self.assertIsInstance(model512, TwoEncoderTwoDecoderModel)
        crit512 = build_loss(cfg512)
        crit512.zero_grad()
        g_batch = {
            "image": torch.randn(2, 3, 64, 64),
            "task_ids": torch.tensor([0, 0], dtype=torch.long),
            "binary_mask": (torch.rand(2, 1, 64, 64) > 0.5).float(),
            "target_4class": torch.randint(0, 4, (2, 64, 64)),
            "target_3class": torch.randint(0, 3, (2, 64, 64)),
            "sdf": torch.randn(2, 1, 64, 64),
            "class_map": torch.full((2, 64, 64), -1, dtype=torch.long),
            "hv_map": torch.zeros(2, 2, 64, 64),
            "loss_mask": torch.ones(2, 1, 64, 64),
        }
        preds_g = model512(g_batch["image"], task_ids=g_batch["task_ids"])
        loss_g, _ = crit512(preds_g, g_batch)
        self.assertTrue(torch.isfinite(loss_g))
        loss_g.backward()

        # 2. Verify all 8 GLaS-256 adaptive configs & SLURM jobs + FP32 forward/backward
        for rel_cfg in GLAS_256_CONFIGS:
            cfg_path = PROJECT_ROOT / rel_cfg
            self.assertTrue(cfg_path.exists(), f"Missing {rel_cfg}")
            cfg = load_config(str(cfg_path))
            self.assertEqual(cfg["dataset"]["glas_patch_size"], 256)
            self.assertEqual(cfg["dataset"]["cell_patch_size"], 256)
            self.assertEqual(cfg["dataset"]["task_ratio"], [2, 1, 1])
            self.assertEqual(cfg["training"]["batch_size"], 16)
            self.assertEqual(cfg["model"]["image_encoder"]["encoder_channels"], [64, 128, 128, 256])
            self.assertEqual(cfg["model"]["image_encoder"]["sd_conv_type"], "gray")
            self.assertEqual(cfg["model"]["image_encoder"]["bottleneck_kernel"], 3)
            for dk in ("gland_decoder", "cell_decoder"):
                self.assertEqual(cfg["model"][dk]["decoder_channels"], [256, 128, 128, 64])
                self.assertEqual(cfg["model"][dk]["pooled_sizes"], [[16, 16], [16, 16], [32, 32], [32, 32]])
                self.assertEqual(cfg["model"][dk]["r"], [16, 16, 8])
                self.assertEqual(cfg["model"][dk]["sde_block"], ["Full", "Full", "Full"])

            slurm_path = PROJECT_ROOT / rel_cfg.replace("configs/", "jobs/").replace(".yaml", ".slurm")
            self.assertTrue(slurm_path.exists(), f"Missing {slurm_path}")
            slurm_txt = slurm_path.read_text(encoding="utf-8")
            self.assertIn("scripts/train_multitask_256.py", slurm_txt)
            self.assertIn(rel_cfg, slurm_txt)

            model = build_model(_shrink_cfg(cfg))
            self.assertIsInstance(model, ThreeEncoderTwoDecoderModel)
            crit = build_loss(cfg)
            batch = {
                "image": torch.randn(4, 3, 64, 64),
                "task_ids": torch.tensor([0, 0, 1, 2], dtype=torch.long),
                "binary_mask": (torch.rand(4, 1, 64, 64) > 0.5).float(),
                "target_4class": torch.randint(0, 4, (4, 64, 64)),
                "target_3class": torch.randint(0, 3, (4, 64, 64)),
                "sdf": torch.randn(4, 1, 64, 64),
                "class_map": torch.cat([
                    torch.full((3, 64, 64), -1, dtype=torch.long),
                    torch.randint(0, 5, (1, 64, 64)),
                ], dim=0),
                "hv_map": torch.clamp(torch.randn(4, 2, 64, 64), -1.0, 1.0),
                "loss_mask": torch.ones(4, 1, 64, 64),
            }
            preds = model(batch["image"], task_ids=batch["task_ids"])
            loss, _ = crit(preds, batch)
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss for {rel_cfg}")
            loss.backward()
            grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
            self.assertGreater(grad_norm, 0.0)


if __name__ == "__main__":
    unittest.main()
