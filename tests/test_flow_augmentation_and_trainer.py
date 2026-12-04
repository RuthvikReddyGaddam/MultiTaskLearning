import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from datasets.dataset_flow import FlowRegressionDataset, apply_flow_spatial_transform
from datasets.dataset_multitask import _apply_flow_spatial_augment
from losses.Loss import TaskSpecificLoss
from training.trainer_flow import FlowTrainer


def _make_offcenter_disk_sample(h: int = 64, w: int = 64, cy: int = 20, cx: int = 42, radius: float = 10.0):
    """Creates a synthetic [3, H, W] image, disk mask, and exact inward unit flow [2, H, W]."""
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    dx = float(cx) - xx
    dy = float(cy) - yy
    dist = torch.sqrt(dx ** 2 + dy ** 2)
    disk = dist <= radius

    fx = torch.zeros((h, w), dtype=torch.float32)
    fy = torch.zeros((h, w), dtype=torch.float32)
    valid = disk & (dist > 1e-6)
    fx[valid] = dx[valid] / dist[valid]
    fy[valid] = dy[valid] / dist[valid]

    image = torch.zeros((3, h, w), dtype=torch.float32)
    image[0] = disk.float() * 0.7 + 0.1
    image[1] = (yy / float(h)) * 0.5
    image[2] = (xx / float(w)) * 0.5

    return {
        "image": image,
        "binary_mask": disk.float().unsqueeze(0),
        "hv_map": torch.stack([fx, fy], dim=0),
        "sdf": (dist - radius).unsqueeze(0),
        "loss_mask": torch.ones((1, h, w), dtype=torch.float32),
        "mask": torch.ones((1, h, w), dtype=torch.float32),
    }


def _assert_inward_flow_aligned(testcase: unittest.TestCase, binary_mask: torch.Tensor, hv_map: torch.Tensor, msg: str = ""):
    """Recomputes transformed disk centroid from binary_mask and checks inward alignment on all r > 0 pixels."""
    fg = binary_mask.squeeze(0) > 0.5
    ys, xs = torch.where(fg)
    testcase.assertGreater(len(ys), 10, f"Foreground vanished {msg}")

    cy = ys.float().mean()
    cx = xs.float().mean()
    dx = cx - xs.float()
    dy = cy - ys.float()
    dist = torch.sqrt(dx ** 2 + dy ** 2)
    non_center = dist > 1.5
    testcase.assertTrue(non_center.any(), f"No non-center pixels {msg}")

    exp_fx = dx[non_center] / dist[non_center]
    exp_fy = dy[non_center] / dist[non_center]
    expected = torch.stack([exp_fx, exp_fy], dim=0)

    pred_fx = hv_map[0, ys[non_center], xs[non_center]]
    pred_fy = hv_map[1, ys[non_center], xs[non_center]]
    predicted = torch.stack([pred_fx, pred_fy], dim=0)

    cos_sim = (predicted * expected).sum(dim=0)
    testcase.assertGreater(
        float(cos_sim.min().item()),
        0.9999,
        f"Flow vector misaligned after transform {msg}: min_cos={cos_sim.min().item():.6f}",
    )
    testcase.assertTrue(
        torch.allclose(predicted, expected, atol=1e-4),
        f"Flow vector mismatch {msg}: max_diff={(predicted - expected).abs().max().item():.6f}",
    )

    bg_flow = hv_map[:, ~fg]
    testcase.assertEqual(float(bg_flow.abs().max().item()), 0.0, f"Background flow non-zero {msg}")


class _ControlledValFlowModel(nn.Module):
    """Deterministic stub whose eval predictions can favor Dice in epoch 1 and Flow in epoch 2."""

    def __init__(self, target_bin: torch.Tensor, target_hv: torch.Tensor):
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.register_buffer("target_bin", target_bin.clone())
        self.register_buffer("target_hv", target_hv.clone())
        self.val_pass = 0

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        tb = self.target_bin[:B]
        thv = self.target_hv[:B]

        if self.training:
            seg = (tb * 8.0 - (1.0 - tb) * 8.0) + 0.0 * self.dummy_param
            flow = thv * 0.9 + 0.0 * self.dummy_param
            return seg, flow

        self.val_pass += 1
        if self.val_pass == 1:
            # Epoch 1: perfect seg Dice (~1.0), collapsed zero flow (high val_flow_loss, ~0 cos_sim)
            seg = tb * 10.0 - (1.0 - tb) * 10.0
            flow = torch.zeros_like(thv)
        else:
            # Epoch 2: slightly degraded seg Dice (~0.90-0.93), accurate inward flow (low val_flow_loss, ~1.0 cos_sim)
            seg = tb * 10.0 - (1.0 - tb) * 10.0
            # Flip upper strip of background to FP so Dice drops below Epoch 1 while flow is nearly exact
            seg[:, :, :8, :40] = 10.0
            flow = thv * 0.95
        return seg, flow


class TestFlowAugmentationAndTrainer(unittest.TestCase):
    def test_flow_spatial_transform_inward_alignment_all_combos(self):
        """Checks all 16 flip x rot90 combinations across both Flow and MultiTask helpers."""
        sample = _make_offcenter_disk_sample()
        orig_hv = sample["hv_map"].clone()

        for hflip in (False, True):
            for vflip in (False, True):
                for k_rot in range(4):
                    tag = f"(hflip={hflip}, vflip={vflip}, k_rot={k_rot})"
                    out_flow = apply_flow_spatial_transform(sample, hflip=hflip, vflip=vflip, k_rot=k_rot)
                    out_mt = _apply_flow_spatial_augment(sample, hflip=hflip, vflip=vflip, k_rot=k_rot)

                    _assert_inward_flow_aligned(self, out_flow["binary_mask"], out_flow["hv_map"], f"dataset_flow {tag}")
                    _assert_inward_flow_aligned(self, out_mt["binary_mask"], out_mt["hv_map"], f"dataset_multitask {tag}")
                    self.assertTrue(torch.equal(out_flow["hv_map"], out_mt["hv_map"]))

        # Verify caller sample was not mutated in-place
        self.assertTrue(torch.equal(sample["hv_map"], orig_hv))

    def test_flow_regression_dataset_random_augment_always_inward(self):
        """Draws augmented samples from FlowRegressionDataset and verifies inward vector alignment."""
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            for sub in ("images", "binary_masks", "instance_masks", "hv_maps", "sdfs", "loss_masks"):
                (tmp_dir / sub).mkdir(parents=True, exist_ok=True)

            sample = _make_offcenter_disk_sample()
            img_np = (sample["image"].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            bm_np = sample["binary_mask"].squeeze(0).numpy().astype(np.int32)
            hv_np = sample["hv_map"].numpy().astype(np.float32)
            sdf_np = sample["sdf"].squeeze(0).numpy().astype(np.float32)
            lm_np = sample["loss_mask"].squeeze(0).numpy().astype(np.float32)

            np.save(tmp_dir / "images" / "sample_0.npy", img_np)
            np.save(tmp_dir / "binary_masks" / "sample_0.npy", bm_np)
            np.save(tmp_dir / "instance_masks" / "sample_0.npy", bm_np)
            np.save(tmp_dir / "hv_maps" / "sample_0.npy", hv_np)
            np.save(tmp_dir / "sdfs" / "sample_0.npy", sdf_np)
            np.save(tmp_dir / "loss_masks" / "sample_0.npy", lm_np)

            ds = FlowRegressionDataset(tmp_dir, task="monuseg", target_size=64, augment=True)
            for idx in range(30):
                item = ds[0]
                _assert_inward_flow_aligned(self, item["binary_mask"], item["hv_map"], f"random_draw_{idx}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_flow_trainer_composite_checkpoint_and_csv_logging(self):
        """Verifies FlowTrainer selects best.pt using composite seg+flow score and logs val_flow_loss & val_cos_sim."""
        sample = _make_offcenter_disk_sample()
        batch = {
            "image": sample["image"].unsqueeze(0),
            "binary_mask": sample["binary_mask"].unsqueeze(0),
            "hv_map": sample["hv_map"].unsqueeze(0),
            "sdf": sample["sdf"].unsqueeze(0),
            "loss_mask": sample["loss_mask"].unsqueeze(0),
        }

        tmp_dir = tempfile.mkdtemp()
        try:
            model = _ControlledValFlowModel(batch["binary_mask"], batch["hv_map"])
            criterion = TaskSpecificLoss(bce_weight=1.0, dice_weight=1.0, flow_weight=1.0)
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
            cfg = {
                "training": {"epochs": 2, "gradient_accumulation_steps": 1},
                "checkpoint": {"resume": False, "best_metric": "composite", "flow_score_weight": 0.5},
            }

            trainer = FlowTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=[batch],
                val_loader=[batch],
                device=torch.device("cpu"),
                config=cfg,
                exp_dir=tmp_dir,
            )
            trainer.fit()

            # Epoch 2 has lower val_dice (~0.92 vs 1.0) but much better flow, so composite selects Epoch 2
            self.assertEqual(trainer.best_epoch, 2)
            best_ckpt = torch.load(Path(tmp_dir) / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(best_ckpt["epoch"], 2)
            self.assertEqual(best_ckpt["best_metric"], "composite")

            with open(Path(tmp_dir) / "history.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            for col in ("score", "val_loss", "val_dice", "val_flow_loss", "val_cos_sim"):
                self.assertIn(col, rows[0])

            r1, r2 = rows[0], rows[1]
            self.assertGreater(float(r1["val_dice"]), float(r2["val_dice"]))
            self.assertGreater(float(r1["val_flow_loss"]), float(r2["val_flow_loss"]))
            self.assertGreater(float(r2["val_cos_sim"]), 0.95)
            self.assertLess(float(r1["val_cos_sim"]), 0.1)
            self.assertGreater(float(r2["score"]), float(r1["score"]))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_flow_trainer_val_loss_mode_and_no_val_loader(self):
        """Verifies val_loss checkpoint mode and graceful behavior without a validation loader."""
        sample = _make_offcenter_disk_sample()
        batch = {
            "image": sample["image"].unsqueeze(0),
            "binary_mask": sample["binary_mask"].unsqueeze(0),
            "hv_map": sample["hv_map"].unsqueeze(0),
            "sdf": sample["sdf"].unsqueeze(0),
            "loss_mask": sample["loss_mask"].unsqueeze(0),
        }

        # 1. val_loss mode with val_loader
        tmp_dir_1 = tempfile.mkdtemp()
        try:
            model = _ControlledValFlowModel(batch["binary_mask"], batch["hv_map"])
            criterion = TaskSpecificLoss(bce_weight=1.0, dice_weight=1.0, flow_weight=1.0)
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
            cfg = {
                "training": {"epochs": 2, "gradient_accumulation_steps": 1},
                "checkpoint": {"resume": False, "best_metric": "val_loss"},
            }
            trainer = FlowTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=[batch],
                val_loader=[batch],
                device=torch.device("cpu"),
                config=cfg,
                exp_dir=tmp_dir_1,
            )
            trainer.fit()
            self.assertEqual(trainer.best_epoch, 2)
        finally:
            shutil.rmtree(tmp_dir_1, ignore_errors=True)

        # 2. No val_loader (e.g. GLaS / MoNuSAC single-task)
        tmp_dir_2 = tempfile.mkdtemp()
        try:
            model = _ControlledValFlowModel(batch["binary_mask"], batch["hv_map"])
            criterion = TaskSpecificLoss(bce_weight=1.0, dice_weight=1.0, flow_weight=1.0)
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
            cfg = {
                "training": {"epochs": 1, "gradient_accumulation_steps": 1},
                "checkpoint": {"resume": False},
            }
            trainer = FlowTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=[batch],
                val_loader=None,
                device=torch.device("cpu"),
                config=cfg,
                exp_dir=tmp_dir_2,
            )
            trainer.fit()
            self.assertEqual(trainer.best_epoch, 1)
            with open(Path(tmp_dir_2) / "history.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertIn("score", rows[0])
            self.assertNotIn("val_flow_loss", rows[0])
        finally:
            shutil.rmtree(tmp_dir_2, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
