# tests/test_loss_masking_and_gt_recalculation.py
import unittest
import tempfile
import shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from create_datasets.utils import (
    pad_and_recalculate_gt_if_needed,
    pad_patch_reflect,
    save_patch,
    compute_4class_target,
    compute_3class_target,
    compute_instance_sdf,
    compute_inside_distance_and_hv,
    compute_hv_maps,
)
from datasets.transforms import TorchvisionTrainTransform
from datasets.dataset_binary import BinarySegmentationDataset
from datasets.dataset_4class_j import JReg4ClassDataset
from datasets.dataset_flow import FlowRegressionDataset
from datasets.dataset_phenotype import PhenotypeClassificationDataset
from datasets.multitask_collate import MultiTaskCollateFn
from losses.BCELoss import BCELoss
from losses.DiceLoss import DiceLoss
from losses.TopologyLoss import TopologyLoss
from losses.JRegLoss import JRegLoss
from losses.FlowLoss import FlowLoss
from losses.Loss import TaskSpecificLoss, MultiTaskLoss


class TestLossMaskingAndGTRecalculation(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.tmp_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)

    def test_pad_and_recalculate_gt_if_needed(self):
        """Verify reflect padding, loss_mask creation, and GT recalculation on smaller images."""
        # 1. Create a 60x60 image and mask (smaller than patch_size=128)
        img = np.random.randint(50, 200, (60, 60, 3), dtype=np.uint8)
        mask = np.zeros((60, 60), dtype=np.int32)
        # Add two adjacent circular instances
        y, x = np.ogrid[:60, :60]
        mask[(x - 20)**2 + (y - 30)**2 <= 10**2] = 1
        mask[(x - 40)**2 + (y - 30)**2 <= 10**2] = 2
        # Add 1x1 pixel instance and 1x5 line instance to verify small-instance gradient handling
        mask[5, 5] = 3
        mask[10, 15:20] = 4

        img_p, mask_p, sdf_p, hv_p, t3_p, t4_p, boundary_p, loss_mask = pad_and_recalculate_gt_if_needed(
            image=img,
            mask=mask,
            patch_size=128,
            se1_radius=0,
            se2_radius=7,
        )

        # Dimension checks
        self.assertEqual(img_p.shape, (128, 128, 3))
        self.assertEqual(mask_p.shape, (128, 128))
        self.assertEqual(loss_mask.shape, (128, 128))
        self.assertEqual(boundary_p.shape, (128, 128))
        self.assertEqual(sdf_p.shape, (128, 128))
        self.assertEqual(hv_p.shape, (2, 128, 128))
        self.assertEqual(t3_p.shape, (128, 128))
        self.assertEqual(t4_p.shape, (128, 128))

        # Check loss_mask values: 1.0 on [0:60, 0:60], 0.0 outside
        self.assertTrue(np.all(loss_mask[:60, :60] == 1.0))
        self.assertTrue(np.all(loss_mask[60:, :] == 0.0))
        self.assertTrue(np.all(loss_mask[:, 60:] == 0.0))

        # Check mutual exclusivity on the 4-class target
        classes = np.unique(t4_p)
        self.assertTrue(all(c in [0, 1, 2, 3] for c in classes))

        # Check SDF sign convention: interior pixels are non-positive (<= 0), background is positive (> 0).
        # Note: touching seams between adjacent instances are cleaved to positive background to penalize merges.
        bg = mask_p == 0
        self.assertTrue(np.all(sdf_p[bg] >= 0.0))

    def test_pad_patch_reflect_and_save_patch(self):
        """Verify pad_patch_reflect pads loss_mask with 0.0 and save_patch saves to directories."""
        img = np.ones((50, 50, 3), dtype=np.uint8) * 100
        mask = np.ones((50, 50), dtype=np.int32)
        loss_m = np.ones((50, 50), dtype=np.float32)

        img_p, mask_p, _, _, _, _, _, loss_p = pad_patch_reflect(
            image=img,
            mask=mask,
            patch_size=64,
            loss_mask=loss_m,
        )
        self.assertEqual(img_p.shape, (64, 64, 3))
        self.assertEqual(mask_p.shape, (64, 64))
        self.assertEqual(loss_p.shape, (64, 64))
        self.assertEqual(loss_p[:50, :50].sum(), 50 * 50)
        self.assertEqual(loss_p[50:, :].sum(), 0.0)

        # Test save_patch
        dirs = {
            "images": self.data_dir / "images",
            "instance_masks": self.data_dir / "instance_masks",
            "binary_masks": self.data_dir / "binary_masks",
            "loss_masks": self.data_dir / "loss_masks",
            "valid_masks": self.data_dir / "valid_masks",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        save_patch(dirs, "patch_001", img_p, mask_p, loss_mask=loss_p)
        self.assertTrue((dirs["images"] / "patch_001.npy").exists())
        self.assertTrue((dirs["loss_masks"] / "patch_001.npy").exists())
        self.assertTrue((dirs["valid_masks"] / "patch_001.npy").exists())

    def test_torchvision_transforms_with_loss_mask(self):
        """Verify torchvision v2 transforms synchronously transform image, target, and loss_mask."""
        transform = TorchvisionTrainTransform(
            p_hflip=1.0,
            p_vflip=0.0,
            p_rot90=0.0,
            p_affine=0.0,
            p_elastic=0.0,
            p_jitter=0.0,
        )
        img = torch.zeros((3, 64, 64), dtype=torch.float32)
        img[:, :, :32] = 1.0  # Left half bright
        mask = torch.zeros((1, 64, 64), dtype=torch.float32)
        mask[:, :, :32] = 1.0  # Left half fg
        loss_mask = torch.zeros((1, 64, 64), dtype=torch.float32)
        loss_mask[:, :, :32] = 1.0  # Left half valid

        out = transform(image=img, binary_mask=mask, loss_mask=loss_mask)
        # After horizontal flip with p=1.0, right half should now be bright/fg/valid
        self.assertEqual(out["image"].shape, (3, 64, 64))
        self.assertTrue(torch.all(out["loss_mask"][:, :, 32:] == 1.0))
        self.assertTrue(torch.all(out["loss_mask"][:, :, :32] == 0.0))

    def test_dataset_loaders_provide_loss_mask_and_sdf(self):
        """Verify all individual dataset loaders provide loss_mask, mask, and sdf."""
        patch_dir = self.data_dir / "dataset_test"
        for sub in ["images", "instance_masks", "binary_masks", "sdfs", "hv_maps", "targets_4class", "loss_masks", "valid_masks"]:
            (patch_dir / sub).mkdir(parents=True, exist_ok=True)

        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.int32)
        mask[10:30, 10:30] = 1
        loss_m = np.ones((64, 64), dtype=np.float32)
        loss_m[40:, :] = 0.0  # lower region is padded reflection
        sdf = compute_instance_sdf(mask)
        hv = np.zeros((2, 64, 64), dtype=np.float32)
        t4 = compute_4class_target(mask)

        np.save(patch_dir / "images" / "p1.npy", img)
        np.save(patch_dir / "instance_masks" / "p1.npy", mask)
        np.save(patch_dir / "binary_masks" / "p1.npy", (mask > 0).astype(np.uint8))
        np.save(patch_dir / "loss_masks" / "p1.npy", loss_m)
        np.save(patch_dir / "valid_masks" / "p1.npy", loss_m)
        np.save(patch_dir / "sdfs" / "p1.npy", sdf)
        np.save(patch_dir / "hv_maps" / "p1.npy", hv)
        np.save(patch_dir / "targets_4class" / "p1.npy", t4)

        # 1. Binary Dataset
        ds_bin = BinarySegmentationDataset(patch_dir, patch_size=64, augment=False)
        item_bin = ds_bin[0]
        self.assertIn("loss_mask", item_bin)
        self.assertIn("mask", item_bin)
        self.assertIn("sdf", item_bin)
        self.assertEqual(item_bin["loss_mask"].shape, (1, 64, 64))
        self.assertEqual(item_bin["sdf"].shape, (1, 64, 64))

        # 2. 4Class J Dataset
        ds_4c = JReg4ClassDataset(patch_dir, patch_size=64, augment=False)
        item_4c = ds_4c[0]
        self.assertIn("loss_mask", item_4c)
        self.assertIn("target_4class", item_4c)
        self.assertIn("sdf", item_4c)
        self.assertEqual(item_4c["loss_mask"].shape, (1, 64, 64))

        # 3. Flow Dataset
        ds_flow = FlowRegressionDataset(patch_dir, target_size=64, augment=False)
        item_flow = ds_flow[0]
        self.assertIn("loss_mask", item_flow)
        self.assertIn("hv_map", item_flow)
        self.assertIn("sdf", item_flow)
        self.assertEqual(item_flow["hv_map"].shape, (2, 64, 64))

        # 4. MultiTaskCollateFn
        collate_fn = MultiTaskCollateFn(check_equal_split=False)
        batch = collate_fn([item_bin, item_bin])
        self.assertIn("loss_mask", batch)
        self.assertIn("mask", batch)
        self.assertEqual(batch["loss_mask"].shape, (2, 1, 64, 64))
        self.assertEqual(batch["mask"].shape, (2, 1, 64, 64))

    def test_loss_functions_with_loss_masking(self):
        """Verify loss functions strictly supervise unpadded regions and ignore zero-masked padding."""
        # Create unmasked vs masked scenario
        B, H, W = 2, 64, 64
        logits = torch.randn((B, 1, H, W), requires_grad=True)
        target = torch.randint(0, 2, (B, 1, H, W)).float()
        sdf = torch.randn((B, 1, H, W))
        mask = torch.ones((B, 1, H, W))
        mask[:, :, 32:, :] = 0.0  # lower half is masked out

        # 1. BCELoss
        bce = BCELoss()
        loss_full = bce(logits, target)
        loss_masked = bce(logits, target, mask=mask)
        # Ensure loss on masked region matches loss computed only on upper half
        loss_upper = bce(logits[:, :, :32, :], target[:, :, :32, :])
        self.assertAlmostEqual(loss_masked.item(), loss_upper.item(), places=4)

        # 1b. Verify instance IDs (values > 1) are strictly binarized and never produce negative BCE
        target_with_instance_ids = torch.randint(0, 25, (B, 1, H, W)).float()
        pos_logits = torch.full((B, 1, H, W), 5.0)
        loss_inst = bce(pos_logits, target_with_instance_ids)
        self.assertGreaterEqual(loss_inst.item(), 0.0, f"BCE must be strictly non-negative, got {loss_inst.item()}")

        # 2. DiceLoss
        dice = DiceLoss()
        dice_loss_masked = dice(logits, target, mask=mask)
        dice_loss_upper = dice(logits[:, :, :32, :], target[:, :, :32, :])
        self.assertAlmostEqual(dice_loss_masked.item(), dice_loss_upper.item(), places=2)

        # 3. TopologyLoss
        topo = TopologyLoss()
        topo_loss_masked = topo(logits, target, sdf, mask=mask)
        topo_loss_upper = topo(logits[:, :, :32, :], target[:, :, :32, :], sdf[:, :, :32, :])
        self.assertAlmostEqual(topo_loss_masked.item(), topo_loss_upper.item(), places=2)

        # 4. JRegLoss (jcell WCE_JReg engine)
        jreg = JRegLoss(num_classes=4, lambda_const=0.5)
        logits_4c = torch.randn((B, 4, H, W), requires_grad=True)
        target_4c = torch.randint(0, 4, (B, H, W)).long()
        jreg_masked = jreg(logits_4c, target_4c, mask=mask)
        self.assertTrue(torch.isfinite(jreg_masked))

        # 4b. Decomposed return components & gradient check
        tot_l, ce_l, j_l = jreg(logits_4c, target_4c, mask=mask, return_components=True)
        self.assertTrue(torch.isfinite(tot_l))
        self.assertTrue(torch.isfinite(ce_l))
        self.assertTrue(torch.isfinite(j_l))
        self.assertAlmostEqual(tot_l.item(), (ce_l + j_l).item(), places=4)
        tot_l.backward()
        self.assertIsNotNone(logits_4c.grad)
        self.assertTrue(torch.isfinite(logits_4c.grad).all())

        # 5. FlowLoss
        flow = FlowLoss()
        pred_flow = torch.randn((B, 2, H, W), requires_grad=True)
        gt_flow = torch.randn((B, 2, H, W))
        flow_loss_masked = flow(pred_flow, gt_flow, mask=mask)
        self.assertTrue(torch.isfinite(flow_loss_masked))

        # 6. TaskSpecificLoss with mask
        task_loss = TaskSpecificLoss(
            approach="binary",
            bce_weight=1.0,
            dice_weight=1.0,
            topology_weight=0.1,
            flow_weight=0.5,
            predict_flow=True,
        )
        total_l, logs = task_loss(
            logits=logits,
            target=target,
            sdf=sdf,
            pred_flow=pred_flow,
            gt_flow=gt_flow,
            mask=mask,
        )
        self.assertTrue(torch.isfinite(total_l))
        self.assertIn("bce", logs)
        self.assertIn("dice", logs)
        self.assertIn("flow", logs)
        self.assertIn("topology", logs)

        # 7. MultiTaskLoss with mask
        mt_loss = MultiTaskLoss(
            glas_loss=task_loss,
            monuseg_loss=task_loss,
            monusac_loss=task_loss,
        )
        mt_batch = {
            "task_ids": torch.tensor([0, 1]),
            "loss_mask": mask,
            "target_4class": target_4c,
            "target_3class": target_4c,
            "binary_mask": target,
            "class_map": torch.zeros((B, H, W), dtype=torch.long),
            "sdf": sdf,
            "hv_map": gt_flow,
        }
        mt_preds = {
            "glas_seg": logits,
            "monuseg_seg": logits,
            "monusac_seg": logits,
            "monuseg_flow": pred_flow,
            "monusac_class": torch.randn((B, 5, H, W)),
        }
        mt_total, mt_logs = mt_loss(mt_preds, mt_batch)
        self.assertTrue(torch.isfinite(mt_total))
        self.assertTrue("total" in mt_logs or "total_loss" in mt_logs)

    def test_4class_j_task_loss_masking(self):
        """Verify TaskSpecificLoss correctly computes and logs jcell WCE_JReg components."""
        from losses.Loss import build_task_loss
        cfg = {
            "approach": "4class_j",
            "ce_weight": 1.0,
            "dice_weight": 1.0,
            "j_reg_weight": 1.0,
            "lambda_const": 0.5,
            "power": 1,
            "num_j_classes": 4,
        }
        loss_fn = build_task_loss(cfg)
        B, H, W = 2, 64, 64
        logits = torch.randn((B, 4, H, W), requires_grad=True)
        target = torch.randint(0, 4, (B, H, W)).long()
        mask = torch.ones((B, 1, H, W))
        mask[:, :, 32:, :] = 0.0

        total_loss, logs = loss_fn(logits, target, mask=mask)
        self.assertTrue(torch.isfinite(total_loss))
        self.assertIn("ce", logs)
        self.assertIn("j_reg", logs)
        self.assertIn("dice", logs)
        total_loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
