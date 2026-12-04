import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from create_datasets.utils import save_patch
from datasets.multitask_augment import MultiTaskSpatialAugmentor
from datasets.transforms import get_train_transforms
from losses.BCELoss import BCELoss
from losses.DiceLoss import DiceLoss
from losses.FlowLoss import FlowLoss
from losses.JRegLoss import JRegLoss
from losses.Loss import TaskSpecificLoss
from models.concat_downsample_attention.decoder.fusion_block import FusionBlock, MultimodalAttentionLayer
from models.concat_downsample_attention.decoder.trimodal_decoder import TriModalFusionBlock
from models.encoders.edgemap_encoder import EdgeMapEncoder
from scripts.script_utils import build_optimizer, build_scheduler
from training.trainer_multitask import MultiTaskTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestNaNHardeningPipeline(unittest.TestCase):
    def test_save_patch_rejects_nonfinite_and_clamps_sdf(self):
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            dirs = {
                "images": tmp_dir / "images",
                "binary_masks": tmp_dir / "binary_masks",
                "sdfs": tmp_dir / "sdfs",
                "hv_maps": tmp_dir / "hv_maps",
                "loss_masks": tmp_dir / "loss_masks",
            }
            for d in dirs.values():
                d.mkdir(parents=True, exist_ok=True)

            img = np.zeros((16, 16, 3), dtype=np.uint8)
            mask = np.zeros((16, 16), dtype=np.int32)
            sdf_extreme = np.full((16, 16), 500.0, dtype=np.float32)
            sdf_extreme[0, 0] = -400.0
            hv = np.zeros((2, 16, 16), dtype=np.float32)
            lm = np.ones((16, 16), dtype=np.float32)

            save_patch(dirs, "ok_patch", img, mask, sdf=sdf_extreme, hv_map=hv, loss_mask=lm)
            saved_sdf = np.load(dirs["sdfs"] / "ok_patch.npy")
            self.assertEqual(float(saved_sdf.max()), 100.0)
            self.assertEqual(float(saved_sdf.min()), -100.0)

            bad_sdf = sdf_extreme.copy()
            bad_sdf[1, 1] = np.nan
            with self.assertRaises(ValueError):
                save_patch(dirs, "bad_patch", img, mask, sdf=bad_sdf, hv_map=hv, loss_mask=lm)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_transforms_and_augmentor_clamping_and_mask_contracts(self):
        tf = get_train_transforms(p_hflip=0.0, p_vflip=0.0, p_rot90=0.0, p_affine=0.0, p_elastic=0.0, p_jitter=0.0)
        # Out-of-range float image in [0, 1] dict path must be clamped cleanly and NaN-sanitized
        dirty_img = torch.tensor([[[1.4, -0.3], [float("nan"), 0.5]]], dtype=torch.float32).repeat(3, 1, 1)
        out = tf({"image": dirty_img, "binary_mask": torch.ones((1, 2, 2), dtype=torch.float32)})
        self.assertTrue(torch.isfinite(out["image"]).all())
        self.assertGreaterEqual(float(out["image"].min().item()), 0.0)
        self.assertLessEqual(float(out["image"].max().item()), 1.0)

        # MultiTaskSpatialAugmentor must NOT overwrite mask (loss_mask) with binary_mask,
        # must set class_map=-1 outside loss_mask, and must fall back when warp empties loss_mask
        augmentor = MultiTaskSpatialAugmentor(
            p_hflip=0.0,
            p_vflip=0.0,
            p_rot90=0.0,
            p_affine=1.0,
            p_elastic=0.0,
            color_jitter=False,
            min_valid_pixels=64,
        )
        loss_mask = torch.zeros((1, 64, 64), dtype=torch.float32)
        loss_mask[:, :10, :10] = 1.0  # 100 valid pixels >= 64
        binary_mask = torch.zeros((1, 64, 64), dtype=torch.float32)
        binary_mask[:, 2:8, 2:8] = 1.0
        class_map = torch.ones((64, 64), dtype=torch.long)

        for _ in range(10):
            sample = {
                "image": torch.rand((3, 64, 64), dtype=torch.float32),
                "binary_mask": binary_mask.clone(),
                "loss_mask": loss_mask.clone(),
                "mask": loss_mask.clone(),
                "class_map": class_map.clone(),
            }
            aug = augmentor(sample)
            self.assertTrue(torch.equal(aug["mask"], aug["loss_mask"]))
            self.assertFalse(torch.equal(aug["mask"], aug["binary_mask"]))
            self.assertGreaterEqual(float((aug["loss_mask"] > 0.5).sum().item()), 64.0)
            invalid = aug["loss_mask"].squeeze(0) < 0.5
            self.assertTrue((aug["class_map"][invalid] == -1).all())

    def test_edgemap_encoder_groupnorm_cst_and_fusion_projections(self):
        enc = EdgeMapEncoder(in_channels=3, out_channels=(16, 32, 32, 64))
        bn_layers = [m for m in enc.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
        gn_layers = [m for m in enc.modules() if isinstance(m, nn.GroupNorm)]
        self.assertEqual(len(bn_layers), 0)
        self.assertGreater(len(gn_layers), 0)

        # High-contrast chessboard triggers large raw Sobel squared energy; signed log1p keeps CST bounded
        x = torch.zeros((2, 3, 32, 32), dtype=torch.float32, requires_grad=True)
        x_in = x.clone()
        x_in[:, :, ::2, ::2] = 1.0
        cst = enc.get_edge_map(x_in)
        self.assertTrue(torch.isfinite(cst).all())
        self.assertLess(float(cst.abs().max().item()), 5.0)

        feats = enc(x_in)
        total = sum(v.sum() for v in feats.values())
        self.assertTrue(torch.isfinite(total))
        total.backward()
        for p in enc.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

        # FusionBlock & TriModalFusionBlock must normalize projections and use GELU
        fb = FusionBlock(image_in_channels=32, geometry_in_channels=32, embed_dim=32, pooled_height=8, pooled_width=8)
        tfb = TriModalFusionBlock(
            image_in_channels=32,
            edge_in_channels=32,
            geometry_in_channels=32,
            embed_dim=32,
            pooled_height=8,
            pooled_width=8,
        )
        self.assertTrue(any(isinstance(m, nn.GroupNorm) for m in fb.image_projection.modules()))
        self.assertTrue(any(isinstance(m, nn.GroupNorm) for m in fb.geometry_projection.modules()))
        self.assertTrue(any(isinstance(m, nn.GroupNorm) for m in tfb.image_projection.modules()))
        self.assertTrue(any(isinstance(m, nn.GroupNorm) for m in tfb.edge_projection.modules()))
        self.assertTrue(any(isinstance(m, nn.GroupNorm) for m in tfb.geometry_projection.modules()))
        attn = MultimodalAttentionLayer(embed_dim=32, num_heads=4)
        self.assertTrue(any(isinstance(m, nn.GELU) for m in attn.feed_forward.modules()))

    def test_loss_numerical_stability_edge_cases(self):
        # 1. FlowLoss at exact zero pred_flow must produce finite gradients (no vector_norm 0/0 NaN)
        flow_loss_fn = FlowLoss()
        pred_flow = torch.zeros((2, 2, 16, 16), dtype=torch.float32, requires_grad=True)
        gt_flow = torch.zeros((2, 2, 16, 16), dtype=torch.float32)
        gt_flow[:, 0, 4:12, 4:12] = 0.6
        gt_flow[:, 1, 4:12, 4:12] = 0.8
        loss_f = flow_loss_fn(pred_flow, gt_flow)
        self.assertTrue(torch.isfinite(loss_f))
        loss_f.backward()
        self.assertTrue(torch.isfinite(pred_flow.grad).all())

        # 2. JRegLoss at extreme logits (+/- 50) driving 0.5*(0 - 1) + 0.5 -> 0 must stay finite
        jreg = JRegLoss(num_classes=4)
        logits_j = torch.full((2, 4, 16, 16), -50.0, dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            # Force maximal class confusion across classes
            logits_j_data = logits_j.clone()
            logits_j_data[:, 0] = 50.0
        logits_j = logits_j_data.requires_grad_(True)
        target_j = torch.randint(1, 4, (2, 16, 16), dtype=torch.long)
        loss_j = jreg(logits_j, target_j)
        self.assertTrue(torch.isfinite(loss_j))
        loss_j.backward()
        self.assertTrue(torch.isfinite(logits_j.grad).all())

        # 3. BCELoss, DiceLoss, TaskSpecificLoss on all-zero loss_mask and out-of-range class_map
        bce = BCELoss()
        dice = DiceLoss()
        l_in = torch.randn((2, 1, 8, 8), dtype=torch.float32, requires_grad=True)
        t_in = torch.ones((2, 1, 8, 8), dtype=torch.float32)
        zero_mask = torch.zeros((2, 1, 8, 8), dtype=torch.float32)
        lb = bce(l_in, t_in, mask=zero_mask)
        ld = dice(l_in, t_in, mask=zero_mask)
        self.assertTrue(torch.isfinite(lb) and torch.isfinite(ld))
        (lb + ld).backward()
        self.assertTrue(torch.isfinite(l_in.grad).all())

        ts_loss = TaskSpecificLoss(bce_weight=1.0, dice_weight=1.0, class_ce_weight=1.0, class_dice_weight=1.0)
        seg_l = torch.randn((2, 1, 8, 8), dtype=torch.float32, requires_grad=True)
        cls_l = torch.randn((2, 5, 8, 8), dtype=torch.float32, requires_grad=True)
        oob_cls = torch.full((2, 8, 8), 99, dtype=torch.long)  # out of range [0..4]
        l_ts, _ = ts_loss(seg_l, t_in, mask=zero_mask, pred_class=cls_l, gt_class=oob_cls)
        self.assertTrue(torch.isfinite(l_ts))
        l_ts.backward()
        self.assertTrue(torch.isfinite(cls_l.grad).all())

    def test_optimizer_param_groups_warmup_scheduler_and_multitask_configs(self):
        tfb = TriModalFusionBlock(
            image_in_channels=16,
            edge_in_channels=16,
            geometry_in_channels=16,
            embed_dim=16,
            pooled_height=8,
            pooled_width=8,
        )
        cfg = {
            "training": {"epochs": 20},
            "optimizer": {"name": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4},
            "scheduler": {"name": "CosineAnnealingLR", "T_max": 20, "eta_min": 1e-6, "warmup_epochs": 5},
        }
        opt = build_optimizer(tfb, cfg)
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 1e-4)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)

        # Ensure norms, biases, embeddings, and fusion_scale are in the 0-decay group
        no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
        for p in (
            tfb.fusion_scale,
            tfb.image_position_embedding,
            tfb.edge_modality_embedding,
            tfb.multimodal_attention.norm1.weight,
            tfb.multimodal_attention.norm1.bias,
        ):
            self.assertIn(id(p), no_decay_ids)

        sched = build_scheduler(opt, cfg)
        self.assertIsInstance(sched, torch.optim.lr_scheduler.SequentialLR)
        lrs = []
        for _ in range(8):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        # Ramps up for first 5 steps, reaches peak ~1e-4, then decays
        self.assertLess(lrs[0], lrs[1])
        self.assertAlmostEqual(lrs[5], 1e-4, places=7)
        self.assertLess(lrs[7], lrs[5])

        # Verify all 14 multitask configs use AdamW and warmup_epochs
        multitask_yamls = sorted((PROJECT_ROOT / "configs" / "multitask").glob("*.yaml"))
        self.assertEqual(len(multitask_yamls), 14)
        for yp in multitask_yamls:
            with open(yp) as f:
                ycfg = yaml.safe_load(f)
            self.assertEqual(ycfg["optimizer"]["name"], "AdamW", f"{yp.name} must use AdamW")
            self.assertGreaterEqual(int(ycfg["scheduler"].get("warmup_epochs", 0)), 5, f"{yp.name} missing warmup_epochs")

    def test_multitask_trainer_skips_optimizer_step_on_nan_gradient(self):
        class _NanGradModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 1, kernel_size=1)

            def forward(self, x, task_ids=None):
                return self.conv(x)

        class _InjectNanGradCriterion(nn.Module):
            def forward(self, preds, batch):
                seg = preds["glas_seg"]
                # Forward loss is completely finite, but backward hook injects NaN into gradient
                seg_hooked = seg.clone()
                if seg_hooked.requires_grad:
                    seg_hooked.register_hook(lambda grad: torch.full_like(grad, float("nan")))
                loss = (seg_hooked ** 2).mean()
                return loss, {"total_loss": loss.detach()}

        model = _NanGradModel()
        orig_weight = model.conv.weight.detach().clone()
        criterion = _InjectNanGradCriterion()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

        batch = {
            "image": torch.rand(4, 3, 16, 16),
            "task_id": torch.tensor([0, 0, 1, 2], dtype=torch.long),
            "target_4class": torch.zeros(4, 16, 16, dtype=torch.long),
            "target_3class": torch.zeros(4, 16, 16, dtype=torch.long),
            "binary_mask": torch.zeros(4, 1, 16, 16, dtype=torch.float32),
            "class_map": torch.full((4, 16, 16), -1, dtype=torch.long),
            "loss_mask": torch.ones(4, 1, 16, 16, dtype=torch.float32),
            "is_gland": torch.tensor([True, True, False, False]),
            "is_monuseg": torch.tensor([False, False, True, False]),
            "is_monusac": torch.tensor([False, False, False, True]),
            "patch_names": ["p0", "p1", "p2", "p3"],
        }

        tmp_dir = tempfile.mkdtemp()
        try:
            trainer = MultiTaskTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=[batch],
                device=torch.device("cpu"),
                config={"training": {"epochs": 1, "gradient_accumulation_steps": 1}, "checkpoint": {"resume": False}},
                exp_dir=tmp_dir,
            )
            metrics = trainer.train_one_epoch(1)
            self.assertTrue(torch.isfinite(model.conv.weight).all())
            self.assertTrue(torch.equal(model.conv.weight.detach(), orig_weight))
            self.assertEqual(metrics["loss"], 0.0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
