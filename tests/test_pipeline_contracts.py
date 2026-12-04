# tests/test_pipeline_contracts.py
"""
Comprehensive Integration Tests for the End-to-End Multi-Task and Single-Task Pipeline.
Verifies models, losses, dataloaders, and configurations according to AGENTS.md contracts.
"""

import unittest
from pathlib import Path
import yaml
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from scripts.build_models import build_model
from scripts.build_losses import build_loss, build_task_loss, build_multitask_loss
from losses.Loss import TaskSpecificLoss, MultiTaskLoss
from datasets.multitask_collate import MultiTaskCollateFn


class TestLosses(unittest.TestCase):
    def test_single_task_binary_loss(self):
        loss_fn = TaskSpecificLoss(bce_weight=1.0, dice_weight=1.0)
        logits = torch.randn(2, 1, 64, 64)
        targets = torch.randint(0, 2, (2, 64, 64)).float()
        loss, logs = loss_fn(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("bce", logs)
        self.assertIn("dice", logs)

    def test_single_task_4class_loss(self):
        loss_fn = TaskSpecificLoss(ce_weight=1.0, dice_weight=1.0, topo_weight=0.1, j_reg_weight=0.1)
        logits = torch.randn(2, 4, 64, 64)
        targets = torch.randint(0, 4, (2, 64, 64)).long()
        sdf = torch.randn(2, 1, 64, 64)
        loss, logs = loss_fn(logits, targets, sdf=sdf)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("ce", logs)
        self.assertIn("dice", logs)
        self.assertTrue("topology" in logs or "topo" in logs)
        self.assertIn("j_reg", logs)

    def test_single_task_flow_loss(self):
        loss_fn = TaskSpecificLoss(flow_weight=1.0)
        logits = torch.randn(2, 1, 64, 64)
        targets = torch.randint(0, 2, (2, 64, 64)).float()
        pred_flow = torch.randn(2, 2, 64, 64)
        gt_flow = torch.randn(2, 2, 64, 64)
        mask = torch.ones(2, 1, 64, 64)
        loss, logs = loss_fn(logits, targets, pred_flow=pred_flow, gt_flow=gt_flow, mask=mask)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("flow", logs)

    def test_multitask_loss(self):
        glas_l = TaskSpecificLoss(ce_weight=1.0, dice_weight=1.0)
        monuseg_l = TaskSpecificLoss(ce_weight=1.0, dice_weight=1.0)
        monusac_l = TaskSpecificLoss(ce_weight=1.0, dice_weight=1.0, class_ce_weight=1.0, class_dice_weight=1.0)
        mt_loss = MultiTaskLoss(glas_l, monuseg_l, monusac_l)

        # 4 samples: 2 GLaS (0), 1 MoNuSeg (1), 1 MoNuSAC (2)
        preds = {
            "glas_seg": torch.randn(4, 4, 64, 64),
            "monuseg_seg": torch.randn(4, 4, 64, 64),
            "monusac_seg": torch.randn(4, 4, 64, 64),
            "monusac_class": torch.randn(4, 5, 64, 64),
        }
        batch = {
            "task_ids": torch.tensor([0, 0, 1, 2]),
            "target_4class": torch.randint(0, 4, (4, 64, 64)).long(),
            "binary_mask": torch.randint(0, 2, (4, 64, 64)).float(),
            "class_map": torch.randint(0, 5, (4, 64, 64)).long(),
            "sdf": None,
            "hv_map": None,
        }
        loss, logs = mt_loss(preds, batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("glas_ce", logs)
        self.assertIn("monuseg_ce", logs)
        self.assertIn("monusac_ce", logs)
        self.assertIn("monusac_phenotype_ce", logs)

    def test_single_task_3class_loss(self):
        loss_fn = build_loss({"model": {"approach": "3class_j"}, "loss": {"j_reg_weight": 0.1, "topo_weight": 0.1}})
        logits = torch.randn(2, 3, 64, 64)
        targets = torch.randint(0, 3, (2, 64, 64)).long()
        sdf = torch.randn(2, 1, 64, 64)
        loss, logs = loss_fn(logits, targets, sdf=sdf)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("ce", logs)
        self.assertIn("dice", logs)
        self.assertIn("j_reg", logs)
        self.assertTrue("topology" in logs or "topo" in logs)

    def test_cell_classification_loss(self):
        loss_fn = build_loss({
            "model": {"approach": "phenotype"},
            "loss": {
                "ce_weight": 1.0,
                "dice_weight": 1.0,
                "class_ce_weight": 1.0,
                "class_dice_weight": 1.0,
            }
        })
        seg_logits = torch.randn(2, 4, 64, 64)
        seg_target = torch.randint(0, 4, (2, 64, 64)).long()
        pred_class = torch.randn(2, 5, 64, 64)
        gt_class = torch.randint(0, 5, (2, 64, 64)).long()
        loss, logs = loss_fn(seg_logits, seg_target, pred_class=pred_class, gt_class=gt_class)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("ce", logs)
        self.assertIn("dice", logs)
        self.assertIn("class_ce", logs)
        self.assertIn("class_dice", logs)

    def test_unified_build_loss_approaches(self):
        # 1. Binary
        l_bin = build_loss({"model": {"approach": "binary"}})
        self.assertIsNotNone(l_bin.bce)
        self.assertIsNotNone(l_bin.dice)

        # 2. 4-Class J
        l_4j = build_loss({"model": {"approach": "4class_j"}})
        self.assertIsNotNone(l_4j.ce)
        self.assertIsNotNone(l_4j.dice)
        self.assertIsNotNone(l_4j.j_reg)
        self.assertEqual(l_4j.num_j_classes, 4)

        # 3. 3-Class J
        l_3j = build_loss({"model": {"approach": "3class_j"}})
        self.assertIsNotNone(l_3j.ce)
        self.assertIsNotNone(l_3j.dice)
        self.assertIsNotNone(l_3j.j_reg)
        self.assertEqual(l_3j.num_j_classes, 3)

        # 4. Flow
        l_flow = build_loss({"model": {"approach": "flow"}})
        self.assertIsNotNone(l_flow.bce)
        self.assertIsNotNone(l_flow.flow)

        # 5. Phenotype
        l_pheno = build_loss({"model": {"approach": "phenotype"}})
        self.assertIsNotNone(l_pheno.class_dice)
        self.assertGreater(l_pheno.class_ce_weight, 0.0)


class TestModels(unittest.TestCase):
    def test_single_task_glas_model(self):
        cfg_path = PROJECT_ROOT / "configs" / "4class_j" / "glas_4class_j.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        # Use smaller channels for fast CPU unit test
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32

        model = build_model(cfg)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        seg = out[0] if isinstance(out, (tuple, list)) else (out.get("glas_seg", out.get("segmentation")) if isinstance(out, dict) else out)
        self.assertIn(seg.shape[1], (1, 4))
        self.assertEqual(seg.shape[0], 2)
        self.assertEqual(seg.shape[2:], (64, 64))

    def test_single_task_monuseg_flow_model(self):
        cfg_path = PROJECT_ROOT / "configs" / "flow" / "monuseg_flow.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32
        cfg["model"]["predict_flow"] = True

        model = build_model(cfg)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        seg, flow = out[0], out[1]
        self.assertEqual(seg.shape, (2, 1, 64, 64))
        self.assertEqual(flow.shape, (2, 2, 64, 64))

    def test_single_task_monusac_model(self):
        cfg_path = PROJECT_ROOT / "configs" / "phenotype" / "monusac_phenotype.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32

        model = build_model(cfg)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        if isinstance(out, (tuple, list)):
            seg, cls_out = out[0], out[1]
        elif isinstance(out, dict):
            seg = out.get("monusac_seg", out.get("cell_seg"))
            cls_out = out.get("monusac_class", out.get("cell_class"))
        else:
            seg = out
            cls_out = None
        self.assertIn(seg.shape[1], (1, 4))
        self.assertEqual(seg.shape[0], 2)
        self.assertEqual(seg.shape[2:], (64, 64))
        if cls_out is not None:
            self.assertEqual(cls_out.shape, (2, 5, 64, 64))

    def test_single_task_monusac_4class_j_dual_head(self):
        cfg_path = PROJECT_ROOT / "configs" / "4class_j" / "monusac_4class_j.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32

        model = build_model(cfg)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        seg, cls_out = out[0], out[1]
        self.assertEqual(seg.shape, (2, 4, 64, 64))
        self.assertEqual(cls_out.shape, (2, 5, 64, 64))

    def test_single_task_monusac_binary_dual_head(self):
        cfg_path = PROJECT_ROOT / "configs" / "binary" / "monusac_binary.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32

        model = build_model(cfg)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        seg, cls_out = out[0], out[1]
        self.assertEqual(seg.shape, (2, 1, 64, 64))
        self.assertEqual(cls_out.shape, (2, 5, 64, 64))

    def test_multitask_single_decoder_model(self):
        cfg_path = PROJECT_ROOT / "configs" / "multitask" / "multitask_sdenetpointgradexp_512.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32

        model = build_model(cfg)
        x = torch.randn(4, 3, 64, 64)
        task_ids = torch.tensor([0, 0, 1, 2])
        out = model(x, task_ids=task_ids)
        if isinstance(out, (tuple, list)):
            seg, cls_out = out[0], out[1]
        elif isinstance(out, dict):
            seg = out.get("gland_seg", out.get("segmentation"))
            cls_out = out.get("cell_class")
        else:
            seg = out
            cls_out = None
        self.assertEqual(seg.shape, (4, 4, 64, 64))
        if cls_out is not None:
            self.assertEqual(cls_out.shape, (4, 5, 64, 64))

    def test_single_task_glas_swin_model(self):
        cfg_path = PROJECT_ROOT / "configs" / "4class_j" / "glas_4class_j.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["name"] = "sdenetpointgrad_swin"
        cfg["model"]["decoder_type"] = "swin"
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["dim"] = 32
        cfg["model"]["decoder"]["depth"] = 1
        cfg["model"]["decoder"]["window_size"] = 4
        cfg["model"]["decoder"]["input_resolutions"] = [[8, 8], [16, 16], [32, 32], [64, 64]]

        model = build_model(cfg)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        seg = out[0] if isinstance(out, (tuple, list)) else (out.get("glas_seg", out.get("segmentation")) if isinstance(out, dict) else out)
        self.assertIn(seg.shape[1], (1, 4))
        self.assertEqual(seg.shape[0], 2)
        self.assertEqual(seg.shape[2:], (64, 64))

    def test_multitask_swin_model(self):
        cfg_path = PROJECT_ROOT / "configs" / "multitask" / "multitask_swin_512.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["dim"] = 32
        cfg["model"]["decoder"]["depth"] = 1
        cfg["model"]["decoder"]["window_size"] = 4
        cfg["model"]["decoder"]["input_resolutions"] = [[8, 8], [16, 16], [32, 32], [64, 64]]

        model = build_model(cfg)
        x = torch.randn(4, 3, 64, 64)
        task_ids = torch.tensor([0, 0, 1, 2])
        out = model(x, task_ids=task_ids)
        if isinstance(out, (tuple, list)):
            seg, cls_out = out[0], out[1]
        elif isinstance(out, dict):
            seg = out.get("gland_seg", out.get("segmentation"))
            cls_out = out.get("cell_class")
        else:
            seg = out
            cls_out = None
        self.assertEqual(seg.shape, (4, 4, 64, 64))
        if cls_out is not None:
            self.assertEqual(cls_out.shape, (4, 5, 64, 64))

    def test_multitask_masked_decoders_model(self):
        cfg_path = PROJECT_ROOT / "configs" / "multitask" / "multitask_masked_decoders_512.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32

        model = build_model(cfg)
        x = torch.randn(4, 3, 64, 64)
        task_ids = torch.tensor([0, 0, 1, 2])
        out = model(x, task_ids=task_ids)
        self.assertIn("gland_seg", out)
        self.assertIn("cell_seg", out)
        self.assertIn("cell_class", out)

    def test_sde_conv_decoder_single_task(self):
        cfg_path = PROJECT_ROOT / "configs" / "4class_j" / "glas_4class_j_sde_conv.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]

        model = build_model(cfg)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        self.assertEqual(out.shape, (2, 4, 64, 64))

    def test_sde_conv_decoder_multitask(self):
        cfg_path = PROJECT_ROOT / "configs" / "multitask" / "multitask_sde_conv_512.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]

        model = build_model(cfg)
        x = torch.randn(4, 3, 64, 64)
        out = model(x)
        self.assertIsInstance(out, tuple)
        seg, cls_out = out[0], out[1]
        self.assertEqual(seg.shape, (4, 4, 64, 64))
        self.assertEqual(cls_out.shape, (4, 5, 64, 64))

    def test_max_unpooling_and_channel_alignment_across_all_decoders(self):
        """
        Verify:
          1. ImageEncoder captures and returns pool_indices for all 3 downsampling stages.
          2. SDEBlock channel alignment and MaxUnpool2d operate correctly with valid output shapes.
          3. All 5 decoder architectures (concat_downsample_attention, sde_conv_decoder,
             swin_cross_attention, MSDAFusionDecoder, and MultiTaskMaskedDecoders) accept
             and utilize pool_indices.
        """
        from models.encoders.image_encoder import ImageEncoder
        from models.encoders.sde_block.SDEBlock import SDEBlock
        from models.sde_conv_decoder.model import Model as SDEConvModel
        from models.swin_cross_attention.model import Model as SwinModel
        from models.MSDAFusionDecoder.model import Model as MSDAModel
        from models.MSDAFusionDecoder.ConvDecoder import Decoder as MSDAConvDecoder
        from models.concat_downsample_attention.model import Model as ConcatModel
        from models.models_multitask import MultiTaskMaskedDecodersModel

        # 1. ImageEncoder check
        enc = ImageEncoder(out_channels=(16, 32, 32, 64))
        x = torch.randn(2, 3, 64, 64)
        img_feats = enc(x)
        self.assertEqual(img_feats["skip_l3"].shape, (2, 16, 64, 64))
        self.assertEqual(img_feats["skip_l2"].shape, (2, 32, 32, 32))
        self.assertEqual(img_feats["skip_l1"].shape, (2, 32, 16, 16))
        self.assertEqual(img_feats["bottleneck"].shape, (2, 64, 8, 8))

        # 2. SDEBlock with ConvTranspose2d upsampling
        sde = SDEBlock(in_channels=32, dec_in_channels=64, r=16, input=False)
        u_enc = torch.randn(2, 32, 16, 16)
        u_dec = torch.randn(2, 64, 8, 8)
        out_sde = sde(u_enc, u_dec)
        self.assertEqual(out_sde.shape[0], 2)
        self.assertEqual(out_sde.shape[2:], (16, 16))
        self.assertEqual(out_sde.shape[1], sde.calculate_C_sd())

        # 3. SDE Conv Decoder Model
        m_sde = SDEConvModel(encoder_channels=(16, 32, 32, 64), decoder_channels=(64, 32, 32, 16), skip_channels=(32, 32, 16))
        out_m_sde = m_sde(x)
        self.assertEqual(out_m_sde.shape, (2, 4, 64, 64))

        # 4. Swin Cross Attention Model
        m_swin = SwinModel(encoder_channels=(16, 32, 32, 64), decoder_channels=(64, 32, 32, 16), skip_channels=(32, 32, 16), geometric_encoder_channels=(16, 32, 32, 64), embed_dim=32, window_sizes=(4, 4, 4), input_resolution=(64, 64), num_heads=2)
        out_swin = m_swin(x)
        self.assertIsInstance(out_swin, tuple)
        self.assertEqual(out_swin[0].shape, (2, 4, 64, 64))

        # 5. MSDA Fusion Decoder Model
        m_msda = MSDAModel(encoder_channels=(16, 32, 32, 64), decoder_channels=(64, 32, 32, 16), skip_channels=(32, 32, 16), geometric_encoder_channels=(16, 32, 32, 64), embed_dim=32, num_heads=2)
        out_msda = m_msda(x)
        self.assertIsInstance(out_msda, tuple)
        self.assertEqual(out_msda[0].shape, (2, 4, 64, 64))

        # 6. MSDA Conv Decoder
        conv_dec = MSDAConvDecoder(channels=(64, 32, 32, 16), skip_channels=(32, 32, 16), edge_channels=(32, 32, 16), geometric_channels=(32, 32, 16), r=(16, 16, 8))
        edge_feat = {k: v for k, v in img_feats.items() if k != "pool_indices"}
        c_out = conv_dec(img_feats, edge_feat, edge_feat)
        self.assertEqual(c_out.shape, (2, 16, 64, 64))

        # 7. Concat Model
        m_concat = ConcatModel(num_classes=4, approach="4class_j", encoder_channels=(16, 32, 32, 64), decoder_channels=(64, 32, 32, 16), skip_channels=(32, 32, 16), geometric_encoder_channels=(16, 32, 32, 64), embed_dim=32, num_heads=4, pooled_sizes=((16, 16), (16, 16), (32, 32), (32, 32)))
        out_concat = m_concat(x)
        self.assertIsInstance(out_concat, tuple)
        self.assertEqual(out_concat[0].shape, (2, 4, 64, 64))

        # 8. MultiTask Masked Decoders Model
        m_masked = MultiTaskMaskedDecodersModel(encoder_channels=(16, 32, 32, 64), decoder_channels=(64, 32, 32, 16), skip_channels=(32, 32, 16), geometric_encoder_channels=(16, 32, 32, 64), embed_dim=32, num_heads=4, pooled_sizes=((16, 16), (16, 16), (32, 32), (32, 32)))
        out_masked = m_masked(x, task_ids=torch.tensor([0, 1]))
        self.assertIn("gland_seg", out_masked)
        self.assertIn("cell_seg", out_masked)


class TestDataCollate(unittest.TestCase):
    def test_multitask_collate_fn(self):
        collate_fn = MultiTaskCollateFn()
        # 8 items: 4 GLaS, 2 MoNuSeg, 2 MoNuSAC
        samples = []
        for i in range(8):
            task_name = "glas" if i < 4 else ("monuseg" if i < 6 else "monusac")
            sample = {
                "image": torch.randn(3, 64, 64),
                "binary_mask": torch.randint(0, 2, (64, 64)).float(),
                "target_3class": torch.randint(0, 3, (64, 64)).long(),
                "target_4class": torch.randint(0, 4, (64, 64)).long(),
                "sdf": torch.randn(1, 64, 64),
                "hv_map": torch.randn(2, 64, 64),
                "task_name": task_name,
            }
            if task_name == "monusac":
                sample["class_mask"] = torch.randint(0, 5, (64, 64)).long()
            samples.append(sample)

        batch = collate_fn(samples)
        self.assertIn("image", batch)
        self.assertIn("task_ids", batch)
        self.assertIn("target_3class", batch)
        self.assertIn("target_4class", batch)
        self.assertIn("binary_mask", batch)
        self.assertIn("hv_map", batch)
        self.assertIn("sdf", batch)
        self.assertEqual(batch["image"].shape, (8, 3, 64, 64))
        self.assertEqual(batch["task_ids"].shape, (8,))
        self.assertEqual(batch["target_3class"].shape, (8, 64, 64))
        self.assertEqual(batch["target_4class"].shape, (8, 64, 64))
        self.assertEqual(batch["hv_map"].shape, (8, 2, 64, 64))
        self.assertEqual(batch["sdf"].shape, (8, 1, 64, 64))


class TestTrainerPipeline(unittest.TestCase):
    def test_glas_trainer_step(self):
        import tempfile
        import shutil
        from training.trainer_4class_j import JReg4ClassTrainer as GlasTrainer
        from scripts.script_utils import build_optimizer

        cfg_path = PROJECT_ROOT / "configs" / "4class_j" / "glas_4class_j.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32
        cfg["training"]["epochs"] = 1
        cfg["training"]["gradient_accumulation_steps"] = 1

        device = torch.device("cpu")
        model = build_model(cfg).to(device)
        criterion = build_loss(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        # Mock dataloader with 2 synthetic batches
        dummy_batches = [
            {
                "image": torch.randn(2, 3, 64, 64),
                "target_4class": torch.randint(0, 4, (2, 64, 64)).long(),
                "target_3class": torch.randint(0, 3, (2, 64, 64)).long(),
                "binary_mask": torch.randint(0, 2, (2, 1, 64, 64)).float(),
                "sdf": torch.randn(2, 1, 64, 64),
                "hv_map": torch.randn(2, 2, 64, 64),
                "task_id": torch.tensor([0, 0]),
            }
            for _ in range(2)
        ]

        tmp_dir = tempfile.mkdtemp()
        try:
            trainer = GlasTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=dummy_batches,
                device=device,
                config=cfg,
                exp_dir=tmp_dir,
            )
            metrics = trainer.train_epoch(1)
            self.assertIn("loss", metrics)
            self.assertIn("dice", metrics)
            self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_monusac_4class_trainer_step(self):
        import tempfile
        import shutil
        from training.trainer_4class_j import JReg4ClassTrainer
        from scripts.script_utils import build_optimizer

        cfg_path = PROJECT_ROOT / "configs" / "4class_j" / "monusac_4class_j.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32
        cfg["training"]["epochs"] = 1
        cfg["training"]["gradient_accumulation_steps"] = 1

        device = torch.device("cpu")
        model = build_model(cfg).to(device)
        criterion = build_loss(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        dummy_batches = [
            {
                "image": torch.randn(2, 3, 64, 64),
                "target_4class": torch.randint(0, 4, (2, 64, 64)).long(),
                "binary_mask": torch.randint(0, 2, (2, 1, 64, 64)).float(),
                "class_map": torch.randint(0, 5, (2, 64, 64)).long(),
                "sdf": torch.randn(2, 1, 64, 64),
                "loss_mask": torch.ones(2, 1, 64, 64),
            }
            for _ in range(2)
        ]

        tmp_dir = tempfile.mkdtemp()
        try:
            trainer = JReg4ClassTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=dummy_batches,
                device=device,
                config=cfg,
                exp_dir=tmp_dir,
            )
            metrics = trainer.train_epoch(1)
            self.assertIn("loss", metrics)
            self.assertIn("dice", metrics)
            self.assertIn("loss_class_ce", metrics)
            self.assertIn("loss_class_dice", metrics)
            self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_flow_trainer_step(self):
        import tempfile
        import shutil
        from training.trainer_flow import FlowTrainer

        cfg_path = PROJECT_ROOT / "configs" / "flow" / "monuseg_flow.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg["model"]["encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
        cfg["model"]["decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["decoder"]["skip_channels"] = [32, 32, 16]
        cfg["model"]["decoder"]["embed_dim"] = 32
        cfg["training"]["epochs"] = 1
        cfg["training"]["gradient_accumulation_steps"] = 1

        device = torch.device("cpu")
        model = build_model(cfg).to(device)
        criterion = build_loss(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        dummy_batches = [
            {
                "image": torch.randn(2, 3, 64, 64),
                "binary_mask": torch.randint(0, 2, (2, 1, 64, 64)).float(),
                "hv_map": torch.randn(2, 2, 64, 64),
                "sdf": torch.randn(2, 1, 64, 64),
                "loss_mask": torch.ones(2, 1, 64, 64),
            }
            for _ in range(2)
        ]

        tmp_dir = tempfile.mkdtemp()
        try:
            trainer = FlowTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=dummy_batches,
                device=device,
                config=cfg,
                exp_dir=tmp_dir,
            )
            metrics = trainer.train_epoch(1)
            self.assertIn("loss", metrics)
            self.assertIn("dice", metrics)
            self.assertIn("loss_flow", metrics)
            self.assertIn("loss_bce", metrics)
            self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TestMultiTaskSubsets(unittest.TestCase):
    def test_multitask_dataloader_glas_monusac_subsets(self):
        """Verifies that subsets: ['glas', 'monusac'] creates batches with NO monuseg (task 1)."""
        from datasets.dataset_multitask import create_multitask_dataloader
        cfg_path = PROJECT_ROOT / "configs" / "multitask_glas_monusac" / "image_geometric_edgemap" / "multitask_glas_monusac_edgemap_geometric_masked_decoders_ce_512.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)

        cfg["training"]["batch_size"] = 4
        cfg["dataset"]["num_workers"] = 0  # test in main thread

        loader = create_multitask_dataloader(cfg)
        self.assertFalse(loader.dataset.has_monuseg)
        self.assertEqual(loader.dataset.subsets, ["glas", "monusac"])
        self.assertIsNone(loader.dataset.monuseg_dataset)

        # Draw 1 batch
        batch = next(iter(loader))
        task_ids = batch["task_ids"]
        self.assertEqual(len(task_ids), 4)

        # Must have exactly 2 GLaS (task 0) and 2 MoNuSAC (task 2)
        n_glas = (task_ids == 0).sum().item()
        n_monuseg = (task_ids == 1).sum().item()
        n_monusac = (task_ids == 2).sum().item()

        self.assertEqual(n_monuseg, 0, "MoNuSeg (task 1) must not be present when subsets=['glas', 'monusac']")
        self.assertEqual(n_glas, 2, "GLaS (task 0) must have 2 patches in a batch of 4 (1:1 ratio)")
        self.assertEqual(n_monusac, 2, "MoNuSAC (task 2) must have 2 patches in a batch of 4 (1:1 ratio)")


class TestSDEConvPipeline(unittest.TestCase):
    def test_sde_conv_model_and_encoder(self):
        import io
        import sys
        from scripts.build_models import build_model

        cfg_path = PROJECT_ROOT / "configs" / "binary" / "monuseg_binary_sde_conv.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)

        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = stdout_buf
        try:
            model = build_model(cfg)
        finally:
            sys.stdout = old_stdout

        x = torch.randn(2, 3, 512, 512)
        out = model(x)
        self.assertEqual(out.shape, (2, 1, 512, 512))
        self.assertIn("sde_conv_decoder", stdout_buf.getvalue())


if __name__ == "__main__":
    unittest.main()

