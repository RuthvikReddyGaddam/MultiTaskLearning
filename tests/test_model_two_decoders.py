import unittest
import torch
import yaml
from pathlib import Path

from scripts.build_models import build_model
from models.concat_downsample_attention import (
    ModelEdgeMapGeometricTwoDecoders,
    ModelGeometricTwoDecoders,
    ModelEdgeMapTwoDecoders,
    ModelImageOnlyTwoDecoders,
)


class TestTwoDecodersModels(unittest.TestCase):
    def test_trimodal_two_decoders_instantiation_and_forward(self):
        cfg_path = Path("configs/multitask_glas_monusac/image_geometric_edgemap/multitask_glas_monusac_edgemap_geometric_two_decoders_ce_512.yaml")
        with open(cfg_path, "r") as f:
            config = yaml.safe_load(f)

        model = build_model(config)
        self.assertIsInstance(model, ModelEdgeMapGeometricTwoDecoders)

        # Verify only 2 decoders exist
        self.assertTrue(hasattr(model, "gland_decoder"))
        self.assertTrue(hasattr(model, "monusac_decoder"))
        self.assertFalse(hasattr(model, "cell_seg_decoder") and model.cell_seg_decoder is not model.monusac_decoder)

        # Single-task forward pass: GLaS
        x_glas = torch.randn(2, 3, 128, 128)
        out_glas = model(x_glas, task="glas")
        self.assertIn("gland_seg", out_glas)
        self.assertEqual(out_glas["gland_seg"].shape, (2, 1, 128, 128))

        # Single-task forward pass: MoNuSAC
        x_sac = torch.randn(2, 3, 128, 128)
        out_sac = model(x_sac, task="monusac")
        self.assertIn("monusac_seg", out_sac)
        self.assertIn("monusac_class", out_sac)
        self.assertEqual(out_sac["monusac_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out_sac["monusac_class"].shape, (2, 5, 128, 128))

        # Multi-task sliced training forward pass
        x_batch = torch.randn(4, 3, 128, 128)
        task_ids = torch.tensor([0, 0, 2, 2])
        model.train()
        out_batch = model(x_batch, task_ids=task_ids)
        self.assertIn("gland_seg", out_batch)
        self.assertIn("monusac_seg", out_batch)
        self.assertIn("monusac_class", out_batch)
        self.assertEqual(out_batch["gland_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out_batch["monusac_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out_batch["monusac_class"].shape, (2, 5, 128, 128))

    def test_geometric_two_decoders_instantiation_and_forward(self):
        cfg_path = Path("configs/multitask_glas_monusac/image_geometric/multitask_glas_monusac_geometric_two_decoders_ce_512.yaml")
        with open(cfg_path, "r") as f:
            config = yaml.safe_load(f)

        model = build_model(config)
        self.assertIsInstance(model, ModelGeometricTwoDecoders)

        x_batch = torch.randn(4, 3, 128, 128)
        task_ids = torch.tensor([0, 0, 2, 2])
        model.train()
        out = model(x_batch, task_ids=task_ids)
        self.assertEqual(out["gland_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out["monusac_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out["monusac_class"].shape, (2, 5, 128, 128))

    def test_edgemap_two_decoders_instantiation_and_forward(self):
        cfg_path = Path("configs/multitask_glas_monusac/image_edgemap/multitask_glas_monusac_edgemap_two_decoders_ce_512.yaml")
        with open(cfg_path, "r") as f:
            config = yaml.safe_load(f)

        model = build_model(config)
        self.assertIsInstance(model, ModelEdgeMapTwoDecoders)

        x_batch = torch.randn(4, 3, 128, 128)
        task_ids = torch.tensor([0, 0, 2, 2])
        model.train()
        out = model(x_batch, task_ids=task_ids)
        self.assertEqual(out["gland_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out["monusac_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out["monusac_class"].shape, (2, 5, 128, 128))

    def test_image_only_two_decoders_instantiation_and_forward(self):
        cfg_path = Path("configs/multitask_glas_monusac/image_only/multitask_glas_monusac_sde_conv_two_decoders_ce_512.yaml")
        with open(cfg_path, "r") as f:
            config = yaml.safe_load(f)

        model = build_model(config)
        self.assertIsInstance(model, ModelImageOnlyTwoDecoders)

        x_batch = torch.randn(4, 3, 128, 128)
        task_ids = torch.tensor([0, 0, 2, 2])
        model.train()
        out = model(x_batch, task_ids=task_ids)
        self.assertEqual(out["gland_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out["monusac_seg"].shape, (2, 1, 128, 128))
        self.assertEqual(out["monusac_class"].shape, (2, 5, 128, 128))


if __name__ == "__main__":
    unittest.main()
