import copy
import unittest
from pathlib import Path
import torch

from losses.Loss import build_loss
from models.encoders.resnet_sde_image_encoder import ResSDENetImageEncoder
from models.transunet_two_decoders import (
    TransUNetSDENetTwoDecoderModel,
    TransUNetTriModalTwoDecoderModel,
    build_transunet_model,
)
from scripts.test_multitask_transunet import load_transunet_for_evaluation
from utils.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRANSUNET_CONFIGS = [
    "configs_transunet/sdenet_transunet/glas_256/3datasets/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive.yaml",
    "configs_transunet/sdenet_transunet/glas_256/3datasets/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive.yaml",
    "configs_transunet/trimodal_transunet/glas_256/3datasets/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive.yaml",
    "configs_transunet/trimodal_transunet/glas_256/3datasets/mt_trimodal_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive.yaml",
]


def _shrink_transunet_cfg(cfg, num_layers=2):
    c = copy.deepcopy(cfg)
    c["model"]["image_encoder"]["encoder_channels"] = [16, 32, 32, 64]
    c["model"]["transunet"]["num_layers"] = num_layers
    c["model"]["transunet"]["embed_dim"] = 64
    c["model"]["transunet"]["num_heads"] = 4
    if "edgemap_encoder" in c["model"]:
        c["model"]["edgemap_encoder"]["encoder_channels"] = [16, 32, 32, 64]
    if "geometric_encoder" in c["model"]:
        c["model"]["geometric_encoder"]["encoder_channels"] = [16, 32, 32, 64]
    for dk in ("gland_decoder", "cell_decoder"):
        c["model"][dk]["decoder_channels"] = [64, 32, 32, 16]
        c["model"][dk]["skip_channels"] = [32, 32, 16]
        c["model"][dk]["embed_dim"] = 32
        c["model"][dk]["pooled_sizes"] = [[4, 4], [4, 4], [8, 8], [8, 8]]
    return c


class TestTransUNetResSDENetModels(unittest.TestCase):
    def test_resnet_sde_image_encoder_1_16_shapes(self):
        enc = ResSDENetImageEncoder(in_channels=3, out_channels=(16, 32, 32, 64), sd_conv_type="gray")
        x = torch.randn(2, 3, 256, 256)
        feats = enc(x)
        self.assertEqual(feats["skip_l3"].shape, (2, 16, 128, 128))
        self.assertEqual(feats["skip_l2"].shape, (2, 32, 64, 64))
        self.assertEqual(feats["skip_l1"].shape, (2, 32, 32, 32))
        self.assertEqual(feats["bottleneck"].shape, (2, 64, 16, 16))

    def test_configurable_num_layers_and_forward_backward_both_models(self):
        batch = {
            "image": torch.randn(4, 3, 256, 256),
            "task_ids": torch.tensor([0, 0, 1, 2], dtype=torch.long),
            "binary_mask": (torch.rand(4, 1, 256, 256) > 0.5).float(),
            "target_4class": torch.randint(0, 4, (4, 256, 256)),
            "target_3class": torch.randint(0, 3, (4, 256, 256)),
            "sdf": torch.randn(4, 1, 256, 256),
            "class_map": torch.cat(
                [torch.full((3, 256, 256), -1, dtype=torch.long), torch.randint(0, 5, (1, 256, 256))],
                dim=0,
            ),
            "hv_map": torch.clamp(torch.randn(4, 2, 256, 256), -1.0, 1.0),
            "loss_mask": torch.ones(4, 1, 256, 256),
        }

        for rel_cfg, expected_cls in (
            (TRANSUNET_CONFIGS[0], TransUNetSDENetTwoDecoderModel),
            (TRANSUNET_CONFIGS[2], TransUNetTriModalTwoDecoderModel),
        ):
            cfg = load_config(str(PROJECT_ROOT / rel_cfg))
            for n_layers in (1, 4):
                scfg = _shrink_transunet_cfg(cfg, num_layers=n_layers)
                model = build_transunet_model(scfg)
                self.assertIsInstance(model, expected_cls)
                self.assertEqual(model.transunet_bottleneck.num_layers, n_layers)

                crit = build_loss(scfg)
                model.train()
                preds = model(batch["image"], task_ids=batch["task_ids"])
                self.assertEqual(preds["gland_seg"].shape, (2, 1, 256, 256))
                self.assertEqual(preds["cell_seg"].shape, (2, 1, 256, 256))
                self.assertEqual(preds["cell_flow"].shape, (2, 2, 256, 256))
                self.assertEqual(preds["cell_class"].shape, (1, 5, 256, 256))

                loss, _ = crit(preds, batch)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grad_sum = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
                self.assertGreater(grad_sum, 0.0)

                # Strict zero-gradient isolation on gland-only step
                model.zero_grad()
                g_out = model(batch["image"][:2], task_ids=batch["task_ids"][:2])
                self.assertEqual(set(g_out.keys()), {"gland_seg"})
                g_out["gland_seg"].sum().backward()
                self.assertTrue(all(p.grad is None for p in model.cell_decoder.parameters()))
                self.assertTrue(all(p.grad is None for p in model.cell_flow_head.parameters()))
                self.assertTrue(all(p.grad is None for p in model.cell_class_head.parameters()))

    def test_all_four_configs_and_checkpoint_reload(self):
        for rel_cfg in TRANSUNET_CONFIGS:
            cfg = load_config(str(PROJECT_ROOT / rel_cfg))
            self.assertEqual(cfg["dataset"]["glas_patch_size"], 256)
            self.assertEqual(cfg["dataset"]["task_ratio"], [2, 1, 1])
            self.assertEqual(cfg["training"]["batch_size"], 16)
            self.assertEqual(cfg["model"]["transunet"]["grid_size"], [16, 16])

        import tempfile
        cfg = _shrink_transunet_cfg(load_config(str(PROJECT_ROOT / TRANSUNET_CONFIGS[0])), num_layers=2)
        m = build_transunet_model(cfg)
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "best.pt"
            torch.save({"model_state_dict": m.state_dict()}, ckpt_p)
            loaded = load_transunet_for_evaluation(cfg, str(ckpt_p), torch.device("cpu"))
            self.assertFalse(loaded.training)


if __name__ == "__main__":
    unittest.main()
