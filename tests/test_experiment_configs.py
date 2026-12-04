# tests/test_experiment_configs.py
"""
Comprehensive verification tests for the 44-config experiment matrix:
  - 12 sde_conv_decoder single-task configs (binary, 3class_j, 4class_j, flow x glas, monuseg, monusac)
  - 12 concat_downsample_attention single-task configs (binary, 3class_j, 4class_j, flow x glas, monuseg, monusac)
  - 12 concat_downsample_edgemap_geometric single-task configs (binary, 3class_j, 4class_j, flow x glas, monuseg, monusac)
  - 8 multitask configs (concat_downsample_attention & concat_downsample_edgemap_geometric x binary, 3class_j, 4class_j, flow)
  - MoNuSAC single-task rare-class oversampling (ClassBalancedMoNuSACDataset)
  - Multi-task 2:1:1 dataloader with all target schemas
  - Clean imports for all 12 train/test scripts
"""

import copy
import importlib
import io
import contextlib
import sys
import unittest
from pathlib import Path
import yaml
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_models import build_model
from scripts.build_losses import build_loss
from datasets.monusac_sampler import ClassBalancedMoNuSACDataset
from datasets.dataset_binary import BinarySegmentationDataset
from datasets.dataset_multitask import create_multitask_dataloader


ALL_44_CONFIGS = [
    # 1. Image Encoder + SDE Decoder (12)
    "configs/binary/image_only/glas_binary_sde_conv.yaml",
    "configs/binary/image_only/monuseg_binary_sde_conv.yaml",
    "configs/binary/image_only/monusac_binary_sde_conv.yaml",
    "configs/3class_j/image_only/glas_3class_j_sde_conv.yaml",
    "configs/3class_j/image_only/monuseg_3class_j_sde_conv.yaml",
    "configs/3class_j/image_only/monusac_3class_j_sde_conv.yaml",
    "configs/4class_j/image_only/glas_4class_j_sde_conv.yaml",
    "configs/4class_j/image_only/monuseg_4class_j_sde_conv.yaml",
    "configs/4class_j/image_only/monusac_4class_j_sde_conv.yaml",
    "configs/flow/image_only/glas_flow_sde_conv.yaml",
    "configs/flow/image_only/monuseg_flow_sde_conv.yaml",
    "configs/flow/image_only/monusac_flow_sde_conv.yaml",
    # 2. Image + Geometric + Concat Downsample Attention (12)
    "configs/binary/image_geometric/glas_binary.yaml",
    "configs/binary/image_geometric/monuseg_binary.yaml",
    "configs/binary/image_geometric/monusac_binary.yaml",
    "configs/3class_j/image_geometric/glas_3class_j.yaml",
    "configs/3class_j/image_geometric/monuseg_3class_j.yaml",
    "configs/3class_j/image_geometric/monusac_3class_j.yaml",
    "configs/4class_j/image_geometric/glas_4class_j.yaml",
    "configs/4class_j/image_geometric/monuseg_4class_j.yaml",
    "configs/4class_j/image_geometric/monusac_4class_j.yaml",
    "configs/flow/image_geometric/glas_flow.yaml",
    "configs/flow/image_geometric/monuseg_flow.yaml",
    "configs/flow/image_geometric/monusac_flow.yaml",
    # 3. Image + Geometric + EdgeMap + Concat Downsample Attention (12)
    "configs/binary/image_geometric_edgemap/glas_binary_edgemap_geometric.yaml",
    "configs/binary/image_geometric_edgemap/monuseg_binary_edgemap_geometric.yaml",
    "configs/binary/image_geometric_edgemap/monusac_binary_edgemap_geometric.yaml",
    "configs/3class_j/image_geometric_edgemap/glas_3class_j_edgemap_geometric.yaml",
    "configs/3class_j/image_geometric_edgemap/monuseg_3class_j_edgemap_geometric.yaml",
    "configs/3class_j/image_geometric_edgemap/monusac_3class_j_edgemap_geometric.yaml",
    "configs/4class_j/image_geometric_edgemap/glas_4class_j_edgemap_geometric.yaml",
    "configs/4class_j/image_geometric_edgemap/monuseg_4class_j_edgemap_geometric.yaml",
    "configs/4class_j/image_geometric_edgemap/monusac_4class_j_edgemap_geometric.yaml",
    "configs/flow/image_geometric_edgemap/glas_flow_edgemap_geometric.yaml",
    "configs/flow/image_geometric_edgemap/monuseg_flow_edgemap_geometric.yaml",
    "configs/flow/image_geometric_edgemap/monusac_flow_edgemap_geometric.yaml",
    # 4. Multi-Task Concat Downsample Attention (8)
    "configs/multitask/image_geometric/multitask_geometric_binary_512.yaml",
    "configs/multitask/image_geometric/multitask_geometric_3class_j_512.yaml",
    "configs/multitask/image_geometric/multitask_geometric_4class_j_512.yaml",
    "configs/multitask/image_geometric/multitask_geometric_flow_512.yaml",
    "configs/multitask/image_geometric_edgemap/multitask_edgemap_geometric_binary_512.yaml",
    "configs/multitask/image_geometric_edgemap/multitask_edgemap_geometric_3class_j_512.yaml",
    "configs/multitask/image_geometric_edgemap/multitask_edgemap_geometric_4class_j_512.yaml",
    "configs/multitask/image_geometric_edgemap/multitask_edgemap_geometric_flow_512.yaml",
]


def _shrink_model_for_cpu_test(cfg: dict) -> dict:
    """Returns a copy of cfg with lightweight channel widths for fast CPU forward/backward tests."""
    c = copy.deepcopy(cfg)
    m = c["model"]
    for enc_key in ("encoder", "geometric_encoder", "edgemap_encoder"):
        if enc_key in m and isinstance(m[enc_key], dict):
            m[enc_key]["encoder_channels"] = [8, 16, 16, 32]
    if "decoder" in m and isinstance(m["decoder"], dict):
        m["decoder"]["decoder_channels"] = [32, 16, 16, 8]
        m["decoder"]["skip_channels"] = [16, 16, 8]
        if "embed_dim" in m["decoder"]:
            m["decoder"]["embed_dim"] = 16
        if "pooled_sizes" in m["decoder"]:
            m["decoder"]["pooled_sizes"] = [[8, 8], [8, 8], [16, 16], [16, 16]]
    return c


class TestExperimentConfigMatrix(unittest.TestCase):
    def test_all_script_imports(self):
        modules = [
            "scripts.train_binary",
            "scripts.train_3class_j",
            "scripts.train_4class_j",
            "scripts.train_flow",
            "scripts.train_phenotype",
            "scripts.train_multitask",
            "scripts.test_binary",
            "scripts.test_3class_j",
            "scripts.test_4class_j",
            "scripts.test_flow",
            "scripts.test_phenotype",
            "scripts.test_multitask",
        ]
        for mod_name in modules:
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_all_44_configs_build_forward_and_backward_fp32(self):
        H, W = 64, 64
        seen_names = set()

        for rel_path in ALL_44_CONFIGS:
            path = PROJECT_ROOT / rel_path
            self.assertTrue(path.exists(), f"Missing config: {rel_path}")
            with open(path, "r") as f:
                cfg = yaml.safe_load(f)

            exp_name = cfg["experiment"]["name"]
            self.assertNotIn(exp_name, seen_names, f"Duplicate experiment.name: {exp_name}")
            seen_names.add(exp_name)

            small_cfg = _shrink_model_for_cpu_test(cfg)
            with contextlib.redirect_stdout(io.StringIO()):
                model = build_model(small_cfg)
            model.train()
            criterion = build_loss(cfg)

            approach = str(cfg["model"]["approach"]).lower()
            is_multitask = bool(cfg["model"].get("multitask", False))

            if is_multitask:
                B = 4
                x = torch.rand(B, 3, H, W, dtype=torch.float32)
                task_ids = torch.tensor([0, 0, 1, 2], dtype=torch.long)
                outputs = model(x, task_ids=task_ids)
                if isinstance(outputs, tuple):
                    seg_out = outputs[0]
                    if len(outputs) == 3:
                        flow_out, cls_out = outputs[1], outputs[2]
                    elif outputs[1].shape[1] == 2:
                        flow_out, cls_out = outputs[1], None
                    else:
                        flow_out, cls_out = None, outputs[1]
                    preds = {
                        "glas_seg": seg_out,
                        "monuseg_seg": seg_out,
                        "monusac_seg": seg_out,
                        "cell_seg": seg_out,
                    }
                    if flow_out is not None:
                        preds.update({
                            "glas_flow": flow_out,
                            "monuseg_flow": flow_out,
                            "monusac_flow": flow_out,
                            "cell_flow": flow_out,
                        })
                    if cls_out is not None:
                        preds.update({"monusac_class": cls_out, "cell_class": cls_out})
                else:
                    preds = outputs

                batch = {
                    "task_ids": task_ids,
                    "binary_mask": (torch.rand(B, 1, H, W) > 0.5).float(),
                    "target_3class": torch.randint(0, 3, (B, H, W), dtype=torch.long),
                    "target_4class": torch.randint(0, 4, (B, H, W), dtype=torch.long),
                    "hv_map": torch.randn(B, 2, H, W, dtype=torch.float32).clamp(-1, 1),
                    "sdf": torch.randn(B, 1, H, W, dtype=torch.float32),
                    "class_map": torch.randint(0, 5, (B, H, W), dtype=torch.long),
                    "loss_mask": torch.ones(B, 1, H, W, dtype=torch.float32),
                }
                loss, logs = criterion(preds, batch)
            else:
                B = 2
                x = torch.rand(B, 3, H, W, dtype=torch.float32)
                outputs = model(x)
                if isinstance(outputs, tuple):
                    seg_logits = outputs[0]
                    if len(outputs) == 3:
                        pred_flow, pred_class = outputs[1], outputs[2]
                    elif outputs[1].shape[1] == 2:
                        pred_flow, pred_class = outputs[1], None
                    else:
                        pred_flow, pred_class = None, outputs[1]
                else:
                    seg_logits, pred_flow, pred_class = outputs, None, None

                if approach in ("binary", "flow"):
                    target = (torch.rand(B, 1, H, W) > 0.5).float()
                elif approach == "3class_j":
                    target = torch.randint(0, 3, (B, H, W), dtype=torch.long)
                else:
                    target = torch.randint(0, 4, (B, H, W), dtype=torch.long)

                gt_flow = torch.randn(B, 2, H, W).clamp(-1, 1) if pred_flow is not None else None
                gt_class = torch.randint(0, 5, (B, H, W), dtype=torch.long) if pred_class is not None else None
                loss, logs = criterion(
                    seg_logits,
                    target,
                    pred_flow=pred_flow,
                    gt_flow=gt_flow,
                    pred_class=pred_class,
                    gt_class=gt_class,
                )

            self.assertEqual(loss.dtype, torch.float32, f"Expected FP32 loss for {rel_path}")
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss for {rel_path}")
            loss.backward()

    def test_monusac_single_task_rare_class_oversampling(self):
        monusac_dir = PROJECT_ROOT / "data" / "monusac_train_patch_512"
        if not monusac_dir.exists():
            self.skipTest("data/monusac_train_patch_512 not available")

        base_ds = BinarySegmentationDataset(monusac_dir, task="monusac", target_size=512, augment=False)
        balanced = ClassBalancedMoNuSACDataset(base_ds, patches_per_class=160, verbose=False)
        self.assertEqual(len(balanced), 640)
        dist = balanced.get_class_distribution()
        self.assertGreater(dist["pool_sizes"]["Epithelial"], 0)
        self.assertGreater(dist["pool_sizes"]["Lymphocyte"], 0)
        self.assertGreater(dist["pool_sizes"]["Neutrophil"], 0)
        self.assertGreater(dist["pool_sizes"]["Macrophage"], 0)
        self.assertGreaterEqual(dist["active_patch_counts"]["Macrophage"], 160)

        before = list(balanced.active_indices)
        balanced.resample()
        after = list(balanced.active_indices)
        self.assertNotEqual(before, after)

        sample = balanced[0]
        self.assertIn("class_map", sample)
        self.assertEqual(sample["binary_mask"].shape, (1, 512, 512))
        self.assertEqual(sample["class_map"].shape, (512, 512))

    def test_multitask_dataloader_all_approaches(self):
        glas_dir = PROJECT_ROOT / "data" / "glas_train_patch_512"
        monuseg_dir = PROJECT_ROOT / "data" / "monuseg_train_patch_512"
        monusac_dir = PROJECT_ROOT / "data" / "monusac_train_patch_512"
        if not (glas_dir.exists() and monuseg_dir.exists() and monusac_dir.exists()):
            self.skipTest("512 patch datasets not all available")

        for cfg_rel in (
            "configs/multitask/image_geometric/multitask_geometric_binary_512.yaml",
            "configs/multitask/image_geometric/multitask_geometric_3class_j_512.yaml",
            "configs/multitask/image_geometric/multitask_geometric_4class_j_512.yaml",
            "configs/multitask/image_geometric/multitask_geometric_flow_512.yaml",
        ):
            with open(PROJECT_ROOT / cfg_rel, "r") as f:
                cfg = yaml.safe_load(f)
            cfg["dataset"]["num_workers"] = 0
            loader = create_multitask_dataloader(cfg)
            batch = next(iter(loader))
            task_ids = batch["task_ids"]
            self.assertEqual(int((task_ids == 0).sum()), 4)
            self.assertEqual(int((task_ids == 1).sum()), 2)
            self.assertEqual(int((task_ids == 2).sum()), 2)
            self.assertEqual(batch["binary_mask"].shape, (8, 1, 512, 512))
            self.assertEqual(batch["target_3class"].shape, (8, 512, 512))
            self.assertEqual(batch["target_4class"].shape, (8, 512, 512))
            self.assertEqual(batch["hv_map"].shape, (8, 2, 512, 512))
            self.assertEqual(batch["class_map"].shape, (8, 512, 512))


if __name__ == "__main__":
    unittest.main()
