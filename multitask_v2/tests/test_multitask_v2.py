import copy
import os
import unittest
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from datasets.dataset_multitask import create_multitask_dataloader, create_multitask_val_dataloader
from datasets.multitask_collate import MultiTaskCollateFn
from datasets.multitask_sampler import EqualTaskBatchSampler
from datasets.transforms import TorchvisionTrainTransform
from losses.DiceLoss import DiceLoss
from losses.Loss import build_loss
from metrics.pq import panoptic_quality_components, compute_pq_from_components, exclude_ambiguous_instances
from models.concat_downsample_attention import ThreeEncoderTwoDecoderModel, TwoEncoderTwoDecoderModel
from scripts.build_models import build_model
from utils.config import load_config
from utils.test_dataset_utils import discover_test_dataset, load_test_sample
from utils.test_utils import pad_image, extract_model_outputs, compute_binary_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent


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
            if dec_key == "decoder":
                c["model"][dec_key]["gland_pooled_sizes"] = [[4, 4], [4, 4], [8, 8], [8, 8]]
                c["model"][dec_key]["cell_pooled_sizes"] = [[4, 4], [4, 4], [8, 8], [8, 8]]
            else:
                c["model"][dec_key]["pooled_sizes"] = [[4, 4], [4, 4], [8, 8], [8, 8]]
    return c


class TestMultiTaskV2Fixes(unittest.TestCase):
    def test_monusac_test_discovery_all_101_svs(self):
        samples = discover_test_dataset("monusac", data_dir=PROJECT_ROOT / "data" / "MoNuSAC Testing Data and Annotations")
        self.assertEqual(len(samples), 101)
        self.assertTrue(all(Path(s["image_path"]).suffix.lower() == ".svs" for s in samples))

        img, _, meta = load_test_sample(samples[0])
        self.assertEqual(img.ndim, 3)
        self.assertEqual(img.shape[2], 3)
        self.assertEqual(img.dtype, np.uint8)
        self.assertIn("ambiguous_mask", meta)
        self.assertEqual(meta["ambiguous_mask"].shape, img.shape[:2])
        self.assertEqual(meta["ambiguous_mask"].dtype, bool)

    def test_aggregated_pq_and_ambiguous_exclusion(self):
        tp, fp, fn, siou = panoptic_quality_components(np.zeros((16, 16), dtype=np.int32), np.zeros((16, 16), dtype=np.int32))
        self.assertEqual((tp, fp, fn, siou), (0, 0, 0, 0.0))
        self.assertEqual(compute_pq_from_components(tp, fp, fn, siou), 0.0)

        pred = np.zeros((20, 20), dtype=np.int32)
        pred[2:6, 2:6] = 1
        pred[10:16, 10:16] = 2
        amb = np.zeros((20, 20), dtype=bool)
        amb[10:16, 10:16] = True
        cleaned = exclude_ambiguous_instances(pred, amb)
        self.assertIn(1, np.unique(cleaned))
        self.assertNotIn(2, np.unique(cleaned))

    def test_monusac_patient_level_challenge_pq(self):
        """Verifies official MoNuSAC 2020 per-patient Class_PQ calculation (skipping absent pairs, penalizing FPs)."""
        from utils.test_utils import compute_patient_level_pq

        acc = {
            # Patient A: Epi perfect (PQ=1.0), Lym half (TP=1,FN=1,siou=0.8 -> 0.8/1.5), Neu absent (skipped), Mac FP-only (PQ=0.0)
            "TCGA-A": {
                "Epithelial": [2, 0, 0, 2.0],
                "Lymphocyte": [1, 0, 1, 0.8],
                "Neutrophil": [0, 0, 0, 0.0],
                "Macrophage": [0, 2, 0, 0.0],
            },
            # Patient B: Epi half (TP=1,FP=1,siou=0.6 -> 0.6/1.5=0.4), Lym absent (skipped), Neu perfect (1.0), Mac perfect (1.0)
            "TCGA-B": {
                "Epithelial": [1, 1, 0, 0.6],
                "Lymphocyte": [0, 0, 0, 0.0],
                "Neutrophil": [3, 0, 0, 3.0],
                "Macrophage": [1, 0, 0, 1.0],
            },
        }
        res = compute_patient_level_pq(acc)
        self.assertEqual(res["num_patients"], 2)
        self.assertEqual(res["per_class_n_patients"], {"Epithelial": 2, "Lymphocyte": 1, "Neutrophil": 1, "Macrophage": 2})
        self.assertAlmostEqual(res["per_class_pq"]["Epithelial"], (1.0 + 0.4) / 2.0, places=6)
        self.assertAlmostEqual(res["per_class_pq"]["Lymphocyte"], 0.8 / 1.5, places=6)
        self.assertAlmostEqual(res["per_class_pq"]["Neutrophil"], 1.0, places=6)
        self.assertAlmostEqual(res["per_class_pq"]["Macrophage"], (0.0 + 1.0) / 2.0, places=6)
        expected_mean = np.mean([0.7, 0.8 / 1.5, 1.0, 0.5])
        self.assertAlmostEqual(res["mean_class_pq"], expected_mean, places=6)

    def test_extract_model_outputs_3tuple_flow_order(self):
        seg = torch.zeros(2, 1, 16, 16)
        flow = torch.ones(2, 2, 16, 16)
        cls_ = torch.full((2, 5, 16, 16), 2.0)
        s, c, f = extract_model_outputs((seg, flow, cls_), return_flow=True)
        self.assertEqual(s.shape[1], 1)
        self.assertEqual(f.shape[1], 2)
        self.assertEqual(c.shape[1], 5)

    def test_reflect_padding_default(self):
        img = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        padded, orig, pshape = pad_image(img, patch_size=4)
        self.assertEqual(orig, (2, 2))
        self.assertEqual(pshape, (4, 4))
        self.assertLess(int(padded.max()), 255)

    def test_batch_dice_ignores_absent_classes(self):
        logits = torch.zeros(2, 5, 16, 16)
        logits[:, 1] = 10.0
        targets = torch.ones(2, 16, 16, dtype=torch.long)
        loss_fn = DiceLoss(include_background=False, batch_dice=True, ignore_empty_classes=True)
        loss = loss_fn(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(loss.item(), 0.01)

    def test_flow_vector_preserving_augmentation(self):
        tf = TorchvisionTrainTransform(p_hflip=1.0, p_vflip=0.0, p_rot90=0.0, p_affine=0.0, p_jitter=0.0)
        sample = {
            "image": torch.zeros(3, 8, 8),
            "binary_mask": torch.ones(1, 8, 8),
            "flow": torch.stack([torch.full((8, 8), 0.6), torch.full((8, 8), 0.8)], dim=0),
        }
        out = tf(sample)
        self.assertTrue(torch.allclose(out["flow"][0], torch.full((8, 8), 0.6), atol=1e-5))
        self.assertTrue(torch.allclose(out["flow"][1], torch.full((8, 8), -0.8), atol=1e-5))

        # Verify stronger RGB ColorJitter + Gaussian noise keep images finite in [0, 1] and leave masks untouched
        tf_rgb = TorchvisionTrainTransform(
            p_hflip=0.0, p_vflip=0.0, p_rot90=0.0, p_affine=0.0, p_elastic=0.0, p_jitter=1.0, p_noise=1.0
        )
        rgb_in = torch.full((3, 16, 16), 0.5)
        mask_in = torch.ones(1, 16, 16)
        out_rgb = tf_rgb({"image": rgb_in.clone(), "binary_mask": mask_in.clone(), "flow": torch.zeros(2, 16, 16)})
        self.assertTrue(torch.isfinite(out_rgb["image"]).all())
        self.assertGreaterEqual(float(out_rgb["image"].min()), 0.0)
        self.assertLessEqual(float(out_rgb["image"].max()), 1.0)
        self.assertTrue(torch.equal(out_rgb["binary_mask"], mask_in))

    def test_mixed_resolution_1ch_glas_and_gradient_isolation(self):
        cfg = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/multitask_3enc_two_decoders.yaml")))
        model = build_model(cfg)
        criterion = build_loss(cfg)
        self.assertIsInstance(model, ThreeEncoderTwoDecoderModel)
        model.train()

        collate = MultiTaskCollateFn()
        items = [
            {"image": torch.rand(3, 64, 64), "binary_mask": torch.ones(1, 64, 64), "sdf": torch.ones(1, 64, 64) * 0.2, "task_id": 0, "task_name": "glas"},
            {"image": torch.rand(3, 64, 64), "binary_mask": torch.ones(1, 64, 64), "sdf": torch.ones(1, 64, 64) * 0.2, "task_id": 0, "task_name": "glas"},
            {"image": torch.rand(3, 32, 32), "binary_mask": torch.ones(1, 32, 32), "hv_map": torch.ones(2, 32, 32) * 0.5, "task_id": 1, "task_name": "monuseg"},
            {"image": torch.rand(3, 32, 32), "binary_mask": torch.ones(1, 32, 32), "hv_map": torch.ones(2, 32, 32) * 0.5, "class_map": torch.ones(32, 32, dtype=torch.long), "task_id": 2, "task_name": "monusac"},
        ]
        batch = collate(items)
        self.assertTrue(batch["mixed_resolution"])
        self.assertEqual(batch["gland"]["image"].shape, (2, 3, 64, 64))
        self.assertEqual(batch["cell"]["image"].shape, (2, 3, 32, 32))

        # 1. Gland forward/backward -> 1-channel output, zero grad on cell decoder & heads
        model.zero_grad()
        out_g = model(batch["gland"]["image"], task_ids=batch["gland"]["task_ids"])
        self.assertEqual(set(out_g.keys()), {"gland_seg"})
        self.assertEqual(out_g["gland_seg"].shape, (2, 1, 64, 64))
        loss_g, _ = criterion(out_g, batch["gland"])
        loss_g.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.gland_decoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.cell_decoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.cell_flow_head.parameters()))
        self.assertTrue(all(p.grad is None for p in model.cell_class_head.parameters()))

        # 2. Cell forward/backward -> Tanh-bounded flow in [-1, 1], zero grad on gland decoder
        model.zero_grad()
        out_c = model(batch["cell"]["image"], task_ids=batch["cell"]["task_ids"])
        self.assertEqual(set(out_c.keys()), {"cell_seg", "cell_flow", "cell_class"})
        self.assertEqual(out_c["cell_seg"].shape, (2, 1, 32, 32))
        self.assertEqual(out_c["cell_flow"].shape, (2, 2, 32, 32))
        self.assertEqual(out_c["cell_class"].shape, (1, 5, 32, 32))
        self.assertLessEqual(float(out_c["cell_flow"].abs().max()), 1.0 + 1e-6)
        loss_c, _ = criterion(out_c, batch["cell"])
        loss_c.backward()
        self.assertTrue(all(p.grad is None for p in model.gland_decoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cell_flow_head.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cell_class_head.parameters()))

    def test_two_configs_and_encoder_auto_selection(self):
        from scripts.script_utils import build_optimizer

        # Verify every YAML in configs/ uses sd_conv_type: gray and independent gland/cell pooled_sizes
        for any_cfg in sorted((PROJECT_ROOT / "configs").rglob("*.yaml")):
            loaded = load_config(str(any_cfg))
            self.assertEqual(
                loaded.get("model", {}).get("image_encoder", {}).get("sd_conv_type"),
                "gray",
                f"Expected image_encoder.sd_conv_type == 'gray' in {any_cfg}",
            )
            glas_ps = int(loaded.get("dataset", {}).get("glas_patch_size", 512))
            expected_gland_pooled = (
                [[16, 16], [16, 16], [32, 32], [32, 32]]
                if glas_ps == 256
                else [[32, 32], [32, 32], [64, 64], [64, 64]]
            )
            self.assertEqual(
                loaded.get("model", {}).get("gland_decoder", {}).get("pooled_sizes"),
                expected_gland_pooled,
                f"Expected gland_decoder.pooled_sizes == {expected_gland_pooled} for glas_patch_size={glas_ps} in {any_cfg}",
            )
            self.assertEqual(
                loaded.get("model", {}).get("cell_decoder", {}).get("pooled_sizes"),
                [[16, 16], [16, 16], [32, 32], [32, 32]],
                f"Expected cell_decoder.pooled_sizes == [[16, 16], [16, 16], [32, 32], [32, 32]] in {any_cfg}",
            )
            self.assertEqual(
                loaded.get("model", {}).get("heads", {}).get("classification", {}).get("num_classes"),
                5,
                f"Expected heads.classification.num_classes == 5 in {any_cfg}",
            )
            self.assertIs(
                loaded.get("loss", {}).get("monusac", {}).get("class_dice_include_background"),
                False,
                f"Expected loss.monusac.class_dice_include_background == False in {any_cfg}",
            )
            self.assertEqual(
                loaded.get("training", {}).get("epochs"),
                300,
                f"Expected training.epochs == 300 in {any_cfg}",
            )
            self.assertTrue(
                str(loaded.get("experiment", {}).get("log_dir", "")).endswith("logs/multitask"),
                f"Expected experiment.log_dir ending with 'logs/multitask' in {any_cfg}",
            )
            t_cfg = loaded.get("test", {})
            self.assertEqual(
                t_cfg.get("datasets"),
                ["glas", "monuseg", "monusac", "tnbc"],
                f"Expected full test.datasets in {any_cfg}",
            )
            for req_key in ("glas_data_dir", "monuseg_data_dir", "monusac_data_dir", "tnbc_data_dir", "save_dir", "checkpoint_path"):
                self.assertIn(req_key, t_cfg, f"Missing test.{req_key} in {any_cfg}")

        static_lr_cfgs = sorted((PROJECT_ROOT / "configs/static_lr").rglob("*.yaml"))
        self.assertEqual(len(static_lr_cfgs), 288, f"Expected 288 static_lr configs, found {len(static_lr_cfgs)}")

        cfg_files = sorted(
            list((PROJECT_ROOT / "configs").glob("multitask_*_two_decoders.yaml"))
            + list((PROJECT_ROOT / "configs/3datasets").rglob("*.yaml"))
            + list((PROJECT_ROOT / "configs/2datasets_glas_monusac").rglob("*.yaml"))
            + static_lr_cfgs
        )
        self.assertGreaterEqual(len(cfg_files), 338, f"Expected >= 338 configs (50 base + 288 static_lr), found {len(cfg_files)}")

        # Verify pre-created slurm_logs directory and single-node 1-GPU invariants across all .slurm scripts
        self.assertTrue((PROJECT_ROOT / "slurm_logs").is_dir(), f"Missing SLURM log directory: {PROJECT_ROOT / 'slurm_logs'}")
        all_slurm_files = sorted((PROJECT_ROOT / "jobs").rglob("*.slurm"))
        self.assertGreaterEqual(len(all_slurm_files), 338, f"Expected >= 338 SLURM scripts, found {len(all_slurm_files)}")
        for slurm_path in all_slurm_files:
            slurm_text = slurm_path.read_text()
            self.assertIn("#SBATCH --nodes=1", slurm_text, f"Expected --nodes=1 in {slurm_path}")
            self.assertIn("#SBATCH --ntasks=1", slurm_text, f"Expected --ntasks=1 in {slurm_path}")
            self.assertIn("#SBATCH --gres=gpu:V100:1", slurm_text, f"Expected --gres=gpu:V100:1 in {slurm_path}")
            self.assertNotIn("--gres=gpu:V100:2", slurm_text, f"Unexpected 2-GPU gres in {slurm_path}")
            self.assertNotIn("--nodes=2", slurm_text, f"Unexpected 2-node directive in {slurm_path}")
            self.assertNotIn("torchrun", slurm_text, f"Unexpected torchrun in single-GPU job {slurm_path}")
            self.assertNotIn("srun", slurm_text, f"Unexpected srun in single-node job {slurm_path}")
            self.assertIn('export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"', slurm_text, f"Missing safe PYTHONPATH export in {slurm_path}")
            expected_train_cmd = (
                'python -u scripts/train_multitask_256.py --config "$CONFIG"'
                if "glas_256" in slurm_path.parts
                else 'python -u scripts/train_multitask.py --config "$CONFIG"'
            )
            self.assertIn(expected_train_cmd, slurm_text, f"Missing single-GPU train command ({expected_train_cmd}) in {slurm_path}")

        # Verify every YAML config has a 1-to-1 matching .slurm job and builds model + loss + optimizer cleanly
        for cfg_path in cfg_files:
            rel_yaml = cfg_path.relative_to(PROJECT_ROOT / "configs")
            rel_slurm = rel_yaml.with_suffix(".slurm")
            slurm_path = PROJECT_ROOT / "jobs" / rel_slurm
            self.assertTrue(slurm_path.exists(), f"Missing matching SLURM script for {cfg_path}: expected {slurm_path}")
            slurm_text = slurm_path.read_text()
            self.assertIn(f'CONFIG="$PROJECT_DIR/configs/{rel_yaml.as_posix()}"', slurm_text, f"Corrupted CONFIG path in {slurm_path}")
            self.assertIn('cd "$PROJECT_DIR"', slurm_text, f"Corrupted cd line in {slurm_path}")
            self.assertIn('scripts/test_multitask.py', slurm_text, f"Missing post-training test call in {slurm_path}")

            raw_cfg = load_config(str(cfg_path))
            self.assertEqual(
                raw_cfg.get("model", {}).get("image_encoder", {}).get("sd_conv_type"),
                "gray",
                f"Expected image_encoder.sd_conv_type == 'gray' in {cfg_path}",
            )
            self.assertEqual(
                raw_cfg.get("model", {}).get("image_encoder", {}).get("bottleneck_kernel"),
                3,
                f"Expected image_encoder.bottleneck_kernel == 3 in {cfg_path}",
            )
            self.assertEqual(
                raw_cfg.get("model", {}).get("gland_decoder", {}).get("sde_block"),
                ["Full", "Full", "Full"],
                f"Expected gland_decoder.sde_block == ['Full', 'Full', 'Full'] in {cfg_path}",
            )
            self.assertEqual(
                raw_cfg.get("model", {}).get("cell_decoder", {}).get("sde_block"),
                ["Full", "Full", "Full"],
                f"Expected cell_decoder.sde_block == ['Full', 'Full', 'Full'] in {cfg_path}",
            )
            self.assertEqual(
                raw_cfg.get("training", {}).get("optimizer"),
                "adam",
                f"Expected training.optimizer == 'adam' in {cfg_path}",
            )
            self.assertEqual(
                raw_cfg.get("dataset", {}).get("patches_per_class"),
                120,
                f"Expected dataset.patches_per_class == 120 in {cfg_path}",
            )
            if "2datasets_glas_monusac" in rel_yaml.parts:
                self.assertEqual(raw_cfg["dataset"]["subsets"], ["glas", "monusac"], f"Expected 2-dataset subsets in {cfg_path}")
                self.assertNotIn("monuseg_dir", raw_cfg["dataset"], f"Unexpected monuseg_dir in 2-dataset config {cfg_path}")
                self.assertEqual(raw_cfg["dataset"].get("task_ratio"), [1, 1], f"Expected 1:1 ratio in {cfg_path}")
                self.assertEqual(raw_cfg["training"]["batch_size"], 8, f"Expected batch_size=8 in {cfg_path}")
            elif "3datasets" in rel_yaml.parts:
                self.assertEqual(raw_cfg["dataset"]["subsets"], ["glas", "monuseg", "monusac"], f"Expected 3-dataset subsets in {cfg_path}")
                self.assertEqual(raw_cfg["dataset"].get("task_ratio"), [1, 2, 2], f"Expected 1:2:2 ratio in {cfg_path}")
                self.assertEqual(raw_cfg["training"]["batch_size"], 10, f"Expected batch_size=10 in {cfg_path}")

            shrunk = _shrink_cfg(raw_cfg)
            m = build_model(shrunk)
            loss_fn = build_loss(shrunk)
            opt = build_optimizer(m, shrunk)
            self.assertIsNotNone(loss_fn)
            self.assertIs(type(opt), torch.optim.Adam, f"Expected torch.optim.Adam for {cfg_path}")
            self.assertAlmostEqual(opt.param_groups[0]["lr"], float(raw_cfg["training"]["lr"]), places=8)
            if cfg_path.stem.endswith("_static_lr"):
                from scripts.script_utils import build_scheduler
                self.assertAlmostEqual(float(raw_cfg["training"]["lr"]), 1.0e-4, places=8)
                self.assertEqual(float(raw_cfg["training"]["weight_decay"]), 0.0)
                self.assertEqual(raw_cfg["training"]["scheduler"], "none")
                self.assertIsNone(build_scheduler(opt, raw_cfg))
            if float(raw_cfg["loss"].get("glas", {}).get("j_reg_weight", 0.0)) > 0.0:
                self.assertGreater(float(raw_cfg["loss"]["glas"].get("dice_weight", 0.0)), 0.0, f"Missing dice_weight on J-Reg GLaS config: {cfg_path}")
                self.assertIsNotNone(loss_fn.glas_loss.dice)
            if float(raw_cfg["loss"].get("monuseg", {}).get("j_reg_weight", 0.0)) > 0.0:
                self.assertGreater(float(raw_cfg["loss"]["monuseg"].get("dice_weight", 0.0)), 0.0, f"Missing dice_weight on J-Reg MoNuSeg config: {cfg_path}")
                self.assertIsNotNone(loss_fn.monuseg_loss.dice)
            if float(raw_cfg["loss"].get("monusac", {}).get("j_reg_weight", 0.0)) > 0.0:
                self.assertGreater(float(raw_cfg["loss"]["monusac"].get("dice_weight", 0.0)), 0.0, f"Missing dice_weight on J-Reg MoNuSAC config: {cfg_path}")
                self.assertIsNotNone(loss_fn.monusac_loss.dice)
            if float(raw_cfg["loss"].get("monusac", {}).get("class_j_weight", 0.0)) > 0.0:
                self.assertGreater(float(raw_cfg["loss"]["monusac"].get("class_dice_weight", 0.0)), 0.0, f"Missing class_dice_weight on J-Reg MoNuSAC config: {cfg_path}")
                self.assertIsNotNone(loss_fn.monusac_loss.class_dice)
            if "with_topo" in rel_yaml.parts or "_topo_" in cfg_path.stem:
                self.assertGreater(float(raw_cfg["loss"]["glas"].get("topology_weight", 0.0)), 0.0, f"Expected topology_weight > 0 in {cfg_path}")
                self.assertIsNotNone(loss_fn.glas_loss.topo)
            else:
                self.assertEqual(float(raw_cfg["loss"]["glas"].get("topology_weight", 0.0)), 0.0, f"Expected topology_weight == 0 in non-topo config {cfg_path}")
                self.assertIsNone(loss_fn.glas_loss.topo)

        # 1. 3-encoder config -> ThreeEncoderTwoDecoderModel
        cfg3 = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/multitask_3enc_two_decoders.yaml")))
        m3 = build_model(cfg3)
        self.assertIsInstance(m3, ThreeEncoderTwoDecoderModel)
        self.assertEqual(m3.num_encoders, 3)
        self.assertEqual(m3.num_gland_classes, 1)

        # 2. 2-encoder config (geometric_encoder) -> TwoEncoderTwoDecoderModel(aux_encoder_type='geometric')
        cfg2 = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/multitask_2enc_two_decoders.yaml")))
        m2_geom = build_model(cfg2)
        self.assertIsInstance(m2_geom, TwoEncoderTwoDecoderModel)
        self.assertEqual(m2_geom.aux_encoder_type, "geometric")
        self.assertFalse(hasattr(m2_geom, "geometric_encoder"))  # discrete clash-free naming

        # 3. 2-encoder edgemap variant -> TwoEncoderTwoDecoderModel(aux_encoder_type='edgemap')
        cfg2_edge = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/3datasets/no_topo/2enc_edge/mt_2enc_edge_glas_j4_cell_flow_cls_jreg.yaml")))
        m2_edge = build_model(cfg2_edge)
        self.assertIsInstance(m2_edge, TwoEncoderTwoDecoderModel)
        self.assertEqual(m2_edge.aux_encoder_type, "edgemap")
        self.assertEqual(m2_edge.num_gland_classes, 4)
        out = m2_edge(torch.rand(1, 3, 32, 32), task="monusac")
        self.assertEqual(set(out.keys()), {"cell_seg", "cell_flow", "cell_class"})
        loss_j4_jreg = build_loss(cfg2_edge)
        batch_m = {
            "task_ids": torch.tensor([2], dtype=torch.long),
            "binary_mask": torch.ones(1, 1, 32, 32),
            "hv_map": torch.zeros(1, 2, 32, 32),
            "class_map": torch.randint(0, 5, (1, 32, 32)),
        }
        total_m, logs_m = loss_j4_jreg(out, batch_m)
        self.assertTrue(torch.isfinite(total_m))
        for k in ("monusac_class_ce", "monusac_class_j_reg", "monusac_class_dice"):
            self.assertIn(k, logs_m, f"Expected {k} in logs when both J-Reg and Dice are enabled")
        out_g = m2_edge(torch.rand(1, 3, 32, 32), task="glas")
        batch_g = {
            "task_ids": torch.tensor([0], dtype=torch.long),
            "target_4class": torch.randint(0, 4, (1, 32, 32)),
        }
        total_g, logs_g = loss_j4_jreg(out_g, batch_g)
        self.assertTrue(torch.isfinite(total_g))
        for k in ("glas_ce", "glas_j_reg", "glas_dice"):
            self.assertIn(k, logs_g, f"Expected {k} in logs when both GLaS J-Reg and Dice are enabled")

    def test_two_dataset_glas_monusac_end_to_end(self):
        """Verifies 2-dataset (GLaS + MoNuSAC, 1:1) dataloader, training epoch, and validation epoch without MoNuSeg."""
        import tempfile
        from torch.utils.data import Dataset, DataLoader
        from datasets.dataset_multitask import MultiTaskDataset
        from datasets.multitask_sampler import EqualTaskBatchSampler
        from training.trainer_multitask import MultiTaskTrainer
        from scripts.script_utils import build_optimizer

        class _DummyTaskDS(Dataset):
            def __init__(self, task_name: str, task_id: int, size: int, n: int = 4):
                self.task_name = task_name
                self.task_id = task_id
                self.size = size
                self.n = n

            def __len__(self):
                return self.n

            def __getitem__(self, idx):
                item = {
                    "image": torch.rand(3, self.size, self.size),
                    "binary_mask": torch.ones(1, self.size, self.size),
                    "sdf": torch.zeros(1, self.size, self.size),
                    "task_id": self.task_id,
                    "task_name": self.task_name,
                }
                if self.task_id == 2:
                    item["hv_map"] = torch.zeros(2, self.size, self.size)
                    item["flow"] = item["hv_map"]
                    item["class_map"] = torch.randint(0, 5, (self.size, self.size))
                return item

        cfg = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/2datasets_glas_monusac/no_topo/3enc/mt_gm_3enc_glas_bin_cell_flow_cls_jreg.yaml")))
        cfg["training"]["epochs"] = 1
        cfg["training"]["batch_size"] = 4

        ds = MultiTaskDataset(
            glas_dataset=_DummyTaskDS("glas", 0, 64, n=4),
            monusac_dataset=_DummyTaskDS("monusac", 2, 32, n=4),
            monuseg_dataset=None,
        )
        self.assertFalse(ds.has_monuseg)
        self.assertEqual(ds.subsets, ["glas", "monusac"])

        sampler = EqualTaskBatchSampler(dataset_lengths=ds.get_dataset_lengths(), batch_size=4, shuffle=False, drop_last=False)
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=MultiTaskCollateFn(), num_workers=0)

        batch = next(iter(loader))
        self.assertTrue(batch["mixed_resolution"])
        self.assertEqual(batch["gland"]["task_ids"].tolist(), [0, 0])
        self.assertEqual(batch["cell"]["task_ids"].tolist(), [2, 2])

        model = build_model(cfg)
        criterion = build_loss(cfg)
        optimizer = build_optimizer(model, cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = MultiTaskTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=loader,
                val_loader=loader,
                device=torch.device("cpu"),
                config=cfg,
                exp_dir=Path(tmpdir),
            )
            trainer._print_dataloader_stats()
            train_m = trainer.train_one_epoch(epoch=1)
            val_m = trainer.validate_one_epoch(epoch=1)
            self.assertTrue(np.isfinite(train_m["loss"]))
            self.assertEqual(train_m["cell_bin_dice"], train_m["monusac_bin_dice"])
            self.assertNotIn("val_monuseg_dice", val_m)
            self.assertNotIn("val_loss_monuseg_total", val_m)
            for req_val_key in (
                "val_loss_glas_total",
                "val_loss_monusac_total",
                "val_loss_monusac_bce",
                "val_loss_monusac_dice",
                "val_loss_monusac_flow",
                "val_loss_monusac_class_ce",
                "val_loss_monusac_class_dice",
            ):
                self.assertIn(req_val_key, val_m, f"Missing per-head val loss key: {req_val_key}")
                self.assertTrue(np.isfinite(val_m[req_val_key]))
            expected_val_score = (val_m["val_glas_dice"] + val_m["val_monusac_dice"] + val_m["val_monusac_cell_dice"]) / 3.0
            self.assertAlmostEqual(val_m["val_score"], expected_val_score, places=6)

            # Verify per-head validation losses are persisted to history.csv (including header expansion)
            combined = dict(train_m)
            combined.update(val_m)
            trainer._log_history(epoch=1, metrics=combined, run_time=1.0)
            import csv as _csv
            with open(trainer.history_path, "r", encoding="utf-8") as hf:
                hist_rows = list(_csv.DictReader(hf))
            self.assertEqual(len(hist_rows), 1)
            self.assertIn("val_loss_glas_total", hist_rows[0])
            self.assertIn("val_loss_monusac_class_ce", hist_rows[0])

    def test_real_mixed_resolution_dataloaders(self):
        cfg = load_config(str(PROJECT_ROOT / "configs/multitask_3enc_two_decoders.yaml"))
        cfg["dataset"]["num_workers"] = 0
        cfg["training"]["batch_size"] = 10
        train_loader = create_multitask_dataloader(cfg)
        val_loader = create_multitask_val_dataloader(cfg)
        self.assertIsNotNone(val_loader)
        self.assertEqual(len(train_loader), 132)

        batch = next(iter(train_loader))
        self.assertTrue(batch["mixed_resolution"])
        self.assertEqual(batch["gland"]["image"].shape, (2, 3, 512, 512))
        self.assertEqual(batch["cell"]["image"].shape, (8, 3, 256, 256))
        self.assertEqual(batch["cell"]["hv_map"].shape, (8, 2, 256, 256))
        self.assertEqual(int((batch["cell"]["task_ids"] == 1).sum().item()), 4)
        self.assertEqual(int((batch["cell"]["task_ids"] == 2).sum().item()), 4)

    def test_unified_5_metrics_contract(self):
        gt = np.zeros((32, 32), dtype=np.int32)
        gt[4:12, 4:12] = 1
        gt[18:26, 18:26] = 2
        pred = gt.copy()
        m = compute_binary_metrics(
            pred_binary=(pred > 0).astype(np.uint8),
            gt_binary=(gt > 0).astype(np.uint8),
            pred_instance=pred,
            gt_instance=gt,
        )
        for key in ("Dice", "IoU", "AJI", "Binary_PQ", "Class_PQ"):
            self.assertIn(key, m)
            self.assertAlmostEqual(m[key], 1.0, places=5)

    def test_flow_yx_end_to_end_gt_augment_and_postprocess(self):
        """Verifies strict (Fy, Fx) convention from compute_hv_maps -> D4 augment -> flow_cut & flow_marching."""
        import cv2
        from create_datasets.utils import compute_hv_maps
        from utils.flow_postprocessing import flow_directional_cut_instances, flow_marching_instances

        # Two horizontally touching circles on a 64x64 canvas
        gt = np.zeros((64, 64), dtype=np.int32)
        cv2.circle(gt, (22, 32), 11, 1, -1)
        cv2.circle(gt, (42, 32), 11, 2, -1)

        hv = compute_hv_maps(gt)
        self.assertEqual(hv.shape, (2, 64, 64))

        # Check (y, x) sign convention on instance 1 (center x=22, y=32):
        # Right of center (x > 24): Fx (ch1) must be negative; below center (y > 34): Fy (ch0) must be negative
        ys, xs = np.where(gt == 1)
        right = xs > 24
        bottom = ys > 34
        self.assertLess(float(hv[1, ys[right], xs[right]].mean()), -0.2)
        self.assertLess(float(hv[0, ys[bottom], xs[bottom]].mean()), -0.2)

        # Post-processing with (Fy, Fx) must cleanly separate the 2 touching circles
        bin_mask = (gt > 0).astype(np.uint8)
        inst_cut = flow_directional_cut_instances(bin_mask, hv, min_size=10)
        inst_march = flow_marching_instances(bin_mask, hv, min_size=10)
        self.assertEqual(len(np.unique(inst_cut)) - 1, 2)
        self.assertEqual(len(np.unique(inst_march)) - 1, 2)

        # After hflip+vflip via TorchvisionTrainTransform, post-processing must STILL separate 2 circles
        tf = TorchvisionTrainTransform(p_hflip=1.0, p_vflip=1.0, p_rot90=0.0, p_affine=0.0, p_jitter=0.0)
        out = tf({
            "image": torch.zeros(3, 64, 64),
            "binary_mask": torch.from_numpy(bin_mask).float().unsqueeze(0),
            "flow": torch.from_numpy(hv).float(),
        })
        inst_aug = flow_directional_cut_instances(out["binary_mask"].squeeze(0).numpy(), out["flow"].numpy(), min_size=10)
        self.assertEqual(len(np.unique(inst_aug)) - 1, 2)

        # After continuous vector-preserving affine (rotation + scale + translation), flow_cut must STILL separate 2 circles
        torch.manual_seed(7)
        tf_aff = TorchvisionTrainTransform(
            p_hflip=0.0,
            p_vflip=0.0,
            p_rot90=0.0,
            p_affine=1.0,
            affine_degrees=25.0,
            affine_translate=0.04,
            affine_scale=(0.90, 1.10),
            p_jitter=0.0,
        )
        out_aff = tf_aff({
            "image": torch.zeros(3, 64, 64),
            "binary_mask": torch.from_numpy(bin_mask).float().unsqueeze(0),
            "flow": torch.from_numpy(hv).float(),
        })
        fg_aff = out_aff["binary_mask"].squeeze(0).numpy() > 0.5
        flow_aff = out_aff["flow"].numpy()
        # Background flow must be strictly zero and foreground flow bounded in [-1, 1]
        self.assertAlmostEqual(float(np.abs(flow_aff[:, ~fg_aff]).max()), 0.0, places=6)
        self.assertLessEqual(float(np.abs(flow_aff).max()), 1.0 + 1e-5)
        inst_aff = flow_directional_cut_instances(fg_aff.astype(np.uint8), flow_aff, min_size=10)
        self.assertEqual(len(np.unique(inst_aff)) - 1, 2)

    def test_optimizer_reads_training_lr(self):
        """Verifies build_optimizer respects training.lr (Bug 2)."""
        from scripts.script_utils import build_optimizer
        cfg = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/multitask_3enc_two_decoders.yaml")))
        model = build_model(cfg)
        opt = build_optimizer(model, cfg)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 3.0e-4, places=8)

    def test_dynamic_predict_whole_image_multitask(self):
        """Verifies config-driven dual-scale simultaneous inference with flow + binary heads (Bug 4)."""
        from utils.test_utils import predict_whole_image_multitask
        cfg = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/multitask_3enc_two_decoders.yaml")))
        cfg["test"]["glas_patch_size"] = 64
        cfg["test"]["cell_patch_size"] = 32
        cfg["test"]["flow_method"] = "flow_cut"
        model = build_model(cfg)
        img = np.random.randint(0, 255, size=(80, 80, 3), dtype=np.uint8)
        res = predict_whole_image_multitask(
            model=model,
            image_rgb=img,
            device=torch.device("cpu"),
            config=cfg,
            patch_batch_size=2,
        )
        self.assertIn("gland", res)
        self.assertIn("cell", res)
        self.assertIn("phenotype", res)
        self.assertEqual(res["gland"]["instances"].shape, (80, 80))
        self.assertEqual(res["cell"]["instances"].shape, (80, 80))
        self.assertIn("flow", res["cell"])
        self.assertEqual(res["cell"]["flow"].shape, (2, 80, 80))
        self.assertEqual(res["phenotype"]["class_masks"].shape, (4, 80, 80))
        self.assertTrue(np.allclose(res["gland"]["probability"], res["gland"]["full_prob"][0]))
        self.assertTrue(np.allclose(res["cell"]["probability"], res["cell"]["full_prob"][0]))

    def test_instance_boundary_maps_and_collation(self):
        """Verifies per-instance boundary maps preserve touching seams for 2D & 4ch MoNuSAC, transform, and collate."""
        import cv2
        from create_datasets.utils import compute_instance_boundary_maps

        gt = np.zeros((40, 40), dtype=np.int32)
        cv2.rectangle(gt, (5, 10), (19, 30), 1, -1)
        cv2.rectangle(gt, (20, 10), (34, 30), 2, -1)  # touches instance 1 along x=19/20

        bm = compute_instance_boundary_maps(gt)
        self.assertEqual(bm.shape, (40, 40))
        self.assertEqual(bm.dtype, np.uint8)
        # Touching seam pixels on BOTH sides must be marked as boundary (1)
        self.assertEqual(int(bm[20, 19]), 1)
        self.assertEqual(int(bm[20, 20]), 1)
        # Interior pixels must be 0
        self.assertEqual(int(bm[20, 12]), 0)

        # 4-channel MoNuSAC instance mask
        gt4 = np.zeros((4, 40, 40), dtype=np.int32)
        gt4[0] = (gt == 1).astype(np.int32)
        gt4[1] = (gt == 2).astype(np.int32)
        bm4 = compute_instance_boundary_maps(gt4)
        self.assertEqual(bm4.shape, (4, 40, 40))
        self.assertEqual(int(bm4[0, 20, 19]), 1)
        self.assertEqual(int(bm4[1, 20, 20]), 1)

        # Transform + collate
        tf = TorchvisionTrainTransform(p_hflip=1.0, p_vflip=0.0, p_rot90=0.0, p_jitter=0.0)
        out = tf({
            "image": torch.zeros(3, 40, 40),
            "binary_mask": torch.from_numpy((gt > 0).astype(np.float32)).unsqueeze(0),
            "boundary_mask": torch.from_numpy(bm.astype(np.float32)).unsqueeze(0),
        })
        self.assertEqual(out["boundary_mask"].shape, (1, 40, 40))
        collate = MultiTaskCollateFn()
        batch = collate([
            {"image": out["image"], "binary_mask": out["binary_mask"], "boundary_mask": out["boundary_mask"], "task_id": 0, "task_name": "glas"}
        ])
        self.assertIn("boundary_mask", batch["gland"])
        self.assertEqual(batch["gland"]["boundary_mask"].shape, (1, 1, 40, 40))

    def test_glas_jreg_full_boundary_targets(self):
        """Verifies GLaS J-Reg GT uses full per-instance boundaries as Class 2 while keeping Class 3 gaps in bg."""
        import cv2
        from create_datasets.utils import compute_3class_target, compute_4class_target, compute_instance_boundary_maps

        # Two NON-TOUCHING glands separated by a 4-pixel gap (typical of GLaS)
        gt = np.zeros((64, 64), dtype=np.int32)
        cv2.rectangle(gt, (8, 16), (26, 48), 1, -1)
        cv2.rectangle(gt, (31, 16), (49, 48), 2, -1)  # 4px gap at x=27..30

        bm = compute_instance_boundary_maps(gt, thickness=1)
        t3 = compute_3class_target(gt, use_full_boundary=True, boundary_thickness=1)
        t4 = compute_4class_target(gt, se1_radius=0, se2_radius=15, use_full_boundary=True, boundary_thickness=1)

        # Class 2 must exactly equal the full per-instance boundary (non-empty even with zero touching pixels)
        self.assertTrue(np.array_equal(t3 == 2, bm == 1))
        self.assertTrue(np.array_equal(t4 == 2, bm == 1))
        # Class 1 must be strictly foreground interior
        self.assertTrue(np.array_equal(t3 == 1, (gt > 0) & (bm == 0)))
        self.assertTrue(np.array_equal(t4 == 1, (gt > 0) & (bm == 0)))
        # Class 3 in 4-class target must detect the inter-instance gap strictly in background (gt == 0)
        self.assertTrue(np.any(t4 == 3))
        self.assertTrue(np.all(gt[t4 == 3] == 0))

    def test_per_encoder_and_per_decoder_config_parameters(self):
        """Verifies distinct per-encoder channels and distinct per-decoder hyperparameters build and run cleanly."""
        cfg = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/multitask_3enc_two_decoders.yaml")))
        # Give each auxiliary encoder distinct channels
        cfg["model"]["edgemap_encoder"]["encoder_channels"] = [8, 16, 16, 32]
        cfg["model"]["geometric_encoder"]["encoder_channels"] = [12, 24, 24, 48]
        # Give gland_decoder and cell_decoder distinct channels, embed_dim, num_heads, pooled_sizes, and dropout
        cfg["model"]["gland_decoder"]["decoder_channels"] = [64, 32, 32, 16]
        cfg["model"]["gland_decoder"]["embed_dim"] = 32
        cfg["model"]["gland_decoder"]["num_heads"] = 4
        cfg["model"]["gland_decoder"]["pooled_sizes"] = [[4, 4], [4, 4], [8, 8], [8, 8]]
        cfg["model"]["gland_decoder"]["dropout"] = 0.05

        cfg["model"]["cell_decoder"]["decoder_channels"] = [64, 32, 32, 24]
        cfg["model"]["cell_decoder"]["embed_dim"] = 48
        cfg["model"]["cell_decoder"]["num_heads"] = 6
        cfg["model"]["cell_decoder"]["pooled_sizes"] = [[2, 2], [2, 2], [4, 4], [4, 4]]
        cfg["model"]["cell_decoder"]["dropout"] = 0.2

        model = build_model(cfg)
        self.assertEqual(model.gland_decoder.bottleneck_fusion.embed_dim, 32)
        self.assertEqual(model.cell_decoder.bottleneck_fusion.embed_dim, 48)
        self.assertEqual(model.gland_head.head[0].in_channels, 16)
        self.assertEqual(model.cell_seg_head.head[0].in_channels, 24)
        self.assertEqual(model.cell_flow_head.head[0].in_channels, 24)
        self.assertEqual(model.cell_class_head.head[0].in_channels, 24)

        out_g = model(torch.rand(1, 3, 64, 64), task="glas")
        out_c = model(torch.rand(1, 3, 32, 32), task="monusac")
        self.assertEqual(out_g["gland_seg"].shape, (1, 1, 64, 64))
        self.assertEqual(out_c["cell_seg"].shape, (1, 1, 32, 32))
        self.assertEqual(out_c["cell_flow"].shape, (1, 2, 32, 32))
        self.assertEqual(out_c["cell_class"].shape, (1, 5, 32, 32))

    def test_ddp_2rank_sampler_and_gathered_monusac_ce_jreg(self):
        # Verify disjoint rank-sharded batches
        s0 = EqualTaskBatchSampler([16, 16, 16], batch_size=10, shuffle=True, drop_last=True, rank=0, world_size=2, seed=123)
        s1 = EqualTaskBatchSampler([16, 16, 16], batch_size=10, shuffle=True, drop_last=True, rank=1, world_size=2, seed=123)
        s0.set_epoch(1)
        s1.set_epoch(1)
        b0 = list(iter(s0))
        b1 = list(iter(s1))
        self.assertEqual(len(b0), len(b1))
        self.assertNotEqual(b0[0], b1[0])

        # Verify 2-rank DDP forward + gathered MoNuSAC CE + JReg backward + parameter sync
        mp.spawn(_ddp_worker_check, args=(2,), nprocs=2, join=True)

    def test_jit_trace_no_tracer_warnings(self):
        """Verifies torch.jit.trace produces zero TracerWarnings on 3-encoder and 2-encoder models."""
        import warnings

        for cfg_rel in ("configs/multitask_3enc_two_decoders.yaml", "configs/multitask_2enc_two_decoders.yaml"):
            cfg = _shrink_cfg(load_config(str(PROJECT_ROOT / cfg_rel)))
            model = build_model(cfg).eval()
            example = torch.rand(1, 3, 64, 64)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", torch.jit.TracerWarning)
                traced = torch.jit.trace(model, (example,), strict=False, check_trace=False)
                out = traced(example)
            tracer_warnings = [
                w for w in caught
                if issubclass(w.category, torch.jit.TracerWarning) and "multitask_v2" in w.filename
            ]
            self.assertEqual(
                len(tracer_warnings),
                0,
                f"Unexpected repo TracerWarnings for {cfg_rel}: {[(w.filename, w.lineno, str(w.message)) for w in tracer_warnings]}",
            )
            self.assertIn("gland_seg", out)
            self.assertIn("cell_seg", out)

    def test_unified_evaluation_panels_and_per_class_metrics(self):
        """Verifies unified titled panels (title + overall & per-class metrics + all GT/pred maps) across evaluators."""
        import os
        import tempfile
        from PIL import Image
        from utils.test_utils import (
            create_unified_evaluation_panel,
            create_all_heads_panel,
            evaluate_binary_dataset,
            evaluate_3class_j_dataset,
            evaluate_4class_j_dataset,
            evaluate_flow_dataset,
            evaluate_phenotype_dataset,
        )

        # 1. Direct tiny-image edge case (e.g. small MoNuSAC crop) with long name + wrapping metrics
        tiny_tiles = [
            (np.random.randint(0, 255, (110, 140, 3), dtype=np.uint8), "Original Image", False),
            (np.ones((110, 140), dtype=np.uint8), "GT Binary", True),
            (np.zeros((110, 140, 3), dtype=np.uint8), "Pred Instances", True),
        ]
        tiny_panel = create_unified_evaluation_panel(
            image_name="TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_99",
            dataset_name="monusac",
            orig_shape=(110, 140),
            tiles=tiny_tiles,
            header_lines=[
                "Official (No Ambig) -> Dice: 0.8123 | IoU: 0.7011 | AJI: 0.6844 | Binary_PQ: 0.6522 | Class_PQ: 0.6100",
                "Official Per-Class -> Epithelial [GT:12 P:11] D:0.84 I:0.73 A:0.70 PQ:0.75 | Lymphocyte [GT:8 P:7] D:0.79 I:0.65 A:0.61 PQ:0.68",
            ],
            legend_items=[("TP: Hit", (0, 255, 0)), ("FP: False Alarm", (255, 0, 0)), ("Epithelial", (230, 40, 40))],
            cols=4,
            tile_width=340,
        )
        self.assertEqual(tiny_panel.ndim, 3)
        self.assertEqual(tiny_panel.dtype, np.uint8)
        self.assertGreater(tiny_panel.shape[0], 300)
        self.assertGreater(tiny_panel.shape[1], 1300)

        # 2. End-to-end evaluator panel checks on 1 real sample per dataset (copied/linked in tmpdir)
        class _DummyEvalModel(torch.nn.Module):
            def __init__(self, gland_ch=4, cell_ch=1):
                super().__init__()
                self.gland_ch = gland_ch
                self.cell_ch = cell_ch

            def forward(self, x, task=None):
                b, _, h, w = x.shape
                if task in ("glas", "gland"):
                    g = torch.zeros((b, self.gland_ch, h, w), dtype=torch.float32)
                    if self.gland_ch >= 4:
                        g[:, 0] = 0.5
                        g[:, 1, h // 6 : -h // 6, w // 6 : -w // 6] = 4.0
                        g[:, 2, h // 6 : h // 6 + 6, w // 6 : -w // 6] = 4.5
                        g[:, 3, h // 2 - 2 : h // 2 + 2, w // 6 : -w // 6] = 5.0
                    elif self.gland_ch == 3:
                        g[:, 0] = 0.5
                        g[:, 1, h // 6 : -h // 6, w // 6 : -w // 6] = 4.0
                        g[:, 2, h // 6 : h // 6 + 6, w // 6 : -w // 6] = 4.5
                    else:
                        g[:, 0, h // 6 : -h // 6, w // 6 : -w // 6] = 4.0
                    if task in ("glas", "gland"):
                        return {"gland_seg": g}
                cs = torch.zeros((b, self.cell_ch, h, w), dtype=torch.float32)
                if self.cell_ch >= 4:
                    cs[:, 0] = 0.5
                    cs[:, 1, h // 5 : -h // 5, w // 5 : -w // 5] = 4.0
                    cs[:, 2, h // 5 : h // 5 + 3, w // 5 : -w // 5] = 4.5
                    cs[:, 3, h // 2 - 2 : h // 2 + 2, w // 5 : -w // 5] = 5.0
                else:
                    cs[:, 0, h // 5 : -h // 5, w // 5 : -w // 5] = 4.0
                cf = torch.zeros((b, 2, h, w), dtype=torch.float32)
                cf[:, 0] = 0.25
                cf[:, 1] = -0.25
                cc = torch.zeros((b, 5, h, w), dtype=torch.float32)
                cc[:, 1, h // 5 : h // 2, w // 5 : w // 2] = 4.0
                cc[:, 2, h // 2 : -h // 5, w // 2 : -w // 5] = 4.0
                if task is None:
                    g = torch.zeros((b, self.gland_ch, h, w), dtype=torch.float32)
                    if self.gland_ch >= 4:
                        g[:, 0] = 0.5
                        g[:, 1, h // 6 : -h // 6, w // 6 : -w // 6] = 4.0
                        g[:, 2, h // 6 : h // 6 + 6, w // 6 : -w // 6] = 4.5
                        g[:, 3, h // 2 - 2 : h // 2 + 2, w // 6 : -w // 6] = 5.0
                    return {"gland_seg": g, "cell_seg": cs, "cell_flow": cf, "cell_class": cc}
                return {"cell_seg": cs, "cell_flow": cf, "cell_class": cc}

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Symlink 1 real GLaS test pair via discover_test_dataset
            glas_dir = tmp / "glas_one"
            glas_dir.mkdir()
            g_samp = discover_test_dataset("glas")[0]
            src_g_img = Path(g_samp["image_path"])
            src_g_msk = Path(g_samp["mask_path"])
            os.symlink(src_g_img, glas_dir / src_g_img.name)
            os.symlink(src_g_msk, glas_dir / src_g_msk.name)

            # Test GLaS Binary, 3-Class J, and 4-Class J panels + per-class CSV columns
            res_bin = evaluate_binary_dataset(
                _DummyEvalModel(gland_ch=1), "glas", torch.device("cpu"),
                data_dir=glas_dir, patch_size=256, stride=256, save_dir=tmp / "eval_bin", save_visuals=True, task_name="glas"
            )
            self.assertTrue((tmp / "eval_bin" / "predictions" / f"{src_g_img.stem}_panel.png").exists())
            self.assertIn("class_foreground_dice", res_bin["samples"][0])

            res_j3 = evaluate_3class_j_dataset(
                _DummyEvalModel(gland_ch=3), "glas", torch.device("cpu"),
                data_dir=glas_dir, patch_size=256, stride=256, save_dir=tmp / "eval_j3", save_visuals=True, task_name="glas"
            )
            self.assertTrue((tmp / "eval_j3" / "predictions" / f"{src_g_img.stem}_panel.png").exists())
            self.assertIn("class_boundary_dice", res_j3["samples"][0])

            cfg_j4 = {"dataset": {"glas_use_full_boundary": True}, "test": {"min_instance_size": 50}}
            res_j4 = evaluate_4class_j_dataset(
                _DummyEvalModel(gland_ch=4), "glas", torch.device("cpu"), config=cfg_j4,
                data_dir=glas_dir, patch_size=256, stride=256, save_dir=tmp / "eval_j4", save_visuals=True, task_name="glas"
            )
            j4_panel_p = tmp / "eval_j4" / "predictions" / f"{src_g_img.stem}_panel.png"
            j4_map_p = tmp / "eval_j4" / "predictions" / f"{src_g_img.stem}_4class_map.png"
            j4_ch_p = tmp / "eval_j4" / "predictions" / f"{src_g_img.stem}_4channel_panel.png"
            self.assertTrue(j4_panel_p.exists())
            self.assertTrue(j4_map_p.exists())
            self.assertTrue(j4_ch_p.exists())
            self.assertIn("class_gap_dice", res_j4["samples"][0])
            with Image.open(j4_panel_p) as im:
                self.assertGreater(im.size[1], 600)
            with Image.open(j4_map_p) as im_map:
                map_arr = np.asarray(im_map.convert("RGB"))
                gap_pixels = np.all(map_arr == np.array([231, 76, 60], dtype=np.uint8), axis=-1).sum()
                self.assertGreater(gap_pixels, 0, "Class 3 (Gap) pixels must not be erased from 4-class map")
            with Image.open(j4_ch_p) as im_ch:
                self.assertEqual(im_ch.mode, "RGB")

            # Also verify predict_whole_image_multitask preserves Class 3 Gap in cell 4-class map
            from utils.test_utils import predict_whole_image_multitask, _compute_gt_j_target, colorize_instance_mask, overlay_instance_labels
            all_res = predict_whole_image_multitask(
                _DummyEvalModel(gland_ch=4, cell_ch=4),
                np.zeros((128, 128, 3), dtype=np.uint8),
                torch.device("cpu"),
                config={"test": {"glas_patch_size": 128, "glas_stride": 128, "cell_patch_size": 128, "cell_stride": 128}},
            )
            self.assertIn(3, np.unique(all_res["gland"]["class4_map"]))
            self.assertIn(3, np.unique(all_res["cell"]["class4_map"]))

            # Verify overlay_instance_labels draws ID text on predicted instances (including concave shapes)
            # while leaving raw uint16 masks and default colorize_instance_mask unchanged
            concave_inst = np.zeros((96, 96), dtype=np.int32)
            concave_inst[15:80, 15:35] = 1
            concave_inst[60:80, 15:80] = 1
            concave_inst[15:80, 60:80] = 1
            concave_inst[20:42, 40:55] = 2
            flat_rgb = colorize_instance_mask(concave_inst)
            labeled_rgb = overlay_instance_labels(concave_inst)
            labeled_via_flag = colorize_instance_mask(concave_inst, show_labels=True)
            self.assertEqual(labeled_rgb.shape, flat_rgb.shape)
            self.assertTrue(np.array_equal(labeled_rgb, labeled_via_flag))
            self.assertFalse(np.array_equal(labeled_rgb, flat_rgb))
            # Check raw instance mask, clean pred_instances.png, AND numbered pred_instances_numbered.png saved during eval
            pred_inst_vis_p = tmp / "eval_j4" / "predictions" / f"{src_g_img.stem}_pred_instances.png"
            pred_inst_num_p = tmp / "eval_j4" / "predictions" / f"{src_g_img.stem}_pred_instances_numbered.png"
            pred_inst_raw_p = tmp / "eval_j4" / "predictions" / f"{src_g_img.stem}_pred_instances_raw.png"
            self.assertTrue(pred_inst_vis_p.exists())
            self.assertTrue(pred_inst_num_p.exists())
            with Image.open(pred_inst_raw_p) as im_raw, Image.open(pred_inst_vis_p) as im_vis, Image.open(pred_inst_num_p) as im_num:
                raw_arr = np.asarray(im_raw)
                vis_arr = np.asarray(im_vis.convert("RGB"))
                num_arr = np.asarray(im_num.convert("RGB"))
                self.assertTrue(np.array_equal(vis_arr, colorize_instance_mask(raw_arr)))
                if int(raw_arr.max()) > 0:
                    self.assertFalse(np.array_equal(num_arr, colorize_instance_mask(raw_arr)))
            # With all-heads auxiliary cell/flow/phenotype tiles included, panel has >= 5 rows (~1500+ px height)
            with Image.open(j4_panel_p) as im_full:
                self.assertGreater(im_full.size[1], 1200)

            # Verify GLaS _compute_gt_j_target defaults to boundary_thickness=2 matching glas_train_full
            gt_ex = np.zeros((32, 32), dtype=np.int32)
            gt_ex[6:26, 6:26] = 1
            gt4_gland = _compute_gt_j_target(gt_ex, num_classes=4, is_gland=True, use_full_boundary=True)
            self.assertGreater(int((gt4_gland == 2).sum()), 120)

            # Symlink 1 real MoNuSeg test image + xml via discover_test_dataset
            monu_dir = tmp / "monuseg_one"
            monu_dir.mkdir()
            m_samp = discover_test_dataset("monuseg")[0]
            src_m_img = Path(m_samp["image_path"])
            src_m_msk = Path(m_samp["mask_path"])
            os.symlink(src_m_img, monu_dir / src_m_img.name)
            os.symlink(src_m_msk, monu_dir / src_m_msk.name)
            res_flow = evaluate_flow_dataset(
                _DummyEvalModel(cell_ch=1), "monuseg", torch.device("cpu"),
                data_dir=monu_dir, patch_size=256, stride=256, save_dir=tmp / "eval_flow", save_visuals=True, task_name="monuseg"
            )
            self.assertTrue((tmp / "eval_flow" / "predictions" / f"{src_m_img.stem}_panel.png").exists())
            self.assertTrue((tmp / "eval_flow" / "predictions" / f"{src_m_img.stem}_pred_instances_numbered.png").exists())
            self.assertIn("class_foreground_iou", res_flow["samples"][0])
            with Image.open(tmp / "eval_flow" / "predictions" / f"{src_m_img.stem}_panel.png") as im_flow:
                self.assertGreater(im_flow.size[1], 1500)

            # Symlink 1 real MoNuSAC patient folder with 1 .svs + .xml
            sac_sample = discover_test_dataset("monusac", PROJECT_ROOT / "data" / "MoNuSAC Testing Data and Annotations")[0]
            sac_dir = tmp / "monusac_one"
            pat_dir = sac_dir / Path(sac_sample["image_path"]).parent.name
            pat_dir.mkdir(parents=True)
            src_s_img = Path(sac_sample["image_path"])
            os.symlink(src_s_img, pat_dir / src_s_img.name)
            os.symlink(src_s_img.with_suffix(".xml"), pat_dir / src_s_img.with_suffix(".xml").name)
            res_sac = evaluate_phenotype_dataset(
                _DummyEvalModel(cell_ch=1), "monusac", torch.device("cpu"),
                config={"model": {"approach": "cell_flow"}},
                data_dir=sac_dir, patch_size=256, stride=256, save_dir=tmp / "eval_sac", save_visuals=True, task_name="monusac"
            )
            sac_panel_p = tmp / "eval_sac" / "predictions" / f"{sac_sample['id']}_monusac_panel.png"
            self.assertTrue(sac_panel_p.exists())
            self.assertTrue((tmp / "eval_sac" / "predictions" / f"{sac_sample['id']}_pred_instances_numbered.png").exists())
            self.assertIn("official_pq_epithelial", res_sac["samples"][0])
            self.assertIn("Official_Class_PQ", res_sac["samples"][0])
            with Image.open(sac_panel_p) as im:
                self.assertGreater(im.size[0], 1400)
                self.assertGreater(im.size[1], 1600)

            # Verify flow-free cell_bin skips flow reconstruction even when model returns cell_flow
            res_sac_bin = evaluate_phenotype_dataset(
                _DummyEvalModel(cell_ch=1), "monusac", torch.device("cpu"),
                config={"model": {"approach": "cell_bin", "enable_cell_flow": False}, "loss": {"monusac": {"approach": "binary"}}},
                data_dir=sac_dir, patch_size=256, stride=256, save_dir=tmp / "eval_sac_bin", save_visuals=True, task_name="monusac"
            )
            self.assertFalse((tmp / "eval_sac_bin" / "predictions" / f"{sac_sample['id']}_flow.png").exists())
            self.assertTrue((tmp / "eval_sac_bin" / "predictions" / f"{sac_sample['id']}_monusac_panel.png").exists())

            # Extended create_all_heads_panel test
            all_p = create_all_heads_panel(
                image=np.zeros((64, 64, 3), dtype=np.uint8),
                gland_inst=np.ones((64, 64), dtype=np.int32),
                cell_inst=np.ones((64, 64), dtype=np.int32),
                pheno_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
                gland_prob=np.zeros((64, 64), dtype=np.float32),
                cell_prob=np.zeros((64, 64), dtype=np.float32),
                cell_flow_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
                title="sample_all_heads",
            )
            self.assertEqual(all_p.ndim, 3)


def _ddp_worker_check(rank: int, world_size: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29567"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(42)
        cfg = _shrink_cfg(load_config(str(PROJECT_ROOT / "configs/multitask_3enc_two_decoders.yaml")))
        model = DDP(build_model(cfg), find_unused_parameters=True)
        criterion = build_loss(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model.train()

        # Different MoNuSAC class labels on rank 0 vs rank 1 to confirm all_gather combines both ranks
        gland_img = torch.rand(2, 3, 64, 64)
        gland_batch = {
            "image": gland_img,
            "task_ids": torch.zeros(2, dtype=torch.long),
            "binary_mask": torch.ones(2, 1, 64, 64),
            "sdf": torch.ones(2, 1, 64, 64) * 0.2,
        }
        cell_img = torch.rand(2, 3, 32, 32)
        cell_batch = {
            "image": cell_img,
            "task_ids": torch.tensor([1, 2], dtype=torch.long),
            "binary_mask": torch.ones(2, 1, 32, 32),
            "hv_map": torch.ones(2, 2, 32, 32) * 0.5,
            "class_map": torch.full((2, 32, 32), rank + 1, dtype=torch.long),
        }

        opt.zero_grad()
        with model.no_sync():
            out_g = model(gland_batch["image"], task_ids=gland_batch["task_ids"])
            loss_g, _ = criterion(out_g, gland_batch)
            loss_g.backward()

        out_c = model(cell_batch["image"], task_ids=cell_batch["task_ids"])
        loss_c, logs_c = criterion(out_c, cell_batch)
        assert "monusac_class_j" in logs_c, f"Expected CE+JReg logs, got {logs_c.keys()}"
        loss_c.backward()
        opt.step()

        # Confirm parameters stay identical across both ranks after DDP step
        p0 = next(model.module.cell_class_head.parameters()).detach().clone()
        p_ref = p0.clone()
        dist.broadcast(p_ref, src=0)
        assert torch.allclose(p0, p_ref, atol=1e-6), "DDP parameters diverged across ranks!"

        # Confirm validate_one_epoch aggregates validation metrics across all DDP ranks
        import tempfile
        from training.trainer_multitask import MultiTaskTrainer

        # Rank 0 gets perfect GT=1 match if pred>0 or mismatch if pred<0, while Rank 1 gets opposite GT=0,
        # so unreduced validation would differ between Rank 0 and Rank 1!
        val_batch = {
            "mixed_resolution": True,
            "gland": {
                "image": gland_img,
                "task_id": torch.zeros(2, dtype=torch.long),
                "target_4class": torch.full((2, 64, 64), rank, dtype=torch.long),
                "binary_mask": torch.full((2, 1, 64, 64), float(rank)),
                "class_map": torch.full((2, 64, 64), -1, dtype=torch.long),
                "sdf": torch.zeros(2, 1, 64, 64),
            },
            "cell": {
                "image": cell_img,
                "task_id": torch.tensor([1, 2], dtype=torch.long),
                "target_4class": torch.full((2, 32, 32), rank, dtype=torch.long),
                "binary_mask": torch.full((2, 1, 32, 32), float(rank)),
                "hv_map": torch.zeros(2, 2, 32, 32),
                "class_map": torch.full((2, 32, 32), rank + 1, dtype=torch.long),
                "sdf": torch.zeros(2, 1, 32, 32),
            },
        }
        with tempfile.TemporaryDirectory() as tmp_exp:
            cfg_no_resume = copy.deepcopy(cfg)
            cfg_no_resume.setdefault("checkpoint", {})["resume"] = False
            trainer = MultiTaskTrainer(
                model=model,
                criterion=criterion,
                optimizer=opt,
                train_loader=[val_batch],
                val_loader=[val_batch],
                device=torch.device("cpu"),
                config=cfg_no_resume,
                exp_dir=tmp_exp,
            )
            val_metrics = trainer.validate_one_epoch(epoch=1)
            val_score_t = torch.tensor([val_metrics["val_score"], val_metrics["val_loss"]], dtype=torch.float64)
            val_score_ref = val_score_t.clone()
            dist.broadcast(val_score_ref, src=0)
            assert torch.allclose(val_score_t, val_score_ref, atol=1e-9), (
                f"DDP validate_one_epoch diverged across ranks: {val_score_t.tolist()} vs {val_score_ref.tolist()}"
            )
            assert criterion.training is False, "Expected criterion.eval() during validate_one_epoch"
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
