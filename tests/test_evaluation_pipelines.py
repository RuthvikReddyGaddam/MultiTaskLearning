# tests/test_evaluation_pipelines.py
"""
Unit and integration tests for testing pipelines:
- Dataset discovery & loading across GLaS, MoNuSeg, and MoNuSAC
- Sliding-window patchification & unweighted accumulation per-pixel average stitching
- Metric computation (Dice, IoU, AJI, PQ) on reconstructed instance masks
- Task-specific evaluation runners (binary, 4-class J, flow, phenotype, and multi-task)
"""

import sys
import unittest
from pathlib import Path
import tempfile
import cv2
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.test_dataset_utils import (
    discover_test_dataset,
    load_test_sample,
    normalize_dataset_name,
)
from create_datasets.utils import compute_inside_distance_and_hv, compute_hv_maps
from losses.FlowLoss import FlowLoss
from utils.test_utils import (
    patchify_image,
    stitch_probability_map,
    stitch_multiclass_probability_map,
    stitch_flow_map,
    binary_to_instances,
    remove_small_specs,
    filter_small_instances,
    resolve_min_instance_size,
    flow_to_instances,
    flow_cut_instances,
    compute_binary_metrics,
    compute_monusac_cell_metrics,
    assign_instance_classes_by_majority_vote,
    evaluate_binary_dataset,
    evaluate_4class_j_dataset,
    evaluate_flow_dataset,
    evaluate_phenotype_dataset,
    evaluate_multitask_dataset,
    save_image_safe,
)


class DummyBinaryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)

    def forward(self, x, task=None):
        return self.conv(x)


class Dummy4ClassModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)

    def forward(self, x, task=None):
        return self.conv(x)


class DummyFlowModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.seg_head = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        self.flow_head = nn.Conv2d(3, 2, kernel_size=3, padding=1)

    def forward(self, x, task=None):
        return self.seg_head(x), self.flow_head(x)


class DummyPhenotypeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.seg_head = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        self.cls_head = nn.Conv2d(3, 4, kernel_size=3, padding=1)

    def forward(self, x, task=None):
        return self.seg_head(x), self.cls_head(x)


class DummyMultitaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gland_head = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.cell_head = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pheno_head = nn.Conv2d(3, 4, kernel_size=3, padding=1)

    def forward(self, x, task=None):
        if task in ("glas", "gland"):
            return {"gland_seg": self.gland_head(x)}
        elif task in ("monuseg", "cell"):
            return {"cell_seg": self.cell_head(x)}
        elif task == "monusac":
            return {
                "cell_seg": self.cell_head(x),
                "cell_class": self.pheno_head(x),
            }
        return {
            "gland_seg": self.gland_head(x),
            "cell_seg": self.cell_head(x),
            "cell_class": self.pheno_head(x),
        }


class TestEvaluationPipelines(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_root = Path(self.temp_dir.name)

        # Create mock GLaS dataset
        self.glas_dir = self.test_root / "glas_test"
        self.glas_dir.mkdir(parents=True, exist_ok=True)
        img_glas = np.full((600, 750, 3), 200, dtype=np.uint8)
        mask_glas = np.zeros((600, 750), dtype=np.uint8)
        mask_glas[100:250, 100:250] = 1
        mask_glas[350:500, 350:500] = 2
        cv2.imwrite(str(self.glas_dir / "testA_1.bmp"), img_glas)
        cv2.imwrite(str(self.glas_dir / "testA_1_anno.bmp"), mask_glas)

        # Create mock MoNuSeg dataset
        self.monuseg_dir = self.test_root / "monuseg_test"
        self.monuseg_dir.mkdir(parents=True, exist_ok=True)
        (self.monuseg_dir / "masks").mkdir(parents=True, exist_ok=True)
        img_monuseg = np.full((700, 700, 3), 180, dtype=np.uint8)
        mask_monuseg = np.zeros((700, 700), dtype=np.uint8)
        mask_monuseg[50:150, 50:150] = 1
        mask_monuseg[200:300, 200:300] = 2
        cv2.imwrite(str(self.monuseg_dir / "TCGA-01.tif"), img_monuseg)
        cv2.imwrite(str(self.monuseg_dir / "masks" / "TCGA-01.png"), mask_monuseg)

        # Create mock MoNuSAC dataset
        self.monusac_dir = self.test_root / "monusac_test" / "patient1"
        self.monusac_dir.mkdir(parents=True, exist_ok=True)
        img_monusac = np.full((300, 400, 3), 210, dtype=np.uint8)
        mask_monusac = np.zeros((300, 400), dtype=np.uint8)
        mask_monusac[30:80, 30:80] = 1
        cv2.imwrite(str(self.monusac_dir / "sample_1.tif"), img_monusac)
        # Mock XML as instance mask PNG for test discovery fallback
        (self.monusac_dir.parent / "masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.monusac_dir / "sample_1_anno.bmp"), mask_monusac)

        # Create mock TNBC dataset (Slide_01 / GT_01 structure)
        self.tnbc_dir = self.test_root / "tnbc_test"
        (self.tnbc_dir / "Slide_01").mkdir(parents=True, exist_ok=True)
        (self.tnbc_dir / "GT_01").mkdir(parents=True, exist_ok=True)
        img_tnbc = np.full((512, 512, 3), 195, dtype=np.uint8)
        mask_tnbc = np.zeros((512, 512), dtype=np.uint8)
        mask_tnbc[60:160, 60:160] = 255
        mask_tnbc[220:320, 220:320] = 255
        cv2.imwrite(str(self.tnbc_dir / "Slide_01" / "01_1.png"), img_tnbc)
        cv2.imwrite(str(self.tnbc_dir / "GT_01" / "01_1.png"), mask_tnbc)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_01_dataset_discovery_and_loading(self):
        # 1. GLaS discovery
        glas_samples = discover_test_dataset("glas", data_dir=self.glas_dir)
        self.assertEqual(len(glas_samples), 1)
        self.assertEqual(glas_samples[0]["id"], "testA_1")
        img_g, mask_g, meta_g = load_test_sample(glas_samples[0])
        self.assertEqual(img_g.shape, (600, 750, 3))
        self.assertEqual(meta_g["gt_binary"].shape, (600, 750))
        self.assertEqual(meta_g["gt_instance"].max(), 2)

        # 2. MoNuSeg discovery
        monuseg_samples = discover_test_dataset("monuseg", data_dir=self.monuseg_dir)
        self.assertEqual(len(monuseg_samples), 1)
        self.assertEqual(monuseg_samples[0]["id"], "TCGA-01")
        img_m, mask_m, meta_m = load_test_sample(monuseg_samples[0])
        self.assertEqual(img_m.shape, (700, 700, 3))
        self.assertEqual(meta_m["gt_binary"].shape, (700, 700))

    def test_02_patchify_and_unweighted_stitching(self):
        # Verify that patchify -> stitch without weights reconstructs exact constant map
        h, w = 500, 700
        image = np.full((h, w, 3), 128, dtype=np.uint8)
        patch_size = 256
        stride = 128

        patches, coords, orig_shape, padded_shape = patchify_image(
            image, patch_size=patch_size, stride=stride
        )
        self.assertGreater(len(patches), 1)
        self.assertEqual(orig_shape, (h, w))

        # Assign constant 0.75 probability to each patch
        constant_patch_prob = [np.full((patch_size, patch_size), 0.75, dtype=np.float32) for _ in coords]
        stitched_prob = stitch_probability_map(constant_patch_prob, coords, orig_shape, padded_shape)

        self.assertEqual(stitched_prob.shape, (h, w))
        # Everywhere inside stitched_prob should equal exactly 0.75 due to unweighted per-pixel averaging
        np.testing.assert_allclose(stitched_prob, 0.75, atol=1e-5)

    def test_03_binary_evaluation_runner(self):
        model = DummyBinaryModel()
        device = torch.device("cpu")
        res = evaluate_binary_dataset(
            model=model,
            dataset_name="glas",
            device=device,
            data_dir=self.glas_dir,
            patch_size=256,
            stride=128,
            batch_size=2,
            save_dir=self.test_root / "results_binary",
        )
        self.assertEqual(res["summary"]["num_samples"], 1)
        self.assertIn("mean_dice", res["summary"])
        self.assertIn("mean_iou", res["summary"])
        self.assertIn("mean_aji", res["summary"])
        self.assertIn("mean_pq", res["summary"])
        self.assertTrue((self.test_root / "results_binary" / "summary_metrics.csv").exists())
        self.assertTrue((self.test_root / "results_binary" / "predictions" / "testA_1_pred_binary.png").exists())
        self.assertTrue((self.test_root / "results_binary" / "predictions" / "testA_1_pred_instances.png").exists())
        self.assertTrue((self.test_root / "results_binary" / "predictions" / "testA_1_prob_map.png").exists())
        self.assertTrue((self.test_root / "results_binary" / "predictions" / "testA_1_panel.png").exists())

    def test_04_4class_j_evaluation_runner(self):
        model = Dummy4ClassModel()
        device = torch.device("cpu")
        res = evaluate_4class_j_dataset(
            model=model,
            dataset_name="glas",
            device=device,
            data_dir=self.glas_dir,
            patch_size=256,
            stride=128,
            batch_size=2,
            save_dir=self.test_root / "results_4class",
        )
        self.assertEqual(res["summary"]["num_samples"], 1)
        self.assertIn("mean_dice", res["summary"])
        self.assertIn("mean_aji", res["summary"])
        self.assertTrue((self.test_root / "results_4class" / "predictions" / "testA_1_4class_map.png").exists())
        self.assertTrue((self.test_root / "results_4class" / "predictions" / "testA_1_pred_instances.png").exists())
        self.assertTrue((self.test_root / "results_4class" / "predictions" / "testA_1_pred_binary.png").exists())

    def test_05_flow_evaluation_runner(self):
        model = DummyFlowModel()
        device = torch.device("cpu")
        res = evaluate_flow_dataset(
            model=model,
            dataset_name="monuseg",
            device=device,
            data_dir=self.monuseg_dir,
            patch_size=256,
            stride=128,
            batch_size=2,
            save_dir=self.test_root / "results_flow",
        )
        self.assertEqual(res["summary"]["num_samples"], 1)
        self.assertIn("mean_dice", res["summary"])
        self.assertTrue((self.test_root / "results_flow" / "predictions" / "TCGA-01_pred_flow.png").exists())
        self.assertTrue((self.test_root / "results_flow" / "predictions" / "TCGA-01_pred_instances.png").exists())
        self.assertTrue((self.test_root / "results_flow" / "predictions" / "TCGA-01_prob_map.png").exists())

    def test_06_multitask_evaluation_runner(self):
        model = DummyMultitaskModel()
        device = torch.device("cpu")
        res = evaluate_multitask_dataset(
            model=model,
            device=device,
            datasets=["glas", "monuseg"],
            glas_data_dir=self.glas_dir,
            monuseg_data_dir=self.monuseg_dir,
            patch_size=256,
            stride=128,
            batch_size=2,
            save_dir=self.test_root / "results_multitask",
        )
        self.assertIn("glas", res)
        self.assertIn("monuseg", res)
        self.assertEqual(res["glas"]["summary"]["num_samples"], 1)
        self.assertEqual(res["monuseg"]["summary"]["num_samples"], 1)
        self.assertTrue((self.test_root / "results_multitask" / "multitask_summary.csv").exists())
        self.assertTrue((self.test_root / "results_multitask" / "glas" / "predictions" / "testA_1_4class_map.png").exists())
        self.assertTrue((self.test_root / "results_multitask" / "monuseg" / "predictions" / "TCGA-01_4class_map.png").exists())

    def test_07_phenotype_evaluation_runner(self):
        model = DummyPhenotypeModel()
        device = torch.device("cpu")
        res = evaluate_phenotype_dataset(
            model=model,
            dataset_name="monusac",
            device=device,
            data_dir=self.monusac_dir.parent,
            patch_size=256,
            stride=128,
            batch_size=2,
            save_dir=self.test_root / "results_pheno",
        )
        self.assertEqual(res["summary"]["num_samples"], 1)
        self.assertIn("mean_dice", res["summary"])
        self.assertTrue((self.test_root / "results_pheno" / "summary_metrics.csv").exists())
        self.assertTrue((self.test_root / "results_pheno" / "predictions" / "patient1_sample_1_pred_phenotypes.png").exists())
        self.assertTrue((self.test_root / "results_pheno" / "predictions" / "patient1_sample_1_class_epithelial.png").exists())
        self.assertTrue((self.test_root / "results_pheno" / "predictions" / "patient1_sample_1_monusac_panel.png").exists())

    def test_08_automatic_tnbc_evaluation_on_monuseg(self):
        # 1. Discover and load mock TNBC dataset
        tnbc_samples = discover_test_dataset("tnbc", data_dir=self.tnbc_dir)
        self.assertEqual(len(tnbc_samples), 1)
        self.assertEqual(tnbc_samples[0]["dataset"], "tnbc")
        img_t, mask_t, meta_t = load_test_sample(tnbc_samples[0])
        self.assertEqual(img_t.shape, (512, 512, 3))
        self.assertEqual(meta_t["gt_binary"].shape, (512, 512))
        self.assertGreaterEqual(meta_t["gt_instance"].max(), 2)

        # 2. Evaluate TNBC directly using 4-class evaluation runner
        model = Dummy4ClassModel()
        device = torch.device("cpu")
        res_tnbc = evaluate_4class_j_dataset(
            model=model,
            dataset_name="tnbc",
            device=device,
            data_dir=self.tnbc_dir,
            patch_size=256,
            stride=128,
            batch_size=2,
            save_dir=self.test_root / "results_tnbc",
            task_name="monuseg",
        )
        self.assertEqual(res_tnbc["summary"]["num_samples"], 1)
        self.assertIn("mean_aji_plus", res_tnbc["summary"])
        self.assertIn("mean_instance_dice", res_tnbc["summary"])
        self.assertTrue((self.test_root / "results_tnbc" / "summary_metrics.csv").exists())

        # 3. Multi-task evaluation with MoNuSeg and automatic TNBC cross-dataset trigger
        multi_model = DummyMultitaskModel()
        mt_res = evaluate_multitask_dataset(
            model=multi_model,
            device=device,
            datasets=["monuseg"],
            monuseg_data_dir=self.monuseg_dir,
            tnbc_data_dir=self.tnbc_dir,
            patch_size=256,
            stride=128,
            batch_size=2,
            save_dir=self.test_root / "results_mt_tnbc",
        )
        self.assertIn("monuseg", mt_res)
        self.assertIn("tnbc", mt_res)
        self.assertEqual(mt_res["tnbc"]["summary"]["num_samples"], 1)
        self.assertIn("mean_aji_plus", mt_res["tnbc"]["summary"])
        self.assertTrue((self.test_root / "results_mt_tnbc" / "tnbc" / "summary_metrics.csv").exists())
        self.assertTrue((self.test_root / "results_mt_tnbc" / "multitask_summary.csv").exists())

    def test_09_flow_to_instances_prob_thresholding(self):
        # Create a synthetic probability map with background noise (0.01 - 0.05) and a central circle (0.95)
        prob = np.full((100, 100), 0.02, dtype=np.float32)
        flow = np.zeros((2, 100, 100), dtype=np.float32)
        y, x = np.mgrid[:100, :100]
        fg_mask = ((y - 50)**2 + (x - 50)**2) <= 15**2
        prob[fg_mask] = 0.95

        # Inward synthetic flow pointing toward center (50, 50)
        flow[0][fg_mask] = -(x[fg_mask] - 50).astype(np.float32) / 15.0
        flow[1][fg_mask] = -(y[fg_mask] - 50).astype(np.float32) / 15.0

        inst = flow_to_instances(prob, flow, min_size=5)
        pred_bin = (inst > 0).astype(np.uint8)

        # Ensure background is strictly 0 and not full white foreground
        self.assertEqual(int(pred_bin[0, 0]), 0)
        self.assertEqual(int(pred_bin[99, 99]), 0)
        self.assertFalse(np.all(pred_bin == 1), "Prediction must not be full white foreground!")
        self.assertTrue(np.all(pred_bin[~fg_mask] == 0), "Background pixels must remain 0")
        self.assertTrue(np.any(pred_bin[fg_mask] == 1), "Foreground pixels must be detected")
        self.assertGreater(inst.max(), 0, "At least one instance should be detected")

    def test_10_flow_cut_touching_instances(self):
        # Create two touching circular nuclei that form a single connected component
        y, x = np.mgrid[:100, :100]
        mask1 = ((y - 50)**2 + (x - 38)**2) <= 12**2
        mask2 = ((y - 50)**2 + (x - 60)**2) <= 12**2
        binary_mask = (mask1 | mask2).astype(np.uint8)

        # Standard CCL without flow merges them into 1 single instance
        num_cc, _ = cv2.connectedComponents(binary_mask)
        self.assertEqual(num_cc, 2, "Touching nuclei should be a single merged component in raw binary mask")

        # Build inward flow field for both nuclei
        flow = np.zeros((2, 100, 100), dtype=np.float32)
        flow[0][mask1] = -(x[mask1] - 38).astype(np.float32) / 12.0
        flow[1][mask1] = -(y[mask1] - 50).astype(np.float32) / 12.0

        flow[0][mask2] = -(x[mask2] - 60).astype(np.float32) / 12.0
        flow[1][mask2] = -(y[mask2] - 50).astype(np.float32) / 12.0

        # Execute flow_cut approach
        inst = flow_to_instances(binary_mask, flow, method="flow_cut", min_size=5)

        # Verify separation into 2 distinct instances
        unique_labels = np.unique(inst[inst > 0])
        self.assertEqual(len(unique_labels), 2, "Flow cut should cleanly split the 2 touching nuclei into 2 instances")
        # Verify boundary reclamation (no pixel loss)
        self.assertEqual(np.count_nonzero(inst > 0), np.count_nonzero(binary_mask), "All boundary cut pixels must be reclaimed")
        self.assertTrue(np.all(inst[binary_mask == 0] == 0), "Background must remain 0")

    def test_11_medial_axis_skeleton_flow_glands_and_cells(self):
        # 1. Test on a non-convex gland with a central lumen (donut shape)
        y, x = np.mgrid[:100, :100]
        gland_mask = ((y - 50)**2 + (x - 50)**2 <= 35**2) & ((y - 50)**2 + (x - 50)**2 >= 15**2)
        _, fx_gland, fy_gland = compute_inside_distance_and_hv(gland_mask)

        # Inward flow must be strictly bounded to the gland tissue
        self.assertTrue(np.all(fx_gland[~gland_mask] == 0.0), "Background outside gland must be 0")
        self.assertTrue(np.all(fy_gland[~gland_mask] == 0.0), "Background outside gland must be 0")
        # Center lumen must also be 0
        lumen_mask = ((y - 50)**2 + (x - 50)**2 < 15**2)
        self.assertTrue(np.all(fx_gland[lumen_mask] == 0.0), "Lumen inside gland must be 0")
        self.assertTrue(np.all(fy_gland[lumen_mask] == 0.0), "Lumen inside gland must be 0")

        # Vectors must have combined joint 2D normalization (norm == 1 on interior pixels away from skeleton)
        gland_mag = np.sqrt(fx_gland**2 + fy_gland**2)
        self.assertTrue(np.all(gland_mag[gland_mask] <= 1.0001))
        self.assertGreater(float(np.mean(gland_mag[gland_mask])), 0.8)

        # 2. Test on a compact circular cell
        cell_mask = ((y - 50)**2 + (x - 50)**2 <= 16**2)
        _, fx_cell, fy_cell = compute_inside_distance_and_hv(cell_mask)
        self.assertTrue(np.all(fx_cell[~cell_mask] == 0.0))
        self.assertTrue(np.all(fy_cell[~cell_mask] == 0.0))
        cell_mag = np.sqrt(fx_cell**2 + fy_cell**2)
        self.assertTrue(np.all(cell_mag[cell_mask] <= 1.0001))
        self.assertGreater(float(np.mean(cell_mag[cell_mask])), 0.8)

    def test_12_flow_loss_msge_and_smoothness(self):
        loss_fn = FlowLoss(mse_weight=1.0, msge_weight=1.0, cosine_weight=0.5, bg_weight=0.5)

        # Create GT flow pointing inward to center
        y, x = np.mgrid[:64, :64]
        fg_np = ((y - 32)**2 + (x - 32)**2 <= 16**2)
        mask = torch.from_numpy(fg_np).float().unsqueeze(0).unsqueeze(0)
        gt_flow = torch.zeros((1, 2, 64, 64), dtype=torch.float32)
        gt_flow[0, 0][mask[0, 0] > 0] = torch.from_numpy(-(x[fg_np] - 32).astype(np.float32) / 16.0)
        gt_flow[0, 1][mask[0, 0] > 0] = torch.from_numpy(-(y[fg_np] - 32).astype(np.float32) / 16.0)

        # Case A: Perfect prediction
        loss_perfect = loss_fn(gt_flow, gt_flow, fg_mask=mask)
        self.assertAlmostEqual(float(loss_perfect.item()), 0.0, places=4)

        # Case B: Prediction with high-frequency noisy perturbation
        noisy_flow = gt_flow + torch.randn_like(gt_flow) * 0.2
        loss_noisy = loss_fn(noisy_flow, gt_flow, fg_mask=mask)
        self.assertGreater(float(loss_noisy.item()), float(loss_perfect.item()))

    def test_13_monuseg_remove_small_specs(self):
        """Verifies that for MoNuSeg, foreground predictions too small to be a nucleus are removed."""
        canvas = np.zeros((100, 100), dtype=np.uint8)
        # 1. Real cell nucleus (radius 8 -> area ~200 pixels)
        cv2.circle(canvas, (30, 30), 8, 1, -1)
        nucleus_area = int(np.sum(canvas))
        self.assertGreater(nucleus_area, 150)

        # 2. Add small specs (3 px, 8 px, 15 px) too small to be a nucleus
        cv2.circle(canvas, (75, 75), 1, 1, -1)   # ~5 px
        cv2.circle(canvas, (20, 80), 1, 1, -1)   # ~5 px
        cv2.circle(canvas, (80, 25), 2, 1, -1)   # ~13 px
        total_with_specs = int(np.sum(canvas))
        self.assertGreater(total_with_specs, nucleus_area)

        # MoNuSeg default min size is 30
        monuseg_min_size = resolve_min_instance_size("monuseg")
        self.assertEqual(monuseg_min_size, 30)

        # Test remove_small_specs
        clean_bin = remove_small_specs(canvas, min_size=monuseg_min_size)
        self.assertEqual(int(np.sum(clean_bin)), nucleus_area, "All small specs must be removed from binary prediction")
        num_clean, _ = cv2.connectedComponents(clean_bin)
        self.assertEqual(num_clean, 2, "Only background and the 1 true nucleus should remain")

        # Test binary_to_instances with monuseg min_size
        inst = binary_to_instances(canvas, min_size=monuseg_min_size)
        uids = np.unique(inst[inst > 0])
        self.assertEqual(len(uids), 1, "Only 1 instance (the real nucleus) should be formed")

        # Test filter_small_instances
        inst_dirty = binary_to_instances(canvas, min_size=1)
        self.assertEqual(len(np.unique(inst_dirty[inst_dirty > 0])), 4, "Dirty instances contain 4 components")
        inst_clean = filter_small_instances(inst_dirty, min_size=monuseg_min_size)
        self.assertEqual(len(np.unique(inst_clean[inst_clean > 0])), 1, "Filtered instances should contain only the nucleus")


if __name__ == "__main__":
    unittest.main()

