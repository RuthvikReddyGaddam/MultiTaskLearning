# tests/test_dataset_creation_contracts.py
"""
Unit and Integration Tests for Ground Truth Creation Contracts in create_datasets/utils.py.
Verifies:
  1. J3 target: bg (0), fg (1), and touching regions between cells (2), without full instance boundary.
  2. J4 target: bg (0), fg (1), touching (2), and bottom-hat gap (3), with strict mutual exclusivity.
  3. Instance SDF: strictly negative (< 0) inside foreground, strictly positive (> 0) in background, exactly zero (= 0.0) on boundary.
  4. Omnipose flow method: Poisson smoothing approximation instead of raw distance transform gradients.
  5. Binary masks stored as instance masks and binarized on-the-fly for loss calculation.
"""

import unittest
import numpy as np
import cv2
import torch
import tempfile
from pathlib import Path
import shutil

from create_datasets.utils import (
    compute_3class_target,
    compute_4class_target,
    compute_instance_sdf,
    compute_instance_boundary_maps,
    compute_inside_distance_and_hv,
    compute_hv_maps,
    save_patch,
)
from utils.flow_postprocessing import (
    flow_directional_cut_instances,
    flow_marching_instances,
)


class TestDatasetCreationContracts(unittest.TestCase):
    def setUp(self):
        # Create a synthetic 100x100 canvas with:
        # - Instance 1: circle at (25, 25), r=15 (isolated)
        # - Instance 2: circle at (70, 40), r=15
        # - Instance 3: circle at (70, 65), r=15 (touches Instance 2 directly)
        # - Instance 4: circle at (25, 75), r=12 (close to Instance 1, with narrow gap)
        self.mask = np.zeros((100, 100), dtype=np.int32)
        cv2.circle(self.mask, (25, 25), 14, 1, -1)
        cv2.circle(self.mask, (70, 38), 14, 2, -1)
        cv2.circle(self.mask, (70, 62), 14, 3, -1)
        cv2.circle(self.mask, (25, 58), 14, 4, -1)
        # Verify instance 2 and instance 3 touch
        self.assertTrue(np.any((self.mask == 2) & (cv2.dilate((self.mask == 3).astype(np.uint8), np.ones((3, 3))) > 0)))

    def test_j3_target_touching_only(self):
        """J3 target should consist of bg, fg, and touching regions between cells, NOT full perimeter."""
        # Test on single isolated cell
        isolated_mask = np.zeros((60, 60), dtype=np.int32)
        cv2.circle(isolated_mask, (30, 30), 15, 1, -1)
        j3_iso = compute_3class_target(isolated_mask, se1_radius=0)
        
        # Isolated cell must NOT have touching class 2 anywhere
        self.assertEqual(int((j3_iso == 2).sum()), 0, "Isolated cell should have zero touching pixels in J3")
        self.assertTrue((j3_iso[isolated_mask == 1] == 1).all(), "Isolated cell interior should be entirely class 1")
        self.assertTrue((j3_iso[isolated_mask == 0] == 0).all(), "Background should be entirely class 0")

        # Test on touching cells (instance 2 and 3)
        j3 = compute_3class_target(self.mask, se1_radius=0)
        self.assertIn(0, np.unique(j3))
        self.assertIn(1, np.unique(j3))
        self.assertIn(2, np.unique(j3))
        # Touching pixels must exist where instances 2 and 3 touch
        self.assertGreater((j3 == 2).sum(), 0, "Touching cells must produce touching pixels in J3")
        # Every pixel belongs to {0, 1, 2}
        self.assertTrue(np.isin(j3, [0, 1, 2]).all())

    def test_j4_target_mutual_exclusivity(self):
        """J4 target must compute bg (0), fg (1), touching (2), and JCell gap (3) with strict mutual exclusivity."""
        j4 = compute_4class_target(
            self.mask,
            se1_radius=0,
            se2_radius=7,
        )
        classes = set(np.unique(j4))
        self.assertTrue(classes.issubset({0, 1, 2, 3}))
        self.assertEqual(j4.shape, (100, 100))

        # Check that each class is non-empty on this multi-cell image
        self.assertGreater((j4 == 0).sum(), 0, "Background must be present")
        self.assertGreater((j4 == 1).sum(), 0, "Foreground/interior must be present")
        self.assertGreater((j4 == 2).sum(), 0, "Touching region must be present")
        self.assertGreater((j4 == 3).sum(), 0, "Bottom-hat gap must be present")

        # Strict mutual exclusivity check: the four masks partition the entire canvas
        h, w = self.mask.shape
        bg_count = int((j4 == 0).sum())
        fg_count = int((j4 == 1).sum())
        touch_count = int((j4 == 2).sum())
        gap_count = int((j4 == 3).sum())
        self.assertEqual(bg_count + fg_count + touch_count + gap_count, h * w)

        # Touching pixels must strictly be inside foreground (mask > 0)
        self.assertTrue((self.mask[j4 == 2] > 0).all(), "Touching pixels must reside inside foreground cells")
        # Gap pixels must strictly be in background (mask == 0)
        self.assertTrue((self.mask[j4 == 3] == 0).all(), "Gap pixels must reside in background crevices")

    def test_instance_sdf_signs(self):
        """
        Instance SDF should have:
          - Positive (> 0) values on background and cleaved touching seams
          - Zero (0.0) on cleaved instance boundaries
          - Strictly negative (< 0) in instance interior cores
        """
        sdf = compute_instance_sdf(self.mask)
        self.assertEqual(sdf.shape, self.mask.shape)

        # Detect touching seam between distinct instances
        h, w = self.mask.shape
        touching_seam = np.zeros((h, w), dtype=bool)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted = np.pad(self.mask, ((max(0, dy), max(0, -dy)), (max(0, dx), max(0, -dx))), mode="constant")
            nbr = shifted[max(0, -dy):max(0, -dy) + h, max(0, -dx):max(0, -dx) + w]
            touching_seam |= (self.mask > 0) & (nbr > 0) & (self.mask != nbr)

        # Cleaved touching seams must have positive SDF (> 0) to penalize touching behavior
        if np.any(touching_seam):
            self.assertTrue((sdf[touching_seam] > 0.0).all(), "Cleaved touching seam must have strictly positive SDF")

        # Cleaved instances
        cleaved = self.mask.copy()
        cleaved[touching_seam] = 0

        # Exact boundary check on cleaved instances
        kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        slices = [cleaved == uid for uid in np.unique(cleaved) if uid > 0]
        boundary = np.zeros(self.mask.shape, dtype=bool)
        for obj in slices:
            eroded = cv2.erode(obj.astype(np.uint8), kernel, iterations=1)
            boundary |= (obj & (eroded == 0))

        # 1. Border pixels must be exactly 0.0
        self.assertTrue((sdf[boundary] == 0.0).all(), "SDF on instance boundary must be strictly 0.0")

        # 2. Interior pixels must be strictly negative (< 0.0)
        interior = (cleaved > 0) & (~boundary)
        if np.any(interior):
            self.assertTrue((sdf[interior] < 0.0).all(), "SDF inside foreground interior must be strictly < 0.0")

        # 3. Background exterior pixels must be strictly positive (> 0.0)
        bg = (self.mask == 0)
        self.assertTrue((sdf[bg] > 0.0).all(), "SDF in background exterior must be strictly > 0.0")

    def test_omnipose_hv_flow(self):
        """HV gradient flow maps should use Omnipose flow with normalized vectors inside instances."""
        dist_map, gx, gy = compute_inside_distance_and_hv(
            self.mask,
            pad=1,
            per_instance=True,
            smooth=False,
            normalize=True,
        )
        self.assertEqual(gx.shape, (100, 100))
        self.assertEqual(gy.shape, (100, 100))
        self.assertEqual(dist_map.shape, (100, 100))

        # Flow outside instances must be zero
        bg = self.mask == 0
        self.assertTrue((gx[bg] == 0.0).all(), "Flow gx outside instances must be 0.0")
        self.assertTrue((gy[bg] == 0.0).all(), "Flow gy outside instances must be 0.0")

        # Inside instances, flow must be within [-1.0, 1.0] and non-zero
        fg = self.mask > 0
        self.assertTrue((gx[fg] >= -1.0).all() and (gx[fg] <= 1.0).all())
        self.assertTrue((gy[fg] >= -1.0).all() and (gy[fg] <= 1.0).all())
        self.assertGreater(float(np.abs(gx[fg]).max()), 0.5)
        self.assertGreater(float(np.abs(gy[fg]).max()), 0.5)

        # Verify compute_hv_maps returns shape [2, H, W]
        hv_stacked = compute_hv_maps(
            self.mask,
            pad=1,
            per_instance=True,
            smooth=False,
            normalize=True,
        )
        self.assertEqual(hv_stacked.shape, (2, 100, 100))
        self.assertTrue(np.all(np.isfinite(hv_stacked)))
        self.assertTrue(np.all(np.abs(hv_stacked) <= 1.0001))

    def test_binary_masks_saved_as_instance_masks(self):
        """Binary masks directory should save instance masks with IDs intact for on-the-fly binarization."""
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            dirs = {
                "images": tmp_dir / "images",
                "instance_masks": tmp_dir / "instance_masks",
                "binary_masks": tmp_dir / "binary_masks",
            }
            for d in dirs.values():
                d.mkdir(parents=True, exist_ok=True)

            img = np.zeros((32, 32, 3), dtype=np.uint8)
            inst_m = np.zeros((32, 32), dtype=np.int32)
            inst_m[5:15, 5:15] = 1
            inst_m[18:28, 18:28] = 2

            save_patch(dirs, "patch_0", img, inst_m)

            saved_bin = np.load(dirs["binary_masks"] / "patch_0.npy")
            # Instance IDs must be preserved (not flattened to binary 0/1)
            self.assertEqual(set(np.unique(saved_bin)), {0, 1, 2})

            # On-the-fly binarization for loss calculation
            bin_tensor = (torch.from_numpy(saved_bin) > 0).float()
            self.assertEqual(set(bin_tensor.unique().tolist()), {0.0, 1.0})
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_isolated_instance_zero_splitting(self):
        """Verifies that an isolated nucleus/gland is strictly preserved as 1 instance (0% splitting rate)."""
        # Ellipse instance
        e_mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.ellipse(e_mask, (32, 32), (18, 9), 35, 0, 360, 1, -1)
        _, fx, fy = compute_inside_distance_and_hv(
            e_mask == 1,
            pad=1,
            per_instance=True,
            smooth=False,
            normalize=True,
        )
        flow = np.stack([fx, fy], axis=0)

        res_cut = flow_directional_cut_instances(e_mask, flow)
        self.assertEqual(len(np.unique(res_cut)) - 1, 1, "Directional cut must not split isolated ellipse")

        res_marching = flow_marching_instances(e_mask, flow)
        self.assertEqual(len(np.unique(res_marching)) - 1, 1, "Flow marching must not split isolated ellipse")

    def test_touching_instances_separation(self):
        """Verifies that touching instances are cleanly separated by flow post-processing."""
        touch_mask = np.zeros((64, 64), dtype=np.int32)
        cv2.circle(touch_mask, (22, 32), 14, 1, -1)
        cv2.circle(touch_mask, (42, 32), 14, 2, -1)

        _, fx, fy = compute_inside_distance_and_hv(
            touch_mask,
            pad=1,
            per_instance=True,
            smooth=False,
            normalize=True,
        )
        flow_touch = np.stack([fx, fy], axis=0).astype(np.float32)

        bin_touch = (touch_mask > 0).astype(np.uint8)
        res_cut = flow_directional_cut_instances(bin_touch, flow_touch)
        self.assertEqual(len(np.unique(res_cut)) - 1, 2, "Directional cut must separate touching instances")

        res_marching = flow_marching_instances(bin_touch, flow_touch)
        self.assertEqual(len(np.unique(res_marching)) - 1, 2, "Flow marching must separate touching instances")


    def test_instance_boundary_maps(self):
        """Test per-instance boundary ground truth map computation."""
        # 1. 2D single-channel instance mask
        bm = compute_instance_boundary_maps(self.mask, thickness=1)
        self.assertEqual(bm.shape, self.mask.shape)
        self.assertEqual(bm.dtype, np.uint8)
        self.assertTrue(set(np.unique(bm)).issubset({0, 1}))

        # Boundaries must be strictly within foreground instances
        self.assertTrue(np.all((bm == 1) <= (self.mask > 0)))

        # Touching boundary between instance 2 and 3: both instances must contribute boundary pixels at the interface
        b2 = (bm == 1) & (self.mask == 2)
        b3 = (bm == 1) & (self.mask == 3)
        self.assertTrue(np.any(b2), "Instance 2 must have boundary pixels")
        self.assertTrue(np.any(b3), "Instance 3 must have boundary pixels")

        # 2. 4-channel MoNuSAC instance mask
        mask_4ch = np.zeros((4, 60, 60), dtype=np.int32)
        cv2.circle(mask_4ch[0], (20, 20), 10, 1, -1)
        cv2.circle(mask_4ch[1], (40, 40), 10, 1, -1)
        bm_4ch = compute_instance_boundary_maps(mask_4ch, thickness=1)
        self.assertEqual(bm_4ch.shape, (4, 60, 60))
        self.assertTrue(np.any(bm_4ch[0] == 1))
        self.assertTrue(np.any(bm_4ch[1] == 1))
        self.assertEqual(int(bm_4ch[2].sum()), 0)
        self.assertEqual(int(bm_4ch[3].sum()), 0)


if __name__ == "__main__":
    unittest.main()

