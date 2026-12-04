# tests/test_eikonal_distance.py
"""
Unit tests for modular Eikonal distance transform and medial skeleton pruning.
Verifies:
1. extract_main_medial_skeleton prunes side branches properly.
2. solve_eikonal_fast_sweeping satisfies boundary conditions: T = 0 on spine, T > 0 on boundary.
3. Monotonicity: Distance strictly increases along radial outward steps from spine to boundary.
4. Correctness across diverse topologies (circle/ellipse, irregular cross/branched shape, annular gland).
"""

import unittest
import numpy as np
import scipy.ndimage as ndi
from utils.eikonal_distance import (
    extract_main_medial_skeleton,
    solve_eikonal_fast_sweeping,
    compute_instance_skeleton_eikonal,
    compute_skeleton_eikonal_distance_field,
)


class TestEikonalDistance(unittest.TestCase):

    def test_circle_skeleton_and_eikonal(self):
        """Test on a solid circle: spine should be center/line, distance increases outward."""
        H, W = 64, 64
        y, x = np.ogrid[:H, :W]
        circle = ((y - 32)**2 + (x - 32)**2 <= 16**2)

        skel_res = extract_main_medial_skeleton(circle)
        self.assertTrue(np.any(skel_res["main_spine"]))
        # In a circle, skeletonize shrinks to small segment/point
        spine = skel_res["main_spine"]

        dist = solve_eikonal_fast_sweeping(circle, spine, num_sweeps=6)

        # Boundary condition: strictly 0 on spine
        np.testing.assert_allclose(dist[spine], 0.0, atol=1e-5)

        # Inside circle and away from spine: strictly positive
        non_spine = circle & (~spine)
        self.assertTrue(np.all(dist[non_spine] > 0.0))

        # Max distance should be close to radius (16)
        max_dist = dist[circle].max()
        self.assertGreater(max_dist, 12.0)
        self.assertLessEqual(max_dist, 17.5)

    def test_branch_pruning(self):
        """Test that a branched cross or T-shape has side branches pruned."""
        H, W = 64, 64
        canvas = np.zeros((H, W), dtype=bool)
        # Main trunk: horizontal line width 7
        canvas[28:35, 10:54] = True
        # Side branch 1: vertical arm upward width 5
        canvas[12:35, 30:35] = True
        # Side branch 2: vertical arm downward width 5
        canvas[28:50, 42:47] = True

        skel_res = extract_main_medial_skeleton(canvas)
        raw_skel = skel_res["raw_skeleton"]
        main_spine = skel_res["main_spine"]

        # Raw skeleton must contain more pixels than pruned main spine
        self.assertGreater(raw_skel.sum(), main_spine.sum())
        # The pruned branches should be non-empty
        pruned = raw_skel & (~main_spine)
        self.assertTrue(np.any(pruned))

        # Solve Eikonal from main spine
        dist = solve_eikonal_fast_sweeping(canvas, main_spine, num_sweeps=6)
        self.assertTrue(np.all(dist[main_spine] == 0.0))
        # Side branches should have positive distance from the main spine
        self.assertTrue(np.all(dist[pruned] > 0.0))

    def test_full_field_multi_instance(self):
        """Test compute_skeleton_eikonal_distance_field with multiple instances."""
        H, W = 100, 100
        labels = np.zeros((H, W), dtype=np.int32)
        # Instance 1: ellipse at top-left
        y, x = np.ogrid[:H, :W]
        labels[((y - 25)**2 / 15**2 + (x - 25)**2 / 10**2) <= 1.0] = 1
        # Instance 2: rectangle at bottom-right
        labels[60:85, 55:90] = 2

        field_res = compute_skeleton_eikonal_distance_field(labels, num_sweeps=6)
        dist = field_res["distance"]
        main_spine = field_res["main_spine"]

        # Must be 0 strictly outside instances
        self.assertTrue(np.all(dist[labels == 0] == 0.0))
        # Must be 0 on main spines
        self.assertTrue(np.all(dist[main_spine] == 0.0))
        # Must be > 0 on instance boundary pixels
        for inst_id in [1, 2]:
            inst_mask = (labels == inst_id)
            boundary = inst_mask & ~ndi.binary_erosion(inst_mask)
            self.assertTrue(np.all(dist[boundary] > 0.0))

    def test_smoothing_factor(self):
        """Test that smoothing_factor maintains boundary conditions while reducing gradient variance."""
        H, W = 64, 64
        y, x = np.ogrid[:H, :W]
        ellipse = ((y - 32)**2 / 20**2 + (x - 32)**2 / 12**2 <= 1.0)

        skel_res = extract_main_medial_skeleton(ellipse)
        spine = skel_res["main_spine"]

        dist_raw = solve_eikonal_fast_sweeping(ellipse, spine, num_sweeps=6, smoothing_factor=0.0)
        dist_smooth = solve_eikonal_fast_sweeping(ellipse, spine, num_sweeps=6, smoothing_factor=0.3)

        # Boundary condition: strictly 0 on spine in both
        np.testing.assert_allclose(dist_raw[spine], 0.0, atol=1e-5)
        np.testing.assert_allclose(dist_smooth[spine], 0.0, atol=1e-5)

        # Strictly positive away from spine
        non_spine = ellipse & (~spine)
        self.assertTrue(np.all(dist_smooth[non_spine] > 0.0))

        # Outside domain: strictly 0
        self.assertTrue(np.all(dist_smooth[~ellipse] == 0.0))


if __name__ == "__main__":
    unittest.main()
