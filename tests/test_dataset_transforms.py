# tests/test_dataset_transforms.py
"""
Unit and Integration Tests for Torchvision v2 Transforms and Dataset Integration.
Verifies that:
  1. TorchvisionTrainTransform accurately handles positional and dictionary inputs.
  2. Masks remain discrete categorical integers (torch.int64) or float32 masks as appropriate.
  3. Image appearance transforms affect only the Image and preserve spatial alignment.
  4. MultiTaskSpatialAugmentor synchronously augments all multi-task targets.
  5. Single-task and multi-task datasets correctly incorporate get_train_transforms.
"""

import unittest
import torch
from torchvision import tv_tensors

from datasets.transforms import (
    TorchvisionTrainTransform,
    TorchvisionTestTransform,
    get_train_transforms,
    get_test_transforms,
)
from datasets.multitask_augment import MultiTaskSpatialAugmentor


class TestTorchvisionTransforms(unittest.TestCase):
    def test_train_transform_positional(self):
        """Tests positional call with (image, target_4class, binary_mask, sdf)."""
        transform = TorchvisionTrainTransform(
            p_hflip=1.0,  # force flip to test spatial transform
            p_vflip=0.0,
            p_rot90=0.0,
            p_affine=0.0,
            p_elastic=0.0,
            p_jitter=0.0,
        )

        img = torch.zeros(3, 64, 64, dtype=torch.float32)
        img[:, :, :32] = 1.0  # left half is 1.0, right half is 0.0

        target_4class = torch.zeros(64, 64, dtype=torch.int64)
        target_4class[:, :32] = 2  # left half is class 2

        binary_mask = torch.zeros(1, 64, 64, dtype=torch.float32)
        binary_mask[:, :, :32] = 1.0

        sdf = torch.zeros(1, 64, 64, dtype=torch.float32)
        sdf[:, :, :32] = -1.5

        out_img, out_t4, out_bm, out_sdf = transform(img, target_4class, binary_mask, sdf)

        # Assert correct tensor dtypes
        self.assertEqual(out_img.dtype, torch.float32)
        self.assertEqual(out_t4.dtype, torch.int64)
        self.assertEqual(out_bm.dtype, torch.float32)
        self.assertEqual(out_sdf.dtype, torch.float32)

        # Assert correct shapes
        self.assertEqual(out_img.shape, (3, 64, 64))
        self.assertEqual(out_t4.shape, (64, 64))
        self.assertEqual(out_bm.shape, (1, 64, 64))
        self.assertEqual(out_sdf.shape, (1, 64, 64))

        # Because p_hflip = 1.0, right half should now be active
        self.assertTrue((out_img[:, :, 32:] == 1.0).all())
        self.assertTrue((out_t4[:, 32:] == 2).all())
        self.assertTrue((out_bm[:, :, 32:] == 1.0).all())
        self.assertTrue((out_sdf[:, :, 32:] == -1.5).all())

    def test_train_transform_dict(self):
        """Tests dictionary call with all multi-task targets."""
        transform = get_train_transforms(p_hflip=0.5, p_vflip=0.5, p_jitter=0.2)

        sample = {
            "image": torch.rand(3, 64, 64, dtype=torch.float32),
            "binary_mask": torch.randint(0, 2, (1, 64, 64)).float(),
            "target_4class": torch.randint(0, 4, (64, 64)).long(),
            "class_map": torch.randint(0, 5, (64, 64)).long(),
            "sdf": torch.randn(1, 64, 64, dtype=torch.float32),
            "task": "monusac",
        }

        augmented = transform(sample)

        self.assertEqual(augmented["image"].dtype, torch.float32)
        self.assertEqual(augmented["binary_mask"].dtype, torch.float32)
        self.assertEqual(augmented["target_4class"].dtype, torch.int64)
        self.assertEqual(augmented["class_map"].dtype, torch.int64)
        self.assertEqual(augmented["sdf"].dtype, torch.float32)
        self.assertEqual(augmented["task"], "monusac")

        # Values should remain within valid bounds
        self.assertTrue((augmented["image"] >= 0.0).all() and (augmented["image"] <= 1.0).all())
        self.assertTrue((augmented["target_4class"] >= 0).all() and (augmented["target_4class"] <= 3).all())
        self.assertTrue((augmented["class_map"] >= 0).all() and (augmented["class_map"] <= 4).all())

    def test_multitask_spatial_augmentor(self):
        """Tests MultiTaskSpatialAugmentor wrapper around torchvision v2."""
        augmentor = MultiTaskSpatialAugmentor(p_hflip=0.5, p_vflip=0.5, color_jitter=True)

        sample = {
            "image": torch.rand(3, 64, 64, dtype=torch.float32),
            "binary_mask": torch.randint(0, 2, (1, 64, 64)).float(),
            "mask": torch.randint(0, 2, (1, 64, 64)).float(),
            "target_4class": torch.randint(0, 4, (64, 64)).long(),
            "class_map": torch.randint(0, 5, (64, 64)).long(),
            "task_id": 2,
        }

        out = augmentor(sample)
        self.assertEqual(out["image"].dtype, torch.float32)
        self.assertEqual(out["binary_mask"].dtype, torch.float32)
        self.assertEqual(out["mask"].dtype, torch.float32)
        self.assertEqual(out["target_4class"].dtype, torch.int64)
        self.assertEqual(out["class_map"].dtype, torch.int64)
        self.assertEqual(out["task_id"], 2)

    def test_test_transforms_deterministic(self):
        """Tests deterministic test transforms."""
        test_tf = get_test_transforms()

        # Positional
        img = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
        mask = torch.randint(0, 2, (1, 64, 64)).float()
        out_img, out_mask = test_tf(img, mask)

        self.assertEqual(out_img.dtype, torch.float32)
        self.assertTrue((out_img >= 0.0).all() and (out_img <= 1.0).all())
        self.assertTrue(torch.equal(out_mask, mask))

        # Dict
        sample = {"image": img, "binary_mask": mask}
        out_sample = test_tf(sample)
        self.assertEqual(out_sample["image"].dtype, torch.float32)
        self.assertTrue((out_sample["image"] >= 0.0).all() and (out_sample["image"] <= 1.0).all())

    def test_all_datasets_and_collate_provide_sdf(self):
        """Tests that all dataset classes and collate function provide the SDF map for topology loss."""
        import tempfile
        import shutil
        from pathlib import Path
        import numpy as np
        from datasets.dataset_binary import BinarySegmentationDataset
        from datasets.dataset_4class_j import JReg4ClassDataset
        from datasets.dataset_flow import FlowRegressionDataset
        from datasets.dataset_phenotype import PhenotypeClassificationDataset
        from datasets.multitask_collate import MultiTaskCollateFn
        from losses.Loss import TaskSpecificLoss

        temp_dir = Path(tempfile.mkdtemp())
        try:
            (temp_dir / "images").mkdir()
            (temp_dir / "binary_masks").mkdir()
            (temp_dir / "targets_4class").mkdir()
            (temp_dir / "class_maps").mkdir()
            (temp_dir / "hv_maps").mkdir()
            (temp_dir / "sdfs").mkdir()

            # Create synthetic 64x64 sample
            np.save(temp_dir / "images" / "p0.npy", np.zeros((64, 64, 3), dtype=np.uint8))
            np.save(temp_dir / "binary_masks" / "p0.npy", np.zeros((64, 64), dtype=np.uint8))
            np.save(temp_dir / "targets_4class" / "p0.npy", np.zeros((64, 64), dtype=np.int64))
            np.save(temp_dir / "class_maps" / "p0.npy", np.zeros((64, 64), dtype=np.int64))
            np.save(temp_dir / "hv_maps" / "p0.npy", np.zeros((2, 64, 64), dtype=np.float32))
            np.save(temp_dir / "sdfs" / "p0.npy", np.ones((64, 64), dtype=np.float32) * 5.0)

            # 1. Binary Dataset
            ds_bin = BinarySegmentationDataset(temp_dir, augment=False)
            s_bin = ds_bin[0]
            self.assertIn("sdf", s_bin)
            self.assertEqual(s_bin["sdf"].shape, (1, 64, 64))
            self.assertEqual(s_bin["sdf"].dtype, torch.float32)

            # 2. 4-Class J Dataset
            ds_4c = JReg4ClassDataset(temp_dir, augment=False)
            s_4c = ds_4c[0]
            self.assertIn("sdf", s_4c)
            self.assertEqual(s_4c["sdf"].shape, (1, 64, 64))
            self.assertEqual(s_4c["sdf"].dtype, torch.float32)

            # 3. Flow Dataset
            ds_flow = FlowRegressionDataset(temp_dir, augment=False)
            s_flow = ds_flow[0]
            self.assertIn("sdf", s_flow)
            self.assertEqual(s_flow["sdf"].shape, (1, 64, 64))
            self.assertEqual(s_flow["sdf"].dtype, torch.float32)

            # 4. Phenotype Dataset
            ds_pheno = PhenotypeClassificationDataset(temp_dir, augment=False)
            s_pheno = ds_pheno[0]
            self.assertIn("sdf", s_pheno)
            self.assertEqual(s_pheno["sdf"].shape, (1, 64, 64))
            self.assertEqual(s_pheno["sdf"].dtype, torch.float32)

            # 5. MultiTaskCollateFn
            collate_fn = MultiTaskCollateFn()
            batch = collate_fn([s_bin, s_4c, s_flow, s_pheno])
            self.assertIn("sdf", batch)
            self.assertEqual(batch["sdf"].shape, (4, 1, 64, 64))
            self.assertEqual(batch["sdf"].dtype, torch.float32)

            # 6. Usage with Topology Loss
            loss_fn = TaskSpecificLoss(bce_weight=1.0, topo_weight=0.5)
            logits = torch.randn(4, 1, 64, 64)
            loss, logs = loss_fn(logits, batch["binary_mask"], sdf=batch["sdf"])
            self.assertTrue(torch.isfinite(loss))
            self.assertIn("topology", logs)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
