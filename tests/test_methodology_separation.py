# tests/test_methodology_separation.py
"""
Comprehensive Integration Tests for the Separated Training Methodologies:
  1. Binary Segmentation (BinarySegmentationModel + BinaryTrainer)
  2. 4-Class J-Reg (JReg4ClassModel + JReg4ClassTrainer)
  3. Flow / HV Regression (FlowRegressionModel + FlowTrainer)
  4. Phenotype Classification (PhenotypeClassificationModel + PhenotypeTrainer)
  5. Multi-Task Learning (MultiTaskSharedModel + MultiTaskTrainer)
"""

import unittest
import tempfile
import shutil
from pathlib import Path
import yaml
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from models.models_binary import BinarySegmentationModel
from models.models_4class_j import JReg4ClassModel
from models.models_flow import FlowRegressionModel
from models.models_phenotype import PhenotypeClassificationModel
from models.models_multitask import MultiTaskSharedModel

from training.trainer_binary import BinaryTrainer
from training.trainer_4class_j import JReg4ClassTrainer
from training.trainer_flow import FlowTrainer
from training.trainer_phenotype import PhenotypeTrainer
from training.trainer_multitask import MultiTaskTrainer

from losses.Loss import TaskSpecificLoss, MultiTaskLoss


class TestMethodologySeparation(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_binary_methodology(self):
        """Tests binary model forward pass and 1 training step."""
        model = BinarySegmentationModel(
            encoder_channels=(16, 32, 32, 64),
            decoder_channels=(64, 32, 32, 16),
            skip_channels=(32, 32, 16),
            embed_dim=32,
        ).to(self.device)

        criterion = TaskSpecificLoss(bce_weight=1.0, dice_weight=1.0).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        dummy_batch = [
            {
                "image": torch.randn(2, 3, 64, 64),
                "binary_mask": torch.randint(0, 2, (2, 1, 64, 64)).float(),
            }
        ]

        cfg = {"training": {"epochs": 1, "gradient_accumulation_steps": 1}}
        trainer = BinaryTrainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=dummy_batch,
            device=self.device,
            config=cfg,
            exp_dir=self.temp_dir,
        )

        metrics = trainer.train_epoch(1)
        self.assertIn("loss", metrics)
        self.assertIn("dice", metrics)
        self.assertIn("loss_bce", metrics)
        self.assertIn("loss_dice", metrics)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))

    def test_4class_j_methodology(self):
        """Tests 4-class J-reg model forward pass and 1 training step."""
        model = JReg4ClassModel(
            encoder_channels=(16, 32, 32, 64),
            decoder_channels=(64, 32, 32, 16),
            skip_channels=(32, 32, 16),
            embed_dim=32,
        ).to(self.device)

        criterion = TaskSpecificLoss(ce_weight=1.0, dice_weight=1.0, j_reg_weight=1.0).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        dummy_batch = [
            {
                "image": torch.randn(2, 3, 64, 64),
                "target_4class": torch.randint(0, 4, (2, 64, 64)).long(),
                "binary_mask": torch.randint(0, 2, (2, 1, 64, 64)).float(),
                "sdf": torch.randn(2, 1, 64, 64),
            }
        ]

        cfg = {"training": {"epochs": 1, "gradient_accumulation_steps": 1}}
        trainer = JReg4ClassTrainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=dummy_batch,
            device=self.device,
            config=cfg,
            exp_dir=self.temp_dir,
        )

        metrics = trainer.train_epoch(1)
        self.assertIn("loss", metrics)
        self.assertIn("dice", metrics)
        self.assertIn("loss_ce", metrics)
        self.assertIn("loss_j_reg", metrics)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))

    def test_flow_methodology(self):
        """Tests flow regression model forward pass and 1 training step."""
        model = FlowRegressionModel(
            encoder_channels=(16, 32, 32, 64),
            decoder_channels=(64, 32, 32, 16),
            skip_channels=(32, 32, 16),
            embed_dim=32,
        ).to(self.device)

        criterion = TaskSpecificLoss(bce_weight=1.0, dice_weight=1.0, flow_weight=1.0).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        dummy_batch = [
            {
                "image": torch.randn(2, 3, 64, 64),
                "binary_mask": torch.randint(0, 2, (2, 1, 64, 64)).float(),
                "hv_map": torch.randn(2, 2, 64, 64),
            }
        ]

        cfg = {"training": {"epochs": 1, "gradient_accumulation_steps": 1}}
        trainer = FlowTrainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=dummy_batch,
            device=self.device,
            config=cfg,
            exp_dir=self.temp_dir,
        )

        metrics = trainer.train_epoch(1)
        self.assertIn("loss", metrics)
        self.assertIn("dice", metrics)
        self.assertIn("loss_bce", metrics)
        self.assertIn("loss_flow", metrics)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))

    def test_phenotype_methodology(self):
        """Tests phenotype classification model forward pass and 1 training step."""
        model = PhenotypeClassificationModel(
            encoder_channels=(16, 32, 32, 64),
            decoder_channels=(64, 32, 32, 16),
            skip_channels=(32, 32, 16),
            embed_dim=32,
        ).to(self.device)

        criterion = TaskSpecificLoss(ce_weight=1.0, dice_weight=1.0, class_ce_weight=1.0).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        dummy_batch = [
            {
                "image": torch.randn(2, 3, 64, 64),
                "binary_mask": torch.randint(0, 2, (2, 1, 64, 64)).float(),
                "target_4class": torch.randint(0, 4, (2, 64, 64)).long(),
                "class_map": torch.randint(0, 5, (2, 64, 64)).long(),
            }
        ]

        cfg = {"training": {"epochs": 1, "gradient_accumulation_steps": 1}}
        trainer = PhenotypeTrainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=dummy_batch,
            device=self.device,
            config=cfg,
            exp_dir=self.temp_dir,
        )

        metrics = trainer.train_epoch(1)
        self.assertIn("loss", metrics)
        self.assertIn("dice", metrics)
        self.assertIn("cls_acc", metrics)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))


if __name__ == "__main__":
    unittest.main()

