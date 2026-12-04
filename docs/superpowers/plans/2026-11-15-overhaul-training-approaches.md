# Overhaul & Separation by Training Approach Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

---

## 1. User Review Required

> [!IMPORTANT]
> **Complete Overhaul & Elimination of Legacy Files**:
> - We will replace monolithic dataset loaders (`glas_dataset.py`, `monuseg_dataset.py`, `monusac_dataset.py`, `dataloader.py`, `single_task_dataloader.py`) with explicit, single-purpose dataset scripts per training approach.
> - We will replace dataset-specific trainers (`trainer_glas.py`, `trainer_monuseg.py`, `trainer_monusac.py`, `trainer.py`) with dedicated trainers per training methodology (`trainer_binary.py`, `trainer_4class_j.py`, `trainer_flow.py`, `trainer_phenotype.py`, `trainer_multitask.py`).
> - We will create dedicated model architecture wrappers per methodology (`models_binary.py`, `models_4class_j.py`, `models_flow.py`, `models_phenotype.py`, `models_multitask.py`).
> - Every configuration file will be updated to include unified `training` and `test` specifications, along with standalone test configuration files for sliding-window evaluation.

---

## 2. Architecture & File Structure Mapping

The repository will be structured cleanly across the 5 training methodologies:

```
├── configs/
│   ├── binary/
│   │   ├── glas_binary.yaml           (train + test config)
│   │   ├── monuseg_binary.yaml        (train + test config)
│   │   └── monusac_binary.yaml        (train + test config)
│   ├── 4class_j/
│   │   ├── glas_4class_j.yaml         (train + test config)
│   │   ├── monuseg_4class_j.yaml      (train + test config)
│   │   └── monusac_4class_j.yaml      (train + test config)
│   ├── flow/
│   │   ├── monuseg_flow.yaml          (train + test config)
│   │   └── glas_flow.yaml             (train + test config)
│   ├── phenotype/
│   │   └── monusac_phenotype.yaml     (train + test config)
│   └── multitask/
│       ├── multitask_sdenet_512.yaml  (train + test config)
│       ├── multitask_msda_512.yaml    (train + test config)
│       ├── multitask_swin_512.yaml    (train + test config)
│       └── multitask_masked_512.yaml  (train + test config)
│
├── datasets/
│   ├── dataset_binary.py              # Pure Binary segmentation dataset & dataloader (GLaS, MoNuSeg, MoNuSAC)
│   ├── dataset_4class_j.py            # Pure 4-Class J-Reg dataset & dataloader
│   ├── dataset_flow.py                # Pure Flow/HV gradient dataset & dataloader
│   ├── dataset_phenotype.py           # Pure MoNuSAC segmentation + phenotype dataset & dataloader
│   ├── dataset_multitask.py           # Strict 2:1:1 multi-task dataloader (GLaS, MoNuSeg, MoNuSAC)
│   ├── multitask_sampler.py           # 2:1:1 ratio batch sampler
│   ├── multitask_collate.py           # Unified batch collation
│   ├── multitask_augment.py           # FP32 deterministic spatial augmentations
│   └── __init__.py
│
├── models/
│   ├── models_binary.py               # Dedicated Binary models (1-ch sigmoid head)
│   ├── models_4class_j.py             # Dedicated 4-Class J-Reg models (4-ch softmax head)
│   ├── models_flow.py                 # Dedicated Flow regression models (1-ch seg + 2-ch flow heads)
│   ├── models_phenotype.py            # Dedicated MoNuSAC models (seg + 5-ch phenotype heads)
│   ├── models_multitask.py            # Dedicated Multi-Task models (Shared & Masked decoders)
│   ├── encoders/                      # Shared SDE, PointGrad, and EdgeMap encoders
│   ├── concat_downsample_attention/   # Attention decoders
│   ├── swin_cross_attention/          # Swin cross-attention decoders
│   ├── MSDAFusionDecoder/             # MSDA fusion decoders
│   └── __init__.py
│
├── training/
│   ├── trainer_binary.py              # Single-task Binary Trainer (BCE + Dice, 1-channel)
│   ├── trainer_4class_j.py            # Single-task 4-Class J-Reg Trainer (CE + Dice + J-Reg zero diagonal)
│   ├── trainer_flow.py                # Single-task Flow Trainer (Seg + MSE/Cosine flow regression)
│   ├── trainer_phenotype.py           # Single-task Phenotype Trainer (Seg + Phenotype CrossEntropy)
│   ├── trainer_multitask.py           # Joint Multi-Task Trainer (2:1:1 decoupled learning)
│   ├── trainer_utils.py               # Logging, checkpointing, and output parsing utilities
│   └── __init__.py
│
├── scripts/
│   ├── train_binary.py                # Training runner for binary segmentation
│   ├── train_4class_j.py              # Training runner for 4-class J-regularization
│   ├── train_flow.py                  # Training runner for flow / HV regression
│   ├── train_phenotype.py             # Training runner for phenotype classification
│   ├── train_multitask.py             # Training runner for multi-task joint learning
│   ├── test_binary.py                 # Sliding-window test runner for binary segmentation
│   ├── test_4class_j.py               # Sliding-window test runner for 4-class J instance separation
│   ├── test_flow.py                   # Sliding-window test runner for HV flow / watershed postprocessing
│   ├── test_phenotype.py              # Sliding-window test runner for phenotype evaluation
│   ├── test_multitask.py              # Sliding-window multi-task evaluation runner
│   ├── build_models.py                # Clean model factory routing to dedicated model scripts
│   ├── build_losses.py                # Loss builder routing to individual loss components
│   └── script_utils.py                # CLI and device utilities
│
└── tests/
    └── test_methodology_separation.py # End-to-end unit tests verifying each approach
```

---

## 3. Step-by-Step Implementation Tasks

### Task 1: Dedicated Dataset Scripts per Methodology (`datasets/`)
- [ ] **Step 1.1**: Implement `datasets/dataset_binary.py` supporting GLaS, MoNuSeg, and MoNuSAC. Yields strictly `{"image": [B,3,H,W], "binary_mask": [B,1,H,W], "task": str}`.
- [ ] **Step 1.2**: Implement `datasets/dataset_4class_j.py` supporting GLaS, MoNuSeg, and MoNuSAC. Yields strictly `{"image": [B,3,H,W], "target_4class": [B,H,W], "binary_mask": [B,1,H,W], "sdf": [B,1,H,W]}`.
- [ ] **Step 1.3**: Implement `datasets/dataset_flow.py` supporting MoNuSeg and GLaS. Yields strictly `{"image": [B,3,H,W], "binary_mask": [B,1,H,W], "hv_map": [B,2,H,W]}`.
- [ ] **Step 1.4**: Implement `datasets/dataset_phenotype.py` supporting MoNuSAC. Yields strictly `{"image": [B,3,H,W], "binary_mask": [B,1,H,W], "target_4class": [B,H,W], "class_map": [B,H,W]}`.
- [ ] **Step 1.5**: Implement `datasets/dataset_multitask.py` incorporating `multitask_sampler.py`, `multitask_collate.py`, and `multitask_augment.py` with strict 2:1:1 batching ($B/2$ GLaS, $B/4$ MoNuSeg, $B/4$ MoNuSAC).
- [ ] **Step 1.6**: Remove legacy monolithic dataset files: `glas_dataset.py`, `glas_dataloader.py`, `monuseg_dataset.py`, `monuseg_dataloader.py`, `monusac_dataset.py`, `monusac_dataloader.py`, `dataloader.py`, `single_task_dataloader.py`, `multitask_dataset.py`.
- [ ] **Step 1.7**: Update `datasets/__init__.py` to export the new dataset modules.

### Task 2: Dedicated Model Architecture Scripts (`models/`)
- [ ] **Step 2.1**: Implement `models/models_binary.py` constructing full encoder-decoder networks with a 1-channel binary segmentation head (pure FP32).
- [ ] **Step 2.2**: Implement `models/models_4class_j.py` constructing encoder-decoder networks with a 4-channel J-reg head (`[B, 4, H, W]`).
- [ ] **Step 2.3**: Implement `models/models_flow.py` constructing encoder-decoder networks with dual heads (`seg_logits`: `[B, 1, H, W]`, `flow_map`: `[B, 2, H, W]`).
- [ ] **Step 2.4**: Implement `models/models_phenotype.py` constructing encoder-decoder networks with dual heads (`seg_logits`: `[B, 1, H, W]` or `[B, 4, H, W]`, `class_logits`: `[B, 5, H, W]`).
- [ ] **Step 2.5**: Implement `models/models_multitask.py` supporting both shared decoder with task-conditioned heads and 3-branch masked decoders.
- [ ] **Step 2.6**: Refactor `scripts/build_models.py` and `models/__init__.py` to route cleanly to these specialized models based on methodology.

### Task 3: Dedicated Trainer Scripts per Methodology (`training/`)
- [ ] **Step 3.1**: Implement `training/trainer_binary.py` for pure binary segmentation with `BCELoss` and `DiceLoss`, tracking binary Dice and IoU.
- [ ] **Step 3.2**: Implement `training/trainer_4class_j.py` for 4-class J-reg with `CrossEntropyLoss`, `DiceLoss`, and zero-diagonal `JRegLoss`, tracking true foreground Dice and per-class metrics.
- [ ] **Step 3.3**: Implement `training/trainer_flow.py` for flow regression with binary seg + `FlowLoss` (MSE + Cosine), tracking seg Dice and flow loss.
- [ ] **Step 3.4**: Implement `training/trainer_phenotype.py` for MoNuSAC with segmentation loss + phenotype cross-entropy, tracking nuclear Dice and phenotype pixel accuracy.
- [ ] **Step 3.5**: Refactor `training/trainer_multitask.py` into a streamlined decoupled trainer adhering strictly to 2:1:1 batch evaluation.
- [ ] **Step 3.6**: Remove legacy monolithic trainer files: `trainer_glas.py`, `trainer_monuseg.py`, `trainer_monusac.py`, `trainer.py`.
- [ ] **Step 3.7**: Update `training/__init__.py` to export the new trainers.

### Task 4: Training & Testing Runner Scripts (`scripts/`)
- [ ] **Step 4.1**: Implement `scripts/train_binary.py` and `scripts/test_binary.py`.
- [ ] **Step 4.2**: Implement `scripts/train_4class_j.py` and `scripts/test_4class_j.py` (including J4 instance reconstruction and 4-channel probability logging).
- [ ] **Step 4.3**: Implement `scripts/train_flow.py` and `scripts/test_flow.py` (including HoVer-Net flow watershed postprocessing).
- [ ] **Step 4.4**: Implement `scripts/train_phenotype.py` and `scripts/test_phenotype.py` (including phenotype confusion matrix & per-cell accuracy).
- [ ] **Step 4.5**: Implement `scripts/train_multitask.py` and `scripts/test_multitask.py`.
- [ ] **Step 4.6**: Remove legacy runners: `train_glas.py`, `train_monuseg.py`, `train_monusac.py`, `test_glas.py`, `test_monuseg.py`, `test_monusac.py`, `train.py`, `evaluate_multitask.py`.

### Task 5: Overhaul Configs by Methodology (Train + Test in Every Config)
- [ ] **Step 5.1**: Organize `configs/` into subdirectories: `configs/binary/`, `configs/4class_j/`, `configs/flow/`, `configs/phenotype/`, `configs/multitask/`.
- [ ] **Step 5.2**: Update each config to include both `training:` and `test:` blocks (specifying test data dir, patch size, stride, checkpoint paths, postprocessing options).
- [ ] **Step 5.3**: Remove outdated root-level or legacy config files.

### Task 6: Comprehensive Verification & Testing
- [ ] **Step 6.1**: Implement `tests/test_methodology_separation.py` executing synthetic forward, loss, and training steps for all 5 training methodologies.
- [ ] **Step 6.2**: Run the test suite:
  ```bash
  PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest discover tests
  ```
- [ ] **Step 6.3**: Update `README.md` to document the separated architecture, script map, and execution commands.

---

## 4. Verification Plan

1. **Automated Integration Tests**:
   - Verify every dataset loader yields correct tensor shapes and types without extra bloat.
   - Verify every model forward pass outputs the exact expected head shapes.
   - Verify each trainer completes 1 full epoch with optimizer step and logs metrics cleanly to `history.csv`.
2. **Regression Check**:
   - Ensure batch size multiples of 8 and the 2:1:1 multi-task contract remain enforced.
   - Verify numerical stability under pure FP32.

