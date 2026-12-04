# `multitask_v2` — Standalone Mixed-Resolution Multi-Task Histopathology Pipeline

Compact, standalone multi-task training and evaluation workspace for joint **GLaS** (gland segmentation), **MoNuSeg** (nuclear instance segmentation), and **MoNuSAC** (nuclear instance segmentation + 4-class phenotype classification), with cross-dataset **TNBC** evaluation.

---

## Architecture & Key Design
1. **Two Compact Models (Auto-Selected from YAML Encoder Blocks)**:
   - **`ThreeEncoderTwoDecoderModel`**: discrete `image_encoder` + `edgemap_encoder` + `geometric_encoder` → 2 `TriModalDecoder`s (`gland_decoder` + `cell_decoder`).
   - **`TwoEncoderTwoDecoderModel`**: discrete `image_encoder` + `aux_encoder` (`GeometricEncoder` or `EdgeMapEncoder`, auto-selected from whichever block is specified in YAML — zero attribute clashes) → 2 `Decoder`s (`gland_decoder` + `cell_decoder`).
2. **Normalized Multi-Layer Prediction Heads (`models/heads/prediction_head.py`)**:
   - **`gland_decoder`** (`512×512` GLaS, flow-free):
     - `gland_head`: `SegmentationHead(64 → 1 ch, 1 conv+GN+ReLU layer)` trained with `BCE + Dice + TopologyLoss(SDF)` (or 3/4-class J-Reg where Class 2 predicts **full per-instance gland boundaries** instead of touching regions, since GLaS has few touching glands).
   - **`cell_decoder`** (`256×256` MoNuSeg + MoNuSAC):
     - `cell_seg_head`: `SegmentationHead(64 → 1 ch, 1 conv+GN+ReLU layer)`
     - `cell_flow_head`: `FlowHead(64 → 2 ch, 1 conv+GN+ReLU layer + Tanh)` *(strictly `(y, x)` = `[Fy, Fx]` convention across GT generation, D4 augmentation, `FlowLoss`, and post-processing; bounded in `[-1, 1]`)*
     - `cell_class_head`: `SegmentationHead(64 → 5 ch, 2 conv+GN+ReLU layers)` *(supervised strictly on `task_ids == 2`)*
   - Canonical 4-key output dict: `gland_seg`, `cell_seg`, `cell_flow`, `cell_class`.
3. **Mixed-Resolution Training, Optional DDP & MoNuSAC Loss/Data Fixes**:
   - `512×512` GLaS (`1 ch` binary + `BCE + Dice + TopologyLoss` or `4 ch` `CE + J-Reg + Dice`) + `256×256` MoNuSeg/MoNuSAC (`1 ch` binary + `2 ch` flow + `5 ch` phenotype with `CE + J-Reg + BatchDice` or `Weighted CE + BatchDice`).
   - **Single-GPU Default / Optional DDP (`torchrun`)**: All SLURM scripts in `jobs/` target **single-node 1-GPU** training (`#SBATCH --nodes=1`, `#SBATCH --ntasks=1`, `#SBATCH --gres=gpu:V100:1`, running `python -u scripts/train_multitask.py`). When launched multi-GPU via `torchrun`, `MultiTaskTrainer` defers gradient sync via `model.no_sync()` on the `512px` GLaS pass and syncs once on the `256px` Cell pass, while `MultiTaskLoss` gathers MoNuSAC `cell_class` logits and targets across GPUs via `torch.distributed.nn.functional.all_gather` before computing global `CE + J-Reg + BatchDice`.
   - Patient-disjoint MoNuSAC validation split (`data/monusac_val_patch_256`) + vector-preserving D4 flow augmentation + H&E stain jitter.
4. **Unified Test Metrics Across All Datasets**:
   - **GLaS**, **MoNuSeg**, **TNBC**, and **MoNuSAC** are all evaluated with the exact same 5 metrics: **`Dice`**, **`IoU`**, **`AJI`**, **`Binary_PQ`**, and **`Class_PQ`**.
   - MoNuSAC loads all **101 / 101** `.svs` test images (25 patients) in true RGB with reflect padding and reports both **Original Global Aggregated `Class_PQ`** and **Official MoNuSAC 2020 Per-Patient `Challenge_Class_PQ`** (saved to `patient_pq_metrics.csv`) for both **`MONUSAC (OFFICIAL)`** (Ambiguous-Excluded) and **`MONUSAC (RAW)`** (With Ambiguous).
   - **Unified Evaluation Panels (`create_unified_evaluation_panel`)**: Every evaluator (`Binary`, `3-Class J`, `4-Class J`, `Flow`, and `MoNuSAC Phenotype`) saves a single combined per-image panel (`*_panel.png` / `*_monusac_panel.png`) featuring an auto-fitted title banner (image ID, dimensions, overall metrics, per-class metrics, and color legend) alongside Ground Truth and all corresponding predicted outputs — including **all complementary multi-task prediction heads** (`_build_all_heads_eval_tiles`, e.g. GLaS panels also display Cell Seg/Flow/Phenotype head outputs and MoNuSeg/TNBC/MoNuSAC panels also display Gland head outputs). Every predicted instance visualization saves and displays **two versions** — clean colorized (`*_pred_instances.png` / `Pred Instances`) and overlaid integer IDs (`*_pred_instances_numbered.png` / `Pred Instances + IDs` via `overlay_instance_labels`) — while keeping `*_pred_instances_raw.png` as pure `uint16` labels. In `4-Class J` evaluation (`evaluate_4class_j_dataset`), discrete class maps (`*_4class_map.png`), `*_4channel_panel.png`, and per-class semantic metrics preserve raw 4-class softmax `argmax` (retaining Class 3 Gap in inter-gland valleys instead of zeroing `pred_bin == 0`), and GT J-target evaluation defaults to `boundary_thickness=2` for GLaS (`dataset.glas_boundary_thickness`) to match `data/glas_train_patch_512`.

---

## Configs & SLURM Jobs
Configs and 1-to-1 matching **single-node 1-GPU** SLURM scripts (`#SBATCH --nodes=1`, `#SBATCH --ntasks=1`, `#SBATCH --gres=gpu:V100:1`) are organized into a clean 3-level hierarchy:

```text
configs/  (mirrored 1-to-1 in jobs/)
├── multitask_3enc_two_decoders.yaml              # Base 3-dataset default (no topo)
├── multitask_2enc_two_decoders.yaml              # Base 3-dataset default (no topo)
├── 3datasets/                                    # GLaS + MoNuSeg + MoNuSAC (1:2:2, batch_size: 10, prefix: mt_)
│   ├── no_topo/{3enc,2enc_geom,2enc_edge}/       # 12 configs (topology_weight: 0.0)
│   └── with_topo/{3enc,2enc_geom,2enc_edge}/     # 12 configs (GLaS topology_weight: 0.5)
└── 2datasets_glas_monusac/                       # GLaS + MoNuSAC only (1:1, batch_size: 8, prefix: mt_gm_)
    ├── no_topo/{3enc,2enc_geom,2enc_edge}/       # 12 configs (topology_weight: 0.0)
    └── with_topo/{3enc,2enc_geom,2enc_edge}/     # 12 configs (GLaS topology_weight: 0.5)
```

Each leaf directory (`3enc/`, `2enc_geom/`, `2enc_edge/`) contains 4 loss/head variants:
- `*_glas_bin[_topo]_cell_flow_cls_jreg.yaml` — GLaS 1-ch Binary (`BCE + Dice` [+ optional Topo]) + Cell Flow + MoNuSAC `CE + J-Reg + BatchDice` (`lr: 3.0e-4`)
- `*_glas_bin[_topo]_cell_flow_cls_ce_dice.yaml` — GLaS 1-ch Binary (`BCE + Dice` [+ optional Topo]) + Cell Flow + MoNuSAC `Weighted CE + BatchDice` (`lr: 3.0e-4`)
- `*_glas_j4[_topo]_cell_flow_cls_jreg.yaml` — GLaS 4-ch J-Reg + Dice (Full Boundary Class 2 + Gap Class 3 [+ optional Topo]) + Cell Flow + MoNuSAC `CE + J-Reg + BatchDice` (`lr: 2.0e-4`)
- `*_glas_j4[_topo]_cell_flow_cls_ce_dice.yaml` — GLaS 4-ch J-Reg + Dice (Full Boundary Class 2 + Gap Class 3 [+ optional Topo]) + Cell Flow + MoNuSAC `Weighted CE + BatchDice` (`lr: 2.0e-4`)

- **3-Dataset (`3datasets/`, `subsets: ["glas", "monuseg", "monusac"]`)**: strict **1:2:2** batch ratio (`2 GLaS 512px : 4 MoNuSeg 256px : 4 MoNuSAC 256px` at `batch_size: 10`, giving `160` training batches/epoch on 1 GPU).
- **2-Dataset (`2datasets_glas_monusac/`, `subsets: ["glas", "monusac"]`)**: strict 1:1 batch ratio (`4 GLaS : 4 MoNuSAC` at `batch_size: 8`); MoNuSeg is excluded from training and validation, and `val_score` averages over `(GLaS, MoNuSAC Seg, MoNuSAC Phenotype)`.
- **Logging & Post-Training Evaluation**: Every config sets `experiment.log_dir: logs/multitask` (writing `logs/multitask/<exp_name>.log` during training and `logs/multitask/<exp_name>_test.log` during testing) and includes a full `test:` block (`glas`, `monuseg`, `monusac`, `tnbc`). SLURM batch stdout/stderr logs are written to `slurm_logs/%x_%j.{out,err}` (the `slurm_logs/` directory is pre-created via `.gitkeep` so SLURM never fails before script execution), and each SLURM script performs pre-flight config, conda environment, and CUDA checks before automatically running `scripts/test_multitask.py` on `best.pt` once training completes.

---

## Execution Commands
Run all commands from inside `multitask_v2/`:

```bash
cd "/cluster/VAST/civalab/users/rgnm9/multi task implementation/multitask_v2"

# 1. Run verification unit tests
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest discover -s tests -v

# 2. Submit 3-Encoder or 2-Encoder Training + Evaluation on SLURM
sbatch jobs/multitask_3enc_two_decoders.slurm
sbatch jobs/multitask_2enc_two_decoders.slurm
```
