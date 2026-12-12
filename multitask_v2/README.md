# `multitask_v2` — Standalone Mixed-Resolution Multi-Task Histopathology Pipeline

Compact, standalone multi-task training and evaluation workspace for joint **GLaS** (gland segmentation), **MoNuSeg** (nuclear instance segmentation), and **MoNuSAC** (nuclear instance segmentation + 4-class phenotype classification), with cross-dataset **TNBC** evaluation.

---

## Architecture & Key Design
1. **Two Compact Models (Auto-Selected from YAML Encoder Blocks)**:
   - **`ThreeEncoderTwoDecoderModel`**: discrete `image_encoder` (`bottleneck_kernel: 3`) + `edgemap_encoder` + `geometric_encoder` → 2 `TriModalDecoder`s (`gland_decoder` + `cell_decoder`, `Full` SDE blocks at all 3 decoder levels).
   - **`TwoEncoderTwoDecoderModel`**: discrete `image_encoder` (`bottleneck_kernel: 3`) + `aux_encoder` (`GeometricEncoder` or `EdgeMapEncoder`, auto-selected from whichever block is specified in YAML — zero attribute clashes) → 2 `Decoder`s (`gland_decoder` + `cell_decoder`, `Full` SDE blocks at all 3 decoder levels).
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
   - **Single-GPU Default / Optional DDP (`torchrun`)**: All SLURM scripts in `jobs/` target **single-node 1-GPU** training (`#SBATCH --nodes=1`, `#SBATCH --ntasks=1`, `#SBATCH --gres=gpu:V100:1`, running `python -u scripts/train_multitask.py`). When launched multi-GPU via `torchrun`, `MultiTaskTrainer` defers gradient sync via `model.no_sync()` on the `512px` GLaS pass and syncs once on the `256px` Cell pass, `validate_one_epoch` reduces validation losses and per-task Dice accumulators across all DDP ranks via `dist.all_reduce` / `dist.all_gather_object`, and `MultiTaskLoss` gathers MoNuSAC `cell_class` logits and targets across GPUs via `torch.distributed.nn.functional.all_gather` before computing global `CE + J-Reg + BatchDice`.
   - Patient-disjoint MoNuSAC validation split (`data/monusac_val_patch_256`) + vector-preserving D4 + continuous similarity affine (rotation/scale/translation) flow augmentation + stronger RGB `ColorJitter` and mild Gaussian noise (no H&E stain deconvolution). Per-head validation losses (`val_loss_glas_*`, `val_loss_monuseg_*`, `val_loss_monusac_*`, `val_loss_monusac_class_*`) are logged to `[Val Loss Components]` and `history.csv` each epoch.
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
├── 2datasets_glas_monusac/                       # GLaS + MoNuSAC only (1:1, batch_size: 8, prefix: mt_gm_)
│   ├── no_topo/{3enc,2enc_geom,2enc_edge}/       # 12 configs (topology_weight: 0.0)
│   └── with_topo/{3enc,2enc_geom,2enc_edge}/     # 12 configs (GLaS topology_weight: 0.5)
└── static_lr/                                    # 288 static-LR configs (Adam lr=1e-4, weight_decay=0.0, scheduler=none, warmup_epochs=0)
    ├── 3datasets/{3enc,2enc_geom,2enc_edge}/<glas_approach>_<cell_approach>/
    └── 2datasets_glas_monusac/{3enc,2enc_geom,2enc_edge}/<glas_approach>_<cell_approach>/
```

Each leaf directory (`3enc/`, `2enc_geom/`, `2enc_edge/`) under `3datasets/` and `2datasets_glas_monusac/` contains 4 loss/head variants:
- `*_glas_bin[_topo]_cell_flow_cls_jreg.yaml` — GLaS 1-ch Binary (`BCE + Dice` [+ optional Topo]) + Cell Flow + MoNuSAC `CE + J-Reg + BatchDice` (`lr: 3.0e-4`)
- `*_glas_bin[_topo]_cell_flow_cls_ce_dice.yaml` — GLaS 1-ch Binary (`BCE + Dice` [+ optional Topo]) + Cell Flow + MoNuSAC `Weighted CE + BatchDice` (`lr: 3.0e-4`)
- `*_glas_j4[_topo]_cell_flow_cls_jreg.yaml` — GLaS 4-ch J-Reg + Dice (Full Boundary Class 2 + Gap Class 3 [+ optional Topo]) + Cell Flow + MoNuSAC `CE + J-Reg + BatchDice` (`lr: 2.0e-4`)
- `*_glas_j4[_topo]_cell_flow_cls_ce_dice.yaml` — GLaS 4-ch J-Reg + Dice (Full Boundary Class 2 + Gap Class 3 [+ optional Topo]) + Cell Flow + MoNuSAC `Weighted CE + BatchDice` (`lr: 2.0e-4`)

### Static-LR Full Combinatorial Suite (`configs/static_lr/` & `jobs/static_lr/`)
All **288** combinations (`2 datasets × 3 encoders × 12 training approaches × 4 loss combinations`) use constant `Adam (lr: 1.0e-4, weight_decay: 0.0, scheduler: none, warmup_epochs: 0)` and are organized by `<dataset>/<encoder>/<glas_approach>_<cell_approach>/`:
- **Datasets (2)**: `3datasets` (`glas + monuseg + monusac`, `1:2:2`, `batch_size: 10`, prefix `mt_`) and `2datasets_glas_monusac` (`glas + monusac`, `1:1`, `batch_size: 8`, prefix `mt_gm_`).
- **Encoders (3)**: `3enc` (`three_encoder_two_decoders`), `2enc_geom` (`two_encoder_two_decoders` + `GeometricEncoder`), `2enc_edge` (`two_encoder_two_decoders` + `EdgeMapEncoder`).
- **Training Approaches (12 = 3 GLaS × 4 Cell)**:
  - GLaS (`gland_decoder`): `glas_bin` (`1 ch`, `BCE + Dice`), `glas_j3` (`3 ch`, `CE + J-Reg + Dice`, full boundary Class 2), `glas_j4` (`4 ch`, `CE + J-Reg + Dice`, full boundary Class 2 + Gap Class 3).
  - Cell (`cell_decoder`): `cell_flow` (`1 ch` Binary + `2 ch` Flow), `cell_bin` (`1 ch` Binary, flow-free), `cell_j3` (`3 ch` J-Reg + Dice, flow-free), `cell_j4` (`4 ch` J-Reg + Dice, flow-free).
- **Loss Function Combinations (4 per approach folder)**: `no_topo` (`topology_weight: 0.0`) vs `with_topo` (`_topo`, `topology_weight: 0.5`) × MoNuSAC phenotype `cls_ce_dice` (`Weighted CE + BatchDice`) vs `cls_jreg` (`CE + J-Reg + BatchDice`).

- **3-Dataset (`3datasets/`, `subsets: ["glas", "monuseg", "monusac"]`)**: strict **1:2:2** batch ratio (`2 GLaS 512px : 4 MoNuSeg 256px : 4 MoNuSAC 256px` at `batch_size: 10`, `patches_per_class: 120`, giving `132` training batches/epoch on 1 GPU). All configs use `Adam` (`bottleneck_kernel: 3`, decoder `sde_block: [Full, Full, Full]`). Two dedicated `no_topo/3enc/` static-LR ablation configs + SLURM jobs (`*_static_lr.{yaml,slurm}`) run constant `Adam (lr: 1e-4, weight_decay: 0.0, scheduler: none)`.
- **2-Dataset (`2datasets_glas_monusac/`, `subsets: ["glas", "monusac"]`)**: strict 1:1 batch ratio (`4 GLaS : 4 MoNuSAC` at `batch_size: 8`, `patches_per_class: 120`, giving `120` training batches/epoch on 1 GPU); MoNuSeg is excluded from training and validation, and `val_score` averages over `(GLaS, MoNuSAC Seg, MoNuSAC Phenotype)`.
- **Logging & Post-Training Evaluation**: Every config sets `experiment.log_dir: logs/multitask` (writing `logs/multitask/<exp_name>.log` during training and `logs/multitask/<exp_name>_test.log` during testing) and includes a full `test:` block (`glas`, `monuseg`, `monusac`, `tnbc`). SLURM batch stdout/stderr logs are written to `slurm_logs/%x_%j.{out,err}` (the `slurm_logs/` directory is pre-created via `.gitkeep` so SLURM never fails before script execution), and each SLURM script performs pre-flight config, conda environment, and CUDA checks before automatically running `scripts/test_multitask.py` on `best.pt` once training completes.

### Adaptive-Stride Patch Extraction & Uniform `256×256` Multi-Task Pipeline (`adaptive_stride/`)
- **Adaptive-Stride Patchification (`create_datasets/utils.py`, `*_patchify.py`)**:
  - When `--stride` is omitted (`stride=None`), `get_patch_starts` computes `N = ceil(dim_len / patch_size)` (the minimum number of patches needed for full coverage) and spaces start indices uniformly over `[0, dim_len - patch_size]` via `np.linspace`. This guarantees complete coverage without extra padding when `dim_len >= patch_size` while eliminating concentrated boundary redundancy.
  - Pre-generated adaptive patch directories under `data/`: `glas_{train,val}_patch_512_adaptive`, `glas_{train,val}_patch_256_adaptive` (zero padding), `monuseg_{train,val}_patch_256_adaptive`, and `monusac_{train,val}_patch_256_adaptive`.
- **Independent Uniform `256×256` Pipeline**:
  - [`datasets/multitask_collate_256.py`](datasets/multitask_collate_256.py) (`Uniform256MultiTaskCollateFn`): stacks GLaS, MoNuSeg, and MoNuSAC into a single uniform `[B, 3, 256, 256]` batch (`mixed_resolution: False`) while filling `hv_map` per-sample so cell flow supervision is preserved alongside flow-free GLaS samples.
  - [`datasets/dataset_multitask_256.py`](datasets/dataset_multitask_256.py): builds `256×256` train/val DataLoaders using `task_ratio: [2, 1, 1]` and `batch_size: 16` (`8` GLaS + `4` MoNuSeg + `4` MoNuSAC per batch).
  - [`scripts/train_multitask_256.py`](scripts/train_multitask_256.py): standalone uniform `256×256` training runner (does not modify `scripts/train_multitask.py` or `datasets/multitask_collate.py`).
- **Organized Adaptive Configs & SLURM Jobs (`configs/adaptive_stride/` & `jobs/adaptive_stride/`)**:
  - **`glas_512/3datasets/2enc_geom/glas_j4_cell_flow/`**: `mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive` (trained via `scripts/train_multitask.py` with `1:2:2`, `batch_size=10`).
  - **`glas_256/3datasets/3enc/{glas_bin_cell_flow,glas_j4_cell_flow}/`**: 8 `ThreeEncoderTwoDecoderModel` configs (`encoder_channels: [64, 128, 128, 256]`, `gray` SDE + `3×3` bottleneck, `Full` decoder SDE with `r=[16, 16, 8]` and `pooled_sizes=[[16, 16], [16, 16], [32, 32], [32, 32]]`) across `{glas_bin, glas_j4} × {no_topo, topo w=0.5} × {cls_ce_dice, cls_jreg}` (trained via `scripts/train_multitask_256.py` with `2:1:1`, `batch_size=16`, static `Adam lr=1e-4`, evaluated at `glas_patch_size: 256`, `glas_stride: 128`).

### ResSDENet `1/16` + Configurable TransUNet Two-Decoder Models (`configs_transunet/`)
- **`models/encoders/resnet_sde_image_encoder.py`** (`ResSDENetImageEncoder`): Preserves the input `SDEBlock(input=True, gray)` at full resolution and applies 4 ResNet-style residual `2×` downsampling stages (`1/2 → 1/4 → 1/8 → 1/16`), producing a `16×16` bottleneck directly on `256×256` inputs without extra pooling.
- **`models/transunet_two_decoders.py`**:
  - **`TransUNetSDENetTwoDecoderModel`** (`transunet_sdenet_two_decoders`): `ResSDENetImageEncoder` + no-pooling `TransUNetBottleneck` (`16×16 = 256` tokens, configurable `model.transunet.num_layers`) + 2 `SDENetImageDecoder`s (`Full` SDE blocks + `2×` final upsample).
  - **`TransUNetTriModalTwoDecoderModel`** (`transunet_trimodal_two_decoders`): `ResSDENetImageEncoder` + `TransUNetBottleneck` + `EdgeMapEncoder` + `GeometricEncoder` + 2 `TriModalDecoder`s (`Full` SDE blocks + `TriModalFusionBlock` + `2×` final upsample).
- **Independent Runners & Configs**: [`scripts/train_multitask_transunet.py`](scripts/train_multitask_transunet.py) (`--num_layers` override supported), [`scripts/test_multitask_transunet.py`](scripts/test_multitask_transunet.py), and 4 configs under `configs_transunet/{sdenet_transunet,trimodal_transunet}/glas_256/3datasets/` (`l4` and `l12`, `2:1:1`, `batch_size=16`).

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

# 3. Submit Adaptive-Stride 512px (old training style) and 256px GLaS Runs
sbatch jobs/adaptive_stride/glas_512/3datasets/2enc_geom/glas_j4_cell_flow/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive.slurm
sbatch jobs/adaptive_stride/glas_256/3datasets/3enc/glas_bin_cell_flow/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive.slurm
```
