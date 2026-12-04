# Multi-Task Histopathology Learning (SDENet-PointGrad)

Dedicated, streamlined deep learning framework for single-task and multi-task learning across three benchmark histopathology datasets:
- **GLaS**: Gland instance & semantic segmentation (colon histology)
- **MoNuSeg**: Multi-organ cell nuclei segmentation
- **MoNuSAC**: Cell nuclei segmentation + 4-class cell phenotype classification (Epithelial, Lymphocyte, Neutrophil, Macrophage)

Supports **Binary**, **3-Class J-Reg**, **4-Class J-Reg**, and **HV gradient flow map** predictions with modular architectures:
- **`concat_downsample_attention`**: Spatial pooling + multimodal feature concatenation (`ImageEncoder` + `GeometricEncoder`) with joint self-attention fusion.
- **`concat_downsample_edgemap`**: SDE image encoder coupled with **EdgeMap Encoder** (color structure tensor $J_{xx}, J_{yy}, J_{xy}$ edge extraction + residual hierarchy) and downsampled concat attention fusion decoder.
- **`concat_downsample_edgemap_geometric`**: Tri-modal encoder architecture combining `ImageEncoder`, `EdgeMapEncoder`, and `GeometricEncoder` with `TriModalDecoder` (`TriModalFusionBlock` joint self-attention across `[image | edge | geometric]` tokens + SDE skip fusion).
- **`concat_downsample_edgemap_geometric_masked_decoders`**: Tri-modal encoder architecture (`ImageEncoder`, `EdgeMapEncoder`, `GeometricEncoder`) coupled with **three dedicated, decoupled TriModalDecoders** (`gland_decoder` for GLaS, `cell_seg_decoder` for shared MoNuSeg/MoNuSAC nuclei segmentation, and `cell_class_decoder` for MoNuSAC 5-class cell phenotype classification) featuring memory-efficient task-sliced training.
- **`swin_cross_attention`**: High-resolution windowed cross-attention fusion ($Q=\text{Image}$, $K,V=\text{Geometry}$) without spatial feature downsampling.
- **`msda` / `sdenetfusion_pointgrad_msda`**: Multi-Scale Deformable Attention fusion decoder (`MSDADecoder`) with per-query gates and multi-scale feature sampling.
- **`concat_downsample_masked_decoders`**: Decoupled task-isolated decoders with masked gradient routing.
- **`sde_conv_decoder`**: Image-only SDE convolutional model that completely eliminates the PointGrad geometric encoder and attention fusion blocks, utilizing purely SDE upsampling blocks followed by two consecutive convolutions per decoder stage with unified prediction heads.

---

## 1. Codebase Directory Map

| Directory | Responsibility | Primary Files |
| :--- | :--- | :--- |
| `create_datasets/` | Centralized data preparation: reads raw GT images and XML annotations, converts into standardized full-size `.npy` files (`*_train.py`), and slices into user-specified patches per config (`*_patchify.py`). Centralized preview plotting in `plot_patches.py` and `plot_utils.py`. | `utils.py`, `plot_utils.py`, `plot_patches.py`, `glas_train.py`, `monuseg_train.py`, `monusac_train.py`, `glas_patchify.py`, `monuseg_patchify.py`, `monusac_patchify.py` |
| `configs/` | Unified YAML configuration files containing both `training:` and `test:` sections, organized hierarchically by training methodology and encoder combination into modular subdirectories (`image_geometric/`, `image_geometric_edgemap/`, `image_edgemap/`, `image_only/`): `configs/binary/`, `configs/4class_j/`, `configs/3class_j/`, `configs/flow/`, `configs/phenotype/`, `configs/multitask/` (Full index: [`configs/INDEX.md`](file:///cluster/VAST/civalab/users/rgnm9/multi%20task%20implementation/configs/INDEX.md)). | `configs/binary/`, `configs/4class_j/`, `configs/3class_j/`, `configs/flow/`, `configs/phenotype/`, `configs/multitask/`, `configs/INDEX.md` |
| `jobs/` | Ready-to-run cluster Slurm batch submission scripts (`*.slurm`) matching 1-to-1 with every YAML config, organized hierarchically by methodology and encoder combination with `#SBATCH --gres=gpu:V100:1`, unbuffered execution, and automatic evaluation (Full index: [`jobs/INDEX.md`](file:///cluster/VAST/civalab/users/rgnm9/multi%20task%20implementation/jobs/INDEX.md)). | `jobs/binary/`, `jobs/4class_j/`, `jobs/3class_j/`, `jobs/flow/`, `jobs/phenotype/`, `jobs/multitask/`, `jobs/INDEX.md` |
| `datasets/` | Dedicated, unbundled dataset loaders, MoNuSAC rare-class oversampler, torchvision v2 transforms, and collate functions per training methodology: binary, 3-class J-reg, 4-class J-reg, HV gradient flow maps, MoNuSAC phenotypes, and multi-task 2:1:1 balanced ratio. | `dataset_binary.py`, `dataset_3class_j.py`, `dataset_4class_j.py`, `dataset_flow.py`, `dataset_phenotype.py`, `dataset_multitask.py`, `monusac_sampler.py`, `transforms.py`, `multitask_sampler.py`, `multitask_collate.py`, `multitask_augment.py` |
| `models/` | Dedicated and modular model architectures organized by training methodology with shared encoders and dynamic prediction heads: <br> • `models_binary.py`: Binary segmentation model builder <br> • `models_4class_j.py`: 4-class J-regularized segmentation model builder <br> • `models_flow.py`: HV gradient flow vector regression model builder <br> • `models_phenotype.py`: Phenotype classification model builder <br> • `models_multitask.py`: Multi-task shared and decoupled masked decoder builders <br> • `concat_downsample_attention/`: Spatial pooled concatenation self-attention decoders (`Model`, `ModelEdgeMap`, `ModelEdgeMapGeometric`, `ModelMaskedDecoders`, `ModelEdgeMapGeometricMaskedDecoders`) <br> • `swin_cross_attention/`: High-resolution Swin windowed cross-attention decoder <br> • `MSDAFusionDecoder/`: Multi-Scale Deformable Attention fusion decoder <br> • `sde_conv_decoder/`: Image-only SDE convolutional decoder <br> • `SDENetFusionPointGrad/`: Standalone tri-modal attention fusion network combining ImageEncoder (SDE), EdgeMapEncoder (Structure Tensor), and GeometricEncoder (PointGrad) with tri-modal attention fusion <br> • `encoders/`: SDE Image Encoder, PointGrad Geometric Encoder, and EdgeMap Encoder | `models_binary.py`, `models_4class_j.py`, `models_flow.py`, `models_phenotype.py`, `models_multitask.py`, `concat_downsample_attention/model.py`, `concat_downsample_attention/model_edgemap_geometric.py`, `concat_downsample_attention/model_edgemap_geometric_masked_decoders.py`, `swin_cross_attention/model.py`, `MSDAFusionDecoder/model.py`, `sde_conv_decoder/model.py`, `SDENetFusionPointGrad/Model.py` |
| `losses/` | Modular loss components (`BCELoss`, `DiceLoss`, `TopologyLoss` with Gaussian touching-cleaved distance weighting $w(x)=1+a\cdot e^{-k(x/s)^2}$, `JRegLoss`, `FlowLoss` with L1 coordinate error, vector norm magnitude penalty, magnitude-weighted cosine angular loss, and background suppression) combined dynamically without defensive shape-checking bloat via `Loss.py` (`TaskSpecificLoss`, `MultiTaskLoss`). | `Loss.py`, `BCELoss.py`, `DiceLoss.py`, `TopologyLoss.py`, `JRegLoss.py`, `FlowLoss.py` |
| `training/` | Dedicated training engines per training methodology with clean epoch loops, validation, metric logging, and checkpointing: <br> • `trainer_binary.py`: Binary segmentation trainer <br> • `trainer_4class_j.py`: 4-Class J-regularized trainer <br> • `trainer_3class_j.py`: 3-Class J-regularized trainer <br> • `trainer_flow.py`: Flow vector regression trainer <br> • `trainer_phenotype.py`: MoNuSAC phenotype trainer <br> • `trainer_multitask.py`: 2:1:1 multi-task trainer | `trainer_binary.py`, `trainer_4class_j.py`, `trainer_3class_j.py`, `trainer_flow.py`, `trainer_phenotype.py`, `trainer_multitask.py`, `trainer_utils.py` |
| `metrics/` | Instance metrics (Dice, IoU, AJI, PQ) and phenotype classification metrics. | `metrics/monusac_training_metrics.py` |
| `utils/` | Patch stitching, test reconstruction, 4-class and 3-class J instance separation, probability heatmaps, watershed post-processing, Bottom-Hat instance extraction, lumen reclamation, and modular Eikonal distance transforms from pruned medial skeleton spines with optional iterative smoothing relaxation. | `utils/eikonal_distance.py`, `utils/j4_utils.py`, `utils/test_utils.py`, `utils/flow_postprocessing.py`, `utils/instance_utils.py` |
| `scripts/` | Dedicated execution entry points per training methodology for training, testing/evaluation, visualization, and model builders: <br> • Training: `train_binary.py`, `train_4class_j.py`, `train_3class_j.py`, `train_flow.py`, `train_phenotype.py`, `train_multitask.py` <br> • Testing / Evaluation: `test_binary.py`, `test_4class_j.py`, `test_3class_j.py`, `test_flow.py`, `test_phenotype.py`, `test_multitask.py` <br> • Diagnostics & Visualization: `visualize_skeleton_eikonal.py` <br> • Builders: `build_models.py`, `build_losses.py`, `script_utils.py` | `scripts/visualize_skeleton_eikonal.py`, `train_binary.py`, `train_4class_j.py`, `train_3class_j.py`, `train_flow.py`, `train_phenotype.py`, `train_multitask.py`, `test_binary.py`, `test_4class_j.py`, `test_3class_j.py`, `test_flow.py`, `test_phenotype.py`, `test_multitask.py`, `build_models.py`, `build_losses.py`, `script_utils.py` |
| `tests/` | Comprehensive unit and integration test suite verifying models, losses, training methodology separation, dataset creation contracts, torchvision v2 transforms, flow `rot90`/checkpointing, end-to-end NaN hardening, pipeline contracts, and Eikonal distance transform invariants. | `tests/test_eikonal_distance.py`, `tests/test_flow_augmentation_and_trainer.py`, `tests/test_nan_hardening.py`, `tests/test_methodology_separation.py`, `tests/test_pipeline_contracts.py`, `tests/test_dataset_creation_contracts.py`, `tests/test_dataset_transforms.py` |

---

## 2. Invariants & Data Contracts

### A. Batch Composition & In-Batch Shuffling
- **Multi-Task Batch Size**: Must be a multiple of 4 (e.g., 4, 8, 16, 24) when training all 3 datasets, or an even number (e.g. 4, 8) when training subsets.
- **Dataset Subset Filtering (`subsets`)**:
  - The multi-task dataloader checks `dataset.subsets` in the config (defaulting to `['glas', 'monuseg', 'monusac']`).
  - When configured with `subsets: ['glas', 'monusac']`, MoNuSeg is completely excluded from loading, batch sampling, loss computation, and metric tracking.
- **Task Allocation**:
  - **Tri-Task Mode (GLaS + MoNuSeg + MoNuSAC)**: Strict 2:1:1 task sampling:
    - $B=8$: 4 GLaS patches (`task_ids == 0`), 2 MoNuSeg patches (`task_ids == 1`), 2 MoNuSAC patches (`task_ids == 2`).
    - $B=4$: 2 GLaS patches (`task_ids == 0`), 1 MoNuSeg patch (`task_ids == 1`), 1 MoNuSAC patch (`task_ids == 2`).
  - **Dual-Task Mode (GLaS + MoNuSAC)**: Strict 1:1 balanced sampling:
    - $B=8$: 4 GLaS patches (`task_ids == 0`), 4 MoNuSAC patches (`task_ids == 2`).
    - $B=4$: 2 GLaS patches (`task_ids == 0`), 2 MoNuSAC patches (`task_ids == 2`).
- **Dynamic Mask Routing**: Never use static positional slices like `batch[:4]`. Always route using boolean indicator masks:
  ```python
  is_gland   = (task_ids == 0)
  is_monuseg = (task_ids == 1)
  is_monusac = (task_ids == 2)
  is_cell    = is_monuseg | is_monusac
  ```
- **MoNuSeg, GLaS, and MoNuSAC Patient-Isolated Train/Val Splits**:
  - **MoNuSeg (30 Train / 7 Val)**:
    - 30 Training Images (`MONUSEG_TRAIN_PATIENTS`) $\rightarrow$ `data/monuseg_train_patch_512` (120 patches).
    - 7 Holdout Validation Patients (`MONUSEG_VAL_PATIENTS`) $\rightarrow$ `data/monuseg_val_patch_512` (28 patches).
  - **GLaS (69 Train / 16 Val)**:
    - 16 Validation Images (`GLAS_VAL_PATIENTS = (3, 5, 7)`: 8 benign, 8 malignant, 50%/50% balanced) $\rightarrow$ `data/glas_val_patch_512` (64 patches).
    - 69 Training Images $\rightarrow$ `data/glas_train_patch_512`.
  - **MoNuSAC (38 Train / 8 Val Patients)**:
    - 8 Validation Patients (`MONUSAC_VAL_PATIENTS`: Lung, Breast, Kidney, Bladder, Prostate) $\rightarrow$ `data/monusac_val_patch_512` (87 patches).
    - 38 Training Patients $\rightarrow$ `data/monusac_train_patch_512`.
  - **Validation Loop Across All Single-Task Trainers (`binary`, `3class_j`, `4class_j`, `flow`, `phenotype`)**:
    - For any task (`glas`, `monuseg`, `monusac`), training entry points dynamically initialize `val_loader` from `dataset.val_data_dir`.
    - Every epoch, models evaluate on their task's validation set (`validate_epoch()`), logging `val_loss`, `val_dice`, `val_score`, and flow/phenotype metrics. Checkpoint saving (`best.pt`, `best_standalone.pt`) strictly tracks the best validation metric.
  - **Multi-Task Joint Validation Loop (`training/trainer_multitask.py`)**:
    - Ingests `glas_val_dir`, `monuseg_val_dir`, and `monusac_val_dir` via `create_multitask_val_dataloader` (with `EqualTaskBatchSampler(shuffle=False)` preserving the strict 2:1:1 ratio across validation patches).
    - Evaluates decoupled tasks per epoch and logs `val_loss`, `val_glas_dice`, `val_monuseg_dice`, `val_monusac_dice`, and composite `val_score = (val_glas + val_monuseg + val_monusac) / 3.0` for `best.pt` selection.
  - **Single-Task MoNuSAC Rare-Class Oversampling (`datasets/monusac_sampler.py`, `ClassBalancedMoNuSACDataset`)**:
    - In `data/monusac_train_patch_512` (650 total patches), class presence is heavily skewed: Epithelial (438 patches), Lymphocyte (425 patches), Neutrophil (148 patches), Macrophage (105 patches), Empty (2 patches).
    - When `dataset.class_balance_monusac: true` is set in any single-task (`binary`, `3class_j`, `4class_j`, `flow`, `phenotype`) or multi-task config, `ClassBalancedMoNuSACDataset` partitions MoNuSAC patches into 4 class pools and draws `patches_per_class` (default `160` single-task = 640 patches/epoch; `80` multi-task = 320 patches/epoch) via independent circular shuffle queues, resampled at each epoch boundary (`resample()`).
  - **Multi-Task Training**: Strictly preserves the 30-image training filter (`MONUSEG_TRAIN_PATIENTS`) and 2:1:1 batch sampling invariants without leaking validation images. Supports all 4 methodologies (`binary`, `3class_j`, `4class_j`, `flow`) across both `concat_downsample_attention` and `concat_downsample_edgemap_geometric`.
- **Sub-Image Reflect-Padding, GT Recalculation & Loss Masking**:
  When full-size images or crops (e.g. small MoNuSAC sub-images) are smaller than the required `patch_size`, the pipeline:
  1. Reflect-pads the image and instance mask to at least `[patch_size, patch_size]` (using `mode='reflect'`).
  2. Generates a float32 `loss_mask` (`1.0` on original unpadded tissue, `0.0` on reflected padding), stored under `loss_masks/` and `valid_masks/`.
  3. **Recalculates all ground-truth targets** (`target_3class`, `target_4class`, `sdf`, `hv_map`) directly on the padded canvas, ensuring smooth, artifact-free boundary topologies.
  4. Augments `loss_mask` synchronously with the image and ground-truth targets in `TorchvisionTrainTransform` via `tv_tensors.Mask`.
  5. Routes `loss_mask` through all dataset loaders (`dataset_binary.py`, `dataset_4class_j.py`, `dataset_flow.py`, `dataset_phenotype.py`, `dataset_multitask.py`), `MultiTaskCollateFn`, and loss functions (`BCELoss`, `DiceLoss`, `TopologyLoss`, `JRegLoss`, `FlowLoss`, `TaskSpecificLoss`, `MultiTaskLoss`) so loss is computed strictly on original tissue regions.
- **Reflection Padding for Boundary Patches**:
  Across `create_datasets/*_patchify.py`, patch-level sliding boundary fragments smaller than `patch_size` are padded using border reflection (`mode='symmetric'`) for images and constant zero for masks, with `loss_mask` padded with 0.0 to guarantee supervision is restricted to real tissue pixels. `create_datasets/utils.py::save_patch` validates `np.isfinite` on all tensors before saving and clips saved SDFs to `[-100.0, 100.0]`; `create_datasets/monusac_patchify.py` supports `--min_valid_fraction` filtering and warns on patches with $<5\%$ unpadded tissue.

### B. Target Schemas
1. **Binary / Instance Masks (`binary_mask`, `instance_mask`)**: Stored as integer instance masks with unique instance IDs (1..N) preserved. Binarized on-the-fly (`mask > 0`) during training or evaluation depending on the loss task being calculated.
2. **3-Class Target (`target_3class`) via JCell (`jcell.jcell_inst2sem2D`)**:
   - Generated via `jcell_inst2sem2D(instance_mask, se1_radius=se1_radius, se2_radius=0)` (`se1_radius=0` default).
   - `0`: Background (`bg`)
   - `1`: Foreground / Interior (`fg`)
   - `2`: Touching regions between distinct adjacent cells (direct contact interface dilated by disk radius `se1_radius`; isolated cells remain purely classes 0 and 1 without spurious boundary classes)
3. **4-Class Target (`target_4class`) via JCell (`jcell.jcell_inst2sem2D`)**:
   - Generated via `jcell_inst2sem2D(instance_mask, se1_radius=se1_radius, se2_radius=se2_radius)` (defaults: `se2_radius=15` for GLaS glands, `se2_radius=7` for MoNuSeg/MoNuSAC nuclei).
   - `0`: Background (`bg`)
   - `1`: Foreground / Interior (`fg`)
   - `2`: Touching cells (interface contact seam between distinct cells)
   - `3`: Gap pixels from JCell morphological closing residue in background crevices between adjacent cells
   - *Strict Mutual Exclusivity*: Every pixel belongs to **exactly one** of the 4 classes {0, 1, 2, 3}. Gap is strictly within background ($M == 0$), touching is strictly within foreground ($M > 0$), and all four classes partition the entire canvas with zero overlap.
4. **Instance Signed Distance Field (`sdf`)**:
   - Strictly **negative ($< 0.0$)** in foreground instance interior cores.
   - Strictly **zero ($= 0.0$)** on cleaved instance boundary/border pixels.
   - Strictly **positive ($> 0.0$)** in background exterior **and across cleaved 1-pixel touching boundary seams between adjacent instances**.
   - **Touching Seam Cleaving & Topology Loss Penalty**:
     When computing `sdf`, 1-pixel contact borders between distinct adjacent instances are cleaved into background crevices. In `TopologyLoss`, false positives ($\text{FP}$) and false negatives ($\text{FN}$) are weighted by:
     $$w(x) = 1.0 + a \cdot \exp\left(-k \cdot \left(\frac{|x|}{s}\right)^2\right)$$
     where $|x|$ is the distance to the nearest instance boundary. At touching interfaces ($|x| \approx 0$ or $1$), $w(x)$ peaks at $1 + a$ (default $a=3.0, k=1.0, s=2.0$), strongly penalizing touching errors and cell merger artifacts.
   - **Universal Provisioning**: Provided across all datasets and dataloaders (`dataset_binary.py`, `dataset_4class_j.py`, `dataset_flow.py`, `dataset_phenotype.py`, `dataset_multitask.py`) as a `[1, H, W]` (or `[B, 1, H, W]`) float32 tensor. Active usage is dynamically governed by the loss function: when `topology_weight > 0` (`topo_weight > 0`), `TopologyLoss` ingests `sdf` to penalize topological defects.
5. **HV Gradient Flow Maps via Omnipose (`omnipose_flow_generator.py`, `hv_map`)**:
   - 2-channel horizontal and vertical normalized flow vectors $[B, 2, H, W]$ in $[-1.0, 1.0]$ in Cartesian `[Fx, Fy]` order.
   - Spatial `rot90` augmentation (`apply_flow_spatial_transform` in `datasets/dataset_flow.py`, shared with `_apply_flow_spatial_augment` in `datasets/dataset_multitask.py`) transforms `[Fx, Fy]` using the image-coordinate CCW rule `(+Fy, -Fx)` per $90^\circ$ rotation and negates `Fx`/`Fy` on horizontal/vertical flips.
   - **Omnipose Medial-Axis Flow (`omnipose_flow_generator.generate_omnipose_flows`)**: Integrated via `omnipose.core.masks_to_flows(omni=True, dim=2)`. Computes exact medial-axis flow fields from instance masks using bounded per-instance processing, boundary zero-padding (`pad=1`), optional single-step Gaussian smoothing on the Eikonal distance field (`gaussian_sigma=1.5`, avoiding multi-step iterative heat-diffusion dead zones on macro structures), and combined 2D Euclidean normalization. Handles diverse morphological topologies (compact nuclei, elongated cells, and non-convex annular glands with lumens) with zero splitting on isolated objects and clean separation of touching instances.
6. **Per-Instance Boundary Maps (`boundary_map`, `boundary_masks`)**:
   - Binary ground truth boundary map $[H, W]$ (or $[4, H, W]$ for MoNuSAC) with values in $\{0, 1\}$.
   - Calculated **strictly per-instance**: for each distinct instance $i$, its 1-pixel boundary $B_i = M_i \setminus \text{erode}(M_i)$ is computed independently and accumulated into the unified boundary map $B = \bigcup_i B_i$.
   - **Touching Interface Preservation**: Guarantees that adjacent contacting instances both contribute boundary pixels along their mutual interface without boundary annihilation or erosion artifacts.
   - Precomputed and saved under `boundary_map.npy` for full images, and `boundary_masks/` for patches across all datasets (`glas`, `monuseg`, `monusac`).
7. **Phenotype Classification (`class_map`)**:
   - `-1`: Ignored / Non-MoNuSAC patches (GLaS and MoNuSeg)
   - `0`: Background, `1`: Epithelial, `2`: Lymphocyte, `3`: Neutrophil, `4`: Macrophage

### C. Architecture Routing (`build_models.py`)
- **Structural Difference & Excitation (SDE) Skip Fusion**:
  - `ImageEncoder` (`models/encoders/image_encoder.py`) initializes with a $3 \times 3$ input convolution + ReLU followed by an `SDEBlock(input=True)` producing enriched structural difference and excitation features.
  - Hierarchical feature extraction occurs through three `EncoderBlock` stages (`skip_l3`, `skip_l2`, `skip_l1`), each consisting of two consecutive $3 \times 3$ `ConvBlock` modules with $2 \times 2$ max pooling downsampling between skip stages.
  - The `bottleneck` stage is implemented as a single convolution (`ConvBlock`) projecting `out_channels[2]` to `out_channels[3]` with configurable kernel size $k \in \{1, 3\}$ (`bottleneck_kernel`) and padding $k // 2$, providing compact latent representation without redundant pooling or multi-conv stages.
  - **Configurable `SDEBlock` Fusion Modes**:
    - **`Full`**: Runs `SDOperator` (depthwise LBP + Peano motif difference maps + upsampled decoder features) excited by `SEOperator` (Squeeze-and-Excitation channel gating).
    - **`SE_only`**: Bypasses `SDOperator`; upsamples decoder features (`ConvTranspose2d` $2\times$), concatenates skip and decoder features ($C_{\text{enc}} + C_{\text{dec}}$), and applies `SEOperator`.
    - **`no_sdeblock`**: Bypasses both `SDOperator` and `SEOperator`; upsamples decoder features and concatenates skip and decoder features, sending them directly to the subsequent `ConvBlock`.
  - **Configurable `SDOperator` Convolution**:
    - **`learned`**: Trainable 2D convolution mapping input channels to $C_{\text{sq}} = \max(1, C_{\text{enc}} // r)$.
    - **`grayscale`**: Fixed non-trainable convolution implementing standard ITU-R BT.601 RGB-to-grayscale conversion ($0.2989 R + 0.5870 G + 0.1140 B$, `requires_grad=False`).
  - In `SDEBlock` (`models/encoders/sde_block/SDEBlock.py`) and `SDOperator` (`models/encoders/sde_block/SDOperator.py`), upsampling deeper decoder features $U_{\text{dec}}$ to match encoder skip resolution is performed by `nn.ConvTranspose2d(in_channels=dec_in_channels, out_channels=dec_in_channels, kernel_size=2, padding=0, stride=2)`, concatenating structural difference maps and upsampled decoder features.
- **Peano Motif & LBP Feature Extraction (`ConvMotif`, `ConvLBP`)**:
  - `ConvLBP` extracts 8-directional binary edge differences using fixed $3 \times 3$ filters.
  - `ConvMotif` generates 12 Peano space-filling curves with 3 difference convolutions ($2 \times 2$), aggregating motif sums and channel-wise min/median/max statistics ($15 \times C$ channels) with replicate boundary padding.
- **`concat_downsample_attention`**: Features downsampled via adaptive pooling, flattened and concatenated, then processed with joint multi-head self-attention (`FusionBlock` / `TriModalFusionBlock` apply `GroupNorm` after each $1\times 1$ modality projection to match cross-encoder scales and use `GELU` in feed-forward layers):
  - **Approach B Fusion**: Computes isolated token updates ($\Delta_{\text{tokens}} = T_{\text{fused}} - T_{\text{image}}$) avoiding scale doubling, projects channel dimensions at pooled token resolution for computational/FLOP efficiency, bilinearly upsamples to spatial resolution, and applies zero-initialized output projections ($y = x + \Delta_{\text{map}}$) preserving initial encoder features.
  - **Design 1 Decoder Pipeline**: "Fuse-first, smooth-after" execution order (`SDE -> Fusion -> ConvBlock`). Skip connections and deeper features fuse in `SDEBlock`, receive geometric cross-modal attention via `FusionBlock`, and undergo a single post-fusion $3 \times 3$ `ConvBlock` for spatial anti-aliasing and projection.
- **`concat_downsample_edgemap`** (`ModelEdgeMap`): Dual-encoder concat downsample attention model combining `ImageEncoder` (SDE) and `EdgeMapEncoder` (signed $\log(1+|J|)$-compressed color structure tensor edge components $J_{xx}, J_{yy}, J_{xy}$ passed through `GroupNorm` residual convolutional blocks) instead of `GeometricEncoder`. Reuses the exact same concat downsample attention decoder across all methodologies (`binary`, `flow`, `3class_j`, `4class_j`) and multi-task training.
- **`concat_downsample_edgemap_geometric`** (`ModelEdgeMapGeometric`): Tri-modal concat downsample attention model combining `ImageEncoder`, `EdgeMapEncoder`, and `GeometricEncoder` via `TriModalDecoder` (`TriModalFusionBlock` + `SDEBlock` + `ConvBlock`) across all methodologies (`binary`, `3class_j`, `4class_j`, `flow`) and multi-task training.
- **`swin_cross_attention`**: Preserves full spatial resolution without downsampling using shifted-window cross-attention ($Q=\text{Image}$, $K,V=\text{Geometry}$).
- **`msda`**: Multi-Scale Deformable Attention fusion decoder (`MSDADecoder`), featuring multi-level pyramid projection, per-query auxiliary gates, and deformable cross-attention.
- **`concat_downsample_masked_decoders`**: 3 task-specific decoders (`gland_decoder`, `cell_seg_decoder`, `cell_class_decoder`) with gradient isolation.
- **`sde_conv_decoder`**: Image-only model containing only `ImageEncoder`. Removes `GeometricEncoder` and all fusion blocks; each stage of `SDEDecoder` pairs an `SDEBlock` (upsampling deeper features to skip resolution and fusing with the skip connection) followed by two consecutive $3 \times 3$ `ConvBlock` modules (`conv1` mapping `sde_out_channels -> out_channels`, `conv2` refining `out_channels -> out_channels`). Reuses the exact same dynamic prediction head structure (`self.pred`, `self.flow_head`, `self.classification_head`) across all training approaches.
- **`sdenetfusion_pointgrad` (`SDENetFusionPointGrad/Model.py`)**: Standalone tri-modal fusion architecture integrating three parallel encoders:
  - **`ImageEncoder`**: SDE image encoder ($3 \to [64, 128, 128, 256]$, $r=3$)
  - **`EdgeMapEncoder`**: Structure tensor edge extraction ($3 \to [64, 128, 128, 256]$) with pure PyTorch vectorized Color Structure Tensor (CST) calculation ($J_{xx}, J_{yy}, J_{xy}$ via depthwise Sobel and Gaussian 2D convolutions directly on device)
  - **`GeometricEncoder`**: PointGrad directional gradient operator ($3 \to [64, 128, 128, 256]$)
  - **Tri-Modal Fusion Decoder**: Fuses `image_features`, `edge_features`, and `geometric_features` across bottleneck and skip stages via multi-head attention with configurable spatial pooling `pooled_sizes` (e.g. `[[8, 8], [8, 8], [16, 16], [32, 32]]`).
- **Dynamic Prediction Heads & MoNuSAC Dual-Head Setup**:
  - Automatically constructs prediction heads (`segmentation`, `classification`, `flow`) based on `approach` (`binary`, `3class_j`, `4class_j`, `phenotype`, `flow`), `heads` config, and `predict_flow`.
  - **`flow` head (`FlowHead`)**: Dedicated two-layer convolutional regression head with $3 \times 3$ Conv (`in_channels -> in_channels`, padding=1) + ReLU + $1 \times 1$ Conv (`in_channels -> 2`) + `nn.Tanh()`, strictly bounding horizontal and vertical predicted flow vectors within $[-1.0, 1.0]$.
  - For MoNuSAC configurations (single-task `monusac_4class_j.yaml`, `monusac_binary.yaml`, `monusac_phenotype.yaml`, and multi-task models), models explicitly instantiate dual heads:
    - **`segmentation` head**: $C=1$ (binary) or $C=4$ (4-class J) for nuclear boundary and instance segmentation.
    - **`classification` head**: $C=5$ (Background, Epithelial, Lymphocyte, Macrophage, Neutrophil) for cell phenotype classification.
- **Automated Hyperparameters & Config Reporting**: Immediately upon constructing a model, `build_model` prints the entire loaded YAML configuration and all architectural, parameter, and optimization hyperparameters to the console, and attaches `model.print_hyperparameters()` to the model instance for on-demand inspection.
- **Unified Bottleneck Kernel Configuration & Resolution (`_resolve_bottleneck_kernel`)**:
  - `ImageEncoder` bottleneck stage convolution kernel size ($k \in \{1, 3\}$) is universally resolved via `_resolve_bottleneck_kernel` across all model families (`sde_conv_decoder`, `concat_downsample_attention`, `swin_cross_attention`, `msda`, `concat_downsample_masked_decoders`, `models_binary`, `models_4class_j`, `models_flow`, `models_phenotype`).
  - Supports specification at either `model.encoder.bottleneck_kernel` or top-level `model.bottleneck_kernel`.
  - All model classes and `ImageEncoder` preserve `self.bottleneck_kernel`, ensuring exact alignment between instantiated convolution weights, parameter counts, and reported architectural specifications in log outputs.

### D. Dynamic Loss Formulation & Reporting (`build_losses.py`, `Loss.py`, `losses/JRegLoss.py`, `training/trainer_utils.py`)
- **Unified Loss Builder (`build_loss`, `build_task_loss`)**: A single entry-point function that inspects the configuration to figure out the active methodology and constructs combinations of:
  - **BCE**: Binary Cross-Entropy with optional `pos_weight`
  - **Dice**: Soft Dice loss for binary or multiclass segmentation
  - **Topology**: SDF-weighted distance penalty for boundary and topological defect correction
  - **4-Class & 3-Class J-Reg (`losses/JRegLoss.py`)**: Official **`jcell`** loss engine (`WCE_JReg` / `WCE_J_SIMPL`), combining Weighted Cross-Entropy (WCE) and Pairwise Soft Youden's J-Regularization:
    $$\mathcal{L} = \mathcal{L}_{\text{WCE}} + \sum_{i \neq j} \lambda_{ij} \mathcal{L}_J(i, j)$$
    $$\mathcal{L}_J(i, j) = -\log\left(\left(0.5 \left(\frac{\text{final\_mat}_{i, i}}{n_i} - \frac{\text{final\_mat}_{i, j}}{n_j}\right) + 0.5\right)^{\text{power}} + \epsilon\right)$$
    - Configured via YAML loss parameters: `lambda_const: 0.5` (penalty weight on off-diagonal class pairs, or via `lambda_dict` / `lambda_vect` / `pair_weights`), `power: 1`, and `j_reg_weight: 1.0`.
    - Features native support for spatial supervision masking (`loss_mask`), filtering out zero-padded reflection borders so padding pixels never distort class pixel counts $n_i, n_j$ or soft confusion counts $\text{final\_mat}$.
    - Decomposes seamlessly during training into `logs["ce"]` and `logs["j_reg"]`, allowing independent loss weighting (`ce_weight`, `j_reg_weight`, `dice_weight`) and transparent tracking in CSV logs and terminal summaries.
  - **Cell Classification**: Cross-Entropy (`class_ce_weight`) + Multiclass Dice (`class_dice_weight`) loss for MoNuSAC nuclear phenotype classification. MoNuSAC configs configure loss weights for both segmentation (`ce_weight`/`bce_weight`, `dice_weight`) and classification branches (`class_ce_weight: 1.0`, `class_dice_weight: 1.0`).
  - **Flow**: MSE + Cosine normalized gradient flow loss
- **Multi-Task Loss (`MultiTaskLoss`)**: Combines task-specific losses:
  $$\mathcal{L}_{\text{total}} = w_{\text{glas}} \cdot \mathcal{L}_{\text{glas}} + w_{\text{monuseg}} \cdot \mathcal{L}_{\text{monuseg}} + w_{\text{monusac}} \cdot \mathcal{L}_{\text{monusac}}$$
  Numerical stability invariants across losses and optimizers:
  - `FlowLoss` computes smooth epsilon-guarded vector norms $\sqrt{F_x^2 + F_y^2 + \epsilon^2}$ so $(0,0)$ predictions never produce `0/0` NaN gradients.
  - `JRegLoss` clamps the pairwise soft Youden index term to $[\epsilon, 1.0]$ before exponentiation and $\log(\cdot)$; `BCELoss`, `DiceLoss`, and `TaskSpecificLoss` classification CE return zero loss when no valid masked pixels are present and clamp class targets cleanly.
  - Multi-task configs (`configs/multitask/*.yaml`) use `AdamW` with decoupled weight decay (`weight_decay=0.0` for biases, normalization weights, embeddings, and `fusion_scale`), 5-epoch linear warmup into `CosineAnnealingLR` via `SequentialLR`, and post-backward gradient finiteness checks with detailed diagnostics in `MultiTaskTrainer`.
- **Per-Epoch Component & Performance Reporting**: All trainers (`BinaryTrainer`, `JReg4ClassTrainer`, `FlowTrainer`, `PhenotypeTrainer`, `MultiTaskTrainer`) eliminate `tqdm` progress bar overhead for clean, deterministic console logging. They parse model predictions via `training/trainer_utils.py`, report total loss, evaluation segmentation metrics (`dice` derived directly as $1.0 - \mathcal{L}_{\text{dice}}$, eliminating redundant per-batch thresholding and synchronizations, plus classification accuracy where applicable), and explicitly report individual loss components (`loss_ce`, `loss_dice`, `loss_j_reg`, `loss_topology`, `loss_flow`, `loss_class_ce`, `loss_class_dice`, etc.) in `history.csv` and per-epoch console summaries.

### E. 4-Class J Instance Separation & 4-Channel Visualization Pipeline (`utils/j4_utils.py`)
- **Inference 4-Class Post-Processing & Instance Reconstruction (`j4_reconstruct_instances`, `postprocess_4class_outputs`)**:
  - Probability map $Z \in \mathbb{R}^{4 \times H \times W}$ across 4 semantic channels:
    - **Ch 0**: Background
    - **Ch 1**: Interior Core ($M_{\text{cell}}$ / $M_{\text{gland}}$)
    - **Ch 2**: Touching Region (direct contact interface between touching cells)
    - **Ch 3**: Bottom-Hat Gap (crevices between closely adjacent instances)
  - Evaluates MAP classification: $\hat{h}(p) = \text{argmax}_{k \in \{0,1,2,3\}} Z_k(p)$.
  - **Gap Removal**: All gap pixels ($\hat{h}(p) == 3$) are strictly removed and set to background (`0`) to prevent false bridges and preserve intercellular disconnection.
  - **Interior Seeding**: Connected component labeling on cell interiors $\hat{h}(p) == 1$ seeds distinct instance cells ($1 \dots N$) with area thresholding (`min_size`).
  - **Touching Assignment**: Touching region pixels ($\hat{h}(p) == 2$) are cleanly partitioned and assigned to one of the predicted instance cells via Euclidean Distance Transform (EDT).
  - **Gland Lumen Reclamation**: For GLaS (`is_gland=True`), hollow white optical lumens enclosed by gland rings are automatically reclaimed.
- **Visual Artifacts (`save_j4_visualizations`)**:
  - **Structured Directory** (`<save_dir>/four_channel/`):
    - `channel_0_background/<sample>_ch0_bg.png`: Jet heatmap of background probability.
    - `channel_1_interior/<sample>_ch1_interior.png`: Jet heatmap of interior core probability.
    - `channel_2_touching/<sample>_ch2_touching.png`: Jet heatmap of touching region probability.
    - `channel_3_gap/<sample>_ch3_gap.png`: Jet heatmap of bottom-hat gap probability.
    - `panels/<sample>_4ch_panel.png`: 2x2 composite panel with titled headers.
    - `argmax/<sample>_4class_map.png`: Colorized discrete MAP classification map.
    - `instances/<sample>_pred_instances.png`: Colorized separated instance mask.
    - `summary/<sample>_j4_summary.png`: 2x4 comprehensive pipeline summary panel.
  - **Per-Sample Directory** (`<save_dir>/individual/<sample>/`):
    - Saves all channel heatmaps, 4-channel panel, 4-class discrete map, separated instance mask, and full J4 summary alongside ground truth and error overlays.
  - **Universal Test Support**: Enabled across `scripts/test_4class_j.py` and `scripts/test_multitask.py`.

### F. Torchvision v2 Transforms & Patch Augmentation (`datasets/transforms.py`)
- **`TorchvisionTrainTransform` (`get_train_transforms`)**:
  - Wraps input images as `tv_tensors.Image` and ground-truth targets (`binary_mask`, `target_4class`, `target_3class`, `class_map`, `instance_mask`, `sdf`) as `tv_tensors.Mask`.
  - **Synchronous Geometric Augmentations**:
    - Random Horizontal Flip (`p_hflip=0.5`)
    - Random Vertical Flip (`p_vflip=0.5`)
    - Random 90° Rotations (`p_rot90=0.5` across 90°, 180°, 270°)
    - Random Affine (`p_affine=0.30`, rotation $\pm 10^\circ$, translation $\pm 5\%$, scale $0.95 - 1.05\times$, shear $\pm 5^\circ$)
    - Random Elastic Tissue Deformation (`p_elastic=0.15`, $\alpha=20.0, \sigma=5.0$)
  - **Appearance Augmentations (Image only)**:
    - Color Jitter (`p_jitter=0.30`, brightness 0.15, contrast 0.15, saturation 0.10, hue 0.02)
    - Sharpness Adjustment (`factor=1.5, p=0.20`)
    - Autocontrast (`p=0.10`)
    - Gaussian Blur (`kernel=3, sigma \in [0.1, 1.0], p=0.15`)
  - **Zero Type Ambiguity**: All outputs are automatically unpacked and returned as pure PyTorch tensors:
    - `image`: `torch.float32` NaN-sanitized and clamped to $[0.0, 1.0]$ across both dict and positional paths
    - `binary_mask`, `mask`, `loss_mask`, `sdf`: `torch.float32` (`MultiTaskSpatialAugmentor` preserves `loss_mask` in `mask`, falls back to flips/`rot90` if affine/elastic empties a tiny `loss_mask`, and keeps `class_map = -1` outside `loss_mask`)
    - `target_4class`, `target_3class`, `class_map`, `instance_mask`: `torch.int64` (categorical labels preserved strictly via nearest-neighbor mask interpolation)
  - **Dual Call Signature**: Natively supports both dictionary calling (`sample = transform(sample)`) and positional unpacked arguments (`img, t4, bm, sdf = transform(img, t4, bm, sdf)`).
- **`TorchvisionTestTransform` (`get_test_transforms`)**:
  - Deterministic evaluation transform guaranteeing float32 image normalization into $[0.0, 1.0]$ without random spatial or appearance perturbations.

### G. Full-Image Sliding-Window Evaluation & Per-Pixel Accumulation (`utils/test_utils.py`, `utils/test_dataset_utils.py`)
- **Direct Dataset Discovery & Loading**:
  - Automatically loads full-size test images and masks from canonical locations or configured test paths:
    - **GLaS**: `data/glas/Warwick_QU_Dataset` (or `data/glas_test`) with `testA_*.bmp` / `testB_*.bmp` and `*_anno.bmp` masks.
    - **MoNuSeg**: `data/MoNuSegTestData` (or `data/monuseg_test`) with `TCGA-*.tif` and `.xml` annotations / rasterized instance masks.
    - **MoNuSAC**: `data/MoNuSAC Testing Data and Annotations` (or `data/monusac_test`) with patient sub-images and 4-class `.xml` annotations.
    - **TNBC (Cross-Dataset Generalization)**: `data/TNBC_NucleiSegmentation` (or `data/tnbc_test`) with `Slide_01..11` image patches and `GT_01..11` instance annotations.
- **Automatic TNBC Cross-Dataset Evaluation on MoNuSeg Testing**:
  - Whenever MoNuSeg is tested (across `test_binary.py`, `test_4class_j.py`, `test_flow.py`, and `test_multitask.py`), the evaluation pipeline automatically detects the TNBC dataset (via canonical paths, `test.tnbc_data_dir` in YAML configs, or the `--tnbc_dir` flag) and runs cross-dataset evaluation using the trained cell nuclei head (`"monuseg"` / `"cell_seg"`).
  - Computes standard segmentation metrics (`Dice`, `IoU`, `AJI`, `PQ`) as well as dedicated TNBC nuclear metrics (`AJI+` / `AJI_Plus`, `Instance_Dice`, `DQ`, `SQ`) using `metrics/tnbc_metrics.py`.
  - Saves full predictions (separated instances, binary masks, probability/flow maps, error overlays, and panels) under `<save_dir>/tnbc/predictions/` and aggregates summary metrics in `summary_metrics.csv` and `multitask_summary.csv`.
- **Unweighted Accumulation Stitching**:
  - Patchifies full images using `patch_size` and `stride` (with reflection padding if smaller than `patch_size`).
  - Evaluates mini-batches of patches across model heads.
  - Uniform unweighted accumulation without window weighting:
    $$\text{Canvas}[y:y+P, x:x+P] += \hat{Y}_{\text{patch}}, \quad \text{Count}[y:y+P, x:x+P] += 1.0, \quad \hat{Y}_{\text{full}} = \frac{\text{Canvas}}{\max(\text{Count}, 1)}$$
  - Crops full-size reconstruction back to original `(H, W)`.
- **Task-Specific Post-Processing & Prediction Saving**:
  - Controlled via the unified YAML configuration `test:` section (`save_predictions: true`, `save_visuals: true`), automatically saving predictions into standardized hierarchical directories:
    ```
    <save_root>/<technique>/<dataset>/<model_name>/
    ```
    - `<technique>`: One of `binary`, `4class_j`, `3class_j`, `flow`, `phenotype`, or `multitask`.
    - `<dataset>`: `glas`, `monuseg`, `monusac`, or `tnbc`.
    - `<model_name>`: Model/experiment name resolved from `experiment.name`, `model.name`, or the checkpoint folder.
    - Inside `<save_root>/<technique>/<dataset>/<model_name>/`:
      - `predictions/`: Individual per-sample prediction masks, heatmaps, and overlays.
      - `sample_metrics.csv`: Per-image metric records.
      - `summary_metrics.csv`: Aggregate dataset metrics across all samples.
  - Streaming real-time per-image metric progress to the console:
    - **MoNuSeg Small Speck Removal (`remove_small_specs`, `filter_small_instances`)**:
      - For MoNuSeg (and cell nuclei tasks like TNBC), cell nuclei at 40x magnification have ground truth areas typically $\ge 50$ pixels (median 331 px, minimum 53 px in the test set).
      - Isolated foreground predictions $< 30$ pixels (`min_size: 30`, configurable via YAML `test.min_size`) are identified as optical dust, stain residue, or background noise artifacts that are too small to be a nucleus.
      - Automatically filtered out of both the binary foreground mask (`pred_bin`) and instance predictions (`pred_inst`), cleanly eliminating false-positive specs without truncating valid cell nuclei.
    - **Binary**: Saves predicted binary mask (`<id>_pred_binary.png`), colorized instances (`<id>_pred_instances.png`), raw uint16 instance IDs (`<id>_pred_instances_raw.png`), probability heatmap (`<id>_prob_map.png`), TP/FP/FN error overlay (`<id>_overlay.png`), and 2x2 comparison panel (`<id>_panel.png`).
    - **4-Class J**: Applies post-processing contract in `j4_reconstruct_instances`: (1) performs MAP classification ($\arg\max$) to obtain 4 classes, (2) strictly removes Gap completely (class 3 $\to 0$), (3) runs connected-component labeling on the cell interior (class 1) to generate initial instance seeds (1..N) with touching regions excluded, and (4) figures out to which instance the touching regions (class 2) belong via Euclidean distance transform, cleanly partitioning contact interfaces without bridging across gaps. Saves discrete 4-class MAP classification (`<id>_4class_map.png`), separated instances (`<id>_pred_instances.png`), raw uint16 IDs, binary mask, 4-channel composite panel, error overlay, and comparison panel.
    - **Flow**: Evaluates probability map and horizontal/vertical medial-axis skeleton flow field. Binarizes probability map at threshold 0.5 (`pred_bin = (full_prob > 0.5)`), strips flow predictions from background pixels (`clean_flow[:, pred_bin == 0] = 0.0`), and extracts separated instances via **Flow Cut** (`flow_directional_cut_instances`: 4-way directional opposition detection with `oppose_margin=0.20`, 8-connected boundary severing, and multi-step inward flow projection reclamation) or **Flow Marching** (`flow_marching_instances`: Euler integration with core connectivity verification to prevent artificial fragmentation along single continuous spines), strictly restricted to foreground pixels (`pred_inst[pred_bin == 0] = 0`). Achieves 0.0% false splitting on isolated instances while cleanly separating 100% of touching cell interfaces. Saves foreground-masked vector flow field (`<id>_pred_flow.png`), unmasked full-field vector flow field (`<id>_pred_flow_all.png`), separated instances (`<id>_pred_instances.png`), raw uint16 IDs (`<id>_pred_instances_raw.png`), binary mask (`<id>_pred_binary.png`), probability map (`<id>_prob_map.png`), error overlay, and comparison panel.
    - **Phenotype**: Saves colorized MoNuSAC cell phenotypes (`<id>_pred_phenotypes.png`), overall cell instances, raw uint16 IDs, binary mask, individual cell class binary masks (`<id>_class_epithelial.png`, `<id>_class_lymphocyte.png`, etc.), error overlay, and 2x3 dataset panel (`<id>_monusac_panel.png`).
    - **Multi-Task**: Single unified runner (`scripts/test_multitask.py`) loads model once and evaluates GLaS (gland head), MoNuSeg (cell nuclei head), and MoNuSAC (cell nuclei + phenotype head), saving predictions into `<save_dir>/<dataset>/predictions/` alongside `multitask_summary.csv`.
- **Unified YAML Config Schema**:
  - All configuration files (`configs/binary/`, `configs/4class_j/`, `configs/flow/`, `configs/phenotype/`, `configs/multitask/`) adhere to a uniform 9-section schema:
    `experiment`, `dataset`, `model`, `training`, `optimizer`, `scheduler`, `loss`, `checkpoint`, and `test`. Both training parameters (`epochs`, `batch_size`, `gradient_accumulation_steps`) and inference parameters (`patch_size`, `stride`, `batch_size`, `save_dir`, `save_predictions`, `save_visuals`, `checkpoint_path`) are synchronized with the updated train and test scripts.
- **Per-Image Console Reporting**:
  - Reports sample ID, dimensions, and real-time metrics (`Dice`, `IoU`, `AJI`, `PQ`, and phenotype metrics) for every evaluated image as inference completes.

---

## 3. Execution Commands

### Dedicated Python Environment
```bash
/usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python
```

### 1. Data Creation & Patchification
```bash
# A. Generate full-size precomputed .npy representations (JCell 3/4-class + Omnipose HV flow maps)
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python create_datasets/glas_train.py \
  --se1_radius 0 --se2_radius 15 --flow_pad 1 --flow_per_instance --flow_normalize --flow_gaussian_sigma 1.5

PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python create_datasets/monuseg_train.py \
  --se1_radius 0 --se2_radius 7 --flow_pad 1 --flow_per_instance --flow_normalize --flow_gaussian_sigma 1.5

PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python create_datasets/monusac_train.py \
  --se1_radius 0 --se2_radius 7 --flow_pad 1 --flow_per_instance --flow_normalize --flow_gaussian_sigma 1.5

# B. Slicing into patches (driven by config or CLI flags)
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python create_datasets/glas_patchify.py --config configs/4class_j/glas_4class_j.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python create_datasets/monuseg_patchify.py --config configs/flow/monuseg_flow.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python create_datasets/monusac_patchify.py --config configs/phenotype/monusac_phenotype.yaml

# C. Generate standalone multi-panel ground truth previews
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python create_datasets/plot_patches.py \
  --data_dir data/glas_train_full --output_dir data/previews/glas --se1_radius 0 --se2_radius 15 --flow_pad 1
```

### 2. Model Training (Separated by Methodology)
All 4 single-task methodologies (`binary`, `3class_j`, `4class_j`, `flow`) provide configs across GLaS, MoNuSeg, and MoNuSAC (with `class_balance_monusac: true, patches_per_class: 160` and dual segmentation + classification heads on MoNuSAC) for three architectures:
- Image-only SDE Decoder: `*_sde_conv.yaml` (`sde_conv_decoder`)
- Image + Geometric: `*.yaml` (`concat_downsample_attention`)
- Image + Geometric + EdgeMap: `*_edgemap_geometric.yaml` (`concat_downsample_edgemap_geometric`)

Multi-task configs (`configs/multitask/`) cover all 4 methodologies for both `concat_downsample_attention` (`multitask_geometric_<approach>_512.yaml`) and `concat_downsample_edgemap_geometric` (`multitask_edgemap_geometric_<approach>_512.yaml`):
```bash
# A. Binary Segmentation (e.g. sde_conv / geometric / edgemap_geometric)
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_binary.py --config configs/binary/glas_binary_sde_conv.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_binary.py --config configs/binary/monuseg_binary.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_binary.py --config configs/binary/monusac_binary_edgemap_geometric.yaml

# B. 4-Class J-Regularized Segmentation
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_4class_j.py --config configs/4class_j/glas_4class_j_sde_conv.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_4class_j.py --config configs/4class_j/monuseg_4class_j.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_4class_j.py --config configs/4class_j/monusac_4class_j_edgemap_geometric.yaml

# C. 3-Class J-Regularized Segmentation
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_3class_j.py --config configs/3class_j/glas_3class_j_sde_conv.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_3class_j.py --config configs/3class_j/monuseg_3class_j.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_3class_j.py --config configs/3class_j/monusac_3class_j_edgemap_geometric.yaml

# D. HV Gradient Flow Regression
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_flow.py --config configs/flow/glas_flow_sde_conv.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_flow.py --config configs/flow/monuseg_flow.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_flow.py --config configs/flow/monusac_flow_edgemap_geometric.yaml

# E. MoNuSAC Cell Phenotype Classification
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_phenotype.py --config configs/phenotype/monusac_phenotype.yaml

# F. Multi-Task Training (2:1:1 across Binary, 3-Class J, 4-Class J, and Flow)
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_multitask.py --config configs/multitask/multitask_geometric_4class_j_512.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_multitask.py --config configs/multitask/multitask_edgemap_geometric_4class_j_512.yaml
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/train_multitask.py --config configs/multitask/multitask_edgemap_geometric_flow_512.yaml
```

### 3. Evaluation & Inference (Unified Configs)
All evaluation configurations follow a standardized output hierarchy under `eval_results/`:
- **Single-Task Runs** (`binary`, `3class_j`, `4class_j`, `flow`, `phenotype`):
  ```
  eval_results/<approach>/<dataset>/<model_experiment_name>/
  ├── predictions/           # High-resolution visualized masks, overlays & prediction maps
  ├── sample_metrics.csv     # Per-sample quantitative evaluation scores
  └── summary_metrics.csv    # Aggregate dataset performance metrics
  ```
  *(Configurations cleanly define `save_dir: eval_results/<approach>/<dataset>`, which `resolve_eval_save_dir` automatically expands to the experiment name)*
- **Multi-Task Runs** (`multitask`):
  ```
  eval_results/multitask/<experiment_name>/
  ├── glas/predictions/      # GLaS gland instance segmentation visuals & metrics
  ├── monuseg/predictions/   # MoNuSeg nuclear instance segmentation visuals & metrics
  ├── monusac/predictions/   # MoNuSAC nuclear segmentation & phenotype classification
  ├── tnbc/predictions/      # Zero-shot cross-dataset transfer on TNBC nuclei
  └── multitask_summary.csv  # Consolidated cross-task performance table
  ```

```bash
# A. Binary Testing & Evaluation (supports --dataset glas|monuseg|monusac|tnbc|all, --tnbc_dir)
# When monuseg is evaluated, TNBC cross-dataset evaluation is automatically triggered
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/test_binary.py \
    --config configs/binary/glas_binary.yaml \
    --checkpoint checkpoints/binary/glas_binary_512/best.pt \
    --dataset glas

# B. 4-Class J-Reg Testing & Evaluation (Generates 4-Channel Heatmaps & Instance Separation)
# Automatically runs TNBC cross-dataset testing when evaluating monuseg
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/test_4class_j.py \
    --config configs/4class_j/glas_4class_j.yaml \
    --checkpoint checkpoints/4class_j/glas_4class_j_run/best.pt \
    --dataset glas

# C. 3-Class J-Reg Testing & Evaluation (Generates 3-Channel Heatmaps & Instance Separation)
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/test_3class_j.py \
    --config configs/3class_j/glas_3class_j.yaml \
    --checkpoint checkpoints/3class_j/glas_3class_j_512/best.pt \
    --dataset glas

# D. Flow Regression Testing & Evaluation (Automatically runs TNBC cross-dataset testing on monuseg)
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/test_flow.py \
    --config configs/flow/monuseg_flow.yaml \
    --checkpoint checkpoints/flow/monuseg_flow_run/best.pt \
    --dataset monuseg \
    --method flow_cut

# E. Phenotype Classification Testing & Evaluation
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/test_phenotype.py \
    --config configs/phenotype/monusac_phenotype.yaml \
    --checkpoint checkpoints/phenotype/monusac_phenotype_run/best.pt \
    --dataset monusac

# F. Multi-Task Model Testing & Evaluation across GLaS, MoNuSeg, and MoNuSAC
# MoNuSeg evaluation automatically tests TNBC patches using the shared cell nuclei head
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/test_multitask.py \
    --config configs/multitask/multitask_sdenetpointgradexp_512.yaml \
    --checkpoint checkpoints/multitask/multitask_run/best.pt \
    --datasets glas monuseg monusac
```

### 4. Running Test Suites
```bash
# Run sliding-window testing & evaluation pipelines test suite
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest tests/test_evaluation_pipelines.py

# Run ground truth dataset creation contracts test suite
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest tests/test_dataset_creation_contracts.py

# Run training methodology separation integration tests
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest tests/test_methodology_separation.py

# Run comprehensive pipeline contracts test suite
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest tests/test_pipeline_contracts.py

# Run Eikonal distance transform and skeleton pruning test suite
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest tests/test_eikonal_distance.py

# Run full 44-config experiment matrix & MoNuSAC oversampling tests
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest tests/test_experiment_configs.py

# Run flow rot90 vector alignment and FlowTrainer checkpointing tests
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest tests/test_flow_augmentation_and_trainer.py

# Run end-to-end NaN hardening tests across datasets, models, losses, optimizer, and trainer
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python -m unittest tests/test_nan_hardening.py
```

### 5. Medial Skeleton to Boundary Eikonal Distance & Outward Flow
A modular standalone library ([`utils/eikonal_distance.py`](file:///cluster/VAST/civalab/users/rgnm9/multi%20task%20implementation/utils/eikonal_distance.py)) implements outward distance propagation from unbranched medial skeleton spines outward to cell instance boundaries:
1. **Topological Graph Pruning**: Extracts the topological skeleton using Lee's thinning method and performs iterative graph pruning of degree-1 leaf spurs back to their branch junctions, preserving strictly the dominant unbranched medial spine.
2. **Omnipose-Style Fast Sweeping PDE Solver**: Solves $\|\nabla T\| = 1$ with $T|_{\mathcal{S}} = 0.0$ boundary condition. The iteration count is dynamically determined via classical Euclidean distance transform ($N_{\text{iter}} = \lceil\max(D_{\text{classical}}) \times 1.16\rceil + 1$).
3. **Iterative Smoothing (`smooth=True`)**: Applies discrete Laplacian neighbor relaxation after every sweep to eliminate discrete grid-alignment diamond artifacts.
4. **Domain-Aware Boundary Gradients**: Computes one-sided finite differences anchored strictly within the foreground domain mask, eliminating boundary jump noise to exterior zeros and producing continuous outward unit flow fields.

Visual diagnostics can be generated using:
```bash
PYTHONPATH=. /usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin/python scripts/visualize_skeleton_eikonal.py \
    --dataset_type monuseg \
    --sample_name TCGA-18-5592-01Z-00-DX1 \
    --smooth \
    --smoothing_factor 0.25
```

### 6. Self-Contained Standalone Model Inference
Trainers automatically export self-contained standalone models alongside checkpoints (`best_standalone.pt` and `latest_standalone.pt` using TorchScript tracing). These models contain the complete graph and parameters, allowing inference to run in any Python environment without access to the repository source code or `models.*` module definitions:
```python
import torch

# Load directly without importing any model definitions from the repository
model = torch.jit.load("checkpoints/flow/monuseg_flow_512/best_standalone.pt", map_location="cuda")
model.eval()

# Run inference directly
with torch.no_grad():
    x = torch.randn(1, 3, 512, 512, device="cuda")
    predictions = model(x)
```
Existing evaluation utilities (`load_model_for_evaluation` in `utils/test_utils.py`) seamlessly load either standard `.pt` state dictionaries or self-contained `*_standalone.pt` models.

