# Multi-Task Training to Segment Glands, Cells and Classify Cells

### Technical Architecture, Data Pipeline, Losses & Evaluation

**Scope:** Joint **GLaS** (Gland) + **MoNuSeg** (Nuclei) + **MoNuSAC** (Nuclei + 4-Class Phenotype) + **Zero-Shot TNBC**  
**Core Design:** Shared Encoder(s) · 2 Decoupled Decoders · 4 Isolated Heads 

---

## Contents

1. **Problem & Dataset Scope** — 3 training tasks + zero-shot cross-dataset evaluation
2. **Ground-Truth & Patchification** — 8 synchronized arrays, J-Reg targets & adaptive-stride tiling
3. **Sampling & Augmentations** — 1:1:1:1 circular queues, vector-preserving transforms & cyclic batching
4. **Model Architecture** — SDE blocks, Tri-Modal Attention, decoupled decoders & parameter budgets
5. **Loss Functions** — Binary, Topology (SDF), J-Reg, BatchDice & Flow
6. **Training, `flow_cut` & Metrics** — Sliding-window inference, Instance Separation using predicted Flow and Metrics

---

## End-to-End Multi-Task Pipeline

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#eff6ff', 'primaryTextColor': '#0f172a', 'primaryBorderColor': '#2563eb', 'lineColor': '#475569', 'secondaryColor': '#f0fdf4', 'tertiaryColor': '#f8fafc', 'edgeLabelBackground': '#ffffff', 'textColor': '#0f172a'}}}%%
flowchart TB
    subgraph S1["1. Data & Ground-Truth Preparation"]
        direction LR
        A["Raw Images +<br/>Masks / XML"] --> B["Full-Image GT<br/>Precomputation"]
        B --> C["Adaptive-Stride<br/>Patchification (256 / 512)"]
    end

    subgraph S2["2. Sampling & Augmentation"]
        direction LR
        D["Circular-Queue 1:1:1:1<br/>MoNuSAC Resampling"] --> E["Vector-Preserving<br/>Augmentations"]
        E --> F["3-Dataset Cyclic Batch<br/>Sampling (1:2:2 or 2:1:1)"]
    end

    subgraph S3["3. Model, Heads & Evaluation"]
        direction LR
        G["Shared Encoder(s) +<br/>2 Decoupled Decoders"] --> H["4 Isolated Heads:<br/>Gland, Cell Seg, Flow, Class"]
        H --> I["Sliding-Window Inference +<br/>Flow-Cut + 5 Unified Metrics"]
    end

    S1 --> S2 --> S3
```

![End-to-End Pipeline](presentation_assets/diagram_pipeline.png)

---

## Datasets & Multi-Resolution Scope

| Dataset | Role | Task | Train Split | Val Split | Test Split | Native Resolution |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **GLaS**<br/>`task_id = 0` | Train<br/>Val<br/>Test | Gland Seg<br/>Binary or 4-Class J-Reg | 69 imgs<br/>`264` @ 512px<br/>`792` @ 256px | 16 imgs<br/>`64` @ 512px<br/>`192` @ 256px | **80** imgs | `522×775`<br/>*(6 imgs `430–453×567–589`)* |
| **MoNuSeg**<br/>`task_id = 1` | Train<br/>Val<br/>Test | Nuclear Instance Seg<br/>+ Flow | 30 imgs<br/>`480` @ 256px | 7 imgs<br/>`112` @ 256px | **14** imgs | `1000×1000` |
| **MoNuSAC**<br/>`task_id = 2` | Train<br/>Val<br/>Test | Nuclear Seg<br/>+ Flow<br/>+ 4-Class Phenotype | 170 sub-imgs<br/>`1,746` @ 256px<br/>`480` per epoch | 39 sub-imgs<br/>`285` @ 256px | **101** `.svs`<br/>(25 patients) | Variable<br/>(`<256px` to `>1000px`) |
| **TNBC** | **Test-Only** | Cross-Dataset Nuclear Generalization | — | — | **50** imgs | `512×512` |

---

## Ground-Truth Precomputation (Part 1 — Masks & Boundaries)

| # | Array | Shape | Definition & Purpose |
| :-: | :--- | :---: | :--- |
| **1** | **RGB Image** | `[H, W, 3]` | Tissue image scaled to `[0, 1]` floating point |
| **2** | **Instance Mask** | `[H, W]`<br/>`[4, H, W]` | Positive integer IDs (`1..N`)<br/>MoNuSAC merges 4 phenotype channels<br/>+ 5-class semantic map<br/>(`0=bg`, `1..4=phenotypes`) |
| **3** | **Binary Foreground** | `[1, H, W]` | Foreground indicator (`1` inside any object, `0` outside)<br/>Used for binary seg & flow masking |
| **4** | **Per-Instance Boundary** | `[1, H, W]` | 1-px object perimeters<br/>Foreground pixels with $\ge 1$ 4-neighbor having a different instance ID |

| 1. RGB Image | 2. Instance & Phenotype |
| :---: | :---: |
| ![GT Type 1: RGB Image](presentation_assets/gt_type_1_rgb.png) | ![GT Type 2: Instance Mask and 5-Class Phenotype Map](presentation_assets/gt_type_2_instance_phenotype.png) |

| 3. Binary Foreground | 4. Per-Instance Boundary |
| :---: | :---: |
| ![GT Type 3: Binary Foreground Mask](presentation_assets/gt_type_3_binary.png) | ![GT Type 4: Per-Instance Boundary Mask](presentation_assets/gt_type_4_boundary.png) |

---

## Ground-Truth Precomputation (Part 2 — SDF, Flow, J-Reg & Validity)

| # | Array | Shape | Definition & Purpose |
| :-: | :--- | :---: | :--- |
| **5** | **Cleaved SDF** | `[1, H, W]` | Cuts a 1-px gap between touching objects<br/>Every instance edge sits at `0.0`<br/>`>0` outside, `<0` inside |
| **6** | **Omnipose Flow** | `[2, H, W]` | Unit-bounded 2D vector field `(Fy, Fx)` in $[-1, 1]$<br/>Points inward toward each nucleus's medial skeleton |
| **7** | **3- & 4-Class J-Reg** | `[H, W]` | `0`: Background<br/>`1`: Interior<br/>`2`: Boundary<br/>**4-Class** adds `3`: inter-instance Gap via Bottom-Hat:<br/>$\text{BTH}(M) = \text{Closing}_k(M) - M$<br/>$\text{Gap} = (\text{BTH}(M) > 0) \wedge (\text{inst} = 0)$ |
| **8** | **Loss Validity Mask** | `[1, H, W]` | `1.0` on real tissue<br/>`0.0` on reflect-padded borders<br/>All losses normalize over valid pixels only |

| 5. Cleaved SDF | 6. Omnipose Flow |
| :---: | :---: |
| ![GT Type 5: Cleaved Signed Distance Function](presentation_assets/gt_type_5_sdf.png) | ![GT Type 6: Omnipose Medial-Axis Flow](presentation_assets/gt_type_6_flow.png) |

| 7. 3- & 4-Class J-Reg | 8. Loss Validity Mask |
| :---: | :---: |
| ![GT Type 7: 3-Class and 4-Class Structural Targets](presentation_assets/gt_type_7_jreg_targets.png) | ![GT Type 8: Loss Validity Mask](presentation_assets/gt_type_8_loss_mask.png) |

---

## Target Pixel Distribution

| Dataset | Total Pixels | Target Type | Class 0 (Background) | Class 1 (Interior) | Class 2 (Touching) | Class 3 (Gap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GLaS** | `33,519,070` | **3-Class** | `16,742,579`<br/>`49.95%` | `16,776,491`<br/>`50.05%` | `0`<br/>`0.00%` | — |
| **GLaS** | `33,519,070` | **4-Class** | `16,378,883`<br/>`48.86%` | `16,776,491`<br/>`50.05%` | `0`<br/>`0.00%` | `363,696`<br/>`1.09%` |
| **MoNuSeg** | `30,000,000` | **3-Class** | `22,620,496`<br/>`75.40%` | `7,247,841`<br/>`24.16%` | `131,663`<br/>`0.44%` | — |
| **MoNuSeg** | `30,000,000` | **4-Class** | `21,680,678`<br/>`72.27%` | `7,247,841`<br/>`24.16%` | `131,663`<br/>`0.44%` | `939,818`<br/>`3.13%` |
| **MoNuSAC** | `101,142,835` | **3-Class** | `83,442,673`<br/>`82.50%` | `17,584,985`<br/>`17.39%` | `115,177`<br/>`0.11%` | — |
| **MoNuSAC** | `101,142,835` | **4-Class** | `81,711,991`<br/>`80.79%` | `17,584,985`<br/>`17.39%` | `115,177`<br/>`0.11%` | `1,730,682`<br/>`1.71%` |

---

## Step-by-Step Ground-Truth Generation Pipelines

### 1. Binary Mask, Instance Mask & Per-Instance Boundaries
- **Instance Mask (`1..N`):** Each gland or nucleus receives a unique positive integer ID (`0` = background). For MoNuSAC, the 4 phenotype channels (`Epithelial`, `Lymphocyte`, `Neutrophil`, `Macrophage`) are merged into one unified 2D instance map plus a 5-class semantic phenotype map (`0..4`).
- **Binary Foreground Mask (`0/1`):** Thresholds `instance_mask > 0` to mark all foreground tissue (`1`) vs. background (`0`).
- **4-Neighbor Boundaries:** Marks any foreground pixel whose 4-neighbor (up/down/left/right) has a different instance ID (either `0` or another touching object).

![GT Pipeline 1: Binary Mask, Instance Mask & Boundaries](presentation_assets/gt_panel_1_binary_instance.png)

### 2. Cleaved Signed Distance Function (`SDF`)
- **Cleaving Touching Seams:** Any foreground pixel touching a neighbor with a different positive instance ID is cleared to `0` first so adjacent nuclei or glands do not merge into one blob.
- **Distance Transform:** Outside objects (and on cleaved seams), distance is positive (`+EDT >= 0`); on every object edge, distance is `0.0`; inside each instance, distance is negative (`-EDT < 0`) toward the object center.

![GT Pipeline 2: Cleaved Signed Distance Function](presentation_assets/gt_panel_2_sdf.png)

### 3. 3-Class & 4-Class J-Reg Masks (Cell vs. Gland Differences)
- **3-Class Target (`0`: Background, `1`: Interior, `2`: Boundary/Touching):**
  - **Cells (`MoNuSeg` / `MoNuSAC`):** Class `2` marks **only touching seams** between distinct adjacent nuclei. Isolated nuclei have no Class `2` ring.
  - **Glands (`GLaS`, `use_full_boundary=True`):** Because glands rarely touch (`0.00%` touching pixels in raw `jcell`), Class `2` marks the **full 1-px outer perimeter** of every gland.
- **4-Class Target (`+ Class 3`: Inter-Instance Gap):**
  - **Bottom-Hat Closing Residue:** Applies morphological closing (`se2_radius = 7`) to detect narrow background crevices (`Class 3`).
  - **Multi-Instance Filtering for Glands & Cells:** Single glands often have deep concave invaginations (lumens) that a standard closing filter would falsely mark as gaps. Each instance is dilated independently by radius `r = 7`, and **Class `3` pixels are kept only where at least 2 distinct instances overlap (`inst_coverage >= 2`)** — reverting single-gland concavities back to Background (`0`).

![GT Pipeline 3: 3-Class & 4-Class J-Reg (Cell vs. Gland)](presentation_assets/gt_panel_3_jreg_gland_vs_cell.png)

### 4. Omnipose Medial-Axis Eikonal Flow (`[Fy, Fx]`)
- **Per-Instance Medial Skeleton:** Each individual instance (`1..N`) is processed independently by solving an Eikonal / heat-diffusion distance gradient inside the object mask toward its medial skeleton (center spine).
- **Normalized `(Fy, Fx)` Vector Field:** Gradients are normalized into unit-bounded 2D vectors in $[-1, 1]$ (`ch0 = Fy` vertical, `ch1 = Fx` horizontal; `0` outside foreground), pointing inward from every boundary pixel toward its own object's center so touching nuclei point in opposite directions across their seam.

![GT Pipeline 4: Omnipose Medial-Axis Flow](presentation_assets/gt_panel_4_flow.png)

---

## Adaptive-Stride Patchification

- Full-size precomputed arrays are tiled into `256×256` or `512×512` patches.
- **Adaptive-Stride Formulation:** Compute the minimum patch count $N$ to cover dimension $L$ with patch size $P$, then space start coordinates uniformly across $[0, L - P]$:

$$\Large N = \left\lceil \frac{L}{P} \right\rceil, \qquad s_i = \operatorname{round}\!\left(\frac{i \cdot (L - P)}{N - 1}\right) \;\text{for } i \in \{0, \dots, N-1\}$$

- **Example (`522×775` GLaS @ `256px`):**
  - `y` starts: `[0, 133, 266]` ($N_y = 3$)
  - `x` starts: `[0, 173, 346, 519]` ($N_x = 4$)
  - Guarantees 100% tissue coverage with uniform overlap and zero reflect-padding waste.

---

## Class-Balanced MoNuSAC Resampling

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#eff6ff', 'primaryTextColor': '#0f172a', 'primaryBorderColor': '#2563eb', 'lineColor': '#475569', 'secondaryColor': '#f0fdf4', 'tertiaryColor': '#f8fafc', 'edgeLabelBackground': '#ffffff', 'textColor': '#0f172a'}}}%%
flowchart LR
    ALL["MoNuSAC Train<br/>Patches (1,746)"] -->|"Index by<br/>present classes"| POOLS

    subgraph POOLS["4 Per-Class Circular Shuffle Queues"]
        direction TB
        E["Epithelial<br/>Queue + Ptr"]
        L["Lymphocyte<br/>Queue + Ptr"]
        N["Neutrophil<br/>Queue + Ptr"]
        M["Macrophage<br/>Queue + Ptr"]
        E -. "End: reshuffle<br/>& Ptr = 0" .-> E
        L -. "End: reshuffle<br/>& Ptr = 0" .-> L
        N -. "End: reshuffle<br/>& Ptr = 0" .-> N
        M -. "End: reshuffle<br/>& Ptr = 0" .-> M
    end

    E -->|"120"| MIX["Interleave 480<br/>Patches (1:1:1:1)"]
    L -->|"120"| MIX
    N -->|"120"| MIX
    M -->|"120"| MIX
    MIX --> OUT["Active Epoch<br/>MoNuSAC Pool (480)"]
```

- **Purpose:** Balances `Neutrophil` and `Macrophage` patches equally with `Epithelial` and `Lymphocyte` patches (`1:1:1:1`).
- **Stateful Cycling:** Each queue wraps around seamlessly across epochs without dropping or over-repeating samples.

---

## Spatial + Vector-Preserving Augmentations

| Augmentation | Probability<br/>Parameters | Applied Targets | Flow Vector Transform $(F_y, F_x)$ |
| :--- | :--- | :--- | :--- |
| **Horizontal Flip** | `p=0.5` | Image<br/>Masks<br/>Flow | $(F_y, F_x) \mapsto (F_y, -F_x)$ |
| **Vertical Flip** | `p=0.5` | Image<br/>Masks<br/>Flow | $(F_y, F_x) \mapsto (-F_y, F_x)$ |
| **Discrete $90^\circ$ Rotation** | `p=0.5`<br/>$90^\circ, 180^\circ, 270^\circ$ CCW | Image<br/>Masks<br/>Flow | $(F_y, F_x) \mapsto (-F_x, F_y)$ for $90^\circ$ CCW<br/>(plus $180^\circ, 270^\circ$) |
| **Continuous Affine** | `p=0.45`<br/>$\theta \in [-15^\circ, 15^\circ]$<br/>translate `0.08`<br/>scale `[0.85, 1.15]`<br/>shear `±5°`<br/>*(fallback if valid px `< 64`)* | Image<br/>Masks<br/>Flow | $\begin{bmatrix} F'_y \\ F'_x \end{bmatrix} = \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} F_y \\ F_x \end{bmatrix}$ |
| **Elastic Deformation** | `p=0.25`<br/>$\alpha=20$<br/>$\sigma=5$ | Image<br/>Masks<br/>*(flow-free GLaS only)* | Skipped when flow vectors are present |
| **Image-Only Appearance** | `p=0.80` jitter (`B=0.35, C=0.35, S=0.35, H=0.08`)<br/>sharpness (`p=0.25`)<br/>autocontrast (`p=0.15`)<br/>blur (`k=3, p=0.15`)<br/>noise (`p=0.25, σ ∈ [0.01, 0.03]`) | Image only | Unchanged |

![Individual and Combined Training Augmentations](presentation_assets/augmentation_panel.png)

---

## Multi-Dataset Cyclic Batch Sampling & Collation

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#eff6ff', 'primaryTextColor': '#0f172a', 'primaryBorderColor': '#2563eb', 'lineColor': '#475569', 'secondaryColor': '#f0fdf4', 'tertiaryColor': '#f8fafc', 'edgeLabelBackground': '#ffffff', 'textColor': '#0f172a'}}}%%
flowchart LR
    subgraph Pools["Independent Cyclic Pools & Pointers"]
        direction TB
        G["GLaS Shuffled List<br/>(792 @ 256px) + Ptr"]
        M["MoNuSeg Shuffled List<br/>(480) + Ptr"]
        S["MoNuSAC Shuffled List<br/>(480/epoch) + Ptr"]
        G -. "End: reshuffle<br/>& Ptr = 0" .-> G
        M -. "End: reshuffle<br/>& Ptr = 0" .-> M
        S -. "End: reshuffle<br/>& Ptr = 0" .-> S
    end

    G -->|"k_GLaS"| CAT["Concatenate &<br/>Shuffle Within Batch"]
    M -->|"k_MoNuSeg"| CAT
    S -->|"k_MoNuSAC"| CAT

    CAT --> BATCH["Mixed Batch<br/>(1:2:2 or 2:1:1)"]
    BATCH --> MASK["Boolean Task-Mask Routing<br/>(GLaS / MoNuSeg / MoNuSAC)"]
```

| Pipeline | GLaS Size | Cell Size | Task Ratio | Batch Size | Batch Composition | Forward Passes per Step | Collation Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **Mixed-Resolution** | `512×512` | `256×256` | `1 : 2 : 2` | `10` | `2` GLaS<br/>`4` MoNuSeg<br/>`4` MoNuSAC | **2**<br/>`gland` sub-batch<br/>`cell` sub-batch | Splits batch by resolution into separate gland and cell tensors |
| **Uniform `256×256`** | `256×256` | `256×256` | `2 : 1 : 1` | `16` | `8` GLaS<br/>`4` MoNuSeg<br/>`4` MoNuSAC | **1**<br/>unified `[16, 3, 256, 256]` pass | Stacks all 16 patches<br/>Fills per-sample flow<br/>(`0` for GLaS, `[Fy, Fx]` for cells) |

- **Normalization:** All encoders use **GroupNorm** (zero BatchNorm layers), so feature normalization is independent of batch task composition.
- **Strict Mask Routing:** Patches are shuffled within each batch and routed strictly via `task_ids == 0/1/2` (never hardcoded positional slices).

---

## Model Architecture — Shared Encoders & Decoupled Decoders

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#eff6ff', 'primaryTextColor': '#0f172a', 'primaryBorderColor': '#2563eb', 'lineColor': '#475569', 'secondaryColor': '#f0fdf4', 'tertiaryColor': '#f8fafc', 'edgeLabelBackground': '#ffffff', 'textColor': '#0f172a'}}}%%
flowchart TB
    X["Input Batch<br/>[B, 3, H, W]"] --> IE["Image Encoder<br/>(Gray SDE + GroupNorm,<br/>64-128-128-256)"]
    X --> EE["EdgeMap Encoder<br/>(optional)"]
    X --> GE["Geometric Encoder<br/>(optional)"]
    IE & EE & GE -->|"GLaS"| GD["Gland Decoder<br/>(Full SDE r=16,16,8 + Fusion)"]
    IE & EE & GE -->|"MoNuSeg + MoNuSAC"| CD["Cell Decoder<br/>(Full SDE r=16,16,8 + Fusion)"]
    GD --> GH["Gland Seg Head<br/>(1ch Bin or 4ch J4)"]
    CD --> CSH["Cell Seg Head<br/>(1ch Bin or 4ch J4)"]
    CD --> CFH["Cell Flow Head<br/>(2ch Tanh: Fy, Fx)"]
    CD -->|"MoNuSAC only"| CCH["Cell Class Head<br/>(5ch Phenotype)"]
```

- **Squeeze Delineate & Excitation (SDE) Block:** Extracts multi-scale **LBP + Motif** structural difference features (compression ratio $r$) fused with decoder features and channel-wise SE gating.
- **Tri-Modal Attention Fusion Block:** Pools `(image, edge, geometry)` features to target grid sizes, adds positional + modality embeddings, runs joint self-attention on $[T_{\text{img}} \mid T_{\text{edge}} \mid T_{\text{geom}}]$, and applies a scaled residual update:
  $$\Large F_{\text{out}} = F_{\text{img}} + \gamma \cdot \operatorname{Upsample}\!\Big(\operatorname{Proj}\big(\operatorname{MSA}([T_{\text{img}} \mid T_{\text{edge}} \mid T_{\text{geom}}])_{[:N_{\text{img}}]}\big)\Big)$$

---

## Architecture Variants & Parameter Budgets

| Architecture | Total Params | Module Breakdown (Params) | Key Architecture Settings |
| :--- | :---: | :--- | :--- |
| **`3enc`<br/>`256×256` GLaS** | **`13.16M`**<br/>`13,155,268` (bin)<br/>`13,155,463` (j4) | Image Enc: `865,355`<br/>Edge Enc: `3,345,920`<br/>Geom Enc: `519,552`<br/>Gland Dec: `4,119,448`<br/>Cell Dec: `4,119,448`<br/>4 Heads: `185,545` | Channels: `[64, 128, 128, 256]`<br/>Enc SDE: `gray`<br/>Bottleneck: `3×3`<br/>Decoders: `[256, 128, 128, 64]`<br/>Dec SDE: `Full` (`r=[16, 16, 8]`)<br/>Pooled grid: `[[16,16],[16,16],[32,32],[32,32]]` |
| **`3enc`<br/>`512×512` GLaS** | **`16.10M`**<br/>`16,104,583` (flow)<br/>`16,104,778` (j4) | Same encoders & heads<br/>Gland Dec pos-embeds at `32,32,64,64` add `+2.95M` | Same as above<br/>Gland Dec pooled grid: `[[32,32],[32,32],[64,64],[64,64]]` |
| **`2enc_geom`<br/>`512×512` GLaS** | **`10.97M`**<br/>`10,969,735` | Image Enc: `865,355`<br/>Geom Enc: `519,552`<br/>Gland Dec: `5,682,584`<br/>Cell Dec: `3,716,504`<br/>4 Heads: `185,740` | Encoders: Image + Geometric only<br/>Gland pooled: `[[32,32],[32,32],[64,64],[64,64]]`<br/>Cell pooled: `[[16,16],[16,16],[32,32],[32,32]]` |
| **`2enc_edge`<br/>`512×512` GLaS** | **`13.80M`**<br/>`13,796,103` | Image Enc: `865,355`<br/>Edge Enc: `3,345,920`<br/>Gland Dec: `5,682,584`<br/>Cell Dec: `3,716,504`<br/>4 Heads: `185,740` | Encoders: Image + EdgeMap only<br/>Same decoder pooled grids & SDE settings |


---

## Decoder Heads & Task-Specific Loss Routing

| Decoder | Head | Shape<br/>Layers | Supervised Task | Loss Function Used |
| :--- | :--- | :--- | :--- | :--- |
| **Gland Decoder** | **Gland Seg Head** | `64 → 1` ch (`1` conv, `37,057` params)<br/>`64 → 4` ch (`1` conv, `37,252` params) | GLaS<br/>(`task_id == 0`) | **Binary:** `BCE + Dice (+ 0.5 Topo)`<br/>**J4:** `CE + Dice + 0.1 JReg (+ 0.5 Topo)` |
| **Cell Decoder** | **Cell Seg Head** | `64 → 1` ch (`1` conv, `37,057` params)<br/>`64 → 4` ch (`1` conv, `37,252` params) | MoNuSeg + MoNuSAC<br/>(`task_id ∈ {1, 2}`) | **Flow mode:** `BCE + Dice`<br/>**J4 mode:** `CE + Dice + 0.1 JReg` |
| **Cell Decoder** | **Cell Flow Head** | `64 → 2` ch + `Tanh`<br/>`1` conv (`37,122` params) | MoNuSeg + MoNuSAC<br/>(`task_id ∈ {1, 2}`) | **Flow Loss:** `1.0 L1 + 1.0 Norm + 0.5 Cosine + 0.5 BG`<br/>*(disabled in `cell_j4`)* |
| **Cell Decoder** | **Cell Class Head** | `64 → 5` ch<br/>`2` convs (`74,309` params) | MoNuSAC only<br/>(`task_id == 2`) | **`cls_ce_dice`:** Weighted CE (`[0.5,1,1,2.5,2]`, LS `0.05`) + BatchDice<br/>**`cls_jreg`:** CE + `0.1 JReg` + BatchDice |

---

## Component Loss: Masked Binary Cross-Entropy

$$\Large \mathcal{L}_{\text{BCE}} = -\frac{1}{|\Omega|}\sum_{p \in \Omega} \Big[y_p \log \sigma(\hat{z}_p) + (1 - y_p)\log(1 - \sigma(\hat{z}_p))\Big]$$

<br/>

- **$\Omega$:** Set of valid (unpadded) pixels where `loss_mask > 0.5`.
- **$|\Omega|$:** Total number of valid pixels in the batch ($\sum_p m_p$).
- **$p$:** Spatial pixel index across $(B, H, W)$.
- **$y_p \in \{0, 1\}$:** Binary ground-truth foreground indicator at pixel $p$ (`target > 0`).
- **$\hat{z}_p$:** Raw scalar logit predicted by the segmentation head at pixel $p$.
- **$\sigma(\hat{z}_p)$:** Sigmoid foreground probability $\frac{1}{1 + e^{-\hat{z}_p}} \in (0, 1)$.

---

## Component Loss: Soft Dice & Batch-Aggregated Dice

$$\Large \mathcal{L}_{\text{Dice}} = 1 - \frac{1}{|\mathcal{C}_{\text{active}}|}\sum_{c \in \mathcal{C}_{\text{active}}} \frac{2\sum_{p \in \Omega} \hat{p}_{p,c}\,y_{p,c} + \epsilon}{\sum_{p \in \Omega} \hat{p}_{p,c} + \sum_{p \in \Omega} y_{p,c} + \epsilon}$$

<br/>

- **$\Omega$:** Set of valid (unpadded) pixels where `loss_mask > 0.5`.
- **$\mathcal{C}_{\text{active}}$:** Active foreground classes present in the batch (skips absent classes when `ignore_empty_classes=True`).
- **$|\mathcal{C}_{\text{active}}|$:** Count of active classes averaged over.
- **$\hat{p}_{p,c}$:** Predicted class-$c$ probability at pixel $p$ (`sigmoid` for 1-ch, `softmax` for multi-class).
- **$y_{p,c} \in \{0, 1\}$:** Binary or one-hot ground-truth indicator for class $c$ at pixel $p$.
- **$\epsilon$:** Smoothing constant (`1e-6`) preventing division by zero.

---

## Component Loss: SDF-Weighted Topology Loss

$$\Large w_p = 1 + a \exp\!\left(-k\left(\frac{|\text{SDF}_p|}{s}\right)^2\right), \qquad \mathcal{L}_{\text{Topo}} = \frac{1}{|\Omega|}\sum_{p \in \Omega} \big(\alpha\,\text{FN}_p + \beta\,\text{FP}_p\big) w_p$$

<br/>

- **$\Omega$ & $|\Omega|$:** Valid (unpadded) pixels (`loss_mask > 0.5`) and their count.
- **$|\text{SDF}_p|$:** Absolute cleaved signed distance from pixel $p$ to the nearest instance boundary (`0` on edges).
- **$w_p$:** Boundary proximity weight ($a=3.0$, $k=1.0$, $s=2.0$); peaks at $1 + a = 4.0$ on boundaries and decays to $1.0$ inside interiors/background.
- **$\hat{p}_p$ & $y_p$:** Predicted foreground probability (`sigmoid` for 1-ch; sum of foreground `softmax` probs for multi-class) and binary GT foreground indicator (`target > 0`).
- **$\text{FN}_p$ & $\text{FP}_p$:** Soft false negative $y_p(1 - \hat{p}_p)$ and soft false positive $\hat{p}_p(1 - y_p)$ at pixel $p$, weighted by $\alpha = \beta = 0.5$.

![SDF-Weighted Topology Loss Weight Function](presentation_assets/sdf_weight_function.png)

---

## Component Loss: Pairwise Soft Youden's J-Regularization

With $M_{i,j} = \sum_{p \in \Omega} \hat{p}_{p,i}\,y_{p,j}$ and $N_i = \sum_{p \in \Omega} y_{p,i}$:

$$\Large \mathcal{L}_{\text{JReg}} = \sum_{i \neq j:\, N_i N_j > 0} -\lambda \log \operatorname{clip}\!\left(\frac{1}{2}\left(\frac{M_{i,i}}{N_i} - \frac{M_{i,j}}{N_j}\right) + \frac{1}{2},\; \epsilon,\; 1\right)$$

<br/>

- **$\Omega$:** Set of valid (unpadded) pixels where `loss_mask > 0.5`.
- **$\hat{p}_{p,i}$:** Softmax predicted probability that pixel $p$ belongs to class $i$.
- **$y_{p,j}$:** One-hot ground-truth indicator at pixel $p$ (`1` if true class is $j$, else `0`).
- **$N_i$:** Valid GT pixel count of class $i$ (per-class normalization so rare classes are weighted equally).
- **$M_{i,j}$:** Soft confusion matrix entry — total predicted class-$i$ probability summed over true class-$j$ pixels.
- **$M_{i,i}/N_i$:** Soft **Sensitivity (TPR)** of class $i$ on true class-$i$ pixels.
- **$M_{i,j}/N_j$ ($i \neq j$):** Soft **False Positive Rate** of class $i$ leaking onto true class-$j$ pixels.
- **$\frac{1}{2}(\cdot) + \frac{1}{2}$ & $\operatorname{clip}(\cdot, \epsilon, 1)$:** Rescales Youden's $J_{i,j} \in [-1, 1]$ into $[\epsilon, 1]$ ($\epsilon = 10^{-6}$) for $\log$ stability (`0` loss at perfect separation).
- **$\lambda = 0.5$ & $N_i N_j > 0$:** Pairwise penalty weight; skips any class pair where either class is absent in the batch.
- **Combined with Cross-Entropy:** $\mathcal{L}_{\text{CE+JReg}} = w_{\text{CE}}\mathcal{L}_{\text{CE}} + w_{\text{J}}\mathcal{L}_{\text{JReg}}$ ($w_{\text{J}}=0.1$).

---

## Component Loss: Medial-Axis Flow Loss

$$\Large \mathcal{L}_{\text{Flow}} = w_{\text{L1}}\underbrace{\frac{1}{|\Omega_{\text{fg}}|}\sum_{\Omega_{\text{fg}}}\|\hat{\mathbf{F}}_p - \mathbf{F}_p\|_1}_{\mathcal{L}_{\text{L1}}} + w_{\text{norm}}\underbrace{\frac{1}{|\Omega_{\text{fg}}|}\sum_{\Omega_{\text{fg}}}\big|\|\hat{\mathbf{F}}_p\|_2 - \|\mathbf{F}_p\|_2\big|}_{\mathcal{L}_{\text{norm}}} + w_{\text{cos}}\underbrace{\frac{\sum_{\Omega_{\text{fg}}}\|\mathbf{F}_p\|_2\big(1 - \cos(\hat{\mathbf{F}}_p, \mathbf{F}_p)\big)}{\sum_{\Omega_{\text{fg}}}\|\mathbf{F}_p\|_2}}_{\mathcal{L}_{\text{cos}}} + w_{\text{bg}}\underbrace{\frac{1}{|\Omega_{\text{bg}}|}\sum_{\Omega_{\text{bg}}}\|\hat{\mathbf{F}}_p\|_2}_{\mathcal{L}_{\text{bg}}}$$

<br/>

- **$\Omega_{\text{fg}}$ & $\Omega_{\text{bg}}$:** Valid foreground pixels (`fg_mask > 0.5` & `loss_mask > 0.5`) and valid background pixels (`fg_mask <= 0.5` & `loss_mask > 0.5`).
- **$\hat{\mathbf{F}}_p$ & $\mathbf{F}_p$:** Predicted `Tanh` flow vector $(\hat{F}_{y,p}, \hat{F}_{x,p})$ and ground-truth Omnipose flow vector $(F_{y,p}, F_{x,p})$ at pixel $p$.
- **$\|\mathbf{F}_p\|_2$:** Vector L2 magnitude $\sqrt{F_{y,p}^2 + F_{x,p}^2 + \epsilon^2}$ ($\epsilon = 10^{-6}$).
- **$\mathcal{L}_{\text{L1}}$ ($w_{\text{L1}}=1.0$):** Coordinate-wise L1 error $|\hat{F}_{y,p} - F_{y,p}| + |\hat{F}_{x,p} - F_{x,p}|$ on foreground.
- **$\mathcal{L}_{\text{norm}}$ ($w_{\text{norm}}=1.0$):** L1 difference between predicted and GT vector magnitudes on foreground.
- **$\mathcal{L}_{\text{cos}}$ ($w_{\text{cos}}=0.5$):** Angular error $1 - \cos(\hat{\mathbf{F}}_p, \mathbf{F}_p)$ weighted by $\|\mathbf{F}_p\|_2$.
- **$\mathcal{L}_{\text{bg}}$ ($w_{\text{bg}}=0.5$):** Penalizes non-zero predicted flow magnitude on background pixels.

---

## Multi-Task Loss Composition

$$\Large \mathcal{L}_{\text{total}} = 1.0\,\mathcal{L}_{\text{GLaS}} + 1.0\,\mathcal{L}_{\text{MoNuSeg}} + 1.2\,\mathcal{L}_{\text{MoNuSAC}}$$

| Task Branch | Variants | Exact Loss Combination |
| :--- | :--- | :--- |
| **Gland Seg Head** | `glas_bin`<br/>`glas_bin_topo` | $\mathcal{L}_{\text{BCE}} + \mathcal{L}_{\text{Dice}} + w_{\text{topo}}\mathcal{L}_{\text{Topo}}$<br/>($w_{\text{topo}} \in \{0.0, 0.5\}$) |
| **Gland Seg Head** | `glas_j4`<br/>`glas_j4_topo` | $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{Dice}} + 0.1\,\mathcal{L}_{\text{JReg}} + w_{\text{topo}}\mathcal{L}_{\text{Topo}}$ |
| **Cell Seg + Flow Heads** | `cell_flow`<br/>`cell_j4` | **`cell_flow`:** $\mathcal{L}_{\text{BCE}} + \mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{Flow}}$<br/>**`cell_j4`:** $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{Dice}} + 0.1\,\mathcal{L}_{\text{JReg}}$ |
| **Cell Class Head** | `cls_ce_dice`<br/>`cls_jreg` | **`cls_ce_dice`:** Weighted CE (`[0.5, 1.0, 1.0, 2.5, 2.0]`, $\epsilon_{\text{LS}}=0.05$) + BatchDice<br/>**`cls_jreg`:** CE + $0.1\,\mathcal{L}_{\text{JReg}}$ + BatchDice |

---

## Training Strategy, Sliding-Window Inference & `flow_cut`

- **Optimization & Checkpoint Selection:**
  - **Optimizer:** `Adam`, constant `lr = 1e-4`, `weight_decay = 0.0`, `300` epochs.
  - **Best Checkpoint (`val_score`):**
    $$\Large \text{val\_score} = \frac{1}{4}\big(\text{Dice}_{\text{GLaS}} + \text{Dice}_{\text{MoNuSeg}} + \text{Dice}_{\text{MoNuSAC}} + \text{mDice}_{\text{MoNuSAC-Cls}}\big)$$
- **Sliding-Window Stitching:** Reflect-padded **50% overlap** (`512/256` for 512px GLaS; `256/128` for 256px GLaS & Cells), averaging overlapping pixel predictions.
- **5-Step `flow_cut` Instance Separation** *(watershed-free)*:
  1. **Threshold & Normalize:** Binarize foreground (`> 0.5`) and normalize flow vectors to unit $(\hat{f}_y, \hat{f}_x)$ where $\|\mathbf{F}\|_2 > 0.02$.
  2. **Directional Opposition Cut:** Scan 4 neighbor pairs (H, V, both diagonals); mark adjacent foreground pixels pointing away from each other ($\hat{f}_{x,\text{left}} < -m_{\text{opp}}$ and $\hat{f}_{x,\text{right}} > +m_{\text{opp}}$) as a **cut seam**.
  3. **Dilate Seam & Extract Cores:** Dilate seam with a $3\times3$ cross kernel (blocking 8-connected diagonal leakage), subtract from foreground, and run 8-connected components.
  4. **Flow-Directed Reclamation:** Project seam pixels inward along $\hat{\mathbf{f}}$ for $s \in \{1, 2, 3\}$ steps to inherit core IDs; assign any remaining seam pixels via Euclidean distance.
  5. **Size Filtering:** Discard fragments below minimum nuclear area and renumber instances `1..K`.

---

## `flow_cut` Step-by-Step Dummy Mask Example

![flow_cut Step-by-Step Example](presentation_assets/flow_cut_example.png)

![flow_cut Seam Reclamation Zoom](presentation_assets/flow_cut_reclamation_zoom.png)

1. **Binary Mask + Inward Flow:** Two touching nuclei (`64×96` dummy mask) form 1 merged connected component; normalized flow vectors $(\hat{f}_y, \hat{f}_x)$ point inward toward each nucleus center.
2. **Opposition Seam Detection:** Across the contact interface, left pixels point left ($\hat{f}_{x,\text{L}} < -0.20$) and right pixels point right ($\hat{f}_{x,\text{R}} > +0.20$), flagging the red boundary seam.
3. **Cross-Dilated Cut & Core Extraction:** Dilating the seam with a $3\times3$ cross kernel prevents 8-connected diagonal leakage and splits the mask into 2 disconnected cores (`ID 1` and `ID 2`).
4. **Flow-Directed Reclamation:** Unassigned seam pixels are projected inward along $(\hat{f}_y, \hat{f}_x)$ for $s \in \{1, 2, 3\} \times 1.5$ px to inherit their target core ID (with Euclidean distance fallback).
5. **Final Instance Map:** Size-filtered and renumbered output cleanly separates the two touching nuclei (`0`: background, `1`: left nucleus, `2`: right nucleus).

---

## Unified Evaluation Metrics

1. **Dice (F1):**
   $$\Large \text{Dice}(P, G) = \frac{2|P \cap G|}{|P| + |G|}$$
2. **IoU (Jaccard):**
   $$\Large \text{IoU}(P, G) = \frac{|P \cap G|}{|P \cup G|}$$
3. **Aggregated Jaccard Index (`AJI`):** Matches each GT instance $G_i$ to its highest-IoU prediction $P_{j^*(i)}$, with $U$ as unmatched predictions:
   $$\Large \text{AJI} = \frac{\sum_{i=1}^{N} |G_i \cap P_{j^*(i)}|}{\sum_{i=1}^{N} |G_i \cup P_{j^*(i)}| + \sum_{k \in U} |P_k|}$$
4. **Panoptic Quality (`Binary_PQ` at $\text{IoU} > 0.5$):**
   $$\Large \text{PQ} = \underbrace{\frac{|\text{TP}|}{|\text{TP}| + \frac{1}{2}|\text{FP}| + \frac{1}{2}|\text{FN}|}}_{\text{DQ}} \times \underbrace{\frac{1}{|\text{TP}|}\sum_{(g,p)\in\text{TP}} \text{IoU}(g, p)}_{\text{SQ}} = \frac{\sum_{(g,p)\in\text{TP}}\text{IoU}(g,p)}{|\text{TP}| + \frac{1}{2}|\text{FP}| + \frac{1}{2}|\text{FN}|}$$
5. **Multi-Class PQ (`Class_PQ` & `Challenge_Class_PQ`):**
   - **`Class_PQ`:** Sums $(\text{TP}_c, \text{FP}_c, \text{FN}_c, \sum \text{IoU}_c)$ over all 101 MoNuSAC images per class, then averages across the 4 classes.
   - **`Challenge_Class_PQ`:** Computes per-patient $\text{PQ}_{p,c}$ (ignoring absent pairs, `0` for FP-only), then averages across patients and classes.
   - Reported in both **`OFFICIAL` (Ambiguous-Excluded)** and **`RAW` (With Ambiguous)** modes.

---

## Benchmark Results Across Static-LR 3-Dataset Models


<table style="border-collapse: separate; border-spacing: 6px 0;">
  <thead>
    <tr>
      <th rowspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">Rank</th>
      <th rowspan="2" align="left" style="border-bottom: 2px solid #94a3b8;">Model</th>
      <th rowspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">Params</th>
      <th rowspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">Time</th>
      <th colspan="4" align="center" style="border-bottom: 2px solid #94a3b8;">Setup</th>
      <th colspan="3" align="center" style="border-bottom: 2px solid #94a3b8;">Losses</th>
      <th rowspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">ep*</th>
      <th rowspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">Val</th>
      <th colspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">GLaS</th>
      <th colspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">MoNuSeg</th>
      <th colspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">TNBC</th>
      <th colspan="4" align="center" style="border-bottom: 2px solid #94a3b8;">MoNuSAC</th>
      <th colspan="2" align="center" style="border-bottom: 2px solid #94a3b8;">Classes</th>
    </tr>
    <tr>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">GLaS</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">BS</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">Ratio</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">LR</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">Gland</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">Cell</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">Cls</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">D</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">PQ</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">D</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">PQ</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">D</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">PQ</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">D</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">BPQ</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">CPQ</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">ChPQ</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">Mac</th>
      <th align="center" style="border-bottom: 1px solid #cbd5e1;">Neu</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>2</strong></td>
      <td><code>mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr</code><br/><small>Image + Geometric Encoders<br/>GLaS 512px J4 + Topo<br/>Cell Seg + Flow<br/>Cls Weighted CE + BatchDice</small></td>
      <td align="center"><code>10.97M</code></td>
      <td align="center"><code>15h 53m</code></td>
      <td align="center"><code>512</code></td>
      <td align="center"><code>10</code></td>
      <td align="center"><code>1:2:2</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>CE+Dice+JReg+Topo</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>WCE+BDice</code></td>
      <td align="center">263</td>
      <td align="center">.761</td>
      <td align="center">.907</td>
      <td align="center">.606</td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.833</strong></td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.641</strong></td>
      <td align="center">.712</td>
      <td align="center">.537</td>
      <td align="center">.855</td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.707</strong></td>
      <td align="center">.623</td>
      <td align="center">.591</td>
      <td align="center">.424</td>
      <td align="center">.666</td>    </tr>
    <tr>
      <td align="center"><strong>7</strong></td>
      <td><code>mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive</code><br/><small>Image + Geometric Encoders<br/>GLaS 512px Adaptive J4 + Topo<br/>Cell Seg + Flow<br/>Cls Weighted CE + BatchDice</small></td>
      <td align="center"><code>10.97M</code></td>
      <td align="center"><code>15h 58m</code></td>
      <td align="center"><code>512ad</code></td>
      <td align="center"><code>10</code></td>
      <td align="center"><code>1:2:2</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>CE+Dice+JReg+Topo</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>WCE+BDice</code></td>
      <td align="center">169</td>
      <td align="center">.764</td>
      <td align="center">.896</td>
      <td align="center">.552</td>
      <td align="center">.833</td>
      <td align="center">.636</td>
      <td align="center">.753</td>
      <td align="center">.549</td>
      <td align="center">.860</td>
      <td align="center">.705</td>
      <td align="center">.614</td>
      <td align="center">.574</td>
      <td align="center">.439</td>
      <td align="center">.618</td>    </tr>
    <tr>
      <td align="center"><strong>9</strong></td>
      <td><code>mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr</code><br/><small>Image + Geometric Encoders<br/>GLaS 512px J4 + Topo<br/>Cell Seg + Flow<br/>Cls CE + JReg + BatchDice</small></td>
      <td align="center"><code>10.97M</code></td>
      <td align="center"><code>16h 01m</code></td>
      <td align="center"><code>512</code></td>
      <td align="center"><code>10</code></td>
      <td align="center"><code>1:2:2</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>CE+Dice+JReg+Topo</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>CE+JReg+BDice</code></td>
      <td align="center">162</td>
      <td align="center">.772</td>
      <td align="center">.904</td>
      <td align="center">.585</td>
      <td align="center">.829</td>
      <td align="center">.627</td>
      <td align="center">.678</td>
      <td align="center">.491</td>
      <td align="center">.856</td>
      <td align="center">.701</td>
      <td align="center">.603</td>
      <td align="center">.583</td>
      <td align="center">.412</td>
      <td align="center">.615</td>    </tr>
    <tr>
      <td align="center"><strong>6</strong></td>
      <td><code>mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr</code><br/><small>Image + EdgeMap Encoders<br/>GLaS 512px J4 + Topo<br/>Cell Seg + Flow<br/>Cls CE + JReg + BatchDice</small></td>
      <td align="center"><code>13.80M</code></td>
      <td align="center"><code>22h 17m</code></td>
      <td align="center"><code>512</code></td>
      <td align="center"><code>10</code></td>
      <td align="center"><code>1:2:2</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>CE+Dice+JReg+Topo</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>CE+JReg+BDice</code></td>
      <td align="center">278</td>
      <td align="center">.781</td>
      <td align="center">.904</td>
      <td align="center">.594</td>
      <td align="center">.831</td>
      <td align="center">.626</td>
      <td align="center">.725</td>
      <td align="center">.527</td>
      <td align="center">.843</td>
      <td align="center">.692</td>
      <td align="center">.617</td>
      <td align="center">.588</td>
      <td align="center">.442</td>
      <td align="center">.656</td>    </tr>
    <tr>
      <td align="center"><strong>3</strong></td>
      <td><code>mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive</code><br/><small>Image + EdgeMap + Geometric Encoders<br/>GLaS 256px Adaptive Binary<br/>Cell Seg + Flow<br/>Cls Weighted CE + BatchDice</small></td>
      <td align="center"><code>13.16M</code></td>
      <td align="center"><code>16h 44m</code></td>
      <td align="center"><code>256ad</code></td>
      <td align="center"><code>16</code></td>
      <td align="center"><code>2:1:1</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>BCE+Dice</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>WCE+BDice</code></td>
      <td align="center">257</td>
      <td align="center">.743</td>
      <td align="center">.910</td>
      <td align="center">.603</td>
      <td align="center">.828</td>
      <td align="center">.628</td>
      <td align="center">.731</td>
      <td align="center">.549</td>
      <td align="center">.848</td>
      <td align="center">.699</td>
      <td align="center">.627</td>
      <td align="center">.589</td>
      <td align="center">.457</td>
      <td align="center">.669</td>    </tr>
    <tr>
      <td align="center"><strong>1</strong></td>
      <td><code>mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive</code><br/><small>Image + EdgeMap + Geometric Encoders<br/>GLaS 256px Adaptive Binary<br/>Cell Seg + Flow<br/>Cls CE + JReg + BatchDice</small></td>
      <td align="center"><code>13.16M</code></td>
      <td align="center"><code>16h 54m</code></td>
      <td align="center"><code>256ad</code></td>
      <td align="center"><code>16</code></td>
      <td align="center"><code>2:1:1</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>BCE+Dice</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>CE+JReg+BDice</code></td>
      <td align="center">287</td>
      <td align="center">.737</td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.911</strong></td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.626</strong></td>
      <td align="center">.826</td>
      <td align="center">.628</td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.789</strong></td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.601</strong></td>
      <td align="center">.852</td>
      <td align="center">.701</td>
      <td align="center">.619</td>
      <td align="center">.572</td>
      <td align="center">.433</td>
      <td align="center">.671</td>    </tr>
    <tr>
      <td align="center"><strong>10</strong></td>
      <td><code>mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive</code><br/><small>Image + EdgeMap + Geometric Encoders<br/>GLaS 256px Adaptive Binary + Topo<br/>Cell Seg + Flow<br/>Cls Weighted CE + BatchDice</small></td>
      <td align="center"><code>13.16M</code></td>
      <td align="center"><code>16h 47m</code></td>
      <td align="center"><code>256ad</code></td>
      <td align="center"><code>16</code></td>
      <td align="center"><code>2:1:1</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>BCE+Dice+Topo</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>WCE+BDice</code></td>
      <td align="center">145</td>
      <td align="center">.744</td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.912</strong></td>
      <td align="center">.555</td>
      <td align="center">.829</td>
      <td align="center">.625</td>
      <td align="center">.704</td>
      <td align="center">.515</td>
      <td align="center">.853</td>
      <td align="center">.693</td>
      <td align="center">.617</td>
      <td align="center">.595</td>
      <td align="center">.425</td>
      <td align="center">.667</td>    </tr>
    <tr>
      <td align="center"><strong>4</strong></td>
      <td><code>mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr</code><br/><small>Image + EdgeMap + Geometric Encoders<br/>GLaS 512px J4<br/>Cell Seg + Flow<br/>Cls Weighted CE + BatchDice</small></td>
      <td align="center"><code>16.10M</code></td>
      <td align="center"><code>21h 50m</code></td>
      <td align="center"><code>512</code></td>
      <td align="center"><code>10</code></td>
      <td align="center"><code>1:2:2</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>CE+Dice+JReg</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>WCE+BDice</code></td>
      <td align="center">245</td>
      <td align="center">.762</td>
      <td align="center">.903</td>
      <td align="center">.596</td>
      <td align="center">.833</td>
      <td align="center">.638</td>
      <td align="center">.711</td>
      <td align="center">.525</td>
      <td align="center">.845</td>
      <td align="center">.705</td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.637</strong></td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.604</strong></td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.510</strong></td>
      <td align="center">.644</td>    </tr>
    <tr>
      <td align="center"><strong>8</strong></td>
      <td><code>mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr</code><br/><small>Image + EdgeMap + Geometric Encoders<br/>GLaS 512px J4<br/>Cell Seg + Flow<br/>Cls CE + JReg + BatchDice</small></td>
      <td align="center"><code>16.10M</code></td>
      <td align="center"><code>21h 58m</code></td>
      <td align="center"><code>512</code></td>
      <td align="center"><code>10</code></td>
      <td align="center"><code>1:2:2</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>CE+Dice+JReg</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>CE+JReg+BDice</code></td>
      <td align="center">162</td>
      <td align="center">.763</td>
      <td align="center">.900</td>
      <td align="center">.573</td>
      <td align="center">.826</td>
      <td align="center">.621</td>
      <td align="center">.726</td>
      <td align="center">.549</td>
      <td align="center"><strong style="font-size: 1.25em; color: #7c3aed;">.861</strong></td>
      <td align="center">.692</td>
      <td align="center">.608</td>
      <td align="center">.584</td>
      <td align="center">.381</td>
      <td align="center">.676</td>    </tr>
    <tr>
      <td align="center"><strong>11</strong></td>
      <td><code>mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr</code><br/><small>Image + EdgeMap + Geometric Encoders<br/>GLaS 512px J4 + Topo<br/>Cell 4ch J4 (No Flow)<br/>Cls Weighted CE + BatchDice</small></td>
      <td align="center"><code>16.10M</code></td>
      <td align="center"><code>21h 59m</code></td>
      <td align="center"><code>512</code></td>
      <td align="center"><code>10</code></td>
      <td align="center"><code>1:2:2</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>CE+Dice+JReg+Topo</code></td>
      <td><code>CE+Dice+JReg</code></td>
      <td><code>WCE+BDice</code></td>
      <td align="center">81</td>
      <td align="center">.755</td>
      <td align="center">.899</td>
      <td align="center">.511</td>
      <td align="center">.818</td>
      <td align="center">.607</td>
      <td align="center">.721</td>
      <td align="center">.524</td>
      <td align="center">.842</td>
      <td align="center">.679</td>
      <td align="center">.540</td>
      <td align="center">.520</td>
      <td align="center">.302</td>
      <td align="center">.507</td>    </tr>
    <tr>
      <td align="center"><strong>5</strong></td>
      <td><code>mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr</code><br/><small>Image + EdgeMap + Geometric Encoders<br/>GLaS 512px J4 + Topo<br/>Cell Seg + Flow<br/>Cls CE + JReg + BatchDice</small></td>
      <td align="center"><code>16.10M</code></td>
      <td align="center"><code>21h 59m</code></td>
      <td align="center"><code>512</code></td>
      <td align="center"><code>10</code></td>
      <td align="center"><code>1:2:2</code></td>
      <td align="center"><code>Static 1e-4</code></td>
      <td><code>CE+Dice+JReg+Topo</code></td>
      <td><code>BCE+Dice+Flow</code></td>
      <td><code>CE+JReg+BDice</code></td>
      <td align="center">268</td>
      <td align="center">.766</td>
      <td align="center">.909</td>
      <td align="center">.621</td>
      <td align="center">.823</td>
      <td align="center">.619</td>
      <td align="center">.698</td>
      <td align="center">.522</td>
      <td align="center">.850</td>
      <td align="center">.697</td>
      <td align="center">.633</td>
      <td align="center">.597</td>
      <td align="center">.494</td>
      <td align="center">.658</td>    </tr>
  </tbody>
</table>

### Key Takeaways
- **Speed:** `3enc 256px` (`~16h 47m`) trains **`~5h` faster** than `3enc 512px` (`~21h 55m`) with higher accuracy (`0.6349` vs `0.6200`); `2enc_geom` saves `~6h`.
- **What Works:** Uniform `256×256` adaptive GLaS (`2:1:1`, `bs=16`, no-topo) ranks **#1 & #3** (TNBC `0.789 Dice / 0.601 PQ`, GLaS `0.626 PQ`); **`cell_flow`** drives strong nuclear PQ (`0.619–0.641` MoNuSeg, `0.603–0.637` MoNuSAC Class_PQ); **`2enc_geom`** matches `3enc` at 512px (`0.6230`).
- **What Doesn't:** **`cell_j4`** drops `Class_PQ` to `0.540` (`Macrophage 0.302`); **SDF Topology Loss on `256×256` GLaS** hurts cropped glands (`0.603 → 0.555` PQ); **Macrophage** (`0.38–0.51`) remains the main classification bottleneck.

---

## Per-Model, Per-Dataset Best & Worst Prediction Panels (16 Evaluated Models)

> Every panel is embedded directly below per model and per dataset (10 Best & 10 Worst for GLaS, TNBC, and MoNuSAC; Top 7 Best & Bottom 7 Worst covering all 14 images for MoNuSeg).

---

### 1. `mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive`
Summary PQ — GLaS: `0.6258` · MoNuSeg: `0.6280` · TNBC: `0.6011` · MoNuSAC Official Binary_PQ: `0.7005` · MoNuSAC Official Class_PQ: `0.6192`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_35` — Dice: `0.9784` | IoU: `0.9576` | AJI: `0.9576` | Binary_PQ: `0.9535`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #1: testA_35](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_35_panel.png)

2. `testA_53` — Dice: `0.9648` | IoU: `0.9320` | AJI: `0.9320` | Binary_PQ: `0.9256`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #2: testA_53](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_53_panel.png)

3. `testA_50` — Dice: `0.9565` | IoU: `0.9166` | AJI: `0.9166` | Binary_PQ: `0.9095`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #3: testA_50](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png)

4. `testB_5` — Dice: `0.9661` | IoU: `0.9345` | AJI: `0.9345` | Binary_PQ: `0.9061`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #4: testB_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_5_panel.png)

5. `testA_4` — Dice: `0.9662` | IoU: `0.9346` | AJI: `0.9346` | Binary_PQ: `0.8985`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #5: testA_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_4_panel.png)

6. `testA_52` — Dice: `0.9688` | IoU: `0.9395` | AJI: `0.9395` | Binary_PQ: `0.8780`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #6: testA_52](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_52_panel.png)

7. `testA_56` — Dice: `0.9562` | IoU: `0.9160` | AJI: `0.9160` | Binary_PQ: `0.8767`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #7: testA_56](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_56_panel.png)

8. `testA_47` — Dice: `0.9655` | IoU: `0.9334` | AJI: `0.9334` | Binary_PQ: `0.8683`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #8: testA_47](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_47_panel.png)

9. `testA_46` — Dice: `0.9648` | IoU: `0.9319` | AJI: `0.7996` | Binary_PQ: `0.8654`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #9: testA_46](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_46_panel.png)

10. `testA_8` — Dice: `0.9650` | IoU: `0.9323` | AJI: `0.9323` | Binary_PQ: `0.8652`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #10: testA_8](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_8_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7796` | IoU: `0.6388` | AJI: `0.0834` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7501` | IoU: `0.6001` | AJI: `0.0982` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.4860` | IoU: `0.3210` | AJI: `0.1972` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #3: testB_14](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png)

4. `testA_1` — Dice: `0.9010` | IoU: `0.8199` | AJI: `0.1047` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #4: testA_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png)

5. `testA_14` — Dice: `0.8753` | IoU: `0.7783` | AJI: `0.3540` | Binary_PQ: `0.1141`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #5: testA_14](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_14_panel.png)

6. `testA_38` — Dice: `0.8376` | IoU: `0.7206` | AJI: `0.7206` | Binary_PQ: `0.2413`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #6: testA_38](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png)

7. `testA_13` — Dice: `0.8873` | IoU: `0.7975` | AJI: `0.2658` | Binary_PQ: `0.3323`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #7: testA_13](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_13_panel.png)

8. `testB_15` — Dice: `0.8204` | IoU: `0.6955` | AJI: `0.2716` | Binary_PQ: `0.3345`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #8: testB_15](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_15_panel.png)

9. `testA_15` — Dice: `0.5416` | IoU: `0.3714` | AJI: `0.3008` | Binary_PQ: `0.3355`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #9: testA_15](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_15_panel.png)

10. `testA_22` — Dice: `0.9146` | IoU: `0.8427` | AJI: `0.3215` | Binary_PQ: `0.3563`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #10: testA_22](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_22_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8675` | IoU: `0.7661` | AJI: `0.7039` | Binary_PQ: `0.6828`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8456` | IoU: `0.7325` | AJI: `0.6992` | Binary_PQ: `0.6783`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8313` | IoU: `0.7113` | AJI: `0.6472` | Binary_PQ: `0.6752`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #3: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8396` | IoU: `0.7236` | AJI: `0.6881` | Binary_PQ: `0.6707`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8383` | IoU: `0.7217` | AJI: `0.6767` | Binary_PQ: `0.6557`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8254` | IoU: `0.7027` | AJI: `0.6930` | Binary_PQ: `0.6519`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8485` | IoU: `0.7368` | AJI: `0.6859` | Binary_PQ: `0.6506`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7699` | IoU: `0.6259` | AJI: `0.5681` | Binary_PQ: `0.5335`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.7959` | IoU: `0.6610` | AJI: `0.5706` | Binary_PQ: `0.5336`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8046` | IoU: `0.6731` | AJI: `0.5869` | Binary_PQ: `0.5739`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8065` | IoU: `0.6758` | AJI: `0.6356` | Binary_PQ: `0.6046`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #4: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

5. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8142` | IoU: `0.6867` | AJI: `0.6354` | Binary_PQ: `0.6109`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #5: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8578` | IoU: `0.7509` | AJI: `0.6685` | Binary_PQ: `0.6279`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8247` | IoU: `0.7017` | AJI: `0.6458` | Binary_PQ: `0.6428`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_03_03_1` — Dice: `0.8657` | IoU: `0.7632` | AJI: `0.7488` | Binary_PQ: `0.7516`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #1: Slide_03_03_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png)

2. `Slide_09_09_1` — Dice: `0.8695` | IoU: `0.7691` | AJI: `0.7381` | Binary_PQ: `0.7347`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #2: Slide_09_09_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png)

3. `Slide_01_01_6` — Dice: `0.8494` | IoU: `0.7383` | AJI: `0.7383` | Binary_PQ: `0.7302`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #3: Slide_01_01_6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png)

4. `Slide_11_11_1` — Dice: `0.8697` | IoU: `0.7695` | AJI: `0.7303` | Binary_PQ: `0.7211`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #4: Slide_11_11_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png)

5. `Slide_04_04_1` — Dice: `0.8817` | IoU: `0.7884` | AJI: `0.7274` | Binary_PQ: `0.7123`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #5: Slide_04_04_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png)

6. `Slide_01_01_4` — Dice: `0.8706` | IoU: `0.7708` | AJI: `0.7345` | Binary_PQ: `0.7059`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #6: Slide_01_01_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png)

7. `Slide_01_01_2` — Dice: `0.8753` | IoU: `0.7782` | AJI: `0.6649` | Binary_PQ: `0.6932`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #7: Slide_01_01_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png)

8. `Slide_11_11_2` — Dice: `0.8178` | IoU: `0.6918` | AJI: `0.6677` | Binary_PQ: `0.6819`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #8: Slide_11_11_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png)

9. `Slide_05_05_3` — Dice: `0.8630` | IoU: `0.7590` | AJI: `0.7282` | Binary_PQ: `0.6808`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #9: Slide_05_05_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_05_05_3_panel.png)

10. `Slide_06_06_1` — Dice: `0.8457` | IoU: `0.7326` | AJI: `0.6450` | Binary_PQ: `0.6781`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #10: Slide_06_06_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_1_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.1831` | IoU: `0.1008` | AJI: `0.1008` | Binary_PQ: `0.1852`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_06_06_3` — Dice: `0.7497` | IoU: `0.5996` | AJI: `0.4831` | Binary_PQ: `0.4151`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #2: Slide_06_06_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png)

3. `Slide_04_04_3` — Dice: `0.7142` | IoU: `0.5554` | AJI: `0.5459` | Binary_PQ: `0.4226`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #3: Slide_04_04_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png)

4. `Slide_01_01_5` — Dice: `0.5975` | IoU: `0.4260` | AJI: `0.4260` | Binary_PQ: `0.4283`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #4: Slide_01_01_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png)

5. `Slide_04_04_5` — Dice: `0.7584` | IoU: `0.6108` | AJI: `0.6108` | Binary_PQ: `0.4434`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #5: Slide_04_04_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png)

6. `Slide_04_04_2` — Dice: `0.7736` | IoU: `0.6308` | AJI: `0.6021` | Binary_PQ: `0.4663`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #6: Slide_04_04_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png)

7. `Slide_10_10_4` — Dice: `0.6486` | IoU: `0.4799` | AJI: `0.4799` | Binary_PQ: `0.5144`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #7: Slide_10_10_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png)

8. `Slide_06_06_2` — Dice: `0.7459` | IoU: `0.5948` | AJI: `0.4954` | Binary_PQ: `0.5146`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #8: Slide_06_06_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_2_panel.png)

9. `Slide_10_10_2` — Dice: `0.8018` | IoU: `0.6692` | AJI: `0.5654` | Binary_PQ: `0.5300`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #9: Slide_10_10_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png)

10. `Slide_04_04_7` — Dice: `0.7679` | IoU: `0.6232` | AJI: `0.5741` | Binary_PQ: `0.5331`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #10: Slide_04_04_7](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9271` | IoU: `0.8642` | AJI: `0.8642` | Binary_PQ: `0.8654` | Class_PQ: `0.8654`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #1: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9237` | IoU: `0.8582` | AJI: `0.8582` | Binary_PQ: `0.8551` | Class_PQ: `0.8551`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9117` | IoU: `0.8378` | AJI: `0.8373` | Binary_PQ: `0.8335` | Class_PQ: `0.8335`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #3: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

4. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9059` | IoU: `0.8280` | AJI: `0.8223` | Binary_PQ: `0.8197` | Class_PQ: `0.8197`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #4: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

5. `TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002` — Official Dice: `0.9038` | IoU: `0.8244` | AJI: `0.8167` | Binary_PQ: `0.8119` | Class_PQ: `0.8189`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #5: TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png)

6. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6` — Official Dice: `0.9344` | IoU: `0.8769` | AJI: `0.8769` | Binary_PQ: `0.8660` | Class_PQ: `0.8169`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #6: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6_monusac_panel.png)

7. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9051` | IoU: `0.8267` | AJI: `0.8230` | Binary_PQ: `0.8142` | Class_PQ: `0.8142`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #7: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

8. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8901` | IoU: `0.8019` | AJI: `0.8019` | Binary_PQ: `0.8109` | Class_PQ: `0.8109`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #8: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

9. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_002` — Official Dice: `0.8890` | IoU: `0.8001` | AJI: `0.7937` | Binary_PQ: `0.7924` | Class_PQ: `0.8089`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #9: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_002](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_002_monusac_panel.png)

10. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.8900` | IoU: `0.8018` | AJI: `0.8018` | Binary_PQ: `0.8028` | Class_PQ: `0.8028`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #10: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

**Worst 10**

1. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8662` | IoU: `0.7640` | AJI: `0.7379` | Binary_PQ: `0.6810` | Class_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #1: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.5966` | IoU: `0.4251` | AJI: `0.3127` | Binary_PQ: `0.1035` | Class_PQ: `0.0406`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #2: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

3. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9145` | IoU: `0.8425` | AJI: `0.8367` | Binary_PQ: `0.6453` | Class_PQ: `0.1153`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #3: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

4. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.7359` | IoU: `0.5821` | AJI: `0.5431` | Binary_PQ: `0.6360` | Class_PQ: `0.1361`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #4: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

5. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.8552` | IoU: `0.7470` | AJI: `0.4702` | Binary_PQ: `0.4051` | Class_PQ: `0.1573`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #5: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

6. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3` — Official Dice: `0.9040` | IoU: `0.8248` | AJI: `0.6987` | Binary_PQ: `0.4628` | Class_PQ: `0.1886`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #6: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png)

7. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.4991` | IoU: `0.3325` | AJI: `0.2968` | Binary_PQ: `0.3036` | Class_PQ: `0.2010`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #7: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

8. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6` — Official Dice: `0.8995` | IoU: `0.8173` | AJI: `0.7135` | Binary_PQ: `0.6935` | Class_PQ: `0.2034`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #8: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png)

9. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_2` — Official Dice: `0.7932` | IoU: `0.6572` | AJI: `0.6338` | Binary_PQ: `0.5345` | Class_PQ: `0.2078`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #9: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8688` | IoU: `0.7680` | AJI: `0.6817` | Binary_PQ: `0.6738` | Class_PQ: `0.2230`

![mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #10: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

---

### 2. `mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive`
Summary PQ — GLaS: `0.6230` · MoNuSeg: `0.6356` · TNBC: `0.5430` · MoNuSAC Official Binary_PQ: `0.7033` · MoNuSAC Official Class_PQ: `0.6353`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_51` — Dice: `0.9767` | IoU: `0.9546` | AJI: `0.9546` | Binary_PQ: `0.9545`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #1: testA_51](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_51_panel.png)

2. `testA_16` — Dice: `0.9698` | IoU: `0.9414` | AJI: `0.9414` | Binary_PQ: `0.9191`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #2: testA_16](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_16_panel.png)

3. `testA_52` — Dice: `0.9664` | IoU: `0.9349` | AJI: `0.9349` | Binary_PQ: `0.9184`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #3: testA_52](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_52_panel.png)

4. `testA_35` — Dice: `0.9721` | IoU: `0.9456` | AJI: `0.9456` | Binary_PQ: `0.9170`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #4: testA_35](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png)

5. `testA_30` — Dice: `0.9560` | IoU: `0.9157` | AJI: `0.9157` | Binary_PQ: `0.9013`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #5: testA_30](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_30_panel.png)

6. `testA_39` — Dice: `0.9404` | IoU: `0.8874` | AJI: `0.8874` | Binary_PQ: `0.8959`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #6: testA_39](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_39_panel.png)

7. `testA_4` — Dice: `0.9642` | IoU: `0.9310` | AJI: `0.9310` | Binary_PQ: `0.8944`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #7: testA_4](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_4_panel.png)

8. `testB_5` — Dice: `0.9603` | IoU: `0.9236` | AJI: `0.9236` | Binary_PQ: `0.8905`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #8: testB_5](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_5_panel.png)

9. `testA_58` — Dice: `0.9674` | IoU: `0.9369` | AJI: `0.9044` | Binary_PQ: `0.8679`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #9: testA_58](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_58_panel.png)

10. `testA_31` — Dice: `0.9720` | IoU: `0.9455` | AJI: `0.9455` | Binary_PQ: `0.8586`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #10: testA_31](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_31_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7547` | IoU: `0.6060` | AJI: `0.0813` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7625` | IoU: `0.6161` | AJI: `0.1010` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png)

3. `testA_1` — Dice: `0.9215` | IoU: `0.8544` | AJI: `0.1185` | Binary_PQ: `0.0575`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #3: testA_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_1_panel.png)

4. `testB_14` — Dice: `0.5838` | IoU: `0.4123` | AJI: `0.3576` | Binary_PQ: `0.0994`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #4: testB_14](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png)

5. `testA_17` — Dice: `0.6943` | IoU: `0.5318` | AJI: `0.3506` | Binary_PQ: `0.1687`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #5: testA_17](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_17_panel.png)

6. `testA_38` — Dice: `0.9066` | IoU: `0.8291` | AJI: `0.8291` | Binary_PQ: `0.1872`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #6: testA_38](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_38_panel.png)

7. `testB_6` — Dice: `0.7717` | IoU: `0.6283` | AJI: `0.3730` | Binary_PQ: `0.2140`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #7: testB_6](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_6_panel.png)

8. `testA_24` — Dice: `0.7604` | IoU: `0.6134` | AJI: `0.3569` | Binary_PQ: `0.2203`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #8: testA_24](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_24_panel.png)

9. `testB_1` — Dice: `0.6798` | IoU: `0.5149` | AJI: `0.2948` | Binary_PQ: `0.2243`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #9: testB_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_1_panel.png)

10. `testA_7` — Dice: `0.8471` | IoU: `0.7347` | AJI: `0.3826` | Binary_PQ: `0.2421`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #10: testA_7](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_7_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8769` | IoU: `0.7808` | AJI: `0.7126` | Binary_PQ: `0.6939`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8545` | IoU: `0.7460` | AJI: `0.6746` | Binary_PQ: `0.6846`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #2: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

3. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8499` | IoU: `0.7389` | AJI: `0.6949` | Binary_PQ: `0.6792`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #3: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8449` | IoU: `0.7315` | AJI: `0.6888` | Binary_PQ: `0.6639`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8433` | IoU: `0.7291` | AJI: `0.6887` | Binary_PQ: `0.6633`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8298` | IoU: `0.7091` | AJI: `0.6852` | Binary_PQ: `0.6596`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8472` | IoU: `0.7348` | AJI: `0.6795` | Binary_PQ: `0.6483`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8066` | IoU: `0.6759` | AJI: `0.5816` | Binary_PQ: `0.5502`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #1: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

2. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7868` | IoU: `0.6485` | AJI: `0.5758` | Binary_PQ: `0.5612`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #2: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8116` | IoU: `0.6829` | AJI: `0.5914` | Binary_PQ: `0.5817`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8185` | IoU: `0.6928` | AJI: `0.6392` | Binary_PQ: `0.6132`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8189` | IoU: `0.6933` | AJI: `0.6481` | Binary_PQ: `0.6245`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8643` | IoU: `0.7611` | AJI: `0.6603` | Binary_PQ: `0.6309`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8278` | IoU: `0.7061` | AJI: `0.6578` | Binary_PQ: `0.6432`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_11_11_1` — Dice: `0.8974` | IoU: `0.8138` | AJI: `0.7590` | Binary_PQ: `0.7543`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #1: Slide_11_11_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png)

2. `Slide_09_09_1` — Dice: `0.8722` | IoU: `0.7733` | AJI: `0.7424` | Binary_PQ: `0.7358`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #2: Slide_09_09_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png)

3. `Slide_01_01_4` — Dice: `0.8488` | IoU: `0.7373` | AJI: `0.7005` | Binary_PQ: `0.7037`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #3: Slide_01_01_4](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png)

4. `Slide_04_04_1` — Dice: `0.8830` | IoU: `0.7906` | AJI: `0.7169` | Binary_PQ: `0.7032`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #4: Slide_04_04_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png)

5. `Slide_08_08_1` — Dice: `0.8433` | IoU: `0.7291` | AJI: `0.6587` | Binary_PQ: `0.6867`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #5: Slide_08_08_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png)

6. `Slide_01_01_2` — Dice: `0.8904` | IoU: `0.8024` | AJI: `0.6346` | Binary_PQ: `0.6811`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #6: Slide_01_01_2](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png)

7. `Slide_03_03_1` — Dice: `0.7941` | IoU: `0.6586` | AJI: `0.6586` | Binary_PQ: `0.6703`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #7: Slide_03_03_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png)

8. `Slide_07_07_2` — Dice: `0.8293` | IoU: `0.7083` | AJI: `0.7038` | Binary_PQ: `0.6699`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #8: Slide_07_07_2](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_07_07_2_panel.png)

9. `Slide_05_05_3` — Dice: `0.8568` | IoU: `0.7496` | AJI: `0.6993` | Binary_PQ: `0.6686`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #9: Slide_05_05_3](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_05_05_3_panel.png)

10. `Slide_02_02_3` — Dice: `0.8477` | IoU: `0.7357` | AJI: `0.6882` | Binary_PQ: `0.6683`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #10: Slide_02_02_3](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png)

**Worst 10**

1. `Slide_10_10_4` — Dice: `0.1065` | IoU: `0.0562` | AJI: `0.0562` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #1: Slide_10_10_4](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png)

2. `Slide_09_09_6` — Dice: `0.0000` | IoU: `0.0000` | AJI: `0.0000` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #2: Slide_09_09_6](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png)

3. `Slide_04_04_3` — Dice: `0.4427` | IoU: `0.2842` | AJI: `0.2704` | Binary_PQ: `0.1022`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #3: Slide_04_04_3](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png)

4. `Slide_06_06_3` — Dice: `0.4484` | IoU: `0.2890` | AJI: `0.2683` | Binary_PQ: `0.2882`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #4: Slide_06_06_3](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png)

5. `Slide_01_01_5` — Dice: `0.3777` | IoU: `0.2328` | AJI: `0.2328` | Binary_PQ: `0.3153`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #5: Slide_01_01_5](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png)

6. `Slide_11_11_2` — Dice: `0.5888` | IoU: `0.4172` | AJI: `0.3904` | Binary_PQ: `0.3281`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #6: Slide_11_11_2](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png)

7. `Slide_04_04_2` — Dice: `0.7185` | IoU: `0.5606` | AJI: `0.5606` | Binary_PQ: `0.3876`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #7: Slide_04_04_2](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png)

8. `Slide_04_04_5` — Dice: `0.5590` | IoU: `0.3879` | AJI: `0.3879` | Binary_PQ: `0.3994`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #8: Slide_04_04_5](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png)

9. `Slide_01_01_6` — Dice: `0.6993` | IoU: `0.5376` | AJI: `0.5376` | Binary_PQ: `0.4244`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #9: Slide_01_01_6](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png)

10. `Slide_11_11_3` — Dice: `0.7249` | IoU: `0.5684` | AJI: `0.5002` | Binary_PQ: `0.4719`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #10: Slide_11_11_3](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_3_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9522` | IoU: `0.9088` | AJI: `0.9018` | Binary_PQ: `0.9009` | Class_PQ: `0.9009`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #1: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

2. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9231` | IoU: `0.8573` | AJI: `0.8558` | Binary_PQ: `0.8517` | Class_PQ: `0.8517`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #2: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

3. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9208` | IoU: `0.8533` | AJI: `0.8533` | Binary_PQ: `0.8503` | Class_PQ: `0.8503`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #3: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

4. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9189` | IoU: `0.8500` | AJI: `0.8500` | Binary_PQ: `0.8465` | Class_PQ: `0.8465`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #4: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

5. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9151` | IoU: `0.8434` | AJI: `0.8434` | Binary_PQ: `0.8408` | Class_PQ: `0.8408`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #5: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

6. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.9059` | IoU: `0.8280` | AJI: `0.8280` | Binary_PQ: `0.8272` | Class_PQ: `0.8272`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #6: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

7. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9108` | IoU: `0.8362` | AJI: `0.8324` | Binary_PQ: `0.8158` | Class_PQ: `0.8158`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #7: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

8. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8950` | IoU: `0.8099` | AJI: `0.8099` | Binary_PQ: `0.8117` | Class_PQ: `0.8117`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #8: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

9. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_1` — Official Dice: `0.8884` | IoU: `0.7992` | AJI: `0.7954` | Binary_PQ: `0.8004` | Class_PQ: `0.8025`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #9: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_1_monusac_panel.png)

10. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.8991` | IoU: `0.8167` | AJI: `0.8154` | Binary_PQ: `0.7992` | Class_PQ: `0.7992`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #10: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

**Worst 10**

1. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8932` | IoU: `0.8071` | AJI: `0.8065` | Binary_PQ: `0.7137` | Class_PQ: `0.0000`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #1: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.3041` | IoU: `0.1793` | AJI: `0.1787` | Binary_PQ: `0.0976` | Class_PQ: `0.0353`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #2: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

3. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.4304` | IoU: `0.2742` | AJI: `0.2742` | Binary_PQ: `0.3356` | Class_PQ: `0.0672`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #3: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

4. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3` — Official Dice: `0.7883` | IoU: `0.6506` | AJI: `0.5425` | Binary_PQ: `0.4097` | Class_PQ: `0.1313`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #4: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png)

5. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.8289` | IoU: `0.7078` | AJI: `0.6963` | Binary_PQ: `0.6715` | Class_PQ: `0.1665`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #5: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

6. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.4218` | IoU: `0.2673` | AJI: `0.2521` | Binary_PQ: `0.2882` | Class_PQ: `0.1768`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #6: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

7. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8660` | IoU: `0.7637` | AJI: `0.6652` | Binary_PQ: `0.6461` | Class_PQ: `0.2130`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #7: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

8. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_004` — Official Dice: `0.8308` | IoU: `0.7105` | AJI: `0.6800` | Binary_PQ: `0.6401` | Class_PQ: `0.2327`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #8: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_004_monusac_panel.png)

9. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001` — Official Dice: `0.8065` | IoU: `0.6757` | AJI: `0.6701` | Binary_PQ: `0.6195` | Class_PQ: `0.2436`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #9: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001_monusac_panel.png)

10. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_1` — Official Dice: `0.8759` | IoU: `0.7791` | AJI: `0.7489` | Binary_PQ: `0.7433` | Class_PQ: `0.2479`

![mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #10: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_1_monusac_panel.png)

---

### 3. `mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive`
Summary PQ — GLaS: `0.6356` · MoNuSeg: `0.6193` · TNBC: `0.5458` · MoNuSAC Official Binary_PQ: `0.6917` · MoNuSAC Official Class_PQ: `0.6230`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_31` — Dice: `0.9723` | IoU: `0.9460` | AJI: `0.9460` | Binary_PQ: `0.9442`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #1: testA_31](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_31_panel.png)

2. `testA_20` — Dice: `0.9646` | IoU: `0.9317` | AJI: `0.9317` | Binary_PQ: `0.9339`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #2: testA_20](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_20_panel.png)

3. `testA_2` — Dice: `0.9597` | IoU: `0.9224` | AJI: `0.9224` | Binary_PQ: `0.9202`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #3: testA_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_2_panel.png)

4. `testA_52` — Dice: `0.9679` | IoU: `0.9378` | AJI: `0.9378` | Binary_PQ: `0.9199`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #4: testA_52](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_52_panel.png)

5. `testA_35` — Dice: `0.9730` | IoU: `0.9474` | AJI: `0.9474` | Binary_PQ: `0.9185`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #5: testA_35](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png)

6. `testB_5` — Dice: `0.9636` | IoU: `0.9298` | AJI: `0.9298` | Binary_PQ: `0.9028`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #6: testB_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_5_panel.png)

7. `testA_29` — Dice: `0.9620` | IoU: `0.9268` | AJI: `0.9268` | Binary_PQ: `0.8927`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #7: testA_29](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_29_panel.png)

8. `testA_58` — Dice: `0.9657` | IoU: `0.9337` | AJI: `0.9009` | Binary_PQ: `0.8879`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #8: testA_58](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_58_panel.png)

9. `testA_44` — Dice: `0.9722` | IoU: `0.9458` | AJI: `0.9458` | Binary_PQ: `0.8871`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #9: testA_44](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_44_panel.png)

10. `testA_43` — Dice: `0.9653` | IoU: `0.9329` | AJI: `0.9329` | Binary_PQ: `0.8835`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #10: testA_43](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_43_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7602` | IoU: `0.6131` | AJI: `0.0800` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7907` | IoU: `0.6539` | AJI: `0.1208` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.5850` | IoU: `0.4134` | AJI: `0.3579` | Binary_PQ: `0.0839`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #3: testB_14](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png)

4. `testA_1` — Dice: `0.9738` | IoU: `0.9489` | AJI: `0.1990` | Binary_PQ: `0.1245`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #4: testA_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_1_panel.png)

5. `testA_15` — Dice: `0.5689` | IoU: `0.3976` | AJI: `0.2830` | Binary_PQ: `0.1956`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #5: testA_15](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_15_panel.png)

6. `testA_38` — Dice: `0.7453` | IoU: `0.5940` | AJI: `0.5940` | Binary_PQ: `0.2103`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #6: testA_38](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_38_panel.png)

7. `testB_15` — Dice: `0.8669` | IoU: `0.7650` | AJI: `0.2989` | Binary_PQ: `0.2330`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #7: testB_15](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_15_panel.png)

8. `testB_1` — Dice: `0.6925` | IoU: `0.5296` | AJI: `0.5296` | Binary_PQ: `0.2570`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #8: testB_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_1_panel.png)

9. `testA_14` — Dice: `0.8726` | IoU: `0.7740` | AJI: `0.5352` | Binary_PQ: `0.2614`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #9: testA_14](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_14_panel.png)

10. `testA_21` — Dice: `0.8708` | IoU: `0.7712` | AJI: `0.6160` | Binary_PQ: `0.2838`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #10: testA_21](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_21_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8721` | IoU: `0.7732` | AJI: `0.6999` | Binary_PQ: `0.6821`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8442` | IoU: `0.7304` | AJI: `0.6891` | Binary_PQ: `0.6734`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8439` | IoU: `0.7299` | AJI: `0.6617` | Binary_PQ: `0.6601`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #3: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8408` | IoU: `0.7253` | AJI: `0.6830` | Binary_PQ: `0.6518`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8302` | IoU: `0.7097` | AJI: `0.6644` | Binary_PQ: `0.6397`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8229` | IoU: `0.6991` | AJI: `0.6435` | Binary_PQ: `0.6338`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #6: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8383` | IoU: `0.7216` | AJI: `0.6537` | Binary_PQ: `0.6261`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7666` | IoU: `0.6215` | AJI: `0.5725` | Binary_PQ: `0.5419`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8120` | IoU: `0.6835` | AJI: `0.5925` | Binary_PQ: `0.5543`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8003` | IoU: `0.6671` | AJI: `0.5838` | Binary_PQ: `0.5704`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8039` | IoU: `0.6721` | AJI: `0.6187` | Binary_PQ: `0.5924`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.7998` | IoU: `0.6664` | AJI: `0.6270` | Binary_PQ: `0.6017`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8556` | IoU: `0.7476` | AJI: `0.6514` | Binary_PQ: `0.6161`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8222` | IoU: `0.6981` | AJI: `0.6717` | Binary_PQ: `0.6255`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #7: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_11_11_1` — Dice: `0.8760` | IoU: `0.7794` | AJI: `0.7326` | Binary_PQ: `0.7239`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #1: Slide_11_11_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png)

2. `Slide_04_04_1` — Dice: `0.8838` | IoU: `0.7918` | AJI: `0.6979` | Binary_PQ: `0.6962`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #2: Slide_04_04_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png)

3. `Slide_01_01_2` — Dice: `0.8883` | IoU: `0.7990` | AJI: `0.6430` | Binary_PQ: `0.6930`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #3: Slide_01_01_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png)

4. `Slide_01_01_4` — Dice: `0.8405` | IoU: `0.7249` | AJI: `0.6920` | Binary_PQ: `0.6891`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #4: Slide_01_01_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png)

5. `Slide_03_03_1` — Dice: `0.8074` | IoU: `0.6770` | AJI: `0.6633` | Binary_PQ: `0.6875`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #5: Slide_03_03_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png)

6. `Slide_09_09_1` — Dice: `0.8558` | IoU: `0.7479` | AJI: `0.7325` | Binary_PQ: `0.6847`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #6: Slide_09_09_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png)

7. `Slide_07_07_2` — Dice: `0.8323` | IoU: `0.7127` | AJI: `0.6994` | Binary_PQ: `0.6719`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #7: Slide_07_07_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_07_07_2_panel.png)

8. `Slide_02_02_2` — Dice: `0.8129` | IoU: `0.6848` | AJI: `0.6625` | Binary_PQ: `0.6714`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #8: Slide_02_02_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_2_panel.png)

9. `Slide_08_08_1` — Dice: `0.8316` | IoU: `0.7117` | AJI: `0.6692` | Binary_PQ: `0.6691`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #9: Slide_08_08_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png)

10. `Slide_03_03_2` — Dice: `0.8074` | IoU: `0.6770` | AJI: `0.6770` | Binary_PQ: `0.6667`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #10: Slide_03_03_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_2_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.3963` | IoU: `0.2471` | AJI: `0.2471` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_04_04_3` — Dice: `0.0279` | IoU: `0.0141` | AJI: `0.0141` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #2: Slide_04_04_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png)

3. `Slide_10_10_4` — Dice: `0.4235` | IoU: `0.2686` | AJI: `0.1671` | Binary_PQ: `0.1946`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #3: Slide_10_10_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png)

4. `Slide_04_04_5` — Dice: `0.2984` | IoU: `0.1753` | AJI: `0.1753` | Binary_PQ: `0.2096`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #4: Slide_04_04_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png)

5. `Slide_01_01_5` — Dice: `0.4745` | IoU: `0.3110` | AJI: `0.3110` | Binary_PQ: `0.2748`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #5: Slide_01_01_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png)

6. `Slide_04_04_2` — Dice: `0.6553` | IoU: `0.4873` | AJI: `0.4873` | Binary_PQ: `0.3209`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #6: Slide_04_04_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png)

7. `Slide_06_06_3` — Dice: `0.5772` | IoU: `0.4057` | AJI: `0.3573` | Binary_PQ: `0.3432`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #7: Slide_06_06_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png)

8. `Slide_04_04_7` — Dice: `0.6098` | IoU: `0.4387` | AJI: `0.4266` | Binary_PQ: `0.3975`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #8: Slide_04_04_7](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png)

9. `Slide_11_11_2` — Dice: `0.5882` | IoU: `0.4166` | AJI: `0.3982` | Binary_PQ: `0.4343`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #9: Slide_11_11_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png)

10. `Slide_06_06_2` — Dice: `0.7540` | IoU: `0.6051` | AJI: `0.5386` | Binary_PQ: `0.4653`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #10: Slide_06_06_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_2_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.9203` | IoU: `0.8524` | AJI: `0.8524` | Binary_PQ: `0.8491` | Class_PQ: `0.8491`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #1: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9151` | IoU: `0.8434` | AJI: `0.8434` | Binary_PQ: `0.8410` | Class_PQ: `0.8410`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9116` | IoU: `0.8375` | AJI: `0.8316` | Binary_PQ: `0.8300` | Class_PQ: `0.8300`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9042` | IoU: `0.8251` | AJI: `0.8246` | Binary_PQ: `0.8202` | Class_PQ: `0.8202`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #4: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

5. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9064` | IoU: `0.8289` | AJI: `0.8246` | Binary_PQ: `0.8146` | Class_PQ: `0.8146`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #5: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

6. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8917` | IoU: `0.8046` | AJI: `0.8046` | Binary_PQ: `0.8120` | Class_PQ: `0.8120`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #6: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

7. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.8962` | IoU: `0.8120` | AJI: `0.8120` | Binary_PQ: `0.8093` | Class_PQ: `0.8093`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #7: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

8. `TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002` — Official Dice: `0.8885` | IoU: `0.7994` | AJI: `0.7933` | Binary_PQ: `0.7552` | Class_PQ: `0.8061`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #8: TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png)

9. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.9001` | IoU: `0.8183` | AJI: `0.8171` | Binary_PQ: `0.8007` | Class_PQ: `0.8007`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #9: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_005` — Official Dice: `0.8850` | IoU: `0.7937` | AJI: `0.7937` | Binary_PQ: `0.7722` | Class_PQ: `0.7849`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #10: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_005](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_005_monusac_panel.png)

**Worst 10**

1. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.3611` | IoU: `0.2203` | AJI: `0.2111` | Binary_PQ: `0.2120` | Class_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #1: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

2. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8838` | IoU: `0.7919` | AJI: `0.7910` | Binary_PQ: `0.6894` | Class_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #2: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.5712` | IoU: `0.3997` | AJI: `0.3288` | Binary_PQ: `0.1538` | Class_PQ: `0.0813`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #3: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

4. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9314` | IoU: `0.8717` | AJI: `0.8662` | Binary_PQ: `0.7757` | Class_PQ: `0.1166`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #4: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

5. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.2857` | IoU: `0.1666` | AJI: `0.1525` | Binary_PQ: `0.2641` | Class_PQ: `0.1444`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #5: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

6. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.8539` | IoU: `0.7450` | AJI: `0.7285` | Binary_PQ: `0.6901` | Class_PQ: `0.1640`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #6: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

7. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3` — Official Dice: `0.8534` | IoU: `0.7442` | AJI: `0.7442` | Binary_PQ: `0.7450` | Class_PQ: `0.2036`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #7: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3_monusac_panel.png)

8. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002` — Official Dice: `0.6636` | IoU: `0.4965` | AJI: `0.4666` | Binary_PQ: `0.6326` | Class_PQ: `0.2405`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #8: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002_monusac_panel.png)

9. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4` — Official Dice: `0.8281` | IoU: `0.7067` | AJI: `0.7067` | Binary_PQ: `0.7474` | Class_PQ: `0.2479`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #9: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png)

10. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004` — Official Dice: `0.8583` | IoU: `0.7517` | AJI: `0.7273` | Binary_PQ: `0.6674` | Class_PQ: `0.2498`

![mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #10: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004_monusac_panel.png)

---

### 4. `mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr`
Summary PQ — GLaS: `0.6058` · MoNuSeg: `0.6415` · TNBC: `0.5371` · MoNuSAC Official Binary_PQ: `0.7071` · MoNuSAC Official Class_PQ: `0.6233`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_35` — Dice: `0.9733` | IoU: `0.9480` | AJI: `0.9480` | Binary_PQ: `0.9432`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #1: testA_35](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_35_panel.png)

2. `testA_31` — Dice: `0.9708` | IoU: `0.9433` | AJI: `0.9433` | Binary_PQ: `0.9395`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #2: testA_31](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_31_panel.png)

3. `testA_20` — Dice: `0.9639` | IoU: `0.9303` | AJI: `0.9303` | Binary_PQ: `0.9315`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #3: testA_20](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_20_panel.png)

4. `testA_50` — Dice: `0.9540` | IoU: `0.9120` | AJI: `0.9120` | Binary_PQ: `0.8989`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #4: testA_50](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_50_panel.png)

5. `testA_58` — Dice: `0.9687` | IoU: `0.9394` | AJI: `0.9044` | Binary_PQ: `0.8896`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #5: testA_58](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_58_panel.png)

6. `testB_5` — Dice: `0.9592` | IoU: `0.9216` | AJI: `0.9216` | Binary_PQ: `0.8879`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #6: testB_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_5_panel.png)

7. `testA_4` — Dice: `0.9590` | IoU: `0.9212` | AJI: `0.9212` | Binary_PQ: `0.8815`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #7: testA_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_4_panel.png)

8. `testA_52` — Dice: `0.9641` | IoU: `0.9306` | AJI: `0.8461` | Binary_PQ: `0.8612`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #8: testA_52](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_52_panel.png)

9. `testA_47` — Dice: `0.9509` | IoU: `0.9064` | AJI: `0.5769` | Binary_PQ: `0.8499`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #9: testA_47](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_47_panel.png)

10. `testA_43` — Dice: `0.9663` | IoU: `0.9348` | AJI: `0.8233` | Binary_PQ: `0.8485`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Best 10 #10: testA_43](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_43_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7534` | IoU: `0.6043` | AJI: `0.0844` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #1: testB_9](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7223` | IoU: `0.5653` | AJI: `0.1074` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #2: testB_16](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_16_panel.png)

3. `testB_1` — Dice: `0.6825` | IoU: `0.5181` | AJI: `0.2484` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #3: testB_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_1_panel.png)

4. `testB_14` — Dice: `0.5927` | IoU: `0.4212` | AJI: `0.3823` | Binary_PQ: `0.0571`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #4: testB_14](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_14_panel.png)

5. `testA_14` — Dice: `0.7824` | IoU: `0.6426` | AJI: `0.2403` | Binary_PQ: `0.0949`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #5: testA_14](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_14_panel.png)

6. `testA_15` — Dice: `0.6190` | IoU: `0.4482` | AJI: `0.3042` | Binary_PQ: `0.1119`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #6: testA_15](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_15_panel.png)

7. `testA_38` — Dice: `0.7594` | IoU: `0.6122` | AJI: `0.6122` | Binary_PQ: `0.1837`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #7: testA_38](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_38_panel.png)

8. `testB_6` — Dice: `0.8548` | IoU: `0.7465` | AJI: `0.4572` | Binary_PQ: `0.1933`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #8: testB_6](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_6_panel.png)

9. `testA_2` — Dice: `0.8412` | IoU: `0.7259` | AJI: `0.6742` | Binary_PQ: `0.2691`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #9: testA_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_2_panel.png)

10. `testA_1` — Dice: `0.8850` | IoU: `0.7938` | AJI: `0.2019` | Binary_PQ: `0.2744`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr glas Worst 10 #10: testA_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_1_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8823` | IoU: `0.7894` | AJI: `0.7286` | Binary_PQ: `0.7135`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8515` | IoU: `0.7413` | AJI: `0.7111` | Binary_PQ: `0.6940`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8447` | IoU: `0.7312` | AJI: `0.6941` | Binary_PQ: `0.6873`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #3: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

4. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8474` | IoU: `0.7352` | AJI: `0.6917` | Binary_PQ: `0.6692`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #4: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

5. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8421` | IoU: `0.7273` | AJI: `0.6612` | Binary_PQ: `0.6689`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #5: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

6. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8320` | IoU: `0.7123` | AJI: `0.6550` | Binary_PQ: `0.6548`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #6: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

7. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8629` | IoU: `0.7589` | AJI: `0.6696` | Binary_PQ: `0.6455`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #7: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8074` | IoU: `0.6771` | AJI: `0.5625` | Binary_PQ: `0.5511`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #1: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

2. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7804` | IoU: `0.6399` | AJI: `0.6030` | Binary_PQ: `0.5647`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #2: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8098` | IoU: `0.6804` | AJI: `0.6005` | Binary_PQ: `0.5922`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8101` | IoU: `0.6808` | AJI: `0.6378` | Binary_PQ: `0.6247`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #4: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

5. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8202` | IoU: `0.6952` | AJI: `0.6545` | Binary_PQ: `0.6318`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #5: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8199` | IoU: `0.6948` | AJI: `0.6728` | Binary_PQ: `0.6389`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8476` | IoU: `0.7356` | AJI: `0.6748` | Binary_PQ: `0.6440`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8747` | IoU: `0.7773` | AJI: `0.7463` | Binary_PQ: `0.7458`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_11_11_1` — Dice: `0.8848` | IoU: `0.7933` | AJI: `0.7492` | Binary_PQ: `0.7445`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #2: Slide_11_11_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_11_11_1_panel.png)

3. `Slide_04_04_1` — Dice: `0.8872` | IoU: `0.7973` | AJI: `0.7151` | Binary_PQ: `0.7169`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #3: Slide_04_04_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_1_panel.png)

4. `Slide_02_02_2` — Dice: `0.8099` | IoU: `0.6806` | AJI: `0.6670` | Binary_PQ: `0.7084`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #4: Slide_02_02_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_02_02_2_panel.png)

5. `Slide_06_06_1` — Dice: `0.8397` | IoU: `0.7237` | AJI: `0.7026` | Binary_PQ: `0.6892`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #5: Slide_06_06_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_06_06_1_panel.png)

6. `Slide_01_01_2` — Dice: `0.8866` | IoU: `0.7962` | AJI: `0.6715` | Binary_PQ: `0.6798`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #6: Slide_01_01_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_2_panel.png)

7. `Slide_04_04_8` — Dice: `0.8660` | IoU: `0.7637` | AJI: `0.6703` | Binary_PQ: `0.6752`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #7: Slide_04_04_8](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_8_panel.png)

8. `Slide_02_02_3` — Dice: `0.8475` | IoU: `0.7353` | AJI: `0.7008` | Binary_PQ: `0.6691`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #8: Slide_02_02_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_02_02_3_panel.png)

9. `Slide_07_07_2` — Dice: `0.8080` | IoU: `0.6778` | AJI: `0.6555` | Binary_PQ: `0.6675`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #9: Slide_07_07_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_07_07_2_panel.png)

10. `Slide_09_09_5` — Dice: `0.8286` | IoU: `0.7074` | AJI: `0.6839` | Binary_PQ: `0.6665`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #10: Slide_09_09_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_5_panel.png)

**Worst 10**

1. `Slide_10_10_4` — Dice: `0.0284` | IoU: `0.0144` | AJI: `0.0144` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #1: Slide_10_10_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_10_10_4_panel.png)

2. `Slide_09_09_6` — Dice: `0.1840` | IoU: `0.1013` | AJI: `0.0537` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #2: Slide_09_09_6](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_6_panel.png)

3. `Slide_04_04_5` — Dice: `0.1777` | IoU: `0.0975` | AJI: `0.0975` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #3: Slide_04_04_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_5_panel.png)

4. `Slide_04_04_3` — Dice: `0.0000` | IoU: `0.0000` | AJI: `0.0000` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #4: Slide_04_04_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_3_panel.png)

5. `Slide_04_04_2` — Dice: `0.4000` | IoU: `0.2500` | AJI: `0.2500` | Binary_PQ: `0.2009`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #5: Slide_04_04_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_2_panel.png)

6. `Slide_01_01_5` — Dice: `0.3614` | IoU: `0.2206` | AJI: `0.2206` | Binary_PQ: `0.2071`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #6: Slide_01_01_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_5_panel.png)

7. `Slide_06_06_3` — Dice: `0.5726` | IoU: `0.4012` | AJI: `0.3476` | Binary_PQ: `0.3013`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #7: Slide_06_06_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_06_06_3_panel.png)

8. `Slide_03_03_5` — Dice: `0.6194` | IoU: `0.4487` | AJI: `0.4179` | Binary_PQ: `0.4369`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #8: Slide_03_03_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_5_panel.png)

9. `Slide_04_04_7` — Dice: `0.6899` | IoU: `0.5266` | AJI: `0.5154` | Binary_PQ: `0.4459`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #9: Slide_04_04_7](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_7_panel.png)

10. `Slide_01_01_1` — Dice: `0.7340` | IoU: `0.5798` | AJI: `0.5436` | Binary_PQ: `0.4706`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #10: Slide_01_01_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_1_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9334` | IoU: `0.8751` | AJI: `0.8751` | Binary_PQ: `0.8737` | Class_PQ: `0.8737`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #1: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5` — Official Dice: `0.9407` | IoU: `0.8881` | AJI: `0.8879` | Binary_PQ: `0.8553` | Class_PQ: `0.8537`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5_monusac_panel.png)

3. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9167` | IoU: `0.8461` | AJI: `0.8461` | Binary_PQ: `0.8440` | Class_PQ: `0.8440`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #3: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

4. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8870` | IoU: `0.7970` | AJI: `0.7693` | Binary_PQ: `0.7581` | Class_PQ: `0.8258`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #4: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

5. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9050` | IoU: `0.8264` | AJI: `0.8207` | Binary_PQ: `0.8182` | Class_PQ: `0.8182`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #5: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

6. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9091` | IoU: `0.8333` | AJI: `0.8296` | Binary_PQ: `0.8157` | Class_PQ: `0.8157`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #6: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

7. `TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002` — Official Dice: `0.8932` | IoU: `0.8070` | AJI: `0.8013` | Binary_PQ: `0.7956` | Class_PQ: `0.8143`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #7: TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png)

8. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9034` | IoU: `0.8239` | AJI: `0.8239` | Binary_PQ: `0.8142` | Class_PQ: `0.8142`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #8: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

9. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8862` | IoU: `0.7957` | AJI: `0.7957` | Binary_PQ: `0.8018` | Class_PQ: `0.8018`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #9: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

10. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5` — Official Dice: `0.8922` | IoU: `0.8054` | AJI: `0.8054` | Binary_PQ: `0.8035` | Class_PQ: `0.8008`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Best 10 #10: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png)

**Worst 10**

1. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2` — Official Dice: `0.8611` | IoU: `0.7561` | AJI: `0.7561` | Binary_PQ: `0.5557` | Class_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #1: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png)

2. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8808` | IoU: `0.7870` | AJI: `0.7865` | Binary_PQ: `0.6856` | Class_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #2: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.8589` | IoU: `0.7527` | AJI: `0.1315` | Binary_PQ: `0.1281` | Class_PQ: `0.0491`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #3: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

4. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.7925` | IoU: `0.6562` | AJI: `0.6562` | Binary_PQ: `0.4658` | Class_PQ: `0.1332`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #4: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

5. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8452` | IoU: `0.7319` | AJI: `0.7310` | Binary_PQ: `0.6743` | Class_PQ: `0.1518`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #5: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

6. `TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003` — Official Dice: `0.7185` | IoU: `0.5607` | AJI: `0.3918` | Binary_PQ: `0.4371` | Class_PQ: `0.2063`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #6: TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png)

7. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.7374` | IoU: `0.5840` | AJI: `0.5066` | Binary_PQ: `0.6427` | Class_PQ: `0.2167`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #7: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

8. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8592` | IoU: `0.7531` | AJI: `0.6705` | Binary_PQ: `0.6563` | Class_PQ: `0.2189`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #8: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

9. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3` — Official Dice: `0.6811` | IoU: `0.5164` | AJI: `0.4272` | Binary_PQ: `0.3994` | Class_PQ: `0.2247`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #9: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png)

10. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.5720` | IoU: `0.4005` | AJI: `0.3697` | Binary_PQ: `0.3295` | Class_PQ: `0.2393`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #10: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

---

### 5. `mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive`
Summary PQ — GLaS: `0.6031` · MoNuSeg: `0.6277` · TNBC: `0.5489` · MoNuSAC Official Binary_PQ: `0.6991` · MoNuSAC Official Class_PQ: `0.6271`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_35` — Dice: `0.9758` | IoU: `0.9528` | AJI: `0.9528` | Binary_PQ: `0.9222`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #1: testA_35](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png)

2. `testA_51` — Dice: `0.9587` | IoU: `0.9207` | AJI: `0.9207` | Binary_PQ: `0.9212`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #2: testA_51](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_51_panel.png)

3. `testA_53` — Dice: `0.9623` | IoU: `0.9274` | AJI: `0.9274` | Binary_PQ: `0.9170`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #3: testA_53](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_53_panel.png)

4. `testA_4` — Dice: `0.9649` | IoU: `0.9321` | AJI: `0.9321` | Binary_PQ: `0.8974`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #4: testA_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_4_panel.png)

5. `testA_58` — Dice: `0.9632` | IoU: `0.9290` | AJI: `0.8959` | Binary_PQ: `0.8811`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #5: testA_58](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_58_panel.png)

6. `testA_31` — Dice: `0.9742` | IoU: `0.9497` | AJI: `0.9497` | Binary_PQ: `0.8629`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #6: testA_31](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_31_panel.png)

7. `testA_43` — Dice: `0.9688` | IoU: `0.9395` | AJI: `0.8257` | Binary_PQ: `0.8456`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #7: testA_43](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_43_panel.png)

8. `testB_11` — Dice: `0.9769` | IoU: `0.9549` | AJI: `0.9549` | Binary_PQ: `0.8403`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #8: testB_11](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_11_panel.png)

9. `testA_29` — Dice: `0.9608` | IoU: `0.9245` | AJI: `0.9245` | Binary_PQ: `0.8384`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #9: testA_29](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_29_panel.png)

10. `testA_16` — Dice: `0.9695` | IoU: `0.9407` | AJI: `0.9332` | Binary_PQ: `0.8189`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #10: testA_16](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_16_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7271` | IoU: `0.5712` | AJI: `0.0727` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png)

2. `testB_14` — Dice: `0.4907` | IoU: `0.3251` | AJI: `0.1919` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #2: testB_14](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png)

3. `testB_16` — Dice: `0.7600` | IoU: `0.6129` | AJI: `0.1116` | Binary_PQ: `0.0877`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #3: testB_16](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png)

4. `testB_12` — Dice: `0.8842` | IoU: `0.7925` | AJI: `0.1674` | Binary_PQ: `0.1147`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #4: testB_12](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_12_panel.png)

5. `testB_15` — Dice: `0.8340` | IoU: `0.7152` | AJI: `0.2088` | Binary_PQ: `0.1904`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #5: testB_15](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_15_panel.png)

6. `testA_38` — Dice: `0.8365` | IoU: `0.7190` | AJI: `0.7190` | Binary_PQ: `0.2130`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #6: testA_38](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_38_panel.png)

7. `testA_42` — Dice: `0.8354` | IoU: `0.7174` | AJI: `0.4640` | Binary_PQ: `0.2179`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #7: testA_42](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_42_panel.png)

8. `testA_14` — Dice: `0.8338` | IoU: `0.7149` | AJI: `0.5113` | Binary_PQ: `0.2200`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #8: testA_14](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_14_panel.png)

9. `testB_1` — Dice: `0.6476` | IoU: `0.4789` | AJI: `0.4779` | Binary_PQ: `0.2245`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #9: testB_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_1_panel.png)

10. `testA_15` — Dice: `0.5980` | IoU: `0.4265` | AJI: `0.3424` | Binary_PQ: `0.2528`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #10: testA_15](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_15_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8733` | IoU: `0.7750` | AJI: `0.7154` | Binary_PQ: `0.6906`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8472` | IoU: `0.7349` | AJI: `0.6733` | Binary_PQ: `0.6817`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #2: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

3. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8464` | IoU: `0.7337` | AJI: `0.6967` | Binary_PQ: `0.6769`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #3: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8450` | IoU: `0.7315` | AJI: `0.6926` | Binary_PQ: `0.6744`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8446` | IoU: `0.7310` | AJI: `0.6765` | Binary_PQ: `0.6499`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #5: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8260` | IoU: `0.7036` | AJI: `0.6820` | Binary_PQ: `0.6481`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8339` | IoU: `0.7151` | AJI: `0.6747` | Binary_PQ: `0.6448`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #7: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

**Worst 7**

1. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8013` | IoU: `0.6684` | AJI: `0.5860` | Binary_PQ: `0.5415`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #1: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

2. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7816` | IoU: `0.6415` | AJI: `0.5948` | Binary_PQ: `0.5534`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #2: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8048` | IoU: `0.6734` | AJI: `0.5907` | Binary_PQ: `0.5750`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8040` | IoU: `0.6722` | AJI: `0.6162` | Binary_PQ: `0.5900`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8045` | IoU: `0.6729` | AJI: `0.6346` | Binary_PQ: `0.6098`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8572` | IoU: `0.7500` | AJI: `0.6611` | Binary_PQ: `0.6139`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8214` | IoU: `0.6970` | AJI: `0.6450` | Binary_PQ: `0.6370`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8724` | IoU: `0.7736` | AJI: `0.7712` | Binary_PQ: `0.7459`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_11_11_1` — Dice: `0.8776` | IoU: `0.7818` | AJI: `0.7452` | Binary_PQ: `0.7383`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #2: Slide_11_11_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png)

3. `Slide_08_08_1` — Dice: `0.8441` | IoU: `0.7303` | AJI: `0.7291` | Binary_PQ: `0.7246`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #3: Slide_08_08_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png)

4. `Slide_04_04_1` — Dice: `0.8735` | IoU: `0.7754` | AJI: `0.7111` | Binary_PQ: `0.7221`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #4: Slide_04_04_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png)

5. `Slide_01_01_4` — Dice: `0.8689` | IoU: `0.7682` | AJI: `0.7467` | Binary_PQ: `0.7172`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #5: Slide_01_01_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png)

6. `Slide_02_02_3` — Dice: `0.8334` | IoU: `0.7144` | AJI: `0.7063` | Binary_PQ: `0.7055`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #6: Slide_02_02_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png)

7. `Slide_03_03_1` — Dice: `0.8560` | IoU: `0.7483` | AJI: `0.7299` | Binary_PQ: `0.6964`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #7: Slide_03_03_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png)

8. `Slide_01_01_2` — Dice: `0.8783` | IoU: `0.7830` | AJI: `0.6688` | Binary_PQ: `0.6869`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #8: Slide_01_01_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png)

9. `Slide_07_07_2` — Dice: `0.8317` | IoU: `0.7119` | AJI: `0.7040` | Binary_PQ: `0.6765`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #9: Slide_07_07_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_07_07_2_panel.png)

10. `Slide_03_03_3` — Dice: `0.7632` | IoU: `0.6171` | AJI: `0.6171` | Binary_PQ: `0.6722`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #10: Slide_03_03_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_3_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.0722` | IoU: `0.0375` | AJI: `0.0375` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_04_04_2` — Dice: `0.4563` | IoU: `0.2956` | AJI: `0.2956` | Binary_PQ: `0.1196`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #2: Slide_04_04_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png)

3. `Slide_10_10_4` — Dice: `0.1812` | IoU: `0.0996` | AJI: `0.0766` | Binary_PQ: `0.1243`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #3: Slide_10_10_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png)

4. `Slide_01_01_5` — Dice: `0.3615` | IoU: `0.2207` | AJI: `0.2207` | Binary_PQ: `0.2376`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #4: Slide_01_01_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png)

5. `Slide_04_04_5` — Dice: `0.4566` | IoU: `0.2959` | AJI: `0.2959` | Binary_PQ: `0.2638`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #5: Slide_04_04_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png)

6. `Slide_04_04_3` — Dice: `0.4942` | IoU: `0.3282` | AJI: `0.3282` | Binary_PQ: `0.3309`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #6: Slide_04_04_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png)

7. `Slide_04_04_7` — Dice: `0.5041` | IoU: `0.3370` | AJI: `0.3338` | Binary_PQ: `0.3769`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #7: Slide_04_04_7](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png)

8. `Slide_01_01_6` — Dice: `0.5494` | IoU: `0.3788` | AJI: `0.3788` | Binary_PQ: `0.3790`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #8: Slide_01_01_6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png)

9. `Slide_10_10_2` — Dice: `0.7386` | IoU: `0.5856` | AJI: `0.4922` | Binary_PQ: `0.3944`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #9: Slide_10_10_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png)

10. `Slide_06_06_3` — Dice: `0.5914` | IoU: `0.4198` | AJI: `0.3874` | Binary_PQ: `0.3999`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #10: Slide_06_06_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9388` | IoU: `0.8847` | AJI: `0.8793` | Binary_PQ: `0.8792` | Class_PQ: `0.8792`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #1: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9326` | IoU: `0.8737` | AJI: `0.8737` | Binary_PQ: `0.8719` | Class_PQ: `0.8719`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9255` | IoU: `0.8614` | AJI: `0.8614` | Binary_PQ: `0.8690` | Class_PQ: `0.8690`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #3: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

4. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4` — Official Dice: `0.9216` | IoU: `0.8547` | AJI: `0.8547` | Binary_PQ: `0.8440` | Class_PQ: `0.8440`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #4: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png)

5. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9149` | IoU: `0.8432` | AJI: `0.8432` | Binary_PQ: `0.8397` | Class_PQ: `0.8397`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #5: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

6. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.9141` | IoU: `0.8417` | AJI: `0.8417` | Binary_PQ: `0.8392` | Class_PQ: `0.8392`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #6: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

7. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1` — Official Dice: `0.9106` | IoU: `0.8358` | AJI: `0.8358` | Binary_PQ: `0.8357` | Class_PQ: `0.8357`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #7: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1_monusac_panel.png)

8. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9150` | IoU: `0.8434` | AJI: `0.8396` | Binary_PQ: `0.8293` | Class_PQ: `0.8293`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #8: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

9. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9048` | IoU: `0.8262` | AJI: `0.8247` | Binary_PQ: `0.8223` | Class_PQ: `0.8223`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #9: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8848` | IoU: `0.7933` | AJI: `0.7664` | Binary_PQ: `0.7447` | Class_PQ: `0.8153`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #10: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

**Worst 10**

1. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.3662` | IoU: `0.2241` | AJI: `0.2122` | Binary_PQ: `0.2266` | Class_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #1: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

2. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8585` | IoU: `0.7521` | AJI: `0.7518` | Binary_PQ: `0.6510` | Class_PQ: `0.0000`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #2: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.4210` | IoU: `0.2666` | AJI: `0.2386` | Binary_PQ: `0.1526` | Class_PQ: `0.0581`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #3: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

4. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.2810` | IoU: `0.1635` | AJI: `0.1494` | Binary_PQ: `0.2406` | Class_PQ: `0.1153`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #4: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

5. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.8484` | IoU: `0.7368` | AJI: `0.7274` | Binary_PQ: `0.7009` | Class_PQ: `0.1709`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #5: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

6. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6` — Official Dice: `0.8259` | IoU: `0.7034` | AJI: `0.6091` | Binary_PQ: `0.6472` | Class_PQ: `0.1840`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #6: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png)

7. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004` — Official Dice: `0.8404` | IoU: `0.7248` | AJI: `0.7012` | Binary_PQ: `0.6257` | Class_PQ: `0.2489`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #7: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004_monusac_panel.png)

8. `TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5` — Official Dice: `0.9253` | IoU: `0.8609` | AJI: `0.8609` | Binary_PQ: `0.8628` | Class_PQ: `0.2562`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #8: TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png)

9. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8439` | IoU: `0.7299` | AJI: `0.7288` | Binary_PQ: `0.7012` | Class_PQ: `0.2612`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #9: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

10. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_2` — Official Dice: `0.9033` | IoU: `0.8237` | AJI: `0.7899` | Binary_PQ: `0.7715` | Class_PQ: `0.2649`

![mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #10: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_2_monusac_panel.png)

---

### 6. `mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr`
Summary PQ — GLaS: `0.5957` · MoNuSeg: `0.6379` · TNBC: `0.5247` · MoNuSAC Official Binary_PQ: `0.7046` · MoNuSAC Official Class_PQ: `0.6371`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_35` — Dice: `0.9774` | IoU: `0.9558` | AJI: `0.9558` | Binary_PQ: `0.9506`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #1: testA_35](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_35_panel.png)

2. `testA_31` — Dice: `0.9663` | IoU: `0.9349` | AJI: `0.9349` | Binary_PQ: `0.9322`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #2: testA_31](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_31_panel.png)

3. `testA_46` — Dice: `0.9634` | IoU: `0.9293` | AJI: `0.9293` | Binary_PQ: `0.9145`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #3: testA_46](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_46_panel.png)

4. `testB_5` — Dice: `0.9635` | IoU: `0.9295` | AJI: `0.9295` | Binary_PQ: `0.8922`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #4: testB_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_5_panel.png)

5. `testA_58` — Dice: `0.9658` | IoU: `0.9339` | AJI: `0.8999` | Binary_PQ: `0.8909`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #5: testA_58](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_58_panel.png)

6. `testA_53` — Dice: `0.9508` | IoU: `0.9061` | AJI: `0.9061` | Binary_PQ: `0.8883`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #6: testA_53](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_53_panel.png)

7. `testA_4` — Dice: `0.9598` | IoU: `0.9226` | AJI: `0.9226` | Binary_PQ: `0.8757`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #7: testA_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_4_panel.png)

8. `testA_52` — Dice: `0.9664` | IoU: `0.9350` | AJI: `0.8501` | Binary_PQ: `0.8656`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #8: testA_52](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_52_panel.png)

9. `testA_12` — Dice: `0.9582` | IoU: `0.9197` | AJI: `0.9197` | Binary_PQ: `0.8598`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #9: testA_12](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_12_panel.png)

10. `testA_20` — Dice: `0.9657` | IoU: `0.9338` | AJI: `0.9338` | Binary_PQ: `0.8510`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Best 10 #10: testA_20](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_20_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7706` | IoU: `0.6269` | AJI: `0.0857` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7537` | IoU: `0.6048` | AJI: `0.1168` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.5074` | IoU: `0.3400` | AJI: `0.1972` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #3: testB_14](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_14_panel.png)

4. `testB_12` — Dice: `0.8606` | IoU: `0.7553` | AJI: `0.1615` | Binary_PQ: `0.1458`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #4: testB_12](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_12_panel.png)

5. `testB_1` — Dice: `0.6470` | IoU: `0.4782` | AJI: `0.4705` | Binary_PQ: `0.2029`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #5: testB_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_1_panel.png)

6. `testA_51` — Dice: `0.8554` | IoU: `0.7474` | AJI: `0.4953` | Binary_PQ: `0.2201`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #6: testA_51](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_51_panel.png)

7. `testA_1` — Dice: `0.7289` | IoU: `0.5734` | AJI: `0.2431` | Binary_PQ: `0.2329`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #7: testA_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_1_panel.png)

8. `testA_22` — Dice: `0.8958` | IoU: `0.8113` | AJI: `0.3170` | Binary_PQ: `0.2443`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #8: testA_22](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_22_panel.png)

9. `testA_24` — Dice: `0.8036` | IoU: `0.6717` | AJI: `0.3034` | Binary_PQ: `0.2771`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #9: testA_24](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_24_panel.png)

10. `testB_6` — Dice: `0.8566` | IoU: `0.7491` | AJI: `0.4579` | Binary_PQ: `0.2804`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr glas Worst 10 #10: testB_6](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_6_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8765` | IoU: `0.7802` | AJI: `0.7217` | Binary_PQ: `0.7049`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8596` | IoU: `0.7538` | AJI: `0.6818` | Binary_PQ: `0.6877`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #2: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

3. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8465` | IoU: `0.7338` | AJI: `0.6954` | Binary_PQ: `0.6804`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #3: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8444` | IoU: `0.7308` | AJI: `0.6846` | Binary_PQ: `0.6763`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8407` | IoU: `0.7252` | AJI: `0.6845` | Binary_PQ: `0.6583`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8201` | IoU: `0.6951` | AJI: `0.6551` | Binary_PQ: `0.6451`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8289` | IoU: `0.7078` | AJI: `0.6521` | Binary_PQ: `0.6443`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Best 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7890` | IoU: `0.6515` | AJI: `0.6063` | Binary_PQ: `0.5710`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8032` | IoU: `0.6711` | AJI: `0.5865` | Binary_PQ: `0.5802`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #2: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

3. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8168` | IoU: `0.6904` | AJI: `0.5877` | Binary_PQ: `0.5804`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #3: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8109` | IoU: `0.6819` | AJI: `0.6239` | Binary_PQ: `0.6006`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8118` | IoU: `0.6832` | AJI: `0.6450` | Binary_PQ: `0.6264`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8629` | IoU: `0.7589` | AJI: `0.6585` | Binary_PQ: `0.6331`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8441` | IoU: `0.7302` | AJI: `0.6676` | Binary_PQ: `0.6426`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monuseg Worst 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_11_11_1` — Dice: `0.8732` | IoU: `0.7749` | AJI: `0.7311` | Binary_PQ: `0.7263`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #1: Slide_11_11_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_11_11_1_panel.png)

2. `Slide_03_03_1` — Dice: `0.8080` | IoU: `0.6779` | AJI: `0.6779` | Binary_PQ: `0.7185`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #2: Slide_03_03_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_1_panel.png)

3. `Slide_09_09_1` — Dice: `0.8649` | IoU: `0.7619` | AJI: `0.7560` | Binary_PQ: `0.7161`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #3: Slide_09_09_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_1_panel.png)

4. `Slide_04_04_1` — Dice: `0.8749` | IoU: `0.7776` | AJI: `0.7085` | Binary_PQ: `0.6860`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #4: Slide_04_04_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_1_panel.png)

5. `Slide_07_07_1` — Dice: `0.8307` | IoU: `0.7105` | AJI: `0.7002` | Binary_PQ: `0.6764`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #5: Slide_07_07_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_07_07_1_panel.png)

6. `Slide_08_08_1` — Dice: `0.8296` | IoU: `0.7088` | AJI: `0.6952` | Binary_PQ: `0.6719`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #6: Slide_08_08_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_08_08_1_panel.png)

7. `Slide_01_01_2` — Dice: `0.8694` | IoU: `0.7690` | AJI: `0.6362` | Binary_PQ: `0.6699`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #7: Slide_01_01_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_2_panel.png)

8. `Slide_01_01_4` — Dice: `0.8201` | IoU: `0.6951` | AJI: `0.6872` | Binary_PQ: `0.6630`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #8: Slide_01_01_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_4_panel.png)

9. `Slide_02_02_3` — Dice: `0.8352` | IoU: `0.7170` | AJI: `0.6744` | Binary_PQ: `0.6531`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #9: Slide_02_02_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_02_02_3_panel.png)

10. `Slide_05_05_3` — Dice: `0.8430` | IoU: `0.7286` | AJI: `0.7086` | Binary_PQ: `0.6479`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Best 10 #10: Slide_05_05_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_05_05_3_panel.png)

**Worst 10**

1. `Slide_10_10_4` — Dice: `0.0000` | IoU: `0.0000` | AJI: `0.0000` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #1: Slide_10_10_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_10_10_4_panel.png)

2. `Slide_09_09_6` — Dice: `0.2124` | IoU: `0.1188` | AJI: `0.0676` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #2: Slide_09_09_6](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_6_panel.png)

3. `Slide_04_04_5` — Dice: `0.1025` | IoU: `0.0540` | AJI: `0.0540` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #3: Slide_04_04_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_5_panel.png)

4. `Slide_04_04_3` — Dice: `0.0991` | IoU: `0.0522` | AJI: `0.0522` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #4: Slide_04_04_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_3_panel.png)

5. `Slide_04_04_2` — Dice: `0.2865` | IoU: `0.1672` | AJI: `0.1672` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #5: Slide_04_04_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_2_panel.png)

6. `Slide_01_01_5` — Dice: `0.4640` | IoU: `0.3021` | AJI: `0.3021` | Binary_PQ: `0.2741`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #6: Slide_01_01_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_5_panel.png)

7. `Slide_06_06_3` — Dice: `0.6294` | IoU: `0.4593` | AJI: `0.4015` | Binary_PQ: `0.3636`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #7: Slide_06_06_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_06_06_3_panel.png)

8. `Slide_04_04_7` — Dice: `0.6965` | IoU: `0.5343` | AJI: `0.5273` | Binary_PQ: `0.4567`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #8: Slide_04_04_7](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_7_panel.png)

9. `Slide_03_03_5` — Dice: `0.6627` | IoU: `0.4956` | AJI: `0.4838` | Binary_PQ: `0.4657`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #9: Slide_03_03_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_5_panel.png)

10. `Slide_01_01_6` — Dice: `0.7765` | IoU: `0.6346` | AJI: `0.6346` | Binary_PQ: `0.4751`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr tnbc Worst 10 #10: Slide_01_01_6](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_6_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9453` | IoU: `0.8963` | AJI: `0.8893` | Binary_PQ: `0.8896` | Class_PQ: `0.8896`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #1: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9149` | IoU: `0.8432` | AJI: `0.8432` | Binary_PQ: `0.8404` | Class_PQ: `0.8404`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9035` | IoU: `0.8239` | AJI: `0.8239` | Binary_PQ: `0.8270` | Class_PQ: `0.8270`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #3: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

4. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1` — Official Dice: `0.9029` | IoU: `0.8230` | AJI: `0.8230` | Binary_PQ: `0.8251` | Class_PQ: `0.8251`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #4: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1_monusac_panel.png)

5. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9107` | IoU: `0.8360` | AJI: `0.8320` | Binary_PQ: `0.8192` | Class_PQ: `0.8192`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #5: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

6. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.8988` | IoU: `0.8162` | AJI: `0.8162` | Binary_PQ: `0.8131` | Class_PQ: `0.8131`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #6: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

7. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.8983` | IoU: `0.8154` | AJI: `0.8111` | Binary_PQ: `0.8114` | Class_PQ: `0.8114`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #7: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

8. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5` — Official Dice: `0.9233` | IoU: `0.8575` | AJI: `0.8573` | Binary_PQ: `0.7793` | Class_PQ: `0.8105`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #8: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5_monusac_panel.png)

9. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.8975` | IoU: `0.8141` | AJI: `0.8129` | Binary_PQ: `0.7989` | Class_PQ: `0.7989`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #9: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8818` | IoU: `0.7887` | AJI: `0.7511` | Binary_PQ: `0.7441` | Class_PQ: `0.7974`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Best 10 #10: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

**Worst 10**

1. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.4439` | IoU: `0.2853` | AJI: `0.2749` | Binary_PQ: `0.2614` | Class_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #1: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

2. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.6107` | IoU: `0.4395` | AJI: `0.3456` | Binary_PQ: `0.1971` | Class_PQ: `0.0759`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #2: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

3. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.3423` | IoU: `0.2065` | AJI: `0.1897` | Binary_PQ: `0.2746` | Class_PQ: `0.1553`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #3: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

4. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.8394` | IoU: `0.7233` | AJI: `0.7123` | Binary_PQ: `0.6928` | Class_PQ: `0.1684`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #4: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

5. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001` — Official Dice: `0.8095` | IoU: `0.6799` | AJI: `0.5014` | Binary_PQ: `0.5014` | Class_PQ: `0.1719`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #5: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001_monusac_panel.png)

6. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8040` | IoU: `0.6722` | AJI: `0.6707` | Binary_PQ: `0.6399` | Class_PQ: `0.2150`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #6: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

7. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8641` | IoU: `0.7607` | AJI: `0.6647` | Binary_PQ: `0.6472` | Class_PQ: `0.2166`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #7: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

8. `TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003` — Official Dice: `0.7379` | IoU: `0.5847` | AJI: `0.3788` | Binary_PQ: `0.4884` | Class_PQ: `0.2423`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #8: TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png)

9. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3` — Official Dice: `0.8641` | IoU: `0.7607` | AJI: `0.6377` | Binary_PQ: `0.4414` | Class_PQ: `0.2428`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #9: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png)

10. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002` — Official Dice: `0.6645` | IoU: `0.4975` | AJI: `0.4794` | Binary_PQ: `0.6529` | Class_PQ: `0.2445`

![mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr monusac Worst 10 #10: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002_monusac_panel.png)

---

### 7. `mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr`
Summary PQ — GLaS: `0.6205` · MoNuSeg: `0.6192` · TNBC: `0.5217` · MoNuSAC Official Binary_PQ: `0.6965` · MoNuSAC Official Class_PQ: `0.6331`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_35` — Dice: `0.9789` | IoU: `0.9587` | AJI: `0.9587` | Binary_PQ: `0.9518`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #1: testA_35](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png)

2. `testA_31` — Dice: `0.9691` | IoU: `0.9401` | AJI: `0.9401` | Binary_PQ: `0.9376`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #2: testA_31](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_31_panel.png)

3. `testA_20` — Dice: `0.9640` | IoU: `0.9305` | AJI: `0.9305` | Binary_PQ: `0.9315`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #3: testA_20](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_20_panel.png)

4. `testA_52` — Dice: `0.9693` | IoU: `0.9405` | AJI: `0.9405` | Binary_PQ: `0.9222`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #4: testA_52](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_52_panel.png)

5. `testA_46` — Dice: `0.9664` | IoU: `0.9350` | AJI: `0.9350` | Binary_PQ: `0.9016`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #5: testA_46](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_46_panel.png)

6. `testA_29` — Dice: `0.9646` | IoU: `0.9316` | AJI: `0.9316` | Binary_PQ: `0.8920`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #6: testA_29](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_29_panel.png)

7. `testA_58` — Dice: `0.9675` | IoU: `0.9370` | AJI: `0.9026` | Binary_PQ: `0.8908`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #7: testA_58](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png)

8. `testA_50` — Dice: `0.9583` | IoU: `0.9200` | AJI: `0.9189` | Binary_PQ: `0.8790`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #8: testA_50](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_50_panel.png)

9. `testA_53` — Dice: `0.9480` | IoU: `0.9011` | AJI: `0.9011` | Binary_PQ: `0.8744`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #9: testA_53](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_53_panel.png)

10. `testA_47` — Dice: `0.9659` | IoU: `0.9340` | AJI: `0.9340` | Binary_PQ: `0.8711`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #10: testA_47](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_47_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7535` | IoU: `0.6045` | AJI: `0.0836` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7313` | IoU: `0.5764` | AJI: `0.1085` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.5454` | IoU: `0.3750` | AJI: `0.2097` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #3: testB_14](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png)

4. `testA_1` — Dice: `0.8811` | IoU: `0.7875` | AJI: `0.1047` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #4: testA_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png)

5. `testB_1` — Dice: `0.6887` | IoU: `0.5252` | AJI: `0.5244` | Binary_PQ: `0.1971`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #5: testB_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png)

6. `testA_15` — Dice: `0.5502` | IoU: `0.3795` | AJI: `0.2843` | Binary_PQ: `0.2590`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #6: testA_15](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_15_panel.png)

7. `testA_24` — Dice: `0.8204` | IoU: `0.6955` | AJI: `0.3166` | Binary_PQ: `0.2603`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #7: testA_24](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_24_panel.png)

8. `testA_22` — Dice: `0.8704` | IoU: `0.7706` | AJI: `0.1667` | Binary_PQ: `0.2865`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #8: testA_22](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_22_panel.png)

9. `testB_2` — Dice: `0.8903` | IoU: `0.8023` | AJI: `0.1868` | Binary_PQ: `0.2892`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #9: testB_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_2_panel.png)

10. `testA_38` — Dice: `0.8721` | IoU: `0.7732` | AJI: `0.7732` | Binary_PQ: `0.3177`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #10: testA_38](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8440` | IoU: `0.7301` | AJI: `0.6908` | Binary_PQ: `0.6775`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #1: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8411` | IoU: `0.7257` | AJI: `0.6820` | Binary_PQ: `0.6752`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8652` | IoU: `0.7624` | AJI: `0.6921` | Binary_PQ: `0.6751`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #3: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

4. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8465` | IoU: `0.7338` | AJI: `0.6633` | Binary_PQ: `0.6630`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #4: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8323` | IoU: `0.7128` | AJI: `0.6620` | Binary_PQ: `0.6437`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8210` | IoU: `0.6963` | AJI: `0.6719` | Binary_PQ: `0.6381`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8345` | IoU: `0.7160` | AJI: `0.6555` | Binary_PQ: `0.6316`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.7927` | IoU: `0.6566` | AJI: `0.5453` | Binary_PQ: `0.5179`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #1: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

2. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7752` | IoU: `0.6329` | AJI: `0.5777` | Binary_PQ: `0.5529`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #2: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.7988` | IoU: `0.6651` | AJI: `0.5730` | Binary_PQ: `0.5615`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8020` | IoU: `0.6694` | AJI: `0.6036` | Binary_PQ: `0.5848`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8011` | IoU: `0.6682` | AJI: `0.6194` | Binary_PQ: `0.5979`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8574` | IoU: `0.7504` | AJI: `0.6557` | Binary_PQ: `0.6224`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8147` | IoU: `0.6874` | AJI: `0.6278` | Binary_PQ: `0.6267`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8792` | IoU: `0.7844` | AJI: `0.7492` | Binary_PQ: `0.7448`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_11_11_1` — Dice: `0.8701` | IoU: `0.7701` | AJI: `0.7062` | Binary_PQ: `0.7012`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #2: Slide_11_11_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png)

3. `Slide_04_04_1` — Dice: `0.8870` | IoU: `0.7969` | AJI: `0.6750` | Binary_PQ: `0.6974`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #3: Slide_04_04_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png)

4. `Slide_03_03_1` — Dice: `0.8251` | IoU: `0.7023` | AJI: `0.6932` | Binary_PQ: `0.6851`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #4: Slide_03_03_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_1_panel.png)

5. `Slide_01_01_2` — Dice: `0.8821` | IoU: `0.7891` | AJI: `0.6465` | Binary_PQ: `0.6792`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #5: Slide_01_01_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png)

6. `Slide_07_07_2` — Dice: `0.8219` | IoU: `0.6976` | AJI: `0.6960` | Binary_PQ: `0.6726`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #6: Slide_07_07_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_07_07_2_panel.png)

7. `Slide_02_02_2` — Dice: `0.8149` | IoU: `0.6876` | AJI: `0.6652` | Binary_PQ: `0.6619`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #7: Slide_02_02_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_2_panel.png)

8. `Slide_03_03_2` — Dice: `0.8088` | IoU: `0.6790` | AJI: `0.6790` | Binary_PQ: `0.6604`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #8: Slide_03_03_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_2_panel.png)

9. `Slide_01_01_4` — Dice: `0.8103` | IoU: `0.6811` | AJI: `0.6310` | Binary_PQ: `0.6530`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #9: Slide_01_01_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_4_panel.png)

10. `Slide_07_07_1` — Dice: `0.8262` | IoU: `0.7038` | AJI: `0.6762` | Binary_PQ: `0.6504`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #10: Slide_07_07_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_07_07_1_panel.png)

**Worst 10**

1. `Slide_10_10_4` — Dice: `0.0000` | IoU: `0.0000` | AJI: `0.0000` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #1: Slide_10_10_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png)

2. `Slide_09_09_6` — Dice: `0.1489` | IoU: `0.0804` | AJI: `0.0648` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #2: Slide_09_09_6](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png)

3. `Slide_04_04_5` — Dice: `0.0264` | IoU: `0.0134` | AJI: `0.0134` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #3: Slide_04_04_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png)

4. `Slide_04_04_3` — Dice: `0.0390` | IoU: `0.0199` | AJI: `0.0199` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #4: Slide_04_04_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png)

5. `Slide_04_04_2` — Dice: `0.1472` | IoU: `0.0795` | AJI: `0.0795` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #5: Slide_04_04_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_2_panel.png)

6. `Slide_11_11_2` — Dice: `0.4643` | IoU: `0.3023` | AJI: `0.2795` | Binary_PQ: `0.2974`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #6: Slide_11_11_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_2_panel.png)

7. `Slide_04_04_7` — Dice: `0.4537` | IoU: `0.2934` | AJI: `0.2779` | Binary_PQ: `0.3131`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #7: Slide_04_04_7](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_7_panel.png)

8. `Slide_01_01_5` — Dice: `0.4631` | IoU: `0.3013` | AJI: `0.3013` | Binary_PQ: `0.3217`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #8: Slide_01_01_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png)

9. `Slide_06_06_3` — Dice: `0.6867` | IoU: `0.5229` | AJI: `0.4594` | Binary_PQ: `0.3919`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #9: Slide_06_06_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png)

10. `Slide_06_06_2` — Dice: `0.7301` | IoU: `0.5749` | AJI: `0.4986` | Binary_PQ: `0.4457`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #10: Slide_06_06_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_2_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9141` | IoU: `0.8417` | AJI: `0.8412` | Binary_PQ: `0.8389` | Class_PQ: `0.8389`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #1: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9111` | IoU: `0.8366` | AJI: `0.8366` | Binary_PQ: `0.8331` | Class_PQ: `0.8331`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8965` | IoU: `0.8124` | AJI: `0.8124` | Binary_PQ: `0.8201` | Class_PQ: `0.8201`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #3: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

4. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.8940` | IoU: `0.8082` | AJI: `0.8082` | Binary_PQ: `0.8069` | Class_PQ: `0.8069`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #4: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

5. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1` — Official Dice: `0.8948` | IoU: `0.8097` | AJI: `0.8097` | Binary_PQ: `0.8058` | Class_PQ: `0.8058`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #5: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1_monusac_panel.png)

6. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.8973` | IoU: `0.8138` | AJI: `0.8138` | Binary_PQ: `0.8057` | Class_PQ: `0.8057`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #6: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

7. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.8959` | IoU: `0.8115` | AJI: `0.8103` | Binary_PQ: `0.8011` | Class_PQ: `0.8011`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #7: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

8. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.8940` | IoU: `0.8083` | AJI: `0.7998` | Binary_PQ: `0.7984` | Class_PQ: `0.7984`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #8: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

9. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9051` | IoU: `0.8267` | AJI: `0.7983` | Binary_PQ: `0.7961` | Class_PQ: `0.7961`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #9: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

10. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8824` | IoU: `0.7896` | AJI: `0.7453` | Binary_PQ: `0.7428` | Class_PQ: `0.7844`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #10: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

**Worst 10**

1. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.5280` | IoU: `0.3587` | AJI: `0.3207` | Binary_PQ: `0.1749` | Class_PQ: `0.0962`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #1: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

2. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3` — Official Dice: `0.5570` | IoU: `0.3860` | AJI: `0.3860` | Binary_PQ: `0.4847` | Class_PQ: `0.1052`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #2: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png)

3. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.5330` | IoU: `0.3633` | AJI: `0.3223` | Binary_PQ: `0.2440` | Class_PQ: `0.1471`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #3: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

4. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8744` | IoU: `0.7769` | AJI: `0.7431` | Binary_PQ: `0.5994` | Class_PQ: `0.1694`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #4: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

5. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.8645` | IoU: `0.7613` | AJI: `0.7446` | Binary_PQ: `0.7151` | Class_PQ: `0.1769`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #5: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

6. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.8358` | IoU: `0.7179` | AJI: `0.7130` | Binary_PQ: `0.5823` | Class_PQ: `0.1807`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #6: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

7. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8572` | IoU: `0.7501` | AJI: `0.6443` | Binary_PQ: `0.6330` | Class_PQ: `0.2118`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #7: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

8. `TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003` — Official Dice: `0.7324` | IoU: `0.5778` | AJI: `0.5672` | Binary_PQ: `0.4780` | Class_PQ: `0.2347`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #8: TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png)

9. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8457` | IoU: `0.7326` | AJI: `0.7318` | Binary_PQ: `0.6041` | Class_PQ: `0.2391`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #9: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

10. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_001` — Official Dice: `0.8556` | IoU: `0.7476` | AJI: `0.5472` | Binary_PQ: `0.5153` | Class_PQ: `0.2433`

![mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #10: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_001](eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_001_monusac_panel.png)

---

### 8. `mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive`
Summary PQ — GLaS: `0.6060` · MoNuSeg: `0.6244` · TNBC: `0.5531` · MoNuSAC Official Binary_PQ: `0.6982` · MoNuSAC Official Class_PQ: `0.6065`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_31` — Dice: `0.9723` | IoU: `0.9461` | AJI: `0.9461` | Binary_PQ: `0.9435`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #1: testA_31](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_31_panel.png)

2. `testA_35` — Dice: `0.9719` | IoU: `0.9453` | AJI: `0.9453` | Binary_PQ: `0.9394`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #2: testA_35](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_35_panel.png)

3. `testA_2` — Dice: `0.9518` | IoU: `0.9080` | AJI: `0.9080` | Binary_PQ: `0.9061`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #3: testA_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_2_panel.png)

4. `testA_50` — Dice: `0.9547` | IoU: `0.9134` | AJI: `0.9134` | Binary_PQ: `0.9040`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #4: testA_50](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png)

5. `testA_30` — Dice: `0.9569` | IoU: `0.9173` | AJI: `0.9173` | Binary_PQ: `0.9017`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #5: testA_30](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_30_panel.png)

6. `testA_4` — Dice: `0.9662` | IoU: `0.9346` | AJI: `0.9346` | Binary_PQ: `0.8997`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #6: testA_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_4_panel.png)

7. `testA_16` — Dice: `0.9519` | IoU: `0.9082` | AJI: `0.9082` | Binary_PQ: `0.8931`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #7: testA_16](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_16_panel.png)

8. `testB_5` — Dice: `0.9617` | IoU: `0.9262` | AJI: `0.9262` | Binary_PQ: `0.8920`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #8: testB_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_5_panel.png)

9. `testA_44` — Dice: `0.9738` | IoU: `0.9490` | AJI: `0.9490` | Binary_PQ: `0.8900`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #9: testA_44](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_44_panel.png)

10. `testA_52` — Dice: `0.9660` | IoU: `0.9343` | AJI: `0.9343` | Binary_PQ: `0.8859`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #10: testA_52](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_52_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7840` | IoU: `0.6448` | AJI: `0.0824` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7979` | IoU: `0.6637` | AJI: `0.1046` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.6272` | IoU: `0.4569` | AJI: `0.3993` | Binary_PQ: `0.0840`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #3: testB_14](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png)

4. `testB_12` — Dice: `0.9002` | IoU: `0.8185` | AJI: `0.1721` | Binary_PQ: `0.1437`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #4: testB_12](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_12_panel.png)

5. `testB_6` — Dice: `0.7742` | IoU: `0.6316` | AJI: `0.3648` | Binary_PQ: `0.1453`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #5: testB_6](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_6_panel.png)

6. `testA_38` — Dice: `0.8968` | IoU: `0.8129` | AJI: `0.8129` | Binary_PQ: `0.1936`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #6: testA_38](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png)

7. `testB_1` — Dice: `0.6805` | IoU: `0.5157` | AJI: `0.5157` | Binary_PQ: `0.2100`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #7: testB_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_1_panel.png)

8. `testA_15` — Dice: `0.5879` | IoU: `0.4163` | AJI: `0.3507` | Binary_PQ: `0.2557`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #8: testA_15](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_15_panel.png)

9. `testB_15` — Dice: `0.8509` | IoU: `0.7404` | AJI: `0.2800` | Binary_PQ: `0.2738`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #9: testB_15](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_15_panel.png)

10. `testA_1` — Dice: `0.9720` | IoU: `0.9456` | AJI: `0.2076` | Binary_PQ: `0.2959`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #10: testA_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8785` | IoU: `0.7834` | AJI: `0.7112` | Binary_PQ: `0.6962`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8494` | IoU: `0.7382` | AJI: `0.6927` | Binary_PQ: `0.6797`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8432` | IoU: `0.7289` | AJI: `0.6800` | Binary_PQ: `0.6685`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #3: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

4. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8613` | IoU: `0.7564` | AJI: `0.6632` | Binary_PQ: `0.6681`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #4: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

5. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8439` | IoU: `0.7299` | AJI: `0.6664` | Binary_PQ: `0.6527`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #5: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

6. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8458` | IoU: `0.7329` | AJI: `0.6576` | Binary_PQ: `0.6454`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #6: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

7. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8227` | IoU: `0.6988` | AJI: `0.6800` | Binary_PQ: `0.6368`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #7: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7737` | IoU: `0.6309` | AJI: `0.5566` | Binary_PQ: `0.5380`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8075` | IoU: `0.6772` | AJI: `0.5660` | Binary_PQ: `0.5472`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8029` | IoU: `0.6707` | AJI: `0.5651` | Binary_PQ: `0.5677`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8075` | IoU: `0.6772` | AJI: `0.6115` | Binary_PQ: `0.5919`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8053` | IoU: `0.6741` | AJI: `0.6260` | Binary_PQ: `0.6055`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8586` | IoU: `0.7522` | AJI: `0.6379` | Binary_PQ: `0.6113`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8240` | IoU: `0.7006` | AJI: `0.6400` | Binary_PQ: `0.6325`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8836` | IoU: `0.7914` | AJI: `0.7589` | Binary_PQ: `0.7636`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_11_11_1` — Dice: `0.8769` | IoU: `0.7808` | AJI: `0.7115` | Binary_PQ: `0.7294`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #2: Slide_11_11_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png)

3. `Slide_01_01_6` — Dice: `0.8646` | IoU: `0.7614` | AJI: `0.7614` | Binary_PQ: `0.7220`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #3: Slide_01_01_6](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png)

4. `Slide_01_01_4` — Dice: `0.8646` | IoU: `0.7615` | AJI: `0.7153` | Binary_PQ: `0.6854`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #4: Slide_01_01_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png)

5. `Slide_04_04_1` — Dice: `0.8804` | IoU: `0.7864` | AJI: `0.6864` | Binary_PQ: `0.6817`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #5: Slide_04_04_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png)

6. `Slide_03_03_1` — Dice: `0.8288` | IoU: `0.7077` | AJI: `0.6681` | Binary_PQ: `0.6773`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #6: Slide_03_03_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png)

7. `Slide_08_08_1` — Dice: `0.8377` | IoU: `0.7208` | AJI: `0.6533` | Binary_PQ: `0.6722`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #7: Slide_08_08_1](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png)

8. `Slide_03_03_3` — Dice: `0.7658` | IoU: `0.6204` | AJI: `0.6204` | Binary_PQ: `0.6700`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #8: Slide_03_03_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_3_panel.png)

9. `Slide_02_02_2` — Dice: `0.8150` | IoU: `0.6878` | AJI: `0.6605` | Binary_PQ: `0.6645`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #9: Slide_02_02_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_2_panel.png)

10. `Slide_01_01_2` — Dice: `0.8886` | IoU: `0.7995` | AJI: `0.6309` | Binary_PQ: `0.6627`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #10: Slide_01_01_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png)

**Worst 10**

1. `Slide_04_04_3` — Dice: `0.0735` | IoU: `0.0381` | AJI: `0.0381` | Binary_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #1: Slide_04_04_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png)

2. `Slide_04_04_2` — Dice: `0.3491` | IoU: `0.2115` | AJI: `0.1928` | Binary_PQ: `0.1182`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #2: Slide_04_04_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png)

3. `Slide_04_04_5` — Dice: `0.2999` | IoU: `0.1764` | AJI: `0.1764` | Binary_PQ: `0.1693`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #3: Slide_04_04_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png)

4. `Slide_10_10_4` — Dice: `0.5071` | IoU: `0.3396` | AJI: `0.2126` | Binary_PQ: `0.2166`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #4: Slide_10_10_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png)

5. `Slide_09_09_6` — Dice: `0.5936` | IoU: `0.4221` | AJI: `0.4221` | Binary_PQ: `0.2297`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #5: Slide_09_09_6](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png)

6. `Slide_06_06_3` — Dice: `0.5789` | IoU: `0.4073` | AJI: `0.3741` | Binary_PQ: `0.3413`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #6: Slide_06_06_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png)

7. `Slide_01_01_5` — Dice: `0.6230` | IoU: `0.4524` | AJI: `0.4119` | Binary_PQ: `0.3479`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #7: Slide_01_01_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png)

8. `Slide_04_04_7` — Dice: `0.5573` | IoU: `0.3863` | AJI: `0.3742` | Binary_PQ: `0.3604`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #8: Slide_04_04_7](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png)

9. `Slide_06_06_2` — Dice: `0.7383` | IoU: `0.5851` | AJI: `0.5095` | Binary_PQ: `0.4487`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #9: Slide_06_06_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_2_panel.png)

10. `Slide_10_10_2` — Dice: `0.7521` | IoU: `0.6026` | AJI: `0.5498` | Binary_PQ: `0.4920`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #10: Slide_10_10_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9175` | IoU: `0.8476` | AJI: `0.8476` | Binary_PQ: `0.8451` | Class_PQ: `0.8451`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #1: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

2. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9139` | IoU: `0.8414` | AJI: `0.8381` | Binary_PQ: `0.8286` | Class_PQ: `0.8286`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #2: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9087` | IoU: `0.8327` | AJI: `0.8240` | Binary_PQ: `0.8207` | Class_PQ: `0.8207`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9062` | IoU: `0.8286` | AJI: `0.8286` | Binary_PQ: `0.8188` | Class_PQ: `0.8188`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #4: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

5. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5` — Official Dice: `0.9001` | IoU: `0.8183` | AJI: `0.8183` | Binary_PQ: `0.8148` | Class_PQ: `0.8144`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #5: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png)

6. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8983` | IoU: `0.8154` | AJI: `0.8154` | Binary_PQ: `0.8122` | Class_PQ: `0.8122`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #6: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

7. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.9039` | IoU: `0.8247` | AJI: `0.8234` | Binary_PQ: `0.8016` | Class_PQ: `0.8016`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #7: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

8. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001` — Official Dice: `0.8984` | IoU: `0.8155` | AJI: `0.7786` | Binary_PQ: `0.7843` | Class_PQ: `0.7843`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #8: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png)

9. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7` — Official Dice: `0.9011` | IoU: `0.8201` | AJI: `0.7811` | Binary_PQ: `0.7821` | Class_PQ: `0.7821`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #9: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7_monusac_panel.png)

10. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8878` | IoU: `0.7982` | AJI: `0.7419` | Binary_PQ: `0.7412` | Class_PQ: `0.7782`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #10: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

**Worst 10**

1. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4` — Official Dice: `0.8133` | IoU: `0.6853` | AJI: `0.6853` | Binary_PQ: `0.5359` | Class_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #1: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2` — Official Dice: `0.8170` | IoU: `0.6906` | AJI: `0.6906` | Binary_PQ: `0.5202` | Class_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #2: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png)

3. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4` — Official Dice: `0.8888` | IoU: `0.7998` | AJI: `0.7998` | Binary_PQ: `0.7795` | Class_PQ: `0.0000`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #3: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png)

4. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.3727` | IoU: `0.2290` | AJI: `0.2064` | Binary_PQ: `0.0653` | Class_PQ: `0.0364`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #4: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

5. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8877` | IoU: `0.7981` | AJI: `0.7979` | Binary_PQ: `0.6639` | Class_PQ: `0.0987`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #5: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

6. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2` — Official Dice: `0.8814` | IoU: `0.7880` | AJI: `0.5607` | Binary_PQ: `0.4232` | Class_PQ: `0.1093`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #6: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png)

7. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8356` | IoU: `0.7177` | AJI: `0.7174` | Binary_PQ: `0.6394` | Class_PQ: `0.1237`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #7: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

8. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.8349` | IoU: `0.7166` | AJI: `0.7166` | Binary_PQ: `0.5246` | Class_PQ: `0.1808`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #8: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

9. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.8936` | IoU: `0.8077` | AJI: `0.6504` | Binary_PQ: `0.6441` | Class_PQ: `0.1809`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #9: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

10. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.5333` | IoU: `0.3636` | AJI: `0.2920` | Binary_PQ: `0.2648` | Class_PQ: `0.1848`

![mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #10: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

---

### 9. `mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr`
Summary PQ — GLaS: `0.5939` · MoNuSeg: `0.6262` · TNBC: `0.5271` · MoNuSAC Official Binary_PQ: `0.6921` · MoNuSAC Official Class_PQ: `0.6173`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_20` — Dice: `0.9659` | IoU: `0.9340` | AJI: `0.9340` | Binary_PQ: `0.9367`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #1: testA_20](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_20_panel.png)

2. `testA_46` — Dice: `0.9648` | IoU: `0.9319` | AJI: `0.9319` | Binary_PQ: `0.9198`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #2: testA_46](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_46_panel.png)

3. `testA_50` — Dice: `0.9594` | IoU: `0.9220` | AJI: `0.9220` | Binary_PQ: `0.9119`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #3: testA_50](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_50_panel.png)

4. `testB_5` — Dice: `0.9651` | IoU: `0.9325` | AJI: `0.9325` | Binary_PQ: `0.9051`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #4: testB_5](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_5_panel.png)

5. `testA_30` — Dice: `0.9578` | IoU: `0.9191` | AJI: `0.9191` | Binary_PQ: `0.9048`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #5: testA_30](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_30_panel.png)

6. `testA_35` — Dice: `0.9765` | IoU: `0.9540` | AJI: `0.9540` | Binary_PQ: `0.8980`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #6: testA_35](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png)

7. `testA_47` — Dice: `0.9599` | IoU: `0.9229` | AJI: `0.9229` | Binary_PQ: `0.8688`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #7: testA_47](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_47_panel.png)

8. `testA_36` — Dice: `0.9631` | IoU: `0.9289` | AJI: `0.9289` | Binary_PQ: `0.8673`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #8: testA_36](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_36_panel.png)

9. `testA_58` — Dice: `0.9666` | IoU: `0.9354` | AJI: `0.9332` | Binary_PQ: `0.8631`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #9: testA_58](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png)

10. `testA_52` — Dice: `0.9675` | IoU: `0.9371` | AJI: `0.8518` | Binary_PQ: `0.8619`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #10: testA_52](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_52_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7956` | IoU: `0.6605` | AJI: `0.0887` | Binary_PQ: `0.0000`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #1: testB_9](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7598` | IoU: `0.6126` | AJI: `0.1052` | Binary_PQ: `0.0000`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #2: testB_16](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.7059` | IoU: `0.5455` | AJI: `0.4367` | Binary_PQ: `0.0760`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #3: testB_14](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png)

4. `testA_38` — Dice: `0.6519` | IoU: `0.4835` | AJI: `0.4825` | Binary_PQ: `0.1437`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #4: testA_38](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png)

5. `testA_39` — Dice: `0.8313` | IoU: `0.7113` | AJI: `0.4956` | Binary_PQ: `0.1447`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #5: testA_39](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_39_panel.png)

6. `testB_1` — Dice: `0.6574` | IoU: `0.4896` | AJI: `0.3225` | Binary_PQ: `0.1980`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #6: testB_1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png)

7. `testA_14` — Dice: `0.8090` | IoU: `0.6793` | AJI: `0.3620` | Binary_PQ: `0.2124`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #7: testA_14](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_14_panel.png)

8. `testA_1` — Dice: `0.7873` | IoU: `0.6491` | AJI: `0.2440` | Binary_PQ: `0.2719`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #8: testA_1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png)

9. `testA_24` — Dice: `0.8429` | IoU: `0.7284` | AJI: `0.3686` | Binary_PQ: `0.2863`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #9: testA_24](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_24_panel.png)

10. `testA_11` — Dice: `0.8504` | IoU: `0.7397` | AJI: `0.7329` | Binary_PQ: `0.3090`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #10: testA_11](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_11_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8733` | IoU: `0.7750` | AJI: `0.7066` | Binary_PQ: `0.6889`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8477` | IoU: `0.7357` | AJI: `0.6858` | Binary_PQ: `0.6843`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8538` | IoU: `0.7449` | AJI: `0.6692` | Binary_PQ: `0.6713`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #3: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8472` | IoU: `0.7349` | AJI: `0.6822` | Binary_PQ: `0.6704`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8393` | IoU: `0.7230` | AJI: `0.6706` | Binary_PQ: `0.6487`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8246` | IoU: `0.7015` | AJI: `0.6754` | Binary_PQ: `0.6330`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8230` | IoU: `0.6992` | AJI: `0.6370` | Binary_PQ: `0.6319`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7760` | IoU: `0.6340` | AJI: `0.5700` | Binary_PQ: `0.5454`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8082` | IoU: `0.6782` | AJI: `0.5722` | Binary_PQ: `0.5617`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8110` | IoU: `0.6821` | AJI: `0.5922` | Binary_PQ: `0.5753`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8148` | IoU: `0.6875` | AJI: `0.6302` | Binary_PQ: `0.6076`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8067` | IoU: `0.6760` | AJI: `0.6196` | Binary_PQ: `0.6093`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8594` | IoU: `0.7534` | AJI: `0.6474` | Binary_PQ: `0.6160`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8425` | IoU: `0.7279` | AJI: `0.6476` | Binary_PQ: `0.6236`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8721` | IoU: `0.7732` | AJI: `0.7310` | Binary_PQ: `0.7274`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_03_03_2` — Dice: `0.8565` | IoU: `0.7491` | AJI: `0.7488` | Binary_PQ: `0.7011`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #2: Slide_03_03_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_2_panel.png)

3. `Slide_11_11_1` — Dice: `0.8699` | IoU: `0.7698` | AJI: `0.7150` | Binary_PQ: `0.6902`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #3: Slide_11_11_1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png)

4. `Slide_01_01_2` — Dice: `0.8818` | IoU: `0.7885` | AJI: `0.6261` | Binary_PQ: `0.6865`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #4: Slide_01_01_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png)

5. `Slide_04_04_1` — Dice: `0.8782` | IoU: `0.7828` | AJI: `0.7100` | Binary_PQ: `0.6851`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #5: Slide_04_04_1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png)

6. `Slide_02_02_3` — Dice: `0.8471` | IoU: `0.7348` | AJI: `0.6739` | Binary_PQ: `0.6665`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #6: Slide_02_02_3](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_3_panel.png)

7. `Slide_03_03_3` — Dice: `0.7771` | IoU: `0.6355` | AJI: `0.6355` | Binary_PQ: `0.6637`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #7: Slide_03_03_3](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_3_panel.png)

8. `Slide_01_01_4` — Dice: `0.8268` | IoU: `0.7047` | AJI: `0.6438` | Binary_PQ: `0.6626`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #8: Slide_01_01_4](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_4_panel.png)

9. `Slide_08_08_1` — Dice: `0.8252` | IoU: `0.7024` | AJI: `0.6287` | Binary_PQ: `0.6559`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #9: Slide_08_08_1](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_08_08_1_panel.png)

10. `Slide_07_07_2` — Dice: `0.8306` | IoU: `0.7103` | AJI: `0.6678` | Binary_PQ: `0.6555`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #10: Slide_07_07_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_07_07_2_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.1811` | IoU: `0.0996` | AJI: `0.0591` | Binary_PQ: `0.0000`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_04_04_5` — Dice: `0.0492` | IoU: `0.0252` | AJI: `0.0252` | Binary_PQ: `0.0000`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #2: Slide_04_04_5](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png)

3. `Slide_04_04_3` — Dice: `0.0000` | IoU: `0.0000` | AJI: `0.0000` | Binary_PQ: `0.0000`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #3: Slide_04_04_3](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png)

4. `Slide_04_04_2` — Dice: `0.1978` | IoU: `0.1098` | AJI: `0.1098` | Binary_PQ: `0.1512`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #4: Slide_04_04_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_2_panel.png)

5. `Slide_10_10_4` — Dice: `0.4353` | IoU: `0.2782` | AJI: `0.2782` | Binary_PQ: `0.2573`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #5: Slide_10_10_4](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png)

6. `Slide_04_04_7` — Dice: `0.5610` | IoU: `0.3898` | AJI: `0.3432` | Binary_PQ: `0.2709`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #6: Slide_04_04_7](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_7_panel.png)

7. `Slide_06_06_3` — Dice: `0.6265` | IoU: `0.4562` | AJI: `0.3689` | Binary_PQ: `0.3674`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #7: Slide_06_06_3](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png)

8. `Slide_01_01_5` — Dice: `0.6781` | IoU: `0.5129` | AJI: `0.4426` | Binary_PQ: `0.3729`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #8: Slide_01_01_5](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png)

9. `Slide_01_01_6` — Dice: `0.7693` | IoU: `0.6251` | AJI: `0.6251` | Binary_PQ: `0.4564`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #9: Slide_01_01_6](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_6_panel.png)

10. `Slide_06_06_2` — Dice: `0.7334` | IoU: `0.5791` | AJI: `0.4938` | Binary_PQ: `0.4638`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #10: Slide_06_06_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_2_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5` — Official Dice: `0.9142` | IoU: `0.8420` | AJI: `0.8420` | Binary_PQ: `0.8458` | Class_PQ: `0.8642`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #1: TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9163` | IoU: `0.8455` | AJI: `0.8455` | Binary_PQ: `0.8428` | Class_PQ: `0.8428`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9096` | IoU: `0.8342` | AJI: `0.8297` | Binary_PQ: `0.8307` | Class_PQ: `0.8307`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9060` | IoU: `0.8282` | AJI: `0.8282` | Binary_PQ: `0.8302` | Class_PQ: `0.8302`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #4: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

5. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.8988` | IoU: `0.8162` | AJI: `0.8162` | Binary_PQ: `0.8143` | Class_PQ: `0.8143`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #5: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

6. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8955` | IoU: `0.8107` | AJI: `0.8107` | Binary_PQ: `0.8118` | Class_PQ: `0.8118`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #6: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

7. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9026` | IoU: `0.8225` | AJI: `0.8192` | Binary_PQ: `0.8092` | Class_PQ: `0.8092`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #7: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

8. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8831` | IoU: `0.7906` | AJI: `0.7795` | Binary_PQ: `0.7611` | Class_PQ: `0.8056`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #8: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

9. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.8964` | IoU: `0.8122` | AJI: `0.8108` | Binary_PQ: `0.7946` | Class_PQ: `0.7946`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #9: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.8865` | IoU: `0.7962` | AJI: `0.7962` | Binary_PQ: `0.7936` | Class_PQ: `0.7936`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #10: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

**Worst 10**

1. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8191` | IoU: `0.6936` | AJI: `0.6936` | Binary_PQ: `0.6476` | Class_PQ: `0.0000`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #1: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.4743` | IoU: `0.3109` | AJI: `0.2884` | Binary_PQ: `0.1692` | Class_PQ: `0.0694`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #2: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

3. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.3259` | IoU: `0.1947` | AJI: `0.1690` | Binary_PQ: `0.2102` | Class_PQ: `0.0929`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #3: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

4. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.8363` | IoU: `0.7187` | AJI: `0.7068` | Binary_PQ: `0.5291` | Class_PQ: `0.1745`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #4: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

5. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6` — Official Dice: `0.8392` | IoU: `0.7229` | AJI: `0.5524` | Binary_PQ: `0.5948` | Class_PQ: `0.1760`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #5: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png)

6. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001` — Official Dice: `0.8124` | IoU: `0.6841` | AJI: `0.5039` | Binary_PQ: `0.5253` | Class_PQ: `0.1833`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #6: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001_monusac_panel.png)

7. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_004` — Official Dice: `0.8397` | IoU: `0.7237` | AJI: `0.6703` | Binary_PQ: `0.6429` | Class_PQ: `0.2152`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #7: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_004](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_004_monusac_panel.png)

8. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.7325` | IoU: `0.5780` | AJI: `0.5069` | Binary_PQ: `0.6193` | Class_PQ: `0.2176`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #8: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

9. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3` — Official Dice: `0.7584` | IoU: `0.6108` | AJI: `0.6108` | Binary_PQ: `0.5125` | Class_PQ: `0.2200`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #9: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3_monusac_panel.png)

10. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8472` | IoU: `0.7349` | AJI: `0.7340` | Binary_PQ: `0.6377` | Class_PQ: `0.2208`

![mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #10: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

---

### 10. `mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive`
Summary PQ — GLaS: `0.5521` · MoNuSeg: `0.6363` · TNBC: `0.5490` · MoNuSAC Official Binary_PQ: `0.7053` · MoNuSAC Official Class_PQ: `0.6137`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_20` — Dice: `0.9636` | IoU: `0.9297` | AJI: `0.9297` | Binary_PQ: `0.9351`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #1: testA_20](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_20_panel.png)

2. `testA_35` — Dice: `0.9760` | IoU: `0.9532` | AJI: `0.9532` | Binary_PQ: `0.9223`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #2: testA_35](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png)

3. `testA_50` — Dice: `0.9582` | IoU: `0.9197` | AJI: `0.9197` | Binary_PQ: `0.9103`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #3: testA_50](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_50_panel.png)

4. `testA_43` — Dice: `0.9661` | IoU: `0.9344` | AJI: `0.9344` | Binary_PQ: `0.8984`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #4: testA_43](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_43_panel.png)

5. `testB_5` — Dice: `0.9645` | IoU: `0.9314` | AJI: `0.9314` | Binary_PQ: `0.8975`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #5: testB_5](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_5_panel.png)

6. `testA_46` — Dice: `0.9630` | IoU: `0.9286` | AJI: `0.9286` | Binary_PQ: `0.8912`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #6: testA_46](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_46_panel.png)

7. `testA_44` — Dice: `0.9746` | IoU: `0.9504` | AJI: `0.9504` | Binary_PQ: `0.8859`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #7: testA_44](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_44_panel.png)

8. `testA_52` — Dice: `0.9654` | IoU: `0.9330` | AJI: `0.9330` | Binary_PQ: `0.8730`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #8: testA_52](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_52_panel.png)

9. `testA_36` — Dice: `0.9588` | IoU: `0.9209` | AJI: `0.9127` | Binary_PQ: `0.8395`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #9: testA_36](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_36_panel.png)

10. `testA_6` — Dice: `0.9567` | IoU: `0.9171` | AJI: `0.9171` | Binary_PQ: `0.8317`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #10: testA_6](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_6_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7923` | IoU: `0.6561` | AJI: `0.0878` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #1: testB_9](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7331` | IoU: `0.5787` | AJI: `0.1093` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #2: testB_16](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png)

3. `testA_15` — Dice: `0.6087` | IoU: `0.4375` | AJI: `0.2343` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #3: testA_15](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_15_panel.png)

4. `testA_39` — Dice: `0.7338` | IoU: `0.5795` | AJI: `0.4012` | Binary_PQ: `0.0853`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #4: testA_39](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_39_panel.png)

5. `testA_24` — Dice: `0.7721` | IoU: `0.6289` | AJI: `0.2006` | Binary_PQ: `0.0888`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #5: testA_24](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_24_panel.png)

6. `testB_14` — Dice: `0.7835` | IoU: `0.6441` | AJI: `0.4443` | Binary_PQ: `0.1147`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #6: testB_14](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png)

7. `testA_14` — Dice: `0.7461` | IoU: `0.5951` | AJI: `0.3953` | Binary_PQ: `0.1208`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #7: testA_14](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_14_panel.png)

8. `testA_17` — Dice: `0.7294` | IoU: `0.5740` | AJI: `0.2256` | Binary_PQ: `0.1242`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #8: testA_17](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_17_panel.png)

9. `testB_12` — Dice: `0.8467` | IoU: `0.7341` | AJI: `0.1778` | Binary_PQ: `0.1332`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #9: testB_12](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_12_panel.png)

10. `testA_1` — Dice: `0.8863` | IoU: `0.7958` | AJI: `0.1434` | Binary_PQ: `0.1505`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #10: testA_1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_1_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8769` | IoU: `0.7808` | AJI: `0.7113` | Binary_PQ: `0.7025`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8535` | IoU: `0.7445` | AJI: `0.7057` | Binary_PQ: `0.6914`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8605` | IoU: `0.7552` | AJI: `0.6771` | Binary_PQ: `0.6834`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #3: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8348` | IoU: `0.7164` | AJI: `0.6736` | Binary_PQ: `0.6738`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8461` | IoU: `0.7333` | AJI: `0.6813` | Binary_PQ: `0.6633`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8329` | IoU: `0.7136` | AJI: `0.6551` | Binary_PQ: `0.6482`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #6: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8492` | IoU: `0.7379` | AJI: `0.6682` | Binary_PQ: `0.6448`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7745` | IoU: `0.6319` | AJI: `0.5789` | Binary_PQ: `0.5554`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8131` | IoU: `0.6851` | AJI: `0.5914` | Binary_PQ: `0.5688`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8084` | IoU: `0.6784` | AJI: `0.5878` | Binary_PQ: `0.5813`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8125` | IoU: `0.6842` | AJI: `0.6218` | Binary_PQ: `0.6111`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8188` | IoU: `0.6932` | AJI: `0.6656` | Binary_PQ: `0.6220`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #5: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

6. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8187` | IoU: `0.6931` | AJI: `0.6445` | Binary_PQ: `0.6266`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #6: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

7. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8652` | IoU: `0.7625` | AJI: `0.6427` | Binary_PQ: `0.6362`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #7: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8715` | IoU: `0.7723` | AJI: `0.7718` | Binary_PQ: `0.7478`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_04_04_1` — Dice: `0.8783` | IoU: `0.7830` | AJI: `0.6915` | Binary_PQ: `0.6977`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #2: Slide_04_04_1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png)

3. `Slide_03_03_1` — Dice: `0.8349` | IoU: `0.7165` | AJI: `0.7032` | Binary_PQ: `0.6936`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #3: Slide_03_03_1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png)

4. `Slide_11_11_1` — Dice: `0.8731` | IoU: `0.7748` | AJI: `0.7140` | Binary_PQ: `0.6899`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #4: Slide_11_11_1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png)

5. `Slide_02_02_3` — Dice: `0.8438` | IoU: `0.7298` | AJI: `0.6949` | Binary_PQ: `0.6863`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #5: Slide_02_02_3](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png)

6. `Slide_01_01_4` — Dice: `0.8394` | IoU: `0.7233` | AJI: `0.6842` | Binary_PQ: `0.6774`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #6: Slide_01_01_4](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png)

7. `Slide_08_08_1` — Dice: `0.8251` | IoU: `0.7023` | AJI: `0.6278` | Binary_PQ: `0.6735`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #7: Slide_08_08_1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png)

8. `Slide_03_03_2` — Dice: `0.8188` | IoU: `0.6932` | AJI: `0.6751` | Binary_PQ: `0.6706`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #8: Slide_03_03_2](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_2_panel.png)

9. `Slide_01_01_2` — Dice: `0.8791` | IoU: `0.7842` | AJI: `0.6088` | Binary_PQ: `0.6616`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #9: Slide_01_01_2](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png)

10. `Slide_03_03_3` — Dice: `0.7124` | IoU: `0.5533` | AJI: `0.5533` | Binary_PQ: `0.6570`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #10: Slide_03_03_3](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_3_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.0737` | IoU: `0.0383` | AJI: `0.0300` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_04_04_3` — Dice: `0.5015` | IoU: `0.3347` | AJI: `0.3347` | Binary_PQ: `0.1347`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #2: Slide_04_04_3](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png)

3. `Slide_04_04_2` — Dice: `0.5907` | IoU: `0.4191` | AJI: `0.4097` | Binary_PQ: `0.1400`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #3: Slide_04_04_2](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png)

4. `Slide_04_04_5` — Dice: `0.3900` | IoU: `0.2423` | AJI: `0.1560` | Binary_PQ: `0.1524`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #4: Slide_04_04_5](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png)

5. `Slide_01_01_5` — Dice: `0.5533` | IoU: `0.3825` | AJI: `0.3825` | Binary_PQ: `0.3557`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #5: Slide_01_01_5](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png)

6. `Slide_10_10_4` — Dice: `0.5210` | IoU: `0.3522` | AJI: `0.2407` | Binary_PQ: `0.3775`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #6: Slide_10_10_4](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png)

7. `Slide_06_06_3` — Dice: `0.6456` | IoU: `0.4767` | AJI: `0.4191` | Binary_PQ: `0.3874`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #7: Slide_06_06_3](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png)

8. `Slide_04_04_7` — Dice: `0.6800` | IoU: `0.5152` | AJI: `0.4829` | Binary_PQ: `0.4332`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #8: Slide_04_04_7](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png)

9. `Slide_03_03_4` — Dice: `0.6011` | IoU: `0.4297` | AJI: `0.4297` | Binary_PQ: `0.4637`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #9: Slide_03_03_4](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_4_panel.png)

10. `Slide_10_10_2` — Dice: `0.7451` | IoU: `0.5938` | AJI: `0.5460` | Binary_PQ: `0.4888`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #10: Slide_10_10_2](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9313` | IoU: `0.8715` | AJI: `0.8715` | Binary_PQ: `0.8698` | Class_PQ: `0.8698`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #1: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9194` | IoU: `0.8508` | AJI: `0.8508` | Binary_PQ: `0.8462` | Class_PQ: `0.8462`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #2: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9124` | IoU: `0.8389` | AJI: `0.8326` | Binary_PQ: `0.8354` | Class_PQ: `0.8354`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001` — Official Dice: `0.8994` | IoU: `0.8172` | AJI: `0.8126` | Binary_PQ: `0.8008` | Class_PQ: `0.8302`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #4: TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001_monusac_panel.png)

5. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4` — Official Dice: `0.9078` | IoU: `0.8312` | AJI: `0.8312` | Binary_PQ: `0.8278` | Class_PQ: `0.8278`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #5: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png)

6. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9158` | IoU: `0.8447` | AJI: `0.8412` | Binary_PQ: `0.8231` | Class_PQ: `0.8231`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #6: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

7. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8892` | IoU: `0.8006` | AJI: `0.7717` | Binary_PQ: `0.7692` | Class_PQ: `0.8230`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #7: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

8. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8927` | IoU: `0.8062` | AJI: `0.8062` | Binary_PQ: `0.8129` | Class_PQ: `0.8129`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #8: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

9. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.9002` | IoU: `0.8186` | AJI: `0.8066` | Binary_PQ: `0.7981` | Class_PQ: `0.7981`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #9: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001` — Official Dice: `0.9034` | IoU: `0.8239` | AJI: `0.7958` | Binary_PQ: `0.7887` | Class_PQ: `0.7887`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #10: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png)

**Worst 10**

1. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4` — Official Dice: `0.9210` | IoU: `0.8536` | AJI: `0.8536` | Binary_PQ: `0.8470` | Class_PQ: `0.0000`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #1: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8822` | IoU: `0.7893` | AJI: `0.7889` | Binary_PQ: `0.6941` | Class_PQ: `0.0000`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #2: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.6098` | IoU: `0.4386` | AJI: `0.2520` | Binary_PQ: `0.0899` | Class_PQ: `0.0477`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #3: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

4. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8433` | IoU: `0.7291` | AJI: `0.7291` | Binary_PQ: `0.6805` | Class_PQ: `0.1234`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #4: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

5. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.8383` | IoU: `0.7216` | AJI: `0.7208` | Binary_PQ: `0.5595` | Class_PQ: `0.1533`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #5: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

6. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.8442` | IoU: `0.7304` | AJI: `0.7157` | Binary_PQ: `0.6935` | Class_PQ: `0.1759`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #6: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

7. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9514` | IoU: `0.9072` | AJI: `0.9009` | Binary_PQ: `0.9006` | Class_PQ: `0.1840`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #7: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

8. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6` — Official Dice: `0.8803` | IoU: `0.7862` | AJI: `0.6524` | Binary_PQ: `0.6430` | Class_PQ: `0.1960`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #8: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png)

9. `TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5` — Official Dice: `0.9214` | IoU: `0.8543` | AJI: `0.8543` | Binary_PQ: `0.8580` | Class_PQ: `0.2090`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #9: TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png)

10. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8677` | IoU: `0.7663` | AJI: `0.6461` | Binary_PQ: `0.6288` | Class_PQ: `0.2097`

![mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #10: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

---

### 11. `mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr`
Summary PQ — GLaS: `0.5729` · MoNuSeg: `0.6214` · TNBC: `0.5492` · MoNuSAC Official Binary_PQ: `0.6924` · MoNuSAC Official Class_PQ: `0.6075`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_20` — Dice: `0.9640` | IoU: `0.9305` | AJI: `0.9305` | Binary_PQ: `0.9326`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #1: testA_20](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_20_panel.png)

2. `testA_31` — Dice: `0.9642` | IoU: `0.9308` | AJI: `0.9308` | Binary_PQ: `0.9274`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #2: testA_31](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_31_panel.png)

3. `testA_46` — Dice: `0.9633` | IoU: `0.9291` | AJI: `0.9291` | Binary_PQ: `0.9170`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #3: testA_46](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_46_panel.png)

4. `testA_35` — Dice: `0.9704` | IoU: `0.9425` | AJI: `0.9425` | Binary_PQ: `0.9132`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #4: testA_35](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png)

5. `testB_11` — Dice: `0.9651` | IoU: `0.9326` | AJI: `0.9326` | Binary_PQ: `0.8950`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #5: testB_11](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_11_panel.png)

6. `testA_58` — Dice: `0.9665` | IoU: `0.9352` | AJI: `0.9007` | Binary_PQ: `0.8861`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #6: testA_58](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png)

7. `testA_44` — Dice: `0.9713` | IoU: `0.9442` | AJI: `0.9442` | Binary_PQ: `0.8839`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #7: testA_44](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_44_panel.png)

8. `testA_53` — Dice: `0.9460` | IoU: `0.8975` | AJI: `0.8975` | Binary_PQ: `0.8790`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #8: testA_53](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_53_panel.png)

9. `testB_17` — Dice: `0.9750` | IoU: `0.9512` | AJI: `0.9512` | Binary_PQ: `0.8498`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #9: testB_17](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_17_panel.png)

10. `testA_36` — Dice: `0.9597` | IoU: `0.9225` | AJI: `0.9119` | Binary_PQ: `0.8412`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Best 10 #10: testA_36](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_36_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.8127` | IoU: `0.6844` | AJI: `0.0887` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.8054` | IoU: `0.6741` | AJI: `0.1329` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png)

3. `testA_1` — Dice: `0.7382` | IoU: `0.5850` | AJI: `0.1456` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #3: testA_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png)

4. `testB_14` — Dice: `0.6532` | IoU: `0.4850` | AJI: `0.3767` | Binary_PQ: `0.0613`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #4: testB_14](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png)

5. `testB_1` — Dice: `0.6162` | IoU: `0.4453` | AJI: `0.4447` | Binary_PQ: `0.1358`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #5: testB_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png)

6. `testA_38` — Dice: `0.7723` | IoU: `0.6291` | AJI: `0.6291` | Binary_PQ: `0.1366`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #6: testA_38](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png)

7. `testA_24` — Dice: `0.7994` | IoU: `0.6658` | AJI: `0.1528` | Binary_PQ: `0.1834`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #7: testA_24](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_24_panel.png)

8. `testA_15` — Dice: `0.6304` | IoU: `0.4603` | AJI: `0.3343` | Binary_PQ: `0.1977`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #8: testA_15](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_15_panel.png)

9. `testB_2` — Dice: `0.8945` | IoU: `0.8092` | AJI: `0.1886` | Binary_PQ: `0.2122`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #9: testB_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_2_panel.png)

10. `testA_13` — Dice: `0.8792` | IoU: `0.7845` | AJI: `0.2465` | Binary_PQ: `0.2195`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr glas Worst 10 #10: testA_13](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_13_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8666` | IoU: `0.7646` | AJI: `0.6839` | Binary_PQ: `0.6792`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8615` | IoU: `0.7568` | AJI: `0.6774` | Binary_PQ: `0.6757`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Best 7 #2: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

3. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8418` | IoU: `0.7268` | AJI: `0.6721` | Binary_PQ: `0.6728`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Best 7 #3: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8380` | IoU: `0.7212` | AJI: `0.6768` | Binary_PQ: `0.6697`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8383` | IoU: `0.7217` | AJI: `0.6699` | Binary_PQ: `0.6505`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8282` | IoU: `0.7068` | AJI: `0.6854` | Binary_PQ: `0.6484`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Best 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8403` | IoU: `0.7245` | AJI: `0.6480` | Binary_PQ: `0.6447`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Best 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.7922` | IoU: `0.6559` | AJI: `0.5116` | Binary_PQ: `0.5070`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Worst 7 #1: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

2. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7787` | IoU: `0.6376` | AJI: `0.5501` | Binary_PQ: `0.5450`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Worst 7 #2: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8036` | IoU: `0.6716` | AJI: `0.5750` | Binary_PQ: `0.5720`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8038` | IoU: `0.6719` | AJI: `0.6013` | Binary_PQ: `0.5901`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.7981` | IoU: `0.6641` | AJI: `0.6084` | Binary_PQ: `0.6040`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8550` | IoU: `0.7467` | AJI: `0.6244` | Binary_PQ: `0.6131`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8172` | IoU: `0.6909` | AJI: `0.6352` | Binary_PQ: `0.6267`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monuseg Worst 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8819` | IoU: `0.7887` | AJI: `0.7882` | Binary_PQ: `0.7630`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_11_11_1` — Dice: `0.8932` | IoU: `0.8070` | AJI: `0.7338` | Binary_PQ: `0.7380`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #2: Slide_11_11_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png)

3. `Slide_04_04_1` — Dice: `0.8925` | IoU: `0.8059` | AJI: `0.7107` | Binary_PQ: `0.7121`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #3: Slide_04_04_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png)

4. `Slide_03_03_1` — Dice: `0.8567` | IoU: `0.7492` | AJI: `0.7305` | Binary_PQ: `0.7021`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #4: Slide_03_03_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_1_panel.png)

5. `Slide_01_01_4` — Dice: `0.8589` | IoU: `0.7528` | AJI: `0.7129` | Binary_PQ: `0.6984`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #5: Slide_01_01_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_4_panel.png)

6. `Slide_01_01_2` — Dice: `0.8891` | IoU: `0.8004` | AJI: `0.6419` | Binary_PQ: `0.6975`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #6: Slide_01_01_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png)

7. `Slide_08_08_1` — Dice: `0.8399` | IoU: `0.7239` | AJI: `0.6718` | Binary_PQ: `0.6848`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #7: Slide_08_08_1](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_08_08_1_panel.png)

8. `Slide_02_02_2` — Dice: `0.8353` | IoU: `0.7172` | AJI: `0.7038` | Binary_PQ: `0.6793`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #8: Slide_02_02_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_2_panel.png)

9. `Slide_09_09_5` — Dice: `0.8245` | IoU: `0.7014` | AJI: `0.6961` | Binary_PQ: `0.6581`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #9: Slide_09_09_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_5_panel.png)

10. `Slide_05_05_4` — Dice: `0.8563` | IoU: `0.7487` | AJI: `0.6920` | Binary_PQ: `0.6560`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Best 10 #10: Slide_05_05_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_05_05_4_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.0408` | IoU: `0.0208` | AJI: `0.0161` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_04_04_2` — Dice: `0.2970` | IoU: `0.1744` | AJI: `0.1744` | Binary_PQ: `0.1383`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #2: Slide_04_04_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_2_panel.png)

3. `Slide_10_10_4` — Dice: `0.2299` | IoU: `0.1299` | AJI: `0.1299` | Binary_PQ: `0.1432`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #3: Slide_10_10_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png)

4. `Slide_04_04_3` — Dice: `0.2117` | IoU: `0.1184` | AJI: `0.1184` | Binary_PQ: `0.2179`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #4: Slide_04_04_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png)

5. `Slide_01_01_5` — Dice: `0.4161` | IoU: `0.2627` | AJI: `0.2627` | Binary_PQ: `0.2499`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #5: Slide_01_01_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png)

6. `Slide_06_06_3` — Dice: `0.5835` | IoU: `0.4120` | AJI: `0.3639` | Binary_PQ: `0.3546`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #6: Slide_06_06_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png)

7. `Slide_04_04_5` — Dice: `0.6737` | IoU: `0.5079` | AJI: `0.5079` | Binary_PQ: `0.4231`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #7: Slide_04_04_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png)

8. `Slide_01_01_3` — Dice: `0.3690` | IoU: `0.2263` | AJI: `0.2263` | Binary_PQ: `0.4469`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #8: Slide_01_01_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_3_panel.png)

9. `Slide_11_11_2` — Dice: `0.4508` | IoU: `0.2910` | AJI: `0.2743` | Binary_PQ: `0.4511`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #9: Slide_11_11_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_2_panel.png)

10. `Slide_06_06_2` — Dice: `0.7286` | IoU: `0.5730` | AJI: `0.4670` | Binary_PQ: `0.4624`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr tnbc Worst 10 #10: Slide_06_06_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_2_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9256` | IoU: `0.8615` | AJI: `0.8615` | Binary_PQ: `0.8579` | Class_PQ: `0.8579`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #1: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4` — Official Dice: `0.9255` | IoU: `0.8614` | AJI: `0.8614` | Binary_PQ: `0.8534` | Class_PQ: `0.8534`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #2: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9043` | IoU: `0.8254` | AJI: `0.8254` | Binary_PQ: `0.8313` | Class_PQ: `0.8313`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.9016` | IoU: `0.8208` | AJI: `0.8208` | Binary_PQ: `0.8292` | Class_PQ: `0.8292`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #4: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

5. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9093` | IoU: `0.8337` | AJI: `0.8301` | Binary_PQ: `0.8132` | Class_PQ: `0.8132`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #5: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

6. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8840` | IoU: `0.7921` | AJI: `0.7459` | Binary_PQ: `0.7375` | Class_PQ: `0.8062`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #6: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

7. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4` — Official Dice: `0.8957` | IoU: `0.8111` | AJI: `0.8111` | Binary_PQ: `0.8058` | Class_PQ: `0.8058`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #7: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png)

8. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.9038` | IoU: `0.8245` | AJI: `0.8233` | Binary_PQ: `0.8022` | Class_PQ: `0.8022`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #8: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

9. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2` — Official Dice: `0.9191` | IoU: `0.8502` | AJI: `0.8466` | Binary_PQ: `0.8302` | Class_PQ: `0.7992`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #9: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-A2-A0ES-01Z-00-DX1_TCGA-A2-A0ES-01Z-00-DX1_003` — Official Dice: `0.8825` | IoU: `0.7897` | AJI: `0.7897` | Binary_PQ: `0.7957` | Class_PQ: `0.7957`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Best 10 #10: TCGA-A2-A0ES-01Z-00-DX1_TCGA-A2-A0ES-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-A2-A0ES-01Z-00-DX1_TCGA-A2-A0ES-01Z-00-DX1_003_monusac_panel.png)

**Worst 10**

1. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.8893` | IoU: `0.8007` | AJI: `0.0937` | Binary_PQ: `0.1177` | Class_PQ: `0.0482`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #1: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

2. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8779` | IoU: `0.7823` | AJI: `0.7815` | Binary_PQ: `0.6756` | Class_PQ: `0.0922`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #2: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6` — Official Dice: `0.9049` | IoU: `0.8264` | AJI: `0.4868` | Binary_PQ: `0.5280` | Class_PQ: `0.1465`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #3: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png)

4. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.6504` | IoU: `0.4820` | AJI: `0.2130` | Binary_PQ: `0.6172` | Class_PQ: `0.1621`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #4: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

5. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3` — Official Dice: `0.8062` | IoU: `0.6753` | AJI: `0.6739` | Binary_PQ: `0.6375` | Class_PQ: `0.1662`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #5: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3_monusac_panel.png)

6. `TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003` — Official Dice: `0.5930` | IoU: `0.4214` | AJI: `0.3946` | Binary_PQ: `0.4733` | Class_PQ: `0.1941`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #6: TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png)

7. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3` — Official Dice: `0.9395` | IoU: `0.8859` | AJI: `0.7393` | Binary_PQ: `0.5919` | Class_PQ: `0.2159`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #7: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png)

8. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003` — Official Dice: `0.8427` | IoU: `0.7281` | AJI: `0.6704` | Binary_PQ: `0.6615` | Class_PQ: `0.2211`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #8: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003_monusac_panel.png)

9. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8651` | IoU: `0.7623` | AJI: `0.7620` | Binary_PQ: `0.6942` | Class_PQ: `0.2251`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #9: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

10. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004` — Official Dice: `0.8083` | IoU: `0.6783` | AJI: `0.6560` | Binary_PQ: `0.5949` | Class_PQ: `0.2327`

![mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr monusac Worst 10 #10: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004_monusac_panel.png)

---

### 12. `mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive`
Summary PQ — GLaS: `0.5986` · MoNuSeg: `0.6254` · TNBC: `0.5191` · MoNuSAC Official Binary_PQ: `0.6970` · MoNuSAC Official Class_PQ: `0.6027`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_31` — Dice: `0.9716` | IoU: `0.9447` | AJI: `0.9447` | Binary_PQ: `0.9430`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #1: testA_31](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_31_panel.png)

2. `testA_30` — Dice: `0.9615` | IoU: `0.9259` | AJI: `0.9259` | Binary_PQ: `0.9127`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #2: testA_30](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_30_panel.png)

3. `testA_4` — Dice: `0.9672` | IoU: `0.9365` | AJI: `0.9365` | Binary_PQ: `0.9106`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #3: testA_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_4_panel.png)

4. `testA_50` — Dice: `0.9544` | IoU: `0.9128` | AJI: `0.9128` | Binary_PQ: `0.9056`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #4: testA_50](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png)

5. `testA_29` — Dice: `0.9630` | IoU: `0.9287` | AJI: `0.9287` | Binary_PQ: `0.9021`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #5: testA_29](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_29_panel.png)

6. `testA_58` — Dice: `0.9678` | IoU: `0.9375` | AJI: `0.9039` | Binary_PQ: `0.8715`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #6: testA_58](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_58_panel.png)

7. `testA_2` — Dice: `0.9310` | IoU: `0.8709` | AJI: `0.8709` | Binary_PQ: `0.8632`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #7: testA_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_2_panel.png)

8. `testA_56` — Dice: `0.9586` | IoU: `0.9206` | AJI: `0.9206` | Binary_PQ: `0.8496`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #8: testA_56](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_56_panel.png)

9. `testA_12` — Dice: `0.9490` | IoU: `0.9029` | AJI: `0.9029` | Binary_PQ: `0.8461`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #9: testA_12](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_12_panel.png)

10. `testA_35` — Dice: `0.9756` | IoU: `0.9524` | AJI: `0.6904` | Binary_PQ: `0.8381`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Best 10 #10: testA_35](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_35_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7266` | IoU: `0.5706` | AJI: `0.0730` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7680` | IoU: `0.6233` | AJI: `0.1235` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.5554` | IoU: `0.3844` | AJI: `0.2874` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #3: testB_14](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png)

4. `testA_1` — Dice: `0.8954` | IoU: `0.8106` | AJI: `0.1031` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #4: testA_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png)

5. `testA_38` — Dice: `0.7894` | IoU: `0.6521` | AJI: `0.6521` | Binary_PQ: `0.1594`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #5: testA_38](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png)

6. `testA_15` — Dice: `0.4980` | IoU: `0.3316` | AJI: `0.3020` | Binary_PQ: `0.2060`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #6: testA_15](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_15_panel.png)

7. `testB_6` — Dice: `0.8321` | IoU: `0.7124` | AJI: `0.4013` | Binary_PQ: `0.2154`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #7: testB_6](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_6_panel.png)

8. `testA_14` — Dice: `0.9046` | IoU: `0.8258` | AJI: `0.5763` | Binary_PQ: `0.2748`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #8: testA_14](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_14_panel.png)

9. `testB_2` — Dice: `0.9061` | IoU: `0.8283` | AJI: `0.1968` | Binary_PQ: `0.2832`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #9: testB_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_2_panel.png)

10. `testA_22` — Dice: `0.8969` | IoU: `0.8130` | AJI: `0.1776` | Binary_PQ: `0.3026`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive glas Worst 10 #10: testA_22](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_22_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8674` | IoU: `0.7658` | AJI: `0.6985` | Binary_PQ: `0.6785`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8482` | IoU: `0.7365` | AJI: `0.6860` | Binary_PQ: `0.6776`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8411` | IoU: `0.7257` | AJI: `0.6874` | Binary_PQ: `0.6641`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #3: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

4. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8411` | IoU: `0.7258` | AJI: `0.6844` | Binary_PQ: `0.6622`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #4: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

5. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8328` | IoU: `0.7136` | AJI: `0.6498` | Binary_PQ: `0.6543`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #5: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

6. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8262` | IoU: `0.7039` | AJI: `0.6517` | Binary_PQ: `0.6450`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #6: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8464` | IoU: `0.7337` | AJI: `0.6655` | Binary_PQ: `0.6441`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Best 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7726` | IoU: `0.6295` | AJI: `0.5736` | Binary_PQ: `0.5374`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8107` | IoU: `0.6817` | AJI: `0.5901` | Binary_PQ: `0.5586`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8030` | IoU: `0.6709` | AJI: `0.5864` | Binary_PQ: `0.5662`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8048` | IoU: `0.6734` | AJI: `0.6256` | Binary_PQ: `0.6016`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #4: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

5. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8126` | IoU: `0.6843` | AJI: `0.6376` | Binary_PQ: `0.6063`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #5: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8606` | IoU: `0.7552` | AJI: `0.6516` | Binary_PQ: `0.6230`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8240` | IoU: `0.7007` | AJI: `0.6830` | Binary_PQ: `0.6374`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monuseg Worst 7 #7: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_11_11_1` — Dice: `0.8719` | IoU: `0.7729` | AJI: `0.7171` | Binary_PQ: `0.7311`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #1: Slide_11_11_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png)

2. `Slide_09_09_1` — Dice: `0.8694` | IoU: `0.7690` | AJI: `0.7342` | Binary_PQ: `0.7237`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #2: Slide_09_09_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png)

3. `Slide_04_04_1` — Dice: `0.8703` | IoU: `0.7703` | AJI: `0.7192` | Binary_PQ: `0.7030`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #3: Slide_04_04_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png)

4. `Slide_01_01_2` — Dice: `0.8873` | IoU: `0.7975` | AJI: `0.6505` | Binary_PQ: `0.6819`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #4: Slide_01_01_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png)

5. `Slide_01_01_4` — Dice: `0.8372` | IoU: `0.7200` | AJI: `0.6717` | Binary_PQ: `0.6657`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #5: Slide_01_01_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png)

6. `Slide_03_03_1` — Dice: `0.8040` | IoU: `0.6722` | AJI: `0.6438` | Binary_PQ: `0.6638`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #6: Slide_03_03_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png)

7. `Slide_02_02_3` — Dice: `0.8232` | IoU: `0.6995` | AJI: `0.6768` | Binary_PQ: `0.6630`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #7: Slide_02_02_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png)

8. `Slide_03_03_3` — Dice: `0.7534` | IoU: `0.6044` | AJI: `0.6044` | Binary_PQ: `0.6486`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #8: Slide_03_03_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_3_panel.png)

9. `Slide_03_03_2` — Dice: `0.8061` | IoU: `0.6752` | AJI: `0.6694` | Binary_PQ: `0.6483`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #9: Slide_03_03_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_2_panel.png)

10. `Slide_05_05_3` — Dice: `0.8484` | IoU: `0.7367` | AJI: `0.6751` | Binary_PQ: `0.6444`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Best 10 #10: Slide_05_05_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_05_05_3_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.0000` | IoU: `0.0000` | AJI: `0.0000` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_04_04_3` — Dice: `0.0195` | IoU: `0.0099` | AJI: `0.0099` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #2: Slide_04_04_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png)

3. `Slide_04_04_2` — Dice: `0.2342` | IoU: `0.1326` | AJI: `0.1326` | Binary_PQ: `0.0930`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #3: Slide_04_04_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png)

4. `Slide_10_10_4` — Dice: `0.5536` | IoU: `0.3827` | AJI: `0.3660` | Binary_PQ: `0.2480`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #4: Slide_10_10_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png)

5. `Slide_04_04_5` — Dice: `0.5222` | IoU: `0.3534` | AJI: `0.3534` | Binary_PQ: `0.2616`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #5: Slide_04_04_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png)

6. `Slide_06_06_3` — Dice: `0.4639` | IoU: `0.3020` | AJI: `0.2694` | Binary_PQ: `0.2641`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #6: Slide_06_06_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png)

7. `Slide_01_01_5` — Dice: `0.4097` | IoU: `0.2577` | AJI: `0.2494` | Binary_PQ: `0.2896`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #7: Slide_01_01_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png)

8. `Slide_02_02_1` — Dice: `0.5998` | IoU: `0.4283` | AJI: `0.4283` | Binary_PQ: `0.3378`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #8: Slide_02_02_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_1_panel.png)

9. `Slide_10_10_2` — Dice: `0.6405` | IoU: `0.4712` | AJI: `0.4454` | Binary_PQ: `0.3652`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #9: Slide_10_10_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png)

10. `Slide_01_01_1` — Dice: `0.7121` | IoU: `0.5529` | AJI: `0.5070` | Binary_PQ: `0.4034`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive tnbc Worst 10 #10: Slide_01_01_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_1_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9445` | IoU: `0.8949` | AJI: `0.8870` | Binary_PQ: `0.8879` | Class_PQ: `0.8879`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #1: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9246` | IoU: `0.8598` | AJI: `0.8598` | Binary_PQ: `0.8570` | Class_PQ: `0.8570`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9044` | IoU: `0.8255` | AJI: `0.8225` | Binary_PQ: `0.8220` | Class_PQ: `0.8220`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5` — Official Dice: `0.9035` | IoU: `0.8240` | AJI: `0.8240` | Binary_PQ: `0.8096` | Class_PQ: `0.8156`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #4: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png)

5. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9011` | IoU: `0.8201` | AJI: `0.8201` | Binary_PQ: `0.8155` | Class_PQ: `0.8155`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #5: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

6. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9020` | IoU: `0.8214` | AJI: `0.8178` | Binary_PQ: `0.8127` | Class_PQ: `0.8127`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #6: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

7. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4` — Official Dice: `0.8947` | IoU: `0.8094` | AJI: `0.8094` | Binary_PQ: `0.7952` | Class_PQ: `0.7952`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #7: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png)

8. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.8963` | IoU: `0.8121` | AJI: `0.8109` | Binary_PQ: `0.7940` | Class_PQ: `0.7940`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #8: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

9. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8807` | IoU: `0.7868` | AJI: `0.7503` | Binary_PQ: `0.7330` | Class_PQ: `0.7889`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #9: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7` — Official Dice: `0.8922` | IoU: `0.8054` | AJI: `0.7518` | Binary_PQ: `0.7631` | Class_PQ: `0.7631`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Best 10 #10: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7_monusac_panel.png)

**Worst 10**

1. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2` — Official Dice: `0.7852` | IoU: `0.6463` | AJI: `0.6463` | Binary_PQ: `0.5417` | Class_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #1: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png)

2. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.8713` | IoU: `0.7720` | AJI: `0.7720` | Binary_PQ: `0.7756` | Class_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #2: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

3. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8319` | IoU: `0.7121` | AJI: `0.7119` | Binary_PQ: `0.6923` | Class_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #3: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

4. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.4662` | IoU: `0.3039` | AJI: `0.2494` | Binary_PQ: `0.1194` | Class_PQ: `0.0422`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #4: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

5. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.8615` | IoU: `0.7567` | AJI: `0.4599` | Binary_PQ: `0.3873` | Class_PQ: `0.1489`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #5: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

6. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8260` | IoU: `0.7036` | AJI: `0.7013` | Binary_PQ: `0.6888` | Class_PQ: `0.1721`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #6: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

7. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.7112` | IoU: `0.5519` | AJI: `0.5191` | Binary_PQ: `0.5798` | Class_PQ: `0.2007`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #7: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

8. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8661` | IoU: `0.7638` | AJI: `0.6571` | Binary_PQ: `0.6390` | Class_PQ: `0.2138`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #8: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

9. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_1` — Official Dice: `0.8316` | IoU: `0.7117` | AJI: `0.6356` | Binary_PQ: `0.6567` | Class_PQ: `0.2181`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #9: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_1_monusac_panel.png)

10. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_003` — Official Dice: `0.8332` | IoU: `0.7141` | AJI: `0.6680` | Binary_PQ: `0.6647` | Class_PQ: `0.2223`

![mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive monusac Worst 10 #10: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_003_monusac_panel.png)

---

### 13. `mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr`
Summary PQ — GLaS: `0.5854` · MoNuSeg: `0.6272` · TNBC: `0.4913` · MoNuSAC Official Binary_PQ: `0.7007` · MoNuSAC Official Class_PQ: `0.6032`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_31` — Dice: `0.9626` | IoU: `0.9279` | AJI: `0.9279` | Binary_PQ: `0.9251`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #1: testA_31](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_31_panel.png)

2. `testA_50` — Dice: `0.9624` | IoU: `0.9275` | AJI: `0.9275` | Binary_PQ: `0.9175`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #2: testA_50](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_50_panel.png)

3. `testA_52` — Dice: `0.9664` | IoU: `0.9350` | AJI: `0.9350` | Binary_PQ: `0.9150`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #3: testA_52](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_52_panel.png)

4. `testA_30` — Dice: `0.9602` | IoU: `0.9235` | AJI: `0.9235` | Binary_PQ: `0.9070`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #4: testA_30](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_30_panel.png)

5. `testB_5` — Dice: `0.9666` | IoU: `0.9354` | AJI: `0.9354` | Binary_PQ: `0.9013`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #5: testB_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_5_panel.png)

6. `testA_35` — Dice: `0.9752` | IoU: `0.9516` | AJI: `0.9516` | Binary_PQ: `0.8968`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #6: testA_35](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png)

7. `testA_44` — Dice: `0.9768` | IoU: `0.9546` | AJI: `0.9546` | Binary_PQ: `0.8921`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #7: testA_44](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_44_panel.png)

8. `testA_58` — Dice: `0.9672` | IoU: `0.9365` | AJI: `0.9365` | Binary_PQ: `0.8892`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #8: testA_58](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png)

9. `testA_57` — Dice: `0.9799` | IoU: `0.9606` | AJI: `0.7331` | Binary_PQ: `0.8832`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #9: testA_57](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_57_panel.png)

10. `testA_53` — Dice: `0.9430` | IoU: `0.8921` | AJI: `0.8921` | Binary_PQ: `0.8715`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #10: testA_53](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_53_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.8029` | IoU: `0.6707` | AJI: `0.0885` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #1: testB_9](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7463` | IoU: `0.5952` | AJI: `0.1207` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #2: testB_16](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.4639` | IoU: `0.3020` | AJI: `0.1937` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #3: testB_14](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png)

4. `testB_1` — Dice: `0.6511` | IoU: `0.4827` | AJI: `0.3674` | Binary_PQ: `0.0582`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #4: testB_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png)

5. `testA_1` — Dice: `0.8338` | IoU: `0.7150` | AJI: `0.1993` | Binary_PQ: `0.1222`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #5: testA_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png)

6. `testA_14` — Dice: `0.8115` | IoU: `0.6829` | AJI: `0.2414` | Binary_PQ: `0.1298`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #6: testA_14](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_14_panel.png)

7. `testA_38` — Dice: `0.8467` | IoU: `0.7341` | AJI: `0.7341` | Binary_PQ: `0.1486`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #7: testA_38](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png)

8. `testB_6` — Dice: `0.8375` | IoU: `0.7205` | AJI: `0.4477` | Binary_PQ: `0.1727`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #8: testB_6](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_6_panel.png)

9. `testA_26` — Dice: `0.7707` | IoU: `0.6269` | AJI: `0.6269` | Binary_PQ: `0.2163`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #9: testA_26](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_26_panel.png)

10. `testA_15` — Dice: `0.6621` | IoU: `0.4949` | AJI: `0.3545` | Binary_PQ: `0.2288`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #10: testA_15](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_15_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8761` | IoU: `0.7795` | AJI: `0.7170` | Binary_PQ: `0.7004`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8463` | IoU: `0.7335` | AJI: `0.6898` | Binary_PQ: `0.6791`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8466` | IoU: `0.7341` | AJI: `0.6643` | Binary_PQ: `0.6742`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #3: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

4. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8432` | IoU: `0.7289` | AJI: `0.6818` | Binary_PQ: `0.6654`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #4: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8422` | IoU: `0.7275` | AJI: `0.6792` | Binary_PQ: `0.6589`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8223` | IoU: `0.6982` | AJI: `0.6418` | Binary_PQ: `0.6405`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #6: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

7. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8219` | IoU: `0.6976` | AJI: `0.6798` | Binary_PQ: `0.6393`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #7: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7676` | IoU: `0.6229` | AJI: `0.5802` | Binary_PQ: `0.5325`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8016` | IoU: `0.6688` | AJI: `0.5785` | Binary_PQ: `0.5459`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8072` | IoU: `0.6767` | AJI: `0.5821` | Binary_PQ: `0.5734`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8081` | IoU: `0.6781` | AJI: `0.6277` | Binary_PQ: `0.6023`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8068` | IoU: `0.6762` | AJI: `0.6342` | Binary_PQ: `0.6116`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8611` | IoU: `0.7560` | AJI: `0.6478` | Binary_PQ: `0.6198`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8487` | IoU: `0.7371` | AJI: `0.6583` | Binary_PQ: `0.6378`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8704` | IoU: `0.7705` | AJI: `0.7387` | Binary_PQ: `0.7156`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_11_11_1` — Dice: `0.8673` | IoU: `0.7656` | AJI: `0.7261` | Binary_PQ: `0.7054`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #2: Slide_11_11_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png)

3. `Slide_04_04_1` — Dice: `0.8857` | IoU: `0.7948` | AJI: `0.7047` | Binary_PQ: `0.7003`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #3: Slide_04_04_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png)

4. `Slide_01_01_2` — Dice: `0.8751` | IoU: `0.7780` | AJI: `0.6328` | Binary_PQ: `0.6920`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #4: Slide_01_01_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png)

5. `Slide_02_02_3` — Dice: `0.8361` | IoU: `0.7184` | AJI: `0.6750` | Binary_PQ: `0.6784`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #5: Slide_02_02_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_3_panel.png)

6. `Slide_01_01_4` — Dice: `0.7862` | IoU: `0.6477` | AJI: `0.6320` | Binary_PQ: `0.6551`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #6: Slide_01_01_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_4_panel.png)

7. `Slide_10_10_1` — Dice: `0.8453` | IoU: `0.7320` | AJI: `0.6348` | Binary_PQ: `0.6528`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #7: Slide_10_10_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_1_panel.png)

8. `Slide_08_08_1` — Dice: `0.8060` | IoU: `0.6750` | AJI: `0.6417` | Binary_PQ: `0.6507`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #8: Slide_08_08_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_08_08_1_panel.png)

9. `Slide_07_07_1` — Dice: `0.8113` | IoU: `0.6825` | AJI: `0.6560` | Binary_PQ: `0.6389`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #9: Slide_07_07_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_07_07_1_panel.png)

10. `Slide_05_05_3` — Dice: `0.8520` | IoU: `0.7422` | AJI: `0.7167` | Binary_PQ: `0.6385`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #10: Slide_05_05_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_05_05_3_panel.png)

**Worst 10**

1. `Slide_04_04_5` — Dice: `0.1903` | IoU: `0.1051` | AJI: `0.1051` | Binary_PQ: `0.0000`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #1: Slide_04_04_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png)

2. `Slide_04_04_2` — Dice: `0.2445` | IoU: `0.1393` | AJI: `0.1393` | Binary_PQ: `0.1095`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #2: Slide_04_04_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_2_panel.png)

3. `Slide_04_04_3` — Dice: `0.4356` | IoU: `0.2784` | AJI: `0.2575` | Binary_PQ: `0.1171`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #3: Slide_04_04_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png)

4. `Slide_09_09_6` — Dice: `0.1324` | IoU: `0.0709` | AJI: `0.0709` | Binary_PQ: `0.1256`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #4: Slide_09_09_6](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png)

5. `Slide_06_06_3` — Dice: `0.4078` | IoU: `0.2562` | AJI: `0.2329` | Binary_PQ: `0.1984`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #5: Slide_06_06_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png)

6. `Slide_10_10_4` — Dice: `0.3603` | IoU: `0.2197` | AJI: `0.1899` | Binary_PQ: `0.2101`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #6: Slide_10_10_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png)

7. `Slide_03_03_4` — Dice: `0.4714` | IoU: `0.3084` | AJI: `0.2606` | Binary_PQ: `0.2279`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #7: Slide_03_03_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_4_panel.png)

8. `Slide_04_04_7` — Dice: `0.4172` | IoU: `0.2636` | AJI: `0.2393` | Binary_PQ: `0.2330`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #8: Slide_04_04_7](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_7_panel.png)

9. `Slide_01_01_6` — Dice: `0.5695` | IoU: `0.3981` | AJI: `0.3981` | Binary_PQ: `0.2517`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #9: Slide_01_01_6](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_6_panel.png)

10. `Slide_01_01_5` — Dice: `0.2234` | IoU: `0.1258` | AJI: `0.1258` | Binary_PQ: `0.3019`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #10: Slide_01_01_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9130` | IoU: `0.8399` | AJI: `0.8399` | Binary_PQ: `0.8419` | Class_PQ: `0.8419`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #1: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5` — Official Dice: `0.9207` | IoU: `0.8531` | AJI: `0.8528` | Binary_PQ: `0.8505` | Class_PQ: `0.8412`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #2: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png)

3. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.9127` | IoU: `0.8394` | AJI: `0.8394` | Binary_PQ: `0.8379` | Class_PQ: `0.8379`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #3: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

4. `TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002` — Official Dice: `0.9117` | IoU: `0.8377` | AJI: `0.8303` | Binary_PQ: `0.8258` | Class_PQ: `0.8371`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #4: TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png)

5. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9105` | IoU: `0.8357` | AJI: `0.8357` | Binary_PQ: `0.8312` | Class_PQ: `0.8312`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #5: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

6. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9098` | IoU: `0.8346` | AJI: `0.8286` | Binary_PQ: `0.8304` | Class_PQ: `0.8304`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #6: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

7. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.9013` | IoU: `0.8204` | AJI: `0.8204` | Binary_PQ: `0.8292` | Class_PQ: `0.8292`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #7: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

8. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9120` | IoU: `0.8382` | AJI: `0.8345` | Binary_PQ: `0.8247` | Class_PQ: `0.8247`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #8: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

9. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4` — Official Dice: `0.8996` | IoU: `0.8175` | AJI: `0.8175` | Binary_PQ: `0.8174` | Class_PQ: `0.8174`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #9: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png)

10. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8785` | IoU: `0.7834` | AJI: `0.7576` | Binary_PQ: `0.7468` | Class_PQ: `0.8124`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #10: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

**Worst 10**

1. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8634` | IoU: `0.7596` | AJI: `0.7590` | Binary_PQ: `0.6855` | Class_PQ: `0.0646`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #1: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.5699` | IoU: `0.3985` | AJI: `0.2836` | Binary_PQ: `0.2206` | Class_PQ: `0.1149`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #2: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

3. `TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003` — Official Dice: `0.6434` | IoU: `0.4742` | AJI: `0.4734` | Binary_PQ: `0.3891` | Class_PQ: `0.1654`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #3: TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png)

4. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9422` | IoU: `0.8908` | AJI: `0.8845` | Binary_PQ: `0.8847` | Class_PQ: `0.1760`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #4: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

5. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.7628` | IoU: `0.6165` | AJI: `0.5899` | Binary_PQ: `0.6335` | Class_PQ: `0.2034`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #5: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

6. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8693` | IoU: `0.7689` | AJI: `0.6538` | Binary_PQ: `0.6362` | Class_PQ: `0.2129`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #6: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

7. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8623` | IoU: `0.7579` | AJI: `0.7565` | Binary_PQ: `0.7639` | Class_PQ: `0.2214`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #7: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

8. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003` — Official Dice: `0.8442` | IoU: `0.7305` | AJI: `0.6770` | Binary_PQ: `0.6671` | Class_PQ: `0.2223`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #8: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003_monusac_panel.png)

9. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9316` | IoU: `0.8720` | AJI: `0.8720` | Binary_PQ: `0.8711` | Class_PQ: `0.2227`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #9: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

10. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3` — Official Dice: `0.6714` | IoU: `0.5053` | AJI: `0.4240` | Binary_PQ: `0.3276` | Class_PQ: `0.2252`

![mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #10: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3](eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png)

---

### 14. `mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive`
Summary PQ — GLaS: `0.5548` · MoNuSeg: `0.6255` · TNBC: `0.5154` · MoNuSAC Official Binary_PQ: `0.6934` · MoNuSAC Official Class_PQ: `0.6166`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_2` — Dice: `0.9685` | IoU: `0.9389` | AJI: `0.9389` | Binary_PQ: `0.9375`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #1: testA_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_2_panel.png)

2. `testA_4` — Dice: `0.9675` | IoU: `0.9370` | AJI: `0.9370` | Binary_PQ: `0.9080`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #2: testA_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_4_panel.png)

3. `testA_35` — Dice: `0.9759` | IoU: `0.9529` | AJI: `0.7966` | Binary_PQ: `0.8703`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #3: testA_35](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png)

4. `testA_47` — Dice: `0.9634` | IoU: `0.9294` | AJI: `0.9294` | Binary_PQ: `0.8625`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #4: testA_47](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_47_panel.png)

5. `testA_58` — Dice: `0.9653` | IoU: `0.9329` | AJI: `0.9000` | Binary_PQ: `0.8531`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #5: testA_58](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_58_panel.png)

6. `testB_18` — Dice: `0.9542` | IoU: `0.9125` | AJI: `0.9125` | Binary_PQ: `0.8498`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #6: testB_18](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_18_panel.png)

7. `testA_52` — Dice: `0.9682` | IoU: `0.9384` | AJI: `0.8410` | Binary_PQ: `0.8464`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #7: testA_52](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_52_panel.png)

8. `testA_56` — Dice: `0.9552` | IoU: `0.9142` | AJI: `0.9142` | Binary_PQ: `0.8449`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #8: testA_56](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_56_panel.png)

9. `testA_50` — Dice: `0.9540` | IoU: `0.9120` | AJI: `0.7185` | Binary_PQ: `0.8387`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #9: testA_50](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_50_panel.png)

10. `testB_5` — Dice: `0.9664` | IoU: `0.9350` | AJI: `0.9350` | Binary_PQ: `0.8355`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Best 10 #10: testB_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_5_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7725` | IoU: `0.6293` | AJI: `0.0811` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.8257` | IoU: `0.7032` | AJI: `0.1089` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.5366` | IoU: `0.3667` | AJI: `0.2853` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #3: testB_14](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png)

4. `testA_1` — Dice: `0.9010` | IoU: `0.8198` | AJI: `0.1192` | Binary_PQ: `0.1199`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #4: testA_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_1_panel.png)

5. `testB_6` — Dice: `0.8614` | IoU: `0.7566` | AJI: `0.2762` | Binary_PQ: `0.1453`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #5: testB_6](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_6_panel.png)

6. `testA_15` — Dice: `0.5782` | IoU: `0.4067` | AJI: `0.2977` | Binary_PQ: `0.2004`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #6: testA_15](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_15_panel.png)

7. `testB_15` — Dice: `0.8041` | IoU: `0.6724` | AJI: `0.1503` | Binary_PQ: `0.2231`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #7: testB_15](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_15_panel.png)

8. `testB_1` — Dice: `0.7597` | IoU: `0.6125` | AJI: `0.3636` | Binary_PQ: `0.2363`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #8: testB_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_1_panel.png)

9. `testA_49` — Dice: `0.8278` | IoU: `0.7061` | AJI: `0.4320` | Binary_PQ: `0.2492`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #9: testA_49](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_49_panel.png)

10. `testB_2` — Dice: `0.9007` | IoU: `0.8194` | AJI: `0.1970` | Binary_PQ: `0.2689`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive glas Worst 10 #10: testB_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_2_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8775` | IoU: `0.7817` | AJI: `0.7173` | Binary_PQ: `0.6878`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #1: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8513` | IoU: `0.7411` | AJI: `0.7060` | Binary_PQ: `0.6864`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8429` | IoU: `0.7285` | AJI: `0.6860` | Binary_PQ: `0.6678`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #3: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

4. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8390` | IoU: `0.7227` | AJI: `0.6556` | Binary_PQ: `0.6643`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #4: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

5. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8419` | IoU: `0.7270` | AJI: `0.6777` | Binary_PQ: `0.6560`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #5: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

6. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8445` | IoU: `0.7309` | AJI: `0.6651` | Binary_PQ: `0.6406`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #6: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8263` | IoU: `0.7041` | AJI: `0.6426` | Binary_PQ: `0.6368`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Best 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7728` | IoU: `0.6297` | AJI: `0.5611` | Binary_PQ: `0.5404`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.8031` | IoU: `0.6710` | AJI: `0.5499` | Binary_PQ: `0.5526`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.8023` | IoU: `0.6698` | AJI: `0.5820` | Binary_PQ: `0.5674`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8050` | IoU: `0.6737` | AJI: `0.6245` | Binary_PQ: `0.6048`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #4: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

5. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8156` | IoU: `0.6887` | AJI: `0.6323` | Binary_PQ: `0.6091`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #5: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8612` | IoU: `0.7563` | AJI: `0.6476` | Binary_PQ: `0.6201`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8165` | IoU: `0.6899` | AJI: `0.6705` | Binary_PQ: `0.6233`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monuseg Worst 7 #7: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_09_09_1` — Dice: `0.8762` | IoU: `0.7796` | AJI: `0.7473` | Binary_PQ: `0.7407`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #1: Slide_09_09_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png)

2. `Slide_11_11_1` — Dice: `0.8633` | IoU: `0.7595` | AJI: `0.7108` | Binary_PQ: `0.7004`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #2: Slide_11_11_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png)

3. `Slide_01_01_2` — Dice: `0.8781` | IoU: `0.7827` | AJI: `0.6698` | Binary_PQ: `0.6977`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #3: Slide_01_01_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png)

4. `Slide_06_06_1` — Dice: `0.8338` | IoU: `0.7149` | AJI: `0.6754` | Binary_PQ: `0.6781`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #4: Slide_06_06_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_1_panel.png)

5. `Slide_02_02_3` — Dice: `0.8484` | IoU: `0.7366` | AJI: `0.6892` | Binary_PQ: `0.6756`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #5: Slide_02_02_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png)

6. `Slide_04_04_1` — Dice: `0.8626` | IoU: `0.7583` | AJI: `0.6895` | Binary_PQ: `0.6579`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #6: Slide_04_04_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png)

7. `Slide_03_03_1` — Dice: `0.7887` | IoU: `0.6511` | AJI: `0.6288` | Binary_PQ: `0.6570`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #7: Slide_03_03_1](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png)

8. `Slide_04_04_8` — Dice: `0.8507` | IoU: `0.7402` | AJI: `0.6321` | Binary_PQ: `0.6447`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #8: Slide_04_04_8](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_8_panel.png)

9. `Slide_02_02_2` — Dice: `0.7926` | IoU: `0.6564` | AJI: `0.6440` | Binary_PQ: `0.6413`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #9: Slide_02_02_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_2_panel.png)

10. `Slide_01_01_4` — Dice: `0.8112` | IoU: `0.6824` | AJI: `0.6440` | Binary_PQ: `0.6398`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Best 10 #10: Slide_01_01_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.1241` | IoU: `0.0662` | AJI: `0.0662` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_04_04_3` — Dice: `0.1310` | IoU: `0.0701` | AJI: `0.0529` | Binary_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #2: Slide_04_04_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png)

3. `Slide_04_04_5` — Dice: `0.2689` | IoU: `0.1554` | AJI: `0.1554` | Binary_PQ: `0.0823`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #3: Slide_04_04_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png)

4. `Slide_04_04_2` — Dice: `0.2329` | IoU: `0.1318` | AJI: `0.1216` | Binary_PQ: `0.1017`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #4: Slide_04_04_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png)

5. `Slide_10_10_4` — Dice: `0.2731` | IoU: `0.1582` | AJI: `0.1576` | Binary_PQ: `0.1088`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #5: Slide_10_10_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png)

6. `Slide_01_01_5` — Dice: `0.4352` | IoU: `0.2781` | AJI: `0.2781` | Binary_PQ: `0.2371`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #6: Slide_01_01_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png)

7. `Slide_04_04_7` — Dice: `0.4147` | IoU: `0.2616` | AJI: `0.2581` | Binary_PQ: `0.2705`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #7: Slide_04_04_7](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png)

8. `Slide_06_06_3` — Dice: `0.6026` | IoU: `0.4312` | AJI: `0.3785` | Binary_PQ: `0.3732`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #8: Slide_06_06_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png)

9. `Slide_11_11_2` — Dice: `0.6337` | IoU: `0.4639` | AJI: `0.4378` | Binary_PQ: `0.4596`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #9: Slide_11_11_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png)

10. `Slide_04_04_6` — Dice: `0.6727` | IoU: `0.5068` | AJI: `0.5033` | Binary_PQ: `0.4620`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive tnbc Worst 10 #10: Slide_04_04_6](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_6_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9447` | IoU: `0.8952` | AJI: `0.8898` | Binary_PQ: `0.8893` | Class_PQ: `0.8893`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #1: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

2. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9262` | IoU: `0.8626` | AJI: `0.8626` | Binary_PQ: `0.8591` | Class_PQ: `0.8591`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #2: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9203` | IoU: `0.8524` | AJI: `0.8461` | Binary_PQ: `0.8478` | Class_PQ: `0.8478`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4` — Official Dice: `0.9047` | IoU: `0.8260` | AJI: `0.8260` | Binary_PQ: `0.8257` | Class_PQ: `0.8257`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #4: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png)

5. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5` — Official Dice: `0.9106` | IoU: `0.8359` | AJI: `0.8359` | Binary_PQ: `0.8102` | Class_PQ: `0.8252`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #5: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png)

6. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9059` | IoU: `0.8279` | AJI: `0.8279` | Binary_PQ: `0.8216` | Class_PQ: `0.8216`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #6: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

7. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.8950` | IoU: `0.8099` | AJI: `0.8099` | Binary_PQ: `0.8161` | Class_PQ: `0.8161`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #7: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

8. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.9011` | IoU: `0.8200` | AJI: `0.8200` | Binary_PQ: `0.8098` | Class_PQ: `0.8098`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #8: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

9. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8912` | IoU: `0.8038` | AJI: `0.8038` | Binary_PQ: `0.8091` | Class_PQ: `0.8091`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #9: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

10. `TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001` — Official Dice: `0.8909` | IoU: `0.8033` | AJI: `0.7985` | Binary_PQ: `0.7921` | Class_PQ: `0.7877`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Best 10 #10: TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001_monusac_panel.png)

**Worst 10**

1. `TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2` — Official Dice: `0.8298` | IoU: `0.7092` | AJI: `0.7092` | Binary_PQ: `0.6185` | Class_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #1: TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png)

2. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8906` | IoU: `0.8028` | AJI: `0.8027` | Binary_PQ: `0.7245` | Class_PQ: `0.0000`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #2: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.7021` | IoU: `0.5409` | AJI: `0.2730` | Binary_PQ: `0.0814` | Class_PQ: `0.0295`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #3: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

4. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2` — Official Dice: `0.9004` | IoU: `0.8189` | AJI: `0.8165` | Binary_PQ: `0.6739` | Class_PQ: `0.1377`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #4: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png)

5. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.6883` | IoU: `0.5248` | AJI: `0.4405` | Binary_PQ: `0.6116` | Class_PQ: `0.1575`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #5: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

6. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.7348` | IoU: `0.5808` | AJI: `0.4700` | Binary_PQ: `0.4172` | Class_PQ: `0.1778`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #6: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

7. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.8772` | IoU: `0.7812` | AJI: `0.6183` | Binary_PQ: `0.5782` | Class_PQ: `0.1887`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #7: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

8. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3` — Official Dice: `0.8450` | IoU: `0.7316` | AJI: `0.7219` | Binary_PQ: `0.6892` | Class_PQ: `0.2250`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #8: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3_monusac_panel.png)

9. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004` — Official Dice: `0.8379` | IoU: `0.7210` | AJI: `0.7094` | Binary_PQ: `0.6368` | Class_PQ: `0.2401`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #9: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004_monusac_panel.png)

10. `TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003` — Official Dice: `0.7504` | IoU: `0.6005` | AJI: `0.5940` | Binary_PQ: `0.5557` | Class_PQ: `0.2722`

![mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive monusac Worst 10 #10: TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png)

---

### 15. `mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr`
Summary PQ — GLaS: `0.5818` · MoNuSeg: `0.5823` · TNBC: `0.5030` · MoNuSAC Official Binary_PQ: `0.6922` · MoNuSAC Official Class_PQ: `0.6207`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_31` — Dice: `0.9726` | IoU: `0.9467` | AJI: `0.9467` | Binary_PQ: `0.9442`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #1: testA_31](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_31_panel.png)

2. `testA_35` — Dice: `0.9731` | IoU: `0.9475` | AJI: `0.9475` | Binary_PQ: `0.9431`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #2: testA_35](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png)

3. `testA_47` — Dice: `0.9636` | IoU: `0.9298` | AJI: `0.9298` | Binary_PQ: `0.9360`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #3: testA_47](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_47_panel.png)

4. `testA_20` — Dice: `0.9640` | IoU: `0.9306` | AJI: `0.9306` | Binary_PQ: `0.9314`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #4: testA_20](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_20_panel.png)

5. `testA_43` — Dice: `0.9669` | IoU: `0.9359` | AJI: `0.8685` | Binary_PQ: `0.8991`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #5: testA_43](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_43_panel.png)

6. `testB_5` — Dice: `0.9645` | IoU: `0.9314` | AJI: `0.9314` | Binary_PQ: `0.8927`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #6: testB_5](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_5_panel.png)

7. `testA_58` — Dice: `0.9660` | IoU: `0.9342` | AJI: `0.8995` | Binary_PQ: `0.8839`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #7: testA_58](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png)

8. `testA_44` — Dice: `0.9732` | IoU: `0.9477` | AJI: `0.9477` | Binary_PQ: `0.8739`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #8: testA_44](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_44_panel.png)

9. `testA_52` — Dice: `0.9665` | IoU: `0.9353` | AJI: `0.8517` | Binary_PQ: `0.8642`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #9: testA_52](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_52_panel.png)

10. `testA_50` — Dice: `0.9527` | IoU: `0.9098` | AJI: `0.9077` | Binary_PQ: `0.8571`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Best 10 #10: testA_50](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_50_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7310` | IoU: `0.5760` | AJI: `0.0811` | Binary_PQ: `0.0000`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #1: testB_9](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7300` | IoU: `0.5748` | AJI: `0.1088` | Binary_PQ: `0.0000`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #2: testB_16](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.3968` | IoU: `0.2475` | AJI: `0.1823` | Binary_PQ: `0.0710`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #3: testB_14](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png)

4. `testA_1` — Dice: `0.8541` | IoU: `0.7454` | AJI: `0.1230` | Binary_PQ: `0.0747`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #4: testA_1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png)

5. `testB_15` — Dice: `0.7706` | IoU: `0.6269` | AJI: `0.1413` | Binary_PQ: `0.0974`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #5: testB_15](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_15_panel.png)

6. `testB_12` — Dice: `0.8356` | IoU: `0.7177` | AJI: `0.1555` | Binary_PQ: `0.1294`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #6: testB_12](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_12_panel.png)

7. `testA_38` — Dice: `0.6884` | IoU: `0.5249` | AJI: `0.5249` | Binary_PQ: `0.1722`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #7: testA_38](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png)

8. `testA_15` — Dice: `0.6592` | IoU: `0.4917` | AJI: `0.3579` | Binary_PQ: `0.2476`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #8: testA_15](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_15_panel.png)

9. `testB_1` — Dice: `0.4930` | IoU: `0.3271` | AJI: `0.3271` | Binary_PQ: `0.2531`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #9: testB_1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png)

10. `testA_59` — Dice: `0.9456` | IoU: `0.8968` | AJI: `0.3296` | Binary_PQ: `0.2576`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr glas Worst 10 #10: testA_59](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_59_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8423` | IoU: `0.7275` | AJI: `0.6504` | Binary_PQ: `0.6621`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #1: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8370` | IoU: `0.7196` | AJI: `0.6888` | Binary_PQ: `0.6584`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8271` | IoU: `0.7052` | AJI: `0.6618` | Binary_PQ: `0.6442`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #3: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

4. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8586` | IoU: `0.7522` | AJI: `0.6394` | Binary_PQ: `0.6196`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #4: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

5. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8208` | IoU: `0.6961` | AJI: `0.6352` | Binary_PQ: `0.6195`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #5: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

6. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.7903` | IoU: `0.6533` | AJI: `0.6071` | Binary_PQ: `0.6173`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #6: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

7. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8138` | IoU: `0.6861` | AJI: `0.6273` | Binary_PQ: `0.6044`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Best 7 #7: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

**Worst 7**

1. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.6617` | IoU: `0.4945` | AJI: `0.4787` | Binary_PQ: `0.4266`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #1: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

2. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.7684` | IoU: `0.6239` | AJI: `0.5311` | Binary_PQ: `0.5008`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #2: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.7611` | IoU: `0.6144` | AJI: `0.5367` | Binary_PQ: `0.5119`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.7434` | IoU: `0.5917` | AJI: `0.5741` | Binary_PQ: `0.5164`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #4: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

5. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8046` | IoU: `0.6731` | AJI: `0.6042` | Binary_PQ: `0.5787`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #5: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

6. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.8090` | IoU: `0.6793` | AJI: `0.6232` | Binary_PQ: `0.5961`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #6: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

7. `TCGA-69-7764-01A-01-TS1` — Dice: `0.8023` | IoU: `0.6698` | AJI: `0.6238` | Binary_PQ: `0.5961`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monuseg Worst 7 #7: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_11_11_1` — Dice: `0.8830` | IoU: `0.7905` | AJI: `0.7242` | Binary_PQ: `0.7123`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #1: Slide_11_11_1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png)

2. `Slide_09_09_1` — Dice: `0.8502` | IoU: `0.7395` | AJI: `0.7094` | Binary_PQ: `0.6827`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #2: Slide_09_09_1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png)

3. `Slide_04_04_1` — Dice: `0.8750` | IoU: `0.7778` | AJI: `0.6659` | Binary_PQ: `0.6496`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #3: Slide_04_04_1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png)

4. `Slide_03_03_2` — Dice: `0.7961` | IoU: `0.6613` | AJI: `0.6414` | Binary_PQ: `0.6450`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #4: Slide_03_03_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_2_panel.png)

5. `Slide_09_09_5` — Dice: `0.8133` | IoU: `0.6854` | AJI: `0.6850` | Binary_PQ: `0.6404`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #5: Slide_09_09_5](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_5_panel.png)

6. `Slide_02_02_3` — Dice: `0.8370` | IoU: `0.7198` | AJI: `0.6533` | Binary_PQ: `0.6356`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #6: Slide_02_02_3](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_3_panel.png)

7. `Slide_09_09_3` — Dice: `0.7844` | IoU: `0.6453` | AJI: `0.6453` | Binary_PQ: `0.6341`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #7: Slide_09_09_3](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_3_panel.png)

8. `Slide_01_01_2` — Dice: `0.8778` | IoU: `0.7822` | AJI: `0.5709` | Binary_PQ: `0.6278`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #8: Slide_01_01_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png)

9. `Slide_08_08_1` — Dice: `0.7897` | IoU: `0.6525` | AJI: `0.5689` | Binary_PQ: `0.6240`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #9: Slide_08_08_1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_08_08_1_panel.png)

10. `Slide_09_09_2` — Dice: `0.8114` | IoU: `0.6826` | AJI: `0.6575` | Binary_PQ: `0.6222`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Best 10 #10: Slide_09_09_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_2_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.3261` | IoU: `0.1948` | AJI: `0.1948` | Binary_PQ: `0.0000`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_10_10_4` — Dice: `0.3444` | IoU: `0.2081` | AJI: `0.1377` | Binary_PQ: `0.1146`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #2: Slide_10_10_4](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png)

3. `Slide_04_04_3` — Dice: `0.4457` | IoU: `0.2868` | AJI: `0.2868` | Binary_PQ: `0.1327`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #3: Slide_04_04_3](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png)

4. `Slide_06_06_3` — Dice: `0.4294` | IoU: `0.2734` | AJI: `0.2445` | Binary_PQ: `0.1973`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #4: Slide_06_06_3](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png)

5. `Slide_01_01_5` — Dice: `0.3700` | IoU: `0.2270` | AJI: `0.2270` | Binary_PQ: `0.2780`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #5: Slide_01_01_5](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png)

6. `Slide_06_06_2` — Dice: `0.6578` | IoU: `0.4901` | AJI: `0.4256` | Binary_PQ: `0.3373`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #6: Slide_06_06_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_2_panel.png)

7. `Slide_03_03_4` — Dice: `0.4770` | IoU: `0.3132` | AJI: `0.3132` | Binary_PQ: `0.3804`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #7: Slide_03_03_4](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_4_panel.png)

8. `Slide_04_04_5` — Dice: `0.6308` | IoU: `0.4607` | AJI: `0.4607` | Binary_PQ: `0.3877`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #8: Slide_04_04_5](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png)

9. `Slide_04_04_6` — Dice: `0.6082` | IoU: `0.4370` | AJI: `0.4206` | Binary_PQ: `0.4093`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #9: Slide_04_04_6](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_6_panel.png)

10. `Slide_11_11_3` — Dice: `0.6904` | IoU: `0.5272` | AJI: `0.4266` | Binary_PQ: `0.4248`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr tnbc Worst 10 #10: Slide_11_11_3](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_3_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9328` | IoU: `0.8741` | AJI: `0.8741` | Binary_PQ: `0.8727` | Class_PQ: `0.8727`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #1: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4` — Official Dice: `0.9202` | IoU: `0.8523` | AJI: `0.8523` | Binary_PQ: `0.8446` | Class_PQ: `0.8446`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #2: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.9065` | IoU: `0.8291` | AJI: `0.8232` | Binary_PQ: `0.8239` | Class_PQ: `0.8239`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002` — Official Dice: `0.9007` | IoU: `0.8193` | AJI: `0.8193` | Binary_PQ: `0.8171` | Class_PQ: `0.8171`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #4: TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png)

5. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9107` | IoU: `0.8360` | AJI: `0.8332` | Binary_PQ: `0.8118` | Class_PQ: `0.8118`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #5: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

6. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.8913` | IoU: `0.8040` | AJI: `0.8040` | Binary_PQ: `0.8088` | Class_PQ: `0.8088`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #6: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

7. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8797` | IoU: `0.7853` | AJI: `0.7345` | Binary_PQ: `0.7188` | Class_PQ: `0.8047`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #7: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

8. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.8981` | IoU: `0.8150` | AJI: `0.8150` | Binary_PQ: `0.8013` | Class_PQ: `0.8013`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #8: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

9. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001` — Official Dice: `0.9005` | IoU: `0.8190` | AJI: `0.7783` | Binary_PQ: `0.7888` | Class_PQ: `0.7888`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #9: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png)

10. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.8942` | IoU: `0.8087` | AJI: `0.8084` | Binary_PQ: `0.7878` | Class_PQ: `0.7878`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Best 10 #10: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

**Worst 10**

1. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3` — Official Dice: `0.4614` | IoU: `0.2999` | AJI: `0.2896` | Binary_PQ: `0.2801` | Class_PQ: `0.0000`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #1: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png)

2. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8810` | IoU: `0.7872` | AJI: `0.7863` | Binary_PQ: `0.7064` | Class_PQ: `0.0000`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #2: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.6342` | IoU: `0.4643` | AJI: `0.3106` | Binary_PQ: `0.1213` | Class_PQ: `0.0544`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #3: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

4. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2` — Official Dice: `0.8968` | IoU: `0.8130` | AJI: `0.5782` | Binary_PQ: `0.3776` | Class_PQ: `0.0924`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #4: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png)

5. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002` — Official Dice: `0.3605` | IoU: `0.2199` | AJI: `0.1820` | Binary_PQ: `0.2157` | Class_PQ: `0.1048`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #5: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png)

6. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.8355` | IoU: `0.7175` | AJI: `0.7051` | Binary_PQ: `0.6718` | Class_PQ: `0.1666`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #6: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

7. `TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001` — Official Dice: `0.7608` | IoU: `0.6140` | AJI: `0.5954` | Binary_PQ: `0.4957` | Class_PQ: `0.1695`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #7: TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001_monusac_panel.png)

8. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6` — Official Dice: `0.8486` | IoU: `0.7370` | AJI: `0.6173` | Binary_PQ: `0.6165` | Class_PQ: `0.1857`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #8: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png)

9. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1` — Official Dice: `0.8582` | IoU: `0.7517` | AJI: `0.6432` | Binary_PQ: `0.6224` | Class_PQ: `0.2072`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #9: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png)

10. `TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003` — Official Dice: `0.8559` | IoU: `0.7481` | AJI: `0.6750` | Binary_PQ: `0.6668` | Class_PQ: `0.2221`

![mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr monusac Worst 10 #10: TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003](eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003_monusac_panel.png)

---

### 16. `mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr`
Summary PQ — GLaS: `0.5109` · MoNuSeg: `0.6073` · TNBC: `0.5236` · MoNuSAC Official Binary_PQ: `0.6790` · MoNuSAC Official Class_PQ: `0.5402`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `testA_35` — Dice: `0.9716` | IoU: `0.9447` | AJI: `0.9447` | Binary_PQ: `0.9147`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #1: testA_35](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_35_panel.png)

2. `testA_50` — Dice: `0.9495` | IoU: `0.9038` | AJI: `0.9038` | Binary_PQ: `0.8967`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #2: testA_50](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_50_panel.png)

3. `testA_52` — Dice: `0.9651` | IoU: `0.9325` | AJI: `0.8480` | Binary_PQ: `0.8649`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #3: testA_52](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_52_panel.png)

4. `testA_56` — Dice: `0.9592` | IoU: `0.9216` | AJI: `0.9216` | Binary_PQ: `0.8536`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #4: testA_56](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_56_panel.png)

5. `testA_53` — Dice: `0.9278` | IoU: `0.8654` | AJI: `0.8654` | Binary_PQ: `0.8497`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #5: testA_53](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_53_panel.png)

6. `testA_36` — Dice: `0.9573` | IoU: `0.9180` | AJI: `0.9180` | Binary_PQ: `0.8410`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #6: testA_36](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_36_panel.png)

7. `testA_58` — Dice: `0.9637` | IoU: `0.9299` | AJI: `0.8531` | Binary_PQ: `0.8093`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #7: testA_58](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_58_panel.png)

8. `testA_30` — Dice: `0.9563` | IoU: `0.9163` | AJI: `0.8492` | Binary_PQ: `0.7908`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #8: testA_30](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_30_panel.png)

9. `testA_47` — Dice: `0.9516` | IoU: `0.9077` | AJI: `0.5780` | Binary_PQ: `0.7895`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #9: testA_47](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_47_panel.png)

10. `testB_5` — Dice: `0.9565` | IoU: `0.9166` | AJI: `0.6230` | Binary_PQ: `0.7846`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Best 10 #10: testB_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_5_panel.png)

**Worst 10**

1. `testB_9` — Dice: `0.7555` | IoU: `0.6071` | AJI: `0.0795` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #1: testB_9](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_9_panel.png)

2. `testB_16` — Dice: `0.7537` | IoU: `0.6047` | AJI: `0.0994` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #2: testB_16](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_16_panel.png)

3. `testB_14` — Dice: `0.6307` | IoU: `0.4606` | AJI: `0.2663` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #3: testB_14](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_14_panel.png)

4. `testB_1` — Dice: `0.7243` | IoU: `0.5678` | AJI: `0.2562` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #4: testB_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_1_panel.png)

5. `testA_14` — Dice: `0.7316` | IoU: `0.5768` | AJI: `0.2082` | Binary_PQ: `0.0829`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #5: testA_14](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_14_panel.png)

6. `testA_1` — Dice: `0.8561` | IoU: `0.7484` | AJI: `0.1165` | Binary_PQ: `0.0997`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #6: testA_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_1_panel.png)

7. `testB_12` — Dice: `0.8688` | IoU: `0.7680` | AJI: `0.1614` | Binary_PQ: `0.1132`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #7: testB_12](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_12_panel.png)

8. `testA_12` — Dice: `0.9225` | IoU: `0.8562` | AJI: `0.1500` | Binary_PQ: `0.1460`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #8: testA_12](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_12_panel.png)

9. `testA_22` — Dice: `0.8527` | IoU: `0.7432` | AJI: `0.1297` | Binary_PQ: `0.1529`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #9: testA_22](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_22_panel.png)

10. `testA_51` — Dice: `0.9038` | IoU: `0.8245` | AJI: `0.4799` | Binary_PQ: `0.1654`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr glas Worst 10 #10: testA_51](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_51_panel.png)

#### MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

**Best 7**

1. `TCGA-44-2665-01B-06-BS6` — Dice: `0.8601` | IoU: `0.7545` | AJI: `0.6674` | Binary_PQ: `0.6819`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Best 7 #1: TCGA-44-2665-01B-06-BS6](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png)

2. `TCGA-IZ-8196-01A-01-BS1` — Dice: `0.8403` | IoU: `0.7245` | AJI: `0.6739` | Binary_PQ: `0.6684`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Best 7 #2: TCGA-IZ-8196-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png)

3. `TCGA-ZF-A9R5-01A-01-TS1` — Dice: `0.8558` | IoU: `0.7480` | AJI: `0.6637` | Binary_PQ: `0.6543`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Best 7 #3: TCGA-ZF-A9R5-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png)

4. `TCGA-EJ-A46H-01A-03-TSC` — Dice: `0.8306` | IoU: `0.7103` | AJI: `0.6565` | Binary_PQ: `0.6509`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Best 7 #4: TCGA-EJ-A46H-01A-03-TSC](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png)

5. `TCGA-GL-6846-01A-01-BS1` — Dice: `0.8275` | IoU: `0.7058` | AJI: `0.6354` | Binary_PQ: `0.6290`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Best 7 #5: TCGA-GL-6846-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png)

6. `TCGA-HT-8564-01Z-00-DX1` — Dice: `0.8282` | IoU: `0.7068` | AJI: `0.6721` | Binary_PQ: `0.6262`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Best 7 #6: TCGA-HT-8564-01Z-00-DX1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png)

7. `TCGA-CU-A0YN-01A-02-BSB` — Dice: `0.8028` | IoU: `0.6705` | AJI: `0.6152` | Binary_PQ: `0.6257`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Best 7 #7: TCGA-CU-A0YN-01A-02-BSB](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png)

**Worst 7**

1. `TCGA-AO-A0J2-01A-01-BSA` — Dice: `0.7907` | IoU: `0.6539` | AJI: `0.4998` | Binary_PQ: `0.5079`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Worst 7 #1: TCGA-AO-A0J2-01A-01-BSA](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png)

2. `TCGA-AC-A2FO-01A-01-TS1` — Dice: `0.7744` | IoU: `0.6318` | AJI: `0.5420` | Binary_PQ: `0.5260`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Worst 7 #2: TCGA-AC-A2FO-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png)

3. `TCGA-A6-6782-01A-01-BS1` — Dice: `0.7883` | IoU: `0.6506` | AJI: `0.5528` | Binary_PQ: `0.5629`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Worst 7 #3: TCGA-A6-6782-01A-01-BS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png)

4. `TCGA-2Z-A9J9-01A-01-TS1` — Dice: `0.7925` | IoU: `0.6563` | AJI: `0.5800` | Binary_PQ: `0.5666`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Worst 7 #4: TCGA-2Z-A9J9-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png)

5. `TCGA-69-7764-01A-01-TS1` — Dice: `0.7884` | IoU: `0.6507` | AJI: `0.5923` | Binary_PQ: `0.5852`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Worst 7 #5: TCGA-69-7764-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png)

6. `TCGA-FG-A4MU-01B-01-TS1` — Dice: `0.8503` | IoU: `0.7396` | AJI: `0.6324` | Binary_PQ: `0.6081`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Worst 7 #6: TCGA-FG-A4MU-01B-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png)

7. `TCGA-HC-7209-01A-01-TS1` — Dice: `0.8189` | IoU: `0.6934` | AJI: `0.5923` | Binary_PQ: `0.6084`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monuseg Worst 7 #7: TCGA-HC-7209-01A-01-TS1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png)

#### TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

**Best 10**

1. `Slide_11_11_1` — Dice: `0.8845` | IoU: `0.7930` | AJI: `0.7261` | Binary_PQ: `0.7136`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #1: Slide_11_11_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_11_11_1_panel.png)

2. `Slide_04_04_1` — Dice: `0.8883` | IoU: `0.7990` | AJI: `0.6739` | Binary_PQ: `0.6840`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #2: Slide_04_04_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_1_panel.png)

3. `Slide_01_01_4` — Dice: `0.8648` | IoU: `0.7619` | AJI: `0.7219` | Binary_PQ: `0.6827`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #3: Slide_01_01_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_4_panel.png)

4. `Slide_03_03_1` — Dice: `0.8207` | IoU: `0.6959` | AJI: `0.6821` | Binary_PQ: `0.6787`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #4: Slide_03_03_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_1_panel.png)

5. `Slide_09_09_1` — Dice: `0.8510` | IoU: `0.7406` | AJI: `0.6830` | Binary_PQ: `0.6730`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #5: Slide_09_09_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_1_panel.png)

6. `Slide_08_08_1` — Dice: `0.8421` | IoU: `0.7273` | AJI: `0.6396` | Binary_PQ: `0.6640`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #6: Slide_08_08_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_08_08_1_panel.png)

7. `Slide_03_03_2` — Dice: `0.8298` | IoU: `0.7091` | AJI: `0.7070` | Binary_PQ: `0.6602`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #7: Slide_03_03_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_2_panel.png)

8. `Slide_08_08_2` — Dice: `0.8221` | IoU: `0.6979` | AJI: `0.6757` | Binary_PQ: `0.6580`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #8: Slide_08_08_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_08_08_2_panel.png)

9. `Slide_07_07_1` — Dice: `0.8331` | IoU: `0.7140` | AJI: `0.6550` | Binary_PQ: `0.6503`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #9: Slide_07_07_1](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_07_07_1_panel.png)

10. `Slide_07_07_2` — Dice: `0.8194` | IoU: `0.6941` | AJI: `0.6653` | Binary_PQ: `0.6463`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Best 10 #10: Slide_07_07_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_07_07_2_panel.png)

**Worst 10**

1. `Slide_09_09_6` — Dice: `0.0660` | IoU: `0.0341` | AJI: `0.0341` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #1: Slide_09_09_6](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_6_panel.png)

2. `Slide_04_04_3` — Dice: `0.1143` | IoU: `0.0606` | AJI: `0.0606` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #2: Slide_04_04_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_3_panel.png)

3. `Slide_04_04_2` — Dice: `0.1901` | IoU: `0.1050` | AJI: `0.1050` | Binary_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #3: Slide_04_04_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_2_panel.png)

4. `Slide_04_04_5` — Dice: `0.3102` | IoU: `0.1836` | AJI: `0.1836` | Binary_PQ: `0.1016`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #4: Slide_04_04_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_5_panel.png)

5. `Slide_01_01_5` — Dice: `0.2828` | IoU: `0.1647` | AJI: `0.1581` | Binary_PQ: `0.1686`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #5: Slide_01_01_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_5_panel.png)

6. `Slide_06_06_3` — Dice: `0.4999` | IoU: `0.3333` | AJI: `0.3085` | Binary_PQ: `0.3042`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #6: Slide_06_06_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_06_06_3_panel.png)

7. `Slide_04_04_7` — Dice: `0.4339` | IoU: `0.2771` | AJI: `0.1942` | Binary_PQ: `0.3251`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #7: Slide_04_04_7](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_7_panel.png)

8. `Slide_10_10_4` — Dice: `0.5801` | IoU: `0.4085` | AJI: `0.4085` | Binary_PQ: `0.4244`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #8: Slide_10_10_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_10_10_4_panel.png)

9. `Slide_03_03_4` — Dice: `0.6095` | IoU: `0.4384` | AJI: `0.4384` | Binary_PQ: `0.4567`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #9: Slide_03_03_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_4_panel.png)

10. `Slide_11_11_3` — Dice: `0.7466` | IoU: `0.5957` | AJI: `0.5107` | Binary_PQ: `0.4674`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr tnbc Worst 10 #10: Slide_11_11_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_11_11_3_panel.png)

#### MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

**Best 10**

1. `TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003` — Official Dice: `0.9125` | IoU: `0.8390` | AJI: `0.8390` | Binary_PQ: `0.8384` | Class_PQ: `0.8384`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #1: TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png)

2. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5` — Official Dice: `0.9031` | IoU: `0.8233` | AJI: `0.8233` | Binary_PQ: `0.8315` | Class_PQ: `0.8315`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #2: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2` — Official Dice: `0.8991` | IoU: `0.8166` | AJI: `0.8166` | Binary_PQ: `0.8245` | Class_PQ: `0.8245`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png)

4. `TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5` — Official Dice: `0.9059` | IoU: `0.8279` | AJI: `0.8270` | Binary_PQ: `0.8106` | Class_PQ: `0.8223`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #4: TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png)

5. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004` — Official Dice: `0.9037` | IoU: `0.8244` | AJI: `0.8206` | Binary_PQ: `0.8119` | Class_PQ: `0.8119`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #5: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png)

6. `TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4` — Official Dice: `0.8820` | IoU: `0.7888` | AJI: `0.7888` | Binary_PQ: `0.8072` | Class_PQ: `0.8072`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #6: TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png)

7. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2` — Official Dice: `0.9004` | IoU: `0.8189` | AJI: `0.8172` | Binary_PQ: `0.8056` | Class_PQ: `0.8056`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #7: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png)

8. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2` — Official Dice: `0.8821` | IoU: `0.7891` | AJI: `0.7289` | Binary_PQ: `0.7406` | Class_PQ: `0.7929`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #8: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png)

9. `TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001` — Official Dice: `0.8908` | IoU: `0.8031` | AJI: `0.7663` | Binary_PQ: `0.7659` | Class_PQ: `0.7659`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #9: TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png)

10. `TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6` — Official Dice: `0.9071` | IoU: `0.8300` | AJI: `0.8300` | Binary_PQ: `0.7673` | Class_PQ: `0.7537`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Best 10 #10: TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6_monusac_panel.png)

**Worst 10**

1. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4` — Official Dice: `0.9193` | IoU: `0.8506` | AJI: `0.8506` | Binary_PQ: `0.8483` | Class_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #1: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png)

2. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4` — Official Dice: `0.8760` | IoU: `0.7794` | AJI: `0.7527` | Binary_PQ: `0.6963` | Class_PQ: `0.0000`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #2: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png)

3. `TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3` — Official Dice: `0.8582` | IoU: `0.7517` | AJI: `0.7402` | Binary_PQ: `0.7031` | Class_PQ: `0.0391`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #3: TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3_monusac_panel.png)

4. `TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004` — Official Dice: `0.6264` | IoU: `0.4560` | AJI: `0.3274` | Binary_PQ: `0.0760` | Class_PQ: `0.0419`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #4: TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png)

5. `TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5` — Official Dice: `0.9145` | IoU: `0.8425` | AJI: `0.8425` | Binary_PQ: `0.8423` | Class_PQ: `0.0914`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #5: TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png)

6. `TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2` — Official Dice: `0.8872` | IoU: `0.7973` | AJI: `0.7949` | Binary_PQ: `0.7530` | Class_PQ: `0.1162`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #6: TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png)

7. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3` — Official Dice: `0.6594` | IoU: `0.4918` | AJI: `0.4366` | Binary_PQ: `0.1481` | Class_PQ: `0.1276`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #7: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png)

8. `TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3` — Official Dice: `0.8335` | IoU: `0.7146` | AJI: `0.7140` | Binary_PQ: `0.5980` | Class_PQ: `0.1300`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #8: TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png)

9. `TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2` — Official Dice: `0.6828` | IoU: `0.5183` | AJI: `0.3881` | Binary_PQ: `0.6138` | Class_PQ: `0.1613`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #9: TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png)

10. `TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5` — Official Dice: `0.9322` | IoU: `0.8729` | AJI: `0.8668` | Binary_PQ: `0.8671` | Class_PQ: `0.1760`

![mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr monusac Worst 10 #10: TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5](eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png)

