# Peren 2.0 — Automated Pear Orchard Pruning System

An intelligent computer vision pipeline for automated detection and pruning of pear orchard branches, combining 3D point cloud segmentation (LitePT), RGB+Depth semantic segmentation, stereo depth estimation, skeletonization, and rule-based cutting-point prediction.

---

## Overview

Peren 2.0 aims to:
- **Detect and segment** pear tree branch structures in orchard environments (4 classes: background, trunk, branch, pole/wire)
- **Estimate depth** using stereo and monocular fusion for 3D spatial understanding
- **Extract branch skeleton** topology from segmented point clouds
- **Predict optimal cutting points** for pruning operations using agronomic rules
- **Generate synthetic training data** to augment real-world datasets

## Success Criteria (MVP)

| Metric | Target |
|--------|--------|
| Branch segmentation mIoU | > 75% |
| Depth estimation MAE | < 10 mm |
| Cutting point accuracy | < 15 mm from expert annotations |
| End-to-end processing | < 5 s per tree |

---

## Project Structure

```
Peren/
├── config/                        # YAML configs for hyperparameters, paths, cameras
│   ├── config.yaml
│   ├── pipeline_config.yaml
│   └── secrets.yaml
├── config_loader.py
├── data/                          # Raw, processed, external, interim data (git-ignored)
│   ├── Combined_Depth/            # FoundationStereo depth maps (.npy + .png)
│   ├── Disparity_Maps_800x800/
│   ├── Peren_2/                   # Raw pear tree captures (ZED, IDS, Fuji)
│   │   ├── 1st_collection/
│   │   ├── ZED/
│   │   └── extracted/
│   └── raw/
│       ├── annotations/           # CVAT annotations (XML + masks + real images)
│       ├── stereo_pairs/
│       └── synthetic/
├── docs/                          # Architecture diagrams, API docs
│   ├── api.md
│   └── architecture.md
├── LitePT/                        # LitePT model repository (cloned)
│   ├── configs/
│   ├── datasets/
│   ├── demo_use.py
│   ├── engines/
│   ├── libs/
│   ├── litept/
│   ├── metrics/
│   ├── models/
│   ├── scripts/
│   ├── tools/
│   └── utils/
├── Pointcept/                     # Pointcept framework (for PTv3)
│   ├── configs/
│   ├── libs/
│   ├── pointcept/
│   ├── scripts/
│   └── tools/
├── pc-skeletor/                   # Point cloud skeletonization library
│   ├── pc_skeletor/
│   └── example_tree.py
├── sam2/                          # SAM2 for auto-labeling
│   ├── sam2/
│   ├── training/
│   └── tools/
├── RGB_Depth/                     # Plan B2: RGB+Depth 2D segmentation pipeline
│   ├── configs/
│   │   └── rgbd_config.yaml
│   ├── prepare_dataset.py
│   ├── dataset.py
│   ├── model.py / model2.py
│   ├── train.py / train2.py
│   ├── evaluate.py
│   ├── inference_3d.py
│   ├── inference_RGAN.py
│   ├── gan_model.py
│   └── ablation_rgb_only.py
├── scripts/                       # Pipeline scripts
│   ├── auto_label_sam.py
│   ├── Sam_finetune_pear.py
│   ├── preprocess_pipeline.py
│   ├── skeletonize.py
│   ├── skeleton_pruning.py
│   ├── extract_features.py
│   ├── pruning_rules.py
│   ├── segment_trunk_branch.py
│   ├── run_foundation_stereo.py
│   ├── reproject_overlay.py
│   ├── inspect_data.py
│   └── debug/
├── src/                           # Core source code (importable package)
│   ├── data/
│   │   ├── dataset.py
│   │   ├── ingest.py
│   │   ├── preprocess.py
│   │   └── __init__.py
│   ├── datapreprocess/            # PLY preprocessing utilities
│   │   ├── extract_svo.py
│   │   ├── preprocess.py
│   │   ├── preprocess_data.py
│   │   ├── ply_to_rgb.py
│   │   ├── diagnose_Color.py
│   │   ├── scan_inventory.py
│   │   └── quality_auditor.py
│   ├── features/
│   │   ├── build_features.py
│   │   └── __init__.py
│   ├── models/
│   │   ├── train.py
│   │   ├── predict.py
│   │   ├── evaluate.py
│   │   └── __init__.py
│   ├── deployment/
│   │   ├── app.py
│   │   └── deploy.sh
│   ├── utils/
│   │   ├── helpers.py
│   │   └── logging.py
│   ├── pipeline.py
│   ├── run_pipeline.py
│   └── __init__.py
├── models/                        # Saved model checkpoints (git-ignored)
│   ├── litept_v4/
│   ├── mask2former_rgbd/
│   ├── pointnet_3d/
│   ├── rgb_only/
│   ├── sam_weights/
│   ├── gan_weights/
│   ├── sam2.1_hiera_large.pt
│   └── model_metadata.yaml
├── output/                        # Pipeline outputs
│   ├── raw_pointclouds/
│   ├── preprocessed/
│   ├── 3d_segmentation/
│   ├── segmentation/
│   ├── skeletons/
│   ├── features/
│   ├── pruning/
│   ├── litept_results/
│   ├── pear_pseudo_labels/
│   ├── ids_test/
│   ├── pipeline_summary.json
│   ├── reconstruction_report.json
│   ├── preprocessing_report.json
│   ├── skeletonization_report.json
│   └── feature_extraction_report.json
├── reports/
│   ├── figures/
│   └── metrics.json
├── logs/
│   └── peren2_pipeline.log
├── wandb/                         # Experiment tracking
├── workflows/
│   └── airflow_dags/
│       └── peren2_dag.py
├── preview_views/
├── demo_output/
│   └── hops/
├── hops/                          # HOPS apple orchard dataset
│   └── demo_output/
│       └── pointcept_precomputed/
├── requirements.txt
├── setup_env.sh
├── install.sh
├── README.md
├── README_ptv3.md
├── Peren-Document.md
└── peren2.egg-info/
```

---

## Hardware

| Component | Spec |
|-----------|------|
| Cameras | 2× IDS U3-31R0CP-C-HQ (25MP, 5K, 20fps) |
| Stereo baseline | 150–200 mm |
| ZED Camera | ZED 2i (depth mode: NEURAL, AI-powered) |
| ZED Range | 0.5 – 3.5 m (clamped) |
| Illumination | LED bars (CRI > 90) |
| Compute | RTX 4090 workstation |

## Models

| Task | Candidate Models |
|------|-----------------|
| 3D Point cloud segmentation | **LitePT (CVPR 2026)**, Point Transformer V3 |
| RGB+Depth 2D segmentation | UNet++, DeepLabV3+, Mask2Former |
| Branch segmentation (2D) | Mask R-CNN, YOLOv8/v9, SAM |
| Panoptic segmentation | Panoptic FPN, Panoptic DeepLab |
| Depth estimation | FoundationStereo, MiDaS, Depth Anything |
| Cutting point detection | GNN + Vision Transformer |
| Auto-labeling | SAM2 |

---

## Environment Setup

### 1. Create Conda Environment

```bash
conda create -n pear python=3.10 -y
conda activate pear
```

### 2. Install Core Dependencies

```bash
# NumPy (must be installed FIRST — other packages depend on it)
pip install numpy

# PyTorch — check your CUDA version first: nvcc --version
# CUDA 12.x
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# CPU only
pip install torch torchvision

# Open3D (must be 0.17.0 for pc-skeletor compatibility)
pip install open3d==0.17.0

# Point cloud processing
pip install scipy scikit-learn

# Visualization
pip install matplotlib

# PLY file handling
pip install plyfile

# Progress bars
pip install tqdm

# Config and logging
pip install pyyaml pillow
```

### 3. Install ZED SDK Python Bindings (`pyzed`)

The `pyzed` package cannot be installed via standard `pip install`. It requires the ZED SDK to be installed on your system first.

```bash
# 1. Download and install the ZED SDK from:
#    https://www.stereolabs.com/developers/release/
#    (match your OS and CUDA version)

# 2. Activate your environment, then run:
python3 /usr/local/zed/get_python_api.py

# 3. Verify
python -c "import pyzed.sl as sl; print('ZED SDK version:', sl.Camera().get_sdk_version())"
```

### 4. Install LitePT (Point Transformer)

```bash
# Clone into project root
git clone https://github.com/prs-eth/LitePT.git

# Verify import works
python -c "
import sys
sys.path.insert(0, 'LitePT')
from models.litept.litept import LitePT
print('LitePT OK')
"
```

# Model LitePT

## Preparation

### Environment
- Create an environment and install pytorch and other required packages:
  ```shell
  git clone https://github.com/prs-eth/LitePT.git
  cd LitePT
  conda create -n litept python=3.10
  conda activate litept
  # install pytorch, adjusting the command to match your cuda version
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
  # install some other packages
  pip install -r requirements.txt
  # spconv (SparseUNet)
  pip install spconv-cu124
  # flash attention
  pip install git+https://github.com/Dao-AILab/flash-attention.git
  ```



- PointROPE. Modify the ```all_cuda_archs``` in ```libs/pointrope/setup.py``` to your GPU arch, e.g. 8.6: GeForce RTX 3090; 9.0: NVIDIA H100; more info: https://developer.nvidia.com/cuda/gpus
  ```shell
  nano LitePT/libs/pointrope/setup.py
    # Comment out 90, uncomment 86
  sed -i "s/    '-gencode', 'arch=compute_90,code=sm_90',/    # '-gencode', 'arch=compute_90,code=sm_90',/" LitePT/libs/pointrope/setup.py
  sed -i "s/    # '-gencode', 'arch=compute_86,code=sm_86'/    '-gencode', 'arch=compute_86,code=sm_86'/" LitePT/libs/pointrope/setup.py
  
  # Verify the change
  sed -n '/all_cuda_archs = \[/,/\]/p' LitePT/libs/pointrope/setup.py
  
  cd libs/pointrope
  python setup.py install
  cd ../..
  ```


### 5. Install Skeletonization Dependencies

```bash
# Step 1: mistree (install from GitHub — pip version has build issues)
pip install git+https://github.com/knaidoo29/mistree.git

# Step 2: pc-skeletor WITHOUT auto-resolving dependencies
pip install pc-skeletor --no-deps

# Step 3: remaining dependencies
pip install wget networkx

# Step 4: dgl (for pc-skeletor — CPU version)
pip install dgl -f https://data.dgl.ai/wheels/repo.html

# Verify
python -c "
import pc_skeletor
import open3d as o3d
import mistree
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree
import networkx as nx
print('All skeletonization dependencies OK')
print(f'  open3d : {o3d.__version__}')
print(f'  numpy  : {np.__version__}')
"
```

### 6. Install Training Dependencies

```bash
pip install addict einops tensorboard tensorboardx
```

### 7. Install RGB+Depth Pipeline Dependencies

```bash
pip install segmentation-models-pytorch
```

### 8. Install SAM2 (for Auto-Labeling)

```bash
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .
python -c "from sam2.build_sam import build_sam2; print('SAM2 OK')"
cd ..
```

---

## Point Transformer V3 (PTv3) — Full Installation

PTv3 requires additional dependencies beyond the base environment.

### System Dependencies

```bash
sudo apt update
sudo apt install -y build-essential python3-dev git ninja-build
# If using Python 3.12:
sudo apt install -y python3.12-dev
```

### Install PyTorch (CUDA 12.4 example)

```bash
conda install pytorch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 pytorch-cuda=12.4 -c pytorch -c nvidia -y
```

> For other versions, see: https://pytorch.org/get-started/previous-versions/

### Install Additional Python Dependencies

```bash
conda install h5py pyyaml -c anaconda -y
conda install sharedarray tensorboard tensorboardx yapf addict einops scipy plyfile termcolor timm -c conda-forge -y
```

> If `sharedarray` fails to build:
> ```bash
> CC=gcc CXX=g++ pip install sharedarray
> ```
> Or skip it — it's only used for shared-memory dataset caching and is not required to run PTv3.

### Install PyG (PyTorch Geometric) Libraries

**Option A — via conda (recommended):**

```bash
conda install pytorch-cluster pytorch-scatter pytorch-sparse -c pyg -y
pip install torch-geometric
```

**Option B — via pip with prebuilt wheels:**

```bash
pip install torch-scatter -f https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html
pip install torch-sparse -f https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html
pip install torch-cluster -f https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html
pip install torch-geometric
```

### Install spconv (Sparse Convolution)

```bash
# Match your CUDA version: cu114, cu118, cu121, cu124, or cu126
pip install spconv-cu124
```

> If your CUDA is newer (e.g., 12.8), use the closest lower version (`spconv-cu126`). Minor CUDA mismatches are safe.

### Clone Pointcept and Build pointops

```bash
git clone https://github.com/Pointcept/Pointcept.git
cd Pointcept

# Build the pointops CUDA extension (NOT pointops2 — that's for PTv2)
cd libs/pointops
python setup.py install
cd ../..
```

> If the build fails with `pyconfig.h: No such file`:
> ```bash
> cd libs/pointops
> CC=gcc CXX=g++ python setup.py install
> cd ../..
> ```
>
> If that also fails:
> ```bash
> conda install ninja -y
> conda install -c nvidia cuda-nvcc -y
> rm -rf build
> CC=gcc CXX=g++ python setup.py install
> ```
>
> Or:
> ```bash
> unset CUDA_HOME
> conda install -c nvidia cuda-nvcc -y
> which nvcc
> python setup.py install
> ```
>
> Additional requirements:
> ```bash
> pip install torchmetrics==0.11.4 transformers==4.36.2
> ```

### Install Flash Attention (Optional but Recommended)

Flash Attention is required for full PTv3 performance (large patch sizes, fp16 acceleration). Needs CUDA >= 11.6.

```bash
pip install flash-attn --no-build-isolation
```

> If installation fails, you can run PTv3 without it. Set in model config:
> ```yaml
> enable_flash: false
> enc_patch_size: 128   # reduce from default 1024
> dec_patch_size: 128
> ```
>
> Or install a prebuilt wheel:
> ```bash
> pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
> ```

### Install Optional Dependencies

```bash
pip install open3d                                        # Visualization
pip install ftfy regex tqdm                               # For CLIP
pip install git+https://github.com/openai/CLIP.git        # PPT multi-dataset training
pip install wandb                                         # Experiment tracking
pip install peft                                          # Parameter-efficient fine-tuning
```

---

## Full Verification

Run this to confirm everything is installed:

```bash
python -c "
import sys

checks = {
    'numpy':          'import numpy as np; print(np.__version__)',
    'torch':          'import torch; print(torch.__version__)',
    'open3d':         'import open3d as o3d; print(o3d.__version__)',
    'scipy':          'import scipy; print(scipy.__version__)',
    'sklearn':        'import sklearn; print(sklearn.__version__)',
    'matplotlib':     'import matplotlib; print(matplotlib.__version__)',
    'plyfile':        'import plyfile; print(plyfile.__version__)',
    'tqdm':           'import tqdm; print(tqdm.__version__)',
    'networkx':       'import networkx as nx; print(nx.__version__)',
    'pc_skeletor':    'import pc_skeletor; print(\"OK\")',
    'mistree':        'import mistree; print(\"OK\")',
    'pyzed':          'import pyzed.sl as sl; print(\"OK\")',
    'LitePT':         'import sys; sys.path.insert(0,\"LitePT\"); from models.litept.litept import LitePT; print(\"OK\")',
}

print('=' * 45)
print('  Peren Environment Check')
print('=' * 45)
for name, cmd in checks.items():
    try:
        exec(cmd)
        print(f'  OK  {name:<14}')
    except Exception as e:
        print(f'  ERR {name:<14} -- {e}')
print('=' * 45)
"
```

### PTv3-Specific Verification

```bash
python -c "
import torch
print(f'PyTorch:       {torch.__version__}')
print(f'CUDA:          {torch.version.cuda}')
print(f'GPU:           {torch.cuda.get_device_name(0)}')

import torch_scatter;  print('torch_scatter:  OK')
import torch_sparse;   print('torch_sparse:   OK')
import spconv;         print('spconv:         OK')
import pointops;       print('pointops:       OK')

try:
    import flash_attn; print('flash_attn:     OK')
except ImportError:
    print('flash_attn:     NOT INSTALLED (optional)')

print()
print('=== PTv3 environment is ready! ===')
"
```

---

## Pipeline Overview

The system has two parallel pipelines that converge at the pruning decision stage:

```
                         ┌─────────────────────────────────────────────┐
                         │        PIPELINE A: 3D Point Cloud           │
                         │              (Primary / LitePT)             │
                         └─────────────────────────────────────────────┘

  ZED 2i (.svo2)                    HOPS Dataset
       │                            (113 apple trees, 4 classes)
       ▼                                  │
  extract_svo.py                          │
       │                                  ▼
       ▼                          compute_train.py
  Raw .PLY files                  (precompute features)
       │                                  │
       ▼                                  ▼
  preprocess.py                   train_litept.py
  (voxel, SOR, ROR,              (pre-train on HOPS)
   crop, normals)                         │
       │                                  ▼
       ▼                          inference_litept.py
  Clean .PLY files ──────────────▶ (predict on pear scans)
       │                                  │
       ▼                                  ▼
  Active Learning                  Pseudo-labeled
  (correct in CloudCompare)        point clouds
       │                                  │
       ▼                                  ▼
  Fine-tuned model ◄──────────── train_litept.py (fine-tune)
       │
       ▼
  skeletonize.py ──▶ extract_features.py ──▶ pruning_rules.py
       │                    │                       │
       ▼                    ▼                       ▼
  Branch graph        Angle, diameter,       Cut/Keep map +
  (GraphML)           length, order          3D coordinates


                         ┌─────────────────────────────────────────────┐
                         │         PIPELINE B: RGB + Depth             │
                         │           (Plan B2 / 2D → 3D)              │
                         └─────────────────────────────────────────────┘

  IDS RGB Image (25MP) ────┐
                           ├──▶ RGBD (4-ch) ──▶ UNet++/DeepLabV3+ ──▶ 2D Mask
  FoundationStereo Depth ──┘                                             │
                                                                         ▼
                                          Depth + Mask ──▶ Back-project ──▶ 3D Labeled Point Cloud
```

---

## Quick Start — Pipeline A (3D / LitePT)

### Step 1: Extract SVO → PLY

```bash
source setup_env.sh
python src/datapreprocess/extract_svo.py
```

### Step 2: Clean Point Clouds

```bash
python src/datapreprocess/preprocess.py
```

### Step 3: Visualize (optional)

```bash
python src/datapreprocess/ply_to_rgb.py
```

### Step 4: Precompute Geometric Features

```bash
# Before training, images must be preprocessed with compute_train.py
# Output is .npy with geometric features (14 channels: XYZ + normals + height + PCA + RGB)
python src/datapreprocess/preprocess_data.py
```

### Step 5: Train LitePT on HOPS

```bash
# Direct arguments:
python PTV3/train_litept.py \
    --data-dir /home/student/Peren/hops/demo_output/pointcept_precomputed \
    --epochs 250 \
    --augment \
    --batch-size 4 \
    --num-points 64000 \
    --save-dir models/litept_v4

# Or using config (recommended):
python PTV3/train_litept.py --config config/pipeline_config.yaml --dataset hops

# ZED dataset:
python PTV3/train_litept.py --config config/pipeline_config.yaml --dataset zed

# Override with manual args:
python PTV3/train_litept.py \
    --config config/pipeline_config.yaml \
    --dataset hops \
    --num-points 64000 \
    --epochs 250
```

### Step 6: Pseudo-label Pear Scans

```bash
# Inference with HOPS-trained model:
python PTV3/inference_litept.py \
    --checkpoint models/litept_v4/best_model.pth \
    --input data/extracted_svo/svo1/preprocessed \
    --output output/pseudo_labels \
    --num-points 64000

# Or using config:
python PTV3/inference_litept.py \
    --config config/pipeline_config.yaml \
    --dataset zed
```

### Step 7: Fine-tune on Corrected Pear Data

```bash
python PTV3/train_litept.py \
    --data-dir hops/demo_output/pointcept_precomputed \
    --epochs 50 \
    --augment \
    --save-dir models/litept_pear
```

### Step 8: Skeletonization + Feature Extraction + Pruning

```bash
# Skeletonize segmented point clouds
python scripts/skeletonize.py --config config/pipeline_config.yaml

# Extract branch features (angle, diameter, length, order)
python scripts/extract_features.py --config config/pipeline_config.yaml

# Apply pruning rules (cut/keep decisions)
python scripts/pruning_rules.py --config config/pipeline_config.yaml
```

### Step 9: Inspect Results

```bash
# Inspect a single point cloud
python scripts/inspect_data.py --pointcloud output/preprocessed/depth_2_10.ply

# Visualize in 3D
python scripts/inspect_data.py --visualize output/preprocessed/depth_2_10.ply

# Segmentation check
python scripts/segment_trunk_branch.py \
    --pointcloud data/Peren_2_old/extracted/svo1/preprocessed/frame_00090.ply \
    --graph output/skeletons/frame_00090_graph.graphml \
    --output output/segmentation/
```

---

## Quick Start — Pipeline B (RGB+Depth / 2D → 3D)

### Requirements

- 61 annotated IDS images
- FoundationStereo depth maps
- Annotation masks as .png (class index per pixel, 0–5)

```bash
# 1. Convert CVAT annotations to masks
python RGB_Depth/cvat_to_masks.py \
    --xml ./data/raw/annotations/annotations.xml \
    --images ./data/raw/annotations/real_images/ \
    --output data/raw/annotations/mask \
    --preview

# 2. Prepare dataset
python RGB_Depth/prepare_dataset.py --config RGB_Depth/configs/rgbd_config.yaml

# 3. Train
python RGB_Depth/train.py --config RGB_Depth/configs/rgbd_config.yaml

# 4. Evaluate
python RGB_Depth/evaluate.py --model models/mask2former_rgbd/best_model.pth

# 5. Inference with 3D lifting (the novelty!)
python RGB_Depth/inference_3d.py \
    --model models/mask2former_rgbd/best_model.pth \
    --rgb path/to/image.png \
    --depth path/to/depth.npy
```

---

## Quick Start — PTv3 (Pointcept Framework)

```bash
# Train on HOPS:
python train_ptv3.py \
    --data-dir /home/student/Peren/hops/demo_output/pointcept \
    --epochs 100 \
    --augment \
    --batch-size 2 \
    --num-points 30000 \
    --model ptv3

# Pointcept native training (multi-GPU examples):
cd Pointcept

# ScanNet semantic segmentation (4 GPUs)
sh scripts/train.sh -g 4 -d scannet -c semseg-pt-v3m1-0-base -n semseg-pt-v3m1-0-base

# ScanNet200 (4 GPUs)
sh scripts/train.sh -g 4 -d scannet200 -c semseg-pt-v3m1-0-base -n semseg-pt-v3m1-0-base

# S3DIS Area5 — uses RPE (4 GPUs)
sh scripts/train.sh -g 4 -d s3dis -c semseg-pt-v3m1-0-rpe -n semseg-pt-v3m1-0-rpe

# nuScenes outdoor segmentation (4 GPUs)
sh scripts/train.sh -g 4 -d nuscenes -c semseg-pt-v3m1-0-base -n semseg-pt-v3m1-0-base

# PPT joint training: ScanNet + Structured3D (8 GPUs)
sh scripts/train.sh -g 8 -d scannet -c semseg-pt-v3m1-1-ppt-extreme -n semseg-pt-v3m1-1-ppt-extreme
```

### Using PTv3 as a Standalone Backbone

```bash
git clone https://github.com/Pointcept/PointTransformerV3.git
cp PointTransformerV3/model.py ${YOUR_PROJECT}/
cp -r PointTransformerV3/serialization ${YOUR_PROJECT}/
```

---

## Depth-to-3D Pipeline (Detailed)

This section covers the full preprocessing pipeline for converting stereo depth maps into clean, skeletonization-ready point clouds.

### Data Layout

Organize your data directory to match this structure:

```
data/
├── Combined_Depth/
│   ├── depth_2_1.npy      ← FoundationStereo depth maps (float32, meters)
│   ├── depth_2_1.png      ← Corresponding RGB/visualization images
│   ├── depth_2_2.npy
│   ├── depth_2_2.png
│   ├── ...
│   ├── depth_3_8.npy      ← Session 3 depth maps
│   └── depth_3_8.png
```

The pipeline auto-discovers files matching `{prefix}_{index}.npy` patterns.

If you also have ZED `.ply` files, place them in `output/raw_pointclouds/` and run with `--skip-depth` to go straight to preprocessing.

### Running the Full Pipeline

```bash
# 1. CRITICAL: Update camera intrinsics in config/pipeline_config.yaml
#    (see Camera Calibration section below)

# 2. Inspect your depth maps first
python scripts/inspect_data.py --scan-all ./data/Combined_Depth --prefix depth_2

# 3. Run the full pipeline
python scripts/peren_pipeline_old.py --config config/pipeline_config.yaml
```

### Pipeline Stages

**Stage 1: Depth → Point Cloud** (`scripts/depth_to_pointcloud.py`)
- Loads .npy depth maps
- Back-projects pixels to 3D using camera intrinsics
- Attaches RGB color from paired .png images
- Filters by depth range [0.3m, 3.0m]
- Outputs raw .ply point clouds

**Stage 2: Preprocessing** (`scripts/preprocess_pipeline.py`)
1. Statistical Outlier Removal — removes scattered noise
2. Voxel Downsampling (δ=2mm) — standardizes density
3. RANSAC Ground Removal — removes ground plane
4. Bounding Box Crop — isolates the tree
5. Radius Outlier Removal — second-pass cleanup
6. Normal Estimation — required for skeletonization

**Stage 3: Skeletonization** (`scripts/skeletonize.py`)
- Uses pc-skeletor (Laplacian-based contraction) or scipy-based MST skeleton
- Extracts 1D curve skeleton + NetworkX graph (.graphml)

**Stage 4: Feature Extraction** (`scripts/extract_features.py`)
- Per-branch: diameter, angle from trunk, branching order, segment length, direction

**Stage 5: Pruning Rules** (`scripts/pruning_rules.py`)
- Applies agronomic rules to classify branches as cut/keep
- Outputs 3D pruning map with exact cutting coordinates

### Output Structure

```
output/
├── raw_pointclouds/           ← Stage 1 output
│   ├── depth_2_10.ply
│   └── ...
├── preprocessed/              ← Stage 2 output (ready for skeletonization)
│   ├── depth_2_10.ply
│   └── ...
├── skeletons/                 ← Stage 3 output
│   ├── frame_00090_graph.graphml
│   └── ...
├── features/                  ← Stage 4 output
├── pruning/                   ← Stage 5 output (cut/keep decisions)
├── reconstruction_report.json
├── preprocessing_report.json
├── skeletonization_report.json
├── feature_extraction_report.json
└── pipeline_summary.json
```

---

## Camera Calibration (CRITICAL)

The depth-to-3D reconstruction requires accurate camera intrinsics. **The default values in the config are PLACEHOLDERS — you must replace them.**

You need:
- `focal_length_x`, `focal_length_y` — in pixels
- `principal_point_x`, `principal_point_y` — in pixels
- `baseline_m` — stereo baseline in meters

### Where to Find These Values

**For the IDS U3-31R0CP:**
1. Check if the supervisor has a calibration file from the stereo rig setup
2. Or run OpenCV stereo calibration with a checkerboard:
   ```python
   import cv2
   # Use cv2.stereoCalibrate() with checkerboard images
   # This gives you the camera matrix K and baseline T
   ```
3. The focal length in pixels = (focal_length_mm / pixel_size_mm).
   For a 25MP sensor (~5120×5120) with 8mm lens and ~3.45µm pixels:
   `fx = 8.0 / 0.00345 = 2319 pixels` (approximate!)

**For the ZED camera:**
- ZED SDK provides intrinsics automatically via `zed.get_camera_information()`
- Or check the .conf calibration file

### Depth Format

FoundationStereo typically outputs **disparity** maps. Check your .npy files:

```python
import numpy as np
d = np.load("depth_2_10.npy")
print(f"Shape: {d.shape}, Range: [{d[d>0].min():.2f}, {d.max():.2f}]")
```

- If values are in range 0.3–3.0 → likely **metric depth in meters** → set `depth_is_metric: true`
- If values are in range 10–500 → likely **disparity in pixels** → set `depth_is_metric: false`
  (depth will be computed as: `Z = focal_length × baseline / disparity`)

---

## SVO Extraction & Quality Pipeline

The `extract_svo.py` script serves as the primary data ingestion engine, converting raw ZED `.svo2` recordings into AI-ready 3D point clouds.

- **Script Location:** `src/datapreprocess/extract_svo.py`
- **Report Location:** `output_quality.csv` (Project Root)
- **Core Logic:**
    - **NEURAL Depth Mode:** Utilizes the AI-powered depth engine for high-precision branch and twig reconstruction.
    - **Depth Clamping:** Automatically restricts sensor range to **0.5m – 3.5m** to eliminate background noise and distant orchard rows.
- **Quality Threshold:**
    - **Status OK:** z_std < 0.8m (Validated threshold for complex pear tree architectures)
    - **Status NOISY:** z_std > 0.8m (Indicates excessive clutter, occlusion, or sensor interference)

```bash
source setup_env.sh
python src/datapreprocess/extract_svo.py
```

---

## Utilities

### PLY Metadata Inspector
Use the diagnostic script to check data integrity and color packing:
- **Path:** `src/datapreprocess/diagnose_Color.py`
- **Features:** Header auditing, coordinate range validation, and bit-unpacking for float-encoded RGB data.

### Automated Data Auditing
Generate 2D orthographic previews (Top, Front, Side views) for all collected point clouds to verify quality:
- **Path:** `src/datapreprocess/ply_to_rgb.py`
- **Features:** Recursively scans `data/` folders, applies denoising (Voxel/Radius/Statistical), and saves a `.png` preview inside a local `images_of_ply/` subfolder for every found PLY.

### Advanced Tree Preprocessing
Prepare raw ZED scans for deep learning by removing ground noise and calculating normals:
- **Script:** `src/datapreprocess/preprocess.py`
- **Tuning:** High-fidelity 1mm voxelization and calibrated ground cutoff.
- **Output:** Cleaned `.ply` files with normals in the `preprocessed/` subfolder.

### Spatial Inventory Auditor
Identifies unique trees within the preprocessed dataset by clustering scans based on their physical X–Z coordinates:
- **Script:** `src/datapreprocess/scan_inventory.py`
- **Purpose:** Identify multi-view captures of the same tree, audit point counts and timestamps, verify spatial distribution.
- **Logic:** Uses a distance threshold (default: 20cm) to determine if multiple scans belong to the same physical tree structure.

```bash
source setup_env.sh
python src/datapreprocess/scan_inventory.py
```

### Quality Control Report
- **Script:** `src/datapreprocess/quality_auditor.py`
- **Report Location:** `output_quality.csv`
- **Utility:** Use this CSV to filter out scans with a z_std (Noise) higher than 0.4m before moving data to the training pipeline.

---

## Preprocessing Tuning Guide

### If you're losing thin branches:
- Decrease `voxel_size_m` (try 0.001 instead of 0.002)
- Increase `sor_std_ratio` (try 7.0 instead of 5.0)
- Increase `ror_search_radius_m` (try 0.015)

### If you have too much noise:
- Decrease `sor_std_ratio` (try 3.0)
- Decrease `ror_min_neighbors` (try 3)
- Tighten the bounding box crop

### If ground plane removal fails:
- Adjust `ransac_distance_threshold_m` (larger = more aggressive)
- Check `ransac_normal_z_threshold` (0.7 = 45° from horizontal)
- If ground is sloped, you may need to lower the threshold

### If point cloud is too large for skeletonization:
- Increase `voxel_size_m` to 0.003 or 0.005
- Target: 30k–150k points per tree

---

```bash
# 1. Pre-train on BRANCH_v2 (101 pear trees — same species!)
python peren_pipeline.py --config config/config.yaml --dataset branch_v2 \
    --skip-inference --run-name "pretrain_branch_v2"

# 2. Fine-tune on HOPS (113 apple trees — more classes, bigger)
#    Set hops.training.pretrained_checkpoint: "models/litept_branch_v2/best_model.pth"
python peren_pipeline.py --config config/config.yaml --dataset hops \
    --skip-inference --run-name "finetune_hops"

# 3. Fine-tune on your ZED pear scans
#    Set zed.training.pretrained_checkpoint: "models/litept_v4/best_model.pth"
python peren_pipeline.py --config config/config.yaml --dataset zed \
    --run-name "finetune_zed_final"

# 4. Compare all experiments in MLflow:
mlflow ui --backend-store-uri mlruns

```

## Troubleshooting

### General Pipeline Issues

| Problem | Likely Cause | Fix |
|---------|-------------|-----|
| Zero points after reconstruction | Wrong depth format (disparity vs metric) | Check `depth_is_metric` in config |
| Points form flat plane, not 3D | Wrong focal length | Calibrate camera properly |
| Points are mirrored/flipped | Wrong principal point or axis convention | Adjust cx, cy; possibly negate X or Y |
| Ground not removed | Ground is not flat (mulch, grass) | Lower `ransac_distance_threshold_m` |
| All points removed | Bounding box too tight | Widen crop bounds or disable crop |
| Normals point wrong way | Camera origin assumption wrong | Try `normal_orient_to_camera: false` |

### PTv3 / Build Issues

| Problem | Solution |
|---------|----------|
| `pyconfig.h: No such file or directory` | `sudo apt install python3.X-dev` (match your Python version) and/or prefix builds with `CC=gcc CXX=g++` |
| `spconv-cu1XX` not found on PyPI | Use the closest available version (cu114, cu118, cu121, cu124, cu126) |
| `flash-attn` build fails | Skip it; set `enable_flash: false` in config |
| `sharedarray` build fails | `CC=gcc CXX=g++ pip install sharedarray` or skip it |
| `torch-scatter` version not found | Check available wheels at https://data.pyg.org/whl/ |
| CUDA out of memory | Reduce `batch_size`, `enc_patch_size`, `dec_patch_size` in config |

### Skeletonization Issues

| Problem | Solution |
|---------|----------|
| `pc_skeletor` import error: No module named `open3d.geometry` | Downgrade: `pip install open3d==0.17.0` |
| Segfault in `pc_skeletor.LBC` on large clouds | Use scipy-based MST skeleton instead (see `skeletonize.py`) |
| ZED Y-axis inverted in point cloud | Y-flip is applied automatically in `preprocess.py`: `if median_y < 0: points[:, 1] = -points[:, 1]` |
| `mistree==1.2.0` build fails | Install from GitHub: `pip install git+https://github.com/knaidoo29/mistree.git`, then `pip install pc-skeletor --no-deps` |

### Alternative mistree Install

```bash
pip install "numpy<2" setuptools
pip install mistree==1.2.0 --no-build-isolation
pip install "numpy>=2"
pip install mistree
```

### PyTorch / CUDA Memory

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### wandb Issues

```bash
wandb offline    # Run without internet
wandb disabled   # Disable entirely
```

---


## Using `src.pipeline` (Modular Invocation)

```bash
# Full pipeline via the src module
python -m src.pipeline --config config/config.yaml

# Individual stages
python -m src.data.ingest --config config/config.yaml
python -m src.data.preprocess --config config/config.yaml
python -m src.models.train --config config/config.yaml --task segmentation
python -m src.models.evaluate --config config/config.yaml
```

**BRANCH_v2 Dataset Integration Guide**

Add this section to your `config/config.yaml` under `datasets:` (after the `ids:` section):

```yaml
branch_v2:
  description: "BRANCH_v2 pear tree pruning dataset — 101 annotated point clouds (Dukić et al. 2024)"
  type: "labelled"
  citation: "Dukić et al. BRANCH - SST 2024, doi:10.1109/SST61991.2024.10755414"
  # Use the 5mm voxelized, normalized+centered variant (good balance of detail vs speed)
  data_dir: "data/branch_v2_precomputed"
  checkpoint_dir: "models/litept_branch_v2"
  # This dataset has 2-class labels (prune=1, keep=0)
  # The prepare_branch_v2.py script maps them to 4-class Peren labels:
  # trunk(1) via height heuristic, branch(2) for rest, prune_label preserved separately
  label_format: "binary_prune"
  training:
    epochs: 100
    batch_size: 4 # 101 clouds = more data, can use larger batch
    num_points: 16000
    lr: 0.0005
    augment: true
  inference:
    num_points: 16000
    tta: 4
    output_dir: "output/litept_branch_v2"
    checkpoint: "models/litept_branch_v2/best_model.pth"
```

---

**Step-by-Step Integration**

**Step 1: Download BRANCH_v2 dataset**
Download from the dataset repository (PUH storage). You need the `BRANCH_Prediction/` folder. Place it at:
`$PEREN_ROOT/data/BRANCH_v2/`

**Step 2: Convert to Peren .npy format**
Use the 5mm voxelized variant (00500) — good balance of detail and speed.
```bash
python src/datapreprocess/prepare_branch_v2.py \
    --input src/data/Branch_v2/BRANCH_Prediction/normalized_centered_voxelized_models_0.0025 \
    --output src/data/precomputed/branch_v2_precomputed_0.0025 \
    --compute-geo
```
*Note: This creates 101 `.npy` files with: `coord` (N,3), `color` (N,3), `normal` (N,3), `segment` (N,) [4-class], `prune_label` (N,) [original binary], `geo` (N,4).*

**Step 3: Add config section**
Paste the `branch_v2` section into `config/config.yaml` under `datasets:`.

**Step 4: Train**
```bash
python peren_pipeline.py --config config/config.yaml --dataset branch_v2
```
Or train only (no inference):
```bash
python peren_pipeline.py --config config/config.yaml --dataset branch_v2 --skip-inference
```
Or with custom hyperparameters:
```bash
python peren_pipeline.py --config config/config.yaml --dataset branch_v2 \
--epochs 200 --num-points 32000 --run-name "branch_v2_32k"
```

**Step 5: Pre-train on BRANCH_v2, then fine-tune on your pear data**
This is the recommended workflow:

1. **Pre-train on BRANCH_v2** (101 labeled pear trees):
   ```bash
   python peren_pipeline.py --config config/config.yaml --dataset branch_v2 \
   --skip-inference --run-name "pretrain_branch_v2"
   ```
2. **Fine-tune on your ZED pear scans** (update config first):
   In `config.yaml`, set `zed.training.pretrained_checkpoint` to: `"models/litept_branch_v2/best_model.pth"`.
   ```bash
   python peren_pipeline.py --config config/config.yaml --dataset zed \
   --run-name "finetune_zed_from_branch"
   ```
3. **Compare in MLflow:**
   ```bash
   mlflow ui --backend-store-uri mlruns
   ```

---

**Why BRANCH_v2 is Valuable for Your Project**

* 101 pear tree point clouds (vs your 59 HOPS apple trees)
* Binary prune/keep annotations from expert pruners
* Pre/post pruning scans allow learning what gets cut
* Voxelized variants at 2.5mm-20mm resolution
* Normalized + centered (matches your preprocessing)

**Transfer learning path:**
`BRANCH_v2 (101 pear)` → `HOPS (113 apple)` → `Your ZED scans (10-15 pear)`
*(Each step has more domain-specific data, each step fine-tunes from previous)*

---

## Tested Environment

| Component | Version |
|-----------|---------|
| OS | Ubuntu 22.04 |
| Python | 3.10 |
| CUDA | 12.8 |
| PyTorch | 2.5.0 |
| open3d | 0.17.0 |
| numpy | 2.2.6 |
| mistree | 2.0.0 |
| pc-skeletor | 1.0.0 |
| ZED SDK | 5.2.1 |
| spconv | cu124 |

---

## Acknowledgements

- NHL Stenden Professorship in Computer Vision & Data Science

---

<div align="center">

**Author:** Nirvana Fanaelahi
**Email:** forouzandeh.fanaelahi1@student.nhlstenden.com
**Supervisor:** Lucas Ramos

MSc Computer Vision — NHL Stenden University — 2026

</div>



