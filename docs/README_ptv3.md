# Peren 2.0 — Automated Pear Orchard Pruning System

An intelligent computer vision pipeline for automated detection and pruning of pear orchard branches, combining segmentation, depth estimation, synthetic data generation, and cutting-point prediction.

## Overview

Peren 2.0 aims to:
- **Detect and segment** pear tree branch structures in orchard environments
- **Estimate depth** using stereo and monocular fusion for 3D spatial understanding
- **Predict optimal cutting points** for pruning operations
- **Generate synthetic training data** to augment real-world datasets

## Project Structure

```
peren2/
├── config/             # YAML configs for hyperparameters, paths, cameras
├── data/               # Raw, processed, external, interim data (git-ignored)
├── docs/               # Architecture diagrams, API docs
├── src/                # Core source code
│   ├── data/           # Ingestion, preprocessing, stereo calibration
│   ├── features/       # Feature extraction (skeleton, graph)
│   ├── models/         # Train, predict, evaluate for each task
│   ├── deployment/     # FastAPI serving, deployment scripts
│   └── utils/          # Logging, helpers, visualization
├── tests/              # Unit and integration tests
├── models/             # Saved model checkpoints (git-ignored)
└── workflows/          # CI/CD, Airflow DAGs
```

## Quick Start

# 1. Point Transformer V3 (PTv3) — Installation Guide

## Prerequisites

- **OS:** Ubuntu 20.04+
- **GPU:** NVIDIA GPU with CUDA support
- **CUDA Toolkit:** 11.6+ (12.x recommended)
- **Python:** 3.8–3.12
- **Driver:** Compatible with your CUDA version

Check your setup:

```bash
nvidia-smi                # GPU + driver version
nvcc --version            # CUDA toolkit version
python3 --version         # Python version
```

---

## Step 1 — Install System Dependencies

```bash
sudo apt update
sudo apt install -y build-essential python3-dev git ninja-build
```

> **Note:** If using Python 3.12, make sure `python3.12-dev` is installed:
> ```bash
> sudo apt install -y python3.12-dev
> ```

---

## Step 2 — Create a Conda Environment

```bash
#conda create -n pointcept python=3.10 -y
#conda activate pointcept
conda install ninja -y
```

---

## Step 3 — Install PyTorch

Choose the version matching your CUDA. Example for **CUDA 12.4**:

```bash
conda install pytorch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 pytorch-cuda=12.4 -c pytorch -c nvidia -y
```

> For other versions, see: https://pytorch.org/get-started/previous-versions/

Verify:

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

---

## Step 4 — Install Python Dependencies

```bash
conda install h5py pyyaml -c anaconda -y
conda install sharedarray tensorboard tensorboardx yapf addict einops scipy plyfile termcolor timm -c conda-forge -y
```

> **If `sharedarray` fails to build** (common with mixed conda/venv setups):
> ```bash
> CC=gcc CXX=g++ pip install sharedarray
> ```
> Or skip it — it's only used for shared-memory dataset caching and is not required to run PTv3.

---

## Step 5 — Install PyG (PyTorch Geometric) Libraries

Replace `${TORCH_VERSION}` and `${CUDA_VERSION}` with your actual versions (e.g., `2.5.0` and `cu124`):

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

Verify:

```bash
python -c "import torch_scatter; import torch_sparse; import torch_cluster; print('PyG libs OK')"
```

---

## Step 6 — Install spconv (Sparse Convolution)

```bash
# Match your CUDA version: cu114, cu118, cu121, cu124, or cu126
pip install spconv-cu124
```

> Available versions: `spconv-cu114`, `spconv-cu118`, `spconv-cu121`, `spconv-cu124`, `spconv-cu126`.
> If your CUDA is newer (e.g., 12.8), use the closest lower version (`spconv-cu126`). Minor CUDA mismatches are safe — spconv does not depend on the PyTorch binary.

Verify:

```bash
python -c "import spconv; print('spconv OK')"
```

---

## Step 7 — Clone Pointcept and Build pointops

PTv3's training/inference code lives in the **Pointcept** repository:

```bash
git clone https://github.com/Pointcept/Pointcept.git
cd Pointcept

# Build the pointops CUDA extension (NOT pointops2 — that's for PTv2)
cd libs/pointops
python setup.py install
cd ../..
```

> **If the build fails with `pyconfig.h: No such file`**, the compiler can't find Python headers. Fix with:
> ```bash
> cd libs/pointops
> CC=gcc CXX=g++ python setup.py install
> cd ../..
> 
> **if fails
> conda install ninja -y
> conda install -c nvidia cuda-nvcc -y
> rm -rf build
>CC=gcc CXX=g++ python setup.py install
> or
> unset CUDA_HOME
> conda install -c nvidia cuda-nvcc -y
> which nvcc
> python setup.py install
> 
>pip install torchmetrics==0.11.4 transformers==4.36.2
> 
```

Verify:

```bash
python -c "import pointops; print('pointops OK')"
```

---

## Step 8 — Install Flash Attention (Optional but Recommended)

Flash Attention is required for full PTv3 performance (large patch sizes, fp16 acceleration). It needs CUDA ≥ 11.6.

```bash
pip install flash-attn --no-build-isolation
```

> **If installation fails:** You can run PTv3 without Flash Attention. Set these in the model config:
> ```yaml
> enable_flash: false
> enc_patch_size: 128   # reduce from default 1024
> dec_patch_size: 128   # reduce from default 1024
> ```
#or 
```bash
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

```

Verify:

```bash
python -c "import flash_attn; print('flash_attn OK')"
```

---

## Step 9 — (Optional) Install Additional Dependencies

```bash
# Open3D for visualization
pip install open3d

# CLIP for PPT (Point Prompt Training) multi-dataset joint training
pip install ftfy regex tqdm
pip install git+https://github.com/openai/CLIP.git

# wandb for experiment tracking
pip install wandb
```

---

## Step 10 — Final Verification

Run this to check everything at once:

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

Expected output:

```
PyTorch:       2.5.0
CUDA:          12.4
GPU:           NVIDIA GeForce RTX ...
torch_scatter:  OK
torch_sparse:   OK
spconv:         OK
pointops:       OK
flash_attn:     OK

=== PTv3 environment is ready! ===
```

```Bash
python train_ptv3.py --data-dir /home/student/Peren/hops/demo_output/hops/pointcept --epochs 100 --augment --batch-size 4

python train_ptv3.py --data-dir /home/student/Peren/hops/demo_output/pointcept --epochs 100 --augment --batch-size 2 --num-points 50000 --model ptv3

#if error
pip install peft
pip install wandb
#optinal
wandb offline
#or
wandb disabled
#check error
python -c "import sys; sys.path.insert(0, '../Pointcept'); import pointcept.models; from pointcept.models.point_transformer_v3.point_transformer_v3m1_base import PointTransformerV3"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```
python train_ptv3.py --data-dir /home/student/Peren/hops/demo_output/pointcept --epochs 100 --augment --batch-size 2 --num-points 30000 --model ptv3


---

## Quick Start — Training

### Data Preparation

Download and preprocess datasets following the [Pointcept Data Preparation guide](https://github.com/Pointcept/Pointcept#data-preparation).

Preprocessed datasets are also available from the authors:
https://huggingface.co/Pointcept

### Training Examples

```bash
cd Pointcept

# ScanNet semantic segmentation (4 GPUs)
sh scripts/train.sh -g 4 -d scannet -c semseg-pt-v3m1-0-base -n semseg-pt-v3m1-0-base

# ScanNet200 (4 GPUs)
sh scripts/train.sh -g 4 -d scannet200 -c semseg-pt-v3m1-0-base -n semseg-pt-v3m1-0-base

# S3DIS Area5 — uses RPE, example for disabling Flash Attention (4 GPUs)
sh scripts/train.sh -g 4 -d s3dis -c semseg-pt-v3m1-0-rpe -n semseg-pt-v3m1-0-rpe

# nuScenes outdoor segmentation (4 GPUs)
sh scripts/train.sh -g 4 -d nuscenes -c semseg-pt-v3m1-0-base -n semseg-pt-v3m1-0-base

# PPT joint training: ScanNet + Structured3D (8 GPUs)
sh scripts/train.sh -g 8 -d scannet -c semseg-pt-v3m1-1-ppt-extreme -n semseg-pt-v3m1-1-ppt-extreme
```

### Using PTv3 as a Standalone Backbone

If you want to use PTv3 in your own project without the full Pointcept framework:

```bash
git clone https://github.com/Pointcept/PointTransformerV3.git
cp PointTransformerV3/model.py ${YOUR_PROJECT}/
cp -r PointTransformerV3/serialization ${YOUR_PROJECT}/
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `pyconfig.h: No such file or directory` | `sudo apt install python3.X-dev` (match your Python version) and/or prefix builds with `CC=gcc CXX=g++` |
| `spconv-cu1XX` not found on PyPI | Use the closest available version (cu114, cu118, cu121, cu124, cu126) |
| `flash-attn` build fails | Skip it; set `enable_flash: false` in config |
| `sharedarray` build fails | `CC=gcc CXX=g++ pip install sharedarray` or skip it |
| `torch-scatter` version not found | Check available wheels at https://data.pyg.org/whl/ |
| CUDA out of memory | Reduce `batch_size`, `enc_patch_size`, `dec_patch_size` in config |

---

### 2. Configure
Edit `config/config.yaml` to set data paths, camera parameters, and training hyperparameters.

### 3. Run the pipeline
```bash
# Full pipeline
python -m src.pipeline --config config/config.yaml

# Individual stages
python -m src.data.ingest --config config/config.yaml
python -m src.data.preprocess --config config/config.yaml
python -m src.models.train --config config/config.yaml --task segmentation
python -m src.models.evaluate --config config/config.yaml
```

### 4. Launch data collection GUI
```bash
python -m src.data.collection_gui
```

## Hardware

| Component | Spec |
|-----------|------|
| Cameras | 2× IDS U3-31R0CP-C-HQ (25MP, 5K, 20fps) |
| Stereo baseline | 150–200 mm |
| Illumination | LED bars (CRI > 90) |
| Compute | RTX 4090 workstation |

## Models

| Task | Candidate Models |
|------|-----------------|
| Branch segmentation | Mask R-CNN, YOLOv8/v9, SAM |
| Panoptic segmentation | Panoptic FPN, Panoptic DeepLab |
| Depth estimation | FoundationStereo, MiDaS, Depth Anything |
| Cutting point detection | GNN + Vision Transformer |

## Success Criteria (MVP)

- Branch segmentation mIoU > 75%
- Depth estimation MAE < 10 mm
- Cutting point accuracy < 15 mm from expert annotations
- End-to-end processing < 5 s per tree

## Utilities

### PLY Metadata Inspector
use the diagnostic script to check data integrity and color packing:
* **Path:** `./datapreprocess/diagnose_Color.py`
* **Features:** Header auditing, coordinate range validation, and bit-unpacking for float-encoded RGB data.

### Automated Data Auditing
Generate 2D orthographic previews (Top, Front, Side views) for all collected point clouds to verify quality.
- **Path:** `./datapreprocess/ply_to_rgb.py`
- **Features:** Recursively scans `data/` folders, applies denoising (Voxel/Radius/Statistical), and saves a `.png` preview inside a local `images_of_ply/` subfolder for every found PLY.

### Advanced Tree Preprocessing
Prepare raw ZED scans for deep learning by removing ground noise and calculating normals.
- **Script:** `./datapreprocess/preprocess.py`
- **Tuning:** High-fidelity 1mm voxelization and calibrated ground cutoff.
- **Output:** Cleaned `.ply` files with normals in the `preprocessed/` subfolder.

## Dataset Utilities

### Spatial Inventory Auditor
This utility identifies unique trees within your preprocessed dataset by clustering scans based on their physical $X-Z$ coordinates.

* **Script:** `datapreprocess/scan_inventory.py`
* **Purpose:** * Identify multi-view captures of the same tree.
    * Audit point counts and timestamps across the dataset.
    * Verify spatial distribution of captured trees.
* **Usage:**
    ```bash
    # Ensure environment is loaded (optional but recommended)
    source setup_env.sh
    
    # Run the auditor
    python datapreprocess/scan_inventory.py
    ```
* **Logic:** Uses a distance threshold (default: 20cm) to determine if multiple scans belong to the same physical tree structure.

### Quality Control Report
The `quality_auditor.py` script generates a summary report for every batch run.
- **Report Location:** `datapreprocess/output_quality.csv`
- **Utility:** Use this CSV to filter out scans with a `z_std` (Noise) higher than 0.4m before moving data to the training pipeline.


### 1. SVO Extraction & Quality Pipeline
The `extract_svo.py` script serves as the primary data ingestion engine, converting raw ZED `.svo2` recordings into AI-ready 3D point clouds.

* **Script Location:** `datapreprocess/extract_svo.py`
* **Report Location:** `output_quality.csv` (Project Root)
* **Core Logic:**
  * **NEURAL Depth Mode:** Utilizes the AI-powered depth engine for high-precision branch and twig reconstruction.
  * **Depth Clamping:** Automatically restricts sensor range to **0.5m – 3.5m** to eliminate background noise and distant orchard rows.
* **Utility:** Use the generated CSV to filter frames based on the `z_std` (Depth Variance) metric.
  * **Status OK:** $z_{std} < 0.8\text{m}$ (Validated threshold for complex Pear Tree architectures).
  * **Status NOISY:** $z_{std} > 0.8\text{m}$ (Indicates excessive clutter, occlusion, or sensor interference).


* **Usage:**
    ```bash
    # Activate Peren 2.0 Environment
    source setup_env.sh
    
    # Run the batch extraction and audit
    python datapreprocess/extract_svo.py
    ```




##  Acknowledgements

- NHL Stenden Professorship in Computer Vision & Data Science
- ?

---

##  License

This project is developed as part of the HIT research project at NHL Stenden University of Applied Sciences.

---

<div align="center">

**Author:** Nirvana Fanaelahi  
**Email:** forouzandeh.fanaelahi1@student.nhlstenden.com  
**Supervisor:** Lucas Ramos

</div>