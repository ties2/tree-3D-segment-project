# Plan B2: RGB+Depth Semantic Segmentation with 3D Lifting

## Quick Start

```bash
# 1. Install dependencies
pip install segmentation-models-pytorch  # best option
pip install torch torchvision open3d pillow pyyaml

#chnage images to mask 
python RGB_Depth/cvat_to_masks.py     --xml ./data/raw/annotations/annotations.xml     --images ./data/raw/annotations/real_images/     --output data/raw/annotations/mask     --preview

# 2. Prepare dataset (needs RGB + depth + annotation masks)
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

## Pipeline

```
IDS RGB Image (25MP) ──┐
                       ├── RGBD (4-ch) → UNet++/DeepLabV3+ → 2D Mask
FoundationStereo Depth ┘                                       │
                                                                ↓
                                        Depth + Mask → Back-project → 3D Labeled Point Cloud
```

## Requirements

- 61 annotated IDS images 
- FoundationStereo depth maps 
- Annotation masks as .png (class index per pixel, 0-5)

## File Structure

```
RGB+Depth/
├── configs/
│   └── rgbd_config.yaml      ← All settings
├── prepare_dataset.py         ← Create train/val/test splits
├── dataset.py                 ← PyTorch dataset with augmentation
├── model.py                   ← RGBD model (UNet++/DeepLabV3+)
├── train.py                   ← Training loop
├── evaluate.py                ← mIoU, per-class metrics
├── inference_3d.py            ← 2D prediction → 3D point cloud
└── README.md                  ← This file
```
# SAM
### install sam
```bash
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .
python -c "from sam2.build_sam import build_sam2; print('SAM2 OK')"
```
# Train model and run inference for PTV3 or LitePT
### run train and 
```bash

#train
#note :  before training images preprocess with compute_train.py and output is npy with good inforamtion 
python train_litept.py     --data-dir /home/student/Peren/hops/demo_output/pointcept_precomputed     --epochs 250     --augment     --batch-size 4     --num-points 64000     --save-dir models/litept_v4
#inference
python inference_litept.py     --checkpoint models/litept_v4/best_model.pth     --input /home/student/Peren/hops/demo_output/pointcept/2021-10-08_0_-21.npy     --output output/litept_results/     --num-points 64000

#or new version using config

# HOPS — از config می‌خواند
python PTV3/train_litept.py --config config/pipeline_config.yaml --dataset hops

# ZED — همان script، dataset دیگر
python PTV3/train_litept.py --config config/pipeline_config.yaml --dataset zed

# Override دستی هنوز کار می‌کند:
python PTV3/train_litept.py \
    --config config/pipeline_config.yaml \
    --dataset hops \
    --num-points 64000 \  
    --epochs 250

# Inference با ZED:
python PTV3/inference_litept.py \
    --config config/pipeline_config.yaml \
    --dataset zed 
```

# README main content for roadmap ( install packages, preprocess, train model ,... for LitePT )
# step 1 ( install)

## Setup & Installation: ZED Python API (`pyzed`) 
### this is need for extract ply for svo script

The `pyzed` package cannot be installed via a standard `pip install`. It requires the ZED SDK to be installed on your system first.

**1. Install the ZED SDK**
Download and install the [ZED SDK](https://www.stereolabs.com/developers/release/) matching your OS and CUDA version.

**2. Install the Python Wrapper**
Activate your virtual environment (e.g., `conda activate myenv` or `source venv/bin/activate`), then run the automated installation script provided by the ZED SDK:

* **Linux (Ubuntu):**
  ```bash
  python3 /usr/local/zed/get_python_api.py

* verify
```
python -c "import pyzed.sl as sl; print('ZED SDK version:', sl.Camera().get_sdk_version())"
```