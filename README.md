# Peren 2.0 — Automated Pear Orchard Pruning System

<<<<<<< HEAD
## Quick Start
=======
Peren 2.0 is an intelligent vision system designed to analyze pear trees and determine optimal pruning cuts. It takes in 3D point clouds or RGB+Depth images, segments the tree structure (trunk, branches, background), and outputs exact 3D coordinates for a robotic pruning arm.

---

## 1. Quick Setup

Before running the system, you need to set up the Python environment and configure the project paths.
>>>>>>> ccf2d2b (refactor: restructure project, update configs and pipeline)

```bash
# 1. Create and activate a new Conda environment
conda create -n pear python=3.10 -y
conda activate pear

# 2. Install core dependencies
pip install -r requirements.txt

# 3. Initialize the project environment variables (Run this every time you open a new terminal)
source setup_env.sh
```

*(Note: Depending on your hardware, you may need to install the ZED SDK and PyTorch with CUDA support. Refer to the full developer documentation if you encounter installation errors).*

---

## 2. Running Inference

You can run the system using either pure 3D Point Clouds (Pipeline A) or paired RGB + Depth maps (Pipeline B).

### Option A: 3D Point Cloud Inference (Recommended)
This uses our LitePT model to process `.ply` or `.npy` point clouds and generate pruning decisions.

```bash
# Run inference on a specific dataset or folder of point clouds
python src/models/inference.py \
    --config config/config.yaml \
    --checkpoint models/litept_v4/best_model.pth \
    --input data/extracted_svo/svo1/preprocessed
```

### Option B: RGB + Depth Inference
If you are using the IDS camera setup with FoundationStereo depth maps:

```bash
# Run inference on a single image and depth map pair
python RGB_Depth/inference_3d.py \
    --model models/mask2former_rgbd/best_model.pth \
    --rgb path/to/your_image.png \
    --depth path/to/your_depth_map.npy
```

---

## 3. Understanding the Outputs

After running the inference scripts, the system will generate files in your designated `output/` folder. For every processed tree, you will receive:

1. **`[name]_pred.ply`**: A 3D point cloud file where every point is color-coded by its predicted class (e.g., trunk, branch, pole).
2. **`[name]_tree_only.ply`**: A cleaned version of the point cloud with the background removed, leaving only the tree structure.
3. **`[name]_robot.json`**: The final output for the robotics team. This file contains the exact `(X, Y, Z)` coordinates for every recommended cutting point, along with the branch angle, diameter, and AI confidence score.