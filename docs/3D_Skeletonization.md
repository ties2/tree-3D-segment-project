# Pear Tree Pruning Pipeline
## 3D Skeletonization & Rule-Based Pruning Target Detection

Pipeline for converting stereo depth maps of dormant pear trees into
preprocessed 3D point clouds ready for skeletonization and automated
pruning analysis.

---

## Quick Start

```bash
# 0. Create and activate the Conda environment
conda create -n pear python=3.10 -y
conda activate pear
# 1. Install dependencies
pip install -r requirements.txt
# 2. Organize your data (see Data Layout below)
```
# Peren — Pear Tree Point Cloud Segmentation & Skeletonization

Pipeline for 3D segmentation of orchard trees (trunk, branch, pole/wire)
using ZED stereo camera and LitePT point cloud transformer.

---

## Environment Setup

### 1. Create Conda Environment

```bash
conda create -n pear python=3.10 -y
conda activate pear
```

---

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
```

---

### 3. Install ZED SDK Python Bindings

```bash
# ZED SDK must be installed first from:
# https://www.stereolabs.com/developers/release

# Then install Python API
cd /usr/local/zed
python get_python_api.py
```

---

### 4. Install LitePT (Point Transformer)

```bash
# Clone into project root
git clone https://github.com/prs-eth/LitePT.git

# Verify import works
python -c "
import sys
sys.path.insert(0, 'LitePT')
from models.litept.litept import LitePT
print('✅ LitePT OK')
"
```

---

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

# Verify everything works
python -c "
import pc_skeletor
import open3d as o3d
import mistree
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree
import networkx as nx
print('✅ All skeletonization dependencies OK')
print(f'  open3d : {o3d.__version__}')
print(f'  numpy  : {np.__version__}')
"
```

---

### 6. Install Training Dependencies

```bash
pip install addict einops tensorboard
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
        print(f'  ✅ {name:<14}')
    except Exception as e:
        print(f'  ❌ {name:<14} — {e}')
print('=' * 45)
"
```

---

## Pipeline Overview

```
Step 1 — Extract SVO → PLY
    python datapreprocess/extract_svo.py

Step 2 — Clean Point Clouds
    python datapreprocess/preprocess.py

Step 3 — Visualize (optional)
    python datapreprocess/ply_to_rgb.py

Step 4 — Pseudo-label with HOPS model
    python inference_litept.py \
        --checkpoint models/litept_v4/best_model.pth \
        --input data/extracted_svo/svo1/preprocessed \
        --output output/pseudo_labels

Step 5 — Precompute Geometric Features
    python datapreprocess/preprocess_data.py

Step 6 — Fine-tune on Pear Data
    python train_litept.py \
        --data-dir hops/demo_output/pointcept_precomputed \
        --epochs 50 \
        --augment \
        --save-dir models/litept_pear

Step 7 — Skeletonization
    python skeletonize.py \
        --input output/pseudo_labels \
        --output output/skeletons
```

---

## Tested Environment

| Component | Version |
|---|---|
| OS | Ubuntu 22.04 |
| Python | 3.10 |
| CUDA | 12.8 |
| open3d | 0.17.0 |
| numpy | 2.2.6 |
| mistree | 2.0.0 |
| pc-skeletor | 1.0.0 |
| ZED SDK | 5.2.1 |

---

## Known Issues

**mistree==1.2.0 build fails**
```bash
# pc-skeletor requires 1.2.0 but it fails to build with numpy
# Solution: install mistree 2.0.0 from GitHub, then pc-skeletor --no-deps
pip install git+https://github.com/knaidoo29/mistree.git
pip install pc-skeletor --no-deps
```

**pc_skeletor import error: No module named open3d.geometry**
```bash
# Solution: downgrade open3d to 0.17.0
pip install open3d==0.17.0
```

**Segmentation fault in pc_skeletor.LBC on large clouds**
```bash
# Solution: use scipy-based MST skeleton instead
# See: skeletonize.py — uses cKDTree + minimum_spanning_tree
```

**ZED Y-axis inverted in point cloud**
```bash
# Solution: Y-flip is applied automatically in preprocess.py
# if median_y < 0: points[:, 1] = -points[:, 1]
```


```bash
# 3. CRITICAL: Update camera intrinsics in config/pipeline_config.yaml
#    (see "Camera Calibration" section)

# 4. Inspect your depth maps first
python scripts/inspect_data.py --scan-all ./data/Combined_Depth --prefix depth_2

# 5. Run the full pipeline
python scripts/peren_pipeline_old.py --config config/pipeline_config.yaml

#run skeletonization on preprocessed point clouds
python scripts/skeletonize.py --config config/pipeline_config.yaml
#extract features
python scripts/extract_features.py --config config/pipeline_config.yaml
#perfom pruning rules
python scripts/pruning_rules.py --config config/pipeline_config.yaml

# 6. Inspect results
python scripts/inspect_data.py --pointcloud output/preprocessed/depth_2_10.ply
python scripts/inspect_data.py --visualize output/preprocessed/depth_2_10.ply

# for segemtation check 
python scripts/segment_trunk_branch.py \
    --pointcloud /home/student/Paren/data/Peren_2_old/extracted/svo1/preprocessed/frame_00090.ply \
    --graph ./output/skeletons/frame_00090_graph.graphml \
    --output ./output/segmentation/
```


---

## Data Layout

Organize your data directory to match this structure:

```
data/
├── depth_2_1.npy          ← FoundationStereo depth maps (float32, meters)
├── depth_2_1.png          ← Corresponding RGB/visualization images
├── depth_2_2.npy
├── depth_2_2.png
├── ...
├── depth_3_8.npy          ← Session 3 depth maps
├── depth_3_8.png
└── ...
```

The pipeline auto-discovers files matching `{prefix}_{index}.npy` patterns.

If you also have ZED `.ply` files, place them in `output/raw_pointclouds/`
and run with `--skip-depth` to go straight to preprocessing.

---

## Camera Calibration (CRITICAL)

The depth-to-3D reconstruction requires accurate camera intrinsics.
**The default values in the config are PLACEHOLDERS — you must replace them.**

You need:
- `focal_length_x`, `focal_length_y` — in pixels
- `principal_point_x`, `principal_point_y` — in pixels
- `baseline_m` — stereo baseline in meters

### Where to find these values:

**For the IDS U3-31R0CP:**
1. Check if Lucas Ramos has a calibration file from the stereo rig setup
2. Or run OpenCV stereo calibration with a checkerboard:
   ```python
   import cv2
   # Use cv2.stereoCalibrate() with checkerboard images
   # This gives you the camera matrix K and baseline T
   ```
3. The focal length in pixels = (focal_length_mm / pixel_size_mm)
   For a 25MP sensor (~5120x5120) with 8mm lens and ~3.45µm pixels:
   fx ≈ 8.0 / 0.00345 ≈ 2319 pixels (this is approximate!)

**For the ZED camera:**
- ZED SDK provides intrinsics automatically via `zed.get_camera_information()`
- Or check the .conf calibration file

### Depth format:

FoundationStereo typically outputs **disparity** maps. Check your .npy files:

```python
import numpy as np
d = np.load("depth_2_10.npy")
print(f"Shape: {d.shape}, Range: [{d[d>0].min():.2f}, {d.max():.2f}]")
```

- If values are in range 0.3–3.0 → likely **metric depth in meters** → set `depth_is_metric: true`
- If values are in range 10–500 → likely **disparity in pixels** → set `depth_is_metric: false`
  (depth will be computed as: Z = focal_length × baseline / disparity)

---

## Pipeline Stages

### Stage 1: Depth → Point Cloud (`depth_to_pointcloud.py`)
- Loads .npy depth maps
- Back-projects pixels to 3D using camera intrinsics
- Attaches RGB color from paired .png images
- Filters by depth range [0.3m, 3.0m]
- Outputs raw .ply point clouds

### Stage 2: Preprocessing (`preprocess_pipeline.py`)
1. **Statistical Outlier Removal** — removes scattered noise
2. **Voxel Downsampling** (δ=2mm) — standardizes density
3. **RANSAC Ground Removal** — removes ground plane
4. **Bounding Box Crop** — isolates the tree
5. **Radius Outlier Removal** — second-pass cleanup
6. **Normal Estimation** — required for skeletonization

### Output
```
output/
├── raw_pointclouds/           ← Stage 1 output
│   ├── depth_2_10.ply
│   └── ...
├── preprocessed/              ← Stage 2 output (ready for skeletonization)
│   ├── depth_2_10.ply
│   └── ...
├── reconstruction_report.json
├── preprocessing_report.json
└── pipeline_summary.json
```

---

## Tuning Guide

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

## Troubleshooting

| Problem | Likely cause | Fix |
|---------|-------------|-----|
| Zero points after reconstruction | Wrong depth format (disparity vs metric) | Check `depth_is_metric` in config |
| Points form flat plane, not 3D | Wrong focal length | Calibrate camera properly |
| Points are mirrored/flipped | Wrong principal point or axis convention | Adjust cx, cy; possibly negate X or Y |
| Ground not removed | Ground is not flat (mulch, grass) | Lower `ransac_distance_threshold_m` |
| All points removed | Bounding box too tight | Widen crop bounds or disable crop |
| Normals point wrong way | Camera origin assumption wrong | Try `normal_orient_to_camera: false` |

#for install mistree:
```bash
pip install "numpy<2" setuptools
pip install mistree==1.2.0 --no-build-isolation
pip install "numpy>=2"
pip install mistree
```
---

## Next Steps (After This Pipeline)

Once you have clean, preprocessed .ply files with normals:

1. **Skeletonization** → `scripts/skeletonize.py` (Phase 4)
   - Uses pc-skeletor (Laplacian-based contraction)
   - Extracts 1D curve skeleton + NetworkX graph

2. **Feature Extraction** → `scripts/extract_features.py` (Phase 5)
   - Per-branch: diameter, angle, order, length, direction

3. **Pruning Rules** → `scripts/pruning_rules.py` (Phase 6)
   - Applies agronomic rules to classify branches as cut/keep

4. **Visualization** → 3D color-coded pruning maps
