"""
prepare_dataset.py
==================
Prepares RGB+Depth dataset for Mask2Former training.

Takes IDS stereo images + FoundationStereo depth maps + annotations
and creates a structured dataset ready for training.

Input:
    - RGB images from IDS camera (.avif/.jpg/.png)
    - Depth maps from FoundationStereo (.npy)
    - Annotation masks (.png with class indices)

Output:
    data/rgbd_dataset/
    ├── train/
    │   ├── rgb/          (H×W×3 .png)
    │   ├── depth/        (H×W .npy float32, meters)
    │   ├── rgbd/         (H×W×4 .npy float32, normalized)
    │   └── masks/        (H×W .png uint8, class indices)
    ├── val/
    │   └── ...
    └── test/
        └── ...

Usage:
    python RGB+Depth/prepare_dataset.py --config RGB+Depth/configs/rgbd_config.yaml
"""

import argparse
import glob
import os
import sys
import shutil
import random

import numpy as np

try:
    from PIL import Image
except ImportError:
    print("ERROR: pip install pillow")
    sys.exit(1)

try:
    import yaml
except ImportError:
    print("ERROR: pip install pyyaml")
    sys.exit(1)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def find_matching_pairs(config):
    """
    Find RGB images that have both a depth map and an annotation mask.
    Returns list of (rgb_path, depth_path, mask_path) tuples.
    """
    rgb_dir = config["data"]["rgb_dir"]
    depth_dir = config["data"]["depth_dir"]
    anno_dir = config["data"]["annotation_dir"]

    pairs = []

    # Find all RGB images
    rgb_patterns = ["*.png", "*.jpg", "*.jpeg", "*.avif", "*.tiff"]
    rgb_files = []
    for pat in rgb_patterns:
        rgb_files.extend(glob.glob(os.path.join(rgb_dir, pat)))
        rgb_files.extend(glob.glob(os.path.join(rgb_dir, "**", pat), recursive=True))

    print(f"  Found {len(rgb_files)} RGB images in {rgb_dir}")

    # For each RGB, try to find matching depth and annotation
    for rgb_path in sorted(set(rgb_files)):
        basename = os.path.splitext(os.path.basename(rgb_path))[0]

        # Find depth map (.npy)
        # Handle name mapping: "2_left_10" → "depth_2_10"
        depth_name = basename.replace("_left_", "_")  # "2_left_10" → "2_10"
        depth_candidates = [
            os.path.join(depth_dir, f"{basename}.npy"),
            os.path.join(depth_dir, f"depth_{basename}.npy"),
            os.path.join(depth_dir, f"depth_{depth_name}.npy"),
        ]
        depth_path = None
        for c in depth_candidates:
            if os.path.exists(c):
                depth_path = c
                break

        # Find annotation mask (.png)
        mask_candidates = [
            os.path.join(anno_dir, f"{basename}.png"),
            os.path.join(anno_dir, f"{basename}_mask.png"),
            os.path.join(anno_dir, f"{basename}_label.png"),
        ]
        mask_path = None
        for c in mask_candidates:
            if os.path.exists(c):
                mask_path = c
                break

        if depth_path and mask_path:
            pairs.append((rgb_path, depth_path, mask_path))

    print(f"  Found {len(pairs)} complete (RGB + Depth + Mask) triplets")
    return pairs


def find_rgb_depth_pairs(config):
    """
    Find RGB images that have a depth map (no annotation needed).
    For unlabeled data / inference.
    """
    rgb_dir = config["data"]["rgb_dir"]
    depth_dir = config["data"]["depth_dir"]

    pairs = []
    rgb_patterns = ["*.png", "*.jpg", "*.jpeg", "*.avif"]
    rgb_files = []
    for pat in rgb_patterns:
        rgb_files.extend(glob.glob(os.path.join(rgb_dir, pat)))

    for rgb_path in sorted(set(rgb_files)):
        basename = os.path.splitext(os.path.basename(rgb_path))[0]
        depth_name = basename.replace("_left_", "_")
        depth_candidates = [
            os.path.join(depth_dir, f"{basename}.npy"),
            os.path.join(depth_dir, f"depth_{basename}.npy"),
            os.path.join(depth_dir, f"depth_{depth_name}.npy"),
        ]
        for c in depth_candidates:
            if os.path.exists(c):
                pairs.append((rgb_path, c, None))
                break

    return pairs


def process_sample(rgb_path, depth_path, mask_path, output_dir, img_size, idx):
    """Process one sample: resize, normalize, save."""
    name = f"sample_{idx:04d}"

    # Load RGB
    rgb = Image.open(rgb_path).convert("RGB")
    rgb = rgb.resize((img_size, img_size), Image.BILINEAR)
    rgb_arr = np.array(rgb).astype(np.float32) / 255.0  # [0,1]

    # Load Depth
    depth = np.load(depth_path).astype(np.float32)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    # Resize depth to match
    depth_img = Image.fromarray(depth)
    depth_img = depth_img.resize((img_size, img_size), Image.NEAREST)
    depth_arr = np.array(depth_img).astype(np.float32)

    # Normalize depth: clip outliers, scale to [0,1]
    valid = depth_arr[depth_arr > 0]
    if len(valid) > 0:
        d_min, d_max = np.percentile(valid, 1), np.percentile(valid, 99)
        depth_norm = np.clip(depth_arr, d_min, d_max)
        depth_norm = (depth_norm - d_min) / max(d_max - d_min, 1e-6)
    else:
        depth_norm = np.zeros_like(depth_arr)

    # Create RGBD (4 channels)
    rgbd = np.concatenate([rgb_arr, depth_norm[:, :, np.newaxis]], axis=2)  # H×W×4

    # Save RGB
    os.makedirs(os.path.join(output_dir, "rgb"), exist_ok=True)
    rgb.save(os.path.join(output_dir, "rgb", f"{name}.png"))

    # Save depth (raw meters)
    os.makedirs(os.path.join(output_dir, "depth"), exist_ok=True)
    np.save(os.path.join(output_dir, "depth", f"{name}.npy"), depth_arr)

    # Save RGBD (normalized, 4-channel)
    os.makedirs(os.path.join(output_dir, "rgbd"), exist_ok=True)
    np.save(os.path.join(output_dir, "rgbd", f"{name}.npy"), rgbd.astype(np.float32))

    # Save mask (if annotated)
    if mask_path:
        mask = Image.open(mask_path)
        mask = mask.resize((img_size, img_size), Image.NEAREST)
        os.makedirs(os.path.join(output_dir, "masks"), exist_ok=True)
        mask.save(os.path.join(output_dir, "masks", f"{name}.png"))

    return name


def split_dataset(pairs, config):
    """Split into train/val/test."""
    random.seed(42)
    random.shuffle(pairs)

    n = len(pairs)
    train_r = config["data"]["train_ratio"]
    val_r = config["data"]["val_ratio"]

    n_train = int(n * train_r)
    n_val = int(n * val_r)

    return {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare RGBD dataset")
    parser.add_argument("--config", default="RGB+Depth/configs/rgbd_config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_dir = config["data"]["dataset_dir"]
    img_size = config["data"]["img_size"]

    print("=" * 50)
    print("  RGBD Dataset Preparation")
    print("=" * 50)

    # Find annotated pairs
    annotated = find_matching_pairs(config)

    if not annotated:
        print("\n  WARNING: No annotated triplets found!")
        print("  Checking for RGB+Depth pairs (without annotations)...")
        unannotated = find_rgb_depth_pairs(config)
        print(f"  Found {len(unannotated)} RGB+Depth pairs (no masks)")
        print("\n  To proceed, you need annotation masks in:")
        print(f"    {config['data']['annotation_dir']}")
        print("  Each mask should be a .png with pixel values = class index (0-5)")
        return

    # Split
    splits = split_dataset(annotated, config)

    # Process each split
    for split_name, pairs in splits.items():
        print(f"\n  Processing {split_name}: {len(pairs)} samples")
        split_dir = os.path.join(dataset_dir, split_name)

        if os.path.exists(split_dir):
            shutil.rmtree(split_dir)

        for i, (rgb, depth, mask) in enumerate(pairs):
            process_sample(rgb, depth, mask, split_dir, img_size, i)

    # Summary
    print(f"\n  Dataset created: {dataset_dir}")
    for split_name in ["train", "val", "test"]:
        n = len(splits.get(split_name, []))
        print(f"    {split_name}: {n} samples")

    print(f"\n  Classes: {config['data']['classes']}")


if __name__ == "__main__":
    main()
