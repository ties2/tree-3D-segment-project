"""
inference_3d.py
===============
Run trained RGBD model on new images and PROJECT results to 3D point cloud.

This is the NOVELTY: 2D segmentation + depth → 3D labeled point cloud.
Other student only does 2D. You do 2D → 3D.

Output:
    - 2D segmentation mask (colored .png)
    - 3D labeled point cloud (.ply with per-point class colors)

Usage:
    # Single image
    python RGB+Depth/inference_3d.py \
        --model models/mask2former_rgbd/best_model.pth \
        --rgb path/to/image.png \
        --depth path/to/depth.npy \
        --output output/3d_segmentation/

    # Batch
    python RGB+Depth/inference_3d.py \
        --model models/mask2former_rgbd/best_model.pth \
        --config RGB+Depth/configs/rgbd_config.yaml \
        --batch
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

try:
    from PIL import Image
except ImportError:
    print("ERROR: pip install pillow")
    sys.exit(1)

try:
    import open3d as o3d
except ImportError:
    o3d = None

try:
    import yaml
except ImportError:
    yaml = None

sys.path.insert(0, os.path.dirname(__file__))
from model import RGBDSegModel


# Class colors for visualization (BGR format for Open3D)
CLASS_COLORS = {
    0: [0.2, 0.2, 0.2],    # background — dark gray
    1: [0.85, 0.15, 0.15],  # main_stem — red
    2: [0.15, 0.75, 0.15],  # branch — green
    3: [0.8, 0.6, 0.2],     # wooden_pole — brown
    4: [0.5, 0.5, 0.5],     # concrete_pole — gray
    5: [0.9, 0.9, 0.1],     # wire — yellow
}

CLASS_NAMES = ["background", "main_stem", "branch", "wooden_pole", "concrete_pole", "wire"]


def load_model(model_path, device):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    num_classes = config.get("data", {}).get("num_classes", 6)

    model = RGBDSegModel(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"  Model loaded: {model_path}")
    print(f"  Val mIoU at save: {checkpoint.get('val_miou', 'N/A')}")
    return model, config


def predict(model, rgb_path, depth_path, device, img_size=512):
    """Run inference on one RGB+Depth pair."""
    # Load RGB
    rgb = Image.open(rgb_path).convert("RGB")
    orig_size = rgb.size  # (W, H)
    rgb_resized = rgb.resize((img_size, img_size), Image.BILINEAR)
    rgb_arr = np.array(rgb_resized).astype(np.float32) / 255.0

    # Load depth
    depth = np.load(depth_path).astype(np.float32)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    depth_resized = np.array(
        Image.fromarray(depth).resize((img_size, img_size), Image.NEAREST)
    ).astype(np.float32)

    # Normalize depth
    valid = depth_resized[depth_resized > 0]
    if len(valid) > 0:
        d_min, d_max = np.percentile(valid, 1), np.percentile(valid, 99)
        depth_norm = np.clip(depth_resized, d_min, d_max)
        depth_norm = (depth_norm - d_min) / max(d_max - d_min, 1e-6)
    else:
        depth_norm = np.zeros_like(depth_resized)

    # Create RGBD tensor
    rgbd = np.concatenate([rgb_arr, depth_norm[:, :, np.newaxis]], axis=2)
    rgbd_tensor = torch.from_numpy(rgbd).permute(2, 0, 1).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        output = model(rgbd_tensor)
        if output.shape[2:] != (img_size, img_size):
            output = torch.nn.functional.interpolate(
                output, size=(img_size, img_size), mode="bilinear", align_corners=False
            )
        pred = output.argmax(dim=1).squeeze(0).cpu().numpy()

    # Resize prediction back to original size
    pred_full = np.array(
        Image.fromarray(pred.astype(np.uint8)).resize(orig_size, Image.NEAREST)
    )

    return pred_full, depth


def save_2d_result(pred, output_path, class_colors=CLASS_COLORS):
    """Save colored 2D segmentation mask."""
    H, W = pred.shape
    color_mask = np.zeros((H, W, 3), dtype=np.uint8)
    for cls_id, color in class_colors.items():
        mask = pred == cls_id
        color_mask[mask] = [int(c * 255) for c in color]

    Image.fromarray(color_mask).save(output_path)
    return output_path


def lift_to_3d(pred, depth, output_path, config):
    """
    PROJECT 2D segmentation mask onto 3D point cloud using depth.

    This is the key novelty: 2D labels → 3D labeled point cloud.

    For each pixel with valid depth:
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = depth[v, u]
        label = pred[v, u]
    """
    if o3d is None:
        print("    WARNING: open3d not available, skipping 3D lifting")
        return None

    # Camera intrinsics
    lift_cfg = config.get("lifting_3d", {})
    fx = lift_cfg.get("fx", 5192.45)
    fy = lift_cfg.get("fy", 5192.45)
    cx = lift_cfg.get("cx", 2290.31)
    cy = lift_cfg.get("cy", 3496.15)

    # Scale intrinsics to match depth map resolution
    H, W = depth.shape
    # Assuming intrinsics are for original IDS resolution
    # We need to figure out original resolution from cx, cy
    orig_w = cx * 2  # approximate
    orig_h = cy * 2
    scale_x = W / orig_w
    scale_y = H / orig_h
    fx_s = fx * scale_x
    fy_s = fy * scale_y
    cx_s = cx * scale_x
    cy_s = cy * scale_y

    # Resize pred to match depth
    if pred.shape != depth.shape:
        pred_resized = np.array(
            Image.fromarray(pred.astype(np.uint8)).resize((W, H), Image.NEAREST)
        )
    else:
        pred_resized = pred

    # Back-project
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    dd = depth

    # Valid mask: finite, positive, reasonable range
    valid = np.isfinite(dd) & (dd > 0.3) & (dd < 4.0)

    # Exclude background (class 0)
    valid = valid & (pred_resized > 0)

    u_v = uu[valid].astype(np.float64)
    v_v = vv[valid].astype(np.float64)
    z_v = dd[valid].astype(np.float64)

    X = (u_v - cx_s) * z_v / fx_s
    Y = (v_v - cy_s) * z_v / fy_s
    Z = z_v

    points = np.stack([X, Y, Z], axis=-1)
    labels = pred_resized[valid]

    # Assign colors based on class
    colors = np.zeros((len(points), 3))
    for cls_id, color in CLASS_COLORS.items():
        mask = labels == cls_id
        colors[mask] = color

    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Basic cleanup
    pcd = pcd.voxel_down_sample(0.002)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=10, std_ratio=3.0)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    o3d.io.write_point_cloud(output_path, pcd)

    # Stats
    unique, counts = np.unique(labels, return_counts=True)
    print(f"    3D point cloud: {len(pcd.points):,} points")
    for u, c in zip(unique, counts):
        name = CLASS_NAMES[u] if u < len(CLASS_NAMES) else f"class_{u}"
        print(f"      {name}: {c:,}")

    return output_path


def process_single(model, rgb_path, depth_path, output_dir, config, device):
    """Full pipeline: predict → 2D mask → 3D point cloud."""
    basename = os.path.splitext(os.path.basename(rgb_path))[0]
    print(f"\n  Processing: {basename}")

    # Predict
    pred, depth = predict(model, rgb_path, depth_path, device)

    # Save 2D mask
    os.makedirs(output_dir, exist_ok=True)
    mask_path = os.path.join(output_dir, f"{basename}_mask.png")
    save_2d_result(pred, mask_path)
    print(f"    2D mask: {mask_path}")

    # Lift to 3D
    ply_path = os.path.join(output_dir, f"{basename}_3d.ply")
    lift_to_3d(pred, depth, ply_path, config)

    return pred


def main():
    parser = argparse.ArgumentParser(description="RGBD inference with 3D lifting")
    parser.add_argument("--model", required=True, help="Path to best_model.pth")
    parser.add_argument("--rgb", help="Single RGB image")
    parser.add_argument("--depth", help="Single depth .npy")
    parser.add_argument("--output", default="output/3d_segmentation/")
    parser.add_argument("--config", default="RGB+Depth/configs/rgbd_config.yaml")
    parser.add_argument("--batch", action="store_true", help="Process all images in rgb_dir")

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load config
    config = {}
    if os.path.exists(args.config):
        with open(args.config) as f:
            config = yaml.safe_load(f) if yaml else {}

    # Load model
    model, model_config = load_model(args.model, device)
    if model_config:
        config.update(model_config)

    if args.rgb and args.depth:
        process_single(model, args.rgb, args.depth, args.output, config, device)
    elif args.batch:
        rgb_dir = config["data"]["rgb_dir"]
        depth_dir = config["data"]["depth_dir"]
        pairs = []
        for ext in ["*.png", "*.jpg"]:
            for rgb_path in glob.glob(os.path.join(rgb_dir, ext)):
                basename = os.path.splitext(os.path.basename(rgb_path))[0]
                depth_name = basename.replace("_left_", "_")  # 2_left_10 → 2_10
                depth_path = os.path.join(depth_dir, f"depth_{depth_name}.npy")
                if os.path.exists(depth_path):
                    pairs.append((rgb_path, depth_path))

        print(f"  Found {len(pairs)} RGB+Depth pairs")
        for rgb, depth in pairs:
            process_single(model, rgb, depth, args.output, config, device)
    else:
        print("Specify --rgb + --depth, or --batch")


if __name__ == "__main__":
    main()
