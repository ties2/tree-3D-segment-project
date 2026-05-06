"""
depth_to_pointcloud.py
======================
Converts FoundationStereo .npy depth maps + RGB images to 3D point clouds (.ply).

Usage:
    python scripts/depth_to_pointcloud.py --config config/pipeline_config.yaml
    python scripts/depth_to_pointcloud.py --depth path/to/depth.npy --rgb path/to/image.png --output out.ply

Theory:
    Given a depth map D(u,v) and camera intrinsics (fx, fy, cx, cy), each pixel
    (u, v) is back-projected to 3D coordinates:

        X = (u - cx) * D(u,v) / fx
        Y = (v - cy) * D(u,v) / fy
        Z = D(u,v)

    If depth is stored as disparity d, convert first: D = (fx * baseline) / d
"""

import argparse
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d not installed. Run: pip install open3d")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import yaml
except ImportError:
    yaml = None


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    if yaml is None:
        raise ImportError("PyYAML not installed. Run: pip install pyyaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_depth_map(depth_path: str, config: dict) -> np.ndarray:
    """
    Load a .npy depth map and convert to metric depth in meters.

    Parameters
    ----------
    depth_path : str
        Path to .npy file containing the depth/disparity map.
    config : dict
        Camera configuration dict with depth_is_metric, depth_scale, etc.

    Returns
    -------
    depth : np.ndarray (H, W) of float32
        Depth in meters. Invalid pixels are set to 0.0.
    """
    cam = config["camera"]
    raw = np.load(depth_path)

    # Handle multi-channel depth (some pipelines store as HxWx1)
    if raw.ndim == 3:
        raw = raw[:, :, 0]

    depth = raw.astype(np.float32)

    if cam["depth_is_metric"]:
        # Direct metric depth — just apply scale
        depth = depth * cam["depth_scale"]
    else:
        # Disparity → depth conversion: Z = (fx * baseline) / disparity
        fx = cam["focal_length_x"]
        baseline = cam["baseline_m"]
        # Avoid division by zero
        valid = depth > 0
        depth_metric = np.zeros_like(depth)
        depth_metric[valid] = (fx * baseline) / depth[valid]
        depth = depth_metric

    # Invalidate non-finite values
    depth[~np.isfinite(depth)] = 0.0

    return depth


def load_rgb_image(rgb_path: str, target_shape: tuple) -> np.ndarray | None:
    """
    Load an RGB image and resize to match depth map dimensions.

    Parameters
    ----------
    rgb_path : str
        Path to .png or .jpg image.
    target_shape : tuple
        (H, W) of the depth map to match.

    Returns
    -------
    colors : np.ndarray (H, W, 3) of float64 in [0, 1], or None if unavailable.
    """
    if Image is None:
        print("  WARNING: Pillow not installed. Skipping RGB. pip install pillow")
        return None

    if not os.path.exists(rgb_path):
        print(f"  WARNING: RGB image not found: {rgb_path}")
        return None

    img = Image.open(rgb_path).convert("RGB")
    img_array = np.asarray(img)

    # Resize if dimensions don't match depth map
    H, W = target_shape
    if img_array.shape[0] != H or img_array.shape[1] != W:
        img = img.resize((W, H), Image.BILINEAR)
        img_array = np.asarray(img)

    return img_array.astype(np.float64) / 255.0


def depth_to_pointcloud(
    depth: np.ndarray,
    config: dict,
    colors: np.ndarray | None = None,
) -> o3d.geometry.PointCloud:
    """
    Back-project depth map to 3D point cloud.

    Parameters
    ----------
    depth : np.ndarray (H, W)
        Metric depth in meters. Zero = invalid.
    config : dict
        Full pipeline config (needs camera intrinsics and reconstruction params).
    colors : np.ndarray (H, W, 3) or None
        RGB colors in [0, 1] to attach to points.

    Returns
    -------
    pcd : o3d.geometry.PointCloud
        Reconstructed 3D point cloud with optional RGB colors.
    """
    cam = config["camera"]
    recon = config["reconstruction"]

    fx = cam["focal_length_x"]
    fy = cam["focal_length_y"]
    cx = cam["principal_point_x"]
    cy = cam["principal_point_y"]

    d_min = recon["depth_min_m"]
    d_max = recon["depth_max_m"]
    step = recon["pixel_step"]

    H, W = depth.shape

    # Create pixel coordinate grids (with optional subsampling)
    u_coords = np.arange(0, W, step)
    v_coords = np.arange(0, H, step)
    uu, vv = np.meshgrid(u_coords, v_coords)

    # Sample depth at these coordinates
    dd = depth[vv, uu]

    # Validity mask: finite, positive, within range
    valid = (dd > d_min) & (dd < d_max) & np.isfinite(dd)

    uu_valid = uu[valid].astype(np.float64)
    vv_valid = vv[valid].astype(np.float64)
    dd_valid = dd[valid].astype(np.float64)

    # Back-projection
    X = (uu_valid - cx) * dd_valid / fx
    Y = (vv_valid - cy) * dd_valid / fy
    Z = dd_valid

    points = np.stack([X, Y, Z], axis=-1)

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Attach colors if available
    if colors is not None and recon["attach_color"]:
        c = colors[vv[valid], uu[valid]]  # (N, 3)
        pcd.colors = o3d.utility.Vector3dVector(c)

    return pcd


def find_matching_rgb(depth_path: str) -> str | None:
    """
    Find the RGB image corresponding to a depth .npy file.

    Matching strategy:
        depth_2_10.npy → depth_2_10.png (same name, .png extension)

    Returns the path if found, None otherwise.
    """
    base = os.path.splitext(depth_path)[0]
    for ext in [".png", ".jpg", ".jpeg"]:
        candidate = base + ext
        if os.path.exists(candidate):
            return candidate
    return None


def discover_depth_files(config: dict) -> list[dict]:
    """
    Scan data_root for .npy depth files matching session prefixes.

    Returns
    -------
    files : list of dict
        Each dict has 'depth_path', 'rgb_path' (or None), 'session', 'index'.
    """
    data_root = config["paths"]["data_root"]
    prefixes = config["paths"]["session_prefixes"]
    files = []

    for prefix in prefixes:
        pattern = os.path.join(data_root, f"{prefix}_*.npy")
        for depth_path in sorted(glob.glob(pattern)):
            # Extract session and index from filename
            basename = os.path.basename(depth_path)
            # e.g., "depth_2_10.npy" → session="depth_2", index=10
            match = re.match(r"(depth_\d+)_(\d+)\.npy", basename)
            if match:
                session = match.group(1)
                index = int(match.group(2))
            else:
                session = prefix
                index = 0

            rgb_path = find_matching_rgb(depth_path)

            files.append({
                "depth_path": depth_path,
                "rgb_path": rgb_path,
                "session": session,
                "index": index,
                "basename": os.path.splitext(basename)[0],
            })

    return files


def process_single(
    depth_path: str,
    output_path: str,
    config: dict,
    rgb_path: str | None = None,
) -> dict:
    """
    Process a single depth map → point cloud.

    Returns
    -------
    report : dict
        Quality metrics for this scan.
    """
    report = {"input": depth_path, "output": output_path, "status": "ok"}

    # Load depth
    depth = load_depth_map(depth_path, config)
    report["depth_shape"] = list(depth.shape)
    report["depth_range_m"] = [
        float(depth[depth > 0].min()) if (depth > 0).any() else 0,
        float(depth.max()),
    ]
    report["valid_pixel_pct"] = float((depth > 0).sum() / depth.size * 100)

    if report["valid_pixel_pct"] < 5.0:
        report["status"] = "WARNING: <5% valid pixels — depth estimation likely failed"
        print(f"  WARNING: Only {report['valid_pixel_pct']:.1f}% valid pixels in {depth_path}")

    # Load RGB
    colors = None
    if rgb_path:
        colors = load_rgb_image(rgb_path, depth.shape)

    # Reconstruct
    pcd = depth_to_pointcloud(depth, config, colors)
    report["raw_points"] = len(pcd.points)

    if len(pcd.points) == 0:
        report["status"] = "ERROR: zero points reconstructed"
        print(f"  ERROR: No valid points from {depth_path}")
        return report

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    o3d.io.write_point_cloud(output_path, pcd)
    report["status"] = "ok"
    print(f"  Saved {len(pcd.points):,} points → {output_path}")

    return report


def run_batch(config: dict) -> list[dict]:
    """
    Discover all depth files and process them in batch.
    """
    files = discover_depth_files(config)
    output_root = config["paths"]["output_root"]

    print(f"Found {len(files)} depth maps to process")
    print(f"Output directory: {output_root}")
    print("=" * 60)

    reports = []
    for i, f in enumerate(files):
        print(f"\n[{i+1}/{len(files)}] Processing {f['basename']}...")
        output_path = os.path.join(
            output_root, "raw_pointclouds", f"{f['basename']}.ply"
        )
        report = process_single(
            f["depth_path"], output_path, config, f["rgb_path"]
        )
        report["session"] = f["session"]
        report["index"] = f["index"]
        reports.append(report)

    # Summary
    ok = sum(1 for r in reports if r["status"] == "ok")
    print(f"\n{'=' * 60}")
    print(f"Batch complete: {ok}/{len(reports)} successful")

    return reports


def main():
    parser = argparse.ArgumentParser(
        description="Convert FoundationStereo .npy depth maps to 3D point clouds"
    )
    parser.add_argument(
        "--config",
        default="config/pipeline_config.yaml",
        help="Path to pipeline config YAML",
    )
    parser.add_argument("--depth", help="Single depth .npy file (overrides batch)")
    parser.add_argument("--rgb", help="Corresponding RGB image for single mode")
    parser.add_argument("--output", help="Output .ply path for single mode")

    args = parser.parse_args()
    config = load_config(args.config)

    if args.depth:
        # Single file mode
        output = args.output or args.depth.replace(".npy", ".ply")
        report = process_single(args.depth, output, config, args.rgb)
        print(f"\nReport: {report}")
    else:
        # Batch mode
        reports = run_batch(config)

        # Save reports
        import json

        report_path = os.path.join(
            config["paths"]["output_root"], "reconstruction_report.json"
        )
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(reports, f, indent=2)
        print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
