"""
inspect_data.py
===============
Diagnostic tool to inspect your data at any stage of the pipeline.
Helps you understand what you have BEFORE running the full pipeline.

Usage:
    # Inspect a single depth map (check quality, range, coverage)
    python scripts/inspect_data.py --depth data/depth_2_10.npy

    # Inspect a point cloud (point count, bounding box, density)
    python scripts/inspect_data.py --pointcloud output/preprocessed/depth_2_10.ply

    # Compare raw vs preprocessed
    python scripts/inspect_data.py --compare output/raw_pointclouds/depth_2_10.ply output/preprocessed/depth_2_10.ply

    # Scan all depth maps and generate a quality overview
    python scripts/inspect_data.py --scan-all data/ --prefix depth_2

    # Visualize a point cloud (opens 3D viewer)
    python scripts/inspect_data.py --visualize output/preprocessed/depth_2_10.ply
"""

import argparse
import glob
import sys
###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("inspect_data")  # → logs to logs/skeletonize.log
log.info("Starting inspect_data...")

import numpy as np

try:
    import open3d as o3d
except ImportError:
    o3d = None

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for saving
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def inspect_depth_map(depth_path: str, save_fig: bool = True):
    """
    Analyze a .npy depth map: range, coverage, histogram.
    """
    print(f"\n{'=' * 60}")
    print(f"  DEPTH MAP INSPECTION: {os.path.basename(depth_path)}")
    print(f"{'=' * 60}")

    raw = np.load(depth_path)

    # Handle multi-channel
    if raw.ndim == 3:
        print(f"  Shape: {raw.shape} (multi-channel, using channel 0)")
        raw = raw[:, :, 0]
    else:
        print(f"  Shape: {raw.shape}")

    print(f"  Dtype: {raw.dtype}")
    print(f"  Value range: [{raw.min():.4f}, {raw.max():.4f}]")

    # Validity analysis
    finite = np.isfinite(raw)
    positive = raw > 0
    valid = finite & positive

    total_pixels = raw.size
    print(f"\n  Pixel analysis:")
    print(f"    Total pixels:   {total_pixels:>10,}")
    print(f"    Finite:         {finite.sum():>10,} ({finite.sum()/total_pixels*100:.1f}%)")
    print(f"    Positive:       {positive.sum():>10,} ({positive.sum()/total_pixels*100:.1f}%)")
    print(f"    Valid (both):   {valid.sum():>10,} ({valid.sum()/total_pixels*100:.1f}%)")
    print(f"    Zero:           {(raw == 0).sum():>10,}")
    print(f"    NaN:            {np.isnan(raw).sum():>10,}")
    print(f"    Inf:            {np.isinf(raw).sum():>10,}")

    if valid.any():
        valid_depths = raw[valid]
        print(f"\n  Valid depth statistics (assuming meters):")
        print(f"    Min:      {valid_depths.min():.4f} m")
        print(f"    Max:      {valid_depths.max():.4f} m")
        print(f"    Mean:     {valid_depths.mean():.4f} m")
        print(f"    Median:   {np.median(valid_depths):.4f} m")
        print(f"    Std:      {valid_depths.std():.4f} m")

        # Depth range bins (relevant for tree scanning at 0.5-2.5m)
        bins = [0, 0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 100.0]
        hist, _ = np.histogram(valid_depths, bins=bins)
        print(f"\n  Depth distribution:")
        for j in range(len(bins) - 1):
            bar = "█" * int(hist[j] / max(hist.max(), 1) * 30)
            print(f"    {bins[j]:>5.1f}–{bins[j+1]:>5.1f}m: {hist[j]:>8,} {bar}")

        # Check if values look like disparity instead of depth
        if valid_depths.max() > 500:
            print(f"\n  ⚠ WARNING: Max depth > 500 — values may be disparity, not metric depth!")
            print(f"    If so, set depth_is_metric: false in config and provide camera intrinsics.")

        # Save figure
        if save_fig and plt is not None:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))

            # Depth map visualization
            depth_vis = raw.copy()
            depth_vis[~valid] = np.nan
            im = axes[0].imshow(depth_vis, cmap="viridis")
            axes[0].set_title("Depth map (valid pixels)")
            plt.colorbar(im, ax=axes[0], label="Depth (m)")

            # Validity mask
            axes[1].imshow(valid.astype(float), cmap="gray")
            axes[1].set_title(f"Valid pixels ({valid.sum()/total_pixels*100:.1f}%)")

            # Histogram
            axes[2].hist(valid_depths, bins=50, color="#534AB7", alpha=0.8)
            axes[2].set_xlabel("Depth (m)")
            axes[2].set_ylabel("Pixel count")
            axes[2].set_title("Depth histogram")
            axes[2].axvspan(0.5, 2.5, alpha=0.1, color="green", label="Working range")
            axes[2].legend()

            fig.tight_layout()
            fig_path = depth_path.replace(".npy", "_inspection.png")
            fig.savefig(fig_path, dpi=150)
            print(f"\n  Figure saved: {fig_path}")
            plt.close(fig)
    else:
        print("\n  ⚠ ERROR: No valid depth values found!")


def inspect_pointcloud(ply_path: str):
    """
    Analyze a .ply point cloud: point count, bounds, density.
    """
    if o3d is None:
        print("ERROR: open3d required. pip install open3d")
        return

    print(f"\n{'=' * 60}")
    print(f"  POINT CLOUD INSPECTION: {os.path.basename(ply_path)}")
    print(f"{'=' * 60}")

    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)

    print(f"  Points:     {len(points):,}")
    print(f"  Has colors: {pcd.has_colors()}")
    print(f"  Has normals: {pcd.has_normals()}")

    if len(points) == 0:
        print("  ⚠ Empty point cloud!")
        return

    bb_min = points.min(axis=0)
    bb_max = points.max(axis=0)
    bb_size = bb_max - bb_min

    print(f"\n  Bounding box:")
    print(f"    X: [{bb_min[0]:.3f}, {bb_max[0]:.3f}] → {bb_size[0]:.3f} m")
    print(f"    Y: [{bb_min[1]:.3f}, {bb_max[1]:.3f}] → {bb_size[1]:.3f} m")
    print(f"    Z: [{bb_min[2]:.3f}, {bb_max[2]:.3f}] → {bb_size[2]:.3f} m")

    volume = float(np.prod(bb_size))
    if volume > 0:
        density = len(points) / volume
        print(f"\n  Density: {density:,.0f} points/m³")

    # Nearest neighbor distance (proxy for point spacing)
    if len(points) > 100:
        tree = o3d.geometry.KDTreeFlann(pcd)
        sample_idx = np.random.choice(len(points), min(1000, len(points)), replace=False)
        nn_dists = []
        for idx in sample_idx:
            _, _, dists = tree.search_knn_vector_3d(points[idx], 2)
            if len(dists) > 1:
                nn_dists.append(np.sqrt(dists[1]))
        nn_dists = np.array(nn_dists)
        print(f"\n  Point spacing (nearest-neighbor distance):")
        print(f"    Mean:   {nn_dists.mean()*1000:.2f} mm")
        print(f"    Median: {np.median(nn_dists)*1000:.2f} mm")
        print(f"    Std:    {nn_dists.std()*1000:.2f} mm")
        print(f"    Min:    {nn_dists.min()*1000:.2f} mm")
        print(f"    Max:    {nn_dists.max()*1000:.2f} mm")

    # Skeletonization readiness check
    print(f"\n  Skeletonization readiness:")
    ready = True
    if len(points) < 10000:
        print(f"    ⚠ Too few points ({len(points):,}). Target: 30k–150k")
        ready = False
    elif len(points) > 500000:
        print(f"    ⚠ Too many points ({len(points):,}). Consider larger voxel_size.")
        ready = False
    else:
        print(f"    ✓ Point count OK ({len(points):,})")

    if not pcd.has_normals():
        print(f"    ⚠ No normals — run preprocessing first")
        ready = False
    else:
        print(f"    ✓ Normals present")

    if ready:
        print(f"\n    → Ready for skeletonization!")
    else:
        print(f"\n    → Fix issues above before skeletonization")


def compare_clouds(path1: str, path2: str):
    """Compare raw vs preprocessed point clouds side by side."""
    if o3d is None:
        print("ERROR: open3d required")
        return

    print(f"\n{'=' * 60}")
    print(f"  COMPARISON: raw vs preprocessed")
    print(f"{'=' * 60}")

    pcd1 = o3d.io.read_point_cloud(path1)
    pcd2 = o3d.io.read_point_cloud(path2)

    n1, n2 = len(pcd1.points), len(pcd2.points)
    reduction = (1 - n2 / n1) * 100 if n1 > 0 else 0

    print(f"  {'Metric':<30} {'Raw':>12} {'Preprocessed':>14} {'Change':>10}")
    print(f"  {'─' * 70}")
    print(f"  {'Points':<30} {n1:>12,} {n2:>14,} {f'-{reduction:.1f}%':>10}")
    print(f"  {'Has colors':<30} {str(pcd1.has_colors()):>12} {str(pcd2.has_colors()):>14}")
    print(f"  {'Has normals':<30} {str(pcd1.has_normals()):>12} {str(pcd2.has_normals()):>14}")

    for label, pcd in [("Raw", pcd1), ("Preprocessed", pcd2)]:
        pts = np.asarray(pcd.points)
        if len(pts) > 0:
            bb = pts.max(axis=0) - pts.min(axis=0)
            print(f"  {label + ' bbox (m)':<30} {f'{bb[0]:.2f}x{bb[1]:.2f}x{bb[2]:.2f}':>12}")


def scan_all_depths(directory: str, prefix: str = "depth"):
    """
    Scan all .npy depth files in a directory and produce a summary table.
    """
    pattern = os.path.join(directory, f"{prefix}_*.npy")
    files = sorted(glob.glob(pattern))

    print(f"\n{'=' * 60}")
    print(f"  DEPTH MAP SCAN: {directory}")
    print(f"  Found {len(files)} .npy files matching '{prefix}_*.npy'")
    print(f"{'=' * 60}")

    if len(files) == 0:
        print("  No files found! Check your data_root path.")
        return

    print(f"\n  {'File':<25} {'Shape':>14} {'Valid%':>8} {'Min(m)':>8} {'Max(m)':>8} {'Status':<15}")
    print(f"  {'─' * 80}")

    good, bad = 0, 0
    for f in files:
        basename = os.path.basename(f)[:24]
        try:
            raw = np.load(f)
            if raw.ndim == 3:
                raw = raw[:, :, 0]

            valid = np.isfinite(raw) & (raw > 0)
            valid_pct = valid.sum() / raw.size * 100

            if valid.any():
                vd = raw[valid]
                status = "OK" if valid_pct > 10 else "LOW COVERAGE"
                if valid_pct <= 10:
                    bad += 1
                else:
                    good += 1
                print(f"  {basename:<25} {str(raw.shape):>14} {valid_pct:>7.1f}% {vd.min():>7.3f} {vd.max():>7.3f}  {status}")
            else:
                bad += 1
                print(f"  {basename:<25} {str(raw.shape):>14} {'0.0%':>8} {'---':>8} {'---':>8}  EMPTY")
        except Exception as e:
            bad += 1
            print(f"  {basename:<25} {'ERROR':>14} {str(e)[:40]}")

    print(f"\n  Summary: {good} good, {bad} problematic, {len(files)} total")


def visualize_cloud(ply_path: str):
    """Open an interactive 3D viewer for a point cloud."""
    if o3d is None:
        print("ERROR: open3d required")
        return

    pcd = o3d.io.read_point_cloud(ply_path)
    print(f"Opening viewer for {os.path.basename(ply_path)} ({len(pcd.points):,} points)")
    print("Controls: left-drag=rotate, right-drag=pan, scroll=zoom, Q=quit")

    # If no colors, color by height (Y or Z axis)
    if not pcd.has_colors():
        points = np.asarray(pcd.points)
        heights = points[:, 1]  # Y axis (adjust if your up-axis is different)
        h_norm = (heights - heights.min()) / max(heights.max() - heights.min(), 1e-6)
        # Cool-to-warm colormap
        colors = np.zeros((len(points), 3))
        colors[:, 0] = h_norm        # R increases with height
        colors[:, 1] = 0.3           # constant G
        colors[:, 2] = 1.0 - h_norm  # B decreases with height
        pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries(
        [pcd],
        window_name=f"Point Cloud: {os.path.basename(ply_path)}",
        width=1200,
        height=800,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect depth maps and point clouds at any pipeline stage"
    )
    parser.add_argument("--depth", help="Inspect a single .npy depth map")
    parser.add_argument("--pointcloud", help="Inspect a single .ply point cloud")
    parser.add_argument("--compare", nargs=2, help="Compare two .ply files (raw vs preprocessed)")
    parser.add_argument("--scan-all", help="Scan all .npy files in a directory")
    parser.add_argument("--prefix", default="depth", help="Filename prefix for --scan-all")
    parser.add_argument("--visualize", help="Open 3D viewer for a .ply file")

    args = parser.parse_args()

    if args.depth:
        inspect_depth_map(args.depth)
    elif args.pointcloud:
        inspect_pointcloud(args.pointcloud)
    elif args.compare:
        compare_clouds(args.compare[0], args.compare[1])
    elif args.scan_all:
        scan_all_depths(args.scan_all, args.prefix)
    elif args.visualize:
        visualize_cloud(args.visualize)
    else:
        parser.print_help()
        print("\n  TIP: Start with --scan-all to check your depth maps before running the pipeline.")


if __name__ == "__main__":
    main()
