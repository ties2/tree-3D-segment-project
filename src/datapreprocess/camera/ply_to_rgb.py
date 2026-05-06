"""
ply_to_rgb.py — Peren 4.0
Generates 3-view orthographic visualizations from preprocessed PLY files.
Fixes: Y-flip, ground removal, faster voxel, correct aspect ratio
"""

import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
from plyfile import PlyData
import glob, os


def load_zed_ply(path):
    """
    Loads PLY, normalizes colors, applies Y-flip and denoising.
    Returns cleaned Open3D PointCloud ready for visualization.
    """
    plydata = PlyData.read(path)
    v = plydata['vertex']

    xyz = np.stack([v['x'], v['y'], v['z']], axis=1).astype(np.float32)
    rgb = np.stack([
        v['red'].astype(np.float32)   / 255.0,
        v['green'].astype(np.float32) / 255.0,
        v['blue'].astype(np.float32)  / 255.0,
        ], axis=1)

    # Filter non-finite values
    valid = np.isfinite(xyz).all(axis=1)
    xyz   = xyz[valid]
    rgb   = rgb[valid]

    # [FIX 1] Y-axis flip — ZED sometimes inverts Y
    median_y = np.median(xyz[:, 1])
    # if median_y < 0:
    #     print(f"    Y-flip applied (median_y={median_y:.3f})")
    #     xyz[:, 1] = -xyz[:, 1]
    xyz[:, 1] = -xyz[:, 1]
    print(f"    Y-flip applied (ZED camera convention)")

    pcd        = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)

    # [FIX 2] Faster voxel (2cm instead of 1cm)
    pcd = pcd.voxel_down_sample(voxel_size=0.02)

    # Radius Outlier Removal
    pcd, _ = pcd.remove_radius_outlier(nb_points=6, radius=0.04)

    # Statistical Outlier Removal
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # [FIX 3] Remove ground (bottom 20%)
    pts   = np.asarray(pcd.points)
    y_min = pts[:, 1].min()
    y_max = pts[:, 1].max()
    mask  = pts[:, 1] > (y_min + (y_max - y_min) * 0.20)
    pcd   = pcd.select_by_index(np.where(mask)[0])

    return pcd


def save_point_cloud_views(pcd, output_path):
    """
    Generates and saves a 3-view orthographic projection.
    Views: Top (X-Z), Front (X-Y), Side (Z-Y)
    """
    pts  = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors)

    if len(pts) == 0:
        print("    WARNING: empty point cloud, skipping.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('#1a1a1a')

    views = [
        (pts[:, 0], pts[:, 2], 'Top View (X-Z)',   'X (m)', 'Z depth (m)'),
        (pts[:, 0], pts[:, 1], 'Front View (X-Y)', 'X (m)', 'Y height (m)'),
        (pts[:, 2], pts[:, 1], 'Side View (Z-Y)',  'Z depth (m)', 'Y height (m)'),
    ]

    for ax, (x, y, title, xlabel, ylabel) in zip(axes, views):
        ax.scatter(x, y, c=cols, s=0.3, alpha=0.8)
        ax.set_title(title,   color='white', fontsize=13, fontweight='bold')
        ax.set_xlabel(xlabel, color='gray',  fontsize=9)
        ax.set_ylabel(ylabel, color='gray',  fontsize=9)
        ax.set_facecolor('#1a1a1a')
        ax.tick_params(colors='white')
        ax.set_aspect('equal')

        # Draw Y=0 reference line (ground level)
        if 'Y' in ylabel:
            ax.axhline(y=0, color='yellow', linewidth=0.5,
                       linestyle='--', alpha=0.4, label='ground')

    # Stats annotation
    n_pts = len(pts)
    y_range = pts[:, 1].max() - pts[:, 1].min()
    fig.suptitle(
        f"{os.path.basename(output_path).replace('_preview.png','')} | "
        f"{n_pts:,} pts | height={y_range:.2f}m",
        color='white', fontsize=11, y=1.01
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor='#1a1a1a')
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Process all three SVOs
    svo_dirs = [
        '../data/extracted_svo/svo1/preprocessed',
        '../data/extracted_svo/svo2/preprocessed',
        '../data/extracted_svo/svo3/preprocessed',
    ]

    total_found   = 0
    total_saved   = 0
    total_skipped = 0
    total_errors  = 0

    for base_data_path in svo_dirs:
        if not os.path.isdir(base_data_path):
            print(f"[SKIP] Directory not found: {base_data_path}")
            continue

        ply_files = sorted(glob.glob(
            os.path.join(base_data_path, '**/*.ply'), recursive=True
        ))
        total_found += len(ply_files)
        print(f"\n{'='*55}")
        print(f"  {base_data_path}")
        print(f"  Found {len(ply_files)} PLY files")
        print(f"{'='*55}")

        for path in ply_files:
            folder    = os.path.dirname(path)
            file_name = os.path.basename(path).replace('.ply', '')
            out_dir   = os.path.join(folder, 'images_of_ply')
            os.makedirs(out_dir, exist_ok=True)
            out_file  = os.path.join(out_dir, f"{file_name}_preview.png")

            if os.path.exists(out_file):
                print(f"  [SKIP] {file_name}")
                total_skipped += 1
                continue

            try:
                print(f"  Processing: {file_name}...")
                pcd = load_zed_ply(path)
                save_point_cloud_views(pcd, out_file)
                print(f"    → Saved: {out_file}")
                total_saved += 1
            except Exception as e:
                print(f"    [ERROR] {file_name}: {e}")
                total_errors += 1

    print(f"\n{'='*55}")
    print(f"  DONE")
    print(f"  Found:   {total_found}")
    print(f"  Saved:   {total_saved}")
    print(f"  Skipped: {total_skipped}")
    print(f"  Errors:  {total_errors}")
    print(f"{'='*55}")