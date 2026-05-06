# """
# Point Cloud Preprocessor - Peren 2.0
# --------------------------------------
# Optimized for pear orchard branch segmentation. This script performs:
# 1. High-resolution voxel downsampling (1mm).
# 2. Ground height cutoff based on ZED camera calibration.
# 3. DBSCAN clustering to isolate the tree structure.
# 4. Consistent surface normal estimation for PTv3 training.
# """
#
# import open3d as o3d
# import numpy as np
# import os
# import glob
# import shutil
# from plyfile import PlyData
#
# # Import your custom logging and environment utils
# from src.utils.logging import LoggerSingleton, get_dataset_dir
#
# # Initialize Global Logger
# LoggerSingleton.setup_logger()
# logger = LoggerSingleton.get_logger("Preprocessor")
#
# # --- Tuning Knobs (Global Constants) ---
# VOXEL_SIZE       = 0.001   # (m) 1mm resolution
# RADIUS_NB_POINTS = 2       # Min neighbors for radius filter
# RADIUS_CHECK     = 0.008   # (m) 8mm search radius
# NB_NEIGHBORS     = 4       # Neighbors for statistical filter
# STD_RATIO        = 10.0    # Sensitivity for statistical filter
# DBSCAN_EPS       = 0.05    # (m) Cluster connection distance
# DBSCAN_MIN_PTS   = 20      # Min points for a valid cluster
# GROUND_CUTOFF    = 0.30    # Fraction of Y-range to remove (Ground)
# NORMAL_RADIUS    = 0.015   # (m) Radius for normal estimation
# NORMAL_MAX_NN    = 15      # Max neighbors for normals
# ORIENT_K         = 6       # Consistency factor for normal orientation
#
#
# def load_ply_safe(ply_path):
#     """Loads PLY data and handles potential truncation or missing colors."""
#     try:
#         plydata = PlyData.read(ply_path)
#         v = plydata['vertex']
#
#         x = v['x'].astype(np.float64)
#         y = v['y'].astype(np.float64)
#         z = v['z'].astype(np.float64)
#
#         # Handle truncated files (common in interrupted ZED captures)
#         last_valid = len(x)
#         if not np.isfinite(x[-1]) or not np.isfinite(y[-1]) or not np.isfinite(z[-1]):
#             last_valid -= 1
#             logger.warning(f"  Dropped 1 truncated vertex in {os.path.basename(ply_path)}")
#
#         points = np.stack([x[:last_valid], y[:last_valid], z[:last_valid]], axis=1)
#
#         pcd = o3d.geometry.PointCloud()
#         pcd.points = o3d.utility.Vector3dVector(points)
#
#         # Handle Color if present
#         if all(c in v.data.dtype.names for c in ('red', 'green', 'blue')):
#             r = v['red'][:last_valid].astype(np.float64) / 255.0
#             g = v['green'][:last_valid].astype(np.float64) / 255.0
#             b = v['blue'][:last_valid].astype(np.float64) / 255.0
#             pcd.colors = o3d.utility.Vector3dVector(np.stack([r, g, b], axis=1))
#
#         return pcd
#     except Exception as e:
#         logger.error(f"Failed to load {ply_path}: {e}")
#         return None
#
#
# def remove_ground_height_cutoff(pcd, cutoff_fraction=0.26):
#     """Cuts the bottom portion of the point cloud (Orchard Floor)."""
#     bounds = pcd.get_axis_aligned_bounding_box()
#     min_b = np.asarray(bounds.min_bound).copy()
#     max_b = np.asarray(bounds.max_bound).copy()
#
#     y_range = max_b[1] - min_b[1]
#     min_b[1] = min_b[1] + y_range * cutoff_fraction
#
#     pcd_clean = pcd.crop(o3d.geometry.AxisAlignedBoundingBox(
#         min_bound=min_b, max_bound=max_b))
#     return pcd_clean
#
#
# def keep_largest_cluster(pcd, eps=0.05, min_points=20):
#     """Removes disconnected noise using DBSCAN clustering."""
#     labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
#
#     if labels.max() < 0:
#         logger.warning("  No clusters found during DBSCAN.")
#         return pcd
#
#     unique, counts = np.unique(labels[labels >= 0], return_counts=True)
#     largest_label = unique[np.argmax(counts)]
#
#     return pcd.select_by_index(np.where(labels == largest_label)[0].tolist())
#
#
# def preprocess_tree(ply_path, output_path):
#     """Full pipeline: Clean -> Denoise -> Cluster -> Normals."""
#     pcd = load_ply_safe(ply_path)
#     if pcd is None: return None
#
#     # 1. Voxel Downsample
#     pcd = pcd.voxel_down_sample(VOXEL_SIZE)
#
#     # 2. Radius Outlier Removal
#     _, ind = pcd.remove_radius_outlier(nb_points=RADIUS_NB_POINTS, radius=RADIUS_CHECK)
#     pcd = pcd.select_by_index(ind)
#
#     # 3. Ground Removal
#     pcd = remove_ground_height_cutoff(pcd, GROUND_CUTOFF)
#
#     # 4. Statistical Outlier Removal
#     _, ind = pcd.remove_statistical_outlier(nb_neighbors=NB_NEIGHBORS, std_ratio=STD_RATIO)
#     pcd = pcd.select_by_index(ind)
#
#     # 5. DBSCAN Clustering
#     pcd = keep_largest_cluster(pcd, eps=DBSCAN_EPS, min_points=DBSCAN_MIN_PTS)
#
#     if len(pcd.points) == 0:
#         logger.error(f"  Empty cloud after processing {os.path.basename(ply_path)}")
#         return None
#
#     # 6. Estimate Normals (Required for PTv3)
#     pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
#         radius=NORMAL_RADIUS, max_nn=NORMAL_MAX_NN))
#     pcd.orient_normals_consistent_tangent_plane(k=ORIENT_K)
#
#     # Save
#     o3d.io.write_point_cloud(output_path, pcd)
#     return pcd
#
#
# def run_preprocessing():
#     """Main loop: Finds files based on environment and processes them."""
#     # Use environment variables from setup_env.sh
#     dataset_base = get_dataset_dir()
#
#     # Targeting the Wim folder as per your requirement
#     # target_path = os.path.join(dataset_base, 'Peren_2_old', '1st_collection', 'zed', 'Wim')
#     # Change this line in run_preprocessing():
#     target_path = "/home/student/Paren/data/extracted_svo/svo1"
#     output_dir  = os.path.join(target_path, 'preprocessed')
#
#     logger.info(f"Scanning directory: {target_path}")
#
#     # Prepare Output Folder
#     if os.path.exists(output_dir):
#         shutil.rmtree(output_dir)
#         logger.info(f"Cleared existing folder: {output_dir}")
#     os.makedirs(output_dir)
#
#     # Find Files
#     ply_files = sorted(glob.glob(os.path.join(target_path, '*.ply')))
#
#     if not ply_files:
#         logger.error(f"No PLY files found in {target_path}")
#         return
#
#     logger.info(f"Found {len(ply_files)} files. Starting processing pipeline...")
#
#     for f in ply_files:
#         filename = os.path.basename(f)
#         out_path = os.path.join(output_dir, filename)
#
#         logger.info(f"Processing: {filename}")
#         preprocess_tree(f, out_path)
#
#     logger.info(f"Pipeline Complete. Cleaned data saved to: {output_dir}")
#
#
# if __name__ == "__main__":
#     run_preprocessing()
"""
Point Cloud Preprocessor - Peren 2.0 (UPDATED)
--------------------------------------
Optimized for pear orchard branch segmentation. This script performs:
1. High-resolution voxel downsampling (2mm for optimal speed/quality).
2. Intelligent Ground Removal using RANSAC (No blind cutoffs).
3. DBSCAN clustering to isolate the tree structure.
4. Consistent surface normal estimation for PTv3 training.
"""

import open3d as o3d
import numpy as np
import os
import glob
import shutil
import argparse
from plyfile import PlyData

# Import your custom logging and environment utils
from src.utils.logging import LoggerSingleton, get_dataset_dir
#
# # Initialize Global Logger
# LoggerSingleton.setup_logger()
# logger = LoggerSingleton.get_logger("Preprocessor")

###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("preprocess")  # → logs to logs/skeletonize.log
log.info("Starting preprocess...")


# Adjusted Parameters
VOXEL_SIZE       = 0.004   # 4mm — Slightly larger to preserve thin branches
RADIUS_NB_POINTS = 2
RADIUS_CHECK     = 0.010   # 10mm — Larger for sparse branches
NB_NEIGHBORS     = 10      # Reduced from 20 → keeps thin branches
STD_RATIO        = 6.0     # Increased from 3.0 → less aggressive filtering
DBSCAN_EPS       = 0.08    # Reduced from 10cm → better branch separation
DBSCAN_MIN_PTS   = 10      # Reduced from 20 → thinner branches are preserved
NORMAL_RADIUS    = 0.020   # Slightly larger for sparse branches
NORMAL_MAX_NN    = 20
ORIENT_K         = 8


def load_ply_safe(ply_path):
    """Safely loads PLY files, handling ZED camera idiosyncrasies."""
    try:
        plydata = PlyData.read(ply_path)
        v = plydata['vertex']
        x = v['x'].astype(np.float64)
        y = v['y'].astype(np.float64)
        z = v['z'].astype(np.float64)

        last_valid = len(x)
        # Check for trailing NaNs or corrupted points
        if not np.isfinite(x[-1]) or not np.isfinite(y[-1]):
            last_valid -= 1

        points = np.stack([x[:last_valid], y[:last_valid], z[:last_valid]], axis=1)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        if all(c in v.data.dtype.names for c in ('red', 'green', 'blue')):
            r = v['red'][:last_valid].astype(np.float64) / 255.0
            g = v['green'][:last_valid].astype(np.float64) / 255.0
            b = v['blue'][:last_valid].astype(np.float64) / 255.0
            pcd.colors = o3d.utility.Vector3dVector(np.stack([r, g, b], axis=1))

        return pcd
    except Exception as e:
        print(f"Error loading {ply_path}: {e}")
        return None

def preprocess_tree(ply_path, output_path, debug=False):
    pcd = load_ply_safe(ply_path)
    if pcd is None: return None

    n_orig = len(pcd.points)
    print(f"  Initial points: {n_orig:,}")

    # STEP 0: Depth isolation (FIRST, before anything else)
    points = np.asarray(pcd.points)
    z = np.abs(points[:, 2])  # absolute Z (ZED Z can be negative)
    depth_mask = (z > 0.3) & (z < 3.0)  # wider range to be safe
    pcd = pcd.select_by_index(np.where(depth_mask)[0])
    print(f"  After depth filter: {len(pcd.points):,}")

    # Then continue with voxel, radius, ground removal, etc.
    pcd = pcd.voxel_down_sample(VOXEL_SIZE)

def remove_ground_smart(pcd, y_cutoff_fraction=0.20):
    """
    Combines RANSAC with a safe height cutoff.

    Previous Issue: RANSAC identified horizontal branches as ground.
    Solution: Only feed the bottom percentage of points into RANSAC.
    """
    points = np.asarray(pcd.points)
    z = points[:, 2]  # ZED: Z = depth (forward)
    # depth_mask = (z > 0.3) & (z < 2.5)
    # pcd = pcd.select_by_index(np.where(depth_mask)[0])
    # print(f"  After depth filter: {len(pcd.points):,}")

    # Isolate only the bottom 15% for RANSAC processing
    y_min = points[:, 1].min()
    y_max = points[:, 1].max()
    y_threshold = y_min + (y_max - y_min) * y_cutoff_fraction

    low_indices = np.where(points[:, 1] < y_threshold)[0]
    high_indices = np.where(points[:, 1] >= y_threshold)[0]

    if len(low_indices) < 10:
        return pcd

    pcd_low = pcd.select_by_index(low_indices.tolist())

    # Apply RANSAC only to the bottom section
    try:
        plane_model, inliers = pcd_low.segment_plane(
            distance_threshold=0.04,
            ransac_n=3,
            num_iterations=500
        )
        # Remove ground points from the bottom section
        ground_mask = np.zeros(len(low_indices), dtype=bool)
        ground_mask[inliers] = True
        keep_from_low = low_indices[~ground_mask]
    except:
        keep_from_low = low_indices

    # Keep all points from the upper section
    final_indices = np.concatenate([keep_from_low, high_indices])
    return pcd.select_by_index(final_indices.tolist())


def remove_double_wall(pcd, voxel_size=0.004):
    """
    Addresses ZED camera artifact: one branch appearing as two point layers.
    Solution: Re-run voxel downsampling with a slightly larger size.
    """
    return pcd.voxel_down_sample(voxel_size * 1.5)


def keep_large_clusters(pcd, eps=0.08, min_points=10, keep_top_n=3):
    """
    Keeps several large clusters instead of just the single largest.
    Crucial because separate branches may be detected as separate clusters.
    """
    labels = np.array(pcd.cluster_dbscan(
        eps=eps, min_points=min_points, print_progress=False
    ))

    if labels.max() < 0:
        print("  No clusters found")
        return pcd

    unique, counts = np.unique(labels[labels >= 0], return_counts=True)

    # Sort clusters by point count (descending)
    sorted_idx = np.argsort(counts)[::-1]

    # Select clusters that are either top N or at least 5% of the largest cluster
    max_count = counts[sorted_idx[0]]
    top_labels = [
        unique[sorted_idx[i]]
        for i in range(min(keep_top_n, len(unique)))
        if counts[sorted_idx[i]] > max_count * 0.05
    ]

    keep_mask = np.isin(labels, top_labels)
    return pcd.select_by_index(np.where(keep_mask)[0].tolist())


def preprocess_tree(ply_path, output_path, debug=False):
    """Revised Preprocessing Pipeline."""
    pcd = load_ply_safe(ply_path)
    if pcd is None: return None

    n_orig = len(pcd.points)
    print(f"  Initial points: {n_orig:,}")
def preprocess_tree(ply_path, output_path, debug=False):
    pcd = load_ply_safe(ply_path)
    if pcd is None: return None

    n_orig = len(pcd.points)
    print(f"  Initial points: {n_orig:,}")

    # ── NEW: Fix ZED coordinate (Y is often flipped) ──────────
    points = np.asarray(pcd.points).copy()
    median_y = np.median(points[:, 1])
    if median_y < 0:
        print(f"  Flipping Y axis (median_y={median_y:.3f})")
        points[:, 1] = -points[:, 1]
        colors = np.asarray(pcd.colors).copy() if pcd.has_colors() else None
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors)

    # 1. Voxel Downsample  ← بقیه کد بدون تغییر
    pcd = pcd.voxel_down_sample(VOXEL_SIZE)
    ...
    # 1. Voxel Downsample
    pcd = pcd.voxel_down_sample(VOXEL_SIZE)
    print(f"  After voxel: {len(pcd.points):,}")

    # 2. Radius Outlier Removal (Mild)
    _, ind = pcd.remove_radius_outlier(
        nb_points=RADIUS_NB_POINTS, radius=RADIUS_CHECK
    )
    pcd = pcd.select_by_index(ind)
    print(f"  After radius filter: {len(pcd.points):,}")

    # 3. Ground Removal (Smart logic - safe for horizontal branches)
    pcd = remove_ground_smart(pcd, y_cutoff_fraction=0.20)
    print(f"  After ground removal: {len(pcd.points):,}")

    # 4. Statistical Outlier (Gentler parameters)
    _, ind = pcd.remove_statistical_outlier(
        nb_neighbors=NB_NEIGHBORS, std_ratio=STD_RATIO
    )
    pcd = pcd.select_by_index(ind)
    print(f"  After statistical filter: {len(pcd.points):,}")

    # 5. DBSCAN — Keep top N large clusters
    pcd = keep_large_clusters(
        pcd, eps=DBSCAN_EPS, min_points=DBSCAN_MIN_PTS, keep_top_n=3
    )
    print(f"  After clustering: {len(pcd.points):,}")

    if len(pcd.points) < 100:
        print(f"  Error: Point cloud is empty!")
        return None

    # 6. Remove Double-Wall artifact (ZED specific)
    pcd = remove_double_wall(pcd, VOXEL_SIZE)
    print(f"  After double-wall removal: {len(pcd.points):,}")

    # 7. Normal Estimation
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=NORMAL_RADIUS, max_nn=NORMAL_MAX_NN
    ))
    pcd.orient_normals_consistent_tangent_plane(k=ORIENT_K)

    o3d.io.write_point_cloud(output_path, pcd)
    print(f" Saved to: {output_path}")
    return pcd


def run_preprocessing():
    dataset_base = get_dataset_dir()

    for svo_name in ['svo1', 'svo2', 'svo3']:
        target_path = os.path.join(
            dataset_base, "extracted_svo", svo_name
        )
        output_dir = os.path.join(target_path, 'preprocessed')

        ply_files = sorted(glob.glob(
            os.path.join(target_path, '*.ply')
        ))
        if not ply_files:
            logger.warning(f"No PLY in {target_path}")
            continue

        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Processing {svo_name}: {len(ply_files)} files")

        for f in ply_files:
            out = os.path.join(output_dir, os.path.basename(f))
            preprocess_tree(f, out)

    logger.info(f"Pipeline Complete. Cleaned data saved to: {output_dir}")


if __name__ == "__main__":
    run_preprocessing()