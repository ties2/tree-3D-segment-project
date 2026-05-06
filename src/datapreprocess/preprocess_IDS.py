"""
Point Cloud Preprocessor - Peren 2.0
--------------------------------------
Optimized for pear orchard branch segmentation.
Handles both raw ZED SVO extractions and projected IDS 2D-to-3D clouds.

This script performs:
1. High-resolution voxel downsampling (4mm).
2. Intelligent Ground Removal using RANSAC (safeguards horizontal branches).
3. DBSCAN clustering to isolate the tree structure.
4. Consistent surface normal estimation for PTv3 / LitePT training.
"""

import open3d as o3d
import numpy as np
import os
import glob
import argparse
from plyfile import PlyData

# ============================================================
# TUNING PARAMETERS
# ============================================================
VOXEL_SIZE       = 0.004   # 4mm resolution (preserves thin branches)
RADIUS_NB_POINTS = 2       # Min neighbors for radius filter
RADIUS_CHECK     = 0.010   # 10mm search radius
NB_NEIGHBORS     = 10      # Neighbors for statistical filter
STD_RATIO        = 6.0     # Sensitivity for statistical filter (higher = less aggressive)
DBSCAN_EPS       = 0.08    # 8cm cluster connection distance
DBSCAN_MIN_PTS   = 10      # Min points for a valid cluster
NORMAL_RADIUS    = 0.020   # Radius for normal estimation
NORMAL_MAX_NN    = 20      # Max neighbors for normals
ORIENT_K         = 8       # Consistency factor for normal orientation

# ============================================================
# CORE PROCESSING FUNCTIONS
# ============================================================
def load_ply_safe(ply_path):
    """Safely loads PLY files, handling missing colors or corrupted ends."""
    try:
        plydata = PlyData.read(ply_path)
        v = plydata['vertex']
        x = v['x'].astype(np.float64)
        y = v['y'].astype(np.float64)
        z = v['z'].astype(np.float64)

        last_valid = len(x)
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

def remove_ground_smart(pcd, y_cutoff_fraction=0.20):
    """
    Combines RANSAC with a safe height cutoff.
    Only applies plane detection to the bottom X% of the tree
    to prevent accidental deletion of low-hanging horizontal branches.
    """
    points = np.asarray(pcd.points)

    y_min = points[:, 1].min()
    y_max = points[:, 1].max()
    y_threshold = y_min + (y_max - y_min) * y_cutoff_fraction

    # Split cloud into top and bottom sections
    low_indices = np.where(points[:, 1] < y_threshold)[0]
    high_indices = np.where(points[:, 1] >= y_threshold)[0]

    if len(low_indices) < 10:
        return pcd # Not enough points to find a ground plane

    pcd_low = pcd.select_by_index(low_indices.tolist())

    # Apply RANSAC ONLY to the bottom section
    try:
        plane_model, inliers = pcd_low.segment_plane(
            distance_threshold=0.04,
            ransac_n=3,
            num_iterations=500
        )
        # Create a mask to remove the ground inliers from the bottom section
        ground_mask = np.zeros(len(low_indices), dtype=bool)
        ground_mask[inliers] = True
        keep_from_low = low_indices[~ground_mask]
    except:
        keep_from_low = low_indices # Fallback if RANSAC fails

    # Merge the cleaned bottom section with the untouched top section
    final_indices = np.concatenate([keep_from_low, high_indices])
    return pcd.select_by_index(final_indices.tolist())

def keep_large_clusters(pcd, eps=0.08, min_points=10, keep_top_n=3):
    """
    Keeps several large clusters instead of just the single largest one.
    Crucial because separated branches shouldn't be deleted.
    """
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))

    if labels.max() < 0:
        return pcd

    unique, counts = np.unique(labels[labels >= 0], return_counts=True)
    sorted_idx = np.argsort(counts)[::-1]

    # Select top N clusters that are reasonably large
    max_count = counts[sorted_idx[0]]
    top_labels = [
        unique[sorted_idx[i]]
        for i in range(min(keep_top_n, len(unique)))
        if counts[sorted_idx[i]] > max_count * 0.05
    ]

    keep_mask = np.isin(labels, top_labels)
    return pcd.select_by_index(np.where(keep_mask)[0].tolist())

def preprocess_tree(ply_path, output_path):
    """Executes the full cleaning pipeline on a single file."""
    pcd = load_ply_safe(ply_path)
    if pcd is None: return

    print(f"--- Processing: {os.path.basename(ply_path)} ---")
    print(f"  [1/7] Initial points: {len(pcd.points):,}")

    # Fix Coordinate System (If Y is flipped, common in ZED)
    points = np.asarray(pcd.points).copy()
    median_y = np.median(points[:, 1])
    if median_y < 0:
        points[:, 1] = -points[:, 1]
        pcd.points = o3d.utility.Vector3dVector(points)

    # 1. Voxel Downsample
    pcd = pcd.voxel_down_sample(VOXEL_SIZE)
    print(f"  [2/7] After voxel downsample: {len(pcd.points):,}")

    # 2. Radius Outlier Removal
    _, ind = pcd.remove_radius_outlier(nb_points=RADIUS_NB_POINTS, radius=RADIUS_CHECK)
    pcd = pcd.select_by_index(ind)
    print(f"  [3/7] After radius filter: {len(pcd.points):,}")

    # 3. Smart Ground Removal
    pcd = remove_ground_smart(pcd, y_cutoff_fraction=0.20)
    print(f"  [4/7] After ground removal: {len(pcd.points):,}")

    # 4. Statistical Outlier Removal
    _, ind = pcd.remove_statistical_outlier(nb_neighbors=NB_NEIGHBORS, std_ratio=STD_RATIO)
    pcd = pcd.select_by_index(ind)
    print(f"  [5/7] After statistical filter: {len(pcd.points):,}")

    # 5. DBSCAN Clustering
    pcd = keep_large_clusters(pcd, eps=DBSCAN_EPS, min_points=DBSCAN_MIN_PTS, keep_top_n=3)
    print(f"  [6/7] After clustering: {len(pcd.points):,}")

    if len(pcd.points) < 100:
        print(f"  ❌ Error: Point cloud is empty after filtering!")
        return

    # 6. Estimate Normals (Required for LitePT)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS, max_nn=NORMAL_MAX_NN))
    pcd.orient_normals_consistent_tangent_plane(k=ORIENT_K)
    print("  [7/7] Surface normals calculated.")

    # Save
    o3d.io.write_point_cloud(output_path, pcd)
    print(f"  ✅ Saved to: {output_path}\n")

# ============================================================
# MAIN ROUTING LOGIC
# ============================================================
def run_preprocessing(dataset_choice):
    """
    Routes the preprocessing based on user selection.
    """
    # Base directory of the project
    base_dir = "/"

    # ---------------------------------------------------------
    # 1. Process ZED Data (From SVO extractions)
    # ---------------------------------------------------------
    if dataset_choice in ['zed', 'all']:
        print("\n" + "="*50)
        print("🟢 Starting ZED (SVO) Data Processing")
        print("="*50)
        for svo_name in ['svo1', 'svo2', 'svo3']:
            target_path = os.path.join(base_dir, "data", "extracted_svo", svo_name)
            output_dir = os.path.join(target_path, 'preprocessed')

            ply_files = sorted(glob.glob(os.path.join(target_path, '*.ply')))
            if not ply_files:
                print(f"⚠️ [SKIP] No files found in {target_path}")
                continue

            os.makedirs(output_dir, exist_ok=True)
            print(f"Folder {svo_name} | Found {len(ply_files)} files")

            for f in ply_files:
                out = os.path.join(output_dir, os.path.basename(f))
                preprocess_tree(f, out)

    # ---------------------------------------------------------
    # 2. Process IDS Data (From 2D-to-3D projection)
    # ---------------------------------------------------------
    if dataset_choice in ['ids', 'all']:
        print("\n" + "="*50)
        print("🔵 Starting IDS Data Processing (Projected Clouds)")
        print("="*50)
        ids_input_dir = os.path.join(base_dir, "data", "output", "raw_pointclouds")
        ids_output_dir = os.path.join(base_dir, "data", "output", "preprocessed")

        ids_ply_files = sorted(glob.glob(os.path.join(ids_input_dir, "*.ply")))

        if ids_ply_files:
            os.makedirs(ids_output_dir, exist_ok=True)
            print(f"Found {len(ids_ply_files)} files in IDS folder")
            for f in ids_ply_files:
                out_path = os.path.join(ids_output_dir, os.path.basename(f))
                preprocess_tree(f, out_path)
        else:
            print(f"⚠️ [SKIP] No PLY files found in {ids_input_dir}")

    # ---------------------------------------------------------
    # 3. Process HOPS Data (Apple trees)
    # ---------------------------------------------------------
    if dataset_choice in ['hops', 'all']:
        print("\n" + "="*50)
        print("🍎 Starting HOPS Data Processing")
        print("="*50)
        # Adjust HOPS paths based on your actual directory structure
        hops_input_dir = os.path.join(base_dir, "hops", "demo_fixed")
        hops_output_dir = os.path.join(base_dir, "hops", "preprocessed")

        hops_ply_files = sorted(glob.glob(os.path.join(hops_input_dir, "*_raw.ply")))

        if hops_ply_files:
            os.makedirs(hops_output_dir, exist_ok=True)
            print(f"Found {len(hops_ply_files)} raw files in HOPS folder")
            for f in hops_ply_files:
                out_path = os.path.join(hops_output_dir, os.path.basename(f))
                preprocess_tree(f, out_path)
        else:
            print(f"⚠️ [SKIP] No raw PLY files found in {hops_input_dir}")

    print("\n🎉 Preprocessing Operations Completed Successfully!")


if __name__ == "__main__":
    # Setup Command Line Interface (CLI) arguments
    parser = argparse.ArgumentParser(description="Point Cloud Preprocessing for Peren 2.0")

    parser.add_argument(
        '-d', '--dataset',
        type=str,
        choices=['zed', 'ids', 'hops', 'all'],
        required=True,
        help="Select the dataset to process: zed, ids, hops, or all"
    )

    args = parser.parse_args()

    # Execute the routing function with the user's choice
    run_preprocessing(args.dataset)