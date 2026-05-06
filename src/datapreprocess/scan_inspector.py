"""
Point Cloud Dataset Inventory & Spatial Auditor
----------------------------------------------
Robust pathing version that works with or without 'source setup_env.sh'
"""

import open3d as o3d
import numpy as np
import glob
import os
import sys

# 1. Dynamically find the Project Root
# __file__ is /home/student/Paren/datapreprocess/scan_inspector.py
# dirname(__file__) is /home/student/Paren/datapreprocess
# dirname(dirname(__file__)) is /home/student/Paren
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Add PROJECT_ROOT to sys.path so 'import src' works
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging import LoggerSingleton

# Initialize Global Logger
LoggerSingleton.setup_logger()
logger = LoggerSingleton.get_logger("ScanInspector")

# --- Configuration ---
DISTANCE_THRESHOLD = 0.20

def get_scan_info(file_path):
    """Reads PLY and extracts spatial centroid and metadata."""
    try:
        pcd = o3d.io.read_point_cloud(file_path)
        if pcd.is_empty():
            return None

        center = pcd.get_center()
        points = len(pcd.points)

        name = os.path.basename(file_path)
        parts = name.replace('.ply', '').split('-')

        try:
            # point_cloud_PLY_..._HH-MM-SS.ply
            timestamp = f"{parts[-3]}:{parts[-2]}:{parts[-1]}"
        except IndexError:
            timestamp = "Unknown"

        return {
            "path": file_path,
            "xz": np.array([center[0], center[2]]),
            "timestamp": timestamp,
            "points": points,
            "center": center
        }
    except Exception as e:
        logger.error(f"Error reading {file_path}: {e}")
        return None

def run_inventory():
    # Use environment variable IF it exists, otherwise use our calculated PROJECT_ROOT
    dataset_dir = os.environ.get('PEREN_DATASET_DIR', os.path.join(PROJECT_ROOT, 'data'))

    # Build target path
    target_subpath = 'Peren_2_old/1st_collection/zed/vhaag-Marcus/preprocessed'
    target_dir = os.path.join(dataset_dir, target_subpath)

    logger.info(f"Root identified as: {PROJECT_ROOT}")
    logger.info(f"Searching in: {target_dir}")

    if not os.path.exists(target_dir):
        logger.error(f"DIRECTORY NOT FOUND: {target_dir}")
        return

    ply_files = sorted(glob.glob(os.path.join(target_dir, 'point_cloud_PLY_*.ply')))

    if not ply_files:
        logger.error(f"No .ply files found. Verify that preprocessing was successful.")
        return

    # Process and Cluster
    scans = [info for f in ply_files if (info := get_scan_info(f))]

    clusters = []
    for scan in scans:
        found_cluster = False
        for cluster in clusters:
            dist = np.linalg.norm(scan['xz'] - cluster[0]['xz'])
            if dist < DISTANCE_THRESHOLD:
                cluster.append(scan)
                found_cluster = True
                break
        if not found_cluster:
            clusters.append([scan])

    # --- Output Table ---
    header = f"{'Tree ID':<12} {'Scan #':<8} {'Timestamp':<12} {'Points':<12} {'X Center':<10} {'Z Center':<10}"
    print(f"\n=== SPATIAL INVENTORY: {len(scans)} SCANS ===")
    print(header)
    print("-" * len(header))

    for tree_id, cluster in enumerate(clusters, 1):
        for i, scan in enumerate(cluster):
            tree_label = f"TREE_{tree_id:02d}" if i == 0 else ""
            print(f"{tree_label:<12} {i+1:<8} {scan['timestamp']:<12} {scan['points']:<12,} "
                  f"{scan['center'][0]:<10.3f} {scan['center'][2]:<10.3f}")
        print("-" * len(header))

    logger.info(f"Audit Complete. Found {len(clusters)} Unique Trees.")

if __name__ == "__main__":
    run_inventory()