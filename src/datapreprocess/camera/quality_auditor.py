"""
Point Cloud Quality Auditor (ZED Calibration Check)
--------------------------------------------------
Robust version that exports results to 'output_quality.csv'
and logs to 'peren2_pipeline.log'.
"""

import open3d as o3d
import numpy as np
import glob
import os
import sys
import csv
from plyfile import PlyData

# 1. Dynamically find the Project Root to fix imports and data paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Add PROJECT_ROOT to sys.path
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging import LoggerSingleton, get_dataset_dir

# Initialize Global Logger
LoggerSingleton.setup_logger()
logger = LoggerSingleton.get_logger("QualityAuditor")

def run_quality_check():
    # Path handling
    dataset_base = os.environ.get('PEREN_DATASET_DIR', os.path.join(PROJECT_ROOT, 'data'))
    # input_dir = os.path.join(dataset_base, 'Peren_2_old', '1st_collection', 'zed', 'vhaag-Marcus','preprocessed')
    input_dir = os.path.join(dataset_base, 'Peren_2_old', '1st_collection', 'zed', 'Wim','preprocessed')

    # CSV path: same folder as this script
    csv_path = os.path.join(SCRIPT_DIR, "../output_quality.csv")

    if not os.path.exists(input_dir):
        logger.error(f"DIRECTORY NOT FOUND: {input_dir}")
        return

    ply_files = sorted(glob.glob(os.path.join(input_dir, 'point_cloud_PLY_*.ply')))

    if not ply_files:
        logger.error(f"No .ply files found in: {input_dir}")
        return

    logger.info(f"=== STARTING QUALITY AUDIT: {len(ply_files)} FILES ===")

    # List to store data for CSV
    audit_results = []

    for f in ply_files:
        filename = os.path.basename(f)
        try:
            plydata = PlyData.read(f)
            v = plydata['vertex']

            x = v['x'].astype(np.float64)
            y = v['y'].astype(np.float64)
            z = v['z'].astype(np.float64)

            valid_mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            total_pts = len(valid_mask)
            invalid_count = np.sum(~valid_mask)
            invalid_pct = (invalid_count / total_pts) * 100 if total_pts > 0 else 0

            z_v = z[valid_mask]

            if len(z_v) == 0:
                logger.warning(f"  [!] {filename} contains zero valid points.")
                continue

            # Calculate stats
            z_min, z_max = z_v.min(), z_v.max()
            z_mean = z_v.mean()
            z_std = z_v.std()

            status = "NOISY" if z_std > 0.4 else "OK"

            # Log to console
            logger.info(f"AUDIT: {filename} | Pts: {total_pts:,} | Noise: {z_std:.3f}m | Status: {status}")

            # Append to results list
            audit_results.append({
                "filename": filename,
                "total_points": total_pts,
                "invalid_pct": round(invalid_pct, 4),
                "z_min": round(z_min, 3),
                "z_max": round(z_max, 3),
                "z_mean": round(z_mean, 3),
                "z_std": round(z_std, 3),
                "status": status
            })

        except Exception as e:
            logger.error(f"  Failed to audit {filename}: {e}")

    # --- SAVE TO CSV ---
    if audit_results:
        keys = audit_results[0].keys()
        with open(csv_path, 'w', newline='') as output_file:
            dict_writer = csv.DictWriter(output_file, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(audit_results)

        logger.info(f"=== AUDIT COMPLETE. Results saved to: {csv_path} ===")

if __name__ == "__main__":
    run_quality_check()