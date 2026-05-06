import pyzed.sl as sl
import numpy as np
import open3d as o3d
import os, sys, csv
from sklearn.neighbors import NearestNeighbors

# Path configurations (unchanged)
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging import LoggerSingleton
LoggerSingleton.setup_logger()
logger = LoggerSingleton.get_logger("SVO_Pipeline_v3")

def extract_and_audit(svo_relative_path, output_subdir,
                      every_n_frames=15,
                      min_valid_points=5000,
                      max_z_std=3.0):
    """
    Modified version for the orchard environment:
    max_z_std increased from 0.8 to 3.0 to prevent valid tree structures from being filtered out.
    """
    dataset_base   = os.environ.get('PEREN_DATASET_DIR', os.path.join(PROJECT_ROOT, 'data'))
    abs_svo_path   = os.path.join(dataset_base, svo_relative_path)
    if not os.path.isfile(abs_svo_path):
        logger.error(f"FILE NOT FOUND: {abs_svo_path}")
        parent = os.path.dirname(abs_svo_path)
        if os.path.isdir(parent):
            logger.error(f"  Files in {parent}:")
            for f in sorted(os.listdir(parent)):
                logger.error(f"    {f}")
        return
    abs_output_dir = os.path.join(dataset_base, "extracted_svo", output_subdir)
    csv_path       = os.path.join(PROJECT_ROOT, "../output_quality.csv")

    os.makedirs(abs_output_dir, exist_ok=True)

    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.set_from_svo_file(abs_svo_path)
    init_params.coordinate_units = sl.UNIT.METER
    # init_params.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS
    init_params.depth_mode = sl.DEPTH_MODE.ULTRA #it's better for tree or use sl.DEPTH_MODE.QUALITY
    init_params.depth_minimum_distance = 0.3 #was 0.5
    init_params.depth_maximum_distance = 3.0 #5.0
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        logger.error(f"Cannot open: {abs_svo_path}")
        return

    runtime_params = sl.RuntimeParameters()
    pc_mat = sl.Mat()
    frame_idx, saved_count, skipped_noise, skipped_empty = 0, 0, 0, 0
    audit_rows = []

    logger.info(f"Processing: {os.path.basename(svo_relative_path)} | Every {every_n_frames} frames")

    while True:
        grab_err = zed.grab(runtime_params)
        if grab_err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED: break
        if grab_err != sl.ERROR_CODE.SUCCESS:
            frame_idx += 1
            continue

        if frame_idx % every_n_frames == 0:
            zed.retrieve_measure(pc_mat, sl.MEASURE.XYZRGBA)
            raw = pc_mat.get_data()

            xyz = raw[:, :, :3].reshape(-1, 3)
            # Fix Memory Contiguity issue for RGBA
            rgba = raw[:, :, 3].flatten().view(np.uint8).reshape(-1, 4)
            rgb = rgba[:, :3].astype(np.float64) / 255.0

            valid = np.isfinite(xyz).all(axis=1)
            xyz_v, rgb_v = xyz[valid], rgb[valid]

            n_valid = len(xyz_v)
            if n_valid < min_valid_points:
                skipped_empty += 1
                frame_idx += 1
                continue

            z_std = float(np.std(xyz_v[:, 2]))
            quality_status = "OK" if z_std <= max_z_std else "NOISY"

            if quality_status == "NOISY":
                skipped_noise += 1
                frame_idx += 1
                continue

            # Save PLY file
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz_v.astype(np.float64))
            pcd.colors = o3d.utility.Vector3dVector(rgb_v)

            file_name = f"frame_{frame_idx:05d}.ply"
            o3d.io.write_point_cloud(os.path.join(abs_output_dir, file_name), pcd)

            audit_rows.append({
                "source_svo": os.path.basename(svo_relative_path),
                "filename": file_name,
                "valid_points": n_valid,
                "z_std": round(z_std, 4),
                "status": quality_status,
            })
            saved_count += 1
            logger.info(f"  ✅ Frame {frame_idx:05d} | z_std={z_std:.3f}")

        frame_idx += 1

    zed.close()
    logger.info(f"Summary for {output_subdir}: Saved {saved_count} files.")

if __name__ == "__main__":
    recordings = [
        ('Peren_2_old/ZED/HD2K_SN32394865_13-24-37.svo2',           'svo1'),
        ('Peren_2_old/ZED/HD2K_SN32394865_13-24-59.svo2',           'svo2'),
        ('Peren_2_old/ZED-2i_SN32394865_2026-01-23_13-43-41.svo2',  'svo3'),
    ]

    for svo_path, out_subdir in recordings:
        # Set sampling rate based on file length
        sampling_rate = 5 if 'svo3' in out_subdir else 15

        extract_and_audit(
            svo_path,
            out_subdir,
            every_n_frames   = sampling_rate,
            min_valid_points = 5000,
            max_z_std        = 3.0, # New threshold for outdoor environments
        )