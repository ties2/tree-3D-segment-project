import open3d as o3d
import numpy as np
import os, sys
from pathlib import Path

# Path configurations
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging import LoggerSingleton
LoggerSingleton.setup_logger()
logger = LoggerSingleton.get_logger("PLY_to_NPY_Converter")

def convert_ply_to_npy(input_dir, output_dir):
    """
    Scans the input directory EXCLUSIVELY for .ply files inside 'preprocessed' folders,
    converts them to .npy (XYZRGB format), and saves them.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        logger.error(f"Input directory does not exist: {input_path}")
        return

    # Find ALL .ply files, but immediately filter out any that aren't inside a 'preprocessed' folder
    all_ply_files = input_path.rglob("*.ply")
    ply_files = [p for p in all_ply_files if p.parent.name == "preprocessed"]

    if not ply_files:
        logger.warning(f"No preprocessed .ply files found in {input_path}")
        return

    logger.info(f"Found {len(ply_files)} preprocessed PLY files. Starting conversion...")

    converted_count = 0

    for ply_file in ply_files:
        try:
            # Recreate folder structure in the output directory
            relative_path = ply_file.relative_to(input_path)
            out_file_path = output_path / relative_path.with_suffix('.npy')
            out_file_path.parent.mkdir(parents=True, exist_ok=True)

            # Load the Point Cloud using Open3D
            pcd = o3d.io.read_point_cloud(str(ply_file))

            # Extract XYZ and RGB
            points = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors)

            # Check if point cloud is empty
            if points.shape[0] == 0:
                logger.warning(f"Skipping empty point cloud: {ply_file.name}")
                continue

            # Combine into a single (N, 6) array: [X, Y, Z, R, G, B]
            if colors.shape[0] > 0:
                xyzrgb = np.hstack((points, colors))
            else:
                logger.warning(f"No colors found in {ply_file.name}, padding with zeros.")
                zeros = np.zeros_like(points)
                xyzrgb = np.hstack((points, zeros))

            # Save as NumPy array
            np.save(out_file_path, xyzrgb.astype(np.float32))

            converted_count += 1
            logger.info(f"  ✅ Converted: {relative_path} -> shape: {xyzrgb.shape}")

        except Exception as e:
            logger.error(f"Failed to convert {ply_file.name}: {e}")

    logger.info(f"\n{'='*50}")
    logger.info(f"Conversion Complete!")
    logger.info(f"Successfully converted: {converted_count}/{len(ply_files)} files")
    logger.info(f"Output Directory: {output_path}")
    logger.info(f"{'='*50}\n")


if __name__ == "__main__":
    dataset_base = os.environ.get('PEREN_DATASET_DIR', os.path.join(PROJECT_ROOT, 'data'))

    source_directory = os.path.join(dataset_base, "extracted_svo")
    target_directory = os.path.join(dataset_base, "numpy_tensors")

    convert_ply_to_npy(
        input_dir=source_directory,
        output_dir=target_directory
    )