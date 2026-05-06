"""
compute_train.py — Precompute geometric features for 3D point clouds
=====================================================================
Calculates linearity, planarity, sphericity, and distance to central axis
using SciPy PCA. Saves augmented .npy files for faster training.

Usage:
    python compute_train.py --config config/config.yaml --dataset hops
    python compute_train.py --input data/numpy_tensors/svo1 --output data/precomputed/svo1
"""

import argparse
import os
import sys
import glob
import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

# Project imports
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

log = get_logger("compute_train", log_filename="preprocessing.log")


def compute_geometric_features(coord, radius=0.05):
    """
    PCA-based geometric descriptors: linearity, planarity, sphericity, dist_axis.
    Uses SciPy cKDTree (safe from Open3D segfaults).
    """
    N = len(coord)
    linearity = np.zeros(N, dtype=np.float32)
    planarity = np.zeros(N, dtype=np.float32)
    sphericity = np.zeros(N, dtype=np.float32)

    tree = cKDTree(coord)

    for i in range(N):
        idx = tree.query_ball_point(coord[i], radius)
        if len(idx) < 4:
            sphericity[i] = 1.0
            continue

        nb = coord[idx] - coord[idx].mean(axis=0)
        cov = (nb.T @ nb) / max(len(nb) - 1, 1)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        tot = ev.sum() + 1e-8
        l1, l2, l3 = ev / tot

        linearity[i] = (l1 - l2) / (l1 + 1e-8)
        planarity[i] = (l2 - l3) / (l1 + 1e-8)
        sphericity[i] = l3 / (l1 + 1e-8)

    cx = coord[:, 0].mean()
    cy = coord[:, 1].mean()
    dist_axis = np.hypot(coord[:, 0] - cx, coord[:, 1] - cy).astype(np.float32)
    dist_axis /= dist_axis.max() + 1e-8

    return np.stack([linearity, planarity, sphericity, dist_axis], axis=1)


def estimate_normals_scipy(coords, k=15):
    """Estimate surface normals using SciPy KDTree + PCA (safe, no segfault)."""
    tree = cKDTree(coords)
    normals = np.zeros_like(coords)
    for i in range(len(coords)):
        _, idx = tree.query(coords[i], k=min(k, len(coords)))
        if len(idx) >= 3:
            nb = coords[idx] - coords[idx].mean(axis=0)
            cov = (nb.T @ nb) / max(len(nb) - 1, 1)
            _, eigvecs = np.linalg.eigh(cov)
            normals[i] = eigvecs[:, 0]  # smallest eigenvalue = normal direction
    return normals


def process_file(file_path, output_path, geo_radius=0.05):
    """Process a single .npy file and save with geometric features."""
    raw = np.load(file_path, allow_pickle=True)

    # Handle both formats: dict or raw array
    if raw.dtype == object:
        data = raw.item()
        coords = data["coord"].astype(np.float32)
    else:
        coords = raw[:, :3].astype(np.float32)
        colors = raw[:, 3:6].astype(np.float32) if raw.shape[1] >= 6 else np.zeros(
            (len(raw), 3), dtype=np.float32
        )
        normals = estimate_normals_scipy(coords)
        data = {
            "coord": coords,
            "color": colors,
            "normal": normals,
            "segment": np.zeros(len(coords), dtype=np.int64),
        }

    coords = np.nan_to_num(data["coord"], nan=0.0, posinf=0.0, neginf=0.0)
    data["geo"] = compute_geometric_features(coords, radius=geo_radius)
    np.save(output_path, data)


def main():
    parser = argparse.ArgumentParser(description="Precompute geometric features")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--dataset", default="hops", choices=["hops", "zed", "ids"])
    parser.add_argument("--input", default=None, help="Override input directory")
    parser.add_argument("--output", default=None, help="Override output directory")
    parser.add_argument("--radius", type=float, default=None, help="PCA radius in meters")
    args = parser.parse_args()

    cfg = load_config(args.config, dataset=args.dataset)

    input_dir = resolve_path(args.input) if args.input else cfg.data_dir
    output_dir = resolve_path(args.output) if args.output else input_dir + "_precomputed"
    geo_radius = args.radius if args.radius else cfg.geo_radius

    os.makedirs(output_dir, exist_ok=True)
    npy_files = sorted(glob.glob(os.path.join(input_dir, "*.npy")))

    if not npy_files:
        log.error(f"No .npy files found in {input_dir}")
        return

    log.info(f"Processing {len(npy_files)} files from {input_dir}")
    log.info(f"Output: {output_dir}")
    log.info(f"Radius: {geo_radius}m")

    for file_path in tqdm(npy_files, desc="Computing features"):
        file_name = os.path.basename(file_path)
        out_path = os.path.join(output_dir, file_name)

        if os.path.exists(out_path):
            continue

        try:
            process_file(file_path, out_path, geo_radius)
        except Exception as e:
            log.error(f"Error processing {file_name}: {e}")

    log.info(f"Done. Saved to: {output_dir}")


if __name__ == "__main__":
    main()