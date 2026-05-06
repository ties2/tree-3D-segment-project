"""
preprocess_pipeline.py
======================
Four-stage preprocessing pipeline for pear tree point clouds.

Stages:
    1. Statistical Outlier Removal (SOR) — remove isolated noise points
    2. Voxel Grid Downsampling — standardize point density
    3. Ground Plane Removal (RANSAC) — remove ground surface
    4. Bounding Box Crop — isolate single tree
    5. Radius Outlier Removal (ROR) — second-pass cleanup
    6. Normal Estimation — required for downstream skeletonization

Usage:
    python scripts/preprocess_pipeline.py --config config/pipeline_config.yaml
    python scripts/preprocess_pipeline.py --input raw.ply --output clean.ply --config config/pipeline_config.yaml
"""

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("preprocess_pipeline")  # → logs to logs/skeletonize.log
log.info("Starting preprocess_pipeline...")

import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d not installed. Run: pip install open3d")
    sys.exit(1)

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


@dataclass
class PreprocessReport:
    """Quality metrics tracked through each preprocessing stage."""
    input_file: str = ""
    output_file: str = ""
    status: str = "ok"

    # Point counts at each stage
    input_points: int = 0
    after_sor: int = 0
    after_voxel: int = 0
    after_ransac: int = 0
    after_crop: int = 0
    after_ror: int = 0
    final_points: int = 0

    # Quality metrics
    bounding_box_m: list = field(default_factory=list)
    point_density_per_m3: float = 0.0
    has_colors: bool = False
    has_normals: bool = False
    processing_time_s: float = 0.0

    warnings: list = field(default_factory=list)


def stage_sor(
    pcd: o3d.geometry.PointCloud, config: dict
) -> o3d.geometry.PointCloud:
    """
    Stage 1: Statistical Outlier Removal.

    Removes points whose mean distance to k-nearest neighbors exceeds
    (global_mean + std_ratio * global_std).

    This eliminates scattered noise from stereo matching failures,
    specular reflections, and sensor artifacts.
    """
    pp = config["preprocessing"]
    nb = pp["sor_nb_neighbors"]
    std = pp["sor_std_ratio"]

    pcd_clean, ind = pcd.remove_statistical_outlier(
        nb_neighbors=nb, std_ratio=std
    )
    return pcd_clean


def stage_voxel_downsample(
    pcd: o3d.geometry.PointCloud, config: dict
) -> o3d.geometry.PointCloud:
    """
    Stage 2: Voxel Grid Downsampling.

    Partitions space into cubic voxels of side length δ. Each occupied voxel
    is replaced by the centroid of its constituent points (Equation 1 in paper).

    This standardizes point density across scans taken at different distances
    while preserving the geometric structure of thin branches.

    CRITICAL: voxel_size must remain below the minimum resolvable feature.
    For 3–5mm buds and sub-cm branches, δ=2mm is appropriate.
    """
    pp = config["preprocessing"]
    voxel_size = pp["voxel_size_m"]

    return pcd.voxel_down_sample(voxel_size=voxel_size)


def stage_ransac_ground_removal(
    pcd: o3d.geometry.PointCloud, config: dict
) -> o3d.geometry.PointCloud:
    """
    Stage 3: RANSAC Ground Plane Removal.

    Fits a plane model to the dominant flat surface (ground) using RANSAC,
    then removes all inlier points whose plane normal is near-vertical.

    This handles the common case where the ground surface beneath the tree
    constitutes a large fraction of the point cloud.
    """
    pp = config["preprocessing"]

    if not pp.get("ransac_enabled", True):
        return pcd

    dist_thresh = pp["ransac_distance_threshold_m"]
    n_pts = pp["ransac_n_points"]
    n_iter = pp["ransac_num_iterations"]
    normal_z_thresh = pp["ransac_normal_z_threshold"]

    # Fit plane
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=dist_thresh,
        ransac_n=n_pts,
        num_iterations=n_iter,
    )

    # Check if fitted plane is approximately horizontal (ground)
    # plane_model = [a, b, c, d] where ax + by + cz + d = 0
    a, b, c, d = plane_model
    normal_z = abs(c) / np.sqrt(a**2 + b**2 + c**2)

    if normal_z > normal_z_thresh:
        # Plane is near-horizontal → it's the ground. Remove inliers.
        pcd_no_ground = pcd.select_by_index(inliers, invert=True)
        return pcd_no_ground
    else:
        # Plane is not horizontal — might be a wall or the tree itself.
        # Don't remove it.
        return pcd


def stage_bounding_box_crop(
    pcd: o3d.geometry.PointCloud, config: dict
) -> o3d.geometry.PointCloud:
    """
    Stage 4: Axis-Aligned Bounding Box Crop.

    Isolates the target tree by removing all points outside a 3D box.
    The box should be configured per capture session to encompass the
    full canopy while excluding background vegetation and sky.
    """
    pp = config["preprocessing"]

    if not pp.get("crop_enabled", True):
        return pcd

    min_bound = np.array([
        pp["crop_x_min"], pp["crop_y_min"], pp["crop_z_min"]
    ])
    max_bound = np.array([
        pp["crop_x_max"], pp["crop_y_max"], pp["crop_z_max"]
    ])

    bbox = o3d.geometry.AxisAlignedBoundingBox(
        min_bound=min_bound, max_bound=max_bound
    )
    return pcd.crop(bbox)


def stage_ror(
    pcd: o3d.geometry.PointCloud, config: dict
) -> o3d.geometry.PointCloud:
    """
    Stage 5: Radius Outlier Removal (optional second pass).

    Removes points that have fewer than min_neighbors within search_radius.
    Catches small noise clusters that SOR misses — particularly effective
    for removing isolated points between branches.
    """
    pp = config["preprocessing"]

    if not pp.get("ror_enabled", True):
        return pcd

    radius = pp["ror_search_radius_m"]
    min_nb = pp["ror_min_neighbors"]

    pcd_clean, ind = pcd.remove_radius_outlier(
        nb_points=min_nb, radius=radius
    )
    return pcd_clean


def stage_normal_estimation(
    pcd: o3d.geometry.PointCloud, config: dict
) -> o3d.geometry.PointCloud:
    """
    Stage 6: Normal Estimation.

    Estimates per-point surface normals using hybrid KD-tree search.
    Normals are oriented consistently toward the camera origin.

    PTv3 and skeletonization algorithms condition on local surface
    orientation — this stage is required for downstream processing.
    """
    pp = config["preprocessing"]
    radius = pp["normal_search_radius_m"]
    max_nn = pp["normal_max_nn"]

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius, max_nn=max_nn
        )
    )

    if pp.get("normal_orient_to_camera", True):
        # Orient normals toward camera (origin = [0, 0, 0])
        pcd.orient_normals_towards_camera_location(
            camera_location=np.array([0.0, 0.0, 0.0])
        )

    return pcd


def compute_quality_metrics(
    pcd: o3d.geometry.PointCloud, report: PreprocessReport
):
    """Compute final quality metrics for the preprocessed point cloud."""
    points = np.asarray(pcd.points)

    if len(points) == 0:
        report.warnings.append("Zero points after preprocessing")
        return

    # Bounding box
    bb_min = points.min(axis=0)
    bb_max = points.max(axis=0)
    bb_size = bb_max - bb_min
    report.bounding_box_m = bb_size.tolist()

    # Point density (points per cubic meter)
    volume = float(np.prod(bb_size))
    if volume > 0:
        report.point_density_per_m3 = len(points) / volume

    report.has_colors = pcd.has_colors()
    report.has_normals = pcd.has_normals()


def preprocess_single(
    input_path: str,
    output_path: str,
    config: dict,
    verbose: bool = True,
) -> PreprocessReport:
    """
    Run the full preprocessing pipeline on a single point cloud.

    Parameters
    ----------
    input_path : str
        Path to input .ply file (raw point cloud from reconstruction).
    output_path : str
        Path to save preprocessed .ply file.
    config : dict
        Pipeline configuration.
    verbose : bool
        Print stage-by-stage progress.

    Returns
    -------
    report : PreprocessReport
        Quality metrics and point counts at each stage.
    """
    report = PreprocessReport(input_file=input_path, output_file=output_path)
    t_start = time.time()

    # Load
    if not os.path.exists(input_path):
        report.status = f"ERROR: file not found: {input_path}"
        return report

    pcd = o3d.io.read_point_cloud(input_path)
    report.input_points = len(pcd.points)

    if report.input_points == 0:
        report.status = "ERROR: empty point cloud"
        return report

    if verbose:
        print(f"  Input: {report.input_points:,} points")

    # Stage 1: Statistical Outlier Removal
    pcd = stage_sor(pcd, config)
    report.after_sor = len(pcd.points)
    if verbose:
        removed = report.input_points - report.after_sor
        print(f"  After SOR: {report.after_sor:,} pts (removed {removed:,})")

    # Stage 2: Voxel Downsampling
    pcd = stage_voxel_downsample(pcd, config)
    report.after_voxel = len(pcd.points)
    if verbose:
        print(f"  After voxel downsample: {report.after_voxel:,} pts")

    # Stage 3: Ground Plane Removal
    pcd = stage_ransac_ground_removal(pcd, config)
    report.after_ransac = len(pcd.points)
    if verbose:
        removed = report.after_voxel - report.after_ransac
        print(f"  After RANSAC ground removal: {report.after_ransac:,} pts (removed {removed:,})")

    # Stage 4: Bounding Box Crop
    pcd = stage_bounding_box_crop(pcd, config)
    report.after_crop = len(pcd.points)
    if verbose:
        removed = report.after_ransac - report.after_crop
        print(f"  After bounding box crop: {report.after_crop:,} pts (removed {removed:,})")

    # Stage 5: Radius Outlier Removal
    pcd = stage_ror(pcd, config)
    report.after_ror = len(pcd.points)
    if verbose:
        removed = report.after_crop - report.after_ror
        print(f"  After ROR: {report.after_ror:,} pts (removed {removed:,})")

    # Stage 6: Normal Estimation
    pcd = stage_normal_estimation(pcd, config)
    report.final_points = len(pcd.points)

    # Quality checks
    qc = config.get("quality", {})
    if qc.get("enabled", True):
        compute_quality_metrics(pcd, report)

        expected_min = qc.get("expected_min_points", 30000)
        expected_max = qc.get("expected_max_points", 200000)

        if report.final_points < expected_min:
            report.warnings.append(
                f"Low point count ({report.final_points:,} < {expected_min:,}). "
                "Consider reducing voxel_size or loosening outlier thresholds."
            )
        elif report.final_points > expected_max:
            report.warnings.append(
                f"High point count ({report.final_points:,} > {expected_max:,}). "
                "Consider increasing voxel_size for faster downstream processing."
            )

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    o3d.io.write_point_cloud(output_path, pcd)

    report.processing_time_s = time.time() - t_start

    if verbose:
        print(f"  Final: {report.final_points:,} points with normals")
        print(f"  Bounding box: {[f'{x:.3f}m' for x in report.bounding_box_m]}")
        print(f"  Density: {report.point_density_per_m3:,.0f} pts/m³")
        print(f"  Time: {report.processing_time_s:.1f}s")
        if report.warnings:
            for w in report.warnings:
                print(f"  ⚠ {w}")

    return report


def run_batch(config: dict) -> list[dict]:
    """
    Process all raw point clouds in the output/raw_pointclouds directory.
    """
    output_root = config["paths"]["output_root"]
    raw_dir = os.path.join(output_root, "raw_pointclouds")
    clean_dir = os.path.join(output_root, "preprocessed")

    if not os.path.exists(raw_dir):
        print(f"ERROR: Raw point cloud directory not found: {raw_dir}")
        print("Run depth_to_pointcloud.py first.")
        sys.exit(1)

    ply_files = sorted(glob.glob(os.path.join(raw_dir, "*.ply")))
    print(f"Found {len(ply_files)} raw point clouds in {raw_dir}")
    print(f"Output directory: {clean_dir}")
    print("=" * 60)

    reports = []
    for i, ply_path in enumerate(ply_files):
        basename = os.path.basename(ply_path)
        output_path = os.path.join(clean_dir, basename)

        print(f"\n[{i+1}/{len(ply_files)}] {basename}")
        report = preprocess_single(ply_path, output_path, config)
        reports.append(asdict(report))

    # Summary
    ok = sum(1 for r in reports if r["status"] == "ok")
    avg_pts = np.mean([r["final_points"] for r in reports if r["status"] == "ok"]) if ok > 0 else 0
    print(f"\n{'=' * 60}")
    print(f"Batch complete: {ok}/{len(reports)} successful")
    print(f"Average output size: {avg_pts:,.0f} points")

    # Count warnings
    all_warnings = [w for r in reports for w in r.get("warnings", [])]
    if all_warnings:
        print(f"Total warnings: {len(all_warnings)}")

    return reports


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess pear tree point clouds for skeletonization"
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to pipeline config YAML",
    )
    parser.add_argument("--input", help="Single .ply to preprocess (overrides batch)")
    parser.add_argument("--output", help="Output path for single mode")
    parser.add_argument("--verbose", action="store_true", default=True)

    args = parser.parse_args()
    config = load_config(args.config)

    if args.input:
        output = args.output or args.input.replace(".ply", "_preprocessed.ply")
        report = preprocess_single(args.input, output, config, args.verbose)
        print(f"\nFinal report:")
        for k, v in asdict(report).items():
            print(f"  {k}: {v}")
    else:
        reports = run_batch(config)

        # Save reports
        report_path = os.path.join(
            config["paths"]["output_root"], "preprocessing_report.json"
        )
        with open(report_path, "w") as f:
            json.dump(reports, f, indent=2)
        print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
