"""
peren_pipeline_old.py
===============
Master script that chains the full pipeline:
    1. Depth maps (.npy) → Raw point clouds (.ply)
    2. Raw point clouds → Preprocessed point clouds (clean, downsampled, normals)
    3. (Optional) Skeletonization
    4. (Optional) Feature extraction
    5. (Optional) Pruning rules

All paths resolved via $PEREN_ROOT (set by: source setup_env.sh).
All logs written to $PEREN_ROOT/logs/pipeline.log.
MLflow experiment tracking if configured.

Usage:
    source setup_env.sh
    python scripts/peren_pipeline_old.py --config config/config.yaml

    # Skip depth extraction (if you already have .ply files from ZED):
    python scripts/peren_pipeline_old.py --config config/config.yaml --skip-depth

    # Process only session 2:
    python scripts/peren_pipeline_old.py --config config/config.yaml --session depth_2

    # Specify dataset for camera intrinsics:
    python scripts/peren_pipeline_old.py --config config/config.yaml --dataset ids
"""

import argparse
import json
import os
import sys
import time
import glob

# ---------------------------------------------------------------------------
# Resolve project root BEFORE any local imports
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    "PEREN_ROOT",
    os.path.dirname(SCRIPT_DIR)  # parent of scripts/
)
sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Local imports (after PROJECT_ROOT is on sys.path)
# ---------------------------------------------------------------------------
try:
    from config_loader import load_config, get_logger, resolve_path, init_mlflow, end_mlflow
except ImportError:
    print(f"ERROR: Cannot import config_loader. Make sure $PEREN_ROOT is set.")
    print(f"  Current PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"  Run: source setup_env.sh")
    sys.exit(1)

# Pipeline module imports — deferred to allow graceful error messages
DEPTH_MODULE_AVAILABLE = False
PREPROCESS_MODULE_AVAILABLE = False

try:
    from src.datapreprocess.camera.depth_to_pointcloud import (
        load_config as load_depth_config,
        discover_depth_files,
        process_single as reconstruct_single,
    )
    DEPTH_MODULE_AVAILABLE = True
except ImportError:
    pass

try:
    from scripts.preprocess_pipeline import preprocess_single
    PREPROCESS_MODULE_AVAILABLE = True
except ImportError:
    try:
        from preprocess_pipeline import preprocess_single
        PREPROCESS_MODULE_AVAILABLE = True
    except ImportError:
        pass


def run_full_pipeline(
        config_path: str,
        dataset: str = "ids",
        skip_depth: bool = False,
        session_filter: str = None,
):
    """
    Execute the complete pipeline from depth maps to preprocessed point clouds.
    Logs all steps to $PEREN_ROOT/logs/pipeline.log and tracks via MLflow.
    """
    # ------------------------------------------------------------------
    # 0. Load config, set up logging, start MLflow
    # ------------------------------------------------------------------
    cfg = load_config(config_path, dataset=dataset)
    log = get_logger("pipeline", log_filename="pipeline.log")

    output_root = cfg.output_root
    os.makedirs(output_root, exist_ok=True)

    t_start = time.time()

    log.info("=" * 70)
    log.info("  PEAR TREE POINT CLOUD PIPELINE")
    log.info(f"  Dataset: {dataset}")
    log.info(f"  Config: {config_path}")
    log.info(f"  Project root: {cfg.project_root}")
    log.info(f"  Output: {output_root}")
    log.info("=" * 70)

    # MLflow
    mlflow_run = init_mlflow(cfg)

    # Also load the raw YAML for depth module compatibility
    import yaml
    with open(resolve_path(config_path), "r") as f:
        raw_config = yaml.safe_load(f)

    # Get dataset-specific config sections
    ds_cfg = raw_config.get("datasets", {}).get(dataset, {})

    # ==================================================================
    # PHASE 1: Depth → Point Cloud Reconstruction
    # ==================================================================
    recon_reports = []

    if not skip_depth:
        log.info("")
        log.info("-" * 70)
        log.info("  PHASE 1: Depth Map → Point Cloud Reconstruction")
        log.info("-" * 70)

        if not DEPTH_MODULE_AVAILABLE:
            log.warning(
                "  depth_to_pointcloud module not available. "
                "Skipping Phase 1. Check imports."
            )
        else:
            # Build a config dict compatible with the depth module
            depth_config = _build_depth_config(raw_config, ds_cfg, output_root)
            files = discover_depth_files(depth_config)

            if session_filter:
                files = [f for f in files if f["session"] == session_filter]

            log.info(f"  Found {len(files)} depth maps to process")

            for i, f in enumerate(files):
                basename = f["basename"]
                log.info(f"  [{i+1}/{len(files)}] {basename}")

                out_path = os.path.join(output_root, "raw_pointclouds", f"{basename}.ply")
                os.makedirs(os.path.dirname(out_path), exist_ok=True)

                if os.path.exists(out_path):
                    log.info(f"    Already exists, skipping.")
                    recon_reports.append({
                        "input": f["depth_path"],
                        "output": out_path,
                        "status": "skipped (exists)",
                    })
                    continue

                try:
                    report = reconstruct_single(
                        f["depth_path"], out_path, depth_config, f["rgb_path"]
                    )
                    report["session"] = f["session"]
                    report["index"] = f["index"]
                    recon_reports.append(report)
                    log.info(f"    Status: {report.get('status', 'unknown')}")
                except Exception as e:
                    log.error(f"    FAILED: {e}")
                    recon_reports.append({
                        "input": f["depth_path"],
                        "output": out_path,
                        "status": f"error: {e}",
                    })

            # Save report
            _save_json(recon_reports, output_root, "reconstruction_report.json")

            ok = sum(1 for r in recon_reports if r["status"] in ("ok", "skipped (exists)"))
            log.info(f"  Phase 1 complete: {ok}/{len(recon_reports)} successful")

            # Log to MLflow
            _mlflow_log_metric("phase1_total", len(recon_reports))
            _mlflow_log_metric("phase1_success", ok)
    else:
        log.info("  Skipping Phase 1 (--skip-depth flag set)")

    # ==================================================================
    # PHASE 2: Preprocessing
    # ==================================================================
    log.info("")
    log.info("-" * 70)
    log.info("  PHASE 2: Point Cloud Preprocessing")
    log.info("-" * 70)

    raw_dir = os.path.join(output_root, "raw_pointclouds")
    clean_dir = os.path.join(output_root, "preprocessed")
    os.makedirs(clean_dir, exist_ok=True)

    ply_files = sorted(glob.glob(os.path.join(raw_dir, "*.ply")))

    if session_filter:
        ply_files = [f for f in ply_files if session_filter in os.path.basename(f)]

    log.info(f"  Found {len(ply_files)} raw point clouds to preprocess")

    preproc_reports = []
    for i, ply_path in enumerate(ply_files):
        basename = os.path.basename(ply_path)
        out_path = os.path.join(clean_dir, basename)

        log.info(f"  [{i+1}/{len(ply_files)}] {basename}")

        if os.path.exists(out_path):
            log.info(f"    Already exists, skipping.")
            preproc_reports.append({
                "input_file": ply_path,
                "output_file": out_path,
                "status": "skipped (exists)",
            })
            continue

        if not PREPROCESS_MODULE_AVAILABLE:
            log.warning("    preprocess_pipeline module not available. Skipping.")
            preproc_reports.append({
                "input_file": ply_path,
                "output_file": out_path,
                "status": "skipped (module not available)",
            })
            continue

        try:
            report = preprocess_single(ply_path, out_path, raw_config, verbose=True)
            entry = {
                "input_file": getattr(report, "input_file", ply_path),
                "output_file": getattr(report, "output_file", out_path),
                "status": getattr(report, "status", "ok"),
                "input_points": getattr(report, "input_points", 0),
                "final_points": getattr(report, "final_points", 0),
                "bounding_box_m": getattr(report, "bounding_box_m", None),
                "point_density_per_m3": getattr(report, "point_density_per_m3", None),
                "processing_time_s": getattr(report, "processing_time_s", 0),
                "warnings": getattr(report, "warnings", []),
            }
            preproc_reports.append(entry)
            log.info(
                f"    {entry['input_points']:,} → {entry['final_points']:,} points "
                f"({entry['processing_time_s']:.1f}s)"
            )
        except Exception as e:
            log.error(f"    FAILED: {e}")
            preproc_reports.append({
                "input_file": ply_path,
                "output_file": out_path,
                "status": f"error: {e}",
            })

    _save_json(preproc_reports, output_root, "preprocessing_report.json")

    ok_preproc = sum(
        1 for r in preproc_reports if r["status"] in ("ok", "skipped (exists)")
    )
    log.info(f"  Phase 2 complete: {ok_preproc}/{len(preproc_reports)} successful")

    _mlflow_log_metric("phase2_total", len(preproc_reports))
    _mlflow_log_metric("phase2_success", ok_preproc)

    # Compute avg final points
    ok_reports = [r for r in preproc_reports if r["status"] == "ok"]
    avg_pts = (
            sum(r.get("final_points", 0) for r in ok_reports) / max(1, len(ok_reports))
    )
    _mlflow_log_metric("avg_final_points", avg_pts)

    # ==================================================================
    # SUMMARY
    # ==================================================================
    total_time = time.time() - t_start

    summary = {
        "dataset": dataset,
        "config": config_path,
        "total_time_s": round(total_time, 1),
        "project_root": cfg.project_root,
        "reconstruction": {
            "total": len(recon_reports),
            "successful": sum(
                1 for r in recon_reports if r["status"] in ("ok", "skipped (exists)")
            ),
        },
        "preprocessing": {
            "total": len(preproc_reports),
            "successful": ok_preproc,
            "avg_final_points": round(avg_pts),
        },
    }

    _save_json(summary, output_root, "pipeline_summary.json")
    _mlflow_log_metric("total_time_s", total_time)

    # Log summary as MLflow artifact
    try:
        import mlflow
        if mlflow.active_run():
            summary_path = os.path.join(output_root, "pipeline_summary.json")
            mlflow.log_artifact(summary_path)
    except ImportError:
        pass

    log.info("")
    log.info("=" * 70)
    log.info("  PIPELINE COMPLETE")
    log.info(f"  Total time: {total_time:.1f}s")
    log.info(f"  Preprocessed clouds: {clean_dir}/")
    log.info(f"  Reports: {output_root}/")
    log.info(f"  Logs: {cfg.log_dir}/")
    log.info("=" * 70)
    log.info("")
    log.info("  Next steps:")
    log.info("    python scripts/skeletonize.py --config config/config.yaml")
    log.info("    python scripts/extract_features.py --config config/config.yaml")
    log.info("    python scripts/pruning_rules.py --config config/config.yaml")

    # End MLflow run
    end_mlflow()


# =============================================================================
# HELPERS
# =============================================================================

def _build_depth_config(raw_config: dict, ds_cfg: dict, output_root: str) -> dict:
    """
    Build a config dict compatible with the depth_to_pointcloud module,
    merging global and dataset-specific camera/reconstruction settings.
    """
    camera = ds_cfg.get("camera", raw_config.get("camera", {}))
    recon = ds_cfg.get("reconstruction", raw_config.get("reconstruction", {}))
    data_root = ds_cfg.get("data_root", "")
    sessions = ds_cfg.get("session_prefixes", [])

    return {
        "camera": camera,
        "reconstruction": recon,
        "paths": {
            "data_root": resolve_path(data_root),
            "output_root": output_root,
            "session_prefixes": sessions,
        },
    }


def _save_json(data, directory: str, filename: str):
    """Save a dict/list as JSON to directory/filename."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    with open(path, "w") as fp:
        json.dump(data, fp, indent=2, default=str)


def _mlflow_log_metric(key: str, value):
    """Log a metric to MLflow if active, silently skip otherwise."""
    try:
        import mlflow
        if mlflow.active_run():
            mlflow.log_metric(key, float(value))
    except (ImportError, Exception):
        pass


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run full pear tree point cloud pipeline"
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to unified config YAML (default: config/config.yaml)",
    )
    parser.add_argument(
        "--dataset",
        default="ids",
        choices=["hops", "zed", "ids"],
        help="Dataset to use for camera intrinsics and paths (default: ids)",
    )
    parser.add_argument(
        "--skip-depth",
        action="store_true",
        help="Skip depth-to-pointcloud step (use if you already have .ply files)",
    )
    parser.add_argument(
        "--session",
        help="Process only a specific session (e.g., 'depth_2')",
    )

    args = parser.parse_args()
    run_full_pipeline(
        config_path=args.config,
        dataset=args.dataset,
        skip_depth=args.skip_depth,
        session_filter=args.session,
    )


if __name__ == "__main__":
    main()