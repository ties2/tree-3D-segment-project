"""
config_loader.py
================
Shared utility: load config.yaml, resolve paths via $PEREN_ROOT,
set up centralized logging, and optionally initialize MLflow.

ALL paths in config are relative to $PEREN_ROOT.
Set it with: source setup_env.sh

Usage in any script:
    from config_loader import load_config, get_logger, resolve_path

    cfg = load_config("config/config.yaml", dataset="hops")
    log = get_logger("train")          # logs to logs/training.log + console

    # Paths are resolved relative to $PEREN_ROOT:
    data = resolve_path(cfg.data_dir)  # /home/student/Peren/hops/demo_output/...

    # MLflow (optional):
    from config_loader import init_mlflow, log_mlflow_params
    run = init_mlflow(cfg)
    log_mlflow_params(cfg)
"""

import os
import sys
import yaml
import logging
from types import SimpleNamespace
from pathlib import Path

# =============================================================================
# PROJECT ROOT — resolved from $PEREN_ROOT or auto-detected
# =============================================================================

def get_project_root() -> Path:
    """
    Resolve project root in priority order:
      1. $PEREN_ROOT environment variable (set by setup_env.sh)
      2. Directory containing this file (config_loader.py)
    """
    env_root = os.environ.get("PEREN_ROOT")
    if env_root and os.path.isdir(env_root):
        return Path(env_root).resolve()

    # Fallback: assume config_loader.py is in project root
    return Path(__file__).resolve().parent


PROJECT_ROOT = get_project_root()


def resolve_path(*parts: str) -> str:
    """
    Resolve a relative path against $PEREN_ROOT.
    Absolute paths are returned unchanged.

    Examples:
        resolve_path("models/litept_v4")
        → "/home/student/Peren/models/litept_v4"

        resolve_path("data/raw", "annotations")
        → "/home/student/Peren/data/raw/annotations"
    """
    joined = os.path.join(*parts)
    if os.path.isabs(joined):
        return joined
    return str(PROJECT_ROOT / joined)


# =============================================================================
# CENTRALIZED LOGGING — all logs go to $PEREN_ROOT/logs/
# =============================================================================

_loggers = {}  # cache to avoid duplicate handlers


def get_logger(
        name: str,
        log_filename: str = None,
        level: str = "INFO",
        log_dir: str = None,
        fmt: str = None,
        datefmt: str = None,
) -> logging.Logger:
    """
    Create or retrieve a logger that writes to BOTH console and a file
    in the centralized logs/ directory.

    Parameters
    ----------
    name : str
        Logger name (e.g., "train", "preprocess", "pipeline")
    log_filename : str, optional
        Filename inside logs/ (default: "{name}.log")
    level : str
        Logging level (DEBUG, INFO, WARNING, ERROR)
    log_dir : str, optional
        Override log directory (default: $PEREN_ROOT/logs/)
    fmt : str, optional
        Log format string
    datefmt : str, optional
        Date format string

    Returns
    -------
    logging.Logger
    """
    if name in _loggers:
        return _loggers[name]

    if log_dir is None:
        log_dir = resolve_path("logs")
    os.makedirs(log_dir, exist_ok=True)

    if log_filename is None:
        log_filename = f"{name}.log"

    if fmt is None:
        fmt = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
    if datefmt is None:
        datefmt = "%Y-%m-%d %H:%M:%S"

    logger = logging.getLogger(f"peren.{name}")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # File handler
    fh = logging.FileHandler(os.path.join(log_dir, log_filename), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, level.upper(), logging.INFO))
    ch.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    logger.addHandler(ch)

    _loggers[name] = logger
    return logger


def setup_logging_from_config(raw_config: dict) -> None:
    """
    Configure root logging defaults from the 'logging' section of config.
    Called automatically by load_config().
    """
    log_cfg = raw_config.get("logging", {})
    level = log_cfg.get("level", "INFO")
    fmt = log_cfg.get("format", "%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    datefmt = log_cfg.get("date_format", "%Y-%m-%d %H:%M:%S")
    log_dir = resolve_path(log_cfg.get("log_dir", "logs"))

    os.makedirs(log_dir, exist_ok=True)

    # Set defaults for all future get_logger calls
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)


# =============================================================================
# MLFLOW INTEGRATION
# =============================================================================

def init_mlflow(cfg: SimpleNamespace):
    """
    Initialize MLflow tracking from config. Returns the active run or None.

    Usage:
        run = init_mlflow(cfg)
        if run:
            mlflow.log_metric("mIoU", 0.56)
    """
    tracking_cfg = cfg.raw.get("tracking", {})
    backend = tracking_cfg.get("backend", "mlflow")

    if backend != "mlflow":
        return None

    try:
        import mlflow
    except ImportError:
        log = get_logger("mlflow")
        log.warning("mlflow not installed. Run: pip install mlflow")
        return None

    mlflow_cfg = tracking_cfg.get("mlflow", {})

    # Resolve tracking URI
    uri = mlflow_cfg.get("tracking_uri", "mlruns")
    if not uri.startswith(("http://", "https://", "file://")):
        uri = resolve_path(uri)
    mlflow.set_tracking_uri(uri)

    # Set experiment
    exp_name = mlflow_cfg.get("experiment_name", "peren2")
    mlflow.set_experiment(exp_name)

    # Start run with tags
    tags = mlflow_cfg.get("tags", {})
    tags["dataset"] = getattr(cfg, "dataset", "unknown")
    run = mlflow.start_run(tags=tags)

    log = get_logger("mlflow")
    log.info(f"MLflow run started: {run.info.run_id}")
    log.info(f"  Experiment: {exp_name}")
    log.info(f"  Tracking URI: {uri}")

    return run


def log_mlflow_params(cfg: SimpleNamespace):
    """
    Log all training-relevant config parameters to the active MLflow run.
    Call after init_mlflow().
    """
    try:
        import mlflow
    except ImportError:
        return

    if mlflow.active_run() is None:
        return

    params = {
        "dataset":      cfg.dataset,
        "model":        "LitePT",
        "in_channels":  cfg.in_channels,
        "num_classes":  cfg.num_classes,
        "epochs":       cfg.epochs,
        "lr":           cfg.lr,
        "batch_size":   cfg.batch_size,
        "num_points":   cfg.num_points,
        "weight_decay": cfg.weight_decay,
        "focal_weight": cfg.focal_weight,
        "dice_weight":  cfg.dice_weight,
        "gamma":        cfg.gamma,
        "augment":      cfg.augment,
        "grid_size":    cfg.grid_size,
        "val_split":    cfg.val_split,
    }
    mlflow.log_params(params)


def end_mlflow():
    """End the active MLflow run if one exists."""
    try:
        import mlflow
        if mlflow.active_run():
            mlflow.end_run()
    except ImportError:
        pass


# =============================================================================
# CONFIG LOADING
# =============================================================================

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins)."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(config_path: str = None, dataset: str = "hops") -> SimpleNamespace:
    """
    Load the unified config.yaml, apply dataset-specific overrides,
    resolve all paths against $PEREN_ROOT, and set up logging.

    Parameters
    ----------
    config_path : str
        Path to config.yaml. If relative, resolved against $PEREN_ROOT.
        Defaults to "config/config.yaml".
    dataset : str
        One of: "hops", "zed", "ids"

    Returns
    -------
    SimpleNamespace with all resolved attributes.
    """
    if config_path is None:
        config_path = resolve_path("config", "config.yaml")
    elif not os.path.isabs(config_path):
        config_path = resolve_path(config_path)

    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    # Set up logging from config
    setup_logging_from_config(raw)

    # -- Dataset section --
    ds_section = raw.get("datasets", {}).get(dataset, {})
    if not ds_section:
        available = list(raw.get("datasets", {}).keys())
        raise ValueError(
            f"Dataset '{dataset}' not found in config. Available: {available}"
        )

    # -- Merge training --
    global_train = dict(raw.get("training", {}))
    ds_train = dict(ds_section.get("training", {}))
    merged_train = _deep_merge(global_train, ds_train)

    # -- Merge inference --
    global_infer = dict(raw.get("inference", {}))
    ds_infer = dict(ds_section.get("inference", {}))
    merged_infer = _deep_merge(global_infer, ds_infer)

    # -- Model --
    model_cfg = raw.get("model", {})

    # -- Build namespace --
    ns = SimpleNamespace()
    ns.raw = raw
    ns.dataset = dataset
    ns.project_root = str(PROJECT_ROOT)

    # Resolved paths
    paths_cfg = raw.get("paths", {})
    ns.output_root = resolve_path(paths_cfg.get("output_root", "output"))
    ns.models_dir = resolve_path(paths_cfg.get("models", "models"))
    ns.reports_dir = resolve_path(paths_cfg.get("reports", "reports"))
    ns.log_dir = resolve_path(paths_cfg.get("logs", "logs"))

    # Model
    ns.in_channels = model_cfg.get("in_channels", 14)
    ns.num_classes = model_cfg.get("num_classes", 4)
    ns.class_names = model_cfg.get("class_names", ["background", "trunk", "branch", "pole"])
    ns.grid_size = model_cfg.get("grid_size", 0.02)
    ns.coord_clamp = model_cfg.get("coord_clamp", 15.0)

    # Training
    ns.epochs = merged_train.get("epochs", 150)
    ns.lr = merged_train.get("lr", 0.0005)
    ns.batch_size = merged_train.get("batch_size", 2)
    ns.num_points = merged_train.get("num_points", 16000)
    ns.weight_decay = merged_train.get("weight_decay", 0.01)
    ns.grad_clip = merged_train.get("grad_clip", 1.0)
    ns.num_workers = merged_train.get("num_workers", 0)
    ns.pin_memory = merged_train.get("pin_memory", True)
    ns.val_split = merged_train.get("val_split", 0.8)
    ns.warmup_epochs = merged_train.get("warmup_epochs", 5)
    ns.augment = merged_train.get("augment", False)
    ns.pretrained_checkpoint = merged_train.get("pretrained_checkpoint", None)

    # Loss
    loss_cfg = merged_train.get("loss", {})
    ns.focal_weight = loss_cfg.get("focal_weight", 1.0)
    ns.dice_weight = loss_cfg.get("dice_weight", 1.5)
    ns.gamma = loss_cfg.get("gamma", 2.0)

    # Class weights
    cw = merged_train.get("manual_class_weights", {})
    ns.manual_class_weights = [
        cw.get("background", 0.5),
        cw.get("trunk", 15.0),
        cw.get("branch", 0.3),
        cw.get("pole", 10.0),
    ]
    ns.manual_blend_ratio = merged_train.get("manual_blend_ratio", 0.6)

    # Trunk oversampling
    tos = merged_train.get("trunk_oversample", {})
    ns.trunk_oversample_enabled = tos.get("enabled", True)
    ns.trunk_oversample_label = tos.get("trunk_label", 1)
    ns.trunk_oversample_target = tos.get("target_ratio", 0.15)
    ns.trunk_oversample_max_repeat = tos.get("max_repeat", 5)
    ns.trunk_oversample_min_pct = tos.get("min_trunk_pct", 0.02)

    # Augmentation
    aug = merged_train.get("augmentation", {})
    ns.aug_scale_range = aug.get("scale_range", [0.9, 1.1])
    ns.aug_jitter_std = aug.get("jitter_std", 0.002)
    ns.aug_color_jitter = aug.get("color_jitter", 0.02)

    # Checkpoint saving
    ns.save_on_trunk_gain = merged_train.get("save_on_trunk_gain", 0.02)

    # Inference
    ns.infer_num_points = merged_infer.get("num_points", 16000)
    ns.tta = merged_infer.get("tta_rotations", 4)
    ns.tta = merged_infer.get("tta", ns.tta)
    ns.geo_radius = merged_infer.get("geo_radius", 0.05)
    ns.chunk_overlap = merged_infer.get("chunk_overlap", 0.50)
    ns.min_chunk_size = merged_infer.get("min_chunk_size", 512)

    # Dataset paths (resolved against PEREN_ROOT)
    ns.data_dir = resolve_path(ds_section.get("data_dir", ""))
    ns.checkpoint_dir = resolve_path(ds_section.get("checkpoint_dir", ""))
    ns.infer_output_dir = resolve_path(
        ds_section.get("inference", {}).get("output_dir", "output/litept")
    )
    checkpoint_rel = ds_section.get("inference", {}).get("checkpoint", "")
    ns.checkpoint = resolve_path(checkpoint_rel) if checkpoint_rel else ""

    # Pretrained checkpoint (resolve if set)
    if ns.pretrained_checkpoint:
        ns.pretrained_checkpoint = resolve_path(ns.pretrained_checkpoint)

    # Geometric features
    geo_cfg = raw.get("geometric_features", {})
    ns.geo_radius = geo_cfg.get("radius", 0.05)
    ns.geo_min_neighbors = geo_cfg.get("min_neighbors", 4)
    ns.geo_backend = geo_cfg.get("backend", "scipy")

    # Skeletonization
    skel_cfg = raw.get("skeletonization", {})
    ns.skel_method = skel_cfg.get("method", "mst_height_stratified")
    ns.skel_voxel_m = skel_cfg.get("voxel_size_m", 0.01)
    ns.skel_n_layers = skel_cfg.get("n_layers", 120)
    ns.skel_overlap = skel_cfg.get("layer_overlap", 2.0)
    ns.skel_eps = skel_cfg.get("dbscan_eps_m", 0.12)
    ns.skel_min_pts = skel_cfg.get("dbscan_min_pts", 3)
    ns.skel_knn_k = skel_cfg.get("knn_k", 8)
    ns.skel_max_edge = skel_cfg.get("max_edge_length_m", 0.25)
    ns.skel_min_branch = skel_cfg.get("min_branch_length_m", 0.02)

    # Hardware
    hw = raw.get("hardware", {})
    ns.device = hw.get("device", "auto")
    ns.mixed_precision = hw.get("mixed_precision", False)

    return ns


def print_config(ns: SimpleNamespace):
    """Print the resolved config for debugging."""
    print("=" * 60)
    print(f"  Peren 2.0 Config — dataset={ns.dataset}")
    print(f"  Project root: {ns.project_root}")
    print("=" * 60)
    print(f"  Model   : in_ch={ns.in_channels}  classes={ns.num_classes}")
    print(f"  Train   : epochs={ns.epochs}  lr={ns.lr}  "
          f"bs={ns.batch_size}  pts={ns.num_points:,}")
    print(f"  Augment : {ns.augment}")
    print(f"  Data    : {ns.data_dir}")
    print(f"  Ckpt    : {ns.checkpoint_dir}")
    print(f"  Output  : {ns.output_root}")
    print(f"  Logs    : {ns.log_dir}")
    print(f"  Infer   : pts={ns.infer_num_points:,}  "
          f"tta={ns.tta}  geo_r={ns.geo_radius}")
    print("=" * 60)


# =============================================================================
# CLI CONVENIENCE — run directly to verify config
# =============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify Peren config")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--dataset", default="hops", choices=["hops", "zed", "ids"])
    args = parser.parse_args()

    cfg = load_config(args.config, args.dataset)
    print_config(cfg)

    log = get_logger("config_test")
    log.info("Config loaded and logger initialized successfully.")
    log.info(f"Project root: {PROJECT_ROOT}")
    log.info(f"Log directory: {cfg.log_dir}")