"""
peren_pipeline.py — Master Experiment Pipeline
================================================
Orchestrates: Train → Validate → Test → Inference → Robot Export

This is NOT a preprocessing script. Preprocessing is manual and separate.
This pipeline assumes your data is already preprocessed (.npy files ready).

Every run creates an MLflow experiment record with:
  - All hyperparameters from config
  - Per-epoch metrics (loss, mIoU, per-class IoU)
  - Best model checkpoint as artifact
  - Final test metrics
  - Inference results summary

Usage:
    source setup_env.sh

    # Full pipeline: train + test + inference
    python peren_pipeline.py --config config/config.yaml --dataset hops

    # Train only (no inference)
    python peren_pipeline.py --config config/config.yaml --dataset hops --skip-inference

    # Inference only (use existing checkpoint)
    python peren_pipeline.py --config config/config.yaml --dataset zed --inference-only

    # Train on BRANCH_v2 dataset
    python peren_pipeline.py --config config/config.yaml --dataset branch_v2

    # Override hyperparams for this experiment
    python peren_pipeline.py --config config/config.yaml --dataset hops \
        --epochs 300 --lr 0.0003 --num-points 32000 --run-name "hops_32k_300ep"
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
import mlflow
import mlflow.pytorch
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get("PEREN_ROOT", SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from config_loader import (
    load_config, get_logger, resolve_path, print_config,
    init_mlflow, log_mlflow_params, end_mlflow,
)
from src.models.load_data import get_dataloaders, discover_npy_files
from src.models.loss import FocalDiceLoss, compute_class_weights
from src.models.optimizer import build_optimizer, build_scheduler
from src.models.evaluate import compute_metrics, format_metrics_table, CLASS_NAMES
from src.models.model import build_model, load_checkpoint

log = get_logger("pipeline", log_filename="pipeline.log")


# =============================================================================
# PHASE 1: TRAIN
# =============================================================================

def phase_train(cfg, model, train_loader, val_loader, criterion, device):
    """
    Full training loop. Returns best model state dict and training history.
    Logs every epoch to MLflow.
    """
    nc = cfg.num_classes
    optimizer = build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = build_scheduler(optimizer, cfg.epochs, cfg.warmup_epochs)

    save_dir = cfg.checkpoint_dir
    os.makedirs(save_dir, exist_ok=True)

    best_miou, best_trunk = 0.0, 0.0
    history = []

    log.info(f"\n  {'Ep':>4}  {'TrLoss':>8}  {'TrmIoU':>8}  "
             f"{'VlLoss':>8}  {'VlmIoU':>8}  {'Trunk':>7}  {'Pole':>7}  {'LR':>10}")
    log.info(f"  {'-' * 72}")

    for epoch in range(1, cfg.epochs + 1):
        # -- Train --
        tl, tm = _run_epoch(model, train_loader, criterion, optimizer, device, nc, train=True)

        # -- Validate --
        vl, vm = _run_epoch(model, val_loader, criterion, None, device, nc, train=False)

        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        trunk_iou = vm.get("trunk", {}).get("iou", 0.0)
        pole_iou = vm.get("pole", {}).get("iou", 0.0)

        entry = {
            "epoch": epoch,
            "train_loss": round(tl, 4), "train_miou": tm["miou"],
            "val_loss": round(vl, 4), "val_miou": vm["miou"],
            "trunk_iou": trunk_iou, "pole_iou": pole_iou,
            "lr": lr_now,
        }
        history.append(entry)

        # MLflow per-epoch
        _mlflow_log("train/loss", tl, step=epoch)
        _mlflow_log("train/miou", tm["miou"], step=epoch)
        _mlflow_log("val/loss", vl, step=epoch)
        _mlflow_log("val/miou", vm["miou"], step=epoch)
        _mlflow_log("val/trunk_iou", trunk_iou, step=epoch)
        _mlflow_log("val/pole_iou", pole_iou, step=epoch)
        _mlflow_log("lr", lr_now, step=epoch)

        # Log all per-class IoU
        for cls_name in cfg.class_names:
            cls_iou = vm.get(cls_name, {}).get("iou", 0.0)
            _mlflow_log(f"val/{cls_name}_iou", cls_iou, step=epoch)

        # Save checkpoint on improvement
        saved = ""
        if vm["miou"] > best_miou or trunk_iou > best_trunk + cfg.save_on_trunk_gain:
            best_miou = max(best_miou, vm["miou"])
            best_trunk = max(best_trunk, trunk_iou)

            ckpt_path = os.path.join(save_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": vm,
                "best_miou": best_miou,
                "best_trunk_iou": best_trunk,
                "num_points": cfg.num_points,
                "in_channels": cfg.in_channels,
                "num_classes": nc,
                "dataset": cfg.dataset,
                "config": cfg.raw,
            }, ckpt_path)
            saved = "  * saved"

            _mlflow_log("best/miou", best_miou, step=epoch)
            _mlflow_log("best/trunk_iou", best_trunk, step=epoch)

        if epoch % 5 == 0 or epoch == 1 or saved:
            log.info(
                f"  {epoch:>4}  {tl:>8.4f}  {tm['miou']:>8.4f}  "
                f"{vl:>8.4f}  {vm['miou']:>8.4f}  {trunk_iou:>7.4f}  "
                f"{pole_iou:>7.4f}  {lr_now:>10.6f}{saved}"
            )

    # Save history
    history_path = os.path.join(save_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    _mlflow_artifact(history_path)

    return best_miou, best_trunk, history


# =============================================================================
# PHASE 2: TEST (final evaluation on best model)
# =============================================================================

def phase_test(cfg, model, val_loader, criterion, device):
    """
    Load best checkpoint and run final evaluation.
    Returns metrics dict.
    """
    nc = cfg.num_classes
    ckpt_path = os.path.join(cfg.checkpoint_dir, "best_model.pth")

    if not os.path.isfile(ckpt_path):
        log.warning(f"  No checkpoint found at {ckpt_path}. Skipping test phase.")
        return None

    ckpt = load_checkpoint(model, ckpt_path, device=device)
    log.info(f"  Loaded best model from epoch {ckpt.get('epoch', '?')}")

    _, metrics = _run_epoch(model, val_loader, criterion, None, device, nc, train=False)

    log.info("\n" + format_metrics_table(metrics, nc))
    log.info(f"\n  Final mIoU: {metrics['miou']:.4f}")

    # MLflow final metrics
    _mlflow_log("test/miou", metrics["miou"])
    _mlflow_log("test/oa", metrics.get("oa", 0))
    for cls_name in cfg.class_names:
        m = metrics.get(cls_name, {})
        _mlflow_log(f"test/{cls_name}_iou", m.get("iou", 0))
        _mlflow_log(f"test/{cls_name}_f1", m.get("f1", 0))

    # Save test report
    report_path = os.path.join(cfg.checkpoint_dir, "test_metrics.json")
    with open(report_path, "w") as f:
        json.dump(metrics, f, indent=2)
    _mlflow_artifact(report_path)
    _mlflow_artifact(ckpt_path)

    return metrics


# =============================================================================
# PHASE 3: INFERENCE (produce outputs for robotics team)
# =============================================================================

def phase_inference(cfg, model, device):
    """
    Run inference on all files in the dataset directory.
    Produces PLY files and robot JSON for each scan.
    """
    from src.models.inference import process_one

    ckpt_path = os.path.join(cfg.checkpoint_dir, "best_model.pth")
    if os.path.isfile(ckpt_path):
        load_checkpoint(model, ckpt_path, device=device)

    # Find input files
    input_dir = cfg.data_dir
    import glob
    npy_files = sorted(glob.glob(os.path.join(input_dir, "*.npy")))

    if not npy_files:
        log.warning(f"  No .npy files for inference in {input_dir}")
        return []

    output_dir = cfg.infer_output_dir
    os.makedirs(output_dir, exist_ok=True)
    log.info(f"  Inference on {len(npy_files)} files → {output_dir}")

    results = []
    for f in npy_files:
        try:
            res = process_one(model, f, output_dir, device, cfg)
            results.append(res)
        except Exception as e:
            log.error(f"  Failed on {os.path.basename(f)}: {e}")
            results.append({"name": os.path.basename(f), "error": str(e)})

    # Summary
    metrics_list = [r["metrics"] for r in results if r.get("metrics")]
    if metrics_list:
        avg_miou = float(np.mean([m["miou"] for m in metrics_list]))
        log.info(f"  Average mIoU across {len(metrics_list)} files: {avg_miou:.3f}")
        _mlflow_log("inference/avg_miou", avg_miou)

    # Save results
    results_path = os.path.join(output_dir, "inference_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    _mlflow_artifact(results_path)

    return results


# =============================================================================
# EPOCH RUNNER
# =============================================================================

def _run_epoch(model, loader, criterion, optimizer, device, num_classes, train=True):
    """Single train or eval epoch. Returns (avg_loss, metrics_dict)."""
    model.train() if train else model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["label"]
            logits = model(batch)

            loss = criterion(logits.reshape(-1, num_classes), labels.reshape(-1))

            if train and optimizer:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            all_preds.append(logits.argmax(-1).detach().cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    preds = np.concatenate([x.flatten() for x in all_preds])
    labels_arr = np.concatenate([x.flatten() for x in all_labels])
    return total_loss / max(len(loader), 1), compute_metrics(preds, labels_arr, num_classes)


# =============================================================================
# MLFLOW HELPERS
# =============================================================================

def _mlflow_log(key, value, step=None):
    try:
        import mlflow
        if mlflow.active_run():
            mlflow.log_metric(key, float(value), step=step)
    except (ImportError, Exception):
        pass

def _mlflow_artifact(path):
    try:
        import mlflow
        if mlflow.active_run() and os.path.isfile(path):
            mlflow.log_artifact(path)
    except (ImportError, Exception):
        pass


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

# def run_experiment(cfg, skip_inference=False, inference_only=False, run_name=None):
#     """
#         Main experiment function. Called by CLI or programmatically.
#      """
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     nc = cfg.num_classes
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#
#     # ==========================================
#     # -- Start MLflow run (Fusion Style) --
#     # ==========================================
#     # Set this FIRST so we know exactly where data is going
#     mlflow.set_tracking_uri('./mlruns')
#
#     # Create a dynamic EXPERIMENT name
#     exp_name = f"Peren_{cfg.dataset.upper()}_{datetime.now().strftime('%Y%m%d')}"
#     mlflow.set_experiment(exp_name)
#
#     # Create a descriptive RUN name
#     if run_name is None:
#         run_name = f"model_pts{cfg.num_points}_ep{cfg.epochs}_lr{cfg.lr}"
#
#     # Start the run
#     mlflow.start_run(run_name=run_name)
#
#     # Log params and tags
#     try:
#         log_mlflow_params(cfg)
#     except NameError:
#         pass # Ignore if log_mlflow_params isn't properly imported
#
#     mlflow.set_tag("timestamp", timestamp)
#     mlflow.set_tag("device", str(device))
#     # ==========================================
#
#     log.info("=" * 72)
#     log.info("  PEREN 2.0 — EXPERIMENT PIPELINE")
#     log.info("=" * 72)
#     log.info(f"  Dataset   : {cfg.dataset.upper()}")
#     log.info(f"  Run name  : {run_name}")
#     log.info(f"  Points    : {cfg.num_points:,}  |  Epochs: {cfg.epochs}  |  LR: {cfg.lr}")
#     log.info("  " + "-" * 70)
#     log.info("  [!] LIVE TRACKING URL: http://127.0.0.1:5000")
#     log.info("  [!] (Ensure 'mlflow ui' is running in a separate terminal)")
#     log.info("=" * 72)
#
#     t_start = time.time()
#
#     # -- Build model --
#     if inference_only:
#         dropout = 0.0
#     else:
#         dropout = cfg.raw.get("model", {}).get("dropout_train", 0.3)
#
#     model = build_model(cfg, dropout=dropout).to(device)
#     n_params = sum(p.numel() for p in model.parameters())
#     log.info(f"  Model params: {n_params:,}")
#     _mlflow_log("model/n_parameters", n_params)
#
#     # Load pretrained if specified (for fine-tuning)
#     if not inference_only and cfg.pretrained_checkpoint and os.path.isfile(cfg.pretrained_checkpoint):
#         log.info(f"  Loading pretrained: {cfg.pretrained_checkpoint}")
#         load_checkpoint(model, cfg.pretrained_checkpoint, device=device)
#         try:
#             # import mlflow
#             if mlflow.active_run():
#                 mlflow.set_tag("pretrained_from", cfg.pretrained_checkpoint)
#         except (ImportError, Exception):
#             pass
#
#     # ================================================================
#     # PHASE 1: TRAIN
#     # ================================================================
#     if not inference_only:
#         log.info("\n" + "=" * 72)
#         log.info("  PHASE 1: TRAINING")
#         log.info("=" * 72)
#
#         train_loader, val_loader, class_counts = get_dataloaders(cfg)
#
#         # Class weights
#         weights = compute_class_weights(
#             class_counts,
#             manual_weights=cfg.manual_class_weights,
#             blend_ratio=cfg.manual_blend_ratio,
#             num_classes=nc,
#         )
#         log.info(f"  Class weights: {np.round(weights, 3)}")
#
#         criterion = FocalDiceLoss(
#             num_classes=nc, alpha=weights.tolist(),
#             gamma=cfg.gamma, focal_w=cfg.focal_weight, dice_w=cfg.dice_weight,
#         ).to(device)
#
#         best_miou, best_trunk, history = phase_train(
#             cfg, model, train_loader, val_loader, criterion, device
#         )
#
#         log.info(f"\n  Training complete. Best mIoU={best_miou:.4f}, Trunk={best_trunk:.4f}")
#
#         # ================================================================
#         # PHASE 2: TEST
#         # ================================================================
#         log.info("\n" + "=" * 72)
#         log.info("  PHASE 2: FINAL TEST EVALUATION")
#         log.info("=" * 72)
#
#         test_metrics = phase_test(cfg, model, val_loader, criterion, device)
#
#     else:
#         log.info("\n  Skipping training (--inference-only)")
#         # Load checkpoint for inference
#         ckpt_path = cfg.checkpoint or os.path.join(cfg.checkpoint_dir, "best_model.pth")
#         if os.path.isfile(ckpt_path):
#             load_checkpoint(model, ckpt_path, device=device)
#             log.info(f"  Loaded checkpoint: {ckpt_path}")
#         else:
#             log.error(f"  No checkpoint found: {ckpt_path}")
#             end_mlflow()
#             return
#
#     # ================================================================
#     # PHASE 3: INFERENCE
#     # ================================================================
#     if not skip_inference:
#         log.info("\n" + "=" * 72)
#         log.info("  PHASE 3: INFERENCE + ROBOT EXPORT")
#         log.info("=" * 72)
#
#         model.eval()
#         # Set dropout to 0 for inference
#         for m in model.modules():
#             if isinstance(m, torch.nn.Dropout):
#                 m.p = 0.0
#
#         inference_results = phase_inference(cfg, model, device)
#     else:
#         log.info("\n  Skipping inference (--skip-inference)")
#
#     # ================================================================
#     # SUMMARY
#     # ================================================================
#     total_time = time.time() - t_start
#
#     log.info("\n" + "=" * 72)
#     log.info("  EXPERIMENT COMPLETE")
#     log.info(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
#     log.info(f"  Checkpoint: {cfg.checkpoint_dir}/best_model.pth")
#     log.info(f"  Logs: {cfg.log_dir}/pipeline.log")
#     log.info(f"  MLflow: mlflow ui --backend-store-uri mlruns")
#     log.info("=" * 72)
#
#     _mlflow_log("experiment/total_time_s", total_time)
#     # end_mlflow()

def run_experiment(cfg, skip_inference=False, inference_only=False, run_name=None):
    """
    Main experiment function. Called by CLI or programmatically.

    Phases:
        1. Train (skip if inference_only)
        2. Test / Final evaluation
        3. Inference + Robot export (skip if skip_inference)
    """
    import mlflow  # Ensures it's available locally
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nc = cfg.num_classes
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log.info("=" * 72)
    log.info("  PEREN 2.0 — EXPERIMENT PIPELINE")
    log.info(f"  Timestamp : {timestamp}")
    log.info(f"  Dataset   : {cfg.dataset}")
    log.info(f"  Device    : {device}")
    log.info(f"  Points    : {cfg.num_points:,}  |  Epochs: {cfg.epochs}  |  LR: {cfg.lr}")
    log.info(f"  Run name  : {run_name or 'auto'}")
    log.info("=" * 72)

    # Log basic tags (the run was already opened safely inside main!)
    try:
        if mlflow.active_run():
            mlflow.set_tag("timestamp", timestamp)
            mlflow.set_tag("device", str(device))
            mlflow.set_tag("dataset", cfg.dataset)
    except Exception:
        pass

    t_start = time.time()

    # -- Build model --
    if inference_only:
        dropout = 0.0
    else:
        dropout = cfg.raw.get("model", {}).get("dropout_train", 0.3)

    model = build_model(cfg, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"  Model params: {n_params:,}")
    _mlflow_log("model/n_parameters", n_params)

    # Load pretrained if specified (for fine-tuning)
    if not inference_only and cfg.pretrained_checkpoint and os.path.isfile(cfg.pretrained_checkpoint):
        log.info(f"  Loading pretrained: {cfg.pretrained_checkpoint}")
        load_checkpoint(model, cfg.pretrained_checkpoint, device=device)
        try:
            if mlflow.active_run():
                mlflow.set_tag("pretrained_from", cfg.pretrained_checkpoint)
        except Exception:
            pass

    # ================================================================
    # PHASE 1: TRAIN
    # ================================================================
    if not inference_only:
        log.info("\n" + "=" * 72)
        log.info("  PHASE 1: TRAINING")
        log.info("=" * 72)

        train_loader, val_loader, class_counts = get_dataloaders(cfg)

        # Class weights
        weights = compute_class_weights(
            class_counts,
            manual_weights=cfg.manual_class_weights,
            blend_ratio=cfg.manual_blend_ratio,
            num_classes=nc,
        )
        log.info(f"  Class weights: {np.round(weights, 3)}")

        criterion = FocalDiceLoss(
            num_classes=nc, alpha=weights.tolist(),
            gamma=cfg.gamma, focal_w=cfg.focal_weight, dice_w=cfg.dice_weight,
        ).to(device)

        best_miou, best_trunk, history = phase_train(
            cfg, model, train_loader, val_loader, criterion, device
        )

        log.info(f"\n  Training complete. Best mIoU={best_miou:.4f}, Trunk={best_trunk:.4f}")

        # ================================================================
        # PHASE 2: TEST
        # ================================================================
        log.info("\n" + "=" * 72)
        log.info("  PHASE 2: FINAL TEST EVALUATION")
        log.info("=" * 72)

        test_metrics = phase_test(cfg, model, val_loader, criterion, device)

    else:
        log.info("\n  Skipping training (--inference-only)")
        # Load checkpoint for inference
        ckpt_path = cfg.checkpoint or os.path.join(cfg.checkpoint_dir, "best_model.pth")
        if os.path.isfile(ckpt_path):
            load_checkpoint(model, ckpt_path, device=device)
            log.info(f"  Loaded checkpoint: {ckpt_path}")
        else:
            log.error(f"  No checkpoint found: {ckpt_path}")
            return

    # ================================================================
    # PHASE 3: INFERENCE
    # ================================================================
    if not skip_inference:
        log.info("\n" + "=" * 72)
        log.info("  PHASE 3: INFERENCE + ROBOT EXPORT")
        log.info("=" * 72)

        model.eval()
        # Set dropout to 0 for inference
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0

        inference_results = phase_inference(cfg, model, device)
    else:
        log.info("\n  Skipping inference (--skip-inference)")

    # ================================================================
    # SUMMARY
    # ================================================================
    total_time = time.time() - t_start

    log.info("\n" + "=" * 72)
    log.info("  EXPERIMENT COMPLETE")
    log.info(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    log.info(f"  Checkpoint: {cfg.checkpoint_dir}/best_model.pth")
    log.info(f"  Logs: {cfg.log_dir}/pipeline.log")
    log.info("=" * 72)

    _mlflow_log("experiment/total_time_s", total_time)

    # Notice: No end_mlflow() here! It is closed automatically by the 'with' block in main()
# =============================================================================
# CLI
# =============================================================================

# def main():
#     parser = argparse.ArgumentParser(
#         description="Peren 2.0 — Experiment Pipeline (Train → Test → Inference)"
#     )
#     parser.add_argument("--config", default="config/config.yaml",
#                         help="Path to config YAML")
#     parser.add_argument("--dataset", default="hops",
#                         choices=["hops", "zed", "ids", "branch_v2"],
#                         help="Dataset to use")
#     parser.add_argument("--skip-inference", action="store_true",
#                         help="Train + test only, skip inference")
#     parser.add_argument("--inference-only", action="store_true",
#                         help="Skip training, run inference with existing checkpoint")
#     parser.add_argument("--run-name", default=None,
#                         help="Custom MLflow run name (default: auto-generated)")
#
#     # Hyperparameter overrides
#     parser.add_argument("--epochs", type=int, default=None)
#     parser.add_argument("--lr", type=float, default=None)
#     parser.add_argument("--batch-size", type=int, default=None)
#     parser.add_argument("--num-points", type=int, default=None)
#     parser.add_argument("--augment", action="store_true", default=None)
#
#     args = parser.parse_args()
#
#     cfg = load_config(args.config, dataset=args.dataset)
#
#     # Apply CLI overrides
#     if args.epochs is not None:     cfg.epochs = args.epochs
#     if args.lr is not None:         cfg.lr = args.lr
#     if args.batch_size is not None: cfg.batch_size = args.batch_size
#     if args.num_points is not None: cfg.num_points = args.num_points
#     if args.augment is not None:    cfg.augment = args.augment
#
#     print_config(cfg)
#
#     run_experiment(
#         cfg,
#         skip_inference=args.skip_inference,
#         inference_only=args.inference_only,
#         run_name=args.run_name,
#     )
#
#
# if __name__ == "__main__":
#     main()

def main():
    parser = argparse.ArgumentParser(
        description="Peren 2.0 — Experiment Pipeline (Train → Test → Inference)"
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML")
    parser.add_argument("--dataset", default="hops", choices=["hops", "zed", "ids", "branch_v2"], help="Dataset to use")
    parser.add_argument("--skip-inference", action="store_true", help="Train + test only, skip inference")
    parser.add_argument("--inference-only", action="store_true", help="Skip training, run inference with existing checkpoint")
    parser.add_argument("--run-name", default=None, help="Custom MLflow run name (default: auto-generated)")

    # Hyperparameter overrides
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-points", type=int, default=None)
    parser.add_argument("--augment", action="store_true", default=None)

    args = parser.parse_args()

    cfg = load_config(args.config, dataset=args.dataset)

    # Apply CLI overrides
    if args.epochs is not None:     cfg.epochs = args.epochs
    if args.lr is not None:         cfg.lr = args.lr
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.num_points is not None: cfg.num_points = args.num_points
    if args.augment is not None:    cfg.augment = args.augment

    print_config(cfg)

    # =========================================================================
    # FUSION-STYLE MLFLOW WRAPPER
    # =========================================================================
    import mlflow

    # 1. Point MLflow to the local folder
    mlflow.set_tracking_uri('./mlruns')

    # 2. Create the dynamic Experiment name (e.g., "Peren_BRANCH_V2_20260416")
    exp_name = f"Peren_{cfg.dataset.upper()}_{datetime.now().strftime('%Y%m%d')}"
    mlflow.set_experiment(exp_name)

    # 3. Create the Run name (the specific model variant)
    run_name = args.run_name or f"pts{cfg.num_points}_ep{cfg.epochs}_lr{cfg.lr}"

    # 4. Use the Context Manager (this guarantees the run opens and closes cleanly)
    with mlflow.start_run(run_name=run_name) as run:

        # Log basic config straight away
        mlflow.log_params({
            "dataset": cfg.dataset,
            "epochs": cfg.epochs,
            "lr": cfg.lr,
            "num_points": cfg.num_points,
            "batch_size": cfg.batch_size
        })

        # Print the tracking info exactly like Fusion does
        print(f"\n" + "="*60)
        print(f"MLFLOW TRACKING STARTED")
        print(f"Run ID    : {run.info.run_id}")
        print(f"Experiment: {exp_name}")
        print(f"UI        : http://127.0.0.1:5000")
        print(f"="*60 + "\n")

        # Execute the actual pipeline
        run_experiment(
            cfg,
            skip_inference=args.skip_inference,
            inference_only=args.inference_only,
            run_name=run_name,
        )

if __name__ == "__main__":
    main()