"""
evaluate.py
===========
Evaluate trained RGBD model on test set with full metrics.

Outputs:
    - Per-class IoU, Precision, Recall, F1
    - Mean IoU
    - Confusion matrix
    - Per-class pixel distribution
    - Comparison table (for paper)

Usage:
    python RGB+Depth/evaluate.py \
        --model models/mask2former_rgbd/best_model.pth \
        --config RGB+Depth/configs/rgbd_config.yaml
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    import yaml
except ImportError:
    yaml = None

sys.path.insert(0, os.path.dirname(__file__))
from dataset import RGBDSegmentationDataset
from model import RGBDSegModel  # FIX: was "model2" — file is called model.py


def compute_confusion_matrix(all_preds, all_targets, num_classes):
    """Compute NxN confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for c_true in range(num_classes):
        for c_pred in range(num_classes):
            cm[c_true, c_pred] = ((all_targets == c_true) & (all_preds == c_pred)).sum()
    return cm


def compute_metrics(all_preds, all_targets, num_classes, class_names):
    """Compute per-class and mean metrics."""
    results = {"per_class": {}, "mean": {}}

    ious, precisions, recalls, f1s = [], [], [], []

    for c in range(num_classes):
        pred_c = (all_preds == c)
        target_c = (all_targets == c)

        tp = (pred_c & target_c).sum()
        fp = (pred_c & ~target_c).sum()
        fn = (~pred_c & target_c).sum()

        iou = tp / max(tp + fp + fn, 1)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        pixel_count = int(target_c.sum())
        pixel_pct = pixel_count / max(all_targets.size, 1) * 100

        name = class_names[c] if c < len(class_names) else f"class_{c}"
        results["per_class"][name] = {
            "iou": round(float(iou), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "pixel_count": pixel_count,
            "pixel_pct": round(pixel_pct, 2),
        }

        ious.append(float(iou))
        precisions.append(float(precision))
        recalls.append(float(recall))
        f1s.append(float(f1))

    results["mean"] = {
        "miou": round(np.mean(ious), 4),
        "mean_precision": round(np.mean(precisions), 4),
        "mean_recall": round(np.mean(recalls), 4),
        "mean_f1": round(np.mean(f1s), 4),
    }

    return results


def print_results_table(results, class_names):
    """Print results as a formatted table (paper-ready)."""
    print(f"\n  {'Class':<18} {'IoU':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Pixels':>12} {'%':>7}")
    print(f"  {'─' * 73}")

    for name in class_names:
        if name in results["per_class"]:
            m = results["per_class"][name]
            print(f"  {name:<18} {m['iou']:>8.3f} {m['precision']:>8.3f} {m['recall']:>8.3f} {m['f1']:>8.3f} {m['pixel_count']:>12,} {m['pixel_pct']:>6.1f}%")

    print(f"  {'─' * 73}")
    m = results["mean"]
    print(f"  {'Mean':<18} {m['miou']:>8.3f} {m['mean_precision']:>8.3f} {m['mean_recall']:>8.3f} {m['mean_f1']:>8.3f}")


def print_confusion_matrix(cm, class_names):
    """Print confusion matrix."""
    print(f"\n  Confusion Matrix (rows = ground truth, cols = predicted):\n")

    # Header
    header = f"  {'':>14}"
    for name in class_names:
        short = name[:8]
        header += f" {short:>8}"
    print(header)
    print(f"  {'─' * (14 + 9 * len(class_names))}")

    # Rows
    for i, name in enumerate(class_names):
        row = f"  {name:>14}"
        for j in range(len(class_names)):
            row += f" {cm[i, j]:>8,}"
        # Add row accuracy
        row_total = cm[i].sum()
        row_acc = cm[i, i] / max(row_total, 1) * 100
        row += f"  ({row_acc:.1f}%)"
        print(row)


def main():
    parser = argparse.ArgumentParser(description="Evaluate RGBD segmentation model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="RGB_Depth/configs/rgbd_config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = config["data"]["num_classes"]
    class_names = config["data"]["classes"]

    print(f"\n{'=' * 50}")
    print(f"  RGBD Model Evaluation")
    print(f"{'=' * 50}")

    # Load model — read architecture info from checkpoint if available
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)

    saved_config = checkpoint.get("config", {})
    architecture = checkpoint.get("architecture", "unknown")
    train_epoch = checkpoint.get("epoch", "?")
    train_miou = checkpoint.get("val_miou", "?")

    print(f"  Architecture: {architecture}")
    print(f"  Trained for: {train_epoch} epochs")
    print(f"  Val mIoU at save: {train_miou}")

    # Create model with deep_supervision=False for eval (no aux heads needed)
    model = RGBDSegModel(num_classes=num_classes, pretrained=False, deep_supervision=False)

    # Load weights — handle potential key mismatches from deep supervision heads
    state_dict = checkpoint["model_state_dict"]
    model_keys = set(model.state_dict().keys())
    saved_keys = set(state_dict.keys())

    # Filter out aux head weights if model was saved with deep_supervision=True
    # but we're loading with deep_supervision=False
    extra_keys = saved_keys - model_keys
    if extra_keys:
        print(f"  Skipping {len(extra_keys)} extra keys from checkpoint (aux heads)")
        state_dict = {k: v for k, v in state_dict.items() if k in model_keys}

    missing_keys = model_keys - saved_keys
    if missing_keys:
        print(f"  WARNING: {len(missing_keys)} keys missing from checkpoint")

    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()

    # Test dataset
    dataset_dir = config["data"]["dataset_dir"]
    img_size = config["data"]["img_size"]
    test_ds = RGBDSegmentationDataset(dataset_dir, "test", img_size, augment=False, num_classes=num_classes)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=4)

    print(f"  Test samples: {len(test_ds)}")

    # Run evaluation
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for rgbd, mask in test_loader:
            rgbd = rgbd.to(device)
            output = model(rgbd)

            # Handle dict output (shouldn't happen in eval, but just in case)
            if isinstance(output, dict):
                output = output["seg"]

            if output.shape[2:] != mask.shape[1:]:
                output = torch.nn.functional.interpolate(
                    output, size=mask.shape[1:], mode="bilinear", align_corners=False
                )
            preds = output.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(mask.numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # Compute and print metrics
    results = compute_metrics(all_preds, all_targets, num_classes, class_names)
    print_results_table(results, class_names)

    # Compute and print confusion matrix
    cm = compute_confusion_matrix(all_preds, all_targets, num_classes)
    print_confusion_matrix(cm, class_names)
    results["confusion_matrix"] = cm.tolist()

    # Save
    save_dir = os.path.dirname(args.model)
    results_path = os.path.join(save_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved: {results_path}")


if __name__ == "__main__":
    main()