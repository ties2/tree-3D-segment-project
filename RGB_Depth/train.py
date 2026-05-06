"""
train.py
========
Train Mask2Former/UNet++ on RGBD data for semantic segmentation.

Usage:
    python RGB+Depth/train.py --config RGB+Depth/configs/rgbd_config.yaml
    python RGB+Depth/train.py --config RGB+Depth/configs/rgbd_config.yaml --epochs 50 --lr 0.0001
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from segmentation_models_pytorch.losses import DiceLoss, FocalLoss

try:
    import yaml
except ImportError:
    print("ERROR: pip install pyyaml")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(__file__))
from dataset import RGBDSegmentationDataset
from model import RGBDSegModel


def compute_miou(preds, targets, num_classes):
    """Compute mean IoU across all classes."""
    ious = []
    for c in range(num_classes):
        pred_c = (preds == c)
        target_c = (targets == c)
        intersection = (pred_c & target_c).sum().item()
        union = (pred_c | target_c).sum().item()
        if union > 0:
            ious.append(intersection / union)
    return np.mean(ious) if ious else 0.0


def train_one_epoch(model, loader, criterion, optimizer, device, num_classes):
    model.train()
    total_loss = 0
    all_preds, all_targets = [], []

    for batch_idx, (rgbd, mask) in enumerate(loader):
        rgbd = rgbd.to(device)
        mask = mask.to(device)

        optimizer.zero_grad()
        output = model(rgbd)

        # Resize output to match mask if needed
        if output.shape[2:] != mask.shape[1:]:
            output = nn.functional.interpolate(
                output, size=mask.shape[1:], mode="bilinear", align_corners=False
            )

        loss = criterion(output, mask)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = output.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_targets.append(mask.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    miou = compute_miou(all_preds, all_targets, num_classes)

    return total_loss / len(loader), miou


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []

    for rgbd, mask in loader:
        rgbd = rgbd.to(device)
        mask = mask.to(device)

        output = model(rgbd)
        if output.shape[2:] != mask.shape[1:]:
            output = nn.functional.interpolate(
                output, size=mask.shape[1:], mode="bilinear", align_corners=False
            )

        loss = criterion(output, mask)
        total_loss += loss.item()

        preds = output.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_targets.append(mask.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    miou = compute_miou(all_preds, all_targets, num_classes)

    return total_loss / len(loader), miou


def main():
    parser = argparse.ArgumentParser(description="Train RGBD segmentation model")
    parser.add_argument("--config", default="RGB+Depth/configs/rgbd_config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--backbone", default=None, help="resnet50, resnet101, efficientnet-b4, etc.")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Override from CLI
    epochs = args.epochs or config["training"]["epochs"]
    lr = args.lr or config["training"]["learning_rate"]
    bs = args.batch_size or config["training"]["batch_size"]
    backbone = args.backbone or "resnet50"
    num_classes = config["data"]["num_classes"]
    save_dir = config["training"]["save_dir"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 50}")
    print(f"  RGBD Semantic Segmentation Training")
    print(f"{'=' * 50}")
    print(f"  Device: {device}")
    print(f"  Backbone: {backbone}")
    print(f"  Classes: {num_classes} ({config['data']['classes']})")
    print(f"  Epochs: {epochs}, LR: {lr}, Batch: {bs}")

    # Dataset
    dataset_dir = config["data"]["dataset_dir"]
    img_size = config["data"]["img_size"]

    train_ds = RGBDSegmentationDataset(dataset_dir, "train", img_size, augment=True, num_classes=num_classes)
    val_ds = RGBDSegmentationDataset(dataset_dir, "val", img_size, augment=False, num_classes=num_classes)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = RGBDSegModel(num_classes=num_classes, backbone=backbone, pretrained=True)
    model = model.to(device)

    # Class weights
    if config["training"]["use_class_weights"]:
        weights = train_ds.get_class_weights().to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config["training"]["weight_decay"])

    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    os.makedirs(save_dir, exist_ok=True)
    best_miou = 0.0
    history = []

    print(f"\n  {'Epoch':>5} {'Train Loss':>12} {'Train mIoU':>12} {'Val Loss':>12} {'Val mIoU':>12} {'LR':>10}")
    print(f"  {'-' * 65}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_miou = train_one_epoch(model, train_loader, criterion, optimizer, device, num_classes)
        val_loss, val_miou = validate(model, val_loader, criterion, device, num_classes)

        scheduler.step()
        cur_lr = scheduler.get_last_lr()[0]

        print(f"  {epoch:>5} {train_loss:>12.4f} {train_miou:>12.4f} {val_loss:>12.4f} {val_miou:>12.4f} {cur_lr:>10.6f}")

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_miou": train_miou,
            "val_loss": val_loss, "val_miou": val_miou, "lr": cur_lr,
        })

        # Save best
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_miou": val_miou,
                "config": config,
            }, os.path.join(save_dir, "best_model.pth"))
            print(f"  {'':>5} *** New best: mIoU = {val_miou:.4f} ***")

    # Save training history
    with open(os.path.join(save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Training complete!")
    print(f"  Best val mIoU: {best_miou:.4f}")
    print(f"  Model saved: {save_dir}/best_model.pth")


if __name__ == "__main__":
    main()
