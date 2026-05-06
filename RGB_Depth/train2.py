"""
train.py
========
Train RGBD segmentation model with dual-encoder architecture.

Supports the new CombinedLoss (CE + Dice + Boundary + deep supervision)
and the model's dict output during training.

Usage:
    python RGB+Depth/train.py --config RGB+Depth/configs/rgbd_config.yaml
    python RGB+Depth/train.py --config RGB+Depth/configs/rgbd_config.yaml --epochs 200 --lr 0.0001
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

try:
    import yaml
except ImportError:
    print("ERROR: pip install pyyaml")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(__file__))
from dataset import RGBDSegmentationDataset
from model2 import RGBDSegModel, CombinedLoss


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


def get_seg_output(output):
    """Extract segmentation logits from model output (handles dict or tensor)."""
    if isinstance(output, dict):
        return output["seg"]
    return output


def train_one_epoch(model, loader, criterion, optimizer, device, num_classes):
    model.train()
    total_loss = 0
    all_preds, all_targets = [], []

    for batch_idx, (rgbd, mask) in enumerate(loader):
        rgbd = rgbd.to(device)
        mask = mask.to(device)

        optimizer.zero_grad()
        output = model(rgbd)

        # Get segmentation logits for metrics
        seg_out = get_seg_output(output)

        # Resize if needed
        if seg_out.shape[2:] != mask.shape[1:]:
            if isinstance(output, dict):
                output["seg"] = nn.functional.interpolate(
                    output["seg"], size=mask.shape[1:], mode="bilinear", align_corners=False
                )
                if "boundary" in output:
                    output["boundary"] = nn.functional.interpolate(
                        output["boundary"], size=mask.shape[1:], mode="bilinear", align_corners=False
                    )
                seg_out = output["seg"]
            else:
                output = nn.functional.interpolate(
                    output, size=mask.shape[1:], mode="bilinear", align_corners=False
                )
                seg_out = output

        loss = criterion(output, mask)
        loss.backward()

        # Gradient clipping (stabilizes training with multi-task loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()

        preds = seg_out.detach().argmax(dim=1).cpu()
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

        output = model(rgbd)  # eval mode → returns tensor, not dict
        if output.shape[2:] != mask.shape[1:]:
            output = nn.functional.interpolate(
                output, size=mask.shape[1:], mode="bilinear", align_corners=False
            )

        # Use simple CE for validation loss (comparable across experiments)
        loss = nn.functional.cross_entropy(output, mask)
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
    print(f"\n{'=' * 60}")
    print(f"  RGBD Semantic Segmentation — Dual Encoder Training")
    print(f"{'=' * 60}")
    print(f"  Device: {device}")
    print(f"  Backbone: {backbone} (RGB) + resnet34 (Depth)")
    print(f"  Classes: {num_classes} ({config['data']['classes']})")
    print(f"  Epochs: {epochs}, LR: {lr}, Batch: {bs}")
    print(f"  Loss: CE (weighted) + Dice + Boundary + Deep Supervision")

    # Dataset
    dataset_dir = config["data"]["dataset_dir"]
    img_size = config["data"]["img_size"]

    train_ds = RGBDSegmentationDataset(dataset_dir, "train", img_size, augment=True, num_classes=num_classes)
    val_ds = RGBDSegmentationDataset(dataset_dir, "val", img_size, augment=False, num_classes=num_classes)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = RGBDSegModel(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=True,
        deep_supervision=True,
        dropout=0.1,
    )
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,} total, {trainable:,} trainable")

    # Class weights for loss
    class_weights = None
    if config["training"]["use_class_weights"]:
        class_weights = train_ds.get_class_weights().to(device)

    # Combined loss
    criterion = CombinedLoss(
        num_classes=num_classes,
        class_weights=class_weights,
        ce_weight=1.0,
        dice_weight=1.0,
        boundary_weight=0.5,
        aux_weight=0.4,
    ).to(device)

    # Optimizer with differential learning rates
    # Encoder LR = base LR (pretrained, fine-tune gently)
    # Decoder/Heads LR = 10× base LR (randomly initialized, learn fast)
    encoder_params = []
    decoder_params = []
    for name, param in model.named_parameters():
        if "encoder" in name:
            encoder_params.append(param)
        else:
            decoder_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": lr},
        {"params": decoder_params, "lr": lr * 10},
    ], weight_decay=config["training"]["weight_decay"])

    # Scheduler: warmup + cosine annealing
    warmup_epochs = min(5, epochs // 10)
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training loop
    os.makedirs(save_dir, exist_ok=True)
    best_miou = 0.0
    patience_counter = 0
    patience = config["training"].get("early_stopping_patience", 30)
    history = []

    print(f"\n  {'Epoch':>5} {'Train Loss':>12} {'Train mIoU':>12} {'Val Loss':>12} {'Val mIoU':>12} {'LR':>12} {'Time':>8}")
    print(f"  {'-' * 75}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_miou = train_one_epoch(model, train_loader, criterion, optimizer, device, num_classes)
        val_loss, val_miou = validate(model, val_loader, criterion, device, num_classes)

        scheduler.step()
        cur_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(f"  {epoch:>5} {train_loss:>12.4f} {train_miou:>12.4f} {val_loss:>12.4f} {val_miou:>12.4f} {cur_lr:>12.8f} {elapsed:>7.1f}s")

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_miou": train_miou,
            "val_loss": val_loss, "val_miou": val_miou, "lr": cur_lr,
        })

        # Save best
        if val_miou > best_miou:
            best_miou = val_miou
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_miou": val_miou,
                "config": config,
                "architecture": "dual_encoder_attention_fusion",
            }, os.path.join(save_dir, "best_model.pth"))
            print(f"  {'':>5} *** New best: mIoU = {val_miou:.4f} ***")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"\n  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    # Save training history
    with open(os.path.join(save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Training complete!")
    print(f"  Best val mIoU: {best_miou:.4f}")
    print(f"  Model saved: {save_dir}/best_model.pth")


if __name__ == "__main__":
    main()