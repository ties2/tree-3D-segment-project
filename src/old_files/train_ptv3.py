# """
# train_ptv3.py
# =============
# Train Point Transformer V3 on ZED point clouds with skeleton-based pseudo-labels.
#
# Data format: .npy files with shape (N, 7): [x, y, z, nx, ny, nz, label]
#   label 0 = trunk
#   label 1 = branch
#
# Usage:
#     # Quick test on one file
#     python PTV3/train_ptv3.py --test
#
#     # Train on all labeled data
#     python PTV3/train_ptv3.py --epochs 100
#
#     # Train with augmentation
#     python PTV3/train_ptv3.py --epochs 100 --augment
#
#     # Evaluate only
#     python PTV3/train_ptv3.py --eval --checkpoint models/ptv3_best.pth
# """
#
# import argparse
# import glob
# import json
# import os
# import sys
# import time
# import random
#
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import Dataset, DataLoader
#
#
# # ══════════════════════════════════════════════════════════════
# #  DATASET
# # ══════════════════════════════════════════════════════════════
#
# class PearTreeDataset(Dataset):
#     """
#     Point cloud dataset for trunk/branch segmentation.
#
#     Each .npy file: (N, 7) = [x, y, z, nx, ny, nz, label]
#     """
#
#     def __init__(self, npy_files, num_points=50000, augment=False, num_classes=2):
#         self.files = npy_files
#         self.num_points = num_points
#         self.augment = augment
#         self.num_classes = num_classes
#         print(f"  Dataset: {len(self.files)} files, {num_points} points/sample, augment={augment}")
#
#     def __len__(self):
#         return len(self.files)
#
#     def __getitem__(self, idx):
#         #new method
#         # data = np.load(self.files[idx]).astype(np.float32)
#         #
#         # # Split into components
#         # coords = data[:, :3]    # x, y, z
#         # normals = data[:, 3:6]  # nx, ny, nz
#         # labels = data[:, 6].astype(np.int64)  # class label
#
#         # تغییر یافته برای خواندن دیکشنری‌های تولید شده توسط hops_demo.py
#         data = np.load(self.files[idx], allow_pickle=True).item()
#
#         coords = data["coord"].astype(np.float32)
#         labels = data["segment"].astype(np.int64)
#
#         # Safely extract normals (fallback to zeros if not present)
#         if "normal" in data:
#             normals = data["normal"].astype(np.float32)
#         else:
#             normals = np.zeros_like(coords)
#
#         # Subsample or pad to fixed size
#         n = len(coords)
#         if n > self.num_points:
#             indices = np.random.choice(n, self.num_points, replace=False)
#         elif n < self.num_points:
#             indices = np.random.choice(n, self.num_points, replace=True)
#         else:
#             indices = np.arange(n)
#
#         coords = coords[indices]
#         normals = normals[indices]
#         labels = labels[indices]
#
#         # Augmentation
#         if self.augment:
#             coords, normals = self._augment(coords, normals)
#
#         # Normalize coordinates to zero-mean
#         coords = coords - coords.mean(axis=0)
#
#         # Features = normals (or coords + normals)
#         features = np.concatenate([coords, normals], axis=1)  # (N, 6)
#
#         return {
#             "coord": torch.from_numpy(coords).float(),
#             "feat": torch.from_numpy(features).float(),
#             "label": torch.from_numpy(labels).long(),
#         }
#
#     def _augment(self, coords, normals):
#         """Apply random augmentations."""
#         # Random rotation around Y axis (vertical)
#         angle = random.uniform(0, 2 * np.pi)
#         cos_a, sin_a = np.cos(angle), np.sin(angle)
#         rot = np.array([[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]])
#         coords = coords @ rot.T
#         normals = normals @ rot.T
#
#         # Random scaling (0.9 - 1.1)
#         scale = random.uniform(0.9, 1.1)
#         coords = coords * scale
#
#         # Random jitter (±2mm)
#         jitter = np.random.normal(0, 0.002, coords.shape).astype(np.float32)
#         coords = coords + jitter
#
#         # Random flip X
#         if random.random() > 0.5:
#             coords[:, 0] = -coords[:, 0]
#             normals[:, 0] = -normals[:, 0]
#
#         return coords, normals
#
#
# # ══════════════════════════════════════════════════════════════
# #  SIMPLE POINTNET++ MODEL (fallback if Pointcept fails)
# # ══════════════════════════════════════════════════════════════
#
# class SimplePointNet(nn.Module):
#     """
#     Simplified PointNet for point cloud segmentation.
#     Used as baseline comparison against PTv3.
#     """
#
#     def __init__(self, in_channels=6, num_classes=2):
#         super().__init__()
#         self.mlp1 = nn.Sequential(
#             nn.Linear(in_channels, 64), nn.BatchNorm1d(64), nn.ReLU(),
#             nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(),
#             nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(),
#         )
#         self.mlp2 = nn.Sequential(
#             nn.Linear(256 + 128 + 64, 256), nn.BatchNorm1d(256), nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, num_classes),
#         )
#         # Store intermediate features for skip connections
#         self.feat64 = None
#         self.feat128 = None
#
#     def forward(self, x):
#         # x: (B, N, in_channels)
#         B, N, _ = x.shape
#
#         # Per-point features with skip connections
#         h = self.mlp1[0](x)  # Linear 64
#         h = self.mlp1[1](h.reshape(-1, 64)).reshape(B, N, 64)  # BN
#         h = self.mlp1[2](h)  # ReLU
#         feat64 = h
#
#         h = self.mlp1[3](h)  # Linear 128
#         h = self.mlp1[4](h.reshape(-1, 128)).reshape(B, N, 128)
#         h = self.mlp1[5](h)
#         feat128 = h
#
#         h = self.mlp1[6](h)  # Linear 256
#         h = self.mlp1[7](h.reshape(-1, 256)).reshape(B, N, 256)
#         h = self.mlp1[8](h)
#
#         # Concatenate skip connections
#         h = torch.cat([h, feat128, feat64], dim=-1)  # (B, N, 256+128+64)
#
#         # Per-point classification
#         h = self.mlp2[0](h)
#         h = self.mlp2[1](h.reshape(-1, 256)).reshape(B, N, 256)
#         h = self.mlp2[2](h)
#         h = self.mlp2[3](h)  # dropout
#         h = self.mlp2[4](h)
#         h = self.mlp2[5](h.reshape(-1, 128)).reshape(B, N, 128)
#         h = self.mlp2[6](h)
#         h = self.mlp2[7](h)  # dropout
#         h = self.mlp2[8](h)  # Linear num_classes
#
#         return h  # (B, N, num_classes)
#
#
# # ══════════════════════════════════════════════════════════════
# #  METRICS
# # ══════════════════════════════════════════════════════════════
#
# def compute_metrics(all_preds, all_labels, num_classes=2):
#     """Compute per-class IoU, precision, recall, F1."""
#     results = {}
#     class_names = ["trunk", "branch"] if num_classes == 2 else [f"class_{i}" for i in range(num_classes)]
#     ious = []
#
#     for c in range(num_classes):
#         tp = ((all_preds == c) & (all_labels == c)).sum()
#         fp = ((all_preds == c) & (all_labels != c)).sum()
#         fn = ((all_preds != c) & (all_labels == c)).sum()
#
#         iou = tp / max(tp + fp + fn, 1)
#         prec = tp / max(tp + fp, 1)
#         rec = tp / max(tp + fn, 1)
#         f1 = 2 * prec * rec / max(prec + rec, 1e-8)
#
#         results[class_names[c]] = {
#             "iou": round(float(iou), 4),
#             "precision": round(float(prec), 4),
#             "recall": round(float(rec), 4),
#             "f1": round(float(f1), 4),
#         }
#         ious.append(float(iou))
#
#     results["miou"] = round(np.mean(ious), 4)
#     return results
#
#
# # ══════════════════════════════════════════════════════════════
# #  TRAINING
# # ══════════════════════════════════════════════════════════════
#
# def train_one_epoch(model, loader, criterion, optimizer, device):
#     model.train()
#     total_loss = 0
#     all_preds, all_labels = [], []
#
#     for batch in loader:
#         feat = batch["feat"].to(device)    # (B, N, 6)
#         labels = batch["label"].to(device)  # (B, N)
#
#         optimizer.zero_grad()
#         output = model(feat)  # (B, N, num_classes)
#
#         loss = criterion(output.reshape(-1, output.shape[-1]), labels.reshape(-1))
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#         optimizer.step()
#
#         total_loss += loss.item()
#         all_preds.append(output.argmax(-1).cpu().numpy())
#         all_labels.append(labels.cpu().numpy())
#
#     all_preds = np.concatenate([p.flatten() for p in all_preds])
#     all_labels = np.concatenate([l.flatten() for l in all_labels])
#     metrics = compute_metrics(all_preds, all_labels)
#
#     return total_loss / len(loader), metrics
#
#
# @torch.no_grad()
# def evaluate(model, loader, criterion, device):
#     model.eval()
#     total_loss = 0
#     all_preds, all_labels = [], []
#
#     for batch in loader:
#         feat = batch["feat"].to(device)
#         labels = batch["label"].to(device)
#
#         output = model(feat)
#         loss = criterion(output.reshape(-1, output.shape[-1]), labels.reshape(-1))
#
#         total_loss += loss.item()
#         all_preds.append(output.argmax(-1).cpu().numpy())
#         all_labels.append(labels.cpu().numpy())
#
#     all_preds = np.concatenate([p.flatten() for p in all_preds])
#     all_labels = np.concatenate([l.flatten() for l in all_labels])
#     metrics = compute_metrics(all_preds, all_labels)
#
#     return total_loss / len(loader), metrics
#
#
# def main():
#     parser = argparse.ArgumentParser(description="Train 3D segmentation on pear tree point clouds")
#     parser.add_argument("--data-dir", default="output/segmentation", help="Directory with .npy files")
#     parser.add_argument("--epochs", type=int, default=100)
#     parser.add_argument("--lr", type=float, default=0.001)
#     parser.add_argument("--batch-size", type=int, default=4)
#     parser.add_argument("--num-points", type=int, default=30000)
#     parser.add_argument("--augment", action="store_true")
#     parser.add_argument("--model", default="pointnet", choices=["pointnet", "ptv3"])
#     parser.add_argument("--test", action="store_true", help="Quick test on 1 file")
#     parser.add_argument("--eval", action="store_true")
#     parser.add_argument("--checkpoint", default=None)
#     parser.add_argument("--save-dir", default="models/pointnet_3d")
#     args = parser.parse_args()
#
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#     print("=" * 55)
#     print("  3D Point Cloud Segmentation: Trunk vs Branch_v2")
#     print("=" * 55)
#     print(f"  Device: {device}")
#     print(f"  Model: {args.model}")
#
#     # Find label files
#     npy_files = sorted(glob.glob(os.path.join(args.data_dir, "*.npy")))
#
#     print(f"  Found {len(npy_files)} labeled point clouds in {args.data_dir}")
#
#     # Fix 1: Corrected Indentation and messages
#     if len(npy_files) == 0:
#         print(f"\n  ERROR: No .npy files found in {args.data_dir}")
#         print(f"  Run hops_demo.py first to generate the pointcept data.")
#         return
#
#     # Quick test mode
#     if args.test:
#         print(f"\n  Quick test mode: loading 1 file...")
#         # Fix 2: Load as dictionary
#         data = np.load(npy_files[0], allow_pickle=True).item()
#         print(f"  Shape (coords): {data['coord'].shape}")
#         print(f"  Labels: {np.unique(data['segment'], return_counts=True)}")
#
#         ds = PearTreeDataset([npy_files[0]], num_points=10000)
#         sample = ds[0]
#         print(f"  Sample coord: {sample['coord'].shape}")
#         print(f"  Sample feat: {sample['feat'].shape}")
#         print(f"  Sample label: {sample['label'].shape}, unique: {sample['label'].unique()}")
#
#         model = SimplePointNet(in_channels=6, num_classes=2).to(device)
#         out = model(sample['feat'].unsqueeze(0).to(device))
#         print(f"  Model output: {out.shape}")
#         print(f"\n  Quick test PASSED!")
#         return
#
#     # Split data: 80% train, 20% val
#     random.seed(42)
#     random.shuffle(npy_files)
#     split = int(len(npy_files) * 0.8)
#     train_files = npy_files[:split]
#     val_files = npy_files[split:]
#
#     print(f"  Train: {len(train_files)}, Val: {len(val_files)}")
#
#     train_ds = PearTreeDataset(train_files, args.num_points, augment=args.augment)
#     val_ds = PearTreeDataset(val_files, args.num_points, augment=False)
#
#     train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
#     val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
#
#     # Model
#     model = SimplePointNet(in_channels=6, num_classes=2).to(device)
#     n_params = sum(p.numel() for p in model.parameters())
#     print(f"  Parameters: {n_params:,}")
#
#     # Loss with class weights (trunk is usually more points)
#     # Compute class distribution
#     all_labels = []
#     for f in train_files[:5]:
#         # Fix 3: Load as dictionary for weight computation
#         d = np.load(f, allow_pickle=True).item()
#         all_labels.append(d["segment"])
#
#     all_labels = np.concatenate(all_labels)
#     counts = np.bincount(all_labels.astype(int), minlength=2)
#     weights = 1.0 / (counts / counts.sum() + 1e-6)
#     weights = weights / weights.sum() * 2
#     print(f"  Class weights: trunk={weights[0]:.2f}, branch={weights[1]:.2f}")
#
#     criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(weights).to(device))
#     optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
#
#     # Training loop
#     os.makedirs(args.save_dir, exist_ok=True)
#     best_miou = 0
#     history = []
#
#     print(f"\n  {'Epoch':>5} {'Train Loss':>12} {'Train mIoU':>12} {'Val Loss':>10} {'Val mIoU':>10}")
#     print(f"  {'-' * 55}")
#
#     for epoch in range(1, args.epochs + 1):
#         train_loss, train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
#         val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
#         scheduler.step()
#
#         entry = {
#             "epoch": epoch,
#             "train_loss": round(train_loss, 4),
#             "train_miou": train_metrics["miou"],
#             "val_loss": round(val_loss, 4),
#             "val_miou": val_metrics["miou"],
#         }
#         history.append(entry)
#
#         marker = ""
#         if val_metrics["miou"] > best_miou:
#             best_miou = val_metrics["miou"]
#             torch.save({
#                 "epoch": epoch,
#                 "model_state_dict": model.state_dict(),
#                 "val_metrics": val_metrics,
#                 "best_miou": best_miou,
#             }, os.path.join(args.save_dir, "best_model.pth"))
#             marker = " ***"
#
#         if epoch % 5 == 0 or epoch == 1 or marker:
#             print(f"  {epoch:>5} {train_loss:>12.4f} {train_metrics['miou']:>12.4f} {val_loss:>10.4f} {val_metrics['miou']:>10.4f}{marker}")
#
#     # Final evaluation
#     print(f"\n  {'=' * 55}")
#     print(f"  FINAL EVALUATION (best model)")
#     print(f"  {'=' * 55}")
#
#     ckpt = torch.load(os.path.join(args.save_dir, "best_model.pth"), weights_only=False)
#     model.load_state_dict(ckpt["model_state_dict"])
#     val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
#
#     print(f"\n  {'Class':<12} {'IoU':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
#     print(f"  {'-' * 50}")
#     for name in ["trunk", "branch"]:
#         m = val_metrics[name]
#         print(f"  {name:<12} {m['iou']:>8.3f} {m['precision']:>10.3f} {m['recall']:>8.3f} {m['f1']:>8.3f}")
#     print(f"  {'-' * 50}")
#     print(f"  {'mIoU':<12} {val_metrics['miou']:>8.3f}")
#     print(f"\n  Best model saved: {args.save_dir}/best_model.pth")
#
#     # Save history
#     with open(os.path.join(args.save_dir, "training_history.json"), "w") as f:
#         json.dump(history, f, indent=2)
#
# if __name__ == "__main__":
#     main()
"""
train_ptv3.py
=============
Train Point Transformer V3 (or SimplePointNet) on pear tree point clouds.

Usage:
    python PTV3/train_ptv3.py --data-dir hops/demo_output/pointcept --epochs 100 --augment --batch-size 2 --num-points 50000 --model ptv3
"""

import argparse
import glob
import json
import os
import sys
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# === ADD POINTCEPT TO PYTHON PATH ===
# این بخش به پایتون می‌گوید که پوشه Pointcept دقیقاً کجاست
current_dir = os.path.dirname(os.path.abspath(__file__))
pointcept_dir = os.path.abspath(os.path.join(current_dir, "..", "Pointcept"))
if pointcept_dir not in sys.path:
    sys.path.insert(0, pointcept_dir)

# Try to import Pointcept's PTv3
try:
    # We must also import the models init so it registers them
    import pointcept.models
    from pointcept.models import PointTransformerV3
    PTV3_AVAILABLE = True
except ImportError as e:
    PTV3_AVAILABLE = False
    print(f"Warning: PointTransformerV3 not found. PTv3 mode will fail. Error: {e}")

# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════

class PearTreeDataset(Dataset):
    def __init__(self, npy_files, num_points=50000, augment=False, num_classes=4):
        self.files = npy_files
        self.num_points = num_points
        self.augment = augment
        self.num_classes = num_classes

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx], allow_pickle=True).item()

        coords = data["coord"].astype(np.float32)
        labels = data["segment"].astype(np.int64)

        if "normal" in data:
            normals = data["normal"].astype(np.float32)
        else:
            normals = np.zeros_like(coords)

        # Subsample or pad
        n = len(coords)
        if n > self.num_points:
            indices = np.random.choice(n, self.num_points, replace=False)
        elif n < self.num_points:
            indices = np.random.choice(n, self.num_points, replace=True)
        else:
            indices = np.arange(n)

        coords = coords[indices]
        normals = normals[indices]
        labels = labels[indices]

        if self.augment:
            coords, normals = self._augment(coords, normals)

        coords = coords - coords.mean(axis=0)
        features = np.concatenate([coords, normals], axis=1)

        return {
            "coord": torch.from_numpy(coords).float(),
            "feat": torch.from_numpy(features).float(),
            "label": torch.from_numpy(labels).long(),
        }

    def _augment(self, coords, normals):
        angle = random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array([[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]])
        coords = coords @ rot.T
        normals = normals @ rot.T

        scale = random.uniform(0.9, 1.1)
        coords = coords * scale

        jitter = np.random.normal(0, 0.002, coords.shape).astype(np.float32)
        coords = coords + jitter

        if random.random() > 0.5:
            coords[:, 0] = -coords[:, 0]
            normals[:, 0] = -normals[:, 0]

        return coords, normals


# ══════════════════════════════════════════════════════════════
#  MODELS
# ══════════════════════════════════════════════════════════════

class SimplePointNet(nn.Module):
    """Fallback simple model for quick tests."""
    def __init__(self, in_channels=6, num_classes=4):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Linear(in_channels, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(256 + 128 + 64, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, batch):
        x = batch["feat"]
        B, N, _ = x.shape
        h = self.mlp1[0](x)
        h = self.mlp1[1](h.reshape(-1, 64)).reshape(B, N, 64)
        h = self.mlp1[2](h)
        feat64 = h

        h = self.mlp1[3](h)
        h = self.mlp1[4](h.reshape(-1, 128)).reshape(B, N, 128)
        h = self.mlp1[5](h)
        feat128 = h

        h = self.mlp1[6](h)
        h = self.mlp1[7](h.reshape(-1, 256)).reshape(B, N, 256)
        h = self.mlp1[8](h)

        h = torch.cat([h, feat128, feat64], dim=-1)

        h = self.mlp2[0](h)
        h = self.mlp2[1](h.reshape(-1, 256)).reshape(B, N, 256)
        h = self.mlp2[2](h)
        h = self.mlp2[3](h)
        h = self.mlp2[4](h)
        h = self.mlp2[5](h.reshape(-1, 128)).reshape(B, N, 128)
        h = self.mlp2[6](h)
        h = self.mlp2[7](h)
        h = self.mlp2[8](h)

        return h

#old method that not match with ptv3
# class PTv3Wrapper(nn.Module):
#     """
#     Wraps the PointTransformerV3 to accept standard (B, N, C) batches
#     and handles the internal Pointcept offset/grid generation.
#     """
#     def __init__(self, in_channels=6, num_classes=4):
#         super().__init__()
#         if not PTV3_AVAILABLE:
#             raise RuntimeError("PointTransformerV3 is not imported correctly.")
#
#         self.model = PointTransformerV3(
#             in_channels=in_channels,
#             num_classes=num_classes,
#             patch_embed_depth=1,
#             enc_depths=(2, 2, 6, 2),
#             dec_depths=(1, 1, 1, 1),
#             enable_flash=False  # Set to True if flash_attn is fully working
#         )
#
#     def forward(self, batch):
#         x_feat = batch["feat"]
#         x_coord = batch["coord"]
#         B, N, C = x_feat.shape
#         device = x_feat.device
#
#         # Flatten for Pointcept
#         flat_coord = x_coord.view(B * N, 3)
#         flat_feat = x_feat.view(B * N, C)
#
#         # 1cm voxel size quantization for grid_coord
#         grid_coord = (flat_coord / 0.01).int()
#
#         # Create offsets (where each batch ends in the flattened array)
#         offset = torch.arange(N, (B * N) + 1, N, dtype=torch.int32, device=device)
#
#         # Batch indices
#         batch_idx = torch.arange(B, device=device).view(-1, 1).repeat(1, N).view(-1)
#
#         input_dict = {
#             "coord": flat_coord,
#             "grid_coord": grid_coord,
#             "feat": flat_feat,
#             "offset": offset,
#             "batch": batch_idx
#         }
#
#         out = self.model(input_dict)
#
#         # PTv3 returns a dict or tensor depending on config
#         if isinstance(out, dict):
#             logits = out["seg_logits"]
#         else:
#             logits = out
#
#         # Reshape back to (B, N, Num_Classes)
#         return logits.view(B, N, -1)

#new method that add nn.linear to match ptv3 model with just give matris
# and check clasifier to chnage 64features to 4 clasess
class PTv3Wrapper(nn.Module):
    """
    Wraps the PointTransformerV3 to accept standard (B, N, C) batches
    and handles the internal Pointcept offset/grid generation.
    """
    def __init__(self, in_channels=6, num_classes=4):
        super().__init__()
        if not PTV3_AVAILABLE:
            raise RuntimeError("PointTransformerV3 is not imported correctly.")

        # 1. The Backbone: Memory-efficient and Segfault-proof config
        self.backbone = PointTransformerV3(
            in_channels=in_channels,
            order=("z", "z-trans", "hilbert", "hilbert-trans"),
            stride=(2, 2, 2, 2),
            enc_depths=(2, 2, 2, 6, 2),
            enc_channels=(32, 64, 128, 256, 512),
            enc_num_head=(2, 4, 8, 16, 32),
            # 🚀 FIX 1: Reduced patch sizes to save VRAM and avoid indexing out-of-bounds!
            enc_patch_size=(128, 128, 128, 128, 128),
            dec_depths=(2, 2, 2, 2),
            dec_channels=(64, 64, 128, 256),
            dec_num_head=(4, 4, 8, 16),
            dec_patch_size=(128, 128, 128, 128),
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.0,
            proj_drop=0.0,
            drop_path=0.3,
            shuffle_orders=True,
            pre_norm=True,
            enable_rpe=False,
            enable_flash=False,
            upcast_attention=False,
            upcast_softmax=False
        )

        self.classifier = nn.Linear(64, num_classes)

    def forward(self, batch):
        x_feat = batch["feat"]
        x_coord = batch["coord"]
        B, N, C = x_feat.shape
        device = x_feat.device

        # 🚀 ANTI-VENOM: Purge all NaNs and Infinities from real-world sensor data!
        x_coord = torch.nan_to_num(x_coord, nan=0.0, posinf=0.0, neginf=0.0)
        x_feat = torch.nan_to_num(x_feat, nan=0.0, posinf=0.0, neginf=0.0)

        # Flatten and enforce strict 32-bit floats for C++
        flat_coord = x_coord.view(B * N, 3).to(torch.float32).contiguous()
        flat_feat = x_feat.view(B * N, C).to(torch.float32).contiguous()

        # CLAMP: Restrict to 40m box to prevent Z-order overflow
        flat_coord = torch.clamp(flat_coord, min=-20.0, max=20.0)

        # SHIFT: Must be strictly non-negative
        flat_coord = flat_coord - flat_coord.min(dim=0, keepdim=True)[0]

        # QUANTIZE: 1cm voxels, strictly int32
        grid_coord = torch.round(flat_coord / 0.01).to(torch.int32).contiguous()

        # OFFSETS: The critical array C++ uses to split the batch (must be int32)
        offset = (torch.arange(1, B + 1, device=device) * N).to(torch.int32).contiguous()

        # BATCH INDEX: Strictly int64 for Pointcept compatibility
        batch_idx = torch.arange(B, device=device).view(-1, 1).repeat(1, N).view(-1).to(torch.int64).contiguous()

        input_dict = {
            "coord": flat_coord,
            "grid_coord": grid_coord,
            "feat": flat_feat,
            "offset": offset,
            "batch": batch_idx
        }

        out_dict = self.backbone(input_dict)
        features = out_dict["feat"]
        logits = self.classifier(features)

        return logits.view(B, N, -1)

# ══════════════════════════════════════════════════════════════
#  TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════

def compute_metrics(all_preds, all_labels, num_classes=4):
    results = {}
    class_names = ["background", "trunk", "branch", "pole"] if num_classes == 4 else [f"class_{i}" for i in range(num_classes)]
    ious = []

    for c in range(num_classes):
        tp = ((all_preds == c) & (all_labels == c)).sum()
        fp = ((all_preds == c) & (all_labels != c)).sum()
        fn = ((all_preds != c) & (all_labels == c)).sum()

        iou = tp / max(tp + fp + fn, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)

        results[class_names[c]] = {
            "iou": round(float(iou), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
        }
        ious.append(float(iou))

    results["miou"] = round(np.mean(ious), 4)
    return results


def train_one_epoch(model, loader, criterion, optimizer, device, num_classes=4):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for batch in loader:
        # Move to GPU
        for k, v in batch.items():
            batch[k] = v.to(device)

        labels = batch["label"]

        optimizer.zero_grad()
        output = model(batch)

        loss = criterion(output.reshape(-1, output.shape[-1]), labels.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        all_preds.append(output.argmax(-1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate([p.flatten() for p in all_preds])
    all_labels = np.concatenate([l.flatten() for l in all_labels])
    metrics = compute_metrics(all_preds, all_labels, num_classes)

    return total_loss / len(loader), metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes=4):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    for batch in loader:
        for k, v in batch.items():
            batch[k] = v.to(device)

        labels = batch["label"]
        output = model(batch)
        loss = criterion(output.reshape(-1, output.shape[-1]), labels.reshape(-1))

        total_loss += loss.item()
        all_preds.append(output.argmax(-1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate([p.flatten() for p in all_preds])
    all_labels = np.concatenate([l.flatten() for l in all_labels])
    metrics = compute_metrics(all_preds, all_labels, num_classes)

    return total_loss / len(loader), metrics


def main():
    parser = argparse.ArgumentParser(description="Train 3D segmentation on pear tree point clouds")
    parser.add_argument("--data-dir", default="hops/demo_output/pointcept", help="Directory with .npy files")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-points", type=int, default=30000)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--model", default="pointnet", choices=["pointnet", "ptv3"])
    parser.add_argument("--save-dir", default="models/pointnet_3d")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = args.num_classes

    print("=" * 55)
    print(f"  3D Point Cloud Segmentation ({num_classes} Classes)")
    print("=" * 55)
    print(f"  Device: {device}")
    print(f"  Model:  {args.model.upper()}")

    npy_files = sorted(glob.glob(os.path.join(args.data_dir, "*.npy")))
    if len(npy_files) == 0:
        print(f"\n  ERROR: No .npy files found in {args.data_dir}")
        return

    random.seed(42)
    random.shuffle(npy_files)
    split = int(len(npy_files) * 0.8)
    train_files = npy_files[:split]
    val_files = npy_files[split:]

    print(f"  Train: {len(train_files)}, Val: {len(val_files)}")

    train_ds = PearTreeDataset(train_files, args.num_points, augment=args.augment, num_classes=num_classes)
    val_ds = PearTreeDataset(val_files, args.num_points, augment=False, num_classes=num_classes)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # 🚀 FIX IS HERE: Select the actual model based on the argument
    if args.model == "ptv3":
        print("  => Initializing Point Transformer V3...")
        model = PTv3Wrapper(in_channels=6, num_classes=num_classes).to(device)
    else:
        print("  => Initializing SimplePointNet...")
        model = SimplePointNet(in_channels=6, num_classes=num_classes).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # Compute class weights
    all_labels = []
    for f in train_files:
        d = np.load(f, allow_pickle=True).item()
        all_labels.append(d["segment"])

    all_labels = np.concatenate(all_labels)
    counts = np.bincount(all_labels.astype(int), minlength=num_classes)
    weights = 1.0 / (counts / counts.sum() + 1e-6)
    weights = weights / weights.sum() * num_classes

    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(weights).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    best_miou = 0
    history = []

    print(f"\n  {'Epoch':>5} {'Train Loss':>12} {'Train mIoU':>12} {'Val Loss':>10} {'Val mIoU':>10}")
    print(f"  {'-' * 55}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, num_classes)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device, num_classes)
        scheduler.step()

        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_miou": train_metrics["miou"],
            "val_loss": round(val_loss, 4),
            "val_miou": val_metrics["miou"],
        }
        history.append(entry)

        marker = ""
        if val_metrics["miou"] > best_miou:
            best_miou = val_metrics["miou"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "best_miou": best_miou,
            }, os.path.join(args.save_dir, "best_model.pth"))
            marker = " ***"

        if epoch % 5 == 0 or epoch == 1 or marker:
            print(f"  {epoch:>5} {train_loss:>12.4f} {train_metrics['miou']:>12.4f} {val_loss:>10.4f} {val_metrics['miou']:>10.4f}{marker}")

    # Final evaluation
    print(f"\n  {'=' * 55}")
    print(f"  FINAL EVALUATION (best model)")
    print(f"  {'=' * 55}")

    ckpt = torch.load(os.path.join(args.save_dir, "best_model.pth"), weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    val_loss, val_metrics = evaluate(model, val_loader, criterion, device, num_classes)

    class_names = ["background", "trunk", "branch", "pole"] if num_classes == 4 else [f"class_{i}" for i in range(num_classes)]

    print(f"\n  {'Class':<12} {'IoU':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print(f"  {'-' * 50}")
    for name in class_names:
        if name in val_metrics:
            m = val_metrics[name]
            print(f"  {name:<12} {m['iou']:>8.3f} {m['precision']:>10.3f} {m['recall']:>8.3f} {m['f1']:>8.3f}")
    print(f"  {'-' * 50}")
    print(f"  {'mIoU':<12} {val_metrics['miou']:>8.3f}")
    print(f"\n  Best model saved: {args.save_dir}/best_model.pth")

    with open(os.path.join(args.save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

if __name__ == "__main__":
    main()