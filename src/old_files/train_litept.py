# """
# train_litept.py
# ===============
# Train LitePT (Lighter Yet Stronger Point Transformer) on pear tree point clouds.
# Designed for high accuracy with minimal VRAM and C++ crash prevention.
# """
#
# import argparse
# import glob
# import json
# import os
# import sys
# import random
#
# import numpy as np
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# import torch.nn.functional as F
#
# # ====================================================================
# # 1. LOAD LITEPT FROM CLONED GITHUB REPOSITORY
# # ====================================================================
# # current_dir = os.path.dirname(os.path.abspath(__file__))
# # # Assumes you cloned LitePT into a folder named "LitePT" in the same directory
# # litept_dir = os.path.abspath(os.path.join(current_dir, ""))
# #
# # if litept_dir not in sys.path:
# #     sys.path.insert(0, litept_dir)
# #
# # try:
# #     # 🚀 The brilliant fix: Direct import from the folder structure!
# #     from LitePT.models.litept.litept import LitePT
# #     LITEPT_AVAILABLE = True
# # except Exception as e:
# #     LITEPT_AVAILABLE = False
# #     print(f"\nCRITICAL IMPORT ERROR: {e}\n")
# #     print(f"\n{'!'*60}")
# #     print(f" CRITICAL IMPORT ERROR: Could not load LitePT.")
# #     print(f" Make sure you ran: git clone https://github.com/prs-eth/LitePT.git")
# #     print(f" Error details: {e}")
# #     print(f"{'!'*60}\n")
# import os
# import sys
#
# current_dir = os.path.dirname(os.path.abspath(__file__))
#
# # 🛠️ FIX 1: Explicitly add "LitePT" to the path join
# litept_dir = os.path.abspath(os.path.join(current_dir, "LitePT"))
#
# # Insert the LitePT root directory at the front of the Python path
# if litept_dir not in sys.path:
#     sys.path.insert(0, litept_dir)
#
# try:
#     # 🛠️ FIX 2: Since 'LitePT' is now in sys.path, we drop the 'LitePT.' prefix.
#     # Python will now look inside the LitePT folder and find 'models', 'utils', etc.
#     from models.litept.litept import LitePT
#     LITEPT_AVAILABLE = True
# except Exception as e:
#     LITEPT_AVAILABLE = False
#     print(f"\nCRITICAL IMPORT ERROR: {e}\n")
#     print(f"\n{'!'*60}")
#     print(f" CRITICAL IMPORT ERROR: Could not load LitePT.")
#     print(f" Make sure you ran: git clone https://github.com/prs-eth/LitePT.git")
#     print(f" Error details: {e}")
#     print(f"{'!'*60}\n")
#
# # ====================================================================
# # 2. ROBUST DATASET (NaN-Proof & Center-Aligned)
# # ====================================================================
# class PearTreeDataset(Dataset):
#     def __init__(self, npy_files, num_points=16000, augment=False, num_classes=4):
#         self.files = npy_files
#         self.num_points = num_points
#         self.augment = augment
#         self.num_classes = num_classes
#
#     def __len__(self):
#         return len(self.files)
#
#     def __getitem__(self, idx):
#         data = np.load(self.files[idx], allow_pickle=True).item()
#
#         coords = data["coord"].astype(np.float32)
#         labels = data["segment"].astype(np.int64)
#
#         if "normal" in data:
#             normals = data["normal"].astype(np.float32)
#         else:
#             normals = np.zeros_like(coords)
#
#         # 🛡️ SHIELD: Purge any NaNs or Infinities from raw scanner data
#         coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
#         normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
#
#         # Subsample or pad to exact point count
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
#             angle = random.uniform(0, 2 * np.pi)
#             cos_a, sin_a = np.cos(angle), np.sin(angle)
#             rot = np.array([[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]])
#             coords = coords @ rot.T
#             normals = normals @ rot.T
#
#             scale = random.uniform(0.9, 1.1)
#             coords = coords * scale
#
#             jitter = np.random.normal(0, 0.002, coords.shape).astype(np.float32)
#             coords = coords + jitter
#
#             if random.random() > 0.5:
#                 coords[:, 0] = -coords[:, 0]
#                 normals[:, 0] = -normals[:, 0]
#         # new update
#         original_z = np.copy(coords[:, 2]).reshape(-1, 1) # ذخیره ارتفاع واقعی از زمین
#         coords = coords - coords.mean(axis=0)
#
#         # features = np.concatenate([coords, normals], axis=1)
#         #now features have 7 channels
#         features = np.concatenate([coords, normals, original_z], axis=1)
#
#         return {
#             "coord": torch.from_numpy(coords).float(),
#             "feat": torch.from_numpy(features).float(),
#             "label": torch.from_numpy(labels).long(),
#         }
#
#
# class LitePTWrapper(nn.Module):
#     def __init__(self, in_channels=7, num_classes=4): #in_channels was 6
#         super().__init__()
#         if not LITEPT_AVAILABLE:
#             raise RuntimeError("LitePT is not imported. Cannot build model.")
#
#         # 🚀 THE ULTIMATE MATH FIX:
#         # 1. channels % heads == 0 (Prevents AssertionError)
#         # 2. (channels / heads) % 6 == 0 (Prevents CUDA RuntimeError for RoPE)
#         # Here, channels/heads = 18 for all layers (and 18 is a multiple of 6!)
#
#         self.backbone = LitePT(
#             in_channels=in_channels,
#             enc_depths=(2, 2, 2, 6, 2),
#             enc_channels=(36, 72, 144, 288, 576),  # Multiples of 18
#             enc_num_head=(2, 4, 8, 16, 32),        # Explicit heads
#             dec_depths=(2, 2, 2, 2),
#             dec_channels=(72, 72, 144, 288),       # Multiples of 18
#             dec_num_head=(4, 4, 8, 16)             # Explicit heads
#         )
#
#         # The Classifier: Projects decoder output (72 dims) to num_classes
#         # self.classifier = nn.Linear(72, num_classes) # Match the final decoder channel
#         #new update
#         self.classifier = nn.Sequential(
#             nn.Linear(72, 72),
#             nn.BatchNorm1d(72),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.3),
#             nn.Linear(72, num_classes),
#         )
#
#     def forward(self, batch):
#         x_feat = batch["feat"]
#         x_coord = batch["coord"]
#         B, N, C = x_feat.shape
#         device = x_feat.device
#
#         # Prevent downsampling to 0 points (which causes C++ Segfaults)
#         if N < 1024:
#             raise ValueError(f"ERROR: {N} points is too small! Please use at least --num-points 4096.")
#
#         # Flatten and make memory strictly contiguous for C++ backend
#         flat_coord = x_coord.view(B * N, 3).contiguous()
#         flat_feat = x_feat.view(B * N, C).contiguous()
#
#         # CLAMP: Restrict to 40m box to prevent Z-order index overflow
#         # CLAMP: Restrict to 40m box
#         flat_coord = torch.clamp(flat_coord, min=-20.0, max=20.0)
#         flat_coord = flat_coord - flat_coord.min(dim=0, keepdim=True)[0]
#
#         #  THE FIX: PointROPE explicitly demands 64-bit Long integers!
#         grid_coord = torch.floor(flat_coord / 0.02).to(torch.int32).contiguous()
#
#
#
#         # OFFSETS: The C++ KNN kernel strictly demands 32-bit Int!
#         offset = (torch.arange(1, B + 1, device=device) * N).to(torch.int32).contiguous()
#
#         # BATCH INDEX: Safe to keep as 64-bit Long
#         batch_idx = torch.arange(B, device=device).view(-1, 1).repeat(1, N).view(-1).to(torch.int64).contiguous()
#
#         input_dict = {
#             "coord": flat_coord,
#             "grid_coord": grid_coord,
#             "feat": flat_feat,
#             "offset": offset,
#             "batch": batch_idx
#         }
#
#         # Forward pass through LitePT backbone
#         out_dict = self.backbone(input_dict)
#         features = out_dict["feat"]
#
#         # Classification
#         logits = self.classifier(features)
#
#         # Reshape back to standard (Batch, NumPoints, NumClasses)
#         return logits.view(B, N, -1)
# ###########function loss###############
#
# class FocalDiceLoss(nn.Module):
#     def __init__(self, num_classes=4, alpha=None, gamma=2.0, focal_weight=1.0, dice_weight=1.0, smooth=1e-5):
#         """
#         Compound Loss: Focal Loss + Dice Loss
#         Designed specifically to tackle severe class imbalance in point cloud segmentation.
#         """
#         super().__init__()
#         self.num_classes = num_classes
#         self.gamma = gamma
#         self.focal_weight = focal_weight
#         self.dice_weight = dice_weight
#         self.smooth = smooth
#
#         # Alpha corresponds to the class weights you already compute
#         if alpha is not None:
#             self.alpha = torch.tensor(alpha, dtype=torch.float32)
#         else:
#             self.alpha = None
#
#     def forward(self, logits, targets):
#         """
#         logits: (N, C) raw, unnormalized scores from the model
#         targets: (N,) integer class labels
#         """
#         # Ensure correct dimensions
#         if logits.dim() > 2:
#             logits = logits.view(-1, self.num_classes)
#         if targets.dim() > 1:
#             targets = targets.view(-1)
#
#         # Get probabilities using Softmax
#         probs = F.softmax(logits, dim=-1)
#
#         # ==========================================
#         # 1. FOCAL LOSS
#         # ==========================================
#         log_probs = F.log_softmax(logits, dim=-1)
#
#         # Gather the probabilities for the actual ground truth classes
#         target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
#         target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
#
#         # Calculate focal weight: (1 - p_t)^gamma
#         focal_weights = (1.0 - target_probs) ** self.gamma
#
#         # Apply class weights (alpha) if provided
#         if self.alpha is not None:
#             self.alpha = self.alpha.to(logits.device)
#             alpha_weights = self.alpha.gather(0, targets)
#             focal_loss = -alpha_weights * focal_weights * target_log_probs
#         else:
#             focal_loss = -focal_weights * target_log_probs
#
#         focal_loss = focal_loss.mean()
#
#         # ==========================================
#         # 2. MULTI-CLASS DICE LOSS
#         # ==========================================
#         # Convert integer targets to One-Hot Encoding
#         targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
#
#         # Calculate intersection and union per class over the batch
#         intersection = torch.sum(probs * targets_one_hot, dim=0)
#         union = torch.sum(probs, dim=0) + torch.sum(targets_one_hot, dim=0)
#
#         # Calculate Dice score per class
#         dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
#
#         # Dice Loss is 1 - mean(dice_score)
#         dice_loss = 1.0 - dice_score.mean()
#
#         # ==========================================
#         # 3. COMBINE LOSSES
#         # ==========================================
#         total_loss = (self.focal_weight * focal_loss) + (self.dice_weight * dice_loss)
#
#         return total_loss
#
# # ====================================================================
# # 4. METRICS & TRAINING LOOP
# # ====================================================================
# def compute_metrics(all_preds, all_labels, num_classes=4):
#     results = {}
#     class_names = ["background", "trunk", "branch", "pole"] if num_classes == 4 else [f"class_{i}" for i in range(num_classes)]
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
# def train_one_epoch(model, loader, criterion, optimizer, device, num_classes=4):
#     model.train()
#     total_loss = 0
#     all_preds, all_labels = [], []
#
#     for batch in loader:
#         for k, v in batch.items():
#             batch[k] = v.to(device)
#
#         labels = batch["label"]
#         optimizer.zero_grad()
#         output = model(batch)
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
#     metrics = compute_metrics(all_preds, all_labels, num_classes)
#
#     return total_loss / len(loader), metrics
#
# @torch.no_grad()
# def evaluate(model, loader, criterion, device, num_classes=4):
#     model.eval()
#     total_loss = 0
#     all_preds, all_labels = [], []
#
#     for batch in loader:
#         for k, v in batch.items():
#             batch[k] = v.to(device)
#
#         labels = batch["label"]
#         output = model(batch)
#         loss = criterion(output.reshape(-1, output.shape[-1]), labels.reshape(-1))
#
#         total_loss += loss.item()
#         all_preds.append(output.argmax(-1).cpu().numpy())
#         all_labels.append(labels.cpu().numpy())
#
#     all_preds = np.concatenate([p.flatten() for p in all_preds])
#     all_labels = np.concatenate([l.flatten() for l in all_labels])
#     metrics = compute_metrics(all_preds, all_labels, num_classes)
#
#     return total_loss / len(loader), metrics
#
#
# # ====================================================================
# # 5. MAIN EXECUTION
# # ====================================================================
# def main():
#     parser = argparse.ArgumentParser(description="Train LitePT on pear tree point clouds")
#     parser.add_argument("--data-dir", default="hops/demo_output/pointcept", help="Directory with .npy files")
#     parser.add_argument("--epochs", type=int, default=100)
#     parser.add_argument("--lr", type=float, default=0.001)
#     parser.add_argument("--batch-size", type=int, default=2)
#     parser.add_argument("--num-points", type=int, default=16000)
#     parser.add_argument("--num-classes", type=int, default=4)
#     parser.add_argument("--augment", action="store_true")
#     parser.add_argument("--save-dir", default="models/litept_3d")
#     args = parser.parse_args()
#
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     # device = torch.device("cpu")
#     num_classes = args.num_classes
#
#     print("=" * 60)
#     print(f"  3D Point Cloud Segmentation with LitePT ({num_classes} Classes)")
#     print("=" * 60)
#     print(f"  Device:      {device}")
#     print(f"  Points/Tree: {args.num_points}")
#     print(f"  Batch Size:  {args.batch_size}")
#
#     npy_files = sorted(glob.glob(os.path.join(args.data_dir, "*.npy")))
#     if len(npy_files) == 0:
#         print(f"\n  ERROR: No .npy files found in {args.data_dir}")
#         return
#
#     random.seed(42)
#     random.shuffle(npy_files)
#     split = int(len(npy_files) * 0.8)
#     train_files = npy_files[:split]
#     val_files = npy_files[split:]
#
#     print(f"  Train files: {len(train_files)} | Val files: {len(val_files)}")
#
#     train_ds = PearTreeDataset(train_files, args.num_points, augment=args.augment, num_classes=num_classes)
#     val_ds = PearTreeDataset(val_files, args.num_points, augment=False, num_classes=num_classes)
#
#     train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
#     val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
#
#     print("  => Initializing LitePT Model...")
#     model = LitePTWrapper(in_channels=7, num_classes=num_classes).to(device) # in_channels was 6
#
#     n_params = sum(p.numel() for p in model.parameters())
#     print(f"  Parameters:  {n_params:,}")
#
#     print("  => Computing class weights to handle imbalance...")
#     all_labels = []
#     for f in train_files:
#         d = np.load(f, allow_pickle=True).item()
#         all_labels.append(d["segment"])
#
#     all_labels = np.concatenate(all_labels)
#     counts = np.bincount(all_labels.astype(int), minlength=num_classes)
#     weights = 1.0 / (counts / counts.sum() + 1e-6)
#     weights = weights / weights.sum() * num_classes
#
#     #use cross as function
#     # criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(weights).to(device))
#     #use new function loss
#     # Pass the computed weights as the 'alpha' parameter for Focal Loss
#     criterion = FocalDiceLoss(
#         num_classes=num_classes,
#         alpha=weights,          # Your calculated class weights
#         gamma=2.0,              # The focusing parameter (2.0 is standard)
#         focal_weight=1.0,       # Weight of Focal loss in the total calculation
#         dice_weight=1.0         # Weight of Dice loss in the total calculation
#     ).to(device)
#     optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
#
#     os.makedirs(args.save_dir, exist_ok=True)
#     best_miou = 0
#     history = []
#
#     print(f"\n  {'Epoch':>5} {'Train Loss':>12} {'Train mIoU':>12} {'Val Loss':>10} {'Val mIoU':>10}")
#     print(f"  {'-' * 60}")
#
#     for epoch in range(1, args.epochs + 1):
#         train_loss, train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, num_classes)
#         val_loss, val_metrics = evaluate(model, val_loader, criterion, device, num_classes)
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
#     print(f"\n  {'=' * 60}")
#     print(f"  FINAL EVALUATION (Best Model)")
#     print(f"  {'=' * 60}")
#
#     ckpt = torch.load(os.path.join(args.save_dir, "best_model.pth"), weights_only=False)
#     model.load_state_dict(ckpt["model_state_dict"])
#     val_loss, val_metrics = evaluate(model, val_loader, criterion, device, num_classes)
#
#     class_names = ["background", "trunk", "branch", "pole"] if num_classes == 4 else [f"class_{i}" for i in range(num_classes)]
#
#     print(f"\n  {'Class':<12} {'IoU':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
#     print(f"  {'-' * 55}")
#     for name in class_names:
#         if name in val_metrics:
#             m = val_metrics[name]
#             print(f"  {name:<12} {m['iou']:>8.3f} {m['precision']:>10.3f} {m['recall']:>8.3f} {m['f1']:>8.3f}")
#     print(f"  {'-' * 55}")
#     print(f"  {'mIoU':<12} {val_metrics['miou']:>8.3f}")
#     print(f"\n  Best model saved: {args.save_dir}/best_model.pth")
#
#     with open(os.path.join(args.save_dir, "training_history.json"), "w") as f:
#         json.dump(history, f, indent=2)
#
# if __name__ == "__main__":
#     main()

# new version of train
"""
train_litept.py — Peren 4.0
============================
Train LitePT on apple/pear tree point clouds.
4-class segmentation: Background | Trunk | Branch_v2 | Pole

Channel layout (14 channels):
  0-2   X_c  Y_c  Z_c     centred XYZ
  3-5   Nx   Ny   Nz      surface normals
  6     z_norm            0-1 relative height (ground=0, top=1)
  7-10  lin  plan sph  d  geometric descriptors (PCA-based)
  11-13 R    G    B       colour (0-1), zeros if not present
"""
import argparse
import glob
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import sys

###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("train_litept")  # → logs to logs/skeletonize.log
log.info("Starting train_litept...")
#################

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config_loader import print_config , load_config
current_dir = os.path.dirname(os.path.abspath(__file__))
litept_dir  = os.path.abspath(os.path.join(current_dir, "LitePT"))
if litept_dir not in sys.path:
    sys.path.insert(0, litept_dir)

try:
    from models.litept.litept import LitePT
    LITEPT_AVAILABLE = True
except Exception as e:
    LITEPT_AVAILABLE = False
    print(f"\n{'!'*62}\n  CRITICAL: Could not load LitePT — {e}")
    print(f"  Run: git clone https://github.com/prs-eth/LitePT.git\n{'!'*62}\n")

IN_CHANNELS = 14
CLASS_NAMES = ["background", "trunk", "branch", "support wooden pole","wire"] # check this later for correct class_name

# DATASET
class PearTreeDataset(Dataset):
    def __init__(self, npy_files, num_points=16_000,
                 augment=False, num_classes=4, geo_radius=0.05):
        self.files       = npy_files
        self.num_points  = num_points
        self.augment     = augment
        self.num_classes = num_classes
        self.geo_radius  = geo_radius

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data    = np.load(self.files[idx], allow_pickle=True).item()
        coords  = data["coord"].astype(np.float32)
        labels  = data["segment"].astype(np.int64)
        normals = data["normal"].astype(np.float32) \
            if "normal" in data else np.zeros_like(coords)
        has_color = "color" in data
        colors    = data["color"].astype(np.float32) \
            if has_color else np.zeros((len(coords), 3), dtype=np.float32)

        coords  = np.nan_to_num(coords,  nan=0., posinf=0., neginf=0.)
        normals = np.nan_to_num(normals, nan=0., posinf=0., neginf=0.)
        colors  = np.clip(colors, 0., 1.)

        #Capture TRUE height before ANY transform
        original_z = coords[:, 2].copy().reshape(-1, 1)

        #Geometric features on full cloud before subsampling
        # geo = compute_geometric_features(coords, radius=self.geo_radius)
        geo = data["geo"].astype(np.float32)

        # Subsample / pad
        n = len(coords)
        idx_s = (np.random.choice(n, self.num_points, replace=n < self.num_points))
        coords, normals = coords[idx_s], normals[idx_s]
        labels, original_z = labels[idx_s], original_z[idx_s]
        geo, colors = geo[idx_s], colors[idx_s]

        #Augmentation — yaw-only rotation
        if self.augment:
            ang  = random.uniform(0, 2 * np.pi)
            ca, sa = np.cos(ang), np.sin(ang)
            rot  = np.array([[ca, -sa, 0.], [sa, ca, 0.], [0., 0., 1.]],
                            dtype=np.float32)
            coords  = coords  @ rot.T
            normals = normals @ rot.T
            # geo features are eigenvalue-based → rotation-invariant ✓

            coords = coords * random.uniform(0.9, 1.1)
            coords = coords + np.random.normal(0, 0.002,
                                               coords.shape).astype(np.float32)
            if random.random() > 0.5:
                coords[:, 0]  = -coords[:, 0]
                normals[:, 0] = -normals[:, 0]

            if has_color:
                colors = np.clip(
                    colors + np.random.normal(0, 0.02, colors.shape), 0., 1.
                ).astype(np.float32)

        coords_c = coords - coords.mean(axis=0)

        #0-1 height from ground
        z_min  = original_z.min()
        z_norm = (original_z - z_min) / (original_z.max() - z_min + 1e-8)

        # Build 14-channel feature vector
        feat = np.concatenate([coords_c, normals, z_norm, geo, colors], axis=1)

        return {
            "coord": torch.from_numpy(coords_c).float(),
            "feat":  torch.from_numpy(feat).float(),
            "label": torch.from_numpy(labels).long(),
        }

# MODEL
class LitePTWrapper(nn.Module):
    def __init__(self, in_channels=IN_CHANNELS, num_classes=4):
        super().__init__()
        if not LITEPT_AVAILABLE:
            raise RuntimeError("LitePT not imported.")

        self.backbone = LitePT(
            in_channels   = in_channels,
            enc_depths    = (2, 2, 2, 6, 2),
            enc_channels  = (36, 72, 144, 288, 576),
            enc_num_head  = ( 2,  4,   8,  16,  32),
            dec_depths    = (2, 2, 2, 2),
            dec_channels  = (72, 72, 144, 288),
            dec_num_head  = ( 4,  4,   8,  16),
        )

        #Wider MLP head
        self.classifier = nn.Sequential(
            nn.Linear(72, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, batch):
        coord = batch["coord"]
        feat  = batch["feat"]
        B, N, C = feat.shape
        dev = feat.device

        if N < 1024:
            raise ValueError(f"Too few points ({N}).")

        fc = coord.reshape(B * N, 3).contiguous()
        ff = feat.reshape(B * N, C).contiguous()

        #The "Exploding Grid" Segfault ( limit points far away more than 15 meters for prvent make huge matrix
        fc = torch.clamp(fc, min=-15.0, max=15.0)

        grid_list = []
        fc_list = []

        for b in range(B):
            s, e = b * N, (b + 1) * N
            bc = fc[s:e]

            # shift to zero
            bc_positive = bc - bc.min(dim=0).values
            fc_list.append(bc_positive)

            gc = torch.floor(bc_positive / 0.02)
            grid_list.append(gc)

        fc = torch.cat(fc_list, dim=0).contiguous()
        gc = torch.cat(grid_list, dim=0).to(dtype=torch.int32, device=dev).contiguous()

        off = (torch.arange(1, B + 1, device=dev) * N).to(torch.int32).contiguous()

        # bi = torch.arange(B, device=dev).view(-1, 1).repeat(1, N).view(-1).to(torch.int32).contiguous()
        # بازگشت به int64 - هسته LitePT به ایندکس‌های 64 بیتی نیاز دارد
        bi = torch.arange(B, device=dev).view(-1, 1).repeat(1, N).view(-1).to(torch.int64).contiguous()

        out  = self.backbone({
            "coord": fc,
            "grid_coord": gc,
            "feat": ff,
            "offset": off,
            "batch": bi,
            "grid_size": 0.02
        })

        features = out["feat"] if isinstance(out, dict) else out
        return self.classifier(features).reshape(B, N, -1)


# LOSS
class FocalDiceLoss(nn.Module):
    def __init__(self, num_classes=4, alpha=None, gamma=2.0,
                 focal_w=1.0, dice_w=1.5, smooth=1e-5):
        super().__init__()
        self.C       = num_classes
        self.gamma   = gamma
        self.focal_w = focal_w
        self.dice_w  = dice_w
        self.smooth  = smooth
        self.alpha   = torch.tensor(alpha, dtype=torch.float32) \
            if alpha is not None else None

    def forward(self, logits, targets):
        logits  = logits.view(-1, self.C)
        targets = targets.view(-1)
        probs   = F.softmax(logits, dim=-1)
        lp      = F.log_softmax(logits, dim=-1)

        tp  = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        tlp = lp.gather(1, targets.unsqueeze(1)).squeeze(1)
        fw  = (1 - tp) ** self.gamma

        if self.alpha is not None:
            self.alpha = self.alpha.to(logits.device)
            focal = -(self.alpha.gather(0, targets) * fw * tlp).mean()
        else:
            focal = -(fw * tlp).mean()

        oh    = F.one_hot(targets, self.C).float()
        inter = (probs * oh).sum(0)
        union = probs.sum(0) + oh.sum(0)
        dice  = 1 - ((2 * inter + self.smooth) / (union + self.smooth)).mean()

        return self.focal_w * focal + self.dice_w * dice



# METRICS
def compute_metrics(preds, labels, num_classes=4):
    names   = CLASS_NAMES if num_classes == 4 else [f"c{i}" for i in range(num_classes)]
    results = {}
    ious    = []
    for c in range(num_classes):
        tp  = ((preds == c) & (labels == c)).sum()
        fp  = ((preds == c) & (labels != c)).sum()
        fn  = ((preds != c) & (labels == c)).sum()
        iou = tp / max(tp + fp + fn, 1)
        pre = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1  = 2 * pre * rec / max(pre + rec, 1e-8)
        results[names[c]] = {"iou": round(float(iou), 4), "precision": round(float(pre), 4),
                             "recall": round(float(rec), 4), "f1": round(float(f1), 4)}
        ious.append(float(iou))
    results["miou"] = round(float(np.mean(ious)), 4)
    return results


# TRAIN / EVAL
def run_epoch(model, loader, criterion, optimizer, device, num_classes, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_p, all_l = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            lbl   = batch["label"]
            out   = model(batch)
            loss  = criterion(out.reshape(-1, num_classes), lbl.reshape(-1))

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            all_p.append(out.argmax(-1).detach().cpu().numpy())
            all_l.append(lbl.cpu().numpy())

    p = np.concatenate([x.flatten() for x in all_p])
    l = np.concatenate([x.flatten() for x in all_l])
    return total_loss / len(loader), compute_metrics(p, l, num_classes)


# TRUNK-AWARE OVERSAMPLING
def oversample_by_trunk(files, trunk_label=1, target=0.15, cap=5):
    enriched, added = list(files), 0
    for f in files:
        seg   = np.load(f, allow_pickle=True).item()["segment"].astype(int)
        ratio = (seg == trunk_label).sum() / max(len(seg), 1)
        if ratio > 0.02:
            reps = min(cap, max(1, int(target / (ratio + 1e-8))))
            enriched.extend([f] * (reps - 1))
            added += reps - 1
    print(f"  Trunk oversampling: {len(files)} → {len(enriched)} (+{added})")
    return enriched


# MAIN
def main():
    ap = argparse.ArgumentParser(description="LitePT Training — Peren 4.0")
    ap.add_argument("--data-dir",    default="hops/demo_output/pointcept")
    ap.add_argument("--epochs",      type=int,   default=150)
    ap.add_argument("--lr",          type=float, default=5e-4)
    ap.add_argument("--batch-size",  type=int,   default=2)
    ap.add_argument("--num-points",  type=int,   default=16_000)
    ap.add_argument("--num-classes", type=int,   default=4)
    ap.add_argument("--geo-radius",  type=float, default=0.05,
                    help="Neighbourhood radius (m) for geometric descriptors")
    ap.add_argument("--augment",     action="store_true")
    ap.add_argument("--save-dir",    default="models/litept_v4")
    ap.add_argument("--config",  default="config/pipeline_config.yaml")
    ap.add_argument("--dataset", default="hops",choices=["hops", "zed", "ids"])
    args = ap.parse_args()
    # بارگذاری config
    cfg = load_config(args.config, dataset=args.dataset)

    # command line override داریم؟ → اولویت با command line
    # این یعنی --num-points از command line همچنان کار می‌کند
    if args.num_points == 16_000:       # هنوز default است
        args.num_points = cfg.num_points  # از config بگیر
    if args.epochs == 150:
        args.epochs = cfg.epochs
    if args.lr == 5e-4:
        args.lr = cfg.lr
    if args.batch_size == 2:
        args.batch_size = cfg.batch_size
    if not args.data_dir or args.data_dir == "hops/demo_output/pointcept":
        args.data_dir = cfg.data_dir
    if not args.save_dir or args.save_dir == "models/litept_v4":
        args.save_dir = cfg.checkpoint_dir

    print_config(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nc     = args.num_classes

    print("=" * 64)
    print("  LitePT Point Cloud Segmentation — Peren 4.0")
    print("=" * 64)
    print(f"  Device       : {device}")
    print(f"  In-channels  : {IN_CHANNELS}")
    print(f"  Num-points   : {args.num_points:,}")
    print(f"  Epochs       : {args.epochs}  |  LR: {args.lr}  |  BS: {args.batch_size}")
    print(f"  Augmentation : {args.augment}  |  Geo-radius: {args.geo_radius} m")

    # Data
    all_files = sorted(glob.glob(os.path.join(args.data_dir, "*.npy")))
    if not all_files:
        print(f"\n  ERROR: No .npy files in '{args.data_dir}'"); return

    random.seed(42); random.shuffle(all_files)
    sp  = int(len(all_files) * 0.8)
    tr_files = all_files[:sp]
    vl_files = all_files[sp:]
    print(f"\n  Train / Val  : {len(tr_files)} / {len(vl_files)} files")

    tr_files = oversample_by_trunk(tr_files)

    tr_ds = PearTreeDataset(tr_files, args.num_points, augment=args.augment,
                            num_classes=nc, geo_radius=args.geo_radius)
    vl_ds = PearTreeDataset(vl_files, args.num_points, augment=False,
                            num_classes=nc, geo_radius=args.geo_radius)
    tr_ld = DataLoader(tr_ds, args.batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    vl_ld = DataLoader(vl_ds, args.batch_size, shuffle=False, num_workers=0)

    # Model
    print("\n  Building model...")
    model    = LitePTWrapper(IN_CHANNELS, nc).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters   : {n_params:,}")

    # Class weights  [FIX 5]
    print("  Computing class weights...")
    all_lbl = np.concatenate([
        np.load(f, allow_pickle=True).item()["segment"] for f in all_files
    ])
    counts = np.bincount(all_lbl.astype(int), minlength=nc).astype(float)
    print(f"  Counts       : {counts.astype(int)}")
    print(f"  Ratios       : {np.round(counts / counts.sum(), 4)}")

    auto_w   = 1.0 / (np.sqrt(counts / counts.sum()) + 1e-6)
    auto_w   = (auto_w / auto_w.sum() * nc).astype(np.float32)
    manual_w = np.array([0.5, 15.0, 0.3, 10.0], dtype=np.float32)
    weights  = 0.6 * manual_w + 0.4 * auto_w
    weights  = (weights / weights.sum() * nc).astype(np.float32)
    print(f"  Weights      : {np.round(weights, 3)}")

    criterion = FocalDiceLoss(nc, alpha=weights.tolist(),
                              gamma=2.0, focal_w=1.0, dice_w=1.5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # [FIX 10] Warmup + CosineAnnealing
    warmup = 5
    def lr_lam(ep):
        if ep < warmup: return (ep + 1) / warmup
        p = (ep - warmup) / max(args.epochs - warmup, 1)
        return 0.5 * (1 + np.cos(np.pi * p))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lam)

    os.makedirs(args.save_dir, exist_ok=True)
    best_miou, best_trunk = 0.0, 0.0
    history = []

    print(f"\n  {'Ep':>4}  {'TrLoss':>8}  {'TrmIoU':>8}  "
          f"{'VlLoss':>8}  {'VlmIoU':>8}  {'Trunk':>7}  {'Pole':>7}")
    print(f"  {'-' * 60}")

    for ep in range(1, args.epochs + 1):
        tl, tm = run_epoch(model, tr_ld, criterion, optimizer, device, nc, train=True)
        vl, vm = run_epoch(model, vl_ld, criterion, None,      device, nc, train=False)
        scheduler.step()

        ti = vm.get("trunk", {}).get("iou", 0.0)
        pi = vm.get("pole",  {}).get("iou", 0.0)

        history.append({"epoch": ep, "train_loss": round(tl, 4), "train_miou": tm["miou"],
                        "val_loss": round(vl, 4), "val_miou": vm["miou"],
                        "trunk_iou": ti, "pole_iou": pi})

        # [FIX 11] Save on mIoU improvement OR trunk gain
        saved = ""
        if vm["miou"] > best_miou or ti > best_trunk + 0.02:
            best_miou  = max(best_miou, vm["miou"])
            best_trunk = max(best_trunk, ti)
            torch.save({
                "epoch": ep, "model_state_dict": model.state_dict(),
                "val_metrics": vm, "best_miou": best_miou, "best_trunk_iou": best_trunk,
                "num_points": args.num_points, "in_channels": IN_CHANNELS,
                "num_classes": nc,
            }, os.path.join(args.save_dir, "best_model.pth"))
            saved = "  *** saved"

        if ep % 5 == 0 or ep == 1 or saved:
            print(f"  {ep:>4}  {tl:>8.4f}  {tm['miou']:>8.4f}  "
                  f"{vl:>8.4f}  {vm['miou']:>8.4f}  {ti:>7.4f}  {pi:>7.4f}{saved}")

    # Final report
    print(f"\n{'=' * 64}\n  FINAL EVALUATION\n{'=' * 64}")
    ckpt = torch.load(os.path.join(args.save_dir, "best_model.pth"), weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    _, vm = run_epoch(model, vl_ld, criterion, None, device, nc, train=False)

    names = CLASS_NAMES if nc == 4 else [f"class_{i}" for i in range(nc)]
    print(f"\n  {'Class':<14} {'IoU':>6} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print(f"  {'-' * 47}")
    for n in names:
        m = vm.get(n, {})
        print(f"  {n:<14} {m.get('iou',0):>6.3f} {m.get('precision',0):>7.3f} "
              f"{m.get('recall',0):>7.3f} {m.get('f1',0):>7.3f}")
    print(f"  {'-' * 47}")
    print(f"  {'mIoU':<14} {vm['miou']:>6.3f}")
    print(f"\n  Best mIoU    : {best_miou:.4f}")
    print(f"  Best trunk   : {best_trunk:.4f}")
    print(f"  Saved        : {args.save_dir}/best_model.pth")

    with open(os.path.join(args.save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
    # model.summary()