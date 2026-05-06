# """
# inference_litept.py
# ===================
# Run trained LitePT model on full-resolution point clouds.
# Features:
#   - Block-based inference (processes 1M+ points safely in chunks)
#   - Pure Numpy PLY writer (100% safe from VM Segmentation Faults)
#   - 7-Channel input (X, Y, Z_centered, Nx, Ny, Nz, Z_absolute) for trunk detection.
#
# Outputs per sample:
#   1. *_pred.ply        — Full point cloud colored by predicted class
#   2. *_tree_only.ply   — Background removed, keeping only the tree and poles
#   3. *_gt.ply          — Ground truth (if available)
# """
#
# import argparse
# import glob
# import json
# import os
# import sys
# import time
# import math
#
# import numpy as np
# import torch
# import torch.nn as nn
#
# # ── Import LitePT ──
# current_dir = os.path.dirname(os.path.abspath(__file__))
# litept_dir = os.path.abspath(os.path.join(current_dir, "LitePT"))
# if not os.path.isdir(litept_dir):
#     litept_dir = current_dir
# if litept_dir not in sys.path:
#     sys.path.insert(0, litept_dir)
#
# try:
#     from models.litept.litept import LitePT
# except ImportError as e:
#     sys.exit(f"ERROR: Cannot import LitePT: {e}\nDid you clone the repo?")
#
# # ═══════════════════════════════════════════════════════════════
# #  CONSTANTS & COLORS
# # ═══════════════════════════════════════════════════════════════
#
# CLASS_INFO = {
#     0: {"name": "background",  "rgb": (90, 90, 90)},    # Gray
#     1: {"name": "trunk",       "rgb": (217, 38, 38)},   # Red
#     2: {"name": "branch",      "rgb": (38, 204, 38)},   # Green
#     3: {"name": "pole",        "rgb": (204, 153, 51)},  # Yellow/Mustard
# }
#
# # ═══════════════════════════════════════════════════════════════
# #  MODEL LOADING
# # ═══════════════════════════════════════════════════════════════
#
# class LitePTInference(nn.Module):
#     """LitePT wrapper for inference — MUST match training wrapper."""
#
#     def __init__(self, num_classes=4, checkpoint_path=None):
#         super().__init__()
#
#         # NOTE: in_channels is 7 because we feed [X, Y, Z_centered, Nx, Ny, Nz, Z_absolute]
#         self.backbone = LitePT(
#             in_channels=7,
#             enc_depths=(2, 2, 2, 6, 2),
#             enc_channels=(36, 72, 144, 288, 576),
#             enc_num_head=(2, 4, 8, 16, 32),
#             dec_depths=(2, 2, 2, 2),
#             dec_channels=(72, 72, 144, 288),
#             dec_num_head=(4, 4, 8, 16)
#         )
#
#         # self.classifier = nn.Linear(72, num_classes)
#         self.classifier = nn.Sequential(
#             nn.Linear(72, 72),
#             nn.BatchNorm1d(72),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.0),
#             nn.Linear(72, num_classes),
#         )
#
#         # Load checkpoint weights
#         if checkpoint_path:
#             ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
#             self.load_state_dict(ckpt["model_state_dict"])
#             epoch = ckpt.get("epoch", "?")
#             miou = ckpt.get("best_miou", "?")
#             print(f"  Loaded Model: {checkpoint_path}")
#             print(f"  Training Epoch: {epoch} | Best Val mIoU: {miou}")
#
#     @torch.no_grad()
#     def predict(self, coord, feat, device="cuda"):
#         """Runs a single chunk through the model."""
#         self.eval()
#         N = len(coord)
#
#         coord_t = torch.from_numpy(coord).float().to(device).contiguous()
#         feat_t = torch.from_numpy(feat).float().to(device).contiguous()
#
#         # Grid coord for PointROPE (Must be positive int32)
#         grid_coord = torch.floor((coord_t - coord_t.min(dim=0).values) / 0.02)
#         grid_coord = grid_coord.to(dtype=torch.int32, device=device).contiguous()
#
#         offset = torch.tensor([N], dtype=torch.int32, device=device)
#
#         input_dict = {
#             "coord": coord_t,
#             "grid_coord": grid_coord,
#             "feat": feat_t,
#             "offset": offset,
#             "batch": torch.zeros(N, dtype=torch.int64, device=device)
#         }
#
#         out = self.backbone(input_dict)
#         features = out["feat"] if isinstance(out, dict) else out
#         logits = self.classifier(features)
#
#         probs = torch.softmax(logits, dim=-1).cpu().numpy()
#         labels = logits.argmax(dim=-1).cpu().numpy()
#
#         return labels, probs
#
# # ═══════════════════════════════════════════════════════════════
# #  SAFE CRASH-PROOF EXPORT (NUMPY ONLY)
# # ═══════════════════════════════════════════════════════════════
#
# def save_colored_ply(coord, labels, output_path, normals=None):
#     """
#     Writes a PLY file safely using pure Numpy text saving.
#     Guaranteed to prevent Open3D VM crashes.
#     """
#     # 1. Map labels to RGB colors
#     colors = np.zeros((len(labels), 3), dtype=np.uint8)
#     for cls_id, info in CLASS_INFO.items():
#         colors[labels == cls_id] = np.array(info["rgb"])
#
#     # 2. Write PLY Header
#     has_normals = (normals is not None and len(normals) == len(coord))
#     with open(output_path, 'w') as f:
#         f.write("ply\nformat ascii 1.0\n")
#         f.write(f"element vertex {len(coord)}\n")
#         f.write("property float x\nproperty float y\nproperty float z\n")
#         if has_normals:
#             f.write("property float nx\nproperty float ny\nproperty float nz\n")
#         f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
#         f.write("end_header\n")
#
#         # 3. Stack arrays and save
#         if has_normals:
#             data = np.hstack((coord, normals, colors))
#             fmt = '%.5f %.5f %.5f %.5f %.5f %.5f %d %d %d'
#         else:
#             data = np.hstack((coord, colors))
#             fmt = '%.5f %.5f %.5f %d %d %d'
#
#         np.savetxt(f, data, fmt=fmt)
#
# # ═══════════════════════════════════════════════════════════════
# #  METRICS
# # ═══════════════════════════════════════════════════════════════
#
# def compute_sample_metrics(pred, gt, num_classes=4):
#     """Calculates precision, recall, and IoU."""
#     results = {}
#     ious = []
#     for c in range(num_classes):
#         tp = ((pred == c) & (gt == c)).sum()
#         fp = ((pred == c) & (gt != c)).sum()
#         fn = ((pred != c) & (gt == c)).sum()
#
#         iou = tp / max(tp + fp + fn, 1)
#         prec = tp / max(tp + fp, 1)
#         rec = tp / max(tp + fn, 1)
#
#         name = CLASS_INFO.get(c, {}).get("name", f"class_{c}")
#         results[name] = {
#             "iou": round(float(iou), 4),
#             "precision": round(float(prec), 4),
#             "recall": round(float(rec), 4)
#         }
#         ious.append(float(iou))
#
#     results["miou"] = round(np.mean(ious), 4)
#     return results
#
# # ═══════════════════════════════════════════════════════════════
# #  MAIN PROCESSING PIPELINE
# # ═══════════════════════════════════════════════════════════════
#
# def process_one(model, npy_path, output_dir, device, max_points=64000):
#     name = os.path.splitext(os.path.basename(npy_path))[0]
#     print(f"\n  {'─' * 50}\n  Processing: {name}")
#
#     # 1. Load Data
#     data = np.load(npy_path, allow_pickle=True).item()
#     coord = data["coord"].astype(np.float32)
#     normals = data.get("normal", np.zeros_like(coord)).astype(np.float32)
#     gt_labels = data.get("segment", None)
#     if gt_labels is not None:
#         gt_labels = gt_labels.astype(np.int64)
#
#     N = len(coord)
#     print(f"  Total Points: {N:,}")
#
#     # 2. Extract Absolute Z & Center Data
#     original_z = np.copy(coord[:, 2]).reshape(-1, 1) # Crucial for Trunk detection
#     coord_centered = coord - coord.mean(axis=0)
#
#     # 3. Create 7-Channel Feature Array
#     feat = np.concatenate([coord_centered, normals, original_z], axis=1)
#     coord_centered = np.nan_to_num(coord_centered, nan=0.0)
#     feat = np.nan_to_num(feat, nan=0.0)
#
#     # 4. Global arrays for Block-Based Inference
#     num_classes = 4
#     pred_labels = np.zeros(N, dtype=np.int64)
#     pred_probs = np.zeros((N, num_classes), dtype=np.float32)
#
#     # 5. Shuffle indices to process in sparse chunks
#     indices = np.arange(N)
#     np.random.shuffle(indices)
#
#     num_blocks = math.ceil(N / max_points)
#     print(f"  Running Block-Based Inference ({num_blocks} chunks of {max_points})...")
#
#     t0 = time.time()
#     for i in range(num_blocks):
#         start_idx = i * max_points
#         end_idx = min((i + 1) * max_points, N)
#         chunk_idx = indices[start_idx:end_idx]
#
#         chunk_coord = coord_centered[chunk_idx]
#         chunk_feat = feat[chunk_idx]
#
#         actual_size = len(chunk_idx)
#
#         # Pad the last chunk if it's too small to prevent KNN crashes
#         if actual_size < max_points and num_blocks > 1:
#             pad_size = max_points - actual_size
#             pad_idx = np.random.choice(chunk_idx, pad_size, replace=True)
#             eval_idx = np.concatenate([chunk_idx, pad_idx])
#
#             labels, probs = model.predict(coord_centered[eval_idx], feat[eval_idx], device)
#             pred_labels[chunk_idx] = labels[:actual_size]
#             pred_probs[chunk_idx] = probs[:actual_size]
#         else:
#             labels, probs = model.predict(chunk_coord, chunk_feat, device)
#             pred_labels[chunk_idx] = labels
#             pred_probs[chunk_idx] = probs
#
#         sys.stdout.write(f"\r    Block {i+1}/{num_blocks} completed.")
#         sys.stdout.flush()
#
#     dt = time.time() - t0
#     print(f"\n  Inference Time: {dt:.2f}s")
#
#     # 6. Calculate Metrics
#     metrics = None
#     if gt_labels is not None:
#         metrics = compute_sample_metrics(pred_labels, gt_labels)
#         print(f"  Overall mIoU: {metrics['miou']:.3f}")
#         for cls_name in ["background", "trunk", "branch", "pole"]:
#             if cls_name in metrics:
#                 print(f"    {cls_name.capitalize()}: IoU = {metrics[cls_name]['iou']:.3f}")
#
#     # 7. Save outputs safely using Numpy
#     os.makedirs(output_dir, exist_ok=True)
#
#     pred_path = os.path.join(output_dir, f"{name}_pred.ply")
#     save_colored_ply(coord_centered, pred_labels, pred_path, normals)
#     print(f"  Saved Prediction: {pred_path}")
#
#     # Filter out background (Class 0) for the Tree-Only view
#     tree_mask = pred_labels > 0
#     if tree_mask.sum() > 0:
#         tree_path = os.path.join(output_dir, f"{name}_tree_only.ply")
#         save_colored_ply(
#             coord_centered[tree_mask],
#             pred_labels[tree_mask],
#             tree_path,
#             normals[tree_mask] if normals is not None else None
#         )
#         print(f"  Saved Tree-Only:  {tree_path}")
#
#     if gt_labels is not None:
#         gt_path = os.path.join(output_dir, f"{name}_gt.ply")
#         save_colored_ply(coord_centered, gt_labels, gt_path, normals)
#         print(f"  Saved GroundTruth:{gt_path}")
#
#     return {
#         "name": name,
#         "inference_time": round(dt, 2),
#         "metrics": metrics
#     }
#
# # ═══════════════════════════════════════════════════════════════
# #  ENTRY POINT
# # ═══════════════════════════════════════════════════════════════
#
# def main():
#     parser = argparse.ArgumentParser(description="LitePT Inference (7-Channel, Block-based)")
#     parser.add_argument("--checkpoint", required=True, help="Path to best_model.pth")
#     parser.add_argument("--input", required=True, help="Directory or single .npy file")
#     parser.add_argument("--output", default="output/litept_results/", help="Output directory")
#     parser.add_argument("--num-points", type=int, default=64000, help="Points per chunk")
#     args = parser.parse_args()
#
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#
#     print("=" * 60)
#     print("  LitePT — 3D Inference Engine (Crash-Proof)")
#     print("=" * 60)
#     print(f"  Device: {device}")
#
#     # Initialize model
#     model = LitePTInference(num_classes=4, checkpoint_path=args.checkpoint).to(device)
#
#     # Locate input files
#     if os.path.isfile(args.input) and args.input.endswith(".npy"):
#         npy_files = [args.input]
#     else:
#         npy_files = sorted(glob.glob(os.path.join(args.input, "*.npy")))
#
#     if not npy_files:
#         print(f"\n  ERROR: No .npy files found in {args.input}")
#         return
#
#     print(f"  Files to process: {len(npy_files)}")
#
#     all_results = []
#     for npy_path in npy_files:
#         res = process_one(model, npy_path, args.output, device, max_points=args.num_points)
#         all_results.append(res)
#
#     print(f"\n{'=' * 60}\n  INFERENCE COMPLETE\n{'=' * 60}")
#
#     # Print Average Metrics
#     metrics_list = [r["metrics"] for r in all_results if r["metrics"]]
#     if metrics_list:
#         avg_miou = np.mean([m["miou"] for m in metrics_list])
#         print(f"  Average Validation mIoU: {avg_miou:.3f}")
#
# if __name__ == "__main__":
#     main()

#new version of inferene

"""
inference_litept.py — Peren 4.0
=================================
Run a trained LitePT checkpoint on full-resolution point clouds.

Outputs per sample:
  *_pred.ply        full cloud coloured by predicted class
  *_tree_only.ply   background removed
  *_gt.ply          ground-truth labels (when available)
  inference_results.json   per-file and average metrics

Usage:
    python inference_litept.py \
        --checkpoint  models/litept_v4/best_model.pth \
        --input       hops/demo_output/pointcept \
        --output      output/litept_v4 \
        --num-points  16000 \
        --tta         4

or use config:


"""
import argparse
import glob
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from config_loader import load_pipeline_config

current_dir = os.path.dirname(os.path.abspath(__file__))
print(current_dir)
litept_dir  = os.path.abspath(os.path.join(current_dir, "LitePT"))
if not os.path.isdir(litept_dir):
    litept_dir = current_dir
if litept_dir not in sys.path:
    sys.path.insert(0, litept_dir)

try:
    from models.litept.litept import LitePT
except ImportError as e:
    sys.exit(f"ERROR: Cannot import LitePT — {e}\n"
             f"Run: git clone https://github.com/prs-eth/LitePT.git")

# CONSTANTS
IN_CHANNELS = 14
NUM_CLASSES = 4

CLASS_INFO = {
    0: {"name": "background", "rgb": ( 90,  90,  90)},
    1: {"name": "trunk",      "rgb": (217,  38,  38)},
    2: {"name": "branch",     "rgb": ( 38, 204,  38)},
    3: {"name": "pole",       "rgb": (204, 153,  51)},
} # chack classes
CLASS_NAMES = [CLASS_INFO[i]["name"] for i in range(NUM_CLASSES)]

# GEOMETRIC DESCRIPTORS  (SAFE SCIPY VERSION)
def compute_geometric_features(coord, radius=0.05):
    """
    PCA-based local geometry descriptors using SciPy.
    100% Safe from C++ Segmentation Faults.
    Returns (N, 4): linearity, planarity, sphericity, dist_axis
    """
    N = len(coord)
    lin = np.zeros(N, dtype=np.float32)
    pla = np.zeros(N, dtype=np.float32)
    sph = np.zeros(N, dtype=np.float32)

    # Build KDTree for fast neighbor search
    tree = cKDTree(coord)

    for i in range(N):
        idx = tree.query_ball_point(coord[i], radius)

        if len(idx) < 4:
            sph[i] = 1.0
            continue

        nb  = coord[idx] - coord[idx].mean(axis=0)
        cov = (nb.T @ nb) / max(len(nb) - 1, 1)

        ev  = np.sort(np.linalg.eigvalsh(cov))[::-1]
        tot = ev.sum() + 1e-8
        l1, l2, l3 = ev / tot

        lin[i] = (l1 - l2) / (l1 + 1e-8)
        pla[i] = (l2 - l3) / (l1 + 1e-8)
        sph[i] = l3         / (l1 + 1e-8)

    cx = coord[:, 0].mean()
    cy = coord[:, 1].mean()
    da = np.hypot(coord[:, 0] - cx, coord[:, 1] - cy).astype(np.float32)
    da /= da.max() + 1e-8

    return np.stack([lin, pla, sph, da], axis=1)


# MODEL  (architecture must mirror train_litept.py)
class LitePTInference(nn.Module):
    def __init__(self, in_channels=IN_CHANNELS, num_classes=NUM_CLASSES,
                 checkpoint_path=None):
        super().__init__()
        self.backbone = LitePT(
            in_channels   = in_channels,
            enc_depths    = (2, 2, 2, 6, 2),
            enc_channels  = (36, 72, 144, 288, 576),
            enc_num_head  = ( 2,  4,   8,  16,  32),
            dec_depths    = (2, 2, 2, 2),
            dec_channels  = (72, 72, 144, 288),
            dec_num_head  = ( 4,  4,   8,  16),
        )
        self.classifier = nn.Sequential(
            nn.Linear(72, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.0),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.0),
            nn.Linear(64, num_classes),
        )

        if checkpoint_path:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.load_state_dict(ckpt["model_state_dict"])

            # [FIX 7] Compatibility check
            ckpt_ch = ckpt.get("in_channels", None)
            ckpt_np = ckpt.get("num_points",  None)
            ep      = ckpt.get("epoch",        "?")
            miou    = ckpt.get("best_miou",    "?")
            trunk   = ckpt.get("best_trunk_iou", "?")

            print(f"  Checkpoint   : {checkpoint_path}")
            print(f"  Epoch        : {ep}  |  best mIoU: {miou}  |  best trunk IoU: {trunk}")
            if ckpt_ch and ckpt_ch != in_channels:
                print(f"  WARNING: checkpoint in_channels={ckpt_ch} "
                      f"but model built with {in_channels}!")
            if ckpt_np:
                print(f"  Trained with --num-points {ckpt_np} "
                      f"— use the same value for --num-points here.")

    @torch.no_grad()
    def predict_chunk(self, coord_c, feat, device):
        """Single forward pass. Returns (labels, probs)."""
        self.eval()
        N = len(coord_c)
        ct = torch.from_numpy(coord_c).float().to(device).contiguous()
        ft = torch.from_numpy(feat).float().to(device).contiguous()

        cs  = ct - ct.min(dim=0).values
        gc  = torch.floor(cs / 0.02).to(torch.int32).contiguous()
        off = torch.tensor([N], dtype=torch.int32, device=device)
        bi  = torch.zeros(N, dtype=torch.int64, device=device)

        out  = self.backbone({"coord": ct, "grid_coord": gc,
                              "feat": ft, "offset": off, "batch": bi})
        feat = out["feat"] if isinstance(out, dict) else out
        log  = self.classifier(feat)
        probs  = torch.softmax(log, dim=-1).cpu().numpy()
        labels = log.argmax(dim=-1).cpu().numpy()
        return labels, probs



#SPATIAL CHUNKING
def spatial_chunks(coord, max_points, overlap=0.50):
    """
    Yields index arrays for Z-sorted, overlapping spatial chunks.
    50 % overlap ensures trunk / pole continuity across chunk borders.
    """
    N = len(coord)
    if N <= max_points:
        yield np.arange(N)
        return

    sorted_idx = np.argsort(coord[:, 2])          # sort by height
    step       = max(1, int(max_points * (1 - overlap)))

    start = 0
    while start < N:
        end   = min(start + max_points, N)
        chunk = sorted_idx[start:end]
        if len(chunk) >= 512:
            yield chunk
        start += step
        if end == N:
            break

#TEST-TIME AUGMENTATION
def predict_with_tta(model, coord_c, feat, device, n_rotations=4):
    """
    Runs n_rotations yaw rotations, predicts each, averages probabilities.
    Height (z_norm, channel 6) and geometric descriptors (ch 7-10) are
    rotation-invariant and are NOT rotated.
    Colour (ch 11-13) is also left unchanged.
    """
    N          = len(coord_c)
    prob_accum = np.zeros((N, NUM_CLASSES), dtype=np.float64)
    angles     = np.linspace(0, 2 * np.pi, n_rotations, endpoint=False)

    for ang in angles:
        ca, sa = np.cos(ang), np.sin(ang)
        rot    = np.array([[ca, -sa, 0.], [sa, ca, 0.], [0., 0., 1.]],
                          dtype=np.float32)

        # Rotate XYZ (channels 0-2) and normals (channels 3-5)
        feat_r       = feat.copy()
        feat_r[:, :3] = coord_c @ rot.T
        feat_r[:, 3:6] = feat[:, 3:6] @ rot.T
        # channels 6-13 are rotation-invariant — leave unchanged

        _, probs   = model.predict_chunk(coord_c @ rot.T, feat_r, device)
        prob_accum += probs.astype(np.float64)

    prob_accum /= n_rotations
    return prob_accum.argmax(axis=1), prob_accum


# PLY WRITER
def save_colored_ply(coord, labels, output_path, normals=None):
    colors = np.zeros((len(labels), 3), dtype=np.uint8)
    for cid, info in CLASS_INFO.items():
        colors[labels == cid] = np.array(info["rgb"], dtype=np.uint8)

    has_n = normals is not None and len(normals) == len(coord)
    with open(output_path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(coord)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_n:
            f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        data = np.hstack((coord, normals, colors)) if has_n \
            else np.hstack((coord, colors))
        fmt  = "%.5f %.5f %.5f %.5f %.5f %.5f %d %d %d" if has_n \
            else "%.5f %.5f %.5f %d %d %d"
        np.savetxt(f, data, fmt=fmt)


# METRICS
def compute_metrics(pred, gt, num_classes=NUM_CLASSES):
    results, ious = {}, []
    for c in range(num_classes):
        tp  = ((pred == c) & (gt == c)).sum()
        fp  = ((pred == c) & (gt != c)).sum()
        fn  = ((pred != c) & (gt == c)).sum()
        iou = tp / max(tp + fp + fn, 1)
        pre = tp / max(tp + fp,      1)
        rec = tp / max(tp + fn,      1)
        name = CLASS_INFO.get(c, {}).get("name", f"c{c}")
        results[name] = {"iou": round(float(iou), 4),
                         "precision": round(float(pre), 4),
                         "recall":    round(float(rec), 4)}
        ious.append(float(iou))
    results["miou"] = round(float(np.mean(ious)), 4)
    return results


# PROCESS ONE FILE
def process_one(model, npy_path, output_dir, device,
                num_points=16_000, n_tta=4, geo_radius=0.05):
    name = os.path.splitext(os.path.basename(npy_path))[0]
    print(f"\n  {'─' * 54}")
    print(f"  File    : {name}")

    # Load
    data    = np.load(npy_path, allow_pickle=True).item()
    coord   = data["coord"].astype(np.float32)
    normals = data.get("normal", np.zeros_like(coord)).astype(np.float32)
    # gt_lbl  = data.get("segment", None)
    # if gt_lbl is not None:
    #     gt_lbl = gt_lbl.astype(np.int64)
    gt_lbl = data.get("segment", None)
    if gt_lbl is not None:
        gt_lbl = gt_lbl.astype(np.int64)
        # Skip metrics if segment is all zeros (pseudo-label mode)
        if len(np.unique(gt_lbl)) <= 1:
            gt_lbl = None
            print(f"  Mode: PSEUDO-LABELING (no ground truth)")
    has_color = "color" in data
    colors    = data["color"].astype(np.float32) \
        if has_color else np.zeros((len(coord), 3), dtype=np.float32)
    colors = np.clip(colors, 0., 1.)

    N = len(coord)
    print(f"  Points  : {N:,}")

    # [FIX 1]  Build features with TRUE ground height
    original_z = coord[:, 2].copy().reshape(-1, 1)
    z_min      = original_z.min()
    z_norm     = (original_z - z_min) / (original_z.max() - z_min + 1e-8)

    coord_c = coord - coord.mean(axis=0)
    coord_c = np.nan_to_num(coord_c, nan=0.)
    normals = np.nan_to_num(normals, nan=0.)

    # Geometric descriptors
    # print(f"  Computing geometric features (radius={geo_radius} m)...")
    # geo  = compute_geometric_features(coord, radius=geo_radius)
    # [FIX 2]  Geometric descriptors — use precomputed if available
    if "geo" in data:
        print(f"  Using pre-computed geometric features")
        geo = data["geo"].astype(np.float32)
    else:
        print(f"  Computing geometric features (radius={geo_radius} m)...")
        geo = compute_geometric_features(coord, radius=geo_radius)

    # 14-channel feature array  [XYZ | Nx Ny Nz | z_norm | geo4 | RGB3]
    feat = np.concatenate([coord_c, normals, z_norm, geo, colors], axis=1)

    # [FIX 3 + FIX 4]  Spatial chunks + confidence voting
    chunks     = list(spatial_chunks(coord, num_points))
    n_chunks   = len(chunks)
    pred_probs = np.zeros((N, NUM_CLASSES), dtype=np.float64)
    vote_count = np.zeros(N,               dtype=np.float64)

    print(f"  Chunks  : {n_chunks}  (≤{num_points:,} pts, 50 % overlap)  "
          f"TTA rotations: {n_tta}")

    t0 = time.time()
    for i, chunk_idx in enumerate(chunks):
        cc = coord_c[chunk_idx]
        cf = feat[chunk_idx]
        actual = len(chunk_idx)

        # Pad small last chunk to avoid KNN crash
        if actual < num_points:
            pad    = np.random.choice(actual, num_points - actual, replace=True)
            cc_eval = np.concatenate([cc, cc[pad]])
            cf_eval = np.concatenate([cf, cf[pad]])
            # [FIX 5] TTA
            _, probs = predict_with_tta(model, cc_eval, cf_eval, device, n_tta)
            probs = probs[:actual]
        else:
            # [FIX 5] TTA
            _, probs = predict_with_tta(model, cc, cf, device, n_tta)

        pred_probs[chunk_idx] += probs.astype(np.float64)
        vote_count[chunk_idx] += 1.0

        sys.stdout.write(f"\r    Block {i+1}/{n_chunks} done.")
        sys.stdout.flush()

    elapsed = time.time() - t0
    print(f"\n  Time    : {elapsed:.1f} s")

    pred_labels = pred_probs.argmax(axis=1).astype(np.int64)

    # Metrics
    metrics = None
    if gt_lbl is not None:
        metrics = compute_metrics(pred_labels, gt_lbl)
        print(f"  mIoU    : {metrics['miou']:.3f}")
        for cls in CLASS_NAMES:
            if cls in metrics:
                m = metrics[cls]
                print(f"    {cls:<12}  IoU={m['iou']:.3f}  "
                      f"Prec={m['precision']:.3f}  Rec={m['recall']:.3f}")

    # Save
    os.makedirs(output_dir, exist_ok=True)

    pred_path = os.path.join(output_dir, f"{name}_pred.ply")
    save_colored_ply(coord_c, pred_labels, pred_path, normals)
    print(f"  Saved prediction   : {pred_path}")

    tree_mask = pred_labels > 0
    if tree_mask.sum() > 0:
        tree_path = os.path.join(output_dir, f"{name}_tree_only.ply")
        save_colored_ply(coord_c[tree_mask], pred_labels[tree_mask],
                         tree_path, normals[tree_mask])
        print(f"  Saved tree-only    : {tree_path}")

    if gt_lbl is not None:
        gt_path = os.path.join(output_dir, f"{name}_gt.ply")
        save_colored_ply(coord_c, gt_lbl, gt_path, normals)
        print(f"  Saved ground-truth : {gt_path}")

    return {"name": name, "inference_time": round(elapsed, 2), "metrics": metrics}


# MAIN
def main():
    ap = argparse.ArgumentParser(description="LitePT Inference — Peren 4.0")
    ap.add_argument("--checkpoint", required=True,help="Path to best_model.pth")
    ap.add_argument("--input",      required=True,help="Directory of .npy files or a single .npy file")
    ap.add_argument("--output",     default="output/litept_v4/",help="Output directory")
    # Default matches training
    ap.add_argument("--num-points", type=int, default=16_000,help="Chunk size — MUST match --num-points used in training")
    ap.add_argument("--tta",        type=int, default=4,help="Number of TTA yaw rotations (1 = disabled, 4 recommended)")
    ap.add_argument("--geo-radius", type=float, default=0.05,help="Neighbourhood radius (m) for geometric descriptors")
    ap.add_argument("--config",  default="config/pipeline_config.yaml")
    ap.add_argument("--dataset", default="hops", choices=["hops","zed","ids"])
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config, dataset=args.dataset)

    # Command line overrides config:
    if args.num_points == 16_000:
        args.num_points = cfg.infer_num_points
    if args.tta == 4:
        args.tta = cfg.tta
    if not args.checkpoint:
        args.checkpoint = cfg.checkpoint
    if args.output == "output/litept_v4/":
        args.output = cfg.infer_output_dir

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 64)
    print("  LitePT Inference Engine — Peren 4.0")
    print("=" * 64)
    print(f"  Device       : {device}")
    print(f"  In-channels  : {IN_CHANNELS}")
    print(f"  Num-points   : {args.num_points:,}  (chunk size)")
    print(f"  TTA          : {args.tta} rotations")
    print(f"  Geo-radius   : {args.geo_radius} m")

    model = LitePTInference(
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES,
        checkpoint_path=args.checkpoint,
    ).to(device)

    if os.path.isfile(args.input) and args.input.endswith(".npy"):
        npy_files = [args.input]
    else:
        npy_files = sorted(glob.glob(os.path.join(args.input, "*.npy")))

    if not npy_files:
        print(f"\n  ERROR: No .npy files found in '{args.input}'")
        return

    print(f"  Files        : {len(npy_files)}")

    all_results = []
    for f in npy_files:
        res = process_one(model, f, args.output, device,
                          num_points=args.num_points,
                          n_tta=args.tta,
                          geo_radius=args.geo_radius)
        all_results.append(res)

    # Summary
    print(f"\n{'=' * 64}\n  INFERENCE COMPLETE\n{'=' * 64}")
    ml = [r["metrics"] for r in all_results if r["metrics"]]
    if ml:
        avg_miou = float(np.mean([m["miou"] for m in ml]))
        print(f"  Average mIoU : {avg_miou:.3f}")
        for cls in CLASS_NAMES:
            vals = [m[cls]["iou"] for m in ml if cls in m]
            if vals:
                print(f"    {cls:<12}  avg IoU = {np.mean(vals):.3f}")

    os.makedirs(args.output, exist_ok=True)
    out_json = os.path.join(args.output, "inference_results.json")
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results → {out_json}")


if __name__ == "__main__":
    main()