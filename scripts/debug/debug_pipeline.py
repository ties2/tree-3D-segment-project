# debug_pipeline.py
import numpy as np
import torch

# ── Step 1: Load an npy file ──────────────────
path = "/data/precomputed/svo1/pointcept_precomputed/frame_00000.npy"
raw = np.load(path, allow_pickle=True).item()

print("=== NPY DICT KEYS ===")
for k, v in raw.items():
    arr = np.array(v)
    print(f"  {k:12s}: shape={arr.shape}, dtype={arr.dtype}, "
          f"min={arr.min():.4f}, max={arr.max():.4f}")

# ── Step 2: Simulate Dataset.__getitem__ ─────────────
coord   = raw["coord"].astype(np.float32)
normals = raw["normal"].astype(np.float32)
colors  = raw["color"].astype(np.float32)
geo     = raw["geo"].astype(np.float32)
labels  = raw["segment"].astype(np.int64)

print(f"\n=== CLOUD SIZE ===")
print(f"  Number of points: {len(coord):,}")
print(f"  X range: [{coord[:,0].min():.3f}, {coord[:,0].max():.3f}]")
print(f"  Y range: [{coord[:,1].min():.3f}, {coord[:,1].max():.3f}]")
print(f"  Z range: [{coord[:,2].min():.3f}, {coord[:,2].max():.3f}]")

z_norm = (coord[:,2:3] - coord[:,2].min()) / (coord[:,2].max() - coord[:,2].min() + 1e-8)
coords_c = coord - coord.mean(axis=0)
feat = np.concatenate([coords_c, normals, z_norm, geo, colors], axis=1)

print(f"\n=== FEATURE VECTOR ===")
print(f"  feat shape: {feat.shape}  (should be N×14)")
channel_names = ["X_c","Y_c","Z_c","Nx","Ny","Nz","z_norm",
                 "lin","plan","sph","dist","R","G","B"]
for i, name in enumerate(channel_names):
    print(f"  ch{i:02d} {name:8s}: min={feat[:,i].min():7.4f}  "
          f"max={feat[:,i].max():7.4f}  mean={feat[:,i].mean():7.4f}")

print(f"\n=== LABELS ===")
unique, counts = np.unique(labels, return_counts=True)
class_names = {0:"background", 1:"trunk", 2:"branch", 3:"pole"}
for u, c in zip(unique, counts):
    print(f"  class {u} ({class_names.get(u,'?'):12s}): {c:6,} pts  "
          f"({100*c/len(labels):.1f}%)")