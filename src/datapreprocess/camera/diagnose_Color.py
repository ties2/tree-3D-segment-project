"""
PLY Metadata & Data Integrity Inspector
---------------------------------------
This script loads a PLY point cloud to audit its header structure and data types.
It specifically validates vertex fields (x, y, z, colors) and includes a
diagnostic tool to unpack potential 32-bit hex-encoded color data stored
within float32 fields, common in some depth camera exports.
"""
from plyfile import PlyData
import numpy as np
import glob

ply_files = glob.glob('data/Peren_2_old/extracted/**/*.ply', recursive=True)
path = ply_files[0]

plydata = PlyData.read(path)
v = plydata['vertex']

# Print the exact field names and types
print("=== PLY HEADER FIELDS ===")
for name in v.data.dtype.names:
    print(f"  '{name}': dtype={v[name].dtype}, min={v[name][:100].min():.4f}, max={v[name][:100].max():.4f}")

# Print first 5 raw rows
print("\n=== FIRST 5 RAW POINTS ===")
for i in range(5):
    row = {name: v[name][i] for name in v.data.dtype.names}
    print(f"  Point {i}: {row}")

# If there's a packed color field, show its raw bytes
if 'red' in v.data.dtype.names and v['red'].dtype == np.float32:
    print("\n=== PACKED COLOR - RAW BYTES (first 5 points) ===")
    for i in range(5):
        val = v['red'][i]
        packed = val.view(np.uint32)
        b0 = (packed) & 0xFF
        b1 = (packed >> 8)  & 0xFF
        b2 = (packed >> 16) & 0xFF
        b3 = (packed >> 24) & 0xFF
        print(f"  Point {i}: float={val:.6f}  uint32={packed}  bytes=[{b0},{b1},{b2},{b3}]")