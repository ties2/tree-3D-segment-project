"""
fix_hops_colors.py
==================
Fixes two problems:
  1. PLY colors show as black in CloudCompare (float vs uint8 issue)
  2. Labels not found → everything mapped to background (dark gray)

This script:
  - Reads your HOPS PLY files
  - Shows ALL available fields (so you can see where labels are stored)
  - Writes PLY with proper uint8 RGB colors that CloudCompare displays correctly
  - Re-runs pruning if branches are found

Usage:
    # Diagnose: just show what fields your HOPS files have
    python fix_hops_colors.py --hops-dir /path/to/HOPS/ --diagnose

    # Fix: rewrite with proper colors
    python fix_hops_colors.py --hops-dir /path/to/HOPS/ --output demo_fixed/

    # Fix + pruning
    python fix_hops_colors.py --hops-dir /path/to/HOPS/ --output demo_fixed/ --with-pruning
"""

import argparse
import glob
import os
import struct
import sys

import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("ERROR: pip install open3d")
    sys.exit(1)

try:
    from plyfile import PlyData, PlyElement
except ImportError:
    PlyData = None
    print("WARNING: pip install plyfile  (needed for best results)")


PEREN_COLORS_UINT8 = {
    0: [51,  51,  51],    # background — dark gray
    1: [217, 38,  38],    # main_stem — red
    2: [38,  191, 38],    # branch — green
    3: [204, 153, 51],    # wooden_pole — brown
    4: [128, 128, 128],   # concrete_pole — gray
    5: [230, 230, 26],    # wire — yellow
}

HOPS_TO_PEREN = {0: 0, 1: 1, 2: 2, 3: 0, 4: 3}
PEREN_NAMES = {0: "background", 1: "main_stem", 2: "branch", 3: "wooden_pole", 4: "concrete_pole", 5: "wire"}


def diagnose_ply(filepath):
    """Show all fields in a PLY file to find where labels are stored."""
    print(f"\n  File: {os.path.basename(filepath)}")
    print(f"  Size: {os.path.getsize(filepath) / 1e6:.1f} MB")

    if PlyData is not None:
        ply = PlyData.read(filepath)
        for element in ply.elements:
            print(f"\n  Element: '{element.name}' ({len(element.data):,} entries)")
            print(f"  Fields:")
            for prop in element.properties:
                col = element.data[prop.name]
                print(f"    {prop.name:<30} dtype={col.dtype}, min={col.min():.4f}, max={col.max():.4f}")

            # Specifically look for label-like fields
            label_candidates = []
            for prop in element.properties:
                name = prop.name.lower()
                if name not in ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "alpha"]:
                    col = element.data[prop.name]
                    unique = np.unique(col)
                    if len(unique) <= 20:  # likely a label field
                        label_candidates.append((prop.name, unique))

            if label_candidates:
                print(f"\n  Likely label fields:")
                for name, unique in label_candidates:
                    print(f"    '{name}' → unique values: {unique}")
            else:
                print(f"\n  No obvious label fields found!")
                print(f"  Check if labels are encoded in color values")
    else:
        # Fallback: read PLY header manually
        with open(filepath, "rb") as f:
            header_lines = []
            while True:
                line = f.readline().decode("ascii", errors="ignore").strip()
                header_lines.append(line)
                if line == "end_header":
                    break
        print(f"  PLY Header:")
        for line in header_lines:
            print(f"    {line}")


def diagnose_npy(filepath):
    """Show contents of an NPY file."""
    print(f"\n  File: {os.path.basename(filepath)}")
    data = np.load(filepath, allow_pickle=True)

    if data.dtype == object:
        data = data.item()

    if isinstance(data, dict):
        print(f"  Type: dict with keys: {list(data.keys())}")
        for key, val in data.items():
            val = np.asarray(val)
            print(f"    '{key}': shape={val.shape}, dtype={val.dtype}, min={val.min():.4f}, max={val.max():.4f}")
            if key in ["segment", "labels", "label", "semantic_label"]:
                unique = np.unique(val)
                print(f"      unique values: {unique}")
    else:
        print(f"  Type: array, shape={data.shape}, dtype={data.dtype}")


def load_and_find_labels(filepath):
    """
    Load a HOPS file and find labels, trying every possible field name.
    Returns: coord, labels, label_field_name
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".npy":
        data = np.load(filepath, allow_pickle=True)
        if data.dtype == object:
            data = data.item()
        if isinstance(data, dict):
            coord = np.asarray(data.get("coord", data.get("xyz", data.get("points"))), dtype=np.float32)
            # Try every possible key for labels
            for key in ["segment", "labels", "label", "semantic_label", "semantic",
                        "class", "category", "seg_label"]:
                if key in data:
                    labels = np.asarray(data[key], dtype=np.int64)
                    return coord, labels, key
            return coord, np.zeros(len(coord), dtype=np.int64), "NONE_FOUND"
        else:
            data = data.astype(np.float32)
            coord = data[:, :3]
            labels = data[:, -1].astype(np.int64) if data.shape[1] > 3 else np.zeros(len(coord), dtype=np.int64)
            return coord, labels, f"column_{data.shape[1]-1}"

    if ext == ".ply" and PlyData is not None:
        ply = PlyData.read(filepath)
        vertex = ply["vertex"]
        coord = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float32)

        # Try every possible field name
        all_fields = list(vertex.data.dtype.names)
        for field in ["label", "labels", "semantic", "class", "classification",
                      "scalar_label", "scalar_Classification", "segment",
                      "semantic_label", "category", "object_class",
                      "scalar_Semantic", "scalar_semantic"]:
            if field in all_fields:
                labels = vertex[field].astype(np.int64)
                return coord, labels, field

        # Try any remaining non-xyz field with few unique values
        skip = {"x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "alpha",
                "intensity", "return_number", "number_of_returns"}
        for field in all_fields:
            if field.lower() not in skip and field not in skip:
                col = vertex[field]
                unique = np.unique(col)
                if len(unique) <= 20:
                    labels = col.astype(np.int64)
                    return coord, labels, field

        return coord, np.zeros(len(coord), dtype=np.int64), "NONE_FOUND"

    # Fallback: Open3D (no label support)
    pcd = o3d.io.read_point_cloud(filepath)
    coord = np.asarray(pcd.points, dtype=np.float32)
    return coord, np.zeros(len(coord), dtype=np.int64), "NONE_FOUND"


def write_colored_ply_uint8(coord, colors_uint8, output_path, normals=None):
    """
    Write PLY with uint8 RGB colors that CloudCompare reads correctly.
    This is the fix for the black-color issue.
    """
    if PlyData is not None:
        # Use plyfile for guaranteed uint8 color output
        n = len(coord)
        if normals is not None and len(normals) == n:
            dtype = [
                ("x", "f4"), ("y", "f4"), ("z", "f4"),
                ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ]
            vertex_data = np.empty(n, dtype=dtype)
            vertex_data["nx"] = normals[:, 0]
            vertex_data["ny"] = normals[:, 1]
            vertex_data["nz"] = normals[:, 2]
        else:
            dtype = [
                ("x", "f4"), ("y", "f4"), ("z", "f4"),
                ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ]
            vertex_data = np.empty(n, dtype=dtype)

        vertex_data["x"] = coord[:, 0]
        vertex_data["y"] = coord[:, 1]
        vertex_data["z"] = coord[:, 2]
        vertex_data["red"] = colors_uint8[:, 0]
        vertex_data["green"] = colors_uint8[:, 1]
        vertex_data["blue"] = colors_uint8[:, 2]

        el = PlyElement.describe(vertex_data, "vertex")
        PlyData([el], text=False).write(output_path)
    else:
        # Fallback: Open3D (may write float colors)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(coord)
        pcd.colors = o3d.utility.Vector3dVector(colors_uint8.astype(np.float64) / 255.0)
        if normals is not None:
            pcd.normals = o3d.utility.Vector3dVector(normals)
        o3d.io.write_point_cloud(output_path, pcd)

    return output_path


def process_file(filepath, output_dir, with_pruning=False):
    """Process one HOPS file: find labels, remap, save colored PLY."""
    name = os.path.splitext(os.path.basename(filepath))[0]
    print(f"\n  {'─' * 50}")
    print(f"  Processing: {name}")

    # Load and find labels
    coord, hops_labels, label_field = load_and_find_labels(filepath)
    print(f"  Points: {len(coord):,}")
    print(f"  Label field: '{label_field}'")

    if label_field == "NONE_FOUND":
        print(f"  WARNING: No labels found! Run --diagnose to see available fields.")
        print(f"  The PLY will show uniform gray.")

    # Show HOPS label distribution
    unique, counts = np.unique(hops_labels, return_counts=True)
    print(f"  HOPS labels: {dict(zip(unique.tolist(), counts.tolist()))}")

    # Remap to Peren
    peren_labels = np.zeros_like(hops_labels)
    for h_id, p_id in HOPS_TO_PEREN.items():
        peren_labels[hops_labels == h_id] = p_id
    # Handle any unexpected label values
    for val in unique:
        if int(val) not in HOPS_TO_PEREN:
            print(f"  NOTE: unexpected label {val} → mapping to background")

    # Show Peren distribution
    for u, c in zip(*np.unique(peren_labels, return_counts=True)):
        pname = PEREN_NAMES.get(int(u), f"class_{u}")
        print(f"    {pname}: {c:,} ({c/len(coord)*100:.1f}%)")

    # Center
    centroid = coord.mean(axis=0)
    coord_c = coord - centroid

    # Estimate normals
    pcd_tmp = o3d.geometry.PointCloud()
    pcd_tmp.points = o3d.utility.Vector3dVector(coord_c)
    pcd_tmp.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    normals = np.asarray(pcd_tmp.normals, dtype=np.float32)

    os.makedirs(output_dir, exist_ok=True)

    # ── Colored segmentation PLY (uint8 colors!) ──
    colors = np.zeros((len(coord), 3), dtype=np.uint8)
    for cls_id, color in PEREN_COLORS_UINT8.items():
        colors[peren_labels == cls_id] = color

    seg_path = os.path.join(output_dir, f"{name}_segmented.ply")
    write_colored_ply_uint8(coord_c, colors, seg_path, normals)
    print(f"  Saved: {seg_path} (uint8 RGB — works in CloudCompare)")

    # ── Tree-only PLY ──
    tree_mask = (peren_labels == 1) | (peren_labels == 2)
    if tree_mask.sum() > 0:
        tree_path = os.path.join(output_dir, f"{name}_tree_only.ply")
        write_colored_ply_uint8(coord_c[tree_mask], colors[tree_mask], tree_path, normals[tree_mask])
        print(f"  Saved: {tree_path} ({tree_mask.sum():,} tree points)")

    # ── With pole PLY (tree + support structure) ──
    struct_mask = (peren_labels == 1) | (peren_labels == 2) | (peren_labels == 3)
    if struct_mask.sum() > tree_mask.sum():
        struct_path = os.path.join(output_dir, f"{name}_structure.ply")
        write_colored_ply_uint8(coord_c[struct_mask], colors[struct_mask], struct_path, normals[struct_mask])
        print(f"  Saved: {struct_path} ({struct_mask.sum():,} structure points)")

    # ── Raw gray PLY (for before/after comparison) ──
    raw_path = os.path.join(output_dir, f"{name}_raw.ply")
    gray = np.full((len(coord), 3), 153, dtype=np.uint8)
    write_colored_ply_uint8(coord_c, gray, raw_path)
    print(f"  Saved: {raw_path}")

    # ── Pruning map ──
    if with_pruning and tree_mask.sum() > 100:
        print(f"  Running pruning...")
        pruning_dir = os.path.join(output_dir, "pruning")
        os.makedirs(pruning_dir, exist_ok=True)

        prune_colors = np.zeros((len(coord), 3), dtype=np.uint8)
        prune_colors[peren_labels == 1] = [140, 89, 38]   # trunk = brown
        prune_colors[peren_labels == 3] = [204, 153, 51]  # pole = brown

        # Cluster branches and classify
        branch_mask = peren_labels == 2
        if branch_mask.sum() > 50:
            branch_pcd = o3d.geometry.PointCloud()
            branch_pcd.points = o3d.utility.Vector3dVector(coord_c[branch_mask])
            cluster_ids = np.array(branch_pcd.cluster_dbscan(eps=0.05, min_points=10))

            branch_idx = np.where(branch_mask)[0]

            n_cut, n_keep = 0, 0
            for cl in range(max(cluster_ids.max(), 0) + 1):
                cl_mask = cluster_ids == cl
                if cl_mask.sum() < 5:
                    continue

                cl_pts = coord_c[branch_mask][cl_mask]
                z_span = cl_pts[:, 2].max() - cl_pts[:, 2].min()
                xy_span = max(
                    cl_pts[:, 0].max() - cl_pts[:, 0].min(),
                    cl_pts[:, 1].max() - cl_pts[:, 1].min()
                )

                # Simple angle heuristic
                direction = cl_pts[cl_pts[:, 2].argmax()] - cl_pts[cl_pts[:, 2].argmin()]
                if np.linalg.norm(direction) > 0:
                    direction = direction / np.linalg.norm(direction)
                angle = np.degrees(np.arccos(np.clip(abs(direction[2]), 0, 1)))

                # Decision
                if angle < 20 or (z_span > 0.5 and xy_span < 0.08):
                    prune_colors[branch_idx[cl_mask]] = [230, 26, 26]  # red = cut
                    n_cut += 1
                else:
                    prune_colors[branch_idx[cl_mask]] = [38, 204, 38]  # green = keep
                    n_keep += 1

            prune_path = os.path.join(pruning_dir, f"{name}_pruning_map.ply")
            write_colored_ply_uint8(coord_c[struct_mask], prune_colors[struct_mask], prune_path, normals[struct_mask])
            print(f"  Saved: {prune_path}")
            print(f"  Pruning: {n_keep} KEEP, {n_cut} CUT")
        else:
            print(f"  Not enough branch points ({branch_mask.sum()}) for pruning")

    return {
        "name": name,
        "points": len(coord),
        "label_field": label_field,
    }


def main():
    parser = argparse.ArgumentParser(description="Fix HOPS PLY colors + diagnose label issues")
    parser.add_argument("--hops-dir", required=True, help="Path to HOPS folder or specific PLY files")
    parser.add_argument("--output", default="demo_fixed/", help="Output directory")
    parser.add_argument("--diagnose", action="store_true", help="Only diagnose, don't convert")
    parser.add_argument("--split", default=None, help="Only process this split (train/val/test)")
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--with-pruning", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  HOPS Color Fix + Diagnosis Tool")
    print("=" * 60)

    # Find files
    files = []
    search_dir = args.hops_dir
    if args.split:
        search_dir = os.path.join(args.hops_dir, args.split)

    for ext in ["*.ply", "*.npy"]:
        files.extend(glob.glob(os.path.join(search_dir, "**", ext), recursive=True))

    files = [f for f in files if os.path.getsize(f) > 10000]
    files = sorted(files)[:args.max_samples]

    if not files:
        print(f"\n  No files found in {search_dir}")
        return

    print(f"  Found {len(files)} files")

    if args.diagnose:
        print(f"\n  DIAGNOSIS MODE — showing all fields in each file\n")
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext == ".ply":
                diagnose_ply(f)
            elif ext == ".npy":
                diagnose_npy(f)
        print(f"\n  Use the label field name you see above to verify labels are found correctly")
        return

    # Process files
    for f in files:
        process_file(f, args.output, with_pruning=args.with_pruning)

    print(f"\n{'=' * 60}")
    print(f"  Fixed PLY files saved to: {args.output}")
    print(f"\n  In CloudCompare:")
    print(f"    1. Open any *_segmented.ply")
    print(f"    2. Colors should show automatically now")
    print(f"    3. If still gray: right-click cloud → Properties → Colors → check 'RGB'")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()