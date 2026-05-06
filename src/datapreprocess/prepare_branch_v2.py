"""
prepare_branch_v2.py — Convert BRANCH_v2 dataset to Peren .npy format
======================================================================
Handles BINARY and ASCII PLY files + CSV annotations with quoted values.

Usage:
    python prepare_branch_v2.py \
        --input src/data/Branch_v2/BRANCH_Prediction/normalized_centered_voxelized_models_0.0025 \
        --output src/data/precomputed/branch_v2_precomputed_0.0025 \
        --compute-geo
"""

import argparse
import csv
import glob
import os
import struct
import sys
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import get_logger

log = get_logger("prepare_branch_v2", log_filename="preprocessing.log")


# =============================================================================
# PLY READER — handles ASCII, binary_little_endian, binary_big_endian
# =============================================================================

PLY_TYPE_MAP = {
    "char": ("b", 1), "uchar": ("B", 1),
    "short": ("h", 2), "ushort": ("H", 2),
    "int": ("i", 4), "uint": ("I", 4),
    "float": ("f", 4), "double": ("d", 8),
    "int8": ("b", 1), "uint8": ("B", 1),
    "int16": ("h", 2), "uint16": ("H", 2),
    "int32": ("i", 4), "uint32": ("I", 4),
    "float32": ("f", 4), "float64": ("d", 8),
}


def read_ply(ply_path):
    """
    Read a PLY file (ASCII or binary).
    Returns (coords, colors, normals, n_vertices).
    """
    with open(ply_path, "rb") as f:
        # -- Parse header (always ASCII) --
        n_vertices = 0
        ply_format = "ascii"
        properties = []

        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF in header: {ply_path}")

            line_str = line.decode("ascii", errors="ignore").strip()

            if line_str.startswith("format"):
                ply_format = line_str.split()[1]

            elif line_str.startswith("element vertex"):
                n_vertices = int(line_str.split()[-1])

            elif line_str.startswith("property") and "list" not in line_str:
                parts = line_str.split()
                if len(parts) >= 3:
                    properties.append((parts[2], parts[1]))  # (name, type)

            elif line_str == "end_header":
                break

        if n_vertices == 0:
            raise ValueError(f"No vertices in {ply_path}")

        # Column name → index
        col_map = {p[0]: i for i, p in enumerate(properties)}

        # -- Read vertex data --
        if ply_format == "ascii":
            data = np.loadtxt(f, max_rows=n_vertices, dtype=np.float64)
            if data.ndim == 1:
                data = data.reshape(1, -1)

        elif ply_format in ("binary_little_endian", "binary_big_endian"):
            bo = "<" if "little" in ply_format else ">"
            fmt_chars = []
            for _, ptype in properties:
                if ptype not in PLY_TYPE_MAP:
                    raise ValueError(f"Unknown PLY type: {ptype}")
                fmt_chars.append(PLY_TYPE_MAP[ptype][0])

            vertex_fmt = bo + "".join(fmt_chars)
            vertex_size = struct.calcsize(vertex_fmt)

            raw = f.read(vertex_size * n_vertices)
            if len(raw) < vertex_size * n_vertices:
                raise ValueError(
                    f"Binary data too short: need {vertex_size * n_vertices}, got {len(raw)}"
                )

            data = np.zeros((n_vertices, len(properties)), dtype=np.float64)
            for i in range(n_vertices):
                values = struct.unpack_from(vertex_fmt, raw, i * vertex_size)
                data[i] = values
        else:
            raise ValueError(f"Unknown PLY format: {ply_format}")

    # -- Extract coordinates --
    if "x" not in col_map or "y" not in col_map or "z" not in col_map:
        raise ValueError(f"PLY missing x/y/z properties: {list(col_map.keys())}")

    coords = np.column_stack([
        data[:, col_map["x"]],
        data[:, col_map["y"]],
        data[:, col_map["z"]],
    ]).astype(np.float32)

    # -- Colors --
    colors = None
    if all(c in col_map for c in ("red", "green", "blue")):
        colors = np.column_stack([
            data[:, col_map["red"]],
            data[:, col_map["green"]],
            data[:, col_map["blue"]],
        ]).astype(np.float32)
        if colors.max() > 1.0:
            colors /= 255.0

    # -- Normals --
    normals = None
    if all(c in col_map for c in ("nx", "ny", "nz")):
        normals = np.column_stack([
            data[:, col_map["nx"]],
            data[:, col_map["ny"]],
            data[:, col_map["nz"]],
        ]).astype(np.float32)

    return coords, colors, normals, n_vertices


# =============================================================================
# CSV LABEL READER
# =============================================================================

def read_labels_csv(csv_path):
    """Read BRANCH_v2 annotation CSV. Returns dict or None."""
    if not os.path.isfile(csv_path):
        return None

    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f, quotechar='"')
            rows = list(reader)

        if not rows:
            return None

        # Check if first row is header (contains non-numeric values)
        header = rows[0]
        is_header = any(
            not v.strip().strip('"').replace(".", "").replace("-", "").isdigit()
            for v in header if v.strip()
        )

        data_rows = rows[1:] if is_header else rows

        # Try to build a filename → label_count mapping
        result = {}
        for row in data_rows:
            if len(row) >= 2:
                name = row[0].strip().strip('"')
                val = row[1].strip().strip('"')
                result[name] = val

        if result:
            log.info(f"  CSV: {len(result)} entries from {os.path.basename(csv_path)}")
            return result

    except Exception as e:
        log.warning(f"  CSV parse error: {e}")

    return None


def find_labels_for_ply(ply_stem, input_dir):
    """Look for per-file label CSV matching a PLY stem."""
    candidates = [
        os.path.join(input_dir, f"{ply_stem}.csv"),
        os.path.join(input_dir, f"{ply_stem}_labels.csv"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            try:
                return np.loadtxt(c, delimiter=",", dtype=np.int64)
            except Exception:
                try:
                    with open(c, "r") as f:
                        vals = [int(line.strip()) for line in f if line.strip().isdigit()]
                    if vals:
                        return np.array(vals, dtype=np.int64)
                except Exception:
                    pass
    return None


# =============================================================================
# GEOMETRIC FEATURES
# =============================================================================

def estimate_normals(coords, k=15):
    """Estimate normals via PCA on k-NN."""
    from scipy.spatial import cKDTree
    tree = cKDTree(coords)
    normals = np.zeros_like(coords)
    for i in range(len(coords)):
        _, idx = tree.query(coords[i], k=min(k, len(coords)))
        if len(idx) >= 3:
            nb = coords[idx] - coords[idx].mean(axis=0)
            cov = (nb.T @ nb) / max(len(nb) - 1, 1)
            _, eigvecs = np.linalg.eigh(cov)
            normals[i] = eigvecs[:, 0]
    return normals


def compute_geometric_features(coord, radius=0.05):
    """PCA features: linearity, planarity, sphericity, dist_axis."""
    from scipy.spatial import cKDTree
    N = len(coord)
    lin = np.zeros(N, dtype=np.float32)
    plan = np.zeros(N, dtype=np.float32)
    sph = np.zeros(N, dtype=np.float32)

    tree = cKDTree(coord)
    for i in range(N):
        idx = tree.query_ball_point(coord[i], radius)
        if len(idx) < 4:
            sph[i] = 1.0
            continue
        nb = coord[idx] - coord[idx].mean(axis=0)
        cov = (nb.T @ nb) / max(len(nb) - 1, 1)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        tot = ev.sum() + 1e-8
        l1, l2, l3 = ev / tot
        lin[i] = (l1 - l2) / (l1 + 1e-8)
        plan[i] = (l2 - l3) / (l1 + 1e-8)
        sph[i] = l3 / (l1 + 1e-8)

    cx, cy = coord[:, 0].mean(), coord[:, 1].mean()
    dist = np.hypot(coord[:, 0] - cx, coord[:, 1] - cy).astype(np.float32)
    dist /= dist.max() + 1e-8
    return np.stack([lin, plan, sph, dist], axis=1)


# =============================================================================
# LABEL MAPPING
# =============================================================================

def map_to_peren_labels(coords):
    """Height heuristic: bottom 15% near center → trunk(1), rest → branch(2)."""
    z = coords[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-8)

    cx, cy = coords[:, 0].mean(), coords[:, 1].mean()
    dist = np.hypot(coords[:, 0] - cx, coords[:, 1] - cy)

    trunk_mask = (z_norm < 0.15) & (dist < np.percentile(dist, 20))
    segment = np.full(len(coords), 2, dtype=np.int64)
    segment[trunk_mask] = 1
    return segment


# =============================================================================
# PROCESS ONE FILE
# =============================================================================

def process_one(ply_path, labels, out_path, compute_geo=True, geo_radius=0.05):
    """Convert one PLY to .npy."""
    coords, colors, normals, n_pts = read_ply(ply_path)

    if colors is None:
        colors = np.zeros((n_pts, 3), dtype=np.float32)
    if normals is None:
        normals = estimate_normals(coords)

    prune_label = np.zeros(n_pts, dtype=np.int64)
    if labels is not None and len(labels) == n_pts:
        prune_label = labels.astype(np.int64)

    segment = map_to_peren_labels(coords)

    data = {
        "coord": coords.astype(np.float32),
        "color": colors.astype(np.float32),
        "normal": normals.astype(np.float32),
        "segment": segment,
        "prune_label": prune_label,
    }

    if compute_geo:
        data["geo"] = compute_geometric_features(coords, radius=geo_radius)

    np.save(out_path, data)
    return n_pts


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Convert BRANCH_v2 to Peren .npy")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compute-geo", action="store_true")
    parser.add_argument("--geo-radius", type=float, default=0.05)
    parser.add_argument("--suffix", type=str, default="", help="Suffix to add to output filename")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    ply_files = sorted(glob.glob(os.path.join(args.input, "*.ply")))
    if not ply_files:
        log.error(f"No PLY files in {args.input}")
        return

    # Try loading CSV labels
    for csv_path in sorted(glob.glob(os.path.join(args.input, "*.csv"))):
        read_labels_csv(csv_path)

    log.info(f"Found {len(ply_files)} PLY files")
    log.info(f"Output: {args.output}")
    log.info(f"Compute geo: {args.compute_geo}")

    ok, fail, total_pts = 0, 0, 0

    for ply_path in tqdm(ply_files, desc="Converting BRANCH_v2"):
        stem = os.path.splitext(os.path.basename(ply_path))[0]
        # out_path = os.path.join(args.output, f"{stem}.npy")
        #
        # if os.path.exists(out_path):
        #     ok += 1
        #     continue
        if args.suffix:
            final_name = f"{stem}_{args.suffix}.npy"
        else:
            final_name = f"{stem}.npy"

        out_path = os.path.join(args.output, final_name)

        if os.path.exists(out_path):
            ok += 1
            continue

        labels = find_labels_for_ply(stem, args.input)

        try:
            n = process_one(ply_path, labels, out_path, args.compute_geo, args.geo_radius)
            total_pts += n
            ok += 1
        except Exception as e:
            log.error(f"Failed on {stem}: {e}")
            fail += 1

    log.info(f"\nDone: {ok} OK, {fail} failed, {total_pts:,} total points")
    log.info(f"Output: {args.output}")

    if ok > 0:
        log.info(f"\nTo train on BRANCH_v2:")
        log.info(f"  python peren_pipeline.py --config config/config.yaml --dataset branch_v2")


if __name__ == "__main__":
    main()