"""
skeleton_pruning.py — Peren 2.0
=================================
Stage 5: Skeleton extraction + feature analysis + pruning decisions.

Input:  Segmented point cloud (.npy or .ply from inference_litept.py)
Output: 3D pruning map with cut/keep decisions + branch feature report

Pipeline:
  1. Load segmented point cloud (use only branch + trunk points)
  2. Extract skeleton via Laplacian contraction or MST
  3. Build branch graph (nodes = junctions, edges = segments)
  4. Extract per-branch features (angle, diameter, length, order)
  5. Apply agronomic pruning rules
  6. Output: color-coded PLY (green=keep, red=cut) + JSON report

Usage:
    # Run on a single segmented file
    python skeleton_pruning.py \
        --input output/litept_v4/2021-10-08_0_-21_pred.ply \
        --output output/pruning_results/

    # Run on inference .npy files (uses predicted labels)
    python skeleton_pruning.py \
        --input output/litept_v4/ \
        --output output/pruning_results/

    # Run on HOPS ground truth
    python skeleton_pruning.py \
        --input hops/demo_output/pointcept/ \
        --output output/pruning_hops/ \
        --use-gt
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse import csr_matrix

###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("skeleton_pruning")  # → logs to logs/skeletonize.log
log.info("Starting skeleton_pruning...")

#  CONSTANTS
# Class IDs from LitePT
BG_CLASS = 0
TRUNK_CLASS = 1
BRANCH_CLASS = 2
POLE_CLASS = 3

# Pruning rule thresholds (from agronomic literature)
RULES = {
    "competing_leader_angle": 25,     # degrees from vertical — too steep
    "weak_attachment_angle": 75,      # degrees from vertical — too flat
    "min_diameter_mm": 8,             # branches thinner than this → cut
    "water_sprout_angle": 20,         # nearly vertical shoots → cut
    "downward_angle": 140,            # growing downward → cut
    "max_removal_fraction": 0.25,     # never cut more than 25% of branches
    "crossing_angle_threshold": 30,   # degrees divergence for crossing check
    "crossing_distance_mm": 50,       # max distance for crossing check
}

# Colors for pruning map
COLOR_KEEP = [38, 204, 38]       # Green
COLOR_CUT = [217, 38, 38]        # Red
COLOR_TRUNK = [100, 100, 200]    # Blue-gray
COLOR_POLE = [204, 153, 51]      # Yellow


# ═══════════════════════════════════════════════════════════════
#  1. LOAD SEGMENTED DATA
# ═══════════════════════════════════════════════════════════════

def load_segmented_cloud(path, use_gt=False):
    """Load point cloud with class labels. Supports .npy and .ply."""
    if path.endswith(".npy"):
        data = np.load(path, allow_pickle=True).item()
        coord = data["coord"].astype(np.float32)
        labels = data.get("segment", np.zeros(len(coord), dtype=np.int64))
        if use_gt:
            labels = data.get("segment", labels)
        normals = data.get("normal", np.zeros_like(coord)).astype(np.float32)
        return coord, labels.astype(np.int64), normals

    elif path.endswith(".ply"):
        # Load PLY with RGB colors → infer labels from colors
        from plyfile import PlyData
        ply = PlyData.read(path)
        v = ply["vertex"]
        coord = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)

        if "red" in v.data.dtype.names:
            r = v["red"].astype(int)
            g = v["green"].astype(int)
            b = v["blue"].astype(int)

            labels = np.zeros(len(coord), dtype=np.int64)
            # Map RGB back to class labels
            labels[(r > 150) & (g < 100)] = TRUNK_CLASS     # Red = trunk
            labels[(g > 150) & (r < 100)] = BRANCH_CLASS    # Green = branch
            labels[(r > 150) & (g > 100)] = POLE_CLASS      # Yellow = pole
            # Gray/dark = background (default 0)
        else:
            labels = np.ones(len(coord), dtype=np.int64) * BRANCH_CLASS

        normals = np.zeros_like(coord)
        if "nx" in v.data.dtype.names:
            normals = np.stack([v["nx"], v["ny"], v["nz"]], axis=1).astype(np.float32)

        return coord, labels, normals
    else:
        raise ValueError(f"Unsupported format: {path}")


# ═══════════════════════════════════════════════════════════════
#  2. SKELETON EXTRACTION (MST-based)
# ═══════════════════════════════════════════════════════════════

def extract_skeleton(coord, n_seeds=1000, k_nn=12, max_edge_len=0.05,
                     min_branch_len=0.02):
    """
    Extract tree skeleton using farthest point sampling + MST.

    Returns:
        skeleton_nodes: (M, 3) coordinates of skeleton nodes
        skeleton_edges: list of (i, j) node index pairs
        branch_segments: list of lists, each = ordered node indices for one branch
    """
    N = len(coord)
    if N < 100:
        return None, None, None

    # Farthest point sampling for seed nodes
    n_seeds = min(n_seeds, N // 2)
    seeds = np.zeros(n_seeds, dtype=int)
    seeds[0] = np.random.randint(N)
    dists = np.full(N, np.inf)

    for i in range(1, n_seeds):
        d = np.linalg.norm(coord - coord[seeds[i - 1]], axis=1)
        dists = np.minimum(dists, d)
        seeds[i] = np.argmax(dists)

    skeleton_nodes = coord[seeds]

    # KNN graph on skeleton nodes
    tree = cKDTree(skeleton_nodes)
    M = len(skeleton_nodes)

    # Build adjacency matrix
    rows, cols, weights = [], [], []
    for i in range(M):
        dd, ii = tree.query(skeleton_nodes[i], k=min(k_nn + 1, M))
        for j_idx in range(1, len(ii)):
            j = ii[j_idx]
            d = dd[j_idx]
            if d < max_edge_len:
                rows.append(i)
                cols.append(j)
                weights.append(d)

    if not rows:
        return skeleton_nodes, [], []

    adj = csr_matrix((weights, (rows, cols)), shape=(M, M))

    # Minimum Spanning Tree
    mst = minimum_spanning_tree(adj)
    mst_coo = mst.tocoo()

    edges = list(zip(mst_coo.row, mst_coo.col))

    # Build adjacency list
    adj_list = {i: [] for i in range(M)}
    for i, j in edges:
        adj_list[i].append(j)
        adj_list[j].append(i)

    # Find branch segments (paths between junctions/tips)
    degree = {i: len(adj_list[i]) for i in range(M)}
    junctions = {i for i in range(M) if degree[i] != 2}  # tips + forks

    branch_segments = []
    visited_edges = set()

    for start in junctions:
        for neighbor in adj_list[start]:
            edge_key = (min(start, neighbor), max(start, neighbor))
            if edge_key in visited_edges:
                continue

            # Trace path from start through neighbor until next junction
            path = [start, neighbor]
            visited_edges.add(edge_key)
            current = neighbor

            while current not in junctions or current == neighbor:
                if current in junctions and current != neighbor:
                    break
                nexts = [n for n in adj_list[current] if n != path[-2]]
                if not nexts:
                    break
                nxt = nexts[0]
                edge_key = (min(current, nxt), max(current, nxt))
                if edge_key in visited_edges:
                    break
                visited_edges.add(edge_key)
                path.append(nxt)
                current = nxt

            # Filter short branches
            segment_coords = skeleton_nodes[path]
            length = np.sum(np.linalg.norm(np.diff(segment_coords, axis=0), axis=1))
            if length >= min_branch_len:
                branch_segments.append(path)

    return skeleton_nodes, edges, branch_segments


# ═══════════════════════════════════════════════════════════════
#  3. FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════

def compute_branch_features(skeleton_nodes, branch_segments, coord, labels):
    """
    Extract geometric features for each branch segment.

    Returns list of dicts, one per branch:
        - length_cm: total length
        - diameter_mm: estimated diameter at base
        - angle_deg: angle from vertical (0=vertical, 90=horizontal)
        - direction: unit vector of branch direction
        - order: branching order (1=primary, 2=secondary, etc.)
        - start_pos / end_pos: 3D coordinates
        - n_points: number of nearby point cloud points
    """
    features = []
    vertical = np.array([0, 1, 0], dtype=np.float32)  # Y-up convention

    # Detect if Z-up or Y-up based on coordinate range
    y_range = coord[:, 1].max() - coord[:, 1].min()
    z_range = coord[:, 2].max() - coord[:, 2].min()
    if z_range > y_range:
        vertical = np.array([0, 0, 1], dtype=np.float32)  # Z-up

    # Find trunk center (use trunk-labeled points, or lowest points)
    trunk_mask = labels == TRUNK_CLASS
    if trunk_mask.sum() > 10:
        trunk_center = coord[trunk_mask].mean(axis=0)
    else:
        # Use bottom-center as approximation
        trunk_center = coord.mean(axis=0)
        trunk_center[np.argmax(np.abs(vertical))] = coord[:, np.argmax(np.abs(vertical))].min()

    tree = cKDTree(coord)

    for seg_idx, seg in enumerate(branch_segments):
        if len(seg) < 2:
            continue

        seg_coords = skeleton_nodes[seg]

        # Length
        diffs = np.diff(seg_coords, axis=0)
        length_m = np.sum(np.linalg.norm(diffs, axis=1))
        length_cm = length_m * 100

        # Direction (start → end)
        direction = seg_coords[-1] - seg_coords[0]
        dir_norm = np.linalg.norm(direction)
        if dir_norm < 1e-6:
            continue
        direction = direction / dir_norm

        # Angle from vertical
        cos_angle = np.abs(np.dot(direction, vertical))
        angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

        # Diameter estimation: average distance of nearby points to skeleton line
        start = seg_coords[0]
        nearby_idx = tree.query_ball_point(start, r=0.05)
        if len(nearby_idx) > 5:
            nearby_pts = coord[nearby_idx]
            # Distance from each point to the skeleton line
            v = seg_coords[1] - seg_coords[0]
            v = v / (np.linalg.norm(v) + 1e-8)
            diffs_to_start = nearby_pts - start
            projections = np.outer(np.dot(diffs_to_start, v), v)
            perp_dists = np.linalg.norm(diffs_to_start - projections, axis=1)
            diameter_mm = np.median(perp_dists) * 2 * 1000  # radius → diameter → mm
        else:
            diameter_mm = 5.0  # default thin

        # Distance from trunk
        dist_from_trunk = np.linalg.norm(seg_coords[0] - trunk_center)

        # Branching order (rough: based on distance from trunk center)
        if dist_from_trunk < 0.15:
            order = 1  # Primary
        elif dist_from_trunk < 0.4:
            order = 2  # Secondary
        else:
            order = 3  # Tertiary

        # Count nearby cloud points
        all_nearby = 0
        for node in seg:
            all_nearby += len(tree.query_ball_point(skeleton_nodes[node], r=0.02))

        features.append({
            "segment_id": seg_idx,
            "length_cm": round(float(length_cm), 1),
            "diameter_mm": round(float(diameter_mm), 1),
            "angle_deg": round(float(angle_deg), 1),
            "direction": direction.tolist(),
            "order": int(order),
            "start_pos": seg_coords[0].tolist(),
            "end_pos": seg_coords[-1].tolist(),
            "dist_from_trunk_m": round(float(dist_from_trunk), 3),
            "n_points": int(all_nearby),
            "node_indices": seg,
        })

    return features


# ═══════════════════════════════════════════════════════════════
#  4. PRUNING RULES
# ═══════════════════════════════════════════════════════════════

def apply_pruning_rules(features, rules=RULES):
    """
    Apply agronomic pruning rules to each branch.

    Returns: list of dicts with added 'decision' and 'reason' fields.
    """
    decisions = []

    for f in features:
        decision = "keep"
        reasons = []

        angle = f["angle_deg"]
        diameter = f["diameter_mm"]
        length = f["length_cm"]
        order = f["order"]

        # Rule 1: Water sprouts (nearly vertical shoots)
        if angle < rules["water_sprout_angle"]:
            decision = "cut"
            reasons.append(f"water sprout (angle={angle:.0f}° < {rules['water_sprout_angle']}°)")

        # Rule 2: Competing leaders (steep angle, thick)
        elif angle < rules["competing_leader_angle"] and diameter > 10:
            decision = "cut"
            reasons.append(f"competing leader (angle={angle:.0f}°, dia={diameter:.0f}mm)")

        # Rule 3: Weak attachment (too horizontal)
        elif angle > rules["weak_attachment_angle"]:
            decision = "cut"
            reasons.append(f"weak attachment (angle={angle:.0f}° > {rules['weak_attachment_angle']}°)")

        # Rule 4: Downward growing
        elif angle > rules["downward_angle"]:
            decision = "cut"
            reasons.append(f"downward growth (angle={angle:.0f}° > {rules['downward_angle']}°)")

        # Rule 5: Too thin
        elif diameter < rules["min_diameter_mm"]:
            decision = "cut"
            reasons.append(f"too thin (dia={diameter:.1f}mm < {rules['min_diameter_mm']}mm)")

        # Rule 6: Very short tertiary branches
        elif length < 3.0 and order >= 3:
            decision = "cut"
            reasons.append(f"short tertiary (len={length:.1f}cm, order={order})")

        # Default: keep productive laterals
        if decision == "keep":
            reasons.append(f"productive lateral (angle={angle:.0f}°, dia={diameter:.1f}mm)")

        f["decision"] = decision
        f["reasons"] = reasons
        decisions.append(f)

    # Rule 7: Max removal fraction (never cut more than 25%)
    n_total = len(decisions)
    n_cut = sum(1 for d in decisions if d["decision"] == "cut")

    if n_total > 0 and n_cut / n_total > rules["max_removal_fraction"]:
        # Sort cuts by "importance" — keep thicker ones
        cuts = [(i, d) for i, d in enumerate(decisions) if d["decision"] == "cut"]
        cuts.sort(key=lambda x: x[1]["diameter_mm"], reverse=True)

        max_cuts = int(n_total * rules["max_removal_fraction"])
        for i, (idx, _) in enumerate(cuts):
            if i >= max_cuts:
                decisions[idx]["decision"] = "keep"
                decisions[idx]["reasons"].append("kept: max 25% removal limit reached")

    return decisions


# ═══════════════════════════════════════════════════════════════
#  5. ASSIGN PRUNING LABELS TO POINT CLOUD
# ═══════════════════════════════════════════════════════════════

def assign_pruning_labels(coord, labels, skeleton_nodes, branch_segments,
                          decisions, search_radius=0.03):
    """
    Assign cut/keep labels to each point in the original cloud
    based on nearest skeleton branch decision.

    Returns:
        pruning_labels: (N,) array — 0=background, 1=keep, 2=cut, 3=trunk, 4=pole
        pruning_colors: (N, 3) array — RGB colors
    """
    N = len(coord)
    pruning_labels = np.zeros(N, dtype=np.int64)
    pruning_colors = np.full((N, 3), 90, dtype=np.uint8)  # gray default

    # Mark trunk and pole
    trunk_mask = labels == TRUNK_CLASS
    pole_mask = labels == POLE_CLASS
    pruning_labels[trunk_mask] = 3
    pruning_labels[pole_mask] = 4
    pruning_colors[trunk_mask] = COLOR_TRUNK
    pruning_colors[pole_mask] = COLOR_POLE

    # For branch points, find nearest skeleton segment and apply decision
    branch_mask = labels == BRANCH_CLASS
    branch_indices = np.where(branch_mask)[0]

    if len(branch_indices) == 0 or len(decisions) == 0:
        return pruning_labels, pruning_colors

    branch_coords = coord[branch_indices]
    branch_tree = cKDTree(branch_coords)

    for dec in decisions:
        seg = dec["node_indices"]
        seg_coords = skeleton_nodes[seg]

        # Find all branch points near this skeleton segment
        for node_coord in seg_coords:
            nearby = branch_tree.query_ball_point(node_coord, search_radius)
            for local_idx in nearby:
                global_idx = branch_indices[local_idx]
                if dec["decision"] == "cut":
                    pruning_labels[global_idx] = 2
                    pruning_colors[global_idx] = COLOR_CUT
                else:
                    pruning_labels[global_idx] = 1
                    pruning_colors[global_idx] = COLOR_KEEP

    # Any remaining branch points not near skeleton → keep by default
    unassigned = branch_mask & (pruning_labels == 0)
    pruning_labels[unassigned] = 1
    pruning_colors[unassigned] = COLOR_KEEP

    return pruning_labels, pruning_colors


# ═══════════════════════════════════════════════════════════════
#  6. SAVE OUTPUTS
# ═══════════════════════════════════════════════════════════════

def save_colored_ply(coord, colors, output_path, normals=None):
    """Write PLY with RGB colors (pure numpy, no Open3D crashes)."""
    has_n = normals is not None and len(normals) == len(coord)
    with open(output_path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(coord)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_n:
            f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if has_n:
            data = np.hstack((coord, normals, colors))
            fmt = "%.5f %.5f %.5f %.5f %.5f %.5f %d %d %d"
        else:
            data = np.hstack((coord, colors))
            fmt = "%.5f %.5f %.5f %d %d %d"
        np.savetxt(f, data, fmt=fmt)


def save_skeleton_ply(skeleton_nodes, edges, output_path):
    """Save skeleton as point cloud (nodes only, edges in separate file)."""
    colors = np.full((len(skeleton_nodes), 3), 255, dtype=np.uint8)  # white
    with open(output_path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(skeleton_nodes)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        data = np.hstack((skeleton_nodes, colors))
        np.savetxt(f, data, fmt="%.5f %.5f %.5f %d %d %d")


# ═══════════════════════════════════════════════════════════════
#  MAIN PROCESSING
# ═══════════════════════════════════════════════════════════════

def process_one(input_path, output_dir, use_gt=False,
                n_seeds=1000, k_nn=12, max_edge_len=0.05):
    """Full pipeline for one file."""
    name = os.path.splitext(os.path.basename(input_path))[0]
    name = name.replace("_pred", "").replace("_tree_only", "")
    print(f"\n{'═' * 60}")
    print(f"  File: {name}")
    print(f"{'═' * 60}")

    t0 = time.time()

    # 1. Load
    coord, labels, normals = load_segmented_cloud(input_path, use_gt)
    N = len(coord)
    print(f"  Points: {N:,}")

    n_trunk = (labels == TRUNK_CLASS).sum()
    n_branch = (labels == BRANCH_CLASS).sum()
    n_pole = (labels == POLE_CLASS).sum()
    print(f"  Trunk: {n_trunk:,}  Branch: {n_branch:,}  Pole: {n_pole:,}")

    # 2. Extract tree points only (trunk + branch)
    tree_mask = (labels == TRUNK_CLASS) | (labels == BRANCH_CLASS)
    tree_coord = coord[tree_mask]

    if len(tree_coord) < 100:
        print(f"  ERROR: Too few tree points ({len(tree_coord)}). Skipping.")
        return None

    # 3. Skeleton extraction
    print(f"  Extracting skeleton ({n_seeds} seeds)...")
    skel_nodes, skel_edges, branches = extract_skeleton(
        tree_coord, n_seeds=n_seeds, k_nn=k_nn,
        max_edge_len=max_edge_len, min_branch_len=0.02
    )

    if skel_nodes is None or len(branches) == 0:
        print(f"  WARNING: Skeleton extraction failed.")
        return None

    print(f"  Skeleton: {len(skel_nodes)} nodes, {len(skel_edges)} edges, "
          f"{len(branches)} branch segments")

    # 4. Feature extraction
    print(f"  Computing branch features...")
    features = compute_branch_features(skel_nodes, branches, coord, labels)
    print(f"  Extracted features for {len(features)} branches")

    if len(features) == 0:
        print(f"  WARNING: No branch features extracted.")
        return None

    # Print feature summary
    angles = [f["angle_deg"] for f in features]
    diameters = [f["diameter_mm"] for f in features]
    lengths = [f["length_cm"] for f in features]
    print(f"  Angle range: {min(angles):.0f}°–{max(angles):.0f}°")
    print(f"  Diameter range: {min(diameters):.1f}–{max(diameters):.1f} mm")
    print(f"  Length range: {min(lengths):.1f}–{max(lengths):.1f} cm")

    # 5. Apply pruning rules
    print(f"  Applying pruning rules...")
    decisions = apply_pruning_rules(features)

    n_keep = sum(1 for d in decisions if d["decision"] == "keep")
    n_cut = sum(1 for d in decisions if d["decision"] == "cut")
    print(f"  Decisions: {n_keep} KEEP, {n_cut} CUT "
          f"({n_cut / max(len(decisions), 1) * 100:.0f}% removal)")

    # Print cut reasons
    cut_reasons = {}
    for d in decisions:
        if d["decision"] == "cut":
            for r in d["reasons"]:
                key = r.split("(")[0].strip()
                cut_reasons[key] = cut_reasons.get(key, 0) + 1
    if cut_reasons:
        print(f"  Cut reasons:")
        for reason, count in sorted(cut_reasons.items(), key=lambda x: -x[1]):
            print(f"    {reason}: {count}")

    # 6. Assign labels to full point cloud
    print(f"  Assigning pruning labels to point cloud...")
    pruning_labels, pruning_colors = assign_pruning_labels(
        coord, labels, skel_nodes, branches, decisions
    )

    # 7. Save outputs
    os.makedirs(output_dir, exist_ok=True)

    # Pruning map PLY
    prune_path = os.path.join(output_dir, f"{name}_pruning_map.ply")
    save_colored_ply(coord, pruning_colors, prune_path, normals)
    print(f"  Saved: {prune_path}")

    # Tree-only pruning map (no background)
    tree_full_mask = labels > 0
    if tree_full_mask.sum() > 0:
        tree_prune_path = os.path.join(output_dir, f"{name}_pruning_tree_only.ply")
        save_colored_ply(
            coord[tree_full_mask],
            pruning_colors[tree_full_mask],
            tree_prune_path,
            normals[tree_full_mask] if normals is not None else None
        )
        print(f"  Saved: {tree_prune_path}")

    # Skeleton PLY
    skel_path = os.path.join(output_dir, f"{name}_skeleton.ply")
    save_skeleton_ply(skel_nodes, skel_edges, skel_path)
    print(f"  Saved: {skel_path}")

    elapsed = time.time() - t0
    print(f"  Time: {elapsed:.1f}s")

    # Return report
    report = {
        "name": name,
        "total_points": N,
        "trunk_points": int(n_trunk),
        "branch_points": int(n_branch),
        "pole_points": int(n_pole),
        "skeleton_nodes": len(skel_nodes),
        "skeleton_edges": len(skel_edges),
        "total_branches": len(decisions),
        "keep_branches": n_keep,
        "cut_branches": n_cut,
        "removal_percentage": round(n_cut / max(len(decisions), 1) * 100, 1),
        "processing_time_s": round(elapsed, 1),
        "branch_details": [
            {k: v for k, v in d.items() if k != "node_indices"}
            for d in decisions
        ],
    }

    # Save JSON report
    report_path = os.path.join(output_dir, f"{name}_pruning_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved: {report_path}")

    return report


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Skeleton extraction + pruning decisions — Peren 2.0")
    ap.add_argument("--input", required=True,
                    help="Single file (.npy/.ply) or directory")
    ap.add_argument("--output", default="output/pruning_results/",
                    help="Output directory")
    ap.add_argument("--use-gt", action="store_true",
                    help="Use ground truth labels instead of predictions")
    ap.add_argument("--n-seeds", type=int, default=1000,
                    help="Number of skeleton seed points")
    ap.add_argument("--max-edge", type=float, default=0.05,
                    help="Maximum edge length in skeleton (meters)")
    args = ap.parse_args()

    print("=" * 60)
    print("  Peren 2.0 — Skeleton + Pruning Pipeline")
    print("=" * 60)

    # Find input files
    if os.path.isfile(args.input):
        files = [args.input]
    else:
        files = sorted(
            glob.glob(os.path.join(args.input, "*.npy")) +
            glob.glob(os.path.join(args.input, "*_pred.ply"))
        )

    if not files:
        print(f"  ERROR: No files found in {args.input}")
        return

    print(f"  Files: {len(files)}")
    print(f"  Mode: {'Ground Truth' if args.use_gt else 'Predictions'}")

    all_reports = []
    for f in files:
        try:
            report = process_one(
                f, args.output, use_gt=args.use_gt,
                n_seeds=args.n_seeds, max_edge_len=args.max_edge
            )
            if report:
                all_reports.append(report)
        except Exception as e:
            print(f"  ERROR on {f}: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Processed: {len(all_reports)} / {len(files)}")

    if all_reports:
        avg_branches = np.mean([r["total_branches"] for r in all_reports])
        avg_cut = np.mean([r["removal_percentage"] for r in all_reports])
        print(f"  Avg branches/tree: {avg_branches:.0f}")
        print(f"  Avg removal %: {avg_cut:.0f}%")

    # Save master report
    master_path = os.path.join(args.output, "pruning_summary.json")
    with open(master_path, "w") as f:
        json.dump(all_reports, f, indent=2)
    print(f"  Master report: {master_path}")

    print(f"\n  Output files per tree:")
    print(f"    *_pruning_map.ply        Full cloud: green=keep, red=cut")
    print(f"    *_pruning_tree_only.ply  Tree only (no background)")
    print(f"    *_skeleton.ply           Skeleton nodes")
    print(f"    *_pruning_report.json    Branch features + decisions")
    print(f"\n  Open PLY files in CloudCompare for visualization!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()