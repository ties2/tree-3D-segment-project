"""
extract_features.py
====================
Extracts per-branch geometric features from skeleton graphs.

For each branch segment (path between two branching points, or between
a branching point and a tip), computes:
  - branch_id: unique identifier
  - parent_id: ID of the parent branch (toward root)
  - order: topological depth from root (0=trunk, 1=primary scaffold, 2=secondary, etc.)
  - length_m: total path length along skeleton edges
  - diameter_m: estimated diameter from original point cloud density
  - angle_deg: angle between this branch and its parent at the junction
  - direction: classified as 'upward', 'horizontal', 'downward'
  - angle_from_vertical_deg: absolute angle from the vertical axis
  - tip_position: [x, y, z] of the branch endpoint
  - base_position: [x, y, z] of the branch start (junction point)
  - diameter_ratio: this branch's diameter / parent diameter

Output:
  - {name}_features.csv   → per-branch feature table
  - {name}_features.json  → same data as JSON (for downstream scripts)

Usage:
    python scripts/extract_features.py --config config/pipeline_config.yaml
    python scripts/extract_features.py --graph output/skeletons/depth_2_10_graph.graphml \\
           --pointcloud output/preprocessed/depth_2_10.ply \\
           --output output/features/
"""

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path
###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("extract_features")  # → logs to logs/skeletonize.log
log.info("Starting extract_features...")

import numpy as np

try:
    import networkx as nx
except ImportError:
    print("ERROR: networkx not installed. Run: pip install networkx")
    sys.exit(1)

try:
    import open3d as o3d
except ImportError:
    o3d = None

try:
    import yaml
except ImportError:
    yaml = None


def load_config(config_path: str) -> dict:
    if yaml is None:
        return {"paths": {"output_root": "output"}}
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_skeleton_graph(graph_path: str) -> nx.Graph:
    """
    Load a skeleton graph from GraphML or JSON format.
    Converts string-encoded positions back to numpy arrays.
    """
    ext = os.path.splitext(graph_path)[1].lower()

    if ext == ".graphml":
        G = nx.read_graphml(graph_path)
        # GraphML stores everything as strings — convert positions back
        for n in G.nodes:
            pos = G.nodes[n].get("pos", None)
            if pos is not None and isinstance(pos, str):
                # Parse "[x, y, z]" string
                try:
                    coords = [float(x.strip()) for x in pos.strip("[]").split(",")]
                    G.nodes[n]["pos"] = np.array(coords)
                except (ValueError, AttributeError):
                    pass
    elif ext == ".json":
        with open(graph_path, "r") as f:
            data = json.load(f)
        G = nx.node_link_graph(data)
        for n in G.nodes:
            pos = G.nodes[n].get("pos", None)
            if pos is not None and isinstance(pos, list):
                G.nodes[n]["pos"] = np.array(pos)
    else:
        raise ValueError(f"Unsupported graph format: {ext}")

    return G


def get_node_position(G: nx.Graph, node) -> np.ndarray | None:
    """Safely extract 3D position from a graph node."""
    pos = G.nodes[node].get("pos", None)
    if pos is None:
        return None
    if isinstance(pos, np.ndarray):
        return pos
    if isinstance(pos, (list, tuple)):
        return np.array(pos, dtype=float)
    if isinstance(pos, str):
        try:
            coords = [float(x.strip()) for x in pos.strip("[]").split(",")]
            return np.array(coords)
        except (ValueError, AttributeError):
            return None
    return None


def find_root(G: nx.Graph) -> int | None:
    """
    Find root node: the node with the lowest vertical coordinate (Y axis).
    For camera-frame point clouds, Y typically points downward, so the trunk
    base has the highest Y value. Adjust if your convention differs.
    """
    best_node = None
    best_y = float("inf")

    for n in G.nodes:
        pos = get_node_position(G, n)
        if pos is not None and len(pos) >= 2:
            # Assuming Y is vertical. Trunk base = lowest point.
            # In camera frame, lowest in scene = most positive Y (camera looks at tree).
            # We use minimum Y as default; flip if your convention differs.
            if pos[1] < best_y:
                best_y = pos[1]
                best_node = n

    return best_node


def decompose_into_branches(G: nx.Graph, root) -> list[dict]:
    """
    Decompose the skeleton graph into individual branch segments.

    A branch is a maximal path between:
      - Two branching points (degree > 2)
      - A branching point and a tip (degree == 1)
      - A branching point and the root

    Returns a list of branch dicts, each containing:
      - nodes: ordered list of node IDs from base to tip
      - base_node: first node (closest to root)
      - tip_node: last node (farthest from root)
      - parent_branch_id: ID of the parent branch (-1 for trunk)
      - order: topological depth
    """
    if root is None or root not in G.nodes:
        return []

    # BFS from root to establish parent-child relationships
    # and identify branch segments
    branches = []
    visited_edges = set()

    # Find branching points and tips
    branching_pts = {n for n in G.nodes if G.degree(n) > 2}
    tips = {n for n in G.nodes if G.degree(n) == 1}
    special = branching_pts | tips | {root}

    # BFS traversal from root
    # For each path between consecutive special nodes, create a branch
    queue = [(root, None, 0)]  # (node, parent_branch_id, order)
    node_to_branch = {}  # maps branching point → the branch that ends at it
    branch_id = 0

    visited_nodes = {root}

    while queue:
        start_node, parent_bid, order = queue.pop(0)

        # Explore each unvisited neighbor of this special node
        for neighbor in G.neighbors(start_node):
            edge_key = (min(start_node, neighbor), max(start_node, neighbor))
            if edge_key in visited_edges:
                continue

            # Walk along the path until we hit another special node
            path = [start_node, neighbor]
            visited_edges.add(edge_key)
            visited_nodes.add(neighbor)
            current = neighbor

            while current not in special or current == start_node:
                next_nodes = [
                    n for n in G.neighbors(current)
                    if (min(current, n), max(current, n)) not in visited_edges
                ]
                if not next_nodes:
                    break
                nxt = next_nodes[0]
                edge_key = (min(current, nxt), max(current, nxt))
                visited_edges.add(edge_key)
                visited_nodes.add(nxt)
                path.append(nxt)
                current = nxt

            end_node = path[-1]

            # Compute path length
            path_length = 0.0
            for i in range(len(path) - 1):
                p1 = get_node_position(G, path[i])
                p2 = get_node_position(G, path[i + 1])
                if p1 is not None and p2 is not None:
                    path_length += np.linalg.norm(p2 - p1)

            branch = {
                "branch_id": branch_id,
                "parent_branch_id": parent_bid if parent_bid is not None else -1,
                "order": order,
                "nodes": path,
                "base_node": start_node,
                "tip_node": end_node,
                "length_m": path_length,
            }
            branches.append(branch)
            node_to_branch[end_node] = branch_id

            # If end_node is a branching point, add it to the queue
            if end_node in branching_pts:
                queue.append((end_node, branch_id, order + 1))

            branch_id += 1

    return branches


def compute_branch_direction(G: nx.Graph, branch: dict) -> np.ndarray:
    """
    Compute the direction vector of a branch (from base to tip).
    Uses the first and last few nodes to get a stable direction.
    """
    nodes = branch["nodes"]
    if len(nodes) < 2:
        return np.array([0, 0, 0], dtype=float)

    # Use first ~20% and last ~20% of nodes for robust direction
    n_sample = max(1, len(nodes) // 5)
    base_nodes = nodes[:n_sample + 1]
    tip_nodes = nodes[-n_sample - 1:]

    base_positions = [get_node_position(G, n) for n in base_nodes]
    tip_positions = [get_node_position(G, n) for n in tip_nodes]

    base_positions = [p for p in base_positions if p is not None]
    tip_positions = [p for p in tip_positions if p is not None]

    if not base_positions or not tip_positions:
        return np.array([0, 0, 0], dtype=float)

    base_center = np.mean(base_positions, axis=0)
    tip_center = np.mean(tip_positions, axis=0)

    direction = tip_center - base_center
    norm = np.linalg.norm(direction)
    if norm > 1e-8:
        direction = direction / norm

    return direction


def compute_branch_angle(dir1: np.ndarray, dir2: np.ndarray) -> float:
    """Angle between two direction vectors in degrees."""
    if np.linalg.norm(dir1) < 1e-8 or np.linalg.norm(dir2) < 1e-8:
        return 0.0
    cos_angle = np.clip(np.dot(dir1, dir2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def estimate_branch_diameter(
    G: nx.Graph,
    branch: dict,
    pcd: o3d.geometry.PointCloud | None = None,
) -> float:
    """
    Estimate branch diameter at the base.

    Method: For each skeleton node near the branch base, find the mean
    distance from the original point cloud points to the skeleton line.
    This distance approximates the branch radius.

    If no point cloud is provided, returns 0.0.
    """
    if pcd is None or o3d is None:
        return 0.0

    nodes = branch["nodes"]
    if len(nodes) < 2:
        return 0.0

    # Use the first few nodes (near the base) for diameter estimation
    n_sample = min(5, len(nodes))
    base_skeleton_pts = []
    for n in nodes[:n_sample]:
        pos = get_node_position(G, n)
        if pos is not None:
            base_skeleton_pts.append(pos)

    if len(base_skeleton_pts) == 0:
        return 0.0

    base_center = np.mean(base_skeleton_pts, axis=0)

    # Find original point cloud points near this skeleton segment
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    search_radius = 0.03  # 3cm search radius

    [k, idx, dists] = pcd_tree.search_radius_vector_3d(base_center, search_radius)

    if k < 5:
        return 0.0

    # Distances from point cloud points to the skeleton center
    # approximate the branch radius
    distances = np.sqrt(np.array(dists))
    # Use median (robust to outliers) × 2 for diameter
    diameter = float(np.median(distances) * 2)

    return diameter


def classify_direction(direction: np.ndarray) -> str:
    """
    Classify branch growth direction based on its vertical component.

    Assumes Y-axis is vertical (camera frame convention).
    Adjust the axis index if your convention differs.
    """
    if np.linalg.norm(direction) < 1e-8:
        return "unknown"

    # Y component: negative Y = upward in typical camera frame
    # Adjust this based on your point cloud orientation!
    vert_component = direction[1]

    # Angle from vertical axis
    vertical = np.array([0, -1, 0])  # upward direction
    angle = compute_branch_angle(direction, vertical)

    if angle < 30:
        return "upward"
    elif angle > 120:
        return "downward"
    elif angle > 70:
        return "horizontal"
    else:
        return "oblique_up" if vert_component < 0 else "oblique_down"


def extract_features_single(
    graph_path: str,
    output_dir: str,
    pointcloud_path: str | None = None,
    verbose: bool = True,
) -> list[dict]:
    """
    Extract per-branch features from one skeleton graph.
    """
    if verbose:
        print(f"    Loading graph: {os.path.basename(graph_path)}")

    G = load_skeleton_graph(graph_path)

    if len(G.nodes) == 0:
        print(f"    ERROR: empty graph")
        return []

    # Load point cloud for diameter estimation
    pcd = None
    if pointcloud_path and o3d is not None and os.path.exists(pointcloud_path):
        pcd = o3d.io.read_point_cloud(pointcloud_path)
        if verbose:
            print(f"    Point cloud loaded: {len(pcd.points):,} points (for diameter estimation)")

    # Find root
    root = find_root(G)
    if root is None:
        print(f"    ERROR: could not find root node")
        return []
    if verbose:
        root_pos = get_node_position(G, root)
        print(f"    Root node: {root} at {root_pos}")

    # Decompose into branches
    branches = decompose_into_branches(G, root)
    if verbose:
        print(f"    Branches found: {len(branches)}")

    # Compute features for each branch
    features = []
    branch_directions = {}  # cache for parent angle computation

    for branch in branches:
        bid = branch["branch_id"]
        pid = branch["parent_branch_id"]

        # Direction vector
        direction = compute_branch_direction(G, branch)
        branch_directions[bid] = direction

        # Angle from vertical
        vertical = np.array([0, -1, 0])  # upward
        angle_from_vertical = compute_branch_angle(direction, vertical)

        # Angle from parent
        parent_angle = 0.0
        if pid >= 0 and pid in branch_directions:
            parent_dir = branch_directions[pid]
            parent_angle = compute_branch_angle(direction, parent_dir)

        # Diameter
        diameter = estimate_branch_diameter(G, branch, pcd)

        # Positions
        base_pos = get_node_position(G, branch["base_node"])
        tip_pos = get_node_position(G, branch["tip_node"])

        # Direction classification
        dir_class = classify_direction(direction)

        # Is tip lower than base? (pendant branch)
        tip_lower_than_base = False
        if base_pos is not None and tip_pos is not None:
            tip_lower_than_base = bool(tip_pos[1] > base_pos[1])  # Y increases downward

        feat = {
            "branch_id": bid,
            "parent_branch_id": pid,
            "order": branch["order"],
            "length_m": round(branch["length_m"], 4),
            "diameter_m": round(diameter, 4),
            "angle_from_parent_deg": round(parent_angle, 1),
            "angle_from_vertical_deg": round(angle_from_vertical, 1),
            "direction": dir_class,
            "direction_vector": direction.tolist(),
            "tip_lower_than_base": tip_lower_than_base,
            "base_position": base_pos.tolist() if base_pos is not None else [],
            "tip_position": tip_pos.tolist() if tip_pos is not None else [],
            "num_skeleton_nodes": len(branch["nodes"]),
        }
        features.append(feat)

    # Compute diameter ratios (requires a second pass)
    diameter_map = {f["branch_id"]: f["diameter_m"] for f in features}
    for feat in features:
        pid = feat["parent_branch_id"]
        parent_diam = diameter_map.get(pid, 0)
        if parent_diam > 0:
            feat["diameter_ratio"] = round(feat["diameter_m"] / parent_diam, 3)
        else:
            feat["diameter_ratio"] = 0.0

    # Save
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(graph_path))[0]
    basename = basename.replace("_graph", "")

    # CSV
    csv_path = os.path.join(output_dir, f"{basename}_features.csv")
    if features:
        fieldnames = [
            "branch_id", "parent_branch_id", "order", "length_m", "diameter_m",
            "diameter_ratio", "angle_from_parent_deg", "angle_from_vertical_deg",
            "direction", "tip_lower_than_base", "num_skeleton_nodes",
        ]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(features)
        if verbose:
            print(f"    Saved CSV: {csv_path}")

    # JSON (full data including positions)
    json_path = os.path.join(output_dir, f"{basename}_features.json")
    with open(json_path, "w") as f:
        json.dump(features, f, indent=2)
    if verbose:
        print(f"    Saved JSON: {json_path}")

    # Summary stats
    if verbose and features:
        orders = [f["order"] for f in features]
        lengths = [f["length_m"] for f in features]
        angles = [f["angle_from_vertical_deg"] for f in features]
        print(f"\n    Summary:")
        print(f"      Branches: {len(features)}")
        print(f"      Max order: {max(orders)}")
        print(f"      Length range: {min(lengths):.3f}–{max(lengths):.3f} m")
        print(f"      Angle range: {min(angles):.1f}°–{max(angles):.1f}°")

    return features


def run_batch(config: dict):
    """Process all skeleton graphs."""
    output_root = config["paths"]["output_root"]
    skeleton_dir = os.path.join(output_root, "skeletons")
    feature_dir = os.path.join(output_root, "features")
    preproc_dir = os.path.join(output_root, "preprocessed")

    # Find all graph files
    graph_files = sorted(
        glob.glob(os.path.join(skeleton_dir, "*_graph.graphml"))
        + glob.glob(os.path.join(skeleton_dir, "*_graph.json"))
    )

    print(f"Found {len(graph_files)} skeleton graphs")
    print(f"Output: {feature_dir}")
    print("=" * 60)

    all_features = {}
    for i, gpath in enumerate(graph_files):
        basename = os.path.basename(gpath).replace("_graph.graphml", "").replace("_graph.json", "")
        print(f"\n[{i+1}/{len(graph_files)}] {basename}")

        # Find corresponding point cloud
        pc_path = os.path.join(preproc_dir, f"{basename}.ply")
        if not os.path.exists(pc_path):
            pc_path = None

        features = extract_features_single(gpath, feature_dir, pc_path)
        all_features[basename] = features

    # Save combined report
    combined_path = os.path.join(output_root, "feature_extraction_report.json")
    summary = {
        name: {
            "num_branches": len(feats),
            "max_order": max((f["order"] for f in feats), default=0),
            "total_length_m": sum(f["length_m"] for f in feats),
        }
        for name, feats in all_features.items()
    }
    with open(combined_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Feature extraction complete. Reports in {feature_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Extract per-branch features from skeleton graphs"
    )
    parser.add_argument("--config", default="config/pipeline_config.yaml")
    parser.add_argument("--graph", help="Single graph file (.graphml or .json)")
    parser.add_argument("--pointcloud", help="Corresponding preprocessed .ply (for diameter)")
    parser.add_argument("--output", default="output/features/")

    args = parser.parse_args()

    if args.graph:
        features = extract_features_single(args.graph, args.output, args.pointcloud)
        print(f"\nExtracted {len(features)} branch features")
    else:
        config = load_config(args.config)
        run_batch(config)


if __name__ == "__main__":
    main()
