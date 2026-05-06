"""
segment_trunk_branch.py
========================
Simple 2-class segmentation: TRUNK (red) vs BRANCHES (green)

Uses the skeleton graph to classify each point:
  - Trunk = the thickest continuous path from root to top (order 0)
  - Branch_v2 = everything else

Usage:
    python scripts/segment_trunk_branch.py \
        --pointcloud /path/to/preprocessed/frame_00090.ply \
        --graph ./output/skeletons/frame_00090_graph.graphml \
        --output ./output/segmentation/

    # With visualization
    python scripts/segment_trunk_branch.py \
        --pointcloud /path/to/preprocessed/frame_00090.ply \
        --graph ./output/skeletons/frame_00090_graph.graphml \
        --output ./output/segmentation/ \
        --visualize
"""

import argparse
import json
import os
import sys
import numpy as np
###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("segment_trunk_branch")  # → logs to logs/skeletonize.log
log.info("Starting segment_trunk_branch...")
try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d not installed")
    sys.exit(1)

try:
    import networkx as nx
except ImportError:
    print("ERROR: networkx not installed")
    sys.exit(1)

from scipy.spatial import KDTree


def load_graph(graph_path):
    """Load skeleton graph from graphml or json."""
    ext = os.path.splitext(graph_path)[1].lower()
    if ext == ".graphml":
        G = nx.read_graphml(graph_path)
    elif ext == ".json":
        with open(graph_path) as f:
            G = nx.node_link_graph(json.load(f))
    else:
        raise ValueError(f"Unknown format: {ext}")

    # Convert string positions back to arrays
    for n in G.nodes:
        pos = G.nodes[n].get("pos", None)
        if pos is not None and isinstance(pos, str):
            try:
                coords = [float(x.strip()) for x in pos.strip("[]").split(",")]
                G.nodes[n]["pos"] = np.array(coords)
            except:
                pass
        elif isinstance(pos, list):
            G.nodes[n]["pos"] = np.array(pos)
    return G


def get_pos(G, node):
    """Get 3D position of a node."""
    pos = G.nodes[node].get("pos", None)
    if pos is None:
        return None
    if isinstance(pos, np.ndarray):
        return pos
    if isinstance(pos, (list, tuple)):
        return np.array(pos, dtype=float)
    if isinstance(pos, str):
        try:
            return np.array([float(x) for x in pos.strip("[]").split(",")])
        except:
            return None
    return None


def find_trunk_path(G):
    """
    Find the trunk: longest path from the lowest node (root) upward.

    Strategy:
    1. Find root = node with lowest Y (or highest Y depending on orientation)
    2. Find all tips (degree=1)
    3. Trunk = longest shortest-path from root to any tip
    4. All nodes on this path = trunk
    """
    # Get all node positions
    positions = {}
    for n in G.nodes:
        p = get_pos(G, n)
        if p is not None:
            positions[n] = p

    if not positions:
        return set()

    # Root = lowest point (most negative Y, or most positive Y)
    # Try both and pick the one that gives longer trunk
    all_y = [p[1] for p in positions.values()]
    y_min_node = min(positions.keys(), key=lambda n: positions[n][1])
    y_max_node = max(positions.keys(), key=lambda n: positions[n][1])

    # Tips = degree 1 nodes
    tips = [n for n in G.nodes if G.degree(n) == 1]
    if not tips:
        return set()

    best_trunk = set()

    for root_candidate in [y_min_node, y_max_node]:
        try:
            # Find longest path from root to any tip
            longest_path = []
            longest_length = 0

            for tip in tips:
                if tip == root_candidate:
                    continue
                try:
                    path = nx.shortest_path(G, root_candidate, tip)
                    # Compute path length in 3D
                    path_len = 0
                    for i in range(len(path) - 1):
                        p1 = get_pos(G, path[i])
                        p2 = get_pos(G, path[i + 1])
                        if p1 is not None and p2 is not None:
                            path_len += np.linalg.norm(p2 - p1)
                    if path_len > longest_length:
                        longest_length = path_len
                        longest_path = path
                except nx.NetworkXNoPath:
                    continue

            if len(longest_path) > len(best_trunk):
                best_trunk = set(longest_path)
        except:
            continue

    return best_trunk


def estimate_radius_per_node(G, pcd, search_radius=0.02):
    """
    Estimate the radius (thickness) at each skeleton node
    by measuring distance from nearby point cloud points to the skeleton.
    """
    points = np.asarray(pcd.points)
    pcd_tree = KDTree(points)
    radii = {}

    for n in G.nodes:
        pos = get_pos(G, n)
        if pos is None:
            radii[n] = 0.0
            continue

        indices = pcd_tree.query_ball_point(pos, search_radius)
        if len(indices) < 3:
            radii[n] = 0.0
            continue

        nearby_pts = points[indices]
        dists = np.linalg.norm(nearby_pts - pos, axis=1)
        radii[n] = float(np.median(dists))

    return radii


def segment_points(pcd, G, trunk_nodes, radii=None):
    """
    Assign each point cloud point to trunk (0) or branch (1).

    Method:
    1. Build KDTree of all skeleton node positions
    2. For each point, find nearest skeleton node
    3. If that node is in trunk_nodes → label 0 (trunk)
    4. Otherwise → label 1 (branch)
    """
    points = np.asarray(pcd.points)
    n_pts = len(points)

    # Collect skeleton positions and their trunk/branch status
    skel_positions = []
    skel_is_trunk = []
    skel_nodes = []

    for n in G.nodes:
        pos = get_pos(G, n)
        if pos is not None:
            skel_positions.append(pos)
            skel_is_trunk.append(n in trunk_nodes)
            skel_nodes.append(n)

    if not skel_positions:
        return np.ones(n_pts, dtype=np.int32)  # all branch

    skel_arr = np.array(skel_positions)
    skel_tree = KDTree(skel_arr)

    # For each point, find nearest skeleton node
    dists, indices = skel_tree.query(points, k=1)

    labels = np.ones(n_pts, dtype=np.int32)  # default: branch (1)

    for i in range(n_pts):
        nearest_idx = indices[i]
        if skel_is_trunk[nearest_idx]:
            # Also check: trunk points should be near the skeleton
            # (far-away points assigned to trunk are probably branches)
            if radii:
                node = skel_nodes[nearest_idx]
                r = radii.get(node, 0.01)
                if dists[i] < max(r * 3, 0.03):  # within 3x radius
                    labels[i] = 0  # trunk
            else:
                if dists[i] < 0.03:  # within 3cm
                    labels[i] = 0  # trunk

    return labels


def colorize_and_save(pcd, labels, output_path, visualize=False):
    """
    Color the point cloud:
      Label 0 (trunk)  → RED    (0.85, 0.15, 0.15)
      Label 1 (branch) → GREEN  (0.15, 0.75, 0.15)
    """
    n_pts = len(labels)
    colors = np.zeros((n_pts, 3))

    trunk_mask = labels == 0
    branch_mask = labels == 1

    colors[trunk_mask] = [0.85, 0.15, 0.15]   # RED = trunk
    colors[branch_mask] = [0.15, 0.75, 0.15]  # GREEN = branch

    pcd.colors = o3d.utility.Vector3dVector(colors)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    o3d.io.write_point_cloud(output_path, pcd)

    n_trunk = trunk_mask.sum()
    n_branch = branch_mask.sum()
    print(f"\n  Results:")
    print(f"    Trunk:    {n_trunk:>8,} points ({n_trunk/n_pts*100:.1f}%)")
    print(f"    Branch_v2:   {n_branch:>8,} points ({n_branch/n_pts*100:.1f}%)")
    print(f"    Saved:    {output_path}")

    if visualize:
        print("  Opening 3D viewer (RED=trunk, GREEN=branch)...")
        o3d.visualization.draw_geometries(
            [pcd],
            window_name="Trunk (RED) vs Branch_v2 (GREEN)",
            width=1200, height=800,
        )

    return {"trunk": int(n_trunk), "branch": int(n_branch)}


def main():
    parser = argparse.ArgumentParser(
        description="2-class segmentation: trunk vs branches"
    )
    parser.add_argument("--pointcloud", required=True, help="Preprocessed .ply")
    parser.add_argument("--graph", required=True, help="Skeleton graph (.graphml or .json)")
    parser.add_argument("--output", default="./output/segmentation/")
    parser.add_argument("--visualize", action="store_true")

    args = parser.parse_args()

    print("=" * 50)
    print("  2-CLASS SEGMENTATION: Trunk vs Branch_v2")
    print("=" * 50)

    # Load
    print(f"\n  Loading point cloud: {os.path.basename(args.pointcloud)}")
    pcd = o3d.io.read_point_cloud(args.pointcloud)
    print(f"  Points: {len(pcd.points):,}")

    print(f"  Loading skeleton graph: {os.path.basename(args.graph)}")
    G = load_graph(args.graph)
    print(f"  Skeleton nodes: {len(G.nodes)}, edges: {len(G.edges)}")

    # Find trunk
    print(f"\n  Finding trunk path...")
    trunk_nodes = find_trunk_path(G)
    print(f"  Trunk nodes: {len(trunk_nodes)} / {len(G.nodes)}")

    # Estimate radii for better assignment
    print(f"  Estimating branch radii...")
    radii = estimate_radius_per_node(G, pcd)

    # Segment
    print(f"  Segmenting points...")
    labels = segment_points(pcd, G, trunk_nodes, radii)

    # Save
    basename = os.path.splitext(os.path.basename(args.pointcloud))[0]
    output_path = os.path.join(args.output, f"{basename}_segmented.ply")

    stats = colorize_and_save(pcd, labels, output_path, args.visualize)

    # Also save labels as .npy for PTv3 training
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals) if pcd.has_normals() else np.zeros_like(points)
    training_data = np.column_stack([points, normals, labels.reshape(-1, 1)])
    npy_path = os.path.join(args.output, f"{basename}_labels.npy")
    np.save(npy_path, training_data.astype(np.float32))
    print(f"    Labels:   {npy_path} (shape: {training_data.shape})")
    print(f"\n  Done! Open {output_path} in CloudCompare.")


if __name__ == "__main__":
    main()