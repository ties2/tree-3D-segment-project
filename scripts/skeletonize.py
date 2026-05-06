"""
skeletonize.py
==============
Extracts 1D curve skeletons from preprocessed pear tree point clouds
using Laplacian-Based Contraction (pc-skeletor library).

The skeleton is a graph (NetworkX) where:
  - Nodes = skeleton points (3D coordinates)
  - Edges = branch connections
  - Branching points = nodes with degree > 2
  - Tips = nodes with degree == 1
  - Root = lowest node (closest to ground)

Output per scan:
  - {name}_skeleton.ply          → skeleton point cloud
  - {name}_topology.ply          → skeleton as line set
  - {name}_graph.graphml         → NetworkX graph (for feature extraction)
  - {name}_skeleton_report.json  → quality metrics

Usage:
    # Process all preprocessed point clouds
    python scripts/skeletonize.py --config config/pipeline_config.yaml

    # Process a single file
    python scripts/skeletonize.py --input output/preprocessed/depth_2_10.ply --output output/skeletons/

    # Visualize skeleton overlaid on point cloud
    python scripts/skeletonize.py --input output/preprocessed/depth_2_10.ply --visualize

Dependencies:
    pip install pc-skeletor open3d networkx numpy
"""

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
import numpy as np
###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("skeletonize")  # → logs to logs/skeletonize.log
log.info("Starting skeletonize...")

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d not installed. Run: pip install open3d")
    sys.exit(1)

try:
    import networkx as nx
except ImportError:
    print("ERROR: networkx not installed. Run: pip install networkx")
    sys.exit(1)

try:
    import yaml
except ImportError:
    yaml = None

# ── pc-skeletor import ────────────────────────────────────────────
# pc-skeletor provides Laplacian-Based Contraction (LBC) for skeleton
# extraction. If unavailable, we fall back to a simpler MST-based method.
SKELETOR_AVAILABLE = False
try:
    from pc_skeletor import LBC
    SKELETOR_AVAILABLE = True
except ImportError:
    try:
        from pc_skeletor.laplacian import LBC
        SKELETOR_AVAILABLE = True
    except ImportError:
        pass

if not SKELETOR_AVAILABLE:
    print("WARNING: pc-skeletor not installed. Install it with:")
    print("  pip install pc-skeletor")
    print("Falling back to minimal MST-based skeletonization.")


def load_config(config_path: str) -> dict:
    if yaml is None:
        raise ImportError("PyYAML not installed.")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ── Default skeletonization parameters ────────────────────────────
DEFAULT_SKELETON_CONFIG = {
    # Laplacian-Based Contraction parameters
    "init_laplacian_scale": 100,
    "max_laplace_contraction_weight": 2048,
    "max_positional_weight": 2048,
    # Downsampling before skeletonization (meters). Set to 0 to skip.
    # If your preprocessed cloud is already 30k-150k points, set to 0.
    "downsample_before_m": 0.0,
    # Skeleton simplification: merge nodes closer than this distance
    "simplify_distance_m": 0.005,
    # Minimum branch length to keep (removes tiny spurious branches)
    "min_branch_length_m": 0.02,
}


@dataclass
class SkeletonReport:
    input_file: str = ""
    output_dir: str = ""
    status: str = "ok"
    input_points: int = 0
    skeleton_nodes: int = 0
    skeleton_edges: int = 0
    branching_points: int = 0
    tip_points: int = 0
    root_node: int = -1
    root_position: list = field(default_factory=list)
    total_skeleton_length_m: float = 0.0
    num_branches: int = 0
    processing_time_s: float = 0.0
    method: str = ""
    warnings: list = field(default_factory=list)


# ══════════════════════════════════════════════════════════════════
#  METHOD 1: pc-skeletor (Laplacian-Based Contraction) — preferred
# ══════════════════════════════════════════════════════════════════

def skeletonize_lbc(pcd: o3d.geometry.PointCloud, config: dict) -> tuple:
    """
    Extract skeleton using Laplacian-Based Contraction.

    Returns
    -------
    skeleton_pcd : o3d.geometry.PointCloud
        Skeleton points.
    skeleton_graph : nx.Graph
        NetworkX graph of the skeleton.
    topology : o3d.geometry.LineSet
        Visual line set of the skeleton.
    """
    sk_cfg = config.get("skeletonization", DEFAULT_SKELETON_CONFIG)

    # Optional pre-downsampling for very dense clouds
    ds = sk_cfg.get("downsample_before_m", 0)
    if ds > 0:
        pcd = pcd.voxel_down_sample(ds)

    # Configure LBC
    # lbc = LBC(
    #     point_cloud=pcd,
    #     init_laplacian_scale=sk_cfg.get("init_laplacian_scale", 100),
    #     max_laplace_contraction_weight=sk_cfg.get("max_laplace_contraction_weight", 2048),
    #     max_positional_weight=sk_cfg.get("max_positional_weight", 2048),
    # )
    lbc = LBC(
        point_cloud                    = pcd,
        init_contraction               = sk_cfg.get("init_contraction", 1.0),
        init_attraction                = sk_cfg.get("init_attraction", 0.5),
        max_contraction                = sk_cfg.get("max_contraction", 2048),
        max_attraction                 = sk_cfg.get("max_attraction", 1024),
        termination_ratio              = sk_cfg.get("termination_ratio", 0.003),
        max_iteration_steps            = sk_cfg.get("max_iteration_steps", 20),
        down_sample                    = sk_cfg.get("downsample_voxel", -1),
        filter_nb_neighbors            = sk_cfg.get("filter_nb_neighbors", 20),
        filter_std_ratio               = sk_cfg.get("filter_std_ratio", 2.0),
        verbose                        = True,
    )


    # Run contraction
    lbc.extract_skeleton()

    # Extract topology (graph)
    lbc.extract_topology()

    return lbc.skeleton, lbc.topology_graph, lbc.topology


# ══════════════════════════════════════════════════════════════════
#  METHOD 2: MST-based fallback (no pc-skeletor needed)
# ══════════════════════════════════════════════════════════════════
#
# def skeletonize_mst_fallback(pcd: o3d.geometry.PointCloud, config: dict) -> tuple:
#     """
#     Minimal skeleton extraction using farthest-point sampling + MST.
#
#     This is a simplified fallback when pc-skeletor is not available.
#     It produces a rougher skeleton but captures the main branch topology.
#
#     Steps:
#         1. Farthest-point sample the cloud to ~500-1000 seed points
#         2. Build a KNN graph on the seeds
#         3. Extract the minimum spanning tree
#         4. Prune short spurious branches
#     """
#     sk_cfg = config.get("skeletonization", DEFAULT_SKELETON_CONFIG)
#     points = np.asarray(pcd.points)
#     n_points = len(points)
#
#     # Step 1: Farthest-point sampling to get seed skeleton nodes
#     n_seeds = min(max(500, n_points // 100), 2000)
#     pcd_down = pcd.farthest_point_down_sample(n_seeds)
#     seeds = np.asarray(pcd_down.points)
#
#     # Step 2: Build KNN graph on seeds
#     from scipy.spatial import KDTree
#     tree = KDTree(seeds)
#     k = min(12, len(seeds) - 1)
#     dists, indices = tree.query(seeds, k=k + 1)  # +1 because first is self
#
#     G = nx.Graph()
#     for i in range(len(seeds)):
#         G.add_node(i, pos=seeds[i].tolist())
#         for j_idx in range(1, k + 1):  # skip self
#             j = indices[i, j_idx]
#             d = dists[i, j_idx]
#             if d < 0.05:  # max connection distance: 5cm
#                 G.add_edge(i, j, weight=d)
#
#     # Step 3: MST
#     if nx.is_connected(G):
#         mst = nx.minimum_spanning_tree(G)
#     else:
#         # Handle disconnected components — connect them
#         components = list(nx.connected_components(G))
#         mst = nx.Graph()
#         for comp in components:
#             subG = G.subgraph(comp)
#             if len(subG.edges) > 0:
#                 sub_mst = nx.minimum_spanning_tree(subG)
#                 mst = nx.compose(mst, sub_mst)
#             else:
#                 for n in comp:
#                     mst.add_node(n, **G.nodes[n])
#
#         # Connect components via nearest points
#         comp_list = list(nx.connected_components(mst))
#         while len(comp_list) > 1:
#             c1 = comp_list[0]
#             best_d, best_pair = float("inf"), None
#             for c2 in comp_list[1:]:
#                 for n1 in c1:
#                     p1 = seeds[n1]
#                     for n2 in c2:
#                         p2 = seeds[n2]
#                         d = np.linalg.norm(p1 - p2)
#                         if d < best_d:
#                             best_d = d
#                             best_pair = (n1, n2)
#             if best_pair:
#                 mst.add_edge(best_pair[0], best_pair[1], weight=best_d)
#             comp_list = list(nx.connected_components(mst))
#
#     # Copy node positions
#     for n in mst.nodes:
#         if "pos" not in mst.nodes[n] and n in G.nodes:
#             mst.nodes[n]["pos"] = G.nodes[n]["pos"]
#
#     # Step 4: Prune short branches (tips with total length < threshold)
#     min_len = sk_cfg.get("min_branch_length_m", 0.02)
#     pruned = True
#     while pruned:
#         pruned = False
#         tips = [n for n in mst.nodes if mst.degree(n) == 1]
#         for tip in tips:
#             # Walk from tip to nearest branching point
#             path_len = 0.0
#             current = tip
#             prev = None
#             while mst.degree(current) <= 2:
#                 neighbors = list(mst.neighbors(current))
#                 if len(neighbors) == 0:
#                     break
#
#                 # Pick the neighbor we haven't come from
#                 # nxt = neighbors[0]
#                 #update
#                 nxt = neighbors[0]
#                 if nxt == prev and len(neighbors) > 1:
#                     nxt = neighbors[1]
#                 elif nxt == prev:
#                     break
#                 if "pos" in mst.nodes[current] and "pos" in mst.nodes[nxt]:
#                     p1 = np.array(mst.nodes[current]["pos"])
#                     p2 = np.array(mst.nodes[nxt]["pos"])
#                     path_len += np.linalg.norm(p2 - p1)
#                 if mst.degree(current) == 1 and current != tip:
#                     break
#                 if mst.degree(nxt) > 2 or mst.degree(nxt) == 0:
#                     break
#                 prev = current
#                 current = nxt
#             if path_len < min_len and tip in mst.nodes:
#                 mst.remove_node(tip)
#                 pruned = True
#
#     # Build Open3D outputs
#     skeleton_points = []
#     node_mapping = {}
#     for i, n in enumerate(mst.nodes):
#         if "pos" in mst.nodes[n]:
#             skeleton_points.append(mst.nodes[n]["pos"])
#             node_mapping[n] = i
#
#     skeleton_pcd = o3d.geometry.PointCloud()
#     if skeleton_points:
#         skeleton_pcd.points = o3d.utility.Vector3dVector(np.array(skeleton_points))
#
#     # Build line set for visualization
#     lines = []
#     for u, v in mst.edges:
#         if u in node_mapping and v in node_mapping:
#             lines.append([node_mapping[u], node_mapping[v]])
#
#     topology = o3d.geometry.LineSet()
#     if skeleton_points and lines:
#         topology.points = o3d.utility.Vector3dVector(np.array(skeleton_points))
#         topology.lines = o3d.utility.Vector2iVector(np.array(lines))
#         # Color skeleton green
#         topology.colors = o3d.utility.Vector3dVector(
#             np.tile([0.2, 0.8, 0.2], (len(lines), 1))
#         )
#
#     return skeleton_pcd, mst, topology

def skeletonize_mst_fallback(pcd: o3d.geometry.PointCloud, config: dict) -> tuple:
    """
    Height-Stratified MST Skeleton — optimized for orchard trees.

    Instead of random/farthest-point sampling, divides the tree into
    horizontal Z-slices and finds cluster centers per slice.
    This naturally follows branch structure from ground to tips.
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    from sklearn.cluster import DBSCAN

    sk_cfg = config.get("skeletonization", DEFAULT_SKELETON_CONFIG)
    pts    = np.asarray(pcd.points)

    # Step 1: Voxel downsample for speed
    vox     = pcd.voxel_down_sample(0.01)
    pts_vox = np.asarray(vox.points)

    # Step 2: Height-stratified skeleton points
    # Y = height axis for ZED camera coordinate
    y       = pts_vox[:, 1]
    y_min, y_max = y.min(), y.max()
    n_layers = 120
    layer_h  = (y_max - y_min) / n_layers

    skeleton_pts = []
    for i in range(n_layers):
        lo   = y_min + i * layer_h
        hi   = lo + layer_h * 2.0        # 50% overlap
        mask = (y >= lo) & (y < hi)
        layer_pts = pts_vox[mask]
        if len(layer_pts) < 3:
            continue

        # DBSCAN in XZ plane — each branch = one cluster
        db     = DBSCAN(eps=0.12, min_samples=3).fit(layer_pts[:, [0, 2]])
        labels = db.labels_
        for lbl in set(labels):
            if lbl == -1:
                continue
            cluster = layer_pts[labels == lbl]
            skeleton_pts.append(cluster.mean(axis=0))

    if len(skeleton_pts) < 3:
        # Ultimate fallback — just use voxel centers
        skeleton_pts = pts_vox[
            np.random.choice(len(pts_vox), min(2000, len(pts_vox)), replace=False)
        ].tolist()

    skeleton_pts = np.array(skeleton_pts)

    # Step 3: KNN graph + MST
    tree        = cKDTree(skeleton_pts)
    k           = min(8, len(skeleton_pts) - 1)
    dists, inds = tree.query(skeleton_pts, k=k + 1)

    rows, cols_idx, data = [], [], []
    for i in range(len(skeleton_pts)):
        for ki in range(1, k + 1):
            j = inds[i, ki]
            d = dists[i, ki]
            if d < 0.25:                  # max edge 25cm
                rows.append(i)
                cols_idx.append(j)
                data.append(d)

    if len(rows) == 0:
        # Relax threshold
        for i in range(len(skeleton_pts)):
            for ki in range(1, min(4, k + 1)):
                rows.append(i)
                cols_idx.append(inds[i, ki])
                data.append(dists[i, ki])

    sparse = csr_matrix(
        (data, (rows, cols_idx)),
        shape=(len(skeleton_pts), len(skeleton_pts))
    )
    mst_sparse = minimum_spanning_tree(sparse)

    # Step 4: Build NetworkX graph with positions
    mst = nx.Graph()
    for i in range(len(skeleton_pts)):
        mst.add_node(i, pos=skeleton_pts[i].tolist())

    cx = mst_sparse.tocoo()
    for i, j, v in zip(cx.row, cx.col, cx.data):
        mst.add_edge(int(i), int(j), weight=float(v))

    # Step 5: Remove long edges (noise connections)
    long = [(u, v) for u, v in mst.edges()
            if np.linalg.norm(skeleton_pts[u] - skeleton_pts[v]) > 0.25]
    mst.remove_edges_from(long)

    # Step 6: Build Open3D outputs
    valid_nodes = list(mst.nodes)
    positions   = [mst.nodes[n]["pos"] for n in valid_nodes]
    node_map    = {n: i for i, n in enumerate(valid_nodes)}

    skel_pcd = o3d.geometry.PointCloud()
    topology = o3d.geometry.LineSet()

    if positions:
        pos_arr = np.array(positions)

        # Height-based coloring: red=trunk(low) → green=tips(high)
        y_n    = (pos_arr[:, 1] - pos_arr[:, 1].min())
        y_n   /= y_n.max() + 1e-8
        colors = np.zeros((len(pos_arr), 3))
        colors[:, 0] = 1 - y_n
        colors[:, 1] = y_n

        skel_pcd.points = o3d.utility.Vector3dVector(pos_arr)
        skel_pcd.colors = o3d.utility.Vector3dVector(colors)

        topology.points = o3d.utility.Vector3dVector(pos_arr)
        lines = [[node_map[u], node_map[v]] for u, v in mst.edges]
        if lines:
            topology.lines  = o3d.utility.Vector2iVector(np.array(lines))
            topology.colors = o3d.utility.Vector3dVector(
                np.tile([0.2, 0.8, 0.2], (len(lines), 1))
            )

    return skel_pcd, mst, topology


# ══════════════════════════════════════════════════════════════════
#  Graph analysis utilities
# ══════════════════════════════════════════════════════════════════

def analyze_skeleton_graph(G: nx.Graph) -> dict:
    """
    Compute topological statistics from the skeleton graph.
    """
    if len(G.nodes) == 0:
        return {"error": "empty graph"}

    # Identify node types
    branching = [n for n in G.nodes if G.degree(n) > 2]
    tips = [n for n in G.nodes if G.degree(n) == 1]
    regular = [n for n in G.nodes if G.degree(n) == 2]

    # Find root: node with lowest Y (or Z depending on orientation)
    # Convention: Y is vertical for camera-frame point clouds
    positions = {}
    for n in G.nodes:
        if "pos" in G.nodes[n]:
            positions[n] = np.array(G.nodes[n]["pos"])

    root = None
    if positions:
        # Try Y-axis first (typical for stereo cameras pointing horizontally)
        root = min(positions.keys(), key=lambda n: positions[n][1])

    # Total skeleton length
    total_length = 0.0
    for u, v in G.edges:
        if u in positions and v in positions:
            total_length += np.linalg.norm(positions[v] - positions[u])

    # Count branches (connected segments between branching points)
    # A branch = path from a branching point (or root) to either another
    # branching point or a tip
    n_branches = len(tips) + len(branching) - 1 if len(G.edges) > 0 else 0

    return {
        "num_nodes": len(G.nodes),
        "num_edges": len(G.edges),
        "branching_points": len(branching),
        "tip_points": len(tips),
        "regular_points": len(regular),
        "root_node": root,
        "root_position": positions[root].tolist() if root and root in positions else [],
        "total_skeleton_length_m": total_length,
        "num_branches_approx": n_branches,
    }


def find_root_node(G: nx.Graph) -> int | None:
    """
    Identify the root node (trunk base) as the node with the lowest
    vertical coordinate. Returns the node ID.
    """
    best_node = None
    best_y = float("inf")

    for n in G.nodes:
        pos = G.nodes[n].get("pos", None)
        if pos is not None:
            y = pos[1] if len(pos) > 1 else pos[0]
            if y < best_y:
                best_y = y
                best_node = n

    return best_node


# ══════════════════════════════════════════════════════════════════
#  Main processing functions
# ══════════════════════════════════════════════════════════════════

def skeletonize_single(
    input_path: str,
    output_dir: str,
    config: dict,
    verbose: bool = True,
) -> SkeletonReport:
    """
    Run skeletonization on a single preprocessed point cloud.
    """
    report = SkeletonReport(input_file=input_path, output_dir=output_dir)
    t_start = time.time()

    # Load point cloud
    if not os.path.exists(input_path):
        report.status = f"ERROR: file not found: {input_path}"
        return report

    pcd = o3d.io.read_point_cloud(input_path)
    report.input_points = len(pcd.points)

    if report.input_points == 0:
        report.status = "ERROR: empty point cloud"
        return report

    if report.input_points < 1000:
        report.warnings.append(
            f"Very few points ({report.input_points}). Skeleton may be poor."
        )

    if verbose:
        print(f"    Input: {report.input_points:,} points")

    # Run skeletonization
    try:
        # if SKELETOR_AVAILABLE:
        #     if verbose:
        #         print(f"    Method: Laplacian-Based Contraction (pc-skeletor)")
        #     skeleton_pcd, skeleton_graph, topology = skeletonize_lbc(pcd, config)
        #     report.method = "LBC (pc-skeletor)"
        #update
        if False:  # LBC disabled — causes segfault with open3d 0.17
            pass
        else:
            if verbose:
                print(f"    Method: MST fallback (install pc-skeletor for better results)")
            skeleton_pcd, skeleton_graph, topology = skeletonize_mst_fallback(pcd, config)
            report.method = "MST fallback"
    except Exception as e:
        report.status = f"ERROR during skeletonization: {str(e)}"
        if verbose:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()
        return report

    # Analyze graph
    stats = analyze_skeleton_graph(skeleton_graph)
    report.skeleton_nodes = stats.get("num_nodes", 0)
    report.skeleton_edges = stats.get("num_edges", 0)
    report.branching_points = stats.get("branching_points", 0)
    report.tip_points = stats.get("tip_points", 0)
    report.root_node = stats.get("root_node", -1)
    report.root_position = stats.get("root_position", [])
    report.total_skeleton_length_m = stats.get("total_skeleton_length_m", 0)
    report.num_branches = stats.get("num_branches_approx", 0)

    if report.skeleton_nodes == 0:
        report.status = "ERROR: skeleton extraction produced zero nodes"
        return report

    # Quality checks
    if report.branching_points == 0:
        report.warnings.append("No branching points found — skeleton is a single line")
    if report.total_skeleton_length_m < 0.1:
        report.warnings.append(f"Very short skeleton ({report.total_skeleton_length_m:.3f}m)")

    # Save outputs
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(input_path))[0]

    # 1. Skeleton point cloud
    skel_path = os.path.join(output_dir, f"{basename}_skeleton.ply")
    if len(skeleton_pcd.points) > 0:
        o3d.io.write_point_cloud(skel_path, skeleton_pcd)
    if verbose:
        print(f"    Skeleton points: {report.skeleton_nodes}")

    # 2. Topology (line set) for visualization
    topo_path = os.path.join(output_dir, f"{basename}_topology.ply")
    if topology is not None and len(topology.points) > 0:
        o3d.io.write_line_set(topo_path, topology)

    # 3. Graph (GraphML) for feature extraction
    graph_path = os.path.join(output_dir, f"{basename}_graph.graphml")
    # Convert numpy arrays to lists for serialization
    G_save = skeleton_graph.copy()
    for n in G_save.nodes:
        for key, val in G_save.nodes[n].items():
            if isinstance(val, np.ndarray):
                G_save.nodes[n][key] = val.tolist()
            elif isinstance(val, (list, tuple)):
                G_save.nodes[n][key] = str(val)
    for u, v in G_save.edges:
        for key, val in G_save.edges[u, v].items():
            if isinstance(val, np.ndarray):
                G_save.edges[u, v][key] = float(val) if val.ndim == 0 else str(val.tolist())
            elif isinstance(val, (np.floating, np.integer)):
                G_save.edges[u, v][key] = float(val)
    try:
        nx.write_graphml(G_save, graph_path)
    except Exception as e:
        report.warnings.append(f"Could not save GraphML: {e}")
        # Fallback: save as adjacency JSON
        graph_json_path = os.path.join(output_dir, f"{basename}_graph.json")
        graph_data = nx.node_link_data(skeleton_graph)
        # Convert numpy types
        def convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            elif isinstance(obj, (np.floating,)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(graph_json_path, "w") as f:
            json.dump(graph_data, f, indent=2, default=convert)

    # 4. Report
    report.processing_time_s = time.time() - t_start
    report_path = os.path.join(output_dir, f"{basename}_skeleton_report.json")
    with open(report_path, "w") as f:
        json.dump(asdict(report), f, indent=2)

    if verbose:
        print(f"    Branching points: {report.branching_points}")
        print(f"    Tips: {report.tip_points}")
        print(f"    Total length: {report.total_skeleton_length_m:.3f} m")
        print(f"    Branches: ~{report.num_branches}")
        print(f"    Time: {report.processing_time_s:.1f}s")
        if report.warnings:
            for w in report.warnings:
                print(f"    ⚠ {w}")

    return report


def visualize_skeleton(input_path: str, output_dir: str):
    """
    Open interactive 3D viewer showing the skeleton overlaid on the point cloud.
    """
    basename = os.path.splitext(os.path.basename(input_path))[0]

    pcd = o3d.io.read_point_cloud(input_path)
    # Make original cloud semi-transparent gray
    n_pts = len(pcd.points)
    pcd.colors = o3d.utility.Vector3dVector(
        np.tile([0.6, 0.6, 0.6], (n_pts, 1))
    )

    geometries = [pcd]

    # Load topology if available
    topo_path = os.path.join(output_dir, f"{basename}_topology.ply")
    if os.path.exists(topo_path):
        topo = o3d.io.read_line_set(topo_path)
        # Make skeleton lines bright green and thick
        n_lines = len(topo.lines)
        topo.colors = o3d.utility.Vector3dVector(
            np.tile([0.1, 0.9, 0.1], (n_lines, 1))
        )
        geometries.append(topo)

    # Load skeleton points if available
    skel_path = os.path.join(output_dir, f"{basename}_skeleton.ply")
    if os.path.exists(skel_path):
        skel = o3d.io.read_point_cloud(skel_path)
        n_skel = len(skel.points)
        skel.colors = o3d.utility.Vector3dVector(
            np.tile([1.0, 0.2, 0.2], (n_skel, 1))
        )
        geometries.append(skel)

    print(f"Opening viewer: point cloud (gray) + skeleton (green) + nodes (red)")
    print(f"Controls: left-drag=rotate, scroll=zoom, Q=quit")
    o3d.visualization.draw_geometries(
        geometries,
        window_name=f"Skeleton: {basename}",
        width=1200,
        height=800,
    )


def run_batch(config: dict):
    """Process all preprocessed point clouds."""
    output_root = config["paths"]["output_root"]
    preproc_dir = os.path.join(output_root, "preprocessed")
    skeleton_dir = os.path.join(output_root, "skeletons")

    ply_files = sorted(glob.glob(os.path.join(preproc_dir, "*.ply")))
    print(f"Found {len(ply_files)} preprocessed point clouds")
    print(f"Output: {skeleton_dir}")
    print("=" * 60)

    reports = []
    for i, ply_path in enumerate(ply_files):
        basename = os.path.basename(ply_path)
        print(f"\n[{i+1}/{len(ply_files)}] {basename}")
        report = skeletonize_single(ply_path, skeleton_dir, config)
        reports.append(asdict(report))

    # Summary
    ok = sum(1 for r in reports if r["status"] == "ok")
    print(f"\n{'=' * 60}")
    print(f"Batch complete: {ok}/{len(reports)} successful")

    if ok > 0:
        avg_nodes = np.mean([r["skeleton_nodes"] for r in reports if r["status"] == "ok"])
        avg_branches = np.mean([r["num_branches"] for r in reports if r["status"] == "ok"])
        print(f"Average skeleton nodes: {avg_nodes:.0f}")
        print(f"Average branches: {avg_branches:.0f}")

    # Save batch report
    batch_report_path = os.path.join(output_root, "skeletonization_report.json")
    with open(batch_report_path, "w") as f:
        json.dump(reports, f, indent=2)
    print(f"Report: {batch_report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract 1D curve skeleton from pear tree point clouds"
    )
    parser.add_argument("--config", default="config/pipeline_config.yaml")
    parser.add_argument("--input", help="Single .ply file to skeletonize")
    parser.add_argument("--output", default="output/skeletons/", help="Output directory")
    parser.add_argument("--visualize", action="store_true", help="Open 3D viewer after processing")

    args = parser.parse_args()

    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        config = {"paths": {"output_root": "output"}, "skeletonization": DEFAULT_SKELETON_CONFIG}

    if args.input:
        report = skeletonize_single(args.input, args.output, config)
        print(f"\nStatus: {report.status}")
        if args.visualize:
            visualize_skeleton(args.input, args.output)
    else:
        run_batch(config)


if __name__ == "__main__":
    main()
