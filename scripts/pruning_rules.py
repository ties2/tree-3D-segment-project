"""
pruning_rules.py
================
Applies agronomic pruning rules to branch features and generates
3D color-coded pruning maps.

Rules are derived from peer-reviewed agronomic literature for pear trees:
  - MSU Extension: 60° crotch angle optimal for fruit production
  - WSU (Musacchi): 30% diameter rule; 45° optimal for Bartlett pear
  - PSU (Schupp): < 40° from vertical = too strong → remove
  - Wikifarmer: > 60° from vertical → remove
  - Clemson HGIC: < 45° crotch angle → remove
  - General: water sprouts, downward, crossing → remove

Each rule is configurable with thresholds. A branch is flagged for
cutting if ANY rule triggers. The output includes:
  - Per-branch cut/keep decision with rule justification
  - Confidence score (how far the measurement is from the threshold)
  - 3D color-coded point cloud: GREEN=keep, RED=cut, WHITE=trunk

Usage:
    python scripts/pruning_rules.py --config config/pipeline_config.yaml
    python scripts/pruning_rules.py --features output/features/depth_2_10_features.json \\
           --pointcloud output/preprocessed/depth_2_10.ply \\
           --skeleton-graph output/skeletons/depth_2_10_graph.graphml \\
           --output output/pruning/

    # Visualize the pruning map
    python scripts/pruning_rules.py --features output/features/depth_2_10_features.json \\
           --pointcloud output/preprocessed/depth_2_10.ply \\
           --visualize
"""

import argparse
import csv
import glob
import json
import os
import sys
###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("pruning_rules")  # → logs to logs/skeletonize.log
log.info("Starting pruning_rules...")
from dataclasses import dataclass, field

import numpy as np

try:
    import open3d as o3d
except ImportError:
    o3d = None

try:
    import networkx as nx
except ImportError:
    nx = None

try:
    import yaml
except ImportError:
    yaml = None


def load_config(config_path: str) -> dict:
    if yaml is None:
        return {}
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════════
#  PRUNING RULES — derived from agronomic literature
# ══════════════════════════════════════════════════════════════════
#
#  Each rule is a function that takes a branch feature dict and
#  threshold config, returns (triggered: bool, reason: str, confidence: float)
#
#  Confidence = how far the measurement is from the threshold, normalized.
#  1.0 = clearly violates, 0.0 = right at the boundary.
# ══════════════════════════════════════════════════════════════════

DEFAULT_RULE_CONFIG = {
    # Rule 1: Narrow crotch angle (too upright)
    # Source: PSU Extension — branches < 40° from vertical are too vigorous
    # Source: Clemson HGIC — remove branches < 45° crotch angle from trunk
    "narrow_angle_threshold_deg": 40.0,

    # Rule 2: Oversized branch
    # Source: WSU (Musacchi) — branches > 30% trunk diameter should be removed
    "max_diameter_ratio": 0.30,

    # Rule 3: Water sprouts (near-vertical vigorous growth)
    # Source: All extension guides — remove vertical shoots through canopy
    "water_sprout_angle_from_vertical_deg": 20.0,
    "water_sprout_min_order": 1,  # only flag on non-trunk branches

    # Rule 4: Downward growing branches
    # Source: WSU (Musacchi) — pendant branches produce blind wood on pear
    # Source: PSU — branches > 140° from vertical are too weak
    "downward_angle_from_vertical_deg": 140.0,

    # Rule 5: Crossing / rubbing branches
    # Two branches whose base positions are within this distance AND
    # whose directions diverge by less than this angle are "crossing"
    "crossing_distance_m": 0.05,
    "crossing_angle_threshold_deg": 30.0,

    # Rule 6: Competing leader
    # A branch in the upper portion of the tree that rivals the central leader
    "competing_leader_height_fraction": 0.70,  # above 70% of tree height
    "competing_leader_min_diameter_ratio": 0.50,  # at least 50% of trunk diameter

    # Rule 7: Minimum branch length (too short = spur, keep it)
    # Branches shorter than this are assumed to be fruit spurs and kept.
    "min_branch_length_m": 0.03,

    # Maximum pruning: never remove more than this fraction of branches
    # Source: Wikifarmer — do not remove more than 25% of the tree per year
    "max_removal_fraction": 0.25,
}


def rule_narrow_angle(feat: dict, cfg: dict) -> tuple:
    """
    Rule 1: Branch_v2 angle too narrow (< threshold from vertical).
    These branches form weak crotches and grow too vigorously.
    """
    threshold = cfg.get("narrow_angle_threshold_deg", 40.0)
    angle = feat.get("angle_from_vertical_deg", 90.0)

    if feat.get("order", 0) == 0:
        return False, "", 0.0  # never flag the trunk

    if angle < threshold:
        confidence = 1.0 - (angle / threshold)
        return True, f"Narrow angle: {angle:.1f}° from vertical (threshold: {threshold}°)", confidence

    return False, "", 0.0


def rule_oversized(feat: dict, cfg: dict) -> tuple:
    """
    Rule 2: Branch_v2 diameter exceeds threshold fraction of parent/trunk.
    Large branches shade the interior and reduce fruit quality.
    """
    threshold = cfg.get("max_diameter_ratio", 0.30)
    ratio = feat.get("diameter_ratio", 0.0)

    if feat.get("order", 0) == 0:
        return False, "", 0.0
    if ratio <= 0:
        return False, "", 0.0  # no diameter data

    if ratio > threshold:
        confidence = min(1.0, (ratio - threshold) / threshold)
        return True, f"Oversized: diameter ratio {ratio:.2f} (threshold: {threshold})", confidence

    return False, "", 0.0


def rule_water_sprout(feat: dict, cfg: dict) -> tuple:
    """
    Rule 3: Water sprout — near-vertical vigorous shoot.
    These grow straight up through the canopy and produce no fruit.
    """
    threshold = cfg.get("water_sprout_angle_from_vertical_deg", 20.0)
    min_order = cfg.get("water_sprout_min_order", 1)
    angle = feat.get("angle_from_vertical_deg", 90.0)

    if feat.get("order", 0) < min_order:
        return False, "", 0.0

    if angle < threshold:
        confidence = 1.0 - (angle / threshold)
        return True, f"Water sprout: {angle:.1f}° from vertical (threshold: {threshold}°)", confidence

    return False, "", 0.0


def rule_downward(feat: dict, cfg: dict) -> tuple:
    """
    Rule 4: Downward-growing branch.
    Pendant branches on pear trees produce blind wood and weak fruit.
    """
    threshold = cfg.get("downward_angle_from_vertical_deg", 140.0)
    angle = feat.get("angle_from_vertical_deg", 90.0)

    if feat.get("order", 0) == 0:
        return False, "", 0.0

    if angle > threshold:
        confidence = min(1.0, (angle - threshold) / (180 - threshold))
        return True, f"Downward: {angle:.1f}° from vertical (threshold: {threshold}°)", confidence

    # Also check explicit tip-lower-than-base flag
    if feat.get("tip_lower_than_base", False) and feat.get("direction", "") == "downward":
        return True, "Pendant branch: tip lower than base", 0.7

    return False, "", 0.0


def rule_crossing(feat: dict, all_features: list, cfg: dict) -> tuple:
    """
    Rule 5: Crossing or rubbing branches.
    When two branches are very close and nearly parallel, the weaker one
    (shorter or thinner) should be removed.
    """
    dist_thresh = cfg.get("crossing_distance_m", 0.05)
    angle_thresh = cfg.get("crossing_angle_threshold_deg", 30.0)

    if feat.get("order", 0) == 0:
        return False, "", 0.0

    base = feat.get("base_position", [])
    direction = feat.get("direction_vector", [])
    if not base or not direction:
        return False, "", 0.0

    base = np.array(base)
    direction = np.array(direction)

    for other in all_features:
        if other["branch_id"] == feat["branch_id"]:
            continue
        if other.get("order", 0) == 0:
            continue

        other_base = other.get("base_position", [])
        other_dir = other.get("direction_vector", [])
        if not other_base or not other_dir:
            continue

        other_base = np.array(other_base)
        other_dir = np.array(other_dir)

        # Check proximity
        dist = np.linalg.norm(base - other_base)
        if dist > dist_thresh:
            continue

        # Check angle between directions
        if np.linalg.norm(direction) > 1e-8 and np.linalg.norm(other_dir) > 1e-8:
            cos_angle = np.clip(np.dot(direction, other_dir), -1.0, 1.0)
            angle = np.degrees(np.arccos(abs(cos_angle)))
            if angle < angle_thresh:
                # This branch is crossing with another. Flag the weaker one.
                this_strength = feat.get("diameter_m", 0) * feat.get("length_m", 0)
                other_strength = other.get("diameter_m", 0) * other.get("length_m", 0)
                if this_strength <= other_strength:
                    confidence = 1.0 - (angle / angle_thresh)
                    return True, f"Crossing with branch {other['branch_id']} (dist: {dist:.3f}m, angle: {angle:.1f}°)", confidence

    return False, "", 0.0


def rule_competing_leader(feat: dict, all_features: list, cfg: dict) -> tuple:
    """
    Rule 6: Competing leader — a branch in the upper canopy that
    rivals the central leader in size.
    """
    height_frac = cfg.get("competing_leader_height_fraction", 0.70)
    min_ratio = cfg.get("competing_leader_min_diameter_ratio", 0.50)

    if feat.get("order", 0) == 0:
        return False, "", 0.0

    # Find tree height range from all branch positions
    all_y = []
    for f in all_features:
        bp = f.get("base_position", [])
        tp = f.get("tip_position", [])
        if bp and len(bp) >= 2:
            all_y.append(bp[1])
        if tp and len(tp) >= 2:
            all_y.append(tp[1])

    if not all_y:
        return False, "", 0.0

    y_min, y_max = min(all_y), max(all_y)
    tree_height = y_max - y_min
    if tree_height < 0.1:
        return False, "", 0.0

    # Check if this branch is in the upper portion
    base_y = feat.get("base_position", [0, 0, 0])[1] if feat.get("base_position") else 0
    relative_height = (base_y - y_min) / tree_height

    # In camera frame, lower Y = higher in the tree (camera looks at tree)
    # Adjust based on your convention. Here we assume higher Y = lower in scene.
    # If Y increases downward: relative_height close to 0 = top of tree
    # This needs to match your point cloud orientation.
    in_upper = relative_height < (1.0 - height_frac)

    if in_upper:
        ratio = feat.get("diameter_ratio", 0)
        if ratio > min_ratio:
            confidence = min(1.0, (ratio - min_ratio) / min_ratio)
            return True, f"Competing leader: height={relative_height:.2f}, diameter ratio={ratio:.2f}", confidence

    return False, "", 0.0


# ══════════════════════════════════════════════════════════════════
#  Rule engine: apply all rules and generate decisions
# ══════════════════════════════════════════════════════════════════

ALL_RULES = [
    ("narrow_angle", rule_narrow_angle),
    ("oversized", rule_oversized),
    ("water_sprout", rule_water_sprout),
    ("downward", rule_downward),
]

# These rules need access to all features (for comparison)
COMPARATIVE_RULES = [
    ("crossing", rule_crossing),
    ("competing_leader", rule_competing_leader),
]


def apply_rules(features: list, cfg: dict = None) -> list:
    """
    Apply all pruning rules to a list of branch features.

    Returns the features list with added fields:
      - decision: "cut" or "keep"
      - rules_triggered: list of (rule_name, reason, confidence)
      - max_confidence: highest confidence among triggered rules
    """
    if cfg is None:
        cfg = DEFAULT_RULE_CONFIG

    for feat in features:
        triggered = []

        # Skip very short branches (likely fruit spurs — keep them)
        min_len = cfg.get("min_branch_length_m", 0.03)
        if feat.get("length_m", 0) < min_len and feat.get("order", 0) > 1:
            feat["decision"] = "keep"
            feat["decision_reason"] = "Short spur (below min_branch_length)"
            feat["rules_triggered"] = []
            feat["max_confidence"] = 0.0
            continue

        # Apply individual rules
        for rule_name, rule_fn in ALL_RULES:
            fired, reason, confidence = rule_fn(feat, cfg)
            if fired:
                triggered.append({
                    "rule": rule_name,
                    "reason": reason,
                    "confidence": round(confidence, 3),
                })

        # Apply comparative rules
        for rule_name, rule_fn in COMPARATIVE_RULES:
            fired, reason, confidence = rule_fn(feat, features, cfg)
            if fired:
                triggered.append({
                    "rule": rule_name,
                    "reason": reason,
                    "confidence": round(confidence, 3),
                })

        # Decision
        feat["rules_triggered"] = triggered
        feat["max_confidence"] = max((t["confidence"] for t in triggered), default=0.0)
        feat["decision"] = "cut" if len(triggered) > 0 else "keep"

        # Primary reason
        if triggered:
            best = max(triggered, key=lambda t: t["confidence"])
            feat["decision_reason"] = best["reason"]
        else:
            feat["decision_reason"] = "No pruning rules violated"

    # Apply max removal constraint
    max_frac = cfg.get("max_removal_fraction", 0.25)
    non_trunk = [f for f in features if f.get("order", 0) > 0]
    cut_branches = sorted(
        [f for f in non_trunk if f["decision"] == "cut"],
        key=lambda f: f["max_confidence"],
        reverse=True,
    )
    max_cuts = int(len(non_trunk) * max_frac)

    if len(cut_branches) > max_cuts:
        # Keep only the highest-confidence cuts
        to_spare = cut_branches[max_cuts:]
        for f in to_spare:
            f["decision"] = "keep"
            f["decision_reason"] = f"Spared by max removal limit ({max_frac*100:.0f}%)"

    return features


# ══════════════════════════════════════════════════════════════════
#  3D Visualization: color-coded pruning map
# ══════════════════════════════════════════════════════════════════

def generate_pruning_map(
    pointcloud_path: str,
    features: list,
    graph_path: str | None,
    output_path: str,
    visualize: bool = False,
):
    """
    Generate a 3D color-coded point cloud:
      - WHITE  = trunk (order 0)
      - GREEN  = keep branches
      - RED    = cut branches
      - YELLOW = uncertain (close to threshold)

    Method: For each point in the cloud, find the nearest skeleton node,
    determine which branch it belongs to, and color accordingly.
    """
    if o3d is None:
        print("    open3d required for 3D visualization")
        return

    pcd = o3d.io.read_point_cloud(pointcloud_path)
    points = np.asarray(pcd.points)
    n_pts = len(points)

    if n_pts == 0:
        print("    Empty point cloud")
        return

    # Build a mapping from skeleton nodes to branch decisions
    # We need the skeleton graph to map points to branches
    node_decision = {}  # node_id → (decision, order)

    if graph_path and os.path.exists(graph_path):
        from extract_features import load_skeleton_graph, get_node_position
        G = load_skeleton_graph(graph_path)

        # Map each branch's skeleton nodes to its decision
        for feat in features:
            decision = feat.get("decision", "keep")
            order = feat.get("order", 0)
            # We need the branch nodes — stored in the original decomposition
            # Since we don't have them here, use base/tip positions as proxies
            node_decision[feat["branch_id"]] = (decision, order)

        # Build KD-tree of skeleton node positions
        skel_positions = []
        skel_branch_ids = []

        # Simple approach: for each feature, associate base and tip positions
        for feat in features:
            bp = feat.get("base_position", [])
            tp = feat.get("tip_position", [])
            bid = feat["branch_id"]

            if bp and len(bp) == 3:
                skel_positions.append(bp)
                skel_branch_ids.append(bid)
            if tp and len(tp) == 3:
                skel_positions.append(tp)
                skel_branch_ids.append(bid)

        if skel_positions:
            from scipy.spatial import KDTree
            skel_tree = KDTree(np.array(skel_positions))

            # For each point, find nearest skeleton position
            _, indices = skel_tree.query(points, k=1)
            point_branch_ids = [skel_branch_ids[i] for i in indices]
        else:
            point_branch_ids = [0] * n_pts
    else:
        point_branch_ids = [0] * n_pts

    # Assign colors
    colors = np.ones((n_pts, 3)) * 0.8  # default: light gray

    # Color definitions
    COLOR_TRUNK = np.array([0.95, 0.95, 0.95])  # white
    COLOR_KEEP = np.array([0.15, 0.75, 0.15])    # green
    COLOR_CUT = np.array([0.85, 0.15, 0.15])     # red
    COLOR_UNCERTAIN = np.array([0.9, 0.85, 0.2])  # yellow

    decision_map = {f["branch_id"]: f for f in features}

    for i, bid in enumerate(point_branch_ids):
        feat = decision_map.get(bid, None)
        if feat is None:
            colors[i] = COLOR_TRUNK
            continue

        order = feat.get("order", 0)
        decision = feat.get("decision", "keep")
        confidence = feat.get("max_confidence", 0)

        if order == 0:
            colors[i] = COLOR_TRUNK
        elif decision == "cut":
            if confidence > 0.5:
                colors[i] = COLOR_CUT
            else:
                colors[i] = COLOR_UNCERTAIN  # low confidence cut
        else:
            colors[i] = COLOR_KEEP

    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Save
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    o3d.io.write_point_cloud(output_path, pcd)
    print(f"    Pruning map saved: {output_path}")

    # Visualize
    if visualize:
        print(f"    Opening 3D viewer (WHITE=trunk, GREEN=keep, RED=cut, YELLOW=uncertain)")
        o3d.visualization.draw_geometries(
            [pcd],
            window_name="Pruning Map",
            width=1200,
            height=800,
        )


# ══════════════════════════════════════════════════════════════════
#  Report generation
# ══════════════════════════════════════════════════════════════════

def generate_report(features: list, output_dir: str, basename: str):
    """Generate summary report of pruning decisions."""

    non_trunk = [f for f in features if f.get("order", 0) > 0]
    cut = [f for f in non_trunk if f["decision"] == "cut"]
    keep = [f for f in non_trunk if f["decision"] == "keep"]

    report = {
        "summary": {
            "total_branches": len(non_trunk),
            "cut": len(cut),
            "keep": len(keep),
            "removal_percentage": round(len(cut) / max(len(non_trunk), 1) * 100, 1),
        },
        "rules_triggered": {},
        "cut_branches": [],
        "keep_branches": [],
    }

    # Count rule triggers
    rule_counts = {}
    for f in cut:
        for rt in f.get("rules_triggered", []):
            rule = rt["rule"]
            rule_counts[rule] = rule_counts.get(rule, 0) + 1
    report["rules_triggered"] = rule_counts

    # Branch_v2 details
    for f in cut:
        report["cut_branches"].append({
            "branch_id": f["branch_id"],
            "order": f["order"],
            "length_m": f["length_m"],
            "angle_from_vertical_deg": f["angle_from_vertical_deg"],
            "reason": f["decision_reason"],
            "confidence": f["max_confidence"],
        })

    for f in keep:
        report["keep_branches"].append({
            "branch_id": f["branch_id"],
            "order": f["order"],
            "length_m": f["length_m"],
            "angle_from_vertical_deg": f["angle_from_vertical_deg"],
        })

    # Save
    report_path = os.path.join(output_dir, f"{basename}_pruning_report.json")
    with open(report_path, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"    Report: {report_path}")

    # CSV summary
    csv_path = os.path.join(output_dir, f"{basename}_pruning_decisions.csv")
    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=[
            "branch_id", "order", "length_m", "diameter_m", "diameter_ratio",
            "angle_from_vertical_deg", "direction", "decision", "decision_reason",
            "max_confidence",
        ], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(features)
    print(f"    Decisions CSV: {csv_path}")

    # Print summary
    print(f"\n    ╔══════════════════════════════════════╗")
    print(f"    ║  PRUNING RECOMMENDATION SUMMARY      ║")
    print(f"    ╠══════════════════════════════════════╣")
    print(f"    ║  Total branches:  {len(non_trunk):>4}               ║")
    print(f"    ║  Cut:             {len(cut):>4}  ({len(cut)/max(len(non_trunk),1)*100:>5.1f}%)      ║")
    print(f"    ║  Keep:            {len(keep):>4}  ({len(keep)/max(len(non_trunk),1)*100:>5.1f}%)      ║")
    print(f"    ╠══════════════════════════════════════╣")
    for rule, count in sorted(rule_counts.items(), key=lambda x: -x[1]):
        print(f"    ║  {rule:<22} {count:>3} triggers  ║")
    print(f"    ╚══════════════════════════════════════╝")


# ══════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════

def process_single(
    features_path: str,
    output_dir: str,
    pointcloud_path: str | None = None,
    graph_path: str | None = None,
    rule_config: dict = None,
    visualize: bool = False,
):
    """Process a single tree's features through the rule engine."""

    with open(features_path, "r") as f:
        features = json.load(f)

    if not features:
        print("    No features to process")
        return

    basename = os.path.basename(features_path).replace("_features.json", "")
    print(f"    Processing {basename}: {len(features)} branches")

    # Apply rules
    cfg = rule_config or DEFAULT_RULE_CONFIG
    features = apply_rules(features, cfg)

    # Generate report
    os.makedirs(output_dir, exist_ok=True)
    generate_report(features, output_dir, basename)

    # Generate 3D pruning map if point cloud available
    if pointcloud_path and os.path.exists(pointcloud_path):
        map_path = os.path.join(output_dir, f"{basename}_pruning_map.ply")
        generate_pruning_map(pointcloud_path, features, graph_path, map_path, visualize)
    elif visualize:
        print("    Cannot visualize: no point cloud path provided")


def run_batch(config: dict):
    """Process all feature files."""
    output_root = config["paths"]["output_root"]
    feature_dir = os.path.join(output_root, "features")
    pruning_dir = os.path.join(output_root, "pruning")
    preproc_dir = os.path.join(output_root, "preprocessed")
    skeleton_dir = os.path.join(output_root, "skeletons")

    feature_files = sorted(glob.glob(os.path.join(feature_dir, "*_features.json")))
    print(f"Found {len(feature_files)} feature files")
    print(f"Output: {pruning_dir}")
    print("=" * 60)

    rule_cfg = config.get("pruning_rules", DEFAULT_RULE_CONFIG)

    for i, fpath in enumerate(feature_files):
        basename = os.path.basename(fpath).replace("_features.json", "")
        print(f"\n[{i+1}/{len(feature_files)}] {basename}")

        pc_path = os.path.join(preproc_dir, f"{basename}.ply")
        if not os.path.exists(pc_path):
            pc_path = None

        graph_path = os.path.join(skeleton_dir, f"{basename}_graph.graphml")
        if not os.path.exists(graph_path):
            graph_path = os.path.join(skeleton_dir, f"{basename}_graph.json")
        if not os.path.exists(graph_path):
            graph_path = None

        process_single(fpath, pruning_dir, pc_path, graph_path, rule_cfg)

    print(f"\n{'=' * 60}")
    print(f"Pruning analysis complete. Results in {pruning_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Apply agronomic pruning rules to branch features"
    )
    parser.add_argument("--config", default="config/pipeline_config.yaml")
    parser.add_argument("--features", help="Single features .json file")
    parser.add_argument("--pointcloud", help="Preprocessed .ply for 3D map")
    parser.add_argument("--skeleton-graph", help="Skeleton graph for point-branch mapping")
    parser.add_argument("--output", default="output/pruning/")
    parser.add_argument("--visualize", action="store_true")

    args = parser.parse_args()

    if args.features:
        process_single(
            args.features, args.output,
            args.pointcloud, args.skeleton_graph,
            visualize=args.visualize,
        )
    else:
        config = load_config(args.config)
        run_batch(config)


if __name__ == "__main__":
    main()
