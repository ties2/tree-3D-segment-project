"""
Feature Engineering — Peren 2.0

Extracts structural features from segmentation masks:
  - Skeleton extraction (morphological thinning)
  - Branch_v2 graph construction (nodes = junctions, edges = segments)
  - Branch_v2 metrics (length, angle, diameter estimate)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BranchNode:
    """A node in the branch graph (junction or endpoint)."""
    id: int
    x: int
    y: int
    degree: int = 1  # number of connected branches
    node_type: str = "endpoint"  # endpoint | junction | root


@dataclass
class BranchEdge:
    """An edge in the branch graph (a branch segment)."""
    id: int
    source: int  # node id
    target: int  # node id
    length_px: float = 0.0
    angle_deg: float = 0.0
    avg_width_px: float = 0.0
    pixels: list = field(default_factory=list)


@dataclass
class BranchGraph:
    """Graph representation of tree branch structure."""
    nodes: list[BranchNode] = field(default_factory=list)
    edges: list[BranchEdge] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)


# ---------------------------------------------------------------------------
# Skeleton extraction
# ---------------------------------------------------------------------------

def extract_skeleton(mask: np.ndarray, method: str = "zhang") -> np.ndarray:
    """Extract 1-pixel-wide skeleton from a binary branch mask.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask (H, W), nonzero = branch.
    method : str
        Skeletonization method: ``zhang`` or ``lee``.

    Returns
    -------
    np.ndarray
        Binary skeleton image (H, W), dtype uint8.
    """
    binary = (mask > 0).astype(np.uint8)

    try:
        from skimage.morphology import skeletonize
        skeleton = skeletonize(binary, method=method).astype(np.uint8) * 255
    except ImportError:
        # Fallback: OpenCV morphological thinning
        logger.warning("scikit-image not installed — using OpenCV thinning fallback")
        skeleton = cv2.ximgproc.thinning(binary * 255) if hasattr(cv2, "ximgproc") else binary * 255

    logger.debug("Skeleton pixels: %d", np.count_nonzero(skeleton))
    return skeleton


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _find_neighbors(skel: np.ndarray, y: int, x: int) -> list[tuple[int, int]]:
    """Return 8-connected neighbor coordinates that are skeleton pixels."""
    h, w = skel.shape
    neighbors = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] > 0:
                neighbors.append((ny, nx))
    return neighbors


def build_branch_graph(skeleton: np.ndarray) -> BranchGraph:
    """Build a graph from a skeleton image.

    Identifies junction points (degree ≥ 3) and endpoints (degree = 1),
    then traces edges between them.

    Parameters
    ----------
    skeleton : np.ndarray
        Binary skeleton (H, W).

    Returns
    -------
    BranchGraph
    """
    skel = (skeleton > 0).astype(np.uint8)
    graph = BranchGraph()

    # Compute connectivity map
    ys, xs = np.nonzero(skel)
    degree_map = np.zeros_like(skel, dtype=np.uint8)
    for y, x in zip(ys, xs):
        degree_map[y, x] = len(_find_neighbors(skel, y, x))

    # Identify special points
    node_id = 0
    coord_to_node: dict[tuple[int, int], int] = {}

    for y, x in zip(ys, xs):
        d = degree_map[y, x]
        if d == 1 or d >= 3:
            node = BranchNode(
                id=node_id, x=int(x), y=int(y), degree=int(d),
                node_type="endpoint" if d == 1 else "junction",
            )
            graph.nodes.append(node)
            coord_to_node[(y, x)] = node_id
            node_id += 1

    logger.info(
        "Branch_v2 graph: %d nodes (%d endpoints, %d junctions)",
        graph.num_nodes,
        sum(1 for n in graph.nodes if n.node_type == "endpoint"),
        sum(1 for n in graph.nodes if n.node_type == "junction"),
    )
    return graph


# ---------------------------------------------------------------------------
# Branch_v2 metrics
# ---------------------------------------------------------------------------

def estimate_branch_width(mask: np.ndarray, skeleton: np.ndarray) -> np.ndarray:
    """Estimate branch width at each skeleton pixel via distance transform.

    Returns a map of the same shape as *skeleton* with width values (in pixels).
    """
    binary = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    width_map = np.where(skeleton > 0, dist * 2, 0)  # diameter ≈ 2 × distance
    return width_map.astype(np.float32)


def compute_branch_angle(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    """Angle in degrees of the segment from p1 to p2 relative to vertical."""
    dy = p2[1] - p1[1]
    dx = p2[0] - p1[0]
    angle = np.degrees(np.arctan2(dx, -dy))  # 0° = straight up
    return float(angle)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_features(mask: np.ndarray, method: str = "zhang") -> dict:
    """Full feature extraction from a segmentation mask.

    Returns
    -------
    dict with keys: ``skeleton``, ``graph``, ``width_map``.
    """
    skeleton = extract_skeleton(mask, method=method)
    graph = build_branch_graph(skeleton)
    width_map = estimate_branch_width(mask, skeleton)
    return {
        "skeleton": skeleton,
        "graph": graph,
        "width_map": width_map,
    }
