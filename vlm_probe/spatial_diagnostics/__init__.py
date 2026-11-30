"""Spatial failure diagnostics and zero-shot region scoring."""

from .mechanism import decompose_pair_matrix, analyze_frozen_spatial_runs
from .quadrant_mitigation import relational_scores_from_regions, evaluate_geometric_upper_bound

__all__ = [
    "decompose_pair_matrix",
    "analyze_frozen_spatial_runs",
    "relational_scores_from_regions",
    "evaluate_geometric_upper_bound",
]
