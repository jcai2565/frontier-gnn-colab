"""
Golden Gait Navigation Graph — GPU-accelerated navigation graph generation and frontier detection.

Usage:
    from nav_graph import NavigationGraphBuilder, NavGraphConfig, NavGraphResult
    builder = NavigationGraphBuilder()
    result = builder.build_from_occupancy_grid(grid, resolution=0.05)
"""

from nav_graph.core.config import NavGraphConfig, FrontierConfig, ExplorationConfig, ElevationMapConfig
from nav_graph.core.graph_result import NavGraphResult
from nav_graph.core.graph_builder import NavigationGraphBuilder
from nav_graph.core.graph_layer import (
    ComputeLayer,
    ExternalLayer,
    GraphLayer,
    GraphContext,
    GraphLayerRegistry,
    MergePolicy,
    OutputMergePolicy,
)
from nav_graph.core.exploration import ExplorationLayer
from nav_graph.core import graph_ops
from nav_graph.core.graph_ops import ShortestPathSolver

__all__ = [
    "NavigationGraphBuilder",
    "NavGraphConfig",
    "NavGraphResult",
    "FrontierConfig",
    "ExplorationConfig",
    "ElevationMapConfig",
    "ComputeLayer",
    "ExternalLayer",
    "GraphLayer",
    "GraphContext",
    "GraphLayerRegistry",
    "MergePolicy",
    "OutputMergePolicy",
    "ExplorationLayer",
    "ShortestPathSolver",
    "graph_ops",
]
