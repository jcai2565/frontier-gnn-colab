"""VLM frontier scoring for graph-based navigation (CS224W project).

Camera views -> VLM view scores -> per-node, per-heading memory on the GPU ->
``vlm_goal`` graph layer + node features for an RL/GNN policy.
"""

from .memory import NodeHeadingMemory
from .pipeline import VLMFrontierPipeline, policy_node_features
from .scorers import CameraObservation, ClaudeScorer, GoalSpec, ViewScore, ViewScorer

__all__ = [
    "CameraObservation",
    "ClaudeScorer",
    "GoalSpec",
    "NodeHeadingMemory",
    "VLMFrontierPipeline",
    "ViewScore",
    "ViewScorer",
    "policy_node_features",
]
