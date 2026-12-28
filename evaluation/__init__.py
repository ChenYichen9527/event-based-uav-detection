"""Shared, versioned detection evaluation. No training/inference dependencies."""
from .standard_detection import Evaluator, evaluate_scores, match_centers, PROTOCOL

__all__ = ["Evaluator", "evaluate_scores", "match_centers", "PROTOCOL"]
