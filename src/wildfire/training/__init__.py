"""Training, Optuna tuning, checkpoint loading, and spatial-test evaluation."""

from wildfire.training.trainer import (
    train_segmentation_model,
    train_tabular_model,
    train_drl_model,
    export_unet_to_onnx,
    load_trained_models,
)
from wildfire.training.evaluator import (
    find_optimal_threshold,
    compute_binary_metrics,
    evaluate_all_models,
    evaluate_patrol_kpis,
)

__all__ = [
    "train_segmentation_model",
    "train_tabular_model",
    "train_drl_model",
    "export_unet_to_onnx",
    "load_trained_models",
    "find_optimal_threshold",
    "compute_binary_metrics",
    "evaluate_all_models",
    "evaluate_patrol_kpis",
]
