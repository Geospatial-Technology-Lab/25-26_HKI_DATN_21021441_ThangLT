"""Scientific plotting, explainability (Grad-CAM/saliency & SHAP), and dynamic animations."""

from wildfire.viz.plots import (
    plot_benchmark_comparison,
    plot_spatial_split_map,
    plot_channel_saliency,
    plot_drl_saliency,
    plot_drl_training_curves,
    plot_prediction_panel,
)
from wildfire.viz.animations import (
    animate_uav_patrol,
    animate_fire_spread,
)

__all__ = [
    "plot_benchmark_comparison",
    "plot_spatial_split_map",
    "plot_channel_saliency",
    "plot_drl_saliency",
    "plot_drl_training_curves",
    "plot_prediction_panel",
    "animate_uav_patrol",
    "animate_fire_spread",
]
