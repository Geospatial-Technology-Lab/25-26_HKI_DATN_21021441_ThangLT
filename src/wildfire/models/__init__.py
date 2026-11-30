"""Models package: spatial backbones, ResUNet segmentation, LightGBM baseline, and 4 core DRL agents."""

from wildfire.models.backbones import CBAMBlock, SpatialEncoder, CNNIntrinsicCuriosity
from wildfire.models.segmentation import LightweightResUNet, FocalDiceLoss
from wildfire.models.tabular import LightGBMFireModel
from wildfire.models.drl import (
    BaseDRLAgent,
    PPOAgent,
    DiscreteSACAgent,
    A3CAgent,
    DuelingDoubleDQNAgent,
    build_drl_agent,
)

__all__ = [
    "CBAMBlock",
    "SpatialEncoder",
    "CNNIntrinsicCuriosity",
    "LightweightResUNet",
    "FocalDiceLoss",
    "LightGBMFireModel",
    "BaseDRLAgent",
    "PPOAgent",
    "DiscreteSACAgent",
    "A3CAgent",
    "DuelingDoubleDQNAgent",
    "build_drl_agent",
]
