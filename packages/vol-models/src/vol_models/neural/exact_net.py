"""Compatibility facade for AnchoredNewsVolatilityNet architecture and training.

Implementation lives in focused modules:
  * :mod:`vol_models.neural.layers`   — PLR, SwiGLU, decayed cross-attention, TabM head
  * :mod:`vol_models.neural.anchored` — anchored architecture, config, QLIKE losses
  * :mod:`vol_models.neural.training` — embargoed multi-seed trainer and diagnostics
"""

from __future__ import annotations

from vol_models.neural.anchored import AnchoredNewsVolatilityNet as AnchoredNewsVolatilityNet
from vol_models.neural.anchored import NeuralVolConfig as NeuralVolConfig
from vol_models.neural.anchored import patton_qlike_member_loss as patton_qlike_member_loss
from vol_models.neural.anchored import qlike_from_predictions as qlike_from_predictions
from vol_models.neural.layers import (
    ContinuousTimeNewsCrossAttention as ContinuousTimeNewsCrossAttention,
)
from vol_models.neural.layers import PeriodicNumericalEmbedding as PeriodicNumericalEmbedding
from vol_models.neural.layers import SwiGLUBlock as SwiGLUBlock
from vol_models.neural.layers import TabMMiniHead as TabMMiniHead
from vol_models.neural.training import FittedAnchoredEnsembleFold as FittedAnchoredEnsembleFold
from vol_models.neural.training import SeedTrainingDiagnostics as SeedTrainingDiagnostics
from vol_models.neural.training import build_adamw_param_groups as build_adamw_param_groups
from vol_models.neural.training import fit_embargoed_multiseed_fold as fit_embargoed_multiseed_fold
