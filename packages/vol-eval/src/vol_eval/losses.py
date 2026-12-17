"""Patton QLIKE loss helpers (canonical implementation lives in ``vol_core``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from vol_core.qlike import patton_qlike

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["patton_qlike", "qlike_loss_matrix"]


def qlike_loss_matrix(
    y_true: np.ndarray, predictions: dict[str, np.ndarray], model_order: Sequence[str] | None = None
) -> tuple[list[str], np.ndarray]:
    names = list(model_order) if model_order is not None else list(predictions.keys())
    cols: list[np.ndarray] = []
    for name in names:
        if name not in predictions:
            raise KeyError(f"Missing predictions for model {name!r}")
        cols.append(patton_qlike(y_true, predictions[name]))
    return (names, np.column_stack(cols))
