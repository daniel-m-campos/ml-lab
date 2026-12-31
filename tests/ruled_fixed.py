"""The metrics of ``tests/ruled.py`` in a module of their own: a scorer that takes
them has other code than the one it corrects, under the same evaluation ids."""

from __future__ import annotations

import numpy as np


def totals(series: np.ndarray) -> dict[str, float]:
    return {"net": float(series[:, 1].mean()), "traded": float(series[:, 2].mean())}
