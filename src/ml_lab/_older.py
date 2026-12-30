"""The warning the older analysis path gives.

Before stages, a study compared pipelines with ``factorial``, ``effects``,
``leave_one_out`` and the paired comparisons. They keep working in 0.4.0, where
each call warns and names what replaces it, and go in ``REMOVED``.
"""

from __future__ import annotations

import warnings

REMOVED = "0.5.0"


def older(name: str, instead: str):
    """Warn that ``name`` goes in ``REMOVED``, at the line that called it."""
    warnings.warn(
        f"{name} is the older analysis path and goes in {REMOVED}; {instead}",
        DeprecationWarning,
        stacklevel=3,
    )
