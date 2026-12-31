"""A study module whose stage crosses a pipeline's factor with a scorer's, for the
command line's tests."""

from __future__ import annotations

from tests import factored, ruled

stage = ruled.stage(name="cli rules", factors=(factored.jitter, ruled.threshold))
