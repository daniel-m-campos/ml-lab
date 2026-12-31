"""A study module that exposes a stage, for the command line's tests."""

from __future__ import annotations

from tests import factored

stage = factored.stage(name="cli screen", factors=(factored.jitter, factored.skip))
