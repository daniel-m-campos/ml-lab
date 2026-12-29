"""A study module that exposes a batch, for the command line's tests."""

from __future__ import annotations

from tests import factored

batch = factored.batch(name="cli screen", factors=(factored.jitter, factored.skip))
