"""Stages: a design registered before its treatments, read once, on one growing record.

A study works on one set of folds: a dataset and the blocks its evaluation's split
cuts it into, whatever the scorer. Everything tried on them is a factor with named
levels, and every set of treatments is a stage. A stage is registered before any of
its treatments is scored: its question, its design, the response that decides, the
rule of the read and what that rule can detect. ``lab run`` then fits and scores its
pipelines like any others, and ``read`` reads them once, by the registered rule.

The record is the ledger's own. A treatment is a pipeline under an evaluation, so its
absolute levels are its declared fields (a depth of 6, not "high"), and coding against
a reference happens when a stage is read. Three event types are added:
``factor_registered``,
``stage_registered`` and ``read_recorded``. Looking at scores before the read is not
prevented; reads are counted and the count is reported.

The package is four modules, each resting on the ones before it: ``declared`` (a
factor, a stage and its treatments), ``registered`` (the stage on the record),
``reading`` (the one read, and the scores and series described after it) and
``checks`` (what follows a read). Everything public is imported here.

Examples
--------
>>> stage = Stage(  # doctest: +SKIP
...     name="screen", question="does any capacity knob help?",
...     evaluation=walk_forward, reference=ridge,
...     factors=(Factor("alpha", low=ridge_low, high=ridge_high),
...              Factor("lagged", options=(ridge_lagged,))),
...     deciding="pnl", spread=0.4, effects=(0.3, 0.6))
>>> register(ledger, stage)  # doctest: +SKIP
>>> result = read(ledger, stage)  # after lab run  # doctest: +SKIP
>>> result.read.outcome  # doctest: +SKIP
'nominated on all days'
"""

from __future__ import annotations

from ml_lab.stages.checks import (
    HELD_BACK,
    SPLITS,
    TAIL_DRAWS,
    Carried,
    Fitted,
    Forward,
    HeldBack,
    SameRecipe,
    carried,
    check_evaluation,
    checked,
    fitted,
    forward,
    forwarded,
    held_back,
    plan_check,
    same_recipe,
)
from ml_lab.stages.declared import Factor, Response, Stage, Treatment, scoring_id
from ml_lab.stages.reading import (
    EXPLORED,
    EXPLORED_NOTHING,
    Anchor,
    Anchored,
    StageRead,
    anchors,
    read,
    recorded,
    run_scores,
    series,
)
from ml_lab.stages.registered import (
    FOLDS,
    PESSIMISTIC,
    Status,
    absolute,
    looks,
    power_statement,
    register,
    registration,
    seed_spread,
    settle,
)

__all__ = [
    "Factor",
    "Response",
    "Stage",
    "Treatment",
    "scoring_id",
    "FOLDS",
    "PESSIMISTIC",
    "Status",
    "absolute",
    "looks",
    "power_statement",
    "register",
    "registration",
    "seed_spread",
    "settle",
    "Anchor",
    "Anchored",
    "EXPLORED",
    "EXPLORED_NOTHING",
    "StageRead",
    "anchors",
    "read",
    "recorded",
    "run_scores",
    "series",
    "Carried",
    "Fitted",
    "Forward",
    "HELD_BACK",
    "HeldBack",
    "SPLITS",
    "SameRecipe",
    "TAIL_DRAWS",
    "carried",
    "check_evaluation",
    "checked",
    "fitted",
    "forward",
    "forwarded",
    "held_back",
    "plan_check",
    "same_recipe",
]
