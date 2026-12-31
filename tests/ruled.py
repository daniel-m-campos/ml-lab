"""A scorer with rules of its own, on the planted world of ``tests/factored.py``.

A row is traded when its prediction is past ``threshold`` in size and among the
``limit`` largest of its date, and a trade pays the target in the prediction's
direction less ``cost``. A trade is worth its cost only when the prediction is
large, so a higher threshold and a lower limit both earn more, and the two overlap:
each drops the trades the other would have dropped.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ml_lab import designs
from ml_lab.dataset import Dataset, Range
from ml_lab.experiment import Evaluation, Scorer
from ml_lab.splits import ContiguousKFold
from ml_lab.stages import Factor, Stage
from tests import clockless, drifting, factored


@dataclasses.dataclass(frozen=True)
class Rules:
    threshold: float = 0.1
    limit: int = 30
    cost: float = 0.3


def by_date(
    pred: np.ndarray, dataset: Dataset, rows: Range, rules: Rules
) -> np.ndarray:
    """One row per date: the date as days, what its trades earned and their count."""
    p = pred.reshape(-1, drifting.PER)
    y = dataset.column("y", rows).reshape(-1, drifting.PER)
    size = np.abs(p)
    rank = (-size).argsort(axis=1).argsort(axis=1)
    taken = (size > rules.threshold) & (rank < rules.limit)
    earned = ((np.sign(p) * y - rules.cost) * taken).sum(axis=1)
    assert dataset.ts is not None
    dates = dataset.ts[rows[0] : rows[1]].reshape(-1, drifting.PER)[:, 0]
    day = dates.astype("datetime64[D]").astype(np.float64)
    return np.column_stack([day, earned, taken.sum(axis=1)])


def by_row(pred: np.ndarray, dataset: Dataset, rows: Range, rules: Rules) -> np.ndarray:
    """One row per row: what its trade earned, zero when it was not traded."""
    y = dataset.column("y", rows)
    return (np.sign(pred) * y - rules.cost) * (np.abs(pred) > rules.threshold)


def per_row(series: np.ndarray) -> dict[str, float]:
    return {"net": float(series.mean())}


def totals(series: np.ndarray) -> dict[str, float]:
    return {"net": float(series[:, 1].mean()), "traded": float(series[:, 2].mean())}


scorer = Scorer(
    by_date,
    totals,
    {"net": "max", "traded": "max"},
    ("day", "net", "traded"),
    unit="day",
)
evaluation = Evaluation(
    "factored", factored.evaluation.split, scorer, Rules(), name="ruled"
)
threshold = Factor("threshold", scorer_field="threshold", centre=0.1, step=0.05)
limit = Factor("limit", scorer_field="limit", centre=30, step=15, integer=True)


def stage(**fields) -> Stage:
    base = Stage(
        name="rules",
        question="does a higher threshold earn more, at every jitter and limit?",
        evaluation=evaluation,
        reference=factored.reference,
        factors=(factored.jitter, threshold, limit),
        deciding="net",
        spread=0.3,
        effects=(0.3, 1.0),
        seeds=(1, 2),
        seeded=factored.seeded,
        terms="interactions",
    )
    return dataclasses.replace(base, **fields)


row_scorer = Scorer(by_row, per_row, {"net": "max"}, ("net",))
folds = Evaluation(
    "clockless",
    ContiguousKFold(10, train_size=clockless.TRAIN),
    row_scorer,
    Rules(),
    name="ruled folds",
)


def fold_stage(**fields) -> Stage:
    """A stage of the scorer's threshold alone, on the rows without a clock."""
    base = Stage(
        name="threshold",
        question="does a higher threshold earn more?",
        evaluation=folds,
        reference=clockless.first.options[0],
        factors=(threshold,),
        deciding="net",
        spread=0.01,
        effects=(0.01,),
        seeds=(1, 2),
        seeded=factored.seeded,
    )
    return dataclasses.replace(base, **fields)


wide = dataclasses.replace(evaluation, scorer_params=Rules(threshold=0.3), name="wide")
far = Factor("threshold", scorer_field="threshold", centre=0.3, step=0.1, grid=True)
cap = dataclasses.replace(limit, grid=True)


def grid_stage(**fields) -> Stage:
    """A grid of the scorer's rules, five thresholds by three limits, around a
    threshold at which a trade just pays its cost.
    """
    base = Stage(
        name="grid",
        question="where between 0.1 and 0.5 does the threshold earn the most?",
        evaluation=wide,
        reference=factored.reference,
        factors=(far, cap),
        design=designs.grid([far.column, cap.column], [range(-2, 3), range(-1, 2)]),
        deciding="net",
        spread=0.3,
        effects=(0.3,),
        seeds=(1, 2),
        seeded=factored.seeded,
        terms="quadratic",
    )
    return dataclasses.replace(base, **fields)


def explore(*thresholds: int) -> Stage:
    """An exploratory stage of the threshold alone, at the given steps from 0.3."""
    return grid_stage(
        name="explore",
        factors=(far,),
        design=designs.listed([far.column], [[step] for step in thresholds]),
        exploratory=True,
    )
