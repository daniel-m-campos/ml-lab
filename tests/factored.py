"""Factors with planted effects on the still world of ``tests/drifting.py``.

The fit is least squares with seeded jitter on its weights. ``jitter`` lowers the
correlation of the predictions with the target and leaves their mean payoff alone,
so a lower jitter is better on ``ic``. ``skip`` drops the leading features, and the
first of them carries the whole signal, so skipping it is much worse. ``salt``
redraws the jitter and does nothing else.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ml_lab import formats
from ml_lab.batches import Batch, Factor
from ml_lab.dataset import Dataset, FitView, Segments, record
from ml_lab.experiment import Evaluation, Pipeline
from ml_lab.ledger import Ledger
from ml_lab.splits import CalendarWalkForward
from tests import drifting

SCALE = [1.0]
"""Multiplies every fitted weight; a test moves it to change a fit's bytes without
changing its code."""


@dataclasses.dataclass(frozen=True)
class Params:
    jitter: float = 0.6
    seed: int = 0
    skip: int = 0
    salt: int = 0


def fit(dataset: FitView, train: Segments, params: Params) -> np.ndarray:
    names = drifting.NAMES[params.skip :]
    x, y = dataset.matrix(names, train), dataset.column("y", train)
    weights = np.zeros(len(drifting.NAMES))
    weights[params.skip :] = np.linalg.solve(x.T @ x, x.T @ y)
    drawn = [params.seed, params.salt, params.skip, round(1000 * params.jitter)]
    wobble = np.random.default_rng([*drawn, train[-1][1]])
    size = params.jitter * np.linalg.norm(weights) / np.sqrt(len(weights))
    return SCALE[0] * (weights + size * wobble.standard_normal(len(weights)))


reference = Pipeline(
    name="ols",
    fit=fit,
    predict=drifting.predict,
    save=drifting.save,
    load=drifting.load,
    params=Params(),
    format=formats.Format.ARROW_ARRAYS,
)
jitter = Factor(
    "jitter",
    low=reference.with_params(jitter=0.2),
    high=reference.with_params(jitter=1.0),
)
skip = Factor("skip", options=(reference.with_params(skip=1).named("skip first"),))
salt = Factor("salt", options=(reference.with_params(salt=1),))
other_salts = Factor(
    "salt",
    options=(
        reference.with_params(salt=1),
        reference.with_params(salt=2),
        reference.with_params(salt=3),
    ),
)
evaluation = Evaluation(
    "factored",
    CalendarWalkForward(drifting.day(300), unit="day", step=60, test_units=60),
    drifting.scorer,
    name="walk forward",
)


def seeded(pipeline: Pipeline, seed: int) -> Pipeline:
    return pipeline.with_params(seed=seed)


def head(dates: int) -> Dataset:
    """The still world's first ``dates`` dates: a history that later rows extend."""
    rows = drifting.world(turn=0.0)
    n = dates * drifting.PER
    assert rows.ts is not None
    return Dataset({k: v[:n] for k, v in rows.columns.items()}, rows.ts[:n])


def ingest(ledger: Ledger, rows: Dataset | None = None) -> str:
    rows = drifting.world(turn=0.0) if rows is None else rows
    return record(ledger, rows, source="factored", targets=("y",))


def batch(**fields) -> Batch:
    base = Batch(
        name="screen",
        question="does less jitter, a skipped feature or another salt help?",
        evaluation=evaluation,
        reference=reference,
        factors=(jitter, skip, salt),
        deciding="ic",
        spread=0.02,
        effects=(0.01, 0.03),
        seeds=(1, 2),
        seeded=seeded,
    )
    return dataclasses.replace(base, **fields)
