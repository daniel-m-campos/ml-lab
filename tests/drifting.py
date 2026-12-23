"""A time-ordered world whose learning curve, staleness and noise are known in closed
form: a linear signal whose direction turns at a fixed rate, and a few loud dates.

Each date holds ``PER`` rows of ``len(NAMES)`` standard normal features. The target is
``loudness * (SIGNAL * f . w(t) + noise)``, where ``w(t)`` is a unit vector turning by
``turn`` radians a date and ``loudness`` is ``LOUD`` on every ``EVERY``-th date.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from ml_lab import formats
from ml_lab.dataset import Dataset, FitView, Range, Segments, record
from ml_lab.experiment import Pipeline, Scorer
from ml_lab.ledger import Ledger

START = np.datetime64("2020-01-01")
DATES, HELD, PER = 900, 120, 60
NAMES = tuple(f"f{i}" for i in range(6))
SIGNAL, LOUD, EVERY = 0.2, 5.0, 25
QUALITY = SIGNAL / math.sqrt(SIGNAL**2 + 1)
"""The correlation of the true signal with the target, the most a model can read."""


def day(index: int) -> str:
    return str(START + np.timedelta64(index, "D"))


LOUD_DATES = tuple(day(i) for i in range(0, DATES, EVERY))


def world(turn: float, seed: int = 0) -> Dataset:
    random = np.random.default_rng(seed)
    at = np.repeat(np.arange(DATES), PER)
    x = random.standard_normal((len(at), len(NAMES)))
    signal = x[:, 0] * np.cos(turn * at) + x[:, 1] * np.sin(turn * at)
    loudness = np.where(at % EVERY == 0, LOUD, 1.0)
    y = loudness * (SIGNAL * signal + random.standard_normal(len(at)))
    return Dataset({**dict(zip(NAMES, x.T, strict=True)), "y": y}, START + at)


def ingest(ledger: Ledger, rows: Dataset, source: str = "drifting", **kwargs) -> str:
    kwargs = {"test_from": day(DATES - HELD), **kwargs}
    return record(ledger, rows, source=source, targets=("y",), **kwargs)


def kept(window: int) -> float:
    """The part of ``QUALITY`` least squares keeps on ``window`` dates, no drift."""
    return 1 / math.sqrt(1 + len(NAMES) / (window * PER * SIGNAL**2))


def stale_loss(turn: float, window: int, block: int, age: int) -> float:
    """What a fit ``age`` dates old loses in correlation against a fresh one: a window
    points at the signal's direction at its middle, and the block turns away from it.
    """
    lag = (window + block) / 2
    return (
        kept(window) * QUALITY * (math.cos(turn * lag) - math.cos(turn * (lag + age)))
    )


@dataclasses.dataclass(frozen=True)
class Params:
    jitter: float = 0.0
    seed: int = 0


def fit(dataset: FitView, train: Segments, params: Params) -> np.ndarray:
    x, y = dataset.matrix(NAMES, train), dataset.column("y", train)
    weights = np.linalg.solve(x.T @ x, x.T @ y)
    wobble = np.random.default_rng([params.seed, train[-1][1]])
    size = params.jitter * np.linalg.norm(weights) / math.sqrt(len(NAMES))
    return weights + size * wobble.standard_normal(len(NAMES))


def predict(model: np.ndarray, dataset: Dataset, rows: Range) -> np.ndarray:
    return dataset.matrix(NAMES, rows) @ model


def save(model: np.ndarray) -> bytes:
    return formats.arrays_save({"weights": model})


def load(payload: bytes) -> np.ndarray:
    return formats.arrays_load(payload)["weights"]


def by_date(pred: np.ndarray, dataset: Dataset, rows: Range, _) -> np.ndarray:
    """One row per date: the money a position of ``pred`` makes, and the correlation."""
    p, y = pred.reshape(-1, PER), dataset.column("y", rows).reshape(-1, PER)
    money = (p * y).mean(axis=1) / SIGNAL
    p, y = (v - v.mean(axis=1, keepdims=True) for v in (p, y))
    ic = (p * y).sum(axis=1) / np.sqrt((p**2).sum(axis=1) * (y**2).sum(axis=1))
    return np.column_stack([money, ic])


def by_row(pred: np.ndarray, dataset: Dataset, rows: Range, _) -> np.ndarray:
    y = dataset.column("y", rows)
    return np.column_stack([pred * y, pred * y])


def averages(series: np.ndarray) -> dict[str, float]:
    money, ic = series.mean(axis=0)
    return {"money": float(money), "ic": float(ic)}


scorer = Scorer(by_date, averages, {"money": "max", "ic": "max"}, ("money", "ic"))
reference = Pipeline(
    name="ols",
    fit=fit,
    predict=predict,
    save=save,
    load=load,
    params=Params(jitter=0.3),
    format=formats.Format.ARROW_ARRAYS,
)


def seeded(seed: int) -> Pipeline:
    params = dataclasses.replace(reference.params, seed=seed)
    return dataclasses.replace(reference, params=params, name=f"ols seed {seed}")
