"""Pipelines whose fit is given something computed over declared rows, on the
planted world of ``tests/factored.py``: the inputs with the largest correlation
to the target, chosen per fold or once over a fixed range, and the features'
spread, which reads no target.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ml_lab.dataset import FitView, Segments
from ml_lab.experiment import Fitted, Prepared
from ml_lab.stages import Factor, Stage
from tests import drifting, factored

CALLS: list[Segments] = []
"""The rows each call of ``select_inputs`` read, in order."""
ONCE = (0, 36_000)
"""A fixed range that ends inside the scored windows."""


@dataclasses.dataclass(frozen=True)
class Chosen:
    count: int = 2


def select_inputs(dataset: FitView, rows: Segments, params: Chosen) -> tuple[str, ...]:
    """The ``count`` features that move most with the target over ``rows``."""
    CALLS.append(rows)
    x, y = dataset.matrix(drifting.NAMES, rows), dataset.column("y", rows)
    order = np.argsort(-np.abs(x.T @ y))[: params.count]
    return tuple(drifting.NAMES[i] for i in sorted(order))


def spread(dataset: FitView, rows: Segments, _) -> dict[str, np.ndarray]:
    """Each feature's standard deviation over ``rows``, and whether a target
    value was visible there.
    """
    y = dataset.column("y", rows)
    return {
        "scale": dataset.matrix(drifting.NAMES, rows).std(axis=0),
        "saw_target": np.array([bool(np.isfinite(y).any())]),
    }


def fit(dataset: FitView, train: Segments, params: factored.Params) -> np.ndarray:
    names = dataset.given["inputs"]
    x, y = dataset.matrix(names, train), dataset.column("y", train)
    weights = np.zeros(len(drifting.NAMES))
    weights[[drifting.NAMES.index(name) for name in names]] = np.linalg.solve(
        x.T @ x, x.T @ y
    )
    wobble = np.random.default_rng([params.seed, train[-1][1]])
    return weights + 0.01 * params.jitter * wobble.standard_normal(len(weights))


def fit_seen(dataset: FitView, train: Segments, params: factored.Params) -> Fitted:
    """``fit``, recording whether the ``spread`` it was given saw a target."""
    saw = int(dataset.given["spread"]["saw_target"][0])
    return Fitted(fit(dataset, train, params), {"saw_target": saw})


def counted(dataset: FitView, rows: Segments, _) -> dict[str, np.ndarray]:
    """How many inputs the preparation declared before this one chose."""
    return {"n": np.array([len(dataset.given["inputs"])])}


def matrix(dataset: FitView, train: Segments) -> dict[str, np.ndarray]:
    """A ``prepare``: the train matrix of the inputs the fit was given."""
    return {"x": dataset.matrix(dataset.given["inputs"], train)}


def fit_matrix(dataset: FitView, train: Segments, params: factored.Params) -> Fitted:
    """``fit``, recording the width of what ``prepare`` built and what the
    preparation after ``inputs`` counted.
    """
    facts = {
        "prepared": int(dataset.prepared["x"].shape[1]),
        "counted": int(dataset.given["counted"]["n"][0]),
    }
    return Fitted(fit(dataset, train, params), facts)


def chosen(rows: object = "train", count: int = 2, **fields) -> Prepared:
    return Prepared(
        select_inputs, "inputs", rows, Chosen(count), reads_target=True, **fields
    )


reference = dataclasses.replace(
    factored.reference, fit=fit, prepared=(chosen(),), name="chosen"
)
once = dataclasses.replace(reference, prepared=(chosen(ONCE),)).named("chosen once")
inputs = Factor("inputs", options=(once,))


def stage(**fields) -> Stage:
    base = factored.stage(
        name="inputs",
        question="does choosing the inputs once over a long range beat per fold?",
        reference=reference,
        factors=(inputs,),
    )
    return dataclasses.replace(base, **fields)
