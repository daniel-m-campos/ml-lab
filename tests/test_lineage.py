"""Appended rows: a dataset that extends an earlier one refits nothing fitted before."""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import pytest

from ml_lab import runs
from ml_lab.dataset import Dataset, lineage, record
from ml_lab.experiment import Pipeline
from ml_lab.ledger import Event, Ledger
from tests import drifting, factored

REPO = pathlib.Path(__file__).resolve().parents[1]
WORLD = drifting.world(turn=0.0)
FOLDS = {720: 7, 780: 8, 900: 10}
"""Walk-forward windows of 60 dates from date 300, by the dates a dataset holds."""


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


@pytest.fixture
def ledger(tmp_path) -> Ledger:
    return Ledger(tmp_path / "ml-lab")


def _head(dates: int, rows: Dataset = WORLD) -> Dataset:
    """The world's first ``dates`` dates."""
    n = dates * drifting.PER
    assert rows.ts is not None
    return Dataset({k: v[:n] for k, v in rows.columns.items()}, rows.ts[:n])


def lagged(dataset: Dataset) -> dict[str, np.ndarray]:
    """The first feature one row back: computed from earlier rows only."""
    return {"f0_back": np.concatenate([[0.0], dataset.columns["f0"][:-1]])}


def _run(ledger: Ledger, pipeline: Pipeline) -> runs.RunReport:
    report = runs.run(ledger, [pipeline], factored.evaluation, code_root=REPO)
    assert not report.failed
    return report


def test_appended_rows_are_recorded_as_extending_the_earlier_dataset(ledger):
    first = factored.ingest(ledger, _head(720))
    second = factored.ingest(ledger, _head(780))
    third = factored.ingest(ledger, _head(900))

    assert lineage(ledger, first) == ()
    assert lineage(ledger, third) == (
        (first, 720 * drifting.PER),
        (second, 780 * drifting.PER),
    )
    assert ledger.event(Event.DATASET, third)["payload"]["extends"] == {
        "dataset": second,
        "rows": 780 * drifting.PER,
    }


def test_rows_that_rewrite_history_extend_nothing(ledger):
    factored.ingest(ledger, _head(720))
    changed = _head(900)
    changed.columns["f0"] = changed.columns["f0"].copy()
    changed.columns["f0"][0] += 1.0

    rewritten = factored.ingest(ledger, changed)
    held_back = record(
        ledger, _head(780), source="factored", targets=("y",), test_from=40_000
    )

    assert lineage(ledger, rewritten) == ()
    assert lineage(ledger, held_back) == ()


def test_appending_rows_refits_only_the_new_windows(ledger):
    factored.ingest(ledger, _head(720))
    before = _run(ledger, factored.reference)
    factored.ingest(ledger, _head(780))
    middle = _run(ledger, factored.reference)
    factored.ingest(ledger, _head(900))

    after = _run(ledger, factored.reference)

    assert (before.fits_computed, before.fits_reused) == (FOLDS[720], 0)
    assert (middle.fits_computed, middle.fits_reused) == (1, FOLDS[720])
    assert (after.fits_computed, after.fits_reused) == (2, FOLDS[780])
    assert (after.predictions_computed, after.predictions_reused) == (2, FOLDS[780])
    assert after.scores_recorded == 1
    scores = ledger.sql(
        "SELECT s.evaluation, COUNT(*) AS folds FROM score_fold s "
        "WHERE s.metric = 'ic' GROUP BY s.evaluation ORDER BY folds"
    )
    assert [row["folds"] for row in scores] == list(FOLDS.values())
    values = ledger.sql(
        "SELECT label, COUNT(DISTINCT value) AS n FROM score_fold "
        "WHERE metric = 'ic' GROUP BY label"
    )
    assert {row["n"] for row in values} == {1}


def test_a_window_scored_again_after_the_rows_changed_is_fitted_again(ledger):
    factored.ingest(ledger, _head(720))
    _run(ledger, factored.reference)
    changed = _head(900)
    changed.columns["y"] = changed.columns["y"].copy()
    changed.columns["y"][10] += 1.0
    factored.ingest(ledger, changed)

    after = _run(ledger, factored.reference)

    assert (after.fits_computed, after.fits_reused) == (FOLDS[900], 0)


def test_features_over_appended_rows_keep_the_earlier_fits(ledger):
    featured = dataclasses.replace(factored.reference, features=lagged)
    factored.ingest(ledger, _head(720))
    before = _run(ledger, featured)
    factored.ingest(ledger, _head(900))

    after = _run(ledger, featured)

    assert (before.features_computed, before.fits_computed) == (1, FOLDS[720])
    assert after.features_computed == 1
    assert (after.fits_computed, after.fits_reused) == (3, FOLDS[720])


def test_a_dry_run_counts_what_appended_rows_would_fit(ledger):
    factored.ingest(ledger, _head(720))
    _run(ledger, factored.reference)
    factored.ingest(ledger, _head(900))

    planned = runs.run(
        ledger, [factored.reference], factored.evaluation, code_root=REPO, dry=True
    )

    assert (planned.fits_computed, planned.fits_reused) == (3, FOLDS[720])
