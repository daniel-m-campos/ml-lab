"""Preparations computed over declared rows (``tests/chosen.py``)."""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from ml_lab import reports, runs, stages
from ml_lab.dataset import record
from ml_lab.experiment import Prepared
from ml_lab.ledger import Ledger, Refused
from tests import chosen, drifting, factored

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")
    chosen.CALLS.clear()


def _ledger(tmp_path) -> Ledger:
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    return ledger


def _run(ledger: Ledger, *pipelines) -> runs.RunReport:
    report = runs.run(ledger, list(pipelines), factored.evaluation, code_root=REPO)
    assert not report.failed
    return report


def test_a_fixed_range_is_built_once_and_a_folds_train_rows_once_per_fold(tmp_path):
    ledger = _ledger(tmp_path)

    _run(ledger, chosen.reference)
    per_fold = list(chosen.CALLS)
    chosen.CALLS.clear()
    _run(ledger, chosen.once)

    assert len(per_fold) == 10 and len(set(per_fold)) == 10
    assert chosen.CALLS == [(chosen.ONCE,)]
    held = ledger.sql(
        "SELECT name, scope, COUNT(DISTINCT prepared) AS built, COUNT(*) AS fits "
        "FROM fit_prepared GROUP BY name, scope ORDER BY scope"
    )
    assert [tuple(row[k] for k in row.keys()) for row in held] == [
        ("inputs", "range", 1, 10),
        ("inputs", "train", 10, 10),
    ]


def test_the_view_says_which_fits_were_given_rows_past_their_train_rows(tmp_path):
    ledger = _ledger(tmp_path)

    _run(ledger, chosen.reference, chosen.once)
    rows = ledger.sql(
        "SELECT scope, range_end, train_end, looks_ahead, outside, reads_target "
        "FROM fit_prepared ORDER BY scope, train_end"
    )
    fixed = [row for row in rows if row["scope"] == "range"]
    own = [row for row in rows if row["scope"] == "train"]

    assert all(row["reads_target"] == 1 for row in rows)
    assert all((row["looks_ahead"], row["outside"]) == (0, 0) for row in own)
    assert all(row["range_end"] == chosen.ONCE[1] for row in fixed)
    assert [row["looks_ahead"] for row in fixed] == [
        int(chosen.ONCE[1] > row["train_end"]) for row in fixed
    ]
    assert [row["outside"] for row in fixed] == [
        max(0, chosen.ONCE[1] - row["train_end"]) for row in fixed
    ]
    assert 0 < sum(row["looks_ahead"] for row in fixed) < len(fixed)


def test_a_change_of_range_refits_every_fit_that_was_given_it(tmp_path):
    ledger = _ledger(tmp_path)
    longer = dataclasses.replace(
        chosen.reference, prepared=(chosen.chosen((0, 42_000)),)
    ).named("chosen longer")

    first = _run(ledger, chosen.once)
    again = _run(ledger, chosen.once)
    moved = _run(ledger, longer)

    assert (first.fits_computed, again.fits_computed) == (10, 0)
    assert moved.fits_computed == 10 and chosen.once.id != longer.id


def test_a_preparation_sees_no_target_it_did_not_declare(tmp_path):
    ledger = _ledger(tmp_path)

    def given(reads_target: bool):
        step = Prepared(chosen.spread, "spread", (0, 6_000), reads_target=reads_target)
        return dataclasses.replace(
            chosen.reference, fit=chosen.fit_seen, prepared=(chosen.chosen(), step)
        ).named(f"spread {reads_target}")

    _run(ledger, given(False), given(True))
    facts = ledger.sql(
        "SELECT DISTINCT p.name, f.facts FROM event_fit f "
        "JOIN event_pipeline p ON p.id = f.pipeline ORDER BY p.name"
    )

    assert [(row["name"], row["facts"]) for row in facts] == [
        ("spread False", '{"saw_target":0}'),
        ("spread True", '{"saw_target":1}'),
    ]


def test_prepare_is_a_preparation_given_the_ones_declared_before_it(tmp_path):
    ledger = _ledger(tmp_path)

    def given(count: int):
        return dataclasses.replace(
            chosen.reference,
            prepared=(chosen.chosen(count=count), Prepared(chosen.counted, "counted")),
            prepare=chosen.matrix,
            fit=chosen.fit_matrix,
        ).named(f"inputs {count}")

    _run(ledger, given(2), given(3))
    facts = ledger.sql(
        "SELECT DISTINCT p.name, f.facts FROM event_fit f "
        "JOIN event_pipeline p ON p.id = f.pipeline ORDER BY p.name"
    )
    held = ledger.sql(
        "SELECT name, scope, COUNT(*) AS fits, MAX(outside) AS outside "
        "FROM fit_prepared GROUP BY name, scope ORDER BY name"
    )

    assert [(row["name"], row["facts"]) for row in facts] == [
        ("inputs 2", '{"prepared":2,"counted":2}'),
        ("inputs 3", '{"prepared":3,"counted":3}'),
    ]
    assert [tuple(row.values()) for row in held] == [
        ("", "train", 20, 0),
        ("counted", "train", 20, 0),
        ("inputs", "train", 20, 0),
    ]


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ((chosen.chosen(), chosen.chosen()), "a name of its own"),
        ((Prepared(chosen.select_inputs, ""),), "a name of its own"),
        ((chosen.chosen((0, 10**9)),), "inside the dataset's"),
        ((chosen.chosen((5, 5)),), "inside the dataset's"),
        ((chosen.chosen("all"),), "inside the dataset's"),
    ],
)
def test_a_preparation_that_cannot_be_placed_is_refused(tmp_path, steps, message):
    ledger = _ledger(tmp_path)

    with pytest.raises(Refused, match=message):
        _run(ledger, dataclasses.replace(chosen.reference, prepared=steps))


def test_a_preparation_reads_no_target_of_the_rows_held_back(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    rows = drifting.world(turn=0.0)
    record(ledger, rows, source="factored", targets=("y",), test_from=drifting.day(780))
    split = dataclasses.replace(factored.evaluation.split, end=drifting.day(780))
    evaluation = dataclasses.replace(factored.evaluation, split=split)
    past = (0, 780 * drifting.PER + 1)
    blind = Prepared(chosen.spread, "spread", past)
    sighted = dataclasses.replace(chosen.reference, prepared=(chosen.chosen(past),))
    kept = dataclasses.replace(chosen.reference, prepared=(chosen.chosen(), blind))

    with pytest.raises(Refused, match="are held back for a val or test evaluation"):
        runs.run(ledger, [sighted], evaluation, code_root=REPO)
    assert not runs.run(ledger, [kept], evaluation, code_root=REPO).failed
    held = ledger.sql(
        "SELECT DISTINCT range_end, reads_target FROM fit_prepared "
        "WHERE name = 'spread'"
    )
    assert [(row["range_end"], row["reads_target"]) for row in held] == [(past[1], 0)]


def test_a_stage_says_which_treatments_looked_ahead(tmp_path):
    ledger = _ledger(tmp_path)
    stage = chosen.stage()
    stages.register(ledger, stage)
    _run(ledger, *stage.pipelines)

    result = stages.read(ledger, stage)
    text = reports.report(ledger, stage, model=False).markdown()

    (found,) = result.ahead
    assert (
        found["outside"] > 0
        and found.items()
        >= {
            "treatment": "chosen[inputs=chosen once]",
            "name": "inputs",
            "range_start": 0,
            "range_end": 36000,
            "reads_target": 1,
        }.items()
    )
    assert "Looks ahead: 1 of the stage's treatments were fitted with" in text
    assert "inputs read rows 0 to 36000 with their targets" in text
    kept = stages.recorded(ledger, stage)
    assert kept is not None and kept.ahead == result.ahead
