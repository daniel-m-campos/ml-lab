"""A stage on rows without a clock: folds as blocks, and the held-back rows as the
test of what it nominates.
"""

from __future__ import annotations

import pathlib

import pytest

from ml_lab import reports, runs, stages
from ml_lab.ledger import Ledger
from ml_lab.stages import Factor
from tests import clockless

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


def _read(ledger: Ledger, stage: stages.Stage) -> stages.StageRead:
    stages.register(ledger, stage)
    assert not runs.run(
        ledger, stage.pipelines, stage.evaluation, code_root=REPO
    ).failed
    return stages.read(ledger, stage)


def test_folds_are_the_blocks_of_a_stage_without_a_clock(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    clockless.ingest(ledger)
    stage = clockless.stage()

    result = _read(ledger, stage)
    listed = stages.registration(ledger, stage)
    power = listed["power"]

    assert listed["clock"] is False and listed["rule"]["together"] == 1
    assert len(result.labels) == 10 and set(result.days) == {1500}
    assert power["persistence"] == 0.0 and power["assumed"] == ["correlation"]
    assert [cut["folds"] for cut in power["by_folds"]] == [5, 10, 20]
    assert result.read.outcome == "nominated on all rows"
    assert result.read.chosen["first"] == 1


def test_a_nomination_is_checked_once_on_the_rows_held_back(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    clockless.ingest(ledger)
    stage = clockless.stage()
    result = _read(ledger, stage)
    nominated = list(stage.nominated(result.read.chosen).values())
    assert not runs.run(ledger, nominated, stage.evaluation, code_root=REPO).failed
    assert stages.held_back(ledger, stage) is None

    planned = stages.plan_check(ledger, stage)
    assert planned is not None
    ((evaluation, listed),) = planned
    assert not runs.run(ledger, listed, evaluation, code_root=REPO).failed
    before = len(ledger.events())
    found = stages.held_back(ledger, stage)
    again = stages.held_back(ledger, stage)
    text = reports.report(ledger, stage, model=False).markdown()

    assert evaluation.val and evaluation.split.train_size == clockless.TRAIN
    assert found is not None and again == found
    assert len(ledger.events()) == before + 1
    assert (found.rows, found.seeds) == (clockless.ROWS - clockless.TRAIN, 2)
    assert found.low < found.gain < found.high and found.gain > 0 and found.low > 0
    assert (found.checks, found.alpha) == (1, 0.05)
    assert "(0.95 interval " in text
    assert "# screen: nominated on all rows" in text
    assert "Its test is the held-back rows, further down." in text
    assert "## The held-back rows" in text and "The interval excludes zero." in text
    assert "| fold | rows | gain | running gain |" in text
    assert "at 20 folds: true effect" in text
    assert "window" not in text.lower() and "days" not in text
    assert len(stages.looks(ledger, stage.evaluation)) == 1

    other = clockless.reference.with_params(skip=0, salt=7).named("with it, salted")
    again = clockless.stage(
        name="again",
        factors=(Factor("other", options=(other,)),),
        anchors=tuple(stage.replicates[1].values()),
    )
    assert _read(ledger, again).read.chosen == {"other": 1}
    listed = list(again.nominated({"other": 1}).values())
    assert not runs.run(ledger, listed, again.evaluation, code_root=REPO).failed
    planned = stages.plan_check(ledger, again)
    assert planned is not None
    assert not runs.run(ledger, planned[0][1], planned[0][0], code_root=REPO).failed
    second = stages.held_back(ledger, again)
    assert second is not None and (second.checks, second.alpha) == (2, 0.025)
    assert second.gain > 0
    assert (
        "This is check 2 of these"
        in reports.report(ledger, again, model=False).markdown()
    )


def test_a_study_that_held_nothing_back_makes_the_narrower_claim(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    clockless.ingest(ledger, held_back=False)
    stage = clockless.stage()
    _read(ledger, stage)

    text = reports.report(ledger, stage, model=False).markdown()

    assert stages.check_evaluation(ledger, stage) is None
    assert stages.plan_check(ledger, stage) is None
    assert stages.held_back(ledger, stage) is None
    assert "nothing will test it. The claim is the narrower one" in text
    assert "## The held-back rows" not in text
