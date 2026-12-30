"""The standard report of a batch read on the planted world."""

from __future__ import annotations

import pathlib

import pytest

from ml_lab import batches, reports, runs
from ml_lab.ledger import Ledger, Refused
from ml_lab.reads import Rule
from tests import factored

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


@pytest.fixture(scope="module")
def story(tmp_path_factory) -> tuple[Ledger, batches.Batch]:
    """A batch read on 720 dates, then scored on the three windows that follow."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ML_LAB_ACTOR", "tester")
        ledger = Ledger(tmp_path_factory.mktemp("report") / "ml-lab")
        factored.ingest(ledger, factored.head(720))
        batch = factored.batch()
        batches.register(ledger, batch)
        assert not runs.run(
            ledger, batch.pipelines, batch.evaluation, code_root=REPO
        ).failed
        result = batches.read(ledger, batch)
        factored.ingest(ledger, factored.head(900))
        later = [
            *batch.replicates[batch.layout.reference].values(),
            *batch.nominated(result.read.chosen).values(),
        ]
        assert not runs.run(ledger, later, batch.evaluation, code_root=REPO).failed
        assert batches.forward(ledger, batch) is not None
        return ledger, batch


def test_report_words_the_outcome_and_names_the_only_test(story):
    text = reports.report(*story, model=False).markdown()

    assert text.startswith("# screen: nominated on all days\n")
    assert "Question: does less jitter" in text
    assert "chosen and judged on the same 420 days in 7 windows" in text
    assert "Its test is the days that come later." in text
    assert "passed" not in text and "confirmed" not in text


def test_report_prints_the_combination_as_fitted_beside_its_prediction(story):
    found = reports.report(*story, model=False)
    text = found.markdown()

    assert found.fitted is not None
    assert "That number reads high" in text
    assert "As fitted, the combination gains" in text
    assert "| jitter | 0.6 | 0.2 |" in text
    assert "| window | days | gain | running gain |" in text


def test_report_has_every_section_a_reader_needs(story):
    text = reports.report(*story, blocks=2).markdown()

    for title in (
        "## The nomination",
        "## Effects on ic",
        "## Each effect by window",
        "## Every response",
        "## Noise",
        "## Mixed model",
        "## Design and power",
        "## Looks at these days",
        "## Windows after the read",
    ):
        assert title in text
    assert "| factor | move | effect | se | 95% interval | t | moved |" in text
    assert "cells over ic, money are at or past a t of 2" in text
    assert "| nothing true | 0.20 |" in text
    assert "These days have been read 1 time, this read included." in text
    assert "3 windows came after the read." in text
    assert "Only the later windows test it." in text
    assert "the noise between seeds of one combination in one block" in text


def test_html_shades_the_grid_and_draws_the_running_gain(story):
    page = reports.report(*story, model=False).html()

    assert page.startswith("<!DOCTYPE html>")
    assert "<h1>screen: nominated on all days</h1>" in page
    assert 'style="background:rgba(217, 95, 14,' in page
    assert 'style="background:rgba(42, 120, 214,' in page
    assert '<polyline class="read"' in page and '<polyline class="later"' in page
    assert "after the read" in page


def test_report_is_not_another_look(story):
    ledger, batch = story
    before = len(ledger.events())

    reports.report(ledger, batch, model=False)
    reports.report(ledger, batch, model=False)

    assert len(ledger.events()) == before
    assert len(batches.looks(ledger, batch.evaluation)) == 1


def test_report_does_not_read_windows_nobody_asked_it_to(tmp_path_factory):
    ledger = Ledger(tmp_path_factory.mktemp("unread") / "ml-lab")
    factored.ingest(ledger, factored.head(720))
    batch = factored.batch()
    batches.register(ledger, batch)
    assert not runs.run(
        ledger, batch.pipelines, batch.evaluation, code_root=REPO
    ).failed
    result = batches.read(ledger, batch)
    factored.ingest(ledger, factored.head(900))
    later = [
        *batch.replicates[batch.layout.reference].values(),
        *batch.nominated(result.read.chosen).values(),
    ]
    assert not runs.run(ledger, later, batch.evaluation, code_root=REPO).failed
    before = len(ledger.events())

    text = reports.report(ledger, batch, model=False).markdown()

    assert len(ledger.events()) == before
    assert batches.forwarded(ledger, batch) is None
    assert "## Windows after the read" not in text
    assert batches.forward(ledger, batch) is not None
    assert (
        "## Windows after the read"
        in reports.report(ledger, batch, model=False).markdown()
    )


def test_a_batch_that_was_not_read_has_no_report(story):
    ledger, batch = story
    unread = factored.batch(name="unread", rule=Rule(bar=0.9))

    with pytest.raises(Refused, match="is not registered"):
        reports.report(ledger, unread)


def test_a_read_that_nominates_nothing_says_the_reference_stays(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    batch = factored.batch(
        name="strict", factors=(factored.skip, factored.salt), rule=Rule(threshold=9)
    )
    batches.register(ledger, batch)
    assert not runs.run(
        ledger, batch.pipelines, batch.evaluation, code_root=REPO
    ).failed
    batches.read(ledger, batch)

    text = reports.report(ledger, batch, model=False).markdown()

    assert text.startswith("# strict: not nominated\n")
    assert "The reference stays." in text
    assert "No factor's effect cleared the rule" in text
