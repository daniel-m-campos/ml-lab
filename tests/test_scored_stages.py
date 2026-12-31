"""Stages whose factors move the scorer's params (``tests/ruled.py``)."""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import polars as pl
import pytest

from ml_lab import cli, mixed, reports, runs, stages
from ml_lab.ledger import Ledger, Refused, note
from ml_lab.stages import Factor
from tests import clockless, drifting, exploring, factored, ruled, ruled_fixed

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


def _run(ledger: Ledger, stage: stages.Stage) -> runs.RunReport:
    """Score each treatment under its own evaluation; the counts summed."""
    total = runs.RunReport()
    for evaluation in stage.evaluations:
        report = runs.run(ledger, stage.under(evaluation), evaluation, code_root=REPO)
        assert not report.failed
        total.fits_computed += report.fits_computed
        total.fits_reused += report.fits_reused
    return total


@pytest.fixture(scope="module")
def crossed(tmp_path_factory):
    """A pipeline's factor crossed with two of the scorer's: registered, run, read."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ML_LAB_ACTOR", "tester")
        ledger = Ledger(tmp_path_factory.mktemp("crossed") / "ml-lab")
        factored.ingest(ledger)
        stage = ruled.stage()
        stages.register(ledger, stage)
        report = _run(ledger, stage)
        return ledger, stage, report, stages.read(ledger, stage)


def test_treatments_that_differ_in_the_scorer_alone_share_their_fits(crossed):
    ledger, stage, report, _ = crossed
    windows = len(stages.registration(ledger, stage)["windows"])

    assert len(stage.layout.levels) == 9 and len(stage.pipelines) == 6
    assert len(stage.evaluations) == 5
    assert report.fits_computed == len(stage.pipelines) * windows


def test_a_crossed_stage_is_read_with_its_interaction(crossed):
    ledger, stage, _, result = crossed
    effects = {e.factor: e for e in result.read.effects}
    apart = {e.factor: e for e in result.read.interactions}

    assert result.read.nominated
    assert result.read.chosen == {"jitter": -1, "threshold": 1, "limit": -1}
    assert result.levels == {"jitter": "0.2", "threshold": "0.15", "limit": "15"}
    assert effects["threshold"].t > 5 and effects["limit"].t < -5
    assert apart["threshold:limit"].t > 5
    assert result.suggested != stages.scoring_id(stage.evaluation)
    assert result.components is None
    factors = ledger.sql("SELECT name, scorer, fields FROM factor_current")
    assert {row["name"]: row["scorer"] for row in factors} == {
        "jitter": 0,
        "threshold": 1,
        "limit": 1,
    }


def test_a_scorer_setting_is_the_evaluation_declared_by_hand(crossed):
    ledger, stage, _, _ = crossed
    row = [1, 1, -1]
    listed = stages.registration(ledger, stage)["treatments"]
    held = next(t for t in listed if list(t["levels"].values()) == row)
    dataset = ledger.event("evaluation_declared", held["evaluation"])["payload"]
    hand = dataclasses.replace(
        stage.evaluation,
        dataset_id=dataset["dataset"],
        scorer_params=ruled.Rules(threshold=0.15, limit=15),
        name=stage.treatment(row).evaluation.name,
    )
    rows = ledger.sql(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT evaluation) AS evaluations, "
        "COUNT(DISTINCT pipeline) AS pipelines FROM response_table"
    )

    assert hand.id == held["evaluation"] and held["name"].endswith(
        "@threshold=0.15,limit=15"
    )
    assert dict(rows[0]) == {"n": 9 * 2 * 10 * 2, "evaluations": 5, "pipelines": 6}
    report = runs.run(ledger, stage.under(hand), hand, code_root=REPO)
    assert (report.scores_recorded, report.fits_computed) == (0, 0)


def test_the_report_and_the_mixed_table_name_the_scorers_levels(crossed):
    ledger, stage, _, _ = crossed

    text = reports.report(ledger, stage, model=False).markdown()
    frame = mixed.table(ledger, stage)

    assert "| threshold | 0.1 | 0.15 |" in text and "| limit | 30 | 15 |" in text
    assert "share a fit" in text
    assert frame["threshold value"].unique().sort().to_list() == [0.05, 0.1, 0.15]
    assert frame["plot"].n_unique() == 6 and frame["treatment"].n_unique() == 9


def test_the_series_reads_by_unit_and_gives_back_each_windows_metric(crossed):
    ledger, stage, _, _ = crossed

    frame = stages.series(ledger, stage, columns=["net"])
    again = (
        frame.group_by(["treatment", "seed", "window"])
        .agg(pl.col("net").mean())
        .sort(["treatment", "seed", "window"])
    )
    held = ledger.sql(
        "SELECT treatment, seed, window, value FROM response_table "
        "WHERE metric = 'net' ORDER BY treatment, CAST(seed AS INTEGER), window"
    )
    first = np.datetime64(drifting.day(300)).astype("datetime64[D]").astype(float)

    assert frame.columns == [
        "treatment",
        "treatment_name",
        "seed",
        "window",
        "unit",
        "jitter",
        "jitter value",
        "threshold",
        "threshold value",
        "limit",
        "limit value",
        "scorer_code",
        "net",
    ]
    assert len(frame) == 9 * 2 * 600 and frame["unit"].min() == first
    assert again["net"].to_list() == pytest.approx([row["value"] for row in held])
    assert frame.filter(pl.col("treatment") == 0)[
        "threshold value"
    ].unique().to_list() == [0.1]
    with pytest.raises(Refused, match="not among the series' columns"):
        stages.series(ledger, stage, columns=["earned"])


def test_a_stages_series_are_read_after_its_read_as_its_scores_are(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    stage = ruled.stage(factors=(ruled.threshold,))
    stages.register(ledger, stage)
    _run(ledger, stage)

    with pytest.raises(Refused, match="was not read"):
        stages.series(ledger, stage)


def test_a_stage_of_the_scorer_alone_fits_nothing_and_needs_no_anchor(crossed):
    ledger, stage, _, _ = crossed
    alone = ruled.stage(
        name="rules alone", factors=(ruled.threshold, ruled.limit), anchors=()
    )

    stages.register(ledger, alone)
    report = _run(ledger, alone)
    result = stages.read(ledger, alone)

    assert report.fits_computed == 0 and len(alone.pipelines) == 2
    assert result.read.chosen == {"threshold": 1, "limit": -1}
    assert [look["stage"] for look in stages.looks(ledger, factored.evaluation)] == [
        "rules",
        "rules alone",
    ]


@pytest.mark.parametrize(
    ("factor", "message"),
    [
        (dataclasses.replace(ruled.threshold, whole=True), "never a whole-plot"),
        (dataclasses.replace(ruled.threshold, centre=0.2), "sits at every scorer"),
        (dataclasses.replace(ruled.threshold, field="jitter"), "one of field, at"),
        (Factor("threshold", scorer_field="threshold"), "give field, centre and step"),
    ],
)
def test_register_refuses_a_scorers_factor_it_cannot_place(tmp_path, factor, message):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)

    with pytest.raises(Refused, match=message):
        stages.register(ledger, ruled.stage(factors=(factored.jitter, factor)))


def test_a_stage_registered_under_other_scorer_params_is_not_the_same_stage(crossed):
    ledger, stage, _, _ = crossed
    moved = dataclasses.replace(
        stage.evaluation, scorer_params=ruled.Rules(cost=0.4), name="dearer"
    )

    with pytest.raises(Refused, match="declares other evaluation"):
        stages.registration(ledger, dataclasses.replace(stage, evaluation=moved))


def test_the_scorers_nomination_is_checked_on_the_rows_held_back(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    clockless.ingest(ledger)
    stage = ruled.fold_stage()
    stages.register(ledger, stage)
    _run(ledger, stage)
    result = stages.read(ledger, stage)

    planned = stages.plan_check(ledger, stage)
    assert planned is not None and len(planned) == 2
    for evaluation, listed in planned:
        assert not runs.run(ledger, listed, evaluation, code_root=REPO).failed
    found = stages.held_back(ledger, stage)
    own = stages.fitted(ledger, stage)

    assert result.read.chosen == {"threshold": 1}
    assert planned[0][0].scorer_params == ruled.Rules()
    assert planned[1][0].scorer_params == ruled.Rules(threshold=0.15)
    assert [p.id for p in planned[0][1]] == [p.id for p in planned[1][1]]
    assert own is not None and own.gain.mean > 0
    assert found is not None and found.seeds == 2 and found.gain > 0


def test_the_command_line_runs_each_treatment_under_its_own_evaluation(
    tmp_path, capsys
):
    root = tmp_path / "ml-lab"
    ledger = Ledger(root)
    factored.ingest(ledger, factored.head(720))
    lab = ["--root", str(root)]

    assert cli.main([*lab, "register", "tests.ruling"]) == 0
    assert cli.main([*lab, "run", "tests.ruling"]) == 0
    out = capsys.readouterr().out
    assert "total over 3 evaluations" in out and "fits 42" in out
    assert cli.main([*lab, "read", "tests.ruling"]) == 0
    assert "read cli rules: nominated on all days" in capsys.readouterr().out
    scores = ledger.sql("SELECT COUNT(*) AS n FROM event_score")
    assert scores[0]["n"] == 5 * 2

    factored.ingest(ledger, factored.head(900))
    assert cli.main([*lab, "read", "tests.ruling"]) == 0
    assert "3 windows came after the read." in capsys.readouterr().out


def test_a_read_does_not_mix_two_versions_of_the_scorers_code(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    first = ruled.stage(name="first", factors=(ruled.threshold,))
    stages.register(ledger, first)
    _run(ledger, first)
    before = stages.read(ledger, first)
    corrected = dataclasses.replace(ruled.scorer, metrics=ruled_fixed.totals)
    again = ruled.stage(
        name="again",
        factors=(ruled.threshold,),
        evaluation=dataclasses.replace(ruled.evaluation, scorer=corrected),
    )
    stages.register(ledger, again)
    report = runs.run(
        ledger, again.under(again.evaluation), again.evaluation, code_root=REPO
    )
    with pytest.raises(Refused, match="2 versions of the scorer's code"):
        stages.read(ledger, again)
    assert _run(ledger, again).fits_computed == 0
    after = stages.read(ledger, again)

    assert report.scores_recorded == 2 and report.fits_computed == 0
    assert before.scorer_code and after.scorer_code
    assert before.scorer_code != after.scorer_code
    held = ledger.sql(
        "SELECT stage_name, scorer_code FROM event_read WHERE kind = 'stage' "
        "ORDER BY seq"
    )
    assert [(row["stage_name"], row["scorer_code"]) for row in held] == [
        ("first", before.scorer_code),
        ("again", after.scorer_code),
    ]
    codes = ledger.sql("SELECT DISTINCT scorer_code FROM response_table")
    assert [row["scorer_code"] for row in codes] == [after.scorer_code]
    both = ledger.sql("SELECT COUNT(DISTINCT scorer_code) AS n FROM event_score")
    assert both[0]["n"] == 2
    assert stages.series(ledger, again)["scorer_code"].unique().to_list() == [
        after.scorer_code
    ]


def test_a_grid_of_the_scorers_rules_is_read_with_its_level_means(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    stage = ruled.grid_stage()
    stages.register(ledger, stage)
    report = _run(ledger, stage)
    result = stages.read(ledger, stage)

    text = reports.report(ledger, stage, model=False).markdown()
    listed = stages.registration(ledger, stage)
    means = {mean.level: mean for mean in result.means}

    assert len(listed["treatments"]) == 15 and listed["design"]["resolution"] == 0
    assert report.fits_computed == 2 * len(listed["windows"])
    assert result.read.nominated and result.read.chosen["threshold"] > 0
    assert sorted(means) == [-2, -1, 1, 2] and means[-2].mean < means[-1].mean < 0
    assert {e.factor for e in result.read.interactions} >= {"threshold^2"}
    assert "given as a list and fitted by least squares" in text
    assert "| factor | level | gain over the reference level | se | t |" in text
    assert "| threshold | 0.1 |" in text and "| threshold | 0.5 |" in text
    frame = mixed.table(ledger, stage)
    assert sorted(frame["threshold value"].unique().to_list()) == pytest.approx(
        [0.1, 0.2, 0.3, 0.4, 0.5]
    )


def test_register_refuses_a_grids_factor_without_steps(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    loose = dataclasses.replace(factored.jitter, grid=True)

    with pytest.raises(Refused, match="declared by a centre and a step"):
        stages.register(ledger, factored.stage(factors=(loose, factored.skip)))


# Exploratory stages =================================================================


@pytest.fixture
def fitted(tmp_path) -> Ledger:
    """A ledger whose reference is fitted: one deciding stage, run and read."""
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    first = ruled.stage(name="first", factors=(ruled.threshold,))
    stages.register(ledger, first)
    _run(ledger, first)
    stages.read(ledger, first)
    return ledger


def test_an_exploratory_stage_grows_and_each_read_of_it_is_a_look(fitted):
    ledger = fitted
    narrow, wider = ruled.explore(-1, 1), ruled.explore(-2, -1, 1, 2)

    stages.register(ledger, narrow)
    assert _run(ledger, narrow).fits_computed == 0
    once = stages.read(ledger, narrow)
    with pytest.raises(Refused, match="was read already"):
        stages.read(ledger, narrow)
    stages.register(ledger, wider)
    assert _run(ledger, wider).fits_computed == 0
    twice = stages.read(ledger, wider)
    text = reports.report(ledger, wider, model=False).markdown()

    assert (once.reads, once.looks) == (1, 2) and (twice.reads, twice.looks) == (2, 3)
    assert once.exploratory and once.read.outcome.startswith("explored: the rule")
    assert twice.read.chosen == {"threshold": 1} and len(twice.means) == 4
    rows = ledger.sql(
        "SELECT stage_name, exploratory, reads, looks FROM event_read "
        "WHERE kind = 'stage' ORDER BY seq"
    )
    assert [tuple(row[k] for k in row.keys()) for row in rows] == [
        ("first", 0, 1, 1),
        ("explore", 1, 1, 2),
        ("explore", 1, 2, 3),
    ]
    held = ledger.sql(
        "SELECT COUNT(DISTINCT treatment) AS n FROM response_table "
        "WHERE stage_name = 'explore'"
    )
    assert held[0]["n"] == 5
    assert "An exploratory stage: this is read 2 of it" in text
    assert "have now been read 3 times" in text and "The stage decides nothing." in text
    assert "## The suggestion" in text and "| factor | reference | suggested |" in text
    assert "nominated on all days" in text.split("## Looks at these days")[1]


def test_what_an_exploratory_stage_suggests_is_not_tested_on_its_own_evidence(fitted):
    ledger = fitted
    stage = ruled.explore(-1, 1)
    stages.register(ledger, stage)
    _run(ledger, stage)
    stages.read(ledger, stage)

    for check in (stages.forward, stages.plan_check, stages.held_back):
        with pytest.raises(Refused, match="is exploratory and has no nomination"):
            check(ledger, stage)
    with pytest.raises(Refused, match="every treatment it had, and 1 are gone"):
        stages.register(ledger, ruled.explore(1, 2))
    with pytest.raises(Refused, match="declares other question"):
        stages.register(
            ledger, dataclasses.replace(ruled.explore(-1, 1, 2), question="other?")
        )


def test_an_exploratory_stage_is_refused_where_it_would_fit(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)

    with pytest.raises(Refused, match="an exploratory stage fits nothing"):
        stages.register(ledger, ruled.explore(-1, 1))
    with pytest.raises(Refused, match="an exploratory stage fits nothing"):
        stages.register(ledger, ruled.stage(name="fits", exploratory=True))


def test_a_deciding_stage_says_where_an_explored_level_came_from(fitted):
    ledger = fitted
    explore = ruled.explore(-1, 1)
    stages.register(ledger, explore)
    _run(ledger, explore)
    suggested = stages.read(ledger, explore)
    step = dataclasses.replace(ruled.far, grid=False)
    confirm = ruled.grid_stage(
        name="confirm", factors=(step,), design=None, terms="main"
    )
    moved = dataclasses.replace(
        ruled.wide, scorer_params=ruled.Rules(threshold=0.4), name="moved"
    )
    centred = dataclasses.replace(step, centre=0.4)
    recentred = dataclasses.replace(
        confirm, name="recentred", evaluation=moved, factors=(centred,)
    )

    stages.register(ledger, confirm)
    stages.register(ledger, recentred)
    _run(ledger, confirm)
    stages.read(ledger, confirm)
    text = reports.report(ledger, confirm, model=False).markdown()

    assert suggested.read.chosen == {"threshold": 1}
    assert stages.registration(ledger, confirm)["explored"] == [
        {"stage": "explore", "as": "treatment"}
    ]
    assert stages.registration(ledger, recentred)["explored"] == [
        {"stage": "explore", "as": "reference"}
    ]
    assert "The exploratory stage explore read these same windows" in text
    assert "pointed to a treatment of this stage" in text
    assert "confirmed only after a check on later windows or on held-back rows." in text


def test_the_command_line_reads_an_exploratory_stage_and_will_not_fit_for_it(
    tmp_path, capsys
):
    root = tmp_path / "ml-lab"
    ledger = Ledger(root)
    factored.ingest(ledger)
    lab = ["--root", str(root)]
    for verb in ("register", "run", "read"):
        assert cli.main([*lab, verb, "tests.ruling"]) == 0
    capsys.readouterr()

    assert cli.main([*lab, "register", "tests.exploring"]) == 0
    assert cli.main([*lab, "run", "tests.exploring"]) == 0
    assert "fits 0" in capsys.readouterr().out
    assert cli.main([*lab, "read", "tests.exploring"]) == 0
    out = capsys.readouterr().out
    assert "read explore: explored: the rule would" in out
    assert "An exploratory stage: this is read 1 of it" in out
    assert cli.main([*lab, "read", "tests.exploring"]) == 0
    assert "explore was read already" in capsys.readouterr().out
    assert len(ledger.sql("SELECT * FROM event_read WHERE kind = 'forward'")) == 0

    about = [p.id for p in exploring.stage.pipelines]
    note(ledger, "a bad machine", about=about, tag="retract")
    assert cli.main([*lab, "run", "tests.exploring"]) == 1
    assert "is exploratory and this run would fit 20 models" in capsys.readouterr().err
