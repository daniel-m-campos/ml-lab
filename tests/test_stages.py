"""Stages on a world whose factors have planted effects (``tests/factored.py``)."""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import pytest

from ml_lab import reads, reports, runs, stages
from ml_lab.designs import Column, add_factor
from ml_lab.ledger import Ledger, Refused
from ml_lab.reads import NOMINATED, Rule
from ml_lab.stages import Anchored, Factor, Response, Status
from tests import factored

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


def _ledger(tmp_path_factory, name: str) -> Ledger:
    ledger = Ledger(tmp_path_factory.mktemp(name) / "ml-lab")
    factored.ingest(ledger)
    return ledger


def _run(ledger: Ledger, stage: stages.Stage, extra=()):
    report = runs.run(
        ledger, [*stage.pipelines, *extra], stage.evaluation, code_root=REPO
    )
    assert not report.failed
    return report


@pytest.fixture(scope="module")
def fresh(tmp_path_factory) -> Ledger:
    """A ledger with the dataset and no stage."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ML_LAB_ACTOR", "tester")
        return _ledger(tmp_path_factory, "fresh")


@pytest.fixture(scope="module")
def screen(tmp_path_factory) -> tuple[Ledger, stages.Stage, stages.StageRead]:
    """The three-factor stage registered, run and read once."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ML_LAB_ACTOR", "tester")
        ledger = _ledger(tmp_path_factory, "screen")
        stage = factored.stage()
        stages.register(ledger, stage)
        _run(ledger, stage)
        return ledger, stage, stages.read(ledger, stage)


# Registering ========================================================================


def test_register_records_the_design_the_rule_and_the_power_statement(screen):
    ledger, stage, _ = screen

    (held,) = ledger.sql("SELECT * FROM event_stage")
    table = stages.power_statement(ledger, stage)

    assert (held["name"], held["treatments"], held["deciding"]) == ("screen", 9, "ic")
    assert held["resolution"] == 5
    assert [row.effect for row in table] == [0.0, 0.01, 0.03]
    assert 0.14 < table[0].nominates < 0.26
    assert table[0].nominates < table[1].nominates < table[2].nominates


def test_a_studys_record_is_kept_by_its_folds_whatever_the_scorer(screen):
    ledger, stage, _ = screen
    other = dataclasses.replace(stage.evaluation, scorer_params=2.0, name="other")

    assert [look["stage"] for look in stages.looks(ledger, other)] == ["screen"]


def test_register_records_each_factor_with_its_absolute_levels(screen):
    ledger, _, _ = screen

    rows = ledger.sql("SELECT name, status, numeric, tried, levels FROM factor_current")

    assert {r["name"]: (r["status"], r["numeric"], r["tried"]) for r in rows} == {
        "jitter": (Status.OPEN, 1, 2),
        "skip": (Status.OPEN, 0, 1),
        "salt": (Status.OPEN, 0, 1),
    }
    jitter = next(r for r in rows if r["name"] == "jitter")
    assert jitter["levels"] == (
        '{"-1":{"params.jitter":0.2},"1":{"params.jitter":1.0}}'
    )


def test_register_again_writes_nothing_and_a_changed_stage_needs_a_new_name(screen):
    ledger, stage, _ = screen
    before = len(ledger.events())

    again = stages.register(ledger, stage)

    assert len(ledger.events()) == before
    assert again == ledger.sql("SELECT id FROM event_stage")[0]["id"]
    changed = dataclasses.replace(stage, rule=Rule(bar=0.9))
    with pytest.raises(Refused, match="does not change"):
        stages.register(ledger, changed)


def test_a_treatment_scored_before_its_stage_is_registered_is_refused(tmp_path_factory):
    ledger = _ledger(tmp_path_factory, "early")
    stage = factored.stage(seeds=(), seeded=None)
    early = stage.treatments[1].pipeline
    runs.run(ledger, [early], stage.evaluation, code_root=REPO)

    with pytest.raises(Refused, match="already have scores"):
        stages.register(ledger, stage)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"effects": ()}, "name the effect sizes"),
        ({"deciding": "sharpe"}, "has no direction"),
        ({"seeded": None}, "seeds need seeded"),
        (
            {"factors": (Factor("jitter", low=factored.jitter.low), factored.skip)},
            "give field, centre and step",
        ),
        (
            {"factors": (Factor("same", options=(factored.reference,)), factored.skip)},
            "declares nothing the reference does not",
        ),
        (
            {
                "factors": (
                    Factor(
                        "mixed",
                        low=factored.reference.with_params(jitter=0.2),
                        high=factored.reference.with_params(salt=1),
                    ),
                    factored.skip,
                )
            },
            "moves the same fields at every level",
        ),
        ({"rule": Rule(together=6)}, "too few to reach a bar"),
    ],
)
def test_register_refuses_a_stage_it_cannot_stand_behind(fresh, fields, message):
    with pytest.raises(Refused, match=message):
        stages.register(fresh, factored.stage(**fields))


def test_register_refuses_a_design_over_other_factors(fresh):
    stage = factored.stage()
    other = factored.stage(factors=(factored.jitter, factored.skip)).layout

    with pytest.raises(Refused, match="the design is over"):
        stages.register(fresh, dataclasses.replace(stage, design=other))


# Reading ============================================================================


def test_a_stage_is_not_read_before_it_is_registered_or_run(fresh):
    stage = factored.stage(name="unrun")

    with pytest.raises(Refused, match="is not registered"):
        stages.read(fresh, stage)
    stages.register(fresh, stage)
    with pytest.raises(Refused, match="have no score"):
        stages.read(fresh, stage)
    assert stages.recorded(fresh, stage) is None
    assert stages.fitted(fresh, stage) is None


def test_read_finds_the_planted_effects_and_nominates_on_all_days(screen):
    _, _, result = screen
    effects = {e.factor: e for e in result.read.effects}

    assert effects["jitter"].t < -2 and effects["skip"].t < -5
    assert result.read.chosen["jitter"] == -1 and result.read.chosen["skip"] == 0
    assert result.read.nominated and result.read.outcome == NOMINATED
    assert result.levels["jitter"] == "0.2" and result.levels["skip"] == "reference"
    assert len(result.labels) == 10 and set(result.days) == {60}


def test_read_describes_every_response_and_the_noise(screen):
    _, _, result = screen

    assert set(result.grid.effects) == {"ic", "money"}
    assert result.grid.cells == 6 and 1 <= result.grid.clear <= 6
    assert result.grid.by_chance < result.grid.clear
    assert result.seed_sd is not None and result.seed_sd > 0
    assert result.read.curvature is not None
    assert result.copies == () and result.anchors == ()


def test_a_stage_is_read_once_and_the_read_is_kept(screen):
    ledger, stage, result = screen

    with pytest.raises(Refused, match="was read already: nominated on all days"):
        stages.read(ledger, stage)
    kept = stages.recorded(ledger, stage)

    assert kept is not None and kept.at is not None
    assert kept.read.chosen == result.read.chosen
    assert kept.read.statistic == result.read.statistic
    assert kept.read.effects[0].by_window.tolist() == (
        result.read.effects[0].by_window.tolist()
    )
    assert stages.looks(ledger, stage.evaluation) == [
        {
            "stage": "screen",
            "at": kept.at,
            "actor": "tester",
            "bar": 0.8,
            "outcome": NOMINATED,
        }
    ]
    assert (result.looks, result.false_expected) == (1, pytest.approx(0.2))


def test_the_treatment_as_fitted_is_read_beside_its_prediction(screen):
    ledger, stage, result = screen

    own = stages.fitted(ledger, stage)

    assert result.read.row is not None
    assert own is not None and own.predicted == result.read.predicted
    assert own.gain.mean > 0 and own.gain.t > 2
    assert len(own.gain.by_window) == 10


def test_views_list_every_treatment_with_its_levels_and_scores(screen):
    ledger, _, result = screen

    listed = ledger.sql("SELECT * FROM stage_treatment ORDER BY treatment, seed")
    scores = ledger.sql("SELECT COUNT(*) AS n FROM response_table WHERE metric = 'ic'")
    (read,) = ledger.sql("SELECT * FROM event_read")

    assert len(listed) == 18
    assert listed[0]["levels"] == '{"jitter":0,"skip":0,"salt":0}'
    assert listed[2]["said"] == (
        '{"jitter":"0.2","skip":"reference","salt":"reference"}'
    )
    assert scores == [{"n": 180}]
    assert read["treatment"] == result.treatment
    kept = stages.recorded(ledger, screen[1])
    assert kept is not None and kept.components == result.components
    assert result.components is not None and result.components.seeds == 2
    assert result.components.degrees == 8 - 4
    assert [label for label, _ in result.components.effects] == [
        "jitter",
        "skip",
        "salt",
    ]
    assert (read["stage_name"], read["outcome"], read["looks"]) == (
        "screen",
        NOMINATED,
        1,
    )


def test_a_changed_stage_is_not_read_under_the_registered_name(screen):
    ledger, stage, _ = screen

    with pytest.raises(Refused, match="declares other treatments"):
        stages.recorded(ledger, dataclasses.replace(stage, seeds=(1, 2, 3)))


@pytest.mark.parametrize(
    ("fields", "part"),
    [
        ({"responses": (Response("money", fixed=True),)}, "responses"),
        ({"spread": 0.05}, "power inputs"),
        ({"effects": (0.02,)}, "power inputs"),
        ({"question": "another question"}, "question"),
        ({"rule": Rule(bar=0.9)}, "rule"),
    ],
)
def test_every_part_a_read_takes_from_a_stage_is_held_to_its_registration(
    screen, fields, part
):
    ledger, stage, _ = screen

    with pytest.raises(Refused, match=f"declares other {part} than it registered"):
        stages.recorded(ledger, dataclasses.replace(stage, **fields))


# A second stage on the same days ====================================================


def test_a_later_stage_anchors_on_earlier_treatments_and_counts_the_looks(
    tmp_path_factory,
):
    ledger = _ledger(tmp_path_factory, "grown")
    first = factored.stage(
        name="first", factors=(factored.skip, factored.salt), responses=()
    )
    stages.register(ledger, first)
    _run(ledger, first)
    stages.read(ledger, first)
    still = Factor("still", options=(factored.reference.with_params(jitter=0.0),))
    second = factored.stage(
        name="second",
        factors=(factored.skip, factored.salt, still),
        design=add_factor(first.layout, still.column),
        responses=(Response("ic"), Response("money", "payoff per date", fixed=True)),
    )

    with pytest.raises(Refused, match="names no anchors"):
        stages.register(ledger, second)
    anchored = dataclasses.replace(second, anchors=tuple(first.pipelines[:2]))
    stages.register(ledger, anchored)
    carried = ledger.sql(
        "SELECT DISTINCT treatment, carried FROM stage_treatment "
        "WHERE stage_name = 'second'"
    )
    assert [r["carried"] for r in sorted(carried, key=lambda r: r["treatment"])] == (
        [1] * 4 + [0] * 4
    )

    assert {a.state for a in stages.anchors(ledger, anchored)} == {Anchored.PENDING}
    with pytest.raises(Refused, match="anchors do not reproduce"):
        stages.read(ledger, anchored)

    factored.SCALE[0] = 1.5
    try:
        _run(ledger, anchored)
    finally:
        factored.SCALE[0] = 1.0
    moved = stages.anchors(ledger, anchored)
    assert {a.state for a in moved} == {Anchored.DIFFERS}
    assert "2020-10-27" in moved[0].detail
    with pytest.raises(Refused, match="differs"):
        stages.read(ledger, anchored)


def test_anchors_that_reproduce_let_the_stage_be_read(tmp_path_factory):
    ledger = _ledger(tmp_path_factory, "anchored")
    first = factored.stage(name="first", factors=(factored.skip, factored.salt))
    stages.register(ledger, first)
    _run(ledger, first)
    stages.read(ledger, first)
    still = Factor("still", options=(factored.reference.with_params(jitter=0.0),))
    second = factored.stage(
        name="second",
        factors=(factored.skip, factored.salt, still),
        design=add_factor(first.layout, still.column),
        responses=(Response("ic"), Response("money", "payoff per date", fixed=True)),
        anchors=tuple(first.pipelines[:2]),
    )
    stages.register(ledger, second)

    report = _run(ledger, second)
    result = stages.read(ledger, second)

    assert report.fits_computed == 10 * (8 + 2)
    assert {a.state for a in result.anchors} == {Anchored.REPRODUCED}
    assert (result.looks, result.false_expected) == (2, pytest.approx(0.4))
    assert result.fixed == ("money",) and result.grid.cells == 3
    assert set(result.grid.effects) == {"ic", "money"}
    assert len(result.copies) == 4 and all("still=0.0" in c for c in result.copies)
    assert [look["stage"] for look in stages.looks(ledger, second.evaluation)] == [
        "first",
        "second",
    ]


def test_a_combination_the_design_did_not_run_is_fitted_after_the_read(
    tmp_path_factory,
):
    """In the half fraction the salt's contrast is also the interaction of the other
    two, which is real here, so the salt is nominated and its own fit shows nothing.
    """
    ledger = _ledger(tmp_path_factory, "half")
    calm = Factor("calm", options=(factored.reference.with_params(jitter=0.2),))
    stage = factored.stage(
        name="half",
        factors=(calm, factored.skip, factored.salt),
        size=4,
        rule=Rule(threshold=2.0),
    )
    stages.register(ledger, stage)
    _run(ledger, stage)

    result = stages.read(ledger, stage)

    assert stage.layout.aliases().mains["salt"] == ("calm:skip",)
    assert result.read.chosen == {"calm": 0, "skip": 0, "salt": 1}
    assert result.read.row is None and stages.fitted(ledger, stage) is None
    chosen = list(stage.nominated(result.read.chosen).values())
    _run(ledger, stage, chosen)
    own = stages.fitted(ledger, stage)
    assert own is not None and own.predicted > 0.01
    assert abs(own.gain.mean) < own.predicted / 2


# Days that come later ===============================================================


def test_a_nomination_is_tested_on_the_windows_that_come_after(tmp_path_factory):
    ledger = Ledger(tmp_path_factory.mktemp("forward") / "ml-lab")
    factored.ingest(ledger, factored.head(720))
    stage = factored.stage()
    stages.register(ledger, stage)
    _run(ledger, stage)
    result = stages.read(ledger, stage)
    own = stages.fitted(ledger, stage)
    assert len(result.labels) == 7 and own is not None
    assert stages.forward(ledger, stage) is None

    factored.ingest(ledger, factored.head(900))
    assert stages.forward(ledger, stage) is None
    reference = list(stage.replicates[stage.layout.reference].values())
    chosen = list(stage.nominated(result.read.chosen).values())
    report = runs.run(ledger, [*reference, *chosen], stage.evaluation, code_root=REPO)
    found = stages.forward(ledger, stage)
    again = stages.forward(ledger, stage)

    assert (report.fits_computed, report.fits_reused) == (3 * 4, 7 * 4)
    assert found is not None and again is not None
    assert found.labels == ("2021-12-21", "2022-02-19", "2022-04-20")
    assert found.days == (60, 60, 60) and found.evaluation != result.evaluation
    assert found.before == pytest.approx(own.gain.mean)
    assert found.gain.mean > 0 and len(found.gain.by_window) == 3
    kinds = ledger.sql("SELECT kind FROM event_read ORDER BY seq")
    assert [row["kind"] for row in kinds] == ["stage", "forward"]
    kept = stages.recorded(ledger, stage)
    assert kept is not None and kept.labels == result.labels
    assert len(stages.looks(ledger, stage.evaluation)) == 1
    with pytest.raises(Refused, match="names no anchors"):
        stages.register(ledger, factored.stage(name="later", size=4))


def test_an_effect_is_compared_across_a_move_of_the_reference(tmp_path_factory):
    ledger = _ledger(tmp_path_factory, "moved")
    first = factored.stage(name="first", factors=(factored.jitter, factored.salt))
    stages.register(ledger, first)
    _run(ledger, first)
    stages.read(ledger, first)
    calm = factored.reference.with_params(jitter=0.2).named("calm")
    moved = factored.stage(
        name="moved",
        reference=calm,
        factors=(
            Factor(
                "jitter",
                low=calm.with_params(jitter=0.1),
                high=calm.with_params(jitter=0.3),
            ),
            Factor("salt", options=(calm.with_params(salt=1),)),
        ),
        anchors=tuple(first.pipelines[:2]),
    )
    stages.register(ledger, moved)
    with pytest.raises(Refused, match="was not"):
        stages.carried(ledger, first, moved)
    _run(ledger, moved)
    stages.read(ledger, moved)

    rows = {row.factor: row for row in stages.carried(ledger, first, moved)}

    assert set(rows) == {"jitter", "salt"}
    slope = rows["jitter"]
    assert (slope.level, slope.unit) == ("slope", "per unit of params.jitter")
    assert slope.earlier < 0 and slope.later < 0 and slope.windows == 10
    assert slope.difference == pytest.approx(slope.later - slope.earlier)
    assert rows["salt"].unit == "the option"


# The registry =======================================================================


def test_options_tried_are_counted_and_a_factor_is_settled(tmp_path_factory):
    ledger = _ledger(tmp_path_factory, "registry")
    first = factored.stage(name="first", factors=(factored.skip, factored.salt))
    stages.register(ledger, first)
    _run(ledger, first)
    stages.read(ledger, first)
    wide = factored.stage(
        name="wide",
        factors=(factored.skip, factored.other_salts),
        anchors=(first.pipelines[0],),
    )

    stages.register(ledger, wide)
    stages.settle(ledger, wide.evaluation, "skip", Status.REFERENCE, "much worse")

    current = {
        r["name"]: (r["status"], r["tried"], r["text"])
        for r in ledger.sql("SELECT * FROM factor_current")
    }
    assert current["salt"][:2] == (Status.OPEN, 3)
    assert current["skip"] == (Status.REFERENCE, 1, "much worse")
    with pytest.raises(Refused, match="settle takes a factor registered"):
        stages.settle(ledger, wide.evaluation, "depth", Status.OPEN, "new")
    with pytest.raises(Refused, match="settle takes a factor registered"):
        stages.settle(ledger, wide.evaluation, "skip", "done", "why")


def test_seed_spread_is_a_floor_from_seed_noise_alone():
    stage = factored.stage()

    assert stages.seed_spread(0.04, stage) == pytest.approx(0.04 * (2 / 8) ** 0.5)
    twin = dataclasses.replace(factored.jitter, name="twin")
    plain = factored.stage(factors=(factored.jitter, twin), seeds=(1,))
    assert stages.seed_spread(0.04, plain) == pytest.approx(0.04 / 2)


# Terms past the main effects ========================================================


def test_a_stage_reads_the_terms_it_registered(tmp_path_factory):
    ledger = Ledger(tmp_path_factory.mktemp("terms") / "ml-lab")
    factored.ingest(ledger, factored.head(720))
    stage = factored.stage(name="characterize", terms="interactions")
    stages.register(ledger, stage)
    _run(ledger, stage)

    result = stages.read(ledger, stage)
    kept = stages.recorded(ledger, stage)
    text = reports.report(ledger, stage, model=False).markdown()

    (listed,) = ledger.sql("SELECT terms FROM event_stage")
    assert listed["terms"] == "interactions" and result.read.terms == "interactions"
    assert [e.factor for e in result.read.interactions] == [
        "jitter:skip",
        "jitter:salt",
        "skip:salt",
    ]
    assert kept is not None and kept.read.joined == result.read.joined
    assert [e.mean for e in kept.read.interactions] == [
        e.mean for e in result.read.interactions
    ]
    assert "## Interactions" in text
    assert "| term | effect | se | 95% interval | t | took part |" in text
    assert "holds every two-factor interaction." in text
    with pytest.raises(Refused, match="declares other terms than it registered"):
        stages.recorded(ledger, dataclasses.replace(stage, terms="main"))


# Numeric factors by centre and step =================================================


def test_a_stepped_factor_builds_the_pipeline_at_any_level():
    reference = factored.reference
    linear = Factor("jitter", field="jitter", centre=0.6, step=0.4, axial=1.5)
    ratio = Factor("jitter", field="jitter", centre=0.6, step=2.0, scale="log")
    whole = Factor("skip", field="skip", centre=4, step=1, integer=True, axial=1.5)
    several = Factor(
        "both",
        centre=0.6,
        step=0.4,
        at=lambda value: reference.with_params(jitter=value, salt=7),
    )

    assert [linear.value(level) for level in (-2, -1, 0, 1, 2)] == [
        0.0,
        0.2,
        0.6,
        1.0,
        1.2,
    ]
    assert [ratio.value(level) for level in (-1, 0, 1)] == [0.3, 0.6, 1.2]
    assert whole.value(-1) == 3 and isinstance(whole.value(-1), int)
    assert linear.variant(0, reference) is None
    low, moved = linear.variant(-1, reference), several.variant(1)
    assert low is not None and factored.jitter.low is not None and moved is not None
    assert low == factored.jitter.low and low.id == factored.jitter.low.id
    assert linear.column == Column("jitter", numeric=True, axial=1.5)
    assert moved.name == "1" and moved.params.salt == 7
    with pytest.raises(Refused, match="level 2 is 5.5, not a whole number"):
        whole.value(2)
    with pytest.raises(Refused, match="has a level only where it was given a pipeline"):
        factored.jitter.value(1)
    with pytest.raises(Refused, match="has no level 2"):
        factored.jitter.variant(2)


@pytest.mark.parametrize(
    ("factor", "message"),
    [
        (Factor("jitter", field="jitter", centre=0.5, step=0.4), "centre is 0.5"),
        (Factor("jitter", field="jitter", centre=0.6, step=0.0), "a step above zero"),
        (Factor("jitter", field="jitter", centre=0.6, step=0.5, scale="log"), "ratio"),
        (Factor("jitter", centre=0.6, step=0.4), "one of field, at and scorer_field"),
        (Factor("jitter", field="missing", centre=0.6, step=0.4), "missing=None"),
        (
            Factor(
                "jitter", field="jitter", centre=0.6, step=0.4, low=factored.reference
            ),
            "give field, centre and step",
        ),
        (
            Factor(
                "jitter",
                centre=0.6,
                step=0.4,
                at=lambda value: factored.reference.with_params(jitter=value + 0.1),
            ),
            "at\\(centre\\) is not the reference pipeline",
        ),
    ],
)
def test_register_refuses_a_stepped_factor_off_the_reference(fresh, factor, message):
    stage = factored.stage(name="stepped", factors=(factor, factored.skip))

    with pytest.raises(Refused, match=message):
        stages.register(fresh, stage)


def test_a_stepped_factor_is_read_with_its_squared_term(tmp_path_factory):
    ledger = Ledger(tmp_path_factory.mktemp("surface") / "ml-lab")
    factored.ingest(ledger, factored.head(720))
    jitter = Factor("jitter", field="jitter", centre=0.6, step=0.4)
    stage = factored.stage(
        name="surface", factors=(jitter, factored.skip), terms="quadratic"
    )
    plain = factored.stage(name="plain", factors=(factored.jitter, factored.skip))
    stages.register(ledger, stage)
    _run(ledger, stage)

    result = stages.read(ledger, stage)
    listed = stages.registration(ledger, stage)

    assert [p.id for p in stage.pipelines] == [p.id for p in plain.pipelines]
    assert listed["factors"][0]["steps"] == {
        "centre": 0.6,
        "step": 0.4,
        "scale": "linear",
        "axial": 1.0,
    }
    assert listed["factors"][0]["levels"] == {
        "-1": {"params.jitter": 0.2},
        "1": {"params.jitter": 1.0},
    }
    assert listed["factors"][1]["steps"] is None
    assert [e.factor for e in result.read.interactions] == ["jitter^2", "jitter:skip"]
    assert result.read.curvature is None and result.read.terms == "quadratic"


# What the power statement takes =====================================================


def test_a_first_stage_names_its_spread_and_is_shown_a_worse_case(tmp_path_factory):
    ledger = _ledger(tmp_path_factory, "first")
    stage = factored.stage()

    with pytest.raises(Refused, match="has no spread to carry"):
        stages.register(ledger, dataclasses.replace(stage, spread=None))
    stages.register(ledger, stage)
    listed = stages.registration(ledger, stage)
    power = listed["power"]

    assert listed["asked"] == {
        "spread": 0.02,
        "persistence": None,
        "correlation": None,
        "together": None,
    }
    assert listed["rule"]["together"] == 1 and power["carried"] is None
    assert (power["persistence"], power["correlation"]) == (0.0, 0.0)
    assert power["assumed"] == ["persistence", "correlation"]
    assert power["pessimistic"]["persistence"] == 0.3
    assert power["pessimistic"]["correlation"] == 0.3
    assert [row["effect"] for row in power["pessimistic"]["table"]] == [0.0, 0.01, 0.03]
    assert (
        power["pessimistic"]["table"][0]["nominates"] > power["table"][0]["nominates"]
    )


def test_windows_flip_in_pairs_when_the_persistence_is_past_the_line(tmp_path_factory):
    ledger = _ledger(tmp_path_factory, "pairs")
    stage = factored.stage(persistence=0.3, correlation=0.1)

    stages.register(ledger, stage)
    listed = stages.registration(ledger, stage)

    assert listed["rule"]["together"] == 2 and listed["power"]["assumed"] == []
    assert listed["power"]["pessimistic"] is None
    with pytest.raises(Refused, match="declares other rule than it registered"):
        stages.registration(ledger, dataclasses.replace(stage, rule=Rule(together=1)))


def test_a_later_stage_carries_what_the_last_read_measured(tmp_path_factory):
    ledger = Ledger(tmp_path_factory.mktemp("carried") / "ml-lab")
    factored.ingest(ledger, factored.head(720))
    first = factored.stage()
    stages.register(ledger, first)
    _run(ledger, first)
    result = stages.read(ledger, first)
    later = factored.stage(
        name="later",
        spread=None,
        seeds=(1, 2, 3, 4),
        factors=(factored.jitter, factored.skip, factored.other_salts),
        anchors=tuple(first.replicates[1].values()),
    )

    stages.register(ledger, later)
    power = stages.registration(ledger, later)["power"]

    noise = result.components
    assert noise is not None and noise.within is not None and noise.compared is not None
    assert power["carried"] == "screen" and "persistence" not in power["assumed"]
    assert power["persistence"] == max(result.read.persistence, 0.0)
    within = max(noise.unit or 0.0, 0.0) + noise.compared / 4
    expected = max(noise.average, 0.0) + within * reads.reach(later.layout)
    assert power["spread"] == pytest.approx(expected**0.5)
    assert power["spread"] != pytest.approx(result.read.spread)


# The same recipe against itself =====================================================


def test_the_reference_read_against_itself_nominates_at_the_rules_rate(
    tmp_path_factory,
):
    ledger = Ledger(tmp_path_factory.mktemp("same") / "ml-lab")
    factored.ingest(ledger)
    stage = factored.stage(reference_seeds=(1, 2, 3, 4, 5, 6, 7, 8))
    stages.register(ledger, stage)
    assert stages.same_recipe(ledger, stage) is None
    _run(ledger, stage)
    stages.read(ledger, stage)
    before = len(ledger.events())

    found = stages.same_recipe(ledger, stage)
    text = reports.report(ledger, stage, model=False).markdown()

    assert found is not None and len(ledger.events()) == before
    assert (found.seeds, found.splits) == (8, 35)
    assert found.expected == pytest.approx(0.2, abs=0.05)
    assert found.nominated <= 0.6
    assert "The same recipe against itself: the reference's 8 seeds" in text


# A stage that ended up uneven =======================================================


def test_a_stage_with_fits_missing_is_read_on_the_scores_it_has(tmp_path_factory):
    ledger = Ledger(tmp_path_factory.mktemp("uneven") / "ml-lab")
    factored.ingest(ledger)
    stage = factored.stage()
    stages.register(ledger, stage)
    gone = {stage.replicates[1][2].id, *(p.id for p in stage.replicates[3].values())}
    kept = [p for p in stage.pipelines if p.id not in gone]
    assert not runs.run(ledger, kept, stage.evaluation, code_root=REPO).failed

    with pytest.raises(Refused, match="lab read --uneven"):
        stages.read(ledger, stage)
    result = stages.read(ledger, stage, uneven=True)
    again = stages.recorded(ledger, stage)
    text = reports.report(ledger, stage, model=False).markdown()

    assert again is not None and again.missing == result.missing
    assert len(result.missing) == 3 and result.components is None
    assert all("seed" in name for name in result.missing)
    assert all(np.isfinite(e.mean) and np.isfinite(e.se) for e in result.read.effects)
    assert "The stage is uneven: 3 of its" in text
    assert len(mixed_rows := stages.run_scores(ledger, stage)) == len(stage.treatments)
    assert [len(seeds) for seeds in mixed_rows].count(0) == 1


def test_an_uneven_read_needs_the_reference(tmp_path_factory):
    ledger = Ledger(tmp_path_factory.mktemp("no_reference") / "ml-lab")
    factored.ingest(ledger)
    stage = factored.stage()
    stages.register(ledger, stage)
    gone = {p.id for p in stage.replicates[stage.layout.reference].values()}
    kept = [p for p in stage.pipelines if p.id not in gone]
    assert not runs.run(ledger, kept, stage.evaluation, code_root=REPO).failed

    with pytest.raises(Refused, match="the reference has no score"):
        stages.read(ledger, stage, uneven=True)
