"""The read on designs whose effects are planted, and its level by simulation."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ml_lab.designs import Column, Design, fraction
from ml_lab.identity import Refused
from ml_lab.reads import (
    NOMINATED,
    NOT_NOMINATED,
    Rule,
    grid,
    power,
    power_markdown,
    read,
)

DAYS = (21, 21, 21, 21, 21, 21, 21, 21)


def _plain(names: str) -> list[Column]:
    return [Column(name) for name in names]


def _planted(
    design: Design,
    gains: dict[str, float],
    windows: int = 8,
    noise: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Each treatment's response per window: the factors' gains at its levels, plus a
    level per window every treatment shares and noise of its own.
    """
    random = np.random.default_rng(seed)
    levels = design.levels.astype(float)
    slope = np.array([gains.get(name, 0.0) for name in design.factors])
    shared = np.round(10 * random.standard_normal(windows))
    own = noise * random.standard_normal((len(levels), windows))
    return (levels @ slope)[:, None] + shared[None, :] + own


def _by_name(result) -> dict[str, float]:
    return {effect.factor: effect.mean for effect in result.effects}


def test_effects_are_recovered_and_the_window_level_cancels():
    design = fraction(_plain("abcdef"), 16)
    values = _planted(design, {"a": 0.5, "c": -0.25})

    result = read(design, values, DAYS, Rule())

    assert _by_name(result) == pytest.approx(
        {"a": 0.5, "b": 0, "c": -0.25, "d": 0, "e": 0, "f": 0}, abs=1e-12
    )
    assert result.chosen == {"a": 1, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0}
    assert result.predicted == pytest.approx(0.5)


def test_numeric_effect_is_the_gain_of_one_step_from_the_centre():
    design = fraction([Column("depth", numeric=True), Column("rate", numeric=True)])
    values = _planted(design, {"depth": -0.3, "rate": 0.2})

    result = read(design, values, DAYS, Rule())

    assert _by_name(result) == pytest.approx({"depth": -0.3, "rate": 0.2})
    assert result.chosen == {"depth": -1, "rate": 1}
    assert result.predicted == pytest.approx(0.5)
    assert result.row is not None
    assert design.levels[result.row].tolist() == [-1, 1]


def test_a_smaller_response_is_better_under_min():
    design = fraction(_plain("abc"))
    values = _planted(design, {"a": 0.5, "b": -0.5})

    result = read(design, values, DAYS, Rule(), direction="min")

    assert _by_name(result) == pytest.approx({"a": -0.5, "b": 0.5, "c": 0})
    assert result.chosen == {"a": 0, "b": 1, "c": 0}


def test_effect_is_weighted_by_days():
    design = fraction(_plain("ab"))
    values = _planted(design, {}, windows=4)
    values[design.levels[:, 0] == 1] += np.array([1.0, 1.0, 1.0, 5.0])

    result = read(design, values, (10, 10, 10, 30), Rule(bar=0.5))

    assert _by_name(result)["a"] == pytest.approx((10 + 10 + 10 + 150) / 60)


def test_clear_effect_is_nominated_on_all_days_and_noise_is_not():
    design = fraction(_plain("abcdef"), 16)

    found = read(design, _planted(design, {"b": 1.0}, noise=0.5), DAYS, Rule())
    empty = read(design, _planted(design, {}, noise=0.5, seed=3), DAYS, Rule(bar=0.95))

    assert found.nominated and found.outcome == NOMINATED
    assert found.chosen["b"] == 1 and found.share >= 0.8
    assert not empty.nominated and empty.outcome == NOT_NOMINATED


def test_nothing_moves_when_no_effect_clears_the_threshold():
    design = fraction(_plain("abc"))
    values = _planted(design, {"a": -1.0, "b": -1.0, "c": -1.0}, noise=0.1)

    result = read(design, values, DAYS, Rule())

    assert result.chosen == {"a": 0, "b": 0, "c": 0}
    assert result.statistic == -np.inf and not result.nominated
    assert result.share == 0.0


def test_combination_that_was_not_run_has_no_row():
    design = fraction(_plain("abc"), 4)
    values = _planted(design, {"a": 1.0})

    result = read(design, values, DAYS, Rule())

    assert result.chosen == {"a": 1, "b": 0, "c": 0}
    assert result.row is None
    assert result.statistic == np.inf and result.share == 255 / 256


def test_without_an_incumbent_every_factor_takes_its_better_level():
    design = fraction(_plain("abc"))
    values = _planted(design, {"a": 1.0, "b": -1.0, "c": 0.01}, noise=0.2)

    result = read(design, values, DAYS, Rule(incumbent=False))

    assert result.chosen == {"a": 1, "b": 0, "c": 1}
    assert result.nominated and result.statistic > 0


def test_best_of_several_options_is_the_one_that_moves():
    design = fraction([Column("method", options=3), *_plain("ab")], 8)
    values = _planted(design, {}, noise=0.05)
    method = design.levels[:, 0]
    values[method == 2] += 1.0
    values[method == 3] += 0.4

    result = read(design, values, DAYS, Rule())

    gains = {e.level: e.mean for e in result.effects if e.factor == "method"}
    assert gains == pytest.approx({1: 0.0, 2: 1.0, 3: 0.4}, abs=0.1)
    assert result.chosen["method"] == 2 and result.nominated


def test_curvature_is_the_centre_against_the_runs_around_it():
    design = fraction([Column("depth", numeric=True), Column("rate", numeric=True)])
    values = _planted(design, {"depth": 0.2})
    values[design.reference] += 0.7

    result = read(design, values, DAYS, Rule())

    assert result.curvature is not None
    assert result.curvature.mean == pytest.approx(0.7)
    assert read(fraction(_plain("ab")), values[1:], DAYS, Rule()).curvature is None


def test_curvature_allows_for_a_categorical_factor_at_its_reference():
    design = fraction([Column("depth", numeric=True), Column("encoder")])
    values = _planted(design, {"encoder": 2.0})

    result = read(design, values, DAYS, Rule())

    assert result.curvature is not None
    assert result.curvature.mean == pytest.approx(0.0, abs=1e-12)


def test_null_is_every_sign_pattern_or_a_sample_in_runs():
    design = fraction(_plain("ab"))
    values = _planted(design, {"a": 1.0}, noise=0.3)

    every = read(design, values, DAYS, Rule())
    paired = read(design, values, DAYS, Rule(together=2))
    sampled = read(design, values, DAYS, Rule(draws=100))

    assert (every.patterns, paired.patterns, sampled.patterns) == (256, 16, 100)


def test_share_of_studies_nominating_with_nothing_true_is_one_minus_the_bar():
    design = fraction(_plain("abcdef"), 16)
    random = np.random.default_rng(11)

    hits = sum(
        read(design, random.standard_normal((16, 8)), DAYS, Rule(bar=0.8)).nominated
        for _ in range(600)
    )

    assert 0.15 < hits / 600 < 0.24


def test_persistence_reads_the_correlation_between_adjacent_windows():
    design = fraction(_plain("abcdef"), 16)
    random = np.random.default_rng(5)
    steps = random.standard_normal((16, 400)).cumsum(axis=1)

    drifting = read(design, steps, np.ones(400), Rule(draws=64))
    fresh = read(
        design, random.standard_normal((16, 400)), np.ones(400), Rule(draws=64)
    )

    assert drifting.persistence > 0.9
    assert abs(fresh.persistence) < 0.1


def test_power_holds_its_level_and_rises_with_the_effect():
    table = power(_plain("abcdef"), 8, 1.0, [0.7, 1.4], Rule(), studies=500, seed=2)

    assert [row.effect for row in table] == [0.0, 0.7, 1.4]
    assert 0.14 < table[0].nominates < 0.26
    assert table[0].nominates < table[1].nominates < table[2].nominates
    assert table[2].nominates > 0.85 and table[2].kept > 0.95
    assert "| nothing true |" in power_markdown(table)


def test_threshold_sheds_passengers_at_little_cost():
    loose = power(_plain("abcdef"), 8, 1.0, [0.7], Rule(threshold=0), studies=500)
    tight = power(_plain("abcdef"), 8, 1.0, [0.7], Rule(threshold=1), studies=500)

    assert tight[1].passengers < loose[1].passengers - 1
    assert tight[1].nominates > loose[1].nominates - 0.05


def test_persistence_raises_the_share_of_chance_nominations():
    rule = Rule()
    calm = power(_plain("abcdef"), 12, 1.0, [], rule, studies=500)
    sticky = power(_plain("abcdef"), 12, 1.0, [], rule, persistence=0.5, studies=500)
    paired = power(
        _plain("abcdef"),
        12,
        1.0,
        [],
        dataclasses.replace(rule, together=3),
        persistence=0.5,
        studies=500,
    )

    assert sticky[0].nominates > calm[0].nominates + 0.25
    assert paired[0].nominates < sticky[0].nominates - 0.15


def test_unbalanced_runs_are_refused():
    design = fraction(_plain("abc"))
    ragged = Design(design.columns, design.signs[:6])

    with pytest.raises(Refused, match="not balanced"):
        read(ragged, np.zeros((6, 8)), DAYS, Rule())


@pytest.mark.parametrize(
    ("days", "rule", "message"),
    [
        ((21, 21), Rule(), "too few to reach a bar"),
        (DAYS, Rule(together=4), "too few to reach a bar"),
        (DAYS, Rule(bar=1.0), "bar inside"),
        ((21,) * 7 + (0,), Rule(), "scored days"),
    ],
)
def test_read_refuses_a_rule_the_windows_cannot_serve(days, rule, message):
    design = fraction(_plain("ab"))

    with pytest.raises(Refused, match=message):
        read(design, np.zeros((4, len(days))), days, rule)


def test_read_refuses_values_of_another_shape():
    design = fraction(_plain("ab"))

    with pytest.raises(Refused, match="one finite value per treatment and window"):
        read(design, np.zeros((3, 8)), DAYS, Rule())


def test_power_refuses_a_spread_it_cannot_simulate():
    with pytest.raises(Refused, match="positive spread"):
        power(_plain("ab"), 8, 0.0, [1.0], Rule())


def test_grid_reads_every_response_and_counts_the_cells_chance_would_clear():
    design = fraction(_plain("abcdef"), 16)
    random = np.random.default_rng(4)
    values = {
        "profit": _planted(design, {"a": 1.0}, noise=0.3),
        "cost": _planted(design, {"a": 1.0}, noise=0.3, seed=1),
        **{f"noise{i}": random.standard_normal((16, 8)) for i in range(4)},
    }

    table = grid(design, values, DAYS, Rule(), {"cost": "min"})

    assert table.cells == 36
    assert table.effects["profit"][0].t > 2 and table.effects["cost"][0].t < -2
    assert 2 <= table.clear < 10
    assert 1.5 < table.by_chance < 5
    assert 0 < table.share <= 1
