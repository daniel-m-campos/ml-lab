"""The read on designs whose effects are planted, and its level by simulation."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ml_lab import designs, reads, terms
from ml_lab.designs import Column, Design, composite, fraction
from ml_lab.identity import Refused
from ml_lab.reads import (
    NOMINATED,
    NOT_NOMINATED,
    Rule,
    components,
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


# Terms past the main effects ========================================================


def _cancelling(design: Design, seed: int, noise: float = 0.15) -> np.ndarray:
    """Two changes that each gain 0.3 alone and 0.1 together."""
    random = np.random.default_rng(seed)
    levels = design.levels.astype(float)
    a, b = levels[:, design.factors.index("a")], levels[:, design.factors.index("b")]
    truth = 0.3 * a + 0.3 * b - 0.5 * a * b
    shared = random.standard_normal(len(DAYS))
    own = noise * random.standard_normal((len(levels), len(DAYS)))
    return truth[:, None] + shared[None, :] + own


@pytest.mark.parametrize(
    ("columns", "size"),
    [
        (_plain("abcdef"), 16),
        (
            [
                Column("x", numeric=True),
                Column("y", numeric=True),
                Column("c", options=2),
            ],
            None,
        ),
        ([Column("x", numeric=True), Column("k")], None),
    ],
)
@pytest.mark.parametrize("rule", [Rule(), Rule(threshold=0.0), Rule(together=2)])
def test_least_squares_in_each_window_gives_the_main_effects_read(columns, size, rule):
    design = fraction(columns, size)
    gains = {design.factors[0]: 0.3, design.factors[1]: -0.2}
    values = _planted(design, gains, noise=0.4, seed=5)

    plain = read(design, values, DAYS, rule)
    fitted = reads._read_surface(design, values, np.array(DAYS, float), rule, "main")

    assert fitted.chosen == plain.chosen and fitted.share == plain.share
    assert fitted.statistic == pytest.approx(plain.statistic)
    assert fitted.predicted == pytest.approx(plain.predicted)
    for ours, theirs in zip(fitted.effects, plain.effects, strict=True):
        assert (ours.factor, ours.level) == (theirs.factor, theirs.level)
        assert (ours.mean, ours.se) == pytest.approx((theirs.mean, theirs.se))
    if plain.curvature is not None and fitted.curvature is not None:
        assert fitted.curvature.mean == pytest.approx(plain.curvature.mean)


def test_interactions_keep_two_changes_that_cancel_from_being_made_together():
    design = fraction(_plain("abcd"))
    values = _cancelling(design, seed=1)

    alone = read(design, values, DAYS, Rule())
    together = read(design, values, DAYS, Rule(), terms="interactions")

    assert (alone.chosen["a"], alone.chosen["b"]) == (1, 1)
    assert sorted([together.chosen["a"], together.chosen["b"]]) == [0, 1]
    assert together.nominated and "a:b" in together.joined
    assert together.predicted == pytest.approx(0.3, abs=0.1)
    by_label = {e.factor: e for e in together.interactions}
    assert by_label["a:b"].mean == pytest.approx(-0.125, abs=0.03)
    assert by_label["a:b"].t < -5 and len(by_label) == 6
    assert together.terms == "interactions" and alone.terms == "main"


def test_a_fraction_says_which_interactions_it_cannot_separate():
    design = fraction(_plain("abcdef"), 16)
    values = _planted(design, {"a": 0.5}, noise=0.2)

    result = read(design, values, DAYS, Rule(), terms="interactions")

    assert len(result.aliased) == 8
    assert result.aliased[0] == "b:c cannot be told from a:e"
    assert len(result.interactions) == 15 - 8
    assert result.chosen["a"] == 1


def test_squared_terms_need_three_levels_of_each_numeric_factor():
    two = [Column("x", numeric=True), Column("y", numeric=True)]
    one = fraction([Column("x", numeric=True), Column("k")])
    curved = _planted(one, {"x": 0.2}, noise=0.05)
    curved[one.reference] += 0.4

    with pytest.raises(Refused, match="cannot separate y\\^2 from"):
        read(
            fraction(two), _planted(fraction(two), {}), DAYS, Rule(), terms="quadratic"
        )
    result = read(one, curved, DAYS, Rule(), terms="quadratic")

    squared = {e.factor: e for e in result.interactions}["x^2"]
    assert squared.mean == pytest.approx(-0.4, abs=0.05) and squared.t < -5
    assert result.curvature is None and "x^2" in result.joined
    assert result.chosen["x"] == 0


def test_the_wider_choice_keeps_its_level_with_nothing_true():
    design = fraction(_plain("abcd"))

    table = power(
        design.columns,
        8,
        1.0,
        (2.0,),
        Rule(),
        studies=300,
        design=design,
        terms="interactions",
    )

    assert table[0].nominates == pytest.approx(0.2, abs=0.06)
    assert table[1].nominates > 0.9 and table[1].kept == pytest.approx(1.0, abs=0.05)
    with pytest.raises(Refused, match="needs the design to be run"):
        power(design.columns, 8, 1.0, (2.0,), Rule(), terms="interactions")
    with pytest.raises(Refused, match="a stage's terms are one of"):
        read(design, _planted(design, {}), DAYS, Rule(), terms="cubic")


# Variance components ================================================================


def _noisy(design: Design, random: np.random.Generator, shared: float) -> np.ndarray:
    """A response per treatment, three seeds and ten blocks: a block level of
    variance 4, each factor's effect differing between blocks with variance 0.04
    per coefficient, a treatment's own part of 0.09 and seed noise of 1, of which
    ``shared`` is common to the treatments of a block.
    """
    fit = terms.model(design)
    matrix = np.ones((len(design.levels), len(fit.labels)))
    matrix[fit.fitted] = fit.matrix
    matrix[~fit.fitted] = fit.reference
    own = 0.2 * random.standard_normal((10, len(fit.labels)))
    own[:, 0] *= 10
    unit = 0.3 * random.standard_normal((len(matrix), 1, 10))
    common = np.sqrt(shared) * random.standard_normal((1, 3, 10))
    alone = np.sqrt(1 - shared) * random.standard_normal((len(matrix), 3, 10))
    return (matrix @ own.T)[:, None, :] + unit + common + alone


@pytest.mark.parametrize("shared", [0.0, 0.5])
def test_components_recover_what_a_planted_world_holds(shared):
    design = fraction(_plain("abcde"), 16)
    random = np.random.default_rng(4)

    found = [components(design, _noisy(design, random, shared)) for _ in range(400)]

    def mean(name: str) -> float:
        return float(np.mean([getattr(c, name) for c in found]))

    assert mean("pure") == pytest.approx(1.0, abs=0.02)
    assert mean("compared") == pytest.approx(1 - shared, abs=0.02)
    assert mean("shared") == pytest.approx(shared, abs=0.02)
    assert mean("within") == pytest.approx(0.09 + (1 - shared) / 3, abs=0.02)
    assert mean("unit") == pytest.approx(0.09, abs=0.02)
    assert mean("block") == pytest.approx(4.0 + shared / 3, abs=0.3)
    assert mean("average") == pytest.approx(4 * 0.04, abs=0.01)
    assert found[0].seeds == 3 and found[0].degrees == 16 - 6
    assert [label for label, _ in found[0].effects] == list("abcde")


def test_components_of_a_model_as_wide_as_the_design_lean_on_the_seeds():
    design = fraction(_plain("ab"))
    random = np.random.default_rng(0)
    table = random.standard_normal((4, 2, 6))

    found = components(design, table, "interactions")
    lone = components(design, table[:, :1, :], "interactions")

    assert found.degrees == 0 and found.unit is None and found.compared is not None
    assert found.within == pytest.approx(found.compared / 2)
    assert [label for label, _ in found.effects] == ["a", "b", "a:b"]
    assert (lone.pure, lone.compared, lone.shared, lone.within) == (None,) * 4
    with pytest.raises(Refused, match="every fitted treatment scored in every block"):
        components(design, np.where(np.arange(4)[:, None, None] == 1, np.nan, table))
    with pytest.raises(Refused, match="per treatment, seed and block"):
        components(design, table[:3])


# A response surface =================================================================


def test_axial_treatments_separate_the_squared_terms():
    two = [Column("x", numeric=True), Column("y", numeric=True, axial=1.5)]
    design = composite(fraction(two))
    fit = terms.model(design, "quadratic")
    levels = design.levels.astype(float)
    x, y = (
        levels[:, 0],
        np.where(np.abs(levels[:, 1]) == 2, 0.75 * levels[:, 1], levels[:, 1]),
    )
    surface = 0.2 * x - 0.3 * x**2 + 0.1 * y - 0.2 * y**2 + 0.15 * x * y
    values = surface[:, None] + np.round(np.random.default_rng(0).standard_normal(8))

    result = read(design, values, DAYS, Rule(), terms="quadratic")

    assert design.levels.tolist() == [
        [0, 0], [-1, -1], [1, -1], [-1, 1], [1, 1], [-1, 0], [1, 0], [0, -2], [0, 2],
    ]  # fmt: skip
    assert fit.labels == ("intercept", "x", "y", "x^2", "y^2", "x:y")
    found = {e.factor: e.mean for e in (*result.effects, *result.interactions)}
    assert found == pytest.approx(
        {"x": 0.2, "y": 0.1, "x^2": -0.3, "y^2": -0.2, "x:y": 0.15}, abs=1e-9
    )
    assert result.curvature is None and result.aliased == ()
    assert result.chosen == {"x": 0, "y": 0} and not result.nominated
    assert composite(fraction([Column("x", numeric=True), Column("k")])).extra is None
    with pytest.raises(Refused, match="composite adds axial treatments once"):
        composite(design)
    with pytest.raises(Refused, match="composite adds axial treatments once"):
        composite(fraction(_plain("ab")))


def test_power_takes_a_correlation_between_factors():
    columns = _plain("abcd")
    rule = Rule(threshold=0.0)

    apart = power(columns, 8, 1.0, (), rule, studies=600)
    tied = power(columns, 8, 1.0, (), rule, studies=600, correlation=0.6)

    assert Rule().flips == 1 and Rule(together=3).flips == 3
    assert apart[0].nominates == pytest.approx(0.2, abs=0.05)
    assert tied[0].nominates == pytest.approx(0.2, abs=0.05)
    with pytest.raises(Refused, match="a correlation inside \\[0, 1\\)"):
        power(columns, 8, 1.0, (), rule, correlation=1.0)


def test_an_uneven_design_is_read_by_least_squares_on_what_it_has():
    design = fraction([Column("a"), Column("b"), Column("c", options=2)])
    gains = {"a": 0.5, "b": -0.3, "c": 0.2}
    values = _planted(design, gains)
    held = np.ones(len(design.levels), dtype=bool)
    held[[3, 7]] = False
    broken = np.where(held[:, None], values, np.nan)

    whole = read(design, values, [10] * 8, Rule())
    marked = read(design, values, [10] * 8, Rule(), held=[True] * len(held))
    part = read(design, broken, [10] * 8, Rule(), held=held)
    described = grid(design, {"y": broken}, [10] * 8, Rule(), {}, held=held)

    assert marked.chosen == whole.chosen and marked.statistic == whole.statistic
    assert [e.mean for e in part.effects] == pytest.approx(
        [e.mean for e in whole.effects]
    )
    assert [e.mean for e in described.effects["y"]] == pytest.approx(
        [e.mean for e in whole.effects]
    )
    assert part.chosen == whole.chosen
    with pytest.raises(Refused, match="one finite value per treatment and window"):
        read(design, broken, [10] * 8, Rule())
    with pytest.raises(Refused, match="cannot separate the main effect of b"):
        two = fraction(_plain("ab"))
        read(two, np.zeros((4, 8)), [10] * 8, Rule(), held=[True, True, False, False])


def test_one_factor_is_a_candidate_against_the_reference():
    design = fraction([Column("a")])
    values = _planted(design, {"a": 1.0}, noise=0.2)

    result = read(design, values, DAYS, Rule())
    nothing = power(design.columns, 8, 1.0, (), Rule(), studies=800)

    assert design.levels.tolist() == [[0], [1]]
    assert result.nominated and result.chosen == {"a": 1}
    assert result.effects[0].mean == pytest.approx(1.0, abs=0.3)
    assert nothing[0].nominates == pytest.approx(0.2, abs=0.05)


# A design given as a list ===========================================================


def test_a_grid_finds_the_level_inside_its_range():
    a = Column("a", numeric=True, grid=True)
    b = Column("b", numeric=True, grid=True)
    design = designs.grid([a, b], [range(-3, 4), range(-2, 3)])
    x, y = design.levels[:, 0].astype(float), design.levels[:, 1].astype(float)
    random = np.random.default_rng(3)
    windows = 12
    surface = 0.2 * x - 0.1 * x**2 + 0.05 * y
    values = surface[:, None] + 0.02 * random.standard_normal((len(x), windows))

    found = read(design, values, (20,) * windows, Rule(), terms=terms.QUADRATIC)
    slope = {e.factor: e for e in found.effects}
    curve = {e.factor: e for e in found.interactions}

    assert found.nominated and found.chosen == {"a": 1, "b": 2}
    assert slope["a"].mean == pytest.approx(0.2, abs=0.01)
    assert slope["b"].mean == pytest.approx(0.05, abs=0.01)
    assert curve["a^2"].mean == pytest.approx(-0.1, abs=0.01)
    assert found.curvature is None and found.row is not None


def test_a_list_that_cannot_separate_a_term_is_refused():
    a = Column("a", numeric=True, grid=True)
    b = Column("b", numeric=True, grid=True)
    path = designs.listed([a, b], [[1, 1], [2, 2], [3, 3]])
    values = np.zeros((4, 8))

    with pytest.raises(Refused, match="cannot separate the main effect of b"):
        read(path, values, DAYS, Rule())


def test_power_reads_a_listed_design_as_the_read_does():
    a = Column("a", numeric=True, grid=True)
    design = designs.grid([a], [range(-2, 3)])

    table = power([a], 10, 0.05, (0.1,), Rule(), design=design, studies=200)

    assert 0.1 < table[0].nominates < 0.3
    assert table[1].nominates > 0.9 and table[1].kept > 0.95
