"""Designs whose resolution and aliases are known from the standard tables."""

from __future__ import annotations

import numpy as np
import pytest

from ml_lab.designs import (
    Column,
    add_factor,
    added,
    composite,
    fold_over,
    fraction,
    grid,
    listed,
)
from ml_lab.identity import Refused


def _plain(names: str) -> list[Column]:
    return [Column(name) for name in names]


@pytest.mark.parametrize(
    ("names", "treatments", "resolution"),
    [
        ("abc", 4, 3),
        ("abcd", 8, 4),
        ("abcde", 16, 5),
        ("abcdef", 16, 4),
        ("abcdefg", 8, 3),
        ("abcdefgh", 16, 4),
        ("abcdefghij", 32, 4),
        ("abc", None, 5),
    ],
)
def test_fraction_reaches_the_tabled_resolution(names, treatments, resolution):
    design = fraction(_plain(names), treatments)

    assert design.resolution == resolution
    assert len(design.signs) == (treatments or 2 ** len(names))


def test_reference_is_a_factorial_run_when_every_factor_is_categorical():
    design = fraction(_plain("abcdef"), 16)

    assert not design.centre
    assert len(design.levels) == 16
    assert (design.levels[design.reference] == 0).all()


def test_numeric_factor_adds_the_reference_as_a_centre_run():
    columns = [Column("depth", numeric=True), Column("rate", numeric=True)]

    design = fraction([*columns, Column("encoder")], 4)

    assert design.centre and design.reference == 0
    assert len(design.levels) == 5
    assert set(design.levels[1:, 0].tolist()) == {-1, 1}


def test_every_main_effect_is_a_balanced_contrast():
    design = fraction(_plain("abcdefg"), 8)

    assert (design.signs.sum(axis=0) == 0).all()
    gram = design.signs.T.astype(int) @ design.signs
    assert (gram == 8 * np.eye(7, dtype=int)).all()


def test_alias_report_names_what_shares_a_contrast():
    aliases = fraction(_plain("abc"), 4).aliases()

    assert aliases.mains == {"a": ("b:c",), "b": ("a:c",), "c": ("a:b",)}
    assert fraction(_plain("abcd"), 8).aliases().pairs == (
        ("a:b", "c:d"),
        ("a:c", "b:d"),
        ("a:d", "b:c"),
    )


def test_full_fold_over_clears_main_effects_of_interactions():
    design = fraction(_plain("abcdefg"), 8)

    folded = fold_over(design)

    assert design.resolution == 3 and folded.resolution == 4
    assert len(added(design, folded)) == 8


def test_fold_on_one_factor_clears_its_interactions():
    design = fraction(_plain("abcdefg"), 8)

    aliases = fold_over(design, "a").aliases()

    assert aliases.mains["a"] == ()
    assert all(len(g) == 1 for g in aliases.pairs if g[0].startswith("a:"))


def test_added_factor_keeps_earlier_runs_at_its_reference():
    design = fraction(_plain("abcde"), 16)

    grown = add_factor(design, Column("new"))

    new = added(design, grown)
    assert grown.resolution == 5
    assert new.shape == (16, 6) and (new[:, 5] == 1).all()
    assert (grown.levels[:16, 5] == 0).all()


@pytest.mark.parametrize(("options", "counts"), [(2, [4, 2, 2]), (3, [2, 2, 2, 2])])
def test_several_options_stay_clear_of_the_other_factors(options, counts):
    design = fraction([Column("method", options=options), *_plain("ab")], 8)

    levels = design.factorial
    assert np.bincount(levels[:, 0]).tolist() == counts
    for level in range(options + 1):
        inside = levels[levels[:, 0] == level, 1:]
        assert (inside.mean(axis=0) == 0.5).all()


def test_whole_plot_factor_repeats_the_fraction_inside_each_level():
    design = fraction([Column("features", whole=True), *_plain("abc")], 4)

    levels = design.factorial
    assert len(levels) == 8
    low, high = levels[levels[:, 0] == 0, 1:], levels[levels[:, 0] == 1, 1:]
    assert low.tolist() == high.tolist()
    assert design.aliases().mains["features"] == ()


def test_markdown_states_runs_resolution_and_aliases():
    text = fraction(_plain("abc"), 4).markdown()

    assert "4 treatments over 3 factors, resolution III." in text
    assert "- a with b:c" in text
    assert "| 0 (reference) | reference | reference | reference |" in text


@pytest.mark.parametrize(
    ("columns", "treatments", "message"),
    [
        ([], None, "at least one factor"),
        ([Column("a"), Column("a")], None, "each named once"),
        ([Column("a", options=4), Column("b")], None, "one to 3 options"),
        (_plain("abc"), 6, "power of two"),
        (_plain("abcdefgh"), 8, "do not fit 8 treatments"),
        ([Column("a", whole=True), Column("b", whole=True)], None, "whole-plot"),
    ],
)
def test_fraction_refuses_what_it_cannot_lay_out(columns, treatments, message):
    with pytest.raises(Refused, match=message):
        fraction(columns, treatments)


def test_runs_that_are_no_regular_fraction_have_no_alias_report():
    design = fraction(_plain("abc"), None)
    ragged = type(design)(design.columns, design.signs[:6])

    with pytest.raises(Refused, match="overlap in part"):
        ragged.aliases()


# Designs given as a list ============================================================


def _steps(names: str) -> list[Column]:
    return [Column(name, numeric=True, grid=True) for name in names]


def test_a_grid_holds_every_combination_with_the_reference_first():
    design = grid([*_steps("ab"), Column("c")], [range(-3, 4), range(-2, 3), (0, 1)])

    assert design.listed and len(design.levels) == 7 * 5 * 2
    assert design.reference == 0 and not design.levels[0].any()
    assert sorted(set(design.levels[:, 0].tolist())) == [-3, -2, -1, 0, 1, 2, 3]
    assert design.aliases().resolution == 0 and design.generators == ()
    assert (
        "70 treatments over 3 factors, given as a list and fitted by least squares."
        in design.markdown()
    )
    assert "| +3 | -2 | option 1 |" in design.markdown()


def test_a_list_takes_any_treatments_and_adds_the_reference():
    design = listed(_steps("ab"), [[1, 0], [2, 1], [3, 1], [3, 2]])

    assert design.levels.tolist() == [[0, 0], [1, 0], [2, 1], [3, 1], [3, 2]]


@pytest.mark.parametrize(
    ("columns", "rows", "message"),
    [
        (_steps("ab"), [[1, 0], [1, 0]], "each treatment once"),
        (_steps("ab"), [[0, 0]], "beside the reference"),
        (_steps("ab"), [[1]], "one per factor"),
        (_steps("ab"), [[0.5, 1]], "whole level indices"),
        ([Column("a", numeric=True), Column("b")], [[3, 0]], "run from -2 to 2"),
        ([Column("a", numeric=True), Column("b")], [[1, 2]], "run from 0 to 1"),
    ],
)
def test_listed_refuses_what_is_no_list_of_treatments(columns, rows, message):
    with pytest.raises(Refused, match=message):
        listed(columns, rows)


def test_a_listed_design_is_augmented_by_listing_more():
    design = grid(_steps("ab"), [range(-1, 2), range(-1, 2)])

    with pytest.raises(Refused, match="listing more treatments"):
        fold_over(design)
    with pytest.raises(Refused, match="listing more treatments"):
        add_factor(design, Column("c"))
    with pytest.raises(Refused, match="no axial treatments"):
        composite(design)
