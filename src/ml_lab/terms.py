"""Terms: the regression a stage fits inside each block.

A term is one column of the model matrix with its own coefficient, or a few columns
for a factor with several levels. A stage declares which terms its model holds:

- ``"main"``: an intercept and each factor's main effect;
- ``"interactions"``: those and every two-factor interaction;
- ``"quadratic"``: those and the squared term of every numeric factor.

A numeric factor is one column holding its coded level, -1 below the reference, 0
at it and +1 above. A categorical factor with ``L`` levels is ``L - 1`` columns that
sum to zero over its levels: a level has 1 in its own column and the reference level
has -1 in all of them. A coefficient is then a level against the average of the
levels, and a main effect keeps its meaning when an interaction is added. An
interaction's columns are the products of its factors' columns.

Every block holds the same treatments, so the same matrix ``X`` serves every block
and the least squares fit of block ``j`` is ``solve @ y_j``. A design that cannot
separate two interaction columns keeps the first and says what it shares a contrast
with.

Examples
--------
>>> fit = model(fraction([Column("a"), Column("b"), Column("c")]), "interactions")
>>> [term.name for term in fit.terms]
['a', 'b', 'c', 'a:b', 'a:c', 'b:c']
>>> fit.solve.shape
(7, 8)
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Sequence

import numpy as np

from ml_lab.designs import Column, Design
from ml_lab.identity import Refused

MAIN = "main"
INTERACTIONS = "interactions"
QUADRATIC = "quadratic"
KNOWN = (MAIN, INTERACTIONS, QUADRATIC)

CANDIDATES = 4096
"""The most candidate treatments a nomination is chosen among."""


@dataclasses.dataclass(frozen=True)
class Term:
    """One term of the model.

    Attributes
    ----------
    name : str
        ``"a"`` for a main effect, ``"a:b"`` for an interaction, ``"a^2"`` for a
        squared term.
    kind : str
        ``"main"``, ``"pair"`` or ``"square"``.
    factors : tuple[str, ...]
        The factors the term joins.
    columns : tuple[int, ...]
        Its columns in the model matrix.
    """

    name: str
    kind: str
    factors: tuple[str, ...]
    columns: tuple[int, ...]


@dataclasses.dataclass(frozen=True, eq=False)
class Model:
    """A design's model matrix and what is read from its coefficients.

    Attributes
    ----------
    terms : tuple[Term, ...]
        The terms after the intercept, which is column 0.
    labels : tuple[str, ...]
        One per column of the matrix.
    fitted : np.ndarray
        Per row of ``Design.levels``, whether the fit uses it. A first-order model
        leaves out a reference that is a treatment of its own, so the reference
        tests the model's curvature.
    matrix : np.ndarray
        The model matrix ``X`` of the fitted rows, ``(fitted rows, columns)``.
    solve : np.ndarray
        ``(columns, treatments)``: a block's coefficients are ``solve @ y``, with
        ``y`` the block's response per row of ``Design.levels``.
    aliased : tuple[str, ...]
        What the design cannot separate, one statement per column it dropped.
    grid : np.ndarray
        The candidate treatments as level indices, ``(candidates, factors)``: every
        treatment that takes each factor at a level the design ran. Empty for a
        main-effects model with more than ``CANDIDATES`` of them, which decides
        each factor alone and needs none.
    rows : np.ndarray
        The model row of each candidate, ``(candidates, columns)``.
    reference : np.ndarray
        The model row of the reference treatment.
    design : np.ndarray
        The model row of every treatment of the design, fitted or not,
        ``(treatments, columns)``.
    contrasts : np.ndarray
        ``(contrasts, columns)``: per interaction and per squared term, the
        coefficients' combinations that say how far a pair of levels is from what
        the main effects add up to.
    named : tuple[tuple[str, str], ...]
        Per row of ``contrasts``, its term and its label.
    """

    terms: tuple[Term, ...]
    labels: tuple[str, ...]
    fitted: np.ndarray
    matrix: np.ndarray
    solve: np.ndarray
    aliased: tuple[str, ...]
    grid: np.ndarray
    rows: np.ndarray
    reference: np.ndarray
    contrasts: np.ndarray
    named: tuple[tuple[str, str], ...]
    design: np.ndarray

    def term(self, name: str) -> Term:
        return next(term for term in self.terms if term.name == name)


# Public Functions ===================================================================


def model(design: Design, terms: str = MAIN, held: np.ndarray | None = None) -> Model:
    """A design's model for the terms a stage declared.

    Parameters
    ----------
    design : Design
        The design that was run.
    terms : str, optional
        ``"main"``, ``"interactions"`` or ``"quadratic"``.
    held : np.ndarray, optional
        Which treatments of ``design.levels`` have a response, when not all do:
        the model is fitted to those alone.

    Returns
    -------
    Model
        The model matrix's solution, the candidates and the interaction contrasts.

    Raises
    ------
    Refused
        When ``terms`` is not one of the three, a main effect or a squared term
        cannot be separated from the terms before it, or the candidates are more
        than ``CANDIDATES``.
    """
    if terms not in KNOWN:
        raise Refused(f"terms={terms!r}: a stage's terms are one of {list(KNOWN)}")
    levels = design.levels
    fitted = np.ones(len(levels), dtype=bool)
    if design.centre and terms != QUADRATIC and not design.listed:
        fitted[design.reference] = False
    if held is not None:
        fitted &= np.asarray(held, dtype=bool)
    drafted = _drafted(design.columns, terms)
    full = _matrix(design.columns, drafted, levels[fitted])
    kept, aliased = _separable(drafted, full, terms)
    matrix = full[:, kept]
    columns = [drafted[c] for c in kept]
    listed = _terms(columns)
    grid = _candidates(design, fitted, terms)
    rows = _matrix(design.columns, columns, grid)
    reference = _matrix(
        design.columns, columns, np.zeros((1, len(design.columns)), dtype=np.int8)
    )[0]
    solve = np.zeros((len(columns), len(levels)))
    solve[:, fitted] = np.linalg.pinv(matrix)
    contrasts, named = _contrasts(design.columns, columns, listed)
    return Model(
        terms=listed,
        labels=tuple(draft.label for draft in columns),
        fitted=fitted,
        matrix=matrix,
        solve=solve,
        aliased=aliased,
        grid=grid,
        rows=rows,
        reference=reference,
        contrasts=contrasts,
        named=named,
        design=_matrix(design.columns, columns, levels),
    )


def coded(column: Column, levels: np.ndarray) -> np.ndarray:
    """A factor's columns for a vector of its level indices, ``(rows, columns)``.
    A numeric factor's level indices -2 and 2 are its axial treatments, at
    ``column.axial`` steps from the reference; a grid's level index is its count
    of steps.
    """
    if column.numeric and column.grid:
        return levels.astype(np.float64)[:, None]
    if column.numeric:
        steps = levels.astype(np.float64)
        out = np.where(np.abs(steps) == 2, np.sign(steps) * column.axial, steps)
        return out[:, None]
    out = np.zeros((len(levels), column.options))
    for option in range(1, column.options + 1):
        out[levels == option, option - 1] = 1.0
    out[levels == 0] = -1.0
    return out


# Private Functions ==================================================================


@dataclasses.dataclass(frozen=True)
class _Draft:
    """One column before the design has said whether it can be separated."""

    label: str
    term: str
    kind: str
    factors: tuple[int, ...]
    parts: tuple[int, ...]


def _drafted(columns: Sequence[Column], terms: str) -> list[_Draft]:
    """The columns the terms ask for: the intercept, the main effects, the squared
    terms, then the interactions.
    """
    out = [_Draft("intercept", "", "intercept", (), ())]
    widths = [1 if c.numeric else c.options for c in columns]
    for j, column in enumerate(columns):
        for part in range(widths[j]):
            out.append(_Draft(_part(column, part), column.name, "main", (j,), (part,)))
    if terms == QUADRATIC:
        for j, column in enumerate(columns):
            if column.numeric:
                name = f"{column.name}^2"
                out.append(_Draft(name, name, "square", (j, j), (0, 0)))
    if terms != MAIN:
        for i, j in itertools.combinations(range(len(columns)), 2):
            name = f"{columns[i].name}:{columns[j].name}"
            for a, b in itertools.product(range(widths[i]), range(widths[j])):
                label = f"{_part(columns[i], a)}:{_part(columns[j], b)}"
                out.append(_Draft(label, name, "pair", (i, j), (a, b)))
    return out


def _part(column: Column, part: int) -> str:
    """A column's label: the factor's name, with the option when it has several."""
    if column.numeric or column.options == 1:
        return column.name
    return f"{column.name}[{part + 1}]"


def _matrix(
    columns: Sequence[Column], drafted: Sequence[_Draft], levels: np.ndarray
) -> np.ndarray:
    """The model rows of treatments given as level indices."""
    blocks = [coded(column, levels[:, j]) for j, column in enumerate(columns)]
    out = np.ones((len(levels), len(drafted)))
    for c, draft in enumerate(drafted):
        for factor, part in zip(draft.factors, draft.parts, strict=True):
            out[:, c] *= blocks[factor][:, part]
    return out


def _separable(
    drafted: Sequence[_Draft], matrix: np.ndarray, terms: str
) -> tuple[list[int], tuple[str, ...]]:
    """The columns the design separates, in order, and a statement per column it
    cannot tell from the ones before it.
    """
    kept: list[int] = []
    aliased: list[str] = []
    for c, draft in enumerate(drafted):
        column = matrix[:, c]
        if kept:
            share, *_ = np.linalg.lstsq(matrix[:, kept], column, rcond=None)
            left = column - matrix[:, kept] @ share
        else:
            share, left = np.zeros(0), column
        if left @ left > 1e-9 * max(column @ column, 1.0):
            kept.append(c)
            continue
        with_ = sorted(
            {
                drafted[k].term or "the intercept"
                for k, weight in zip(kept, share, strict=True)
                if abs(weight) > 1e-9
            }
        )
        if draft.kind == "main":
            raise Refused(
                f"the design cannot separate the main effect of {draft.term} from "
                f"{', '.join(with_) or 'nothing it ran'}: every factor needs "
                "treatments on both sides of its reference"
            )
        if draft.kind == "square":
            raise Refused(
                f"the design cannot separate {draft.term} from {', '.join(with_)}: "
                "squared terms need each numeric factor at three levels with the "
                "others held, which ml_lab.designs.composite adds as axial "
                f"treatments. Fit terms={INTERACTIONS!r} and read the curvature, "
                "or add them"
            )
        aliased.append(f"{draft.label} cannot be told from {', '.join(with_)}")
    return kept, tuple(aliased)


def _terms(held: Sequence[_Draft]) -> tuple[Term, ...]:
    names = list(dict.fromkeys(draft.term for draft in held if draft.term))
    out = []
    for name in names:
        own = [c for c, draft in enumerate(held) if draft.term == name]
        first = held[own[0]]
        kind = first.kind
        factors = tuple(dict.fromkeys(name.replace("^2", "").split(":")))
        out.append(Term(name, kind, factors, tuple(own)))
    return tuple(out)


def _candidates(design: Design, fitted: np.ndarray, terms: str) -> np.ndarray:
    """Every treatment that takes each factor at a level the design ran, the
    reference level included.
    """
    levels = design.levels
    per_factor = [
        sorted({0, *np.unique(levels[fitted, j]).tolist()})
        for j in range(levels.shape[1])
    ]
    count = int(np.prod([len(v) for v in per_factor]))
    if count > CANDIDATES and terms == MAIN:
        return np.zeros((0, levels.shape[1]), dtype=np.int8)
    if count > CANDIDATES:
        raise Refused(
            f"{count} candidate treatments over {levels.shape[1]} factors: terms "
            f"past the main effects are read among at most {CANDIDATES}. Fix the "
            "factors a main-effects stage found idle and declare the rest"
        )
    return np.array(list(itertools.product(*per_factor)), dtype=np.int8)


def _contrasts(
    columns: Sequence[Column], held: Sequence[_Draft], terms: Sequence[Term]
) -> tuple[np.ndarray, tuple[tuple[str, str], ...]]:
    """Per interaction, one row per pair of levels, a numeric factor one step above
    its reference: the interaction's part of that treatment's response. A pair that
    repeats another, or its negative, is left out, so two two-level factors give
    one row. Per squared term, its coefficient.
    """
    by_name = {column.name: j for j, column in enumerate(columns)}
    rows: list[np.ndarray] = []
    named: list[tuple[str, str]] = []
    for term in terms:
        if term.kind == "main":
            continue
        if term.kind == "square":
            row = np.zeros(len(held))
            row[list(term.columns)] = 1.0
            rows.append(row)
            named.append((term.name, term.name))
            continue
        i, j = (by_name[name] for name in term.factors)
        choices = [
            [1] if columns[k].numeric else list(range(columns[k].options, -1, -1))
            for k in (i, j)
        ]
        own: list[np.ndarray] = []
        for a, b in itertools.product(*choices):
            levels = np.zeros((1, len(columns)), dtype=np.int8)
            levels[0, i], levels[0, j] = a, b
            full = _matrix(columns, held, levels)[0]
            row = np.zeros(len(held))
            row[list(term.columns)] = full[list(term.columns)]
            if any(np.allclose(row, r) or np.allclose(row, -r) for r in own):
                continue
            own.append(row)
            said = ":".join(
                columns[k].name
                if columns[k].numeric or columns[k].options == 1
                else f"{columns[k].name}={v}"
                for k, v in ((i, a), (j, b))
            )
            rows.append(row)
            named.append((term.name, said))
    table = np.array(rows) if rows else np.zeros((0, len(held)))
    return table, tuple(named)
