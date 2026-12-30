"""The registered read of a design: effects by window, one nomination, its null.

Every treatment of a design is scored on every walk-forward window. A window's models
were all trained before it, so the window is the independent unit and a seed is a
replicate inside it. The read estimates each factor's effect inside each window and
takes its mean and standard error from the scatter across windows, weighted by days. It
then makes one choice, the level of each factor to move to, and one statistic, the
summed effect of the moves over that sum's standard error.

The choice was made on the same windows, so the statistic reads high. The null it is
judged against makes the same choice: every window's effects are multiplied by one
sign, the choice is made again and the statistic recomputed, over every sign pattern
or a sample of them. The treatment is nominated when the observed statistic is
above ``Rule.bar`` of that null. A nomination was made on all the days read, so it
is tested by days that come later and by nothing here.

Effects are gains over the reference, in the metric's units and signed so that
positive is better: for a numeric factor the gain of moving from its centre to its
high level, half the difference of high and low; for a categorical factor the gain
of an option over the reference level.

Examples
--------
>>> design = fraction([Column(name) for name in "abc"])  # doctest: +SKIP
>>> result = read(design, values, days, Rule(bar=0.8))  # doctest: +SKIP
>>> result.nominated, result.chosen  # doctest: +SKIP
(True, {'a': 1, 'b': 0, 'c': 0})
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Mapping, Sequence

import numpy as np

from ml_lab.designs import Column, Design
from ml_lab.identity import Refused
from ml_lab.terms import MAIN, QUADRATIC, Model, model

NOMINATED = "nominated on all days"
NOT_NOMINATED = "not nominated"
POWER_PATTERNS = 512
"""Sign patterns a simulated study is judged against, to keep ``power`` quick."""


@dataclasses.dataclass(frozen=True)
class Rule:
    """How a design is read, committed before any of its treatments.

    Attributes
    ----------
    bar : float
        The share of the sign-flip null the statistic must be above to nominate.
        With nothing true, ``1 - bar`` of studies nominate.
    threshold : float
        With an incumbent, the standard errors a factor's effect must clear before
        the factor moves off the reference. Zero moves every factor whose effect is
        favourable.
    incumbent : bool
        Whether the reference is an established recipe. With one, a categorical
        factor moves only to an option that beats the reference and a numeric
        factor moves to its better side, each only past ``threshold``. Without
        one, the better level of every factor is taken and the statistic sums the
        sizes of the effects.
    together : int
        Adjacent windows that share a sign in the null. One assumes a factor's
        effect in a window says nothing about the next; two or three allow for
        effects that persist, at some cost in power.
    draws : int
        The most sign patterns drawn; every pattern is used when there are fewer.
    seed : int
        Seeds the sample of patterns.
    """

    bar: float = 0.8
    threshold: float = 1.0
    incumbent: bool = True
    together: int = 1
    draws: int = 4096
    seed: int = 0


@dataclasses.dataclass(frozen=True, eq=False)
class Effect:
    """One factor's effect, or one option's, read window by window.

    Attributes
    ----------
    factor : str
        The factor's name.
    level : int
        The level the effect is the gain of moving to: 1 for a numeric factor's
        high side, the option's index for a categorical factor.
    mean : float
        The gain over the reference, weighted by days; positive is better.
    se : float
        Its standard error from the scatter across windows.
    t : float
        ``mean / se``; infinite when the effect is the same in every window.
    by_window : np.ndarray
        The effect inside each window.
    """

    factor: str
    level: int
    mean: float
    se: float
    t: float
    by_window: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False)
class Read:
    """What one read of a design found.

    Attributes
    ----------
    effects : tuple[Effect, ...]
        One per numeric factor and one per option of a categorical factor.
    chosen : dict[str, int]
        The nominated treatment as a level index per factor; 0 keeps the
        reference level.
    statistic : float
        The summed effect of the moves over its standard error across windows;
        minus infinity when no factor moves.
    share : float
        The share of the sign-flip null below ``statistic``.
    patterns : int
        The sign patterns the null holds.
    nominated : bool
        Whether ``share`` reached the rule's bar.
    predicted : float
        The treatment's gain over the reference as the effects add up to it. It
        reads high: the moves were chosen for their effects.
    row : int | None
        The row of ``Design.levels`` that is the treatment, or None when it was
        not run and has to be fitted before it is reported.
    persistence : float
        The correlation of a factor's effect between adjacent windows, pooled over
        factors. With none it reads about ``-1 / windows``.
    curvature : Effect | None
        The reference against what the effects predict at it, when the reference is a
        treatment of its own: positive when the centre beats the average of the
        treatments around it.
    spread : float
        The standard deviation of an effect across windows, pooled over effects:
        what ``power`` takes.
    outcome : str
        ``"nominated on all days"`` or ``"not nominated"``.
    terms : str
        The terms the read fitted: ``"main"``, ``"interactions"`` or
        ``"quadratic"``.
    interactions : tuple[Effect, ...]
        Per interaction and pair of levels, how far that pair is from what the main
        effects add up to; per squared term, its coefficient. ``Effect.factor``
        holds the label, such as ``"a:b"``, ``"a:c=2"`` or ``"a^2"``.
    joined : tuple[str, ...]
        The interactions and squared terms that cleared the threshold and so took
        part in the choice.
    aliased : tuple[str, ...]
        What the design could not separate, one statement per column dropped.
    """

    effects: tuple[Effect, ...]
    chosen: dict[str, int]
    statistic: float
    share: float
    patterns: int
    nominated: bool
    predicted: float
    row: int | None
    persistence: float
    curvature: Effect | None
    spread: float
    outcome: str
    terms: str = MAIN
    interactions: tuple[Effect, ...] = ()
    joined: tuple[str, ...] = ()
    aliased: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Power:
    """How often the read nominates at one true effect size.

    Attributes
    ----------
    effect : float
        The true gain of each real factor's better level; zero is nothing true.
    nominates : float
        The share of simulated studies that nominate.
    kept : float
        Among those, the mean count of real factors in the treatment.
    passengers : float
        Among those, the mean count of factors moved by chance.
    """

    effect: float
    nominates: float
    kept: float
    passengers: float


@dataclasses.dataclass(frozen=True, eq=False)
class Grid:
    """Every factor's effect on every registered response, as description.

    One response decides; the rest are read to understand what moved. A cell is one
    effect on one response.

    Attributes
    ----------
    effects : dict[str, tuple[Effect, ...]]
        Per response, its effects in the order of ``Read.effects``, signed so that
        positive is better by that response's direction.
    level : float
        The size of ``t`` a cell is counted from.
    clear : int
        The cells at or past ``level``.
    cells : int
        The cells counted.
    by_chance : float
        The count expected with nothing true: the mean over the sign-flip null,
        which keeps the responses' correlation.
    share : float
        The share of the null with at least ``clear`` cells.
    """

    effects: dict[str, tuple[Effect, ...]]
    level: float
    clear: int
    cells: int
    by_chance: float
    share: float


# Public Functions ===================================================================


def read(
    design: Design,
    values: np.ndarray,
    days: Sequence[float] | np.ndarray,
    rule: Rule,
    direction: str = "max",
    terms: str = MAIN,
) -> Read:
    """Read a design once: effects by window, the nomination and its null.

    With ``terms="main"`` each factor is decided on its own main effect. With
    interactions or squared terms the nomination is read from the fitted equation:
    the candidate treatment it predicts the largest gain for, where a main effect
    takes part as it would alone and an interaction or squared term takes part
    only when one of its contrasts clears the rule's threshold. The null makes
    that same choice again under every sign pattern.

    Parameters
    ----------
    design : Design
        The design that was run.
    values : np.ndarray
        The response of each treatment of ``design.levels`` in each window, shape
        ``(treatments, windows)``; a treatment's seeds are averaged before this.
    days : Sequence[float] | np.ndarray
        The scored days of each window, the weights.
    rule : Rule
        The rule committed before any treatment was scored.
    direction : str, optional
        ``"max"`` when a larger response is better, ``"min"`` when a smaller one.
    terms : str, optional
        The terms of the model, as ``ml_lab.terms.model`` takes them.

    Returns
    -------
    Read
        The effects, the nominated treatment, the statistic and where it sits in
        the null.

    Raises
    ------
    Refused
        When ``values`` is not one row per treatment and one column per window, a value
        is not finite, the treatments are not balanced (a factor's contrast leans on
        another's), or the windows are too few for the rule's bar to be reached.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(days, dtype=np.float64)
    _refuse_shape(design, values, weights, rule)
    signed = values if direction == "max" else -values
    if terms != MAIN:
        return _read_surface(design, signed, weights, rule, terms)
    contrasts, moves = _contrasts(design)
    by_window = (contrasts @ signed).T
    mean, se = _moments(by_window[None], weights)
    signs = _patterns(len(weights), rule)
    directions = _choose(by_window[None], weights, moves, rule)[0]
    statistics = _statistics(by_window[None] * signs[:, :, None], weights, moves, rule)
    observed = float(statistics[0])
    share = float((statistics < observed).mean())
    nominated = bool(observed > -np.inf and share >= rule.bar)
    effects = tuple(
        Effect(
            move.factor,
            move.level,
            float(mean[0, c]),
            float(se[0, c]),
            _ratio(float(mean[0, c]), float(se[0, c])),
            by_window[:, c],
        )
        for c, move in enumerate(moves)
    )
    chosen = _combination(design, moves, mean[0], directions, rule)
    levels = design.levels.tolist()
    row = [chosen[name] for name in design.factors]
    return Read(
        effects=effects,
        chosen=chosen,
        statistic=observed,
        share=share,
        patterns=len(signs),
        nominated=nominated,
        predicted=_predicted(moves, mean[0], chosen),
        row=levels.index(row) if row in levels else None,
        persistence=_persistence(by_window),
        curvature=_curvature(design, signed, weights, contrasts, moves),
        spread=float(np.sqrt(by_window.var(axis=0, ddof=1).mean())),
        outcome=NOMINATED if nominated else NOT_NOMINATED,
    )


def grid(
    design: Design,
    values: Mapping[str, np.ndarray],
    days: Sequence[float] | np.ndarray,
    rule: Rule,
    directions: Mapping[str, str],
    level: float = 2.0,
) -> Grid:
    """Every factor's effect on every response, and how many would look clear by
    chance.

    Parameters
    ----------
    design : Design
        The design that was run.
    values : Mapping[str, np.ndarray]
        Per response, what ``read`` takes: shape ``(treatments, windows)``.
    days : Sequence[float] | np.ndarray
        The scored days of each window.
    rule : Rule
        The rule, for its sign patterns.
    directions : Mapping[str, str]
        Per response, ``"max"`` or ``"min"``; a response without one reads as
        ``"max"``.
    level : float, optional
        The size of ``t`` a cell is counted from.

    Returns
    -------
    Grid
        The effects per response, the cells at or past ``level``, and that count's
        null.

    Raises
    ------
    Refused
        As ``read`` refuses, for any response.
    """
    weights = np.asarray(days, dtype=np.float64)
    contrasts, moves = _contrasts(design)
    signs = _patterns(len(weights), rule)
    effects: dict[str, tuple[Effect, ...]] = {}
    counts = np.zeros(len(signs))
    for name, table in values.items():
        table = np.asarray(table, dtype=np.float64)
        _refuse_shape(design, table, weights, rule)
        signed = table if directions.get(name, "max") == "max" else -table
        by_window = (contrasts @ signed).T
        mean, se = _moments(by_window[None] * signs[:, :, None], weights)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(se > 0, mean / se, np.where(mean == 0, 0.0, np.inf))
        counts += (np.abs(t) >= level).sum(axis=1)
        effects[name] = tuple(
            Effect(
                move.factor,
                move.level,
                float(mean[0, c]),
                float(se[0, c]),
                _ratio(float(mean[0, c]), float(se[0, c])),
                by_window[:, c],
            )
            for c, move in enumerate(moves)
        )
    return Grid(
        effects=effects,
        level=level,
        clear=int(counts[0]),
        cells=len(values) * len(moves),
        by_chance=float(counts.mean()),
        share=float((counts >= counts[0]).mean()),
    )


def power(
    columns: Sequence[Column],
    windows: int,
    spread: float,
    effects: Sequence[float],
    rule: Rule,
    *,
    real: int = 1,
    persistence: float = 0.0,
    days: Sequence[float] | np.ndarray | None = None,
    studies: int = 2000,
    seed: int = 0,
    design: Design | None = None,
    terms: str = MAIN,
) -> tuple[Power, ...]:
    """How often the whole read nominates, simulated before any run.

    Each simulated study draws every factor's effect in every window around its
    true value, makes the rule's choice and judges the statistic against its own
    sign-flip null, as ``read`` does. The first ``real`` factors hold the true
    effect, on the high side or the first option; the rest hold none, and any of
    them in a nominated treatment is a passenger. Nothing true is always the
    first row: its ``nominates`` is the share of studies that nominate by chance.

    Parameters
    ----------
    columns : Sequence[Column]
        The factors of the design to be run.
    windows : int
        The walk-forward windows.
    spread : float
        The standard deviation of one factor's effect across windows, measured:
        ``Read.spread`` of an earlier stage, or from replicates of the reference.
    effects : Sequence[float]
        The true effect sizes to try, in the metric's units.
    rule : Rule
        The rule to be committed.
    real : int, optional
        How many factors hold the true effect.
    persistence : float, optional
        The correlation of a factor's effect between adjacent windows.
    days : Sequence[float] | np.ndarray, optional
        The scored days of each window; equal when not given.
    studies : int, optional
        The studies simulated per effect size.
    seed : int, optional
        Seeds the simulation.
    design : Design, optional
        The design to be run; a model past the main effects needs it for its
        candidates.
    terms : str, optional
        The terms of the model. Past the main effects, every coefficient is drawn
        with a main effect's spread and no interaction is true, so the table shows
        what the wider choice costs.

    Returns
    -------
    tuple[Power, ...]
        One row for nothing true, then one per effect size.

    Raises
    ------
    Refused
        When ``real`` exceeds the factors, ``spread`` is not positive, the windows
        are too few for the rule's bar to be reached, or ``terms`` is past the main
        effects and no design is given.
    """
    columns = tuple(columns)
    if not 0 < real <= len(columns) or spread <= 0 or not -1 < persistence < 1:
        raise Refused(
            f"power needs a positive spread, a persistence inside (-1, 1) and 1 to "
            f"{len(columns)} real factors; got spread={spread}, "
            f"persistence={persistence}, real={real}"
        )
    weights = np.ones(windows) if days is None else np.asarray(days, dtype=np.float64)
    moves = [m for column in columns for m in _moves(column)]
    quick = dataclasses.replace(rule, draws=min(rule.draws, POWER_PATTERNS))
    _refuse_windows(len(weights), quick)
    signs = _patterns(len(weights), quick)
    if terms != MAIN:
        if design is None:
            raise Refused(f"power with terms={terms!r} needs the design to be run")
        return _surface_power(
            design,
            terms,
            weights,
            signs,
            spread,
            effects,
            quick,
            real,
            persistence,
            studies,
            seed,
        )
    truth = np.zeros(len(moves))
    held = [
        next(c for c, m in enumerate(moves) if m.factor == col.name)
        for col in columns[:real]
    ]
    random = np.random.default_rng(seed)
    table = []
    for size in (0.0, *effects):
        truth[:] = 0.0
        truth[held] = size
        hits, kept, passengers = 0, 0, 0
        for _ in range(studies):
            drawn = _draw(random, columns, len(weights), spread, persistence) + truth
            statistics = _statistics(
                drawn[None] * signs[:, :, None], weights, moves, quick
            )
            observed = statistics[0]
            if (statistics < observed).mean() < quick.bar:
                continue
            directions = _choose(drawn[None], weights, moves, quick)[0]
            mean, _ = _moments(drawn[None], weights)
            moved = _moved(moves, mean[0], directions, quick)
            hits += 1
            kept += sum(
                moved.get(col.name) == moves[c].level
                for col, c in zip(columns[:real], held, strict=True)
                if size
            )
            passengers += sum(
                name not in {col.name for col in columns[:real]} or not size
                for name in moved
            )
        table.append(
            Power(
                float(size),
                hits / studies,
                kept / hits if hits else 0.0,
                passengers / hits if hits else 0.0,
            )
        )
    return tuple(table)


def power_markdown(table: Sequence[Power]) -> str:
    """A power table as markdown, nothing true first."""
    lines = [
        "| true effect | nominates | real factors kept | passengers |",
        "|---|---|---|---|",
    ]
    for row in table:
        said = "nothing true" if row.effect == 0 else f"{row.effect:g}"
        lines.append(
            f"| {said} | {row.nominates:.2f} | {row.kept:.2f} | {row.passengers:.2f} |"
        )
    return "\n".join(lines)


# Private Functions ==================================================================


@dataclasses.dataclass(frozen=True)
class _Move:
    """One contrast: the gain of moving ``factor`` to ``level``."""

    factor: str
    level: int
    numeric: bool


def _moves(column: Column) -> list[_Move]:
    if column.numeric:
        return [_Move(column.name, 1, True)]
    return [_Move(column.name, o, False) for o in range(1, column.options + 1)]


def _contrasts(design: Design) -> tuple[np.ndarray, list[_Move]]:
    """One row of treatment weights per move, over the rows of ``design.levels``; the
    reference takes no part when it is a treatment of its own.
    """
    levels = design.levels
    inside = np.ones(len(levels), dtype=bool)
    if design.centre:
        inside[design.reference] = False
    moves: list[_Move] = []
    rows: list[np.ndarray] = []
    for j, column in enumerate(design.columns):
        for move in _moves(column):
            base = -1 if column.numeric else 0
            up = inside & (levels[:, j] == move.level)
            down = inside & (levels[:, j] == base)
            weight = up / up.sum() - down / down.sum()
            rows.append(weight / 2 if column.numeric else weight)
            moves.append(move)
    table = np.array(rows)
    for (a, first), (b, second) in itertools.combinations(enumerate(moves), 2):
        if first.factor != second.factor and abs(table[a] @ table[b]) > 1e-9:
            raise Refused(
                f"the treatments are not balanced: the contrast of {first.factor} "
                "leans "
                f"on that of {second.factor}. A read decides on a balanced stage; "
                "lay the treatments out with ml_lab.designs and augment with fold_over "
                "or add_factor"
            )
    return table, moves


def _read_surface(
    design: Design, signed: np.ndarray, weights: np.ndarray, rule: Rule, terms: str
) -> Read:
    """The read of a model past the main effects: every block is fitted by least
    squares, and the nomination is chosen among the candidates by predicted gain.
    """
    fit = model(design, terms)
    compare, moves = _comparisons(design, fit)
    beta = signed.T @ fit.solve.T
    by_window = beta @ compare.T
    mean, se = _moments(by_window[None], weights)
    signs = _patterns(len(weights), rule)
    statistics, picked, predicted, joined = _surface(
        beta[None] * signs[:, :, None], weights, fit, compare, moves, rule
    )
    observed = float(statistics[0])
    share = float((statistics < observed).mean())
    nominated = bool(observed > -np.inf and share >= rule.bar)
    chosen = dict(
        zip(design.factors, (int(v) for v in fit.grid[picked[0]]), strict=True)
    )
    if observed == -np.inf:
        chosen = dict.fromkeys(design.factors, 0)
    levels = design.levels.tolist()
    row = [chosen[name] for name in design.factors]
    apart = beta @ fit.contrasts.T
    apart_mean, apart_se = _moments(apart[None], weights)
    return Read(
        effects=tuple(
            _effect(move.factor, move.level, mean[0, c], se[0, c], by_window[:, c])
            for c, move in enumerate(moves)
        ),
        chosen=chosen,
        statistic=observed,
        share=share,
        patterns=len(signs),
        nominated=nominated,
        predicted=float(predicted[0]) if observed > -np.inf else 0.0,
        row=levels.index(row) if row in levels else None,
        persistence=_persistence(by_window),
        curvature=_lack_of_fit(design, signed, weights, fit, beta, terms),
        spread=float(np.sqrt(by_window.var(axis=0, ddof=1).mean())),
        outcome=NOMINATED if nominated else NOT_NOMINATED,
        terms=terms,
        interactions=tuple(
            _effect(label, 0, apart_mean[0, c], apart_se[0, c], apart[:, c])
            for c, (_, label) in enumerate(fit.named)
        ),
        joined=tuple(
            term.name
            for took, term in zip(
                joined[0], (t for t in fit.terms if t.kind != "main"), strict=True
            )
            if took
        ),
        aliased=fit.aliased,
    )


def _effect(
    factor: str, level: int, mean: float, se: float, by_window: np.ndarray
) -> Effect:
    return Effect(
        factor, level, float(mean), float(se), _ratio(float(mean), float(se)), by_window
    )


def _comparisons(design: Design, fit: Model) -> tuple[np.ndarray, list[_Move]]:
    """Per move, the combination of coefficients that is its gain: a numeric
    factor's slope, and a categorical option against the reference level, each
    averaged over the other factors.
    """
    moves: list[_Move] = []
    rows: list[np.ndarray] = []
    for column in design.columns:
        own = fit.term(column.name).columns
        for move in _moves(column):
            row = np.zeros(len(fit.labels))
            if column.numeric:
                row[own[0]] = 1.0
            else:
                row[list(own)] = 1.0
                row[own[move.level - 1]] += 1.0
            rows.append(row)
            moves.append(move)
    return np.array(rows), moves


def _surface(
    beta: np.ndarray,
    weights: np.ndarray,
    fit: Model,
    compare: np.ndarray,
    moves: list[_Move],
    rule: Rule,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per pattern, the statistic of the candidate the fitted equation predicts the
    largest gain for, that candidate, its predicted gain, and which interactions
    and squared terms took part. ``beta`` is ``(patterns, windows, columns)``.

    With an incumbent the gain is over the reference: a main effect counts where
    the rule would make its move alone, and a factor leaves the reference only for
    a gain. Without one the gain is over the average of the candidates and every
    main effect counts. An interaction or a squared term counts when one of its
    contrasts is more than the threshold's standard errors from zero.
    """
    later = [term for term in fit.terms if term.kind != "main"]
    width = len(fit.labels)
    moved = (fit.grid != 0).sum(axis=1)
    if rule.incumbent:
        spans = fit.rows - fit.reference
    else:
        spans = fit.rows - fit.rows.mean(axis=0)
    shown = _shown(fit, moves)
    statistics = np.empty(len(beta))
    picked = np.zeros(len(beta), dtype=np.int64)
    predicted = np.zeros(len(beta))
    joined = np.zeros((len(beta), len(later)), dtype=bool)
    for start in range(0, len(beta), 256):
        part = beta[start : start + 256]
        mean, _ = _moments(part, weights)
        apart_mean, apart_se = _moments(part @ fit.contrasts.T, weights)
        clear = np.abs(apart_mean) > rule.threshold * apart_se
        weight = np.zeros((len(part), width))
        for t, term in enumerate(later):
            own = [c for c, (name, _) in enumerate(fit.named) if name == term.name]
            joins = clear[:, own].any(axis=1)
            joined[start : start + 256, t] = joins
            weight[:, list(term.columns)] = joins[:, None]
        reach = spans[None, :, :] * weight[:, None, :]
        if rule.incumbent:
            made = _choose(part @ compare.T, weights, moves, rule) != 0
            reach = reach + np.einsum("pm,xm,mc->pxc", made, shown, compare)
        else:
            mains = [
                c for term in fit.terms if term.kind == "main" for c in term.columns
            ]
            reach[:, :, mains] = spans[None, :, mains]
        gain = np.einsum("pxc,pc->px", reach, mean)
        scale = np.abs(gain).max(axis=1, keepdims=True) + 1e-300
        best = (gain - 1e-9 * scale * moved[None, :]).argmax(axis=1)
        rows = np.arange(len(part))
        total = np.einsum("pwc,pc->pw", part, reach[rows, best])
        total_mean, total_se = _moments(total[:, :, None], weights)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                total_se[:, 0] > 0, total_mean[:, 0] / total_se[:, 0], np.inf
            )
        stays = rule.incumbent & (gain[rows, best] <= 0)
        statistics[start : start + 256] = np.where(stays, -np.inf, ratio)
        picked[start : start + 256] = best
        predicted[start : start + 256] = gain[rows, best]
    return statistics, picked, predicted, joined


def _surface_power(
    design: Design,
    terms: str,
    weights: np.ndarray,
    signs: np.ndarray,
    spread: float,
    effects: Sequence[float],
    rule: Rule,
    real: int,
    persistence: float,
    studies: int,
    seed: int,
) -> tuple[Power, ...]:
    """``power`` for a model past the main effects: each study draws every
    coefficient in every window and is read as ``_surface`` reads one.
    """
    fit = model(design, terms)
    compare, moves = _comparisons(design, fit)
    scale = np.ones(len(fit.labels))
    truth = np.zeros(len(fit.labels))
    wide = {c.name: c for c in design.columns}
    for term in fit.terms:
        held = [wide[name] for name in term.factors]
        scale[list(term.columns)] = np.prod(
            [1.0 if c.numeric else np.sqrt((1 - 1 / (c.options + 1)) / 2) for c in held]
        )
    for column in design.columns[:real]:
        own = fit.term(column.name).columns
        if column.numeric:
            truth[own[0]] = 1.0
        else:
            truth[list(own)] = -1.0 / (column.options + 1)
            truth[own[0]] += 1.0
    named = [c.name for c in design.columns]
    random = np.random.default_rng(seed)
    table = []
    for size in (0.0, *effects):
        hits, kept, passengers = 0, 0, 0
        for _ in range(studies):
            noise = _series(random, len(weights), len(fit.labels), persistence)
            drawn = spread * scale * noise + size * truth
            statistics, picked, _, _ = _surface(
                drawn[None] * signs[:, :, None], weights, fit, compare, moves, rule
            )
            observed = statistics[0]
            if observed == -np.inf or (statistics < observed).mean() < rule.bar:
                continue
            chosen = dict(zip(named, fit.grid[picked[0]].tolist(), strict=True))
            hits += 1
            kept += sum(chosen[name] == 1 for name in named[:real] if size)
            passengers += sum(
                bool(level) and (name not in named[:real] or not size)
                for name, level in chosen.items()
            )
        table.append(
            Power(
                float(size),
                hits / studies,
                kept / hits if hits else 0.0,
                passengers / hits if hits else 0.0,
            )
        )
    return tuple(table)


def _shown(fit: Model, moves: list[_Move]) -> np.ndarray:
    """Per candidate and move, how much of the move the candidate makes: a numeric
    factor's coded level, and 1 where a categorical factor sits at the option.
    """
    names = [term.name for term in fit.terms if term.kind == "main"]
    out = np.zeros((len(fit.grid), len(moves)))
    for c, move in enumerate(moves):
        level = fit.grid[:, names.index(move.factor)]
        out[:, c] = level if move.numeric else level == move.level
    return out


def _lack_of_fit(
    design: Design,
    signed: np.ndarray,
    weights: np.ndarray,
    fit: Model,
    beta: np.ndarray,
    terms: str,
) -> Effect | None:
    """The reference against what a first-order model predicts at it, when the
    reference is a treatment of its own that the fit left out.
    """
    if terms == QUADRATIC or not design.centre:
        return None
    gap = signed[design.reference] - beta @ fit.reference
    mean, se = _moments(gap[None, :, None], weights)
    return _effect("curvature", 0, mean[0, 0], se[0, 0], gap)


def _moments(effects: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The day-weighted mean over windows and its standard error from the scatter
    across them; ``effects`` is ``(patterns, windows, moves)``.
    """
    n = len(weights)
    share = weights / weights.sum()
    mean = np.einsum("w,pwc->pc", share, effects)
    scatter = np.einsum("w,pwc->pc", share**2, (effects - mean[:, None, :]) ** 2)
    return mean, np.sqrt(scatter * n / (n - 1))


def _choose(
    effects: np.ndarray, weights: np.ndarray, moves: list[_Move], rule: Rule
) -> np.ndarray:
    """Per pattern, the weight of each move in the statistic: 1 or -1 for a move the
    rule makes, a share of -1 for the levels a best level is judged against when
    there is no incumbent, and 0 for a move it leaves.
    """
    mean, se = _moments(effects, weights)
    out = np.zeros_like(mean)
    for factor in dict.fromkeys(m.factor for m in moves):
        held = [c for c, m in enumerate(moves) if m.factor == factor]
        part, error = mean[:, held], se[:, held]
        if moves[held[0]].numeric:
            side = np.sign(part[:, 0])
            clear = np.abs(part[:, 0]) > rule.threshold * error[:, 0]
            out[:, held[0]] = side if not rule.incumbent else side * clear
        elif rule.incumbent:
            best = part.argmax(axis=1)
            rows = np.arange(len(part))
            clear = part[rows, best] > rule.threshold * error[rows, best]
            out[rows, np.array(held)[best]] = clear
        else:
            rest = -1.0 / len(held)
            best = np.column_stack([np.zeros(len(part)), part]).argmax(axis=1)
            out[:, held] = rest
            rows = np.flatnonzero(best > 0)
            out[rows, np.array(held)[best[rows] - 1]] = 1.0
    return out


def _statistics(
    effects: np.ndarray, weights: np.ndarray, moves: list[_Move], rule: Rule
) -> np.ndarray:
    """Per pattern, the summed effect of the moves over its standard error; minus
    infinity where no factor moves.
    """
    directions = _choose(effects, weights, moves, rule)
    total = np.einsum("pwc,pc->pw", effects, directions)
    mean, se = _moments(total[:, :, None], weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(se[:, 0] > 0, mean[:, 0] / se[:, 0], np.inf)
    return np.where(np.abs(directions).sum(axis=1) > 0, ratio, -np.inf)


def _patterns(windows: int, rule: Rule) -> np.ndarray:
    """Sign patterns over the windows, the unchanged one first: every pattern when
    there are no more than ``rule.draws``, a sample otherwise. Adjacent windows
    share a sign in groups of ``rule.together``.
    """
    groups = -(-windows // rule.together)
    if 2**groups <= rule.draws:
        base = np.array(list(itertools.product((1.0, -1.0), repeat=groups)))
    else:
        random = np.random.default_rng(rule.seed)
        base = random.choice((1.0, -1.0), size=(rule.draws, groups))
        base[0] = 1.0
    return np.repeat(base, rule.together, axis=1)[:, :windows]


def _moved(
    moves: list[_Move], mean: np.ndarray, directions: np.ndarray, rule: Rule
) -> dict[str, int]:
    """The factors that leave the reference, with the level each moves to."""
    out: dict[str, int] = {}
    for factor in dict.fromkeys(m.factor for m in moves):
        held = [c for c, m in enumerate(moves) if m.factor == factor]
        if moves[held[0]].numeric:
            side = int(directions[held[0]])
            if side:
                out[factor] = side
        elif rule.incumbent:
            taken = [c for c in held if directions[c] > 0]
            if taken:
                out[factor] = moves[taken[0]].level
        else:
            best = int(np.argmax([0.0, *mean[held]]))
            if best:
                out[factor] = moves[held[best - 1]].level
    return out


def _combination(
    design: Design,
    moves: list[_Move],
    mean: np.ndarray,
    directions: np.ndarray,
    rule: Rule,
) -> dict[str, int]:
    moved = _moved(moves, mean, directions, rule)
    return {name: moved.get(name, 0) for name in design.factors}


def _predicted(moves: list[_Move], mean: np.ndarray, chosen: dict[str, int]) -> float:
    """The chosen treatment's gain over the reference as the effects add."""
    total = 0.0
    for c, move in enumerate(moves):
        level = chosen[move.factor]
        if move.numeric:
            total += level * float(mean[c])
        elif level == move.level:
            total += float(mean[c])
    return total


def _persistence(by_window: np.ndarray) -> float:
    """The lag-one correlation of the effects across windows, pooled over moves."""
    centred = by_window - by_window.mean(axis=0)
    total = float((centred**2).sum())
    if total == 0:
        return 0.0
    return float((centred[:-1] * centred[1:]).sum()) / total


def _curvature(
    design: Design,
    signed: np.ndarray,
    weights: np.ndarray,
    contrasts: np.ndarray,
    moves: list[_Move],
) -> Effect | None:
    """The reference against the first-order prediction at it: the mean of the
    factorial treatments, less what each categorical option adds to that mean.
    """
    if not design.centre:
        return None
    levels = design.levels
    inside = np.arange(len(levels)) != design.reference
    predicted = signed[inside].mean(axis=0)
    for c, move in enumerate(moves):
        if not move.numeric:
            j = design.factors.index(move.factor)
            held = (levels[inside, j] == move.level).mean()
            predicted = predicted - held * (contrasts[c] @ signed)
    gap = signed[design.reference] - predicted
    mean, se = _moments(gap[None, :, None], weights)
    return Effect(
        "curvature",
        0,
        float(mean[0, 0]),
        float(se[0, 0]),
        _ratio(float(mean[0, 0]), float(se[0, 0])),
        gap,
    )


def _draw(
    random: np.random.Generator,
    columns: tuple[Column, ...],
    windows: int,
    spread: float,
    persistence: float,
) -> np.ndarray:
    """One study's effects with nothing true, ``(windows, moves)``: each move has
    the given spread across windows and persistence between adjacent ones, and the
    options of one factor share their reference level's noise.
    """
    parts = []
    for column in columns:
        if column.numeric or column.options == 1:
            parts.append(_series(random, windows, 1, persistence))
        else:
            level = _series(random, windows, column.options + 1, persistence)
            parts.append((level[:, 1:] - level[:, :1]) / np.sqrt(2))
    return spread * np.hstack(parts)


def _series(
    random: np.random.Generator, windows: int, count: int, persistence: float
) -> np.ndarray:
    """Unit-variance series over windows, each correlated with its last value."""
    out = np.empty((windows, count))
    out[0] = random.standard_normal(count)
    fresh = np.sqrt(1 - persistence**2)
    for w in range(1, windows):
        out[w] = persistence * out[w - 1] + fresh * random.standard_normal(count)
    return out


def _ratio(mean: float, se: float) -> float:
    if se > 0:
        return mean / se
    return float(np.sign(mean) * np.inf) if mean else 0.0


def _refuse_shape(design: Design, values: np.ndarray, weights: np.ndarray, rule: Rule):
    expected = (len(design.levels), len(weights))
    if values.shape != expected or not np.isfinite(values).all():
        raise Refused(
            f"a read takes one finite value per treatment and window, shape "
            f"{expected}; "
            f"got {values.shape}"
        )
    if (weights <= 0).any():
        raise Refused("every window needs scored days")
    _refuse_windows(len(weights), rule)


def _refuse_windows(windows: int, rule: Rule):
    if not 0 < rule.bar < 1 or rule.threshold < 0 or rule.together < 1:
        raise Refused(
            f"a rule needs a bar inside (0, 1), a threshold of zero or more and "
            f"together of one or more; got {rule}"
        )
    groups = -(-windows // rule.together)
    patterns = min(2**groups, rule.draws)
    if windows < 3 or (patterns - 1) / patterns < rule.bar:
        raise Refused(
            f"{windows} windows flipped {rule.together} together give {patterns} "
            f"sign patterns, too few to reach a bar of {rule.bar}; use more "
            "windows, flip fewer together or lower the bar"
        )
