"""Reading the stored series and predictions back: scores paired row by row, and a
pipeline's test predictions stitched in fold order.

The views pair scores fold by fold; at one fold, or to read the noise of a pooled
metric, pair the series a score stores. A metric that adds over rows (a PnL, a summed
loss) has the sum of row differences as its pooled difference. Two scores pair when
their folds' test ranges cover the same rows in row order, so a refit-cadence twin of
an evaluation, the same rows under finer folds, pairs against the house score. A
metric that does not add over rows (an AUC, a correlation, a Sharpe) has no row
differences to sum: ``paired_metric`` resamples the two series together and reads the
spread of the metric's difference, which is the only paired read at one fold.
``predictions`` reads what a score scored, for a plot or an analysis outside a scorer.
``smallest_detectable`` says how small a true difference a count of folds would
have shown, so a difference with no t is read against what the design could see.
``leave_one_out`` reads what each change adds to a merged pipeline as an interval
against a noise floor, so a change is kept, dropped or left undecided on more than
one number.
``effects`` reads a factorial design's main effects and two-way interactions from
the fold metrics of its pipelines.

Examples
--------
>>> result = paired(ledger, score_a, score_b, "pnl", chunk_rows=500)  # doctest: +SKIP
>>> result.pooled_delta / result.se_chunk  # doctest: +SKIP
2.1
>>> paired_sets(ledger, evaluation, "sharpe", seeds_b, seeds_a).t  # doctest: +SKIP
1.7
>>> read = paired_metric(ledger, score_a, score_b, metrics, "auc")  # doctest: +SKIP
>>> read.delta / read.se  # doctest: +SKIP
2.6
>>> round(smallest_detectable(delta_std=0.0001, n_folds=5), 6)
0.000166
>>> without = {"lookup": no_lookup.id, "digits": no_digits.id}  # doctest: +SKIP
>>> for c in leave_one_out(  # doctest: +SKIP
...     ledger, evaluation, "auc", full.id, without, floor=8e-5
... ):
...     print(c.change, c.verdict)
lookup keep
digits undecided
>>> design = factorial(ridge, shrunk, wide)  # doctest: +SKIP
>>> [e.factors for e in effects(ledger, evaluation, "mse", design)]  # doctest: +SKIP
[('shrunk',), ('wide',), ('shrunk', 'wide')]
>>> predictions(ledger, evaluation, pipeline).ranges  # doctest: +SKIP
((800, 1000), (1000, 1200))
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ml_lab import formats
from ml_lab._older import older
from ml_lab.dataset import Range
from ml_lab.experiment import Pipeline
from ml_lab.ledger import Event, Ledger, Refused

RESAMPLES = 1000
SEED = 0
_STAGE = "declare an ml_lab.stages.Stage and read it once: lab register, run, read"
ALPHA = 0.05
POWER = 0.8
KEEP, DROP, UNDECIDED = "keep", "drop", "undecided"
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)


@dataclasses.dataclass(frozen=True)
class Paired:
    """Two series paired row by row: the summed differences and their standard errors.

    Attributes
    ----------
    n : int
        Rows paired.
    pooled_delta : float
        The sum of the row differences, the first score's minus the second's.
    se_iid : float
        ``sqrt(n) * d.std(ddof=1)``: the standard error with independent rows.
    se_chunk : float | None
        The standard error by a paired bootstrap over contiguous chunks of
        ``chunk_rows`` rows; None without ``chunk_rows``. ``se_block`` was its name
        before 0.4.0 and goes in 0.5.0.
    fold_deltas : tuple[float, ...]
        The row differences summed within each of the first score's folds, so a
        finer-grained twin regroups into the house folds when the house score is
        passed first.
    """

    n: int
    pooled_delta: float
    se_iid: float
    se_chunk: float | None
    fold_deltas: tuple[float, ...]

    @property
    def se_block(self) -> float | None:
        _warn_renamed("Paired.se_block", "se_chunk")
        return self.se_chunk


def paired(
    ledger: Ledger,
    score_a: str,
    score_b: str,
    column: str,
    chunk_rows: int | None = None,
    *,
    block_rows: int | None = None,
) -> Paired:
    """Pair one column of two scores' series row by row.

    Two scores of one evaluation, or of two evaluations with the same folds, pair as
    stored, overlapping test windows included. Two scores of different evaluations
    pair when their folds' test ranges cover the same rows in row order. The chunk
    bootstrap draws chunks with replacement ``RESAMPLES`` times under a fixed seed,
    so one call returns one number; the last chunk may be short.

    Parameters
    ----------
    ledger : Ledger
        The ledger holding both scores.
    score_a, score_b : str
        Score ids; the differences are ``score_a`` minus ``score_b``.
    column : str
        The series column to pair, as the scorer named it.
    chunk_rows : int, optional
        Rows per bootstrap chunk; None skips the chunk bootstrap.
    block_rows : int, optional
        The name of ``chunk_rows`` before 0.4.0; gone in 0.5.0.

    Returns
    -------
    Paired
        The paired differences with their standard errors.

    Raises
    ------
    Refused
        When a score or column is missing, the scores are on different datasets,
        their folds cover different rows, or the series differ in length.
    """
    older(
        "paired",
        f"compare a candidate with the reference as a stage of one factor: {_STAGE}",
    )
    (a, rows_a), (b, rows_b) = (_series(ledger, s, column) for s in (score_a, score_b))
    _refuse_unpaired(ledger, score_a, score_b, len(a), len(b))
    d = a - b
    se_chunk = None
    if block_rows is not None:
        _warn_renamed("block_rows", "chunk_rows")
        chunk_rows = block_rows
    if chunk_rows is not None:
        sums = np.add.reduceat(d, np.arange(0, len(d), chunk_rows))
        draws = np.random.default_rng(SEED).integers(
            0, len(sums), (RESAMPLES, len(sums))
        )
        se_chunk = float(sums[draws].sum(axis=1).std(ddof=1))
    cuts = np.cumsum([0, *rows_a[:-1]])
    folds = tuple(float(v) for v in np.add.reduceat(d, cuts))
    return Paired(
        len(d), float(d.sum()), float(np.sqrt(len(d)) * d.std(ddof=1)), se_chunk, folds
    )


@dataclasses.dataclass(frozen=True)
class MetricPaired:
    """Two scores' series resampled together: a metric's difference and its spread.

    Attributes
    ----------
    n : int
        Rows paired.
    n_folds : int
        The first score's folds, the strata of the resampling.
    delta : float
        The mean over those folds of the metric on the first score's series minus
        the metric on the second's: ``head_to_head.delta_mean`` when both scores are
        of one evaluation.
    se : float
        The standard deviation of that difference over the resamples.
    low, high : float
        Its ``alpha / 2`` and ``1 - alpha / 2`` quantiles over the resamples: the
        2.5th and 97.5th percentiles at the default.
    fold_deltas : tuple[float, ...]
        The per-fold differences on the stored series, in fold order.
    resamples : int
        The resamples drawn.
    alpha : float
        One minus the level of the interval.
    """

    n: int
    n_folds: int
    delta: float
    se: float
    low: float
    high: float
    fold_deltas: tuple[float, ...]
    resamples: int
    alpha: float = ALPHA


def paired_metric(
    ledger: Ledger,
    score_a: str,
    score_b: str,
    metrics: Callable[[np.ndarray], dict[str, float]],
    metric: str,
    chunk_rows: int = 1,
    resamples: int = RESAMPLES,
    alpha: float = ALPHA,
    *,
    block_rows: int | None = None,
) -> MetricPaired:
    """A paired bootstrap of one metric over two scores' stored series.

    For a metric that does not add over rows, and for any metric at one fold, where
    ``head_to_head`` has no ``t``. Each resample draws the same rows from both
    series, within each of the first score's folds, so the pairing and the fold
    sizes hold, computes the metric per fold on both and takes the mean difference.
    The draws are under a fixed seed, so one call returns one number. ``metrics``
    receives a series as it was stored: ``(rows,)`` when it has one column, else
    ``(rows, c)`` in the stored column order.

    Parameters
    ----------
    ledger : Ledger
        The ledger holding both scores.
    score_a, score_b : str
        Score ids; the difference is ``score_a`` minus ``score_b``.
    metrics : Callable[[np.ndarray], dict[str, float]]
        The scorer's ``metrics``, or any function of a series returning named
        numbers.
    metric : str
        The name to read from what ``metrics`` returns.
    chunk_rows : int, optional
        Rows per resampled chunk: 1 draws rows independently, more draws contiguous
        chunks, for a series whose rows depend on their neighbours.
    resamples : int, optional
        How many resamples to draw.
    block_rows : int, optional
        The name of ``chunk_rows`` before 0.4.0; gone in 0.5.0.
    alpha : float, optional
        One minus the interval's level. Several comparisons on one val range share
        0.05 between them: pass the alpha ``lab run`` prints after a val run. Each
        tail holds ``resamples * alpha / 2`` draws, so raise ``resamples`` as
        ``alpha`` shrinks.

    Returns
    -------
    MetricPaired
        The difference on the stored series with its bootstrap spread.

    Raises
    ------
    Refused
        When ``paired`` would refuse the two scores, ``metrics`` does not return
        ``metric``, ``chunk_rows`` is below 1, ``resamples`` below 2, ``alpha`` is
        not strictly between 0 and 1 or leaves a tail of less than one draw, or the
        metric is not finite on the stored series or on a resample.
    """
    older(
        "paired_metric",
        "lab read checks a stage's nomination on the held-back rows, as "
        "ml_lab.stages.held_back",
    )
    if block_rows is not None:
        _warn_renamed("block_rows", "chunk_rows")
        chunk_rows = block_rows
    return _paired_metric(
        ledger, score_a, score_b, metrics, metric, chunk_rows, resamples, alpha
    )


def _paired_metric(
    ledger: Ledger,
    score_a: str,
    score_b: str,
    metrics: Callable[[np.ndarray], dict[str, float]],
    metric: str,
    chunk_rows: int = 1,
    resamples: int = RESAMPLES,
    alpha: float = ALPHA,
) -> MetricPaired:
    """``paired_metric`` without its warning: what a stage's held-back check runs."""
    if chunk_rows < 1 or resamples < 2:
        raise Refused(
            f"chunk_rows={chunk_rows} and resamples={resamples}: a chunk holds at "
            "least one row and a spread needs at least two resamples"
        )
    _refuse_level(alpha=alpha)
    if resamples * alpha / 2 < 1:
        raise Refused(
            f"alpha={alpha} over resamples={resamples} leaves each tail less than "
            f"one draw; pass resamples of at least {math.ceil(2 / alpha)}"
        )
    (a, rows_a), (b, _) = (_table(ledger, s) for s in (score_a, score_b))
    _refuse_unpaired(ledger, score_a, score_b, len(a), len(b))
    cuts = np.cumsum([0, *rows_a])
    folds = list(zip(cuts[:-1], cuts[1:], strict=True))

    def difference(rows: np.ndarray | slice, what: str) -> float:
        values = []
        for series in (a, b):
            named = metrics(series[rows])
            if metric not in named:
                raise Refused(f"metrics returns {sorted(named)}, not {metric}")
            values.append(float(named[metric]))
        if not np.isfinite(values).all():
            raise Refused(
                f"{metric} is not finite on {what}; a fold too small for the "
                "metric cannot be resampled, so pair scores with larger folds"
            )
        return values[0] - values[1]

    stored = tuple(difference(slice(lo, hi), "the stored series") for lo, hi in folds)
    random = np.random.default_rng(SEED)
    draws = np.array(
        [
            np.mean(
                [
                    difference(
                        _draw(random, int(lo), int(hi), chunk_rows), "a resample"
                    )
                    for lo, hi in folds
                ]
            )
            for _ in range(resamples)
        ]
    )
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return MetricPaired(
        len(a),
        len(folds),
        float(np.mean(stored)),
        float(draws.std(ddof=1)),
        float(low),
        float(high),
        stored,
        resamples,
        alpha,
    )


@dataclasses.dataclass(frozen=True)
class SetPaired:
    """Two sets of pipelines paired fold by fold on their set means.

    Attributes
    ----------
    n_folds : int
        Folds where every member of both sets has the metric.
    delta_mean : float
        The mean over folds of the first set's mean metric minus the second's.
    delta_std : float | None
        Its sample standard deviation over folds; None at one fold.
    t : float | None
        ``delta_mean * sqrt(n_folds) / delta_std``; None at one fold or zero spread.
    wins : int | None
        Folds the first set wins by the metric's direction; None without one.
    fold_deltas : tuple[float, ...]
        The per-fold differences of the set means, in fold order.
    """

    n_folds: int
    delta_mean: float
    delta_std: float | None
    t: float | None
    wins: int | None
    fold_deltas: tuple[float, ...]


def paired_sets(
    ledger: Ledger,
    evaluation: str,
    metric: str,
    pipelines: Sequence[str],
    references: Sequence[str],
) -> SetPaired:
    """Pair a set of pipelines against a set of references under one evaluation.

    A seed set against a seed set, or a post-process over seeds against the seeds.
    Each fold's value for a set is the mean of its members' latest scores on
    ``metric``, so the fold-paired t respects the folds the members share instead of
    treating each member as another sample.

    Parameters
    ----------
    ledger : Ledger
        The ledger holding the scores.
    evaluation : str
        The evaluation id both sets were scored under.
    metric : str
        The metric name, as the scorer's ``metrics`` returns it.
    pipelines, references : Sequence[str]
        Pipeline ids of the two sets; the differences are ``pipelines`` minus
        ``references``.

    Returns
    -------
    SetPaired
        The fold-paired comparison of the two sets.

    Raises
    ------
    Refused
        When a set is empty, a member has no latest score under the evaluation, or
        the members' scores do not share one set of folds.
    """
    older(
        "paired_sets",
        f"give a stage its seeds, which it reads as replicates: {_STAGE}",
    )
    if not pipelines or not references:
        raise Refused("paired_sets needs at least one pipeline id in each set")
    values = _fold_values(ledger, evaluation, metric, [*pipelines, *references])
    folds = sorted(next(iter(values.values())))
    a = np.array([np.mean([values[p][f] for p in pipelines]) for f in folds])
    b = np.array([np.mean([values[p][f] for p in references]) for f in folds])
    d = a - b
    direction = _direction(ledger, evaluation, metric)
    wins = None
    if direction in ("max", "min"):
        wins = int(((d > 0) if direction == "max" else (d < 0)).sum())
    std = float(d.std(ddof=1)) if len(d) > 1 else None
    t = float(d.mean() * np.sqrt(len(d)) / std) if std else None
    return SetPaired(len(d), float(d.mean()), std, t, wins, tuple(map(float, d)))


def smallest_detectable(
    delta_std: float, n_folds: int, alpha: float = ALPHA, power: float = POWER
) -> float:
    """The smallest true paired difference a count of folds would detect.

    ``(t(1 - alpha / 2) + t(power)) * delta_std / sqrt(n_folds)``, both quantiles of
    Student's t on ``n_folds - 1`` degrees of freedom. A true difference of this size
    clears a two-sided fold-paired t test at ``alpha`` in about ``power`` of repeats;
    a smaller one mostly does not, so a small delta with a small t says the folds
    could not have shown it, not that it is absent. At five folds and the defaults it
    is ``1.66 * delta_std``.

    Parameters
    ----------
    delta_std : float
        The sample standard deviation of the paired fold differences:
        ``head_to_head.delta_std``.
    n_folds : int
        The folds paired.
    alpha : float, optional
        The two-sided significance level of the test.
    power : float, optional
        The chance of detecting a true difference of the returned size.

    Returns
    -------
    float
        The difference, in the metric's units and without a sign.

    Raises
    ------
    Refused
        When ``n_folds`` is below 2, ``delta_std`` is negative, or ``alpha`` or
        ``power`` is not strictly between 0 and 1.

    Examples
    --------
    >>> round(smallest_detectable(delta_std=0.0001, n_folds=5), 6)
    0.000166
    """
    _refuse_level(alpha=alpha, power=power)
    if n_folds < 2 or delta_std < 0:
        raise Refused(
            f"delta_std={delta_std} over n_folds={n_folds}: a spread is not negative "
            "and needs at least two folds; at one fold read paired_metric's se"
        )
    df = n_folds - 1
    reach = _t_quantile(1 - alpha / 2, df) + _t_quantile(power, df)
    return reach * delta_std / math.sqrt(n_folds)


@dataclasses.dataclass(frozen=True)
class Contribution:
    """What one change adds to a merged pipeline, read by leaving it out.

    Attributes
    ----------
    change : str
        The name the caller gave the change.
    pipeline : str
        The id of the merge without it.
    n_folds : int
        The folds paired.
    delta_mean : float
        The mean over folds of the full pipeline's metric against the metric without
        the change, signed by the metric's direction so that positive means the
        change helps.
    delta_std : float
        The sample standard deviation of those fold differences.
    low, high : float
        The ``1 - alpha`` interval of ``delta_mean`` on the fold-paired t.
    verdict : str
        ``"drop"`` when the whole interval is under the floor, ``"keep"`` when it is
        above zero and reaches the floor, else ``"undecided"``.
    """

    change: str
    pipeline: str
    n_folds: int
    delta_mean: float
    delta_std: float
    low: float
    high: float
    verdict: str


def leave_one_out(
    ledger: Ledger,
    evaluation: str,
    metric: str,
    full: str,
    without: Mapping[str, str],
    floor: float,
    alpha: float = ALPHA,
) -> tuple[Contribution, ...]:
    """Read each change's contribution to a merged pipeline as an interval.

    ``full`` is the merge of every change and ``without`` names, per change, the
    merge that leaves it out, all scored under one evaluation. A contribution is the
    fold-paired difference between the two, with its ``1 - alpha`` interval on
    Student's t. ``floor`` is the smallest contribution worth a component: the noise
    floor a seed set measured. The verdict reads the interval, not its centre: a
    change whose whole interval is under the floor is dropped, since nothing it could
    plausibly add is worth having; one whose interval is above zero and reaches the
    floor is kept; any other is undecided, which more folds or seeds can settle.

    Parameters
    ----------
    ledger : Ledger
        The ledger holding the scores.
    evaluation : str
        The evaluation id every pipeline was scored under.
    metric : str
        The metric name, as the scorer's ``metrics`` returns it; it needs a direction.
    full : str
        The pipeline id of the merge of every change.
    without : Mapping[str, str]
        Per change, by any name, the pipeline id of the merge without it.
    floor : float
        The smallest contribution worth keeping, in the metric's units.
    alpha : float, optional
        One minus the interval's level.

    Returns
    -------
    tuple[Contribution, ...]
        One per change, in the order of ``without``.

    Raises
    ------
    Refused
        When ``without`` is empty, ``floor`` is negative, ``alpha`` is not strictly
        between 0 and 1, a pipeline has no latest score under the evaluation, the
        scores do not share one set of folds, there is one fold, or the metric has
        no direction.
    """
    older("leave_one_out", f"enter each change as a factor of a stage: {_STAGE}")
    _refuse_level(alpha=alpha)
    if not without or floor < 0:
        raise Refused(
            f"leave_one_out read {len(without)} change(s) against floor={floor}; "
            "name at least one merge that leaves a change out, and a floor of 0 or more"
        )
    values = _fold_values(ledger, evaluation, metric, [full, *without.values()])
    folds = sorted(values[full])
    sign = {"max": 1.0, "min": -1.0}.get(_direction(ledger, evaluation, metric) or "")
    if sign is None or len(folds) < 2:
        raise Refused(
            f"{metric} over {len(folds)} fold(s): an interval on the fold-paired t "
            "needs a metric with a direction and at least two folds; at one fold "
            "read paired_metric"
        )
    reach = _t_quantile(1 - alpha / 2, len(folds) - 1) / math.sqrt(len(folds))
    read = []
    for change, pipeline in without.items():
        d = sign * np.array([values[full][f] - values[pipeline][f] for f in folds])
        mean, std = float(d.mean()), float(d.std(ddof=1))
        low, high = mean - reach * std, mean + reach * std
        verdict = DROP if high < floor else KEEP if low > 0 else UNDECIDED
        read.append(
            Contribution(change, pipeline, len(folds), mean, std, low, high, verdict)
        )
    return tuple(read)


@dataclasses.dataclass(frozen=True)
class Effect:
    """One effect of a two-level factorial design, read fold by fold.

    Attributes
    ----------
    factors : tuple[str, ...]
        One name for a main effect, two for an interaction.
    effect : float
        The mean over folds. A main effect is the metric with the factor on minus
        the metric with it off, each averaged over the design's other settings, in
        the metric's units and signed as ``head_to_head.delta_mean`` is. An
        interaction is half the difference between one factor's effect with the
        other on and with it off: zero when the two add.
    std : float | None
        The sample standard deviation of the per-fold effects; None at one fold.
    se : float | None
        ``std / sqrt(n_folds)``; None at one fold.
    t : float | None
        ``effect / se``; None at one fold or zero spread.
    n_folds : int
        The folds the design's pipelines share.
    aliases : tuple[tuple[str, ...], ...]
        The main effects and two-way interactions a fraction cannot tell from this
        one; ``effect`` is their sum, signed as the design aliases them. Empty in a
        full factorial.
    """

    factors: tuple[str, ...]
    effect: float
    std: float | None
    se: float | None
    t: float | None
    n_folds: int
    aliases: tuple[tuple[str, ...], ...]


def effects(
    ledger: Ledger,
    evaluation: str,
    metric: str,
    design: Mapping[tuple[str, ...], Pipeline],
) -> tuple[Effect, ...]:
    """The main effects and two-way interactions of a factorial design.

    ``design`` is what ``ml_lab.factorial`` returned, every pipeline of it scored
    under the evaluation. Each effect is a contrast over the design's pipelines,
    computed within a fold and then averaged, so its standard error is the spread
    over folds of a paired quantity. Every pipeline enters every effect: with ``n``
    pipelines a main effect averages ``n / 2`` paired differences, where a
    leave-one-out reads one. In a half fraction, effects that share a contrast are
    reported once, under the main effect or the first pair, with the rest as
    ``aliases``.

    Parameters
    ----------
    ledger : Ledger
        The ledger holding the scores.
    evaluation : str
        The evaluation id every pipeline was scored under.
    metric : str
        The metric name, as the scorer's ``metrics`` returns it.
    design : Mapping[tuple[str, ...], Pipeline]
        Per combination, keyed by the names of the factors switched on.

    Returns
    -------
    tuple[Effect, ...]
        The main effects in factor order, then the interactions not aliased with
        an effect already listed.

    Raises
    ------
    Refused
        When the design has fewer than two factors, a factor is not on in exactly
        half the pipelines, two effects are neither separable nor aliased (the
        design is not a full factorial or a regular fraction of one), a pipeline
        has no latest score under the evaluation, or the scores do not share one
        set of folds.
    """
    older(
        "effects",
        "the read of a registered stage gives the effect of each factor: lab read, "
        "or ml_lab.stages.read",
    )
    runs = [tuple(key) for key in design]
    factors = list(dict.fromkeys(name for key in sorted(runs, key=len) for name in key))
    levels = {f: np.array([1.0 if f in key else -1.0 for key in runs]) for f in factors}
    if len(factors) < 2 or any(column.sum() for column in levels.values()):
        raise Refused(
            f"the design switches {factors} over {len(runs)} pipelines; effects "
            "needs at least two factors, each on in exactly half the pipelines, as "
            "ml_lab.factorial lays them out"
        )
    terms: dict[tuple[str, ...], np.ndarray] = {(f,): levels[f] for f in factors}
    for a, b in itertools.combinations(factors, 2):
        terms[a, b] = levels[a] * levels[b]
    kept: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    for term, column in terms.items():
        overlap = {other: abs(float(column @ terms[other])) for other in kept}
        same = [other for other, dot in overlap.items() if dot == len(runs)]
        if any(dot not in (0.0, float(len(runs))) for dot in overlap.values()) or (
            same and len(term) == 1
        ):
            raise Refused(
                f"the effect of {' and '.join(term)} is neither separable from nor "
                "aliased with the design's other effects; effects reads a full "
                "factorial or the half fraction ml_lab.factorial lays out"
            )
        if same:
            kept[same[0]].append(term)
        else:
            kept[term] = []
    ids = [design[key].id for key in design]
    values = _fold_values(ledger, evaluation, metric, list(dict.fromkeys(ids)))
    folds = sorted(values[ids[0]])
    table = np.array([[values[i][f] for f in folds] for i in ids])
    read = []
    for term, aliases in kept.items():
        per_fold = terms[term] @ table / (len(runs) / 2)
        std = float(per_fold.std(ddof=1)) if len(folds) > 1 else None
        se = std / float(np.sqrt(len(folds))) if std is not None else None
        t = float(per_fold.mean()) / se if se else None
        read.append(
            Effect(term, float(per_fold.mean()), std, se, t, len(folds), tuple(aliases))
        )
    return tuple(read)


@dataclasses.dataclass(frozen=True)
class Predictions:
    """A pipeline's scored test predictions under an evaluation, in fold order.

    Attributes
    ----------
    values : np.ndarray
        The predictions over the folds' test rows, fold after fold: shape ``(rows,)``,
        or ``(rows, k)`` for a pipeline that predicts ``k`` columns.
    ranges : tuple[Range, ...]
        The test row range of each fold, in fold order; ``values`` holds their rows in
        that order, so ``values[:hi - lo]`` is the first fold's.
    score : str
        The score id they were read from: the latest under the evaluation.
    ids : tuple[str, ...]
        The prediction ids, one per fold.
    """

    values: np.ndarray
    ranges: tuple[Range, ...]
    score: str
    ids: tuple[str, ...]


def predictions(ledger: Ledger, evaluation: str, pipeline: str) -> Predictions:
    """A pipeline's latest scored test predictions under an evaluation.

    The latest score's prediction ids are the folds' test predictions and nothing
    else, so a blend's out-of-fold ranges never enter. The counterpart of ``load`` for
    datasets.

    Parameters
    ----------
    ledger : Ledger
        The ledger holding the score.
    evaluation : str
        The evaluation id.
    pipeline : str
        The pipeline id.

    Returns
    -------
    Predictions
        The values stitched in fold order with each fold's test range.

    Raises
    ------
    Refused
        When no score of the pipeline is recorded under the evaluation.

    Examples
    --------
    >>> read = predictions(ledger, evaluation.id, pipeline.id)  # doctest: +SKIP
    >>> read.values.shape, read.ranges  # doctest: +SKIP
    ((400,), ((800, 1000), (1000, 1200)))
    """
    rows = ledger.sql(
        "SELECT score FROM score_latest WHERE evaluation = ? AND pipeline = ?",
        (evaluation, pipeline),
    )
    if not rows:
        raise Refused(
            f"no score of pipeline {pipeline} under evaluation {evaluation} in "
            f"{ledger.root}; pass the ids board lists"
        )
    score = rows[0]["score"]
    by_fold = ledger.event(Event.SCORE, score)["payload"]["predictions"]
    events = [
        ledger.event(Event.PREDICTIONS, by_fold[fold])
        for fold in sorted(by_fold, key=int)
    ]
    values = [
        formats.series_load(ledger.get_blob(event["payload"]["blob"]["sha"]))
        for event in events
    ]
    return Predictions(
        np.concatenate(values),
        tuple((int(lo), int(hi)) for lo, hi in (e["payload"]["range"] for e in events)),
        score,
        tuple(e["id"] for e in events),
    )


# Private Functions ====================================================================


def _warn_renamed(old: str, new: str):
    warnings.warn(
        f"{old} is now {new}; the old name goes in 0.5.0",
        DeprecationWarning,
        stacklevel=3,
    )


def _direction(ledger: Ledger, evaluation: str, metric: str) -> str | None:
    """The direction of a metric under an evaluation, as its newest score has it."""
    rows = ledger.sql(
        "SELECT direction FROM score_fold s JOIN score_latest l ON l.score = s.score "
        "WHERE l.evaluation = ? AND s.metric = ? ORDER BY l.seq DESC LIMIT 1",
        (evaluation, metric),
    )
    return rows[0]["direction"]


def _refuse_level(**levels: float):
    """Refuse a probability that is not strictly between 0 and 1."""
    for name, value in levels.items():
        if not 0 < value < 1:
            raise Refused(f"{name}={value} is not strictly between 0 and 1")


def _t_quantile(p: float, df: int) -> float:
    """The ``p`` quantile of Student's t on ``df`` degrees of freedom.

    With ``t = sqrt(df) * tan(angle)`` the density's integral from 0 is a constant
    times the integral of ``cos(angle) ** (df - 1)``, smooth over a bounded range, so
    Gauss-Legendre reads it and a bisection on the angle inverts it.
    """
    if p < 0.5:
        return -_t_quantile(1 - p, df)
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2))
    scale /= math.sqrt(math.pi)

    def above_half(angle: float) -> float:
        at = angle / 2 * (_NODES + 1)
        return scale * angle / 2 * float(_WEIGHTS @ np.cos(at) ** (df - 1))

    lo, hi = 0.0, math.pi / 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if above_half(mid) < p - 0.5:
            lo = mid
        else:
            hi = mid
    return math.sqrt(df) * math.tan((lo + hi) / 2)


def _series(ledger: Ledger, score: str, column: str) -> tuple[np.ndarray, list[int]]:
    arrays, fold_rows = _stored(ledger, score)
    if column not in arrays:
        raise Refused(f"score {score} stores series {list(arrays)}, not {column}")
    return arrays[column], fold_rows


def _table(ledger: Ledger, score: str) -> tuple[np.ndarray, list[int]]:
    """A score's whole series as its scorer returned it: ``(rows,)`` when it has one
    column, else ``(rows, c)`` in the stored column order.
    """
    arrays, fold_rows = _stored(ledger, score)
    columns = list(arrays.values())
    table = columns[0] if len(columns) == 1 else np.column_stack(columns)
    return table, fold_rows


def _stored(ledger: Ledger, score: str) -> tuple[dict[str, np.ndarray], list[int]]:
    event = ledger.latest(Event.SCORE, score)
    if event is None:
        raise Refused(f"score {score} is not in {ledger.root}; pass a score id")
    stored = event["payload"]["series"]
    return formats.arrays_load(ledger.get_blob(stored["sha"])), stored["fold_rows"]


def _refuse_unpaired(ledger: Ledger, score_a: str, score_b: str, n_a: int, n_b: int):
    """Refuse two scores whose series do not pair row by row."""
    if _dataset(ledger, score_a) != _dataset(ledger, score_b):
        raise Refused("the two scores are on different datasets; pair rows of one")
    same = _tests(ledger, score_a) == _tests(ledger, score_b)
    if not same and _covered(ledger, score_a) != _covered(ledger, score_b):
        raise Refused(
            "the two scores cover different rows; pair scores of one evaluation, or "
            "of two whose folds' test ranges concatenate to the same rows"
        )
    if n_a != n_b:
        raise Refused(
            f"the two scores store series of {n_a} and {n_b} rows over the "
            "same rows; a series pairs row by row"
        )


def _draw(random: np.random.Generator, lo: int, hi: int, chunk_rows: int) -> np.ndarray:
    """Rows ``lo`` to ``hi`` resampled with replacement, row by row or in contiguous
    chunks of ``chunk_rows``, the last of which may be short.
    """
    if chunk_rows == 1:
        return random.integers(lo, hi, hi - lo)
    starts = np.arange(lo, hi, chunk_rows)
    picked = starts[random.integers(0, len(starts), len(starts))]
    return np.concatenate([np.arange(s, min(s + chunk_rows, hi)) for s in picked])


def _fold_values(
    ledger: Ledger, evaluation: str, metric: str, pipelines: Sequence[str]
) -> dict[str, dict[int, float]]:
    """Per pipeline id, its latest score's metric per fold under the evaluation.

    Refused when a pipeline has no such score or the folds differ.
    """
    marks = ", ".join("?" * len(pipelines))
    rows = ledger.sql(
        "SELECT l.pipeline, s.fold, s.value FROM score_latest l "
        "JOIN score_fold s ON s.score = l.score "
        f"WHERE l.evaluation = ? AND s.metric = ? AND l.pipeline IN ({marks})",
        (evaluation, metric, *pipelines),
    )
    values: dict[str, dict[int, float]] = {p: {} for p in pipelines}
    for row in rows:
        if row["value"] is not None:
            values[row["pipeline"]][row["fold"]] = row["value"]
    missing = [p for p in pipelines if not values[p]]
    if missing:
        raise Refused(
            f"no latest score of {metric} under evaluation {evaluation} for "
            f"pipelines {missing}; pass pipeline ids the evaluation scored"
        )
    folds = {p: set(v) for p, v in values.items()}
    if len({frozenset(f) for f in folds.values()}) > 1:
        raise Refused(
            f"the pipelines' scores of {metric} do not share one set of folds: "
            + ", ".join(f"{p[:8]} has {sorted(f)}" for p, f in folds.items())
        )
    return values


def _evaluation(ledger: Ledger, score: str) -> dict[str, Any]:
    """The payload of the evaluation a score was recorded under."""
    recorded = ledger.event(Event.SCORE, score)
    return ledger.event(Event.EVALUATION, recorded["stream"])["payload"]


def _dataset(ledger: Ledger, score: str) -> str:
    """The dataset id of a score's evaluation."""
    return _evaluation(ledger, score)["dataset"]


def _tests(ledger: Ledger, score: str) -> list[list[int]]:
    """The test ranges of a score's evaluation, in fold order."""
    return [f["test"] for f in _evaluation(ledger, score)["folds"]]


def _covered(ledger: Ledger, score: str) -> list[list[int]]:
    """The rows a score's folds test, as merged ranges.

    Refused when the folds are not in row order, since the series then does not
    read as one row sequence.
    """
    merged: list[list[int]] = []
    for lo, hi in _tests(ledger, score):
        if merged and lo < merged[-1][1]:
            raise Refused(
                f"score {score}: its evaluation's folds are not in row order; pair "
                "scores of one evaluation"
            )
        if merged and lo == merged[-1][1]:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return merged
