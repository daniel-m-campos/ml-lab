"""Sizing a split before it is recorded: how long train, val and test have to be.

Four reads of the reference pipeline alone, on the dates before a provisional test
range. A learning curve says how much history a fit needs, a staleness curve how long
a fit lasts, the noise of a paired difference how many dates a val range needs to show
a target effect, and the labelled dates how much of the metric's variance a few
unusual ones carry. Every fit goes through ``runs.run``, so the memo, the leak guards
and the ledger hold as for any evaluation. The reads are plain functions of series
with one row per date, so each is checked on arrays whose answer is known.

A read that found nothing is not a read that found zero. A window or an age is called
affordable only when its loss is not resolved from zero and its interval also excludes
a loss of ``tolerance``.

Examples
--------
>>> plan = Prestep(  # doctest: +SKIP
...     reference=ridge, seeds=(ridge_seed1, ridge_seed2), scorer=daily,
...     scorer_params=None, metric="pnl", statistic="ic", target_effect=0.02,
...     tolerance=0.01, first_block="2021-01-04", block=21, windows=(63, 126, 252))
>>> print(prestep(ledger, plan, "prices", code_root=root).markdown())  # doctest: +SKIP
"""

from __future__ import annotations

import dataclasses
import datetime
import itertools
import math
import pathlib
import statistics
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ml_lab import analytics, dates, runs
from ml_lab.dataset import Dataset, load, resolve
from ml_lab.experiment import Evaluation, Pipeline, Scorer, changes
from ml_lab.ledger import Event, Ledger, Refused
from ml_lab.splits import CalendarWalkForward

Metrics = Callable[[np.ndarray], Mapping[str, float]]

CONFIRMATION, DIRECTION = "confirmation", "direction check"


@dataclasses.dataclass(frozen=True)
class Prestep:
    """What the pre-step fits and what it is asked to decide.

    Lengths are counts of dates that have rows. No candidate is named here: the reads
    are of the reference, its seeds and, for the noise only, two saved pipelines.

    Attributes
    ----------
    reference : Pipeline
        The incumbent.
    scorer : Scorer
        Its series has one row per date.
    metric : str
        The decision metric, which sizes the val range.
    statistic : str
        A metric of low variance, which decides the learning and staleness curves.
    target_effect : float
        The smallest gain in ``metric`` the study wants to confirm.
    tolerance : float
        The largest loss in ``statistic`` the study would accept from a shorter
        history or an older fit.
    first_block : str
        The first scored date. The longest window and the oldest age fit before it.
    block : int
        Dates per scored block, and the step between ages.
    windows : tuple[int, ...]
        Train windows to compare with the full history.
    ages : int
        How many blocks old the oldest fit scored is.
    seeds : tuple[Pipeline, ...]
        The reference under other seeds: each differs from it in one field.
    saved : tuple[Pipeline, Pipeline] | None
        Two pipelines of an earlier study, for the noise between different models.
    embargo : int
        Distinct timestamps purged before each train cut.
    dependence : int
        Dates per resampled block: at least as long as neighbouring dates depend.
    labelled : Mapping[str, tuple[str, ...]]
        Names of unusual dates (scheduled events, known regimes) and their dates.
    """

    reference: Pipeline
    scorer: Scorer
    metric: str
    statistic: str
    target_effect: float
    tolerance: float
    first_block: str
    block: int
    windows: tuple[int, ...]
    ages: int = 6
    seeds: tuple[Pipeline, ...] = ()
    saved: tuple[Pipeline, Pipeline] | None = None
    scorer_params: Any = None
    embargo: int = 0
    dependence: int = 5
    labelled: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    lengths: tuple[int, ...] = (21, 42, 63, 126, 252)
    alpha: float = analytics.ALPHA
    power: float = analytics.POWER


@dataclasses.dataclass(frozen=True)
class Loss:
    """What a shorter window or an older fit costs, positive when it is worse."""

    dates: int
    delta: float
    low: float
    high: float
    metric_delta: float
    metric_low: float
    metric_high: float

    def affordable(self, tolerance: float) -> bool:
        """Not resolved from zero, and the interval excludes a loss of ``tolerance``."""
        return self.low <= 0 and self.high < tolerance

    def verdict(self, tolerance: float) -> str:
        if self.low > 0:
            return "costs"
        if self.high < 0:
            return "gains"
        return "affordable" if self.affordable(tolerance) else "not shown"


@dataclasses.dataclass(frozen=True)
class Noise:
    """The paired difference's standard error at one length, and what it can show."""

    dates: int
    se: float
    smallest_effect: float


@dataclasses.dataclass(frozen=True)
class Share:
    """The variance a label's dates carry, in the reference and in a difference."""

    label: str
    dates: int
    of_dates: float
    of_metric: float
    of_difference: float


@dataclasses.dataclass(frozen=True)
class Split:
    """The recommended lengths, in dates, with what the val read is worth."""

    train_floor: int | None
    rolling: int | None
    refit_every: int
    refit_is_tested_limit: bool
    val_needed: int
    val: int
    test: int
    train: int
    val_smallest_effect: float
    test_smallest_effect: float
    val_power: float
    kind: str


@dataclasses.dataclass(frozen=True)
class Sizing:
    """The four reads and the split they recommend; ``markdown`` prints them."""

    plan: Prestep
    dataset: str
    evaluations: tuple[str, ...]
    windows: tuple[Loss, ...]
    ages: tuple[Loss, ...]
    noise: tuple[Noise, ...]
    noise_from: str
    shares: tuple[Share, ...]
    labels_in: Mapping[str, Mapping[str, int]]
    split: Split

    def markdown(self) -> str:
        return _markdown(self)


@dataclasses.dataclass(frozen=True)
class Walk:
    """A walk-forward split sized from the pre-step's reads.

    Attributes
    ----------
    split : CalendarWalkForward
        The split: its first cut after ``history`` dates, a window every ``window``
        dates, the plan's embargo purged before each cut.
    history : int
        The dates before the first cut: the shortest history the learning curve
        calls affordable, or the longest window tried when none is.
    window : int
        The dates each window scores, and the dates between cuts: how long a fit
        lasts by the staleness curve, since a window's models are fitted once.
    windows : int
        The windows the split yields over every date the dataset holds.
    rolling : int | None
        The train window in dates when a shorter history beat the full one.
    """

    split: CalendarWalkForward
    history: int
    window: int
    windows: int
    rolling: int | None

    def markdown(self) -> str:
        """The split in a sentence, with a warning when the windows are few."""
        train = (
            f"the last {self.rolling} dates"
            if self.rolling
            else "every date before the cut"
        )
        lines = [
            f"Walk-forward: the first cut is at {self.split.first_cutoff}, after "
            f"{self.history} dates of history. Each window scores {self.window} "
            f"dates and its models train on {train}. That gives {self.windows} "
            "windows over every date."
        ]
        if self.windows < 8:
            lines.append(
                f"{self.windows} windows give {2**self.windows} sign patterns and a "
                "wide standard error. Read the power table before committing: a "
                "shorter window gives more of them, at the price of fits that are "
                "refitted more often than they age."
            )
        return "\n\n".join(lines)


# Public Functions =====================================================================


def walk_forward(ledger: Ledger, sizing: Sizing) -> Walk:
    """The walk-forward split the pre-step's reads support, over all the dates.

    A study read by ``ml_lab.batches`` scores every run on every window and holds
    no dates back, so its dataset is recorded without a test or val range. The
    pre-step's dataset has a provisional test range, which the count of windows
    includes.

    Parameters
    ----------
    ledger : Ledger
        The ledger the pre-step ran in.
    sizing : Sizing
        What ``prestep`` returned.

    Returns
    -------
    Walk
        The split and what it yields.

    Raises
    ------
    Refused
        When the dataset has too few dates for one window after the history.
    """
    rows = load(ledger, sizing.dataset)
    if rows.ts is None:
        raise Refused("a walk-forward split is sized in dates; the dataset has none")
    days = np.unique(rows.ts.astype("datetime64[D]"))
    held = sizing.split
    history = held.train_floor or max(w.dates for w in sizing.windows)
    history = max(history, held.rolling or 0)
    window = held.refit_every
    windows = (len(days) - history) // window
    if windows < 1:
        raise Refused(
            f"{len(days)} dates leave no window of {window} after {history} dates "
            "of history"
        )
    split = CalendarWalkForward(
        str(days[history]),
        unit="day",
        step=window,
        test_units=window,
        embargo_timestamps=sizing.plan.embargo,
        min_folds=min(windows, 3),
        train_units=held.rolling,
    )
    return Walk(split, history, window, windows, held.rolling)


def prestep(
    ledger: Ledger,
    plan: Prestep,
    dataset: str,
    *,
    code_root: pathlib.Path | None = None,
    log: Callable[[str], None] = lambda line: None,
) -> Sizing:
    """Run the four reads and recommend a split.

    The dataset is recorded with a provisional ``test_from`` and no ``val_from``. The
    leak guards then refuse any read of the provisional test range, so what is chosen
    here never saw it. The study's own dataset is recorded afterwards, with the
    recommended ranges.

    Parameters
    ----------
    ledger : Ledger
        Where the fits and scores are recorded.
    plan : Prestep
        The pipelines, the lengths to try and the effects that matter.
    dataset : str
        A source, id or id prefix, as ``lab run --dataset`` takes one.
    code_root : pathlib.Path, optional
        As for ``runs.run``.
    log : Callable[[str], None], optional
        Receives the run's progress lines.

    Returns
    -------
    Sizing
        The reads and the recommended split.

    Raises
    ------
    Refused
        When the dataset has no clock, no provisional test range or already a val
        range; when the first block leaves less history than the longest window and
        the oldest age need; when a seed differs from the reference in more than one
        field; when no pair is given for the noise read; when a pipeline fails; or
        when the scorer's series does not have one row per date.
    """
    dataset = resolve(ledger, dataset)
    rows = load(ledger, dataset)
    recorded = ledger.event(Event.DATASET, dataset)["payload"]
    days, held = _days(rows, recorded)
    first = _refuse_plan(plan, days)
    reads = evaluations(plan, dataset, days)
    pipelines = {name: [plan.reference] for name in reads}
    pipelines["full history"] += [*plan.seeds, *(plan.saved or ())]
    for name, evaluation in reads.items():
        listed = list({p.id: p for p in pipelines[name]}.values())
        report = runs.run(ledger, listed, evaluation, code_root=code_root, log=log)
        if report.failed:
            raise Refused(f"the pre-step's {name} read failed: {report.failed}")

    def series(name: str, pipeline: Pipeline) -> np.ndarray:
        return _by_date(ledger, reads[name], pipeline, rows)

    full = series("full history", plan.reference)
    windows = tuple(
        loss(series(f"window {w}", plan.reference), full, w, plan) for w in plan.windows
    )
    longest = max(plan.windows)
    fresh = series(f"window {longest}", plan.reference)
    ages = tuple(
        loss(
            series(f"age {k * plan.block}", plan.reference), fresh, k * plan.block, plan
        )
        for k in range(1, plan.ages + 1)
    )
    pairs = {"seeds": [(series("full history", s), full) for s in plan.seeds]}
    if plan.saved:
        a, b = (series("full history", p) for p in plan.saved)
        pairs["two saved pipelines"] = [(a, b)]
    curves = {
        source: noise(held_pairs, plan, plan.lengths)
        for source, held_pairs in pairs.items()
        if held_pairs
    }
    source = max(curves, key=lambda name: curves[name][-1].se)
    scored = days[first : first + len(full)]
    split = recommend(plan, windows, ages, pairs[source], len(days), len(held))
    return Sizing(
        plan,
        dataset,
        tuple(e.id for e in reads.values()),
        windows,
        ages,
        curves[source],
        source,
        shares(full, pairs[source], scored, plan),
        _labels_in(plan, np.concatenate([days, held]), split),
        split,
    )


def evaluations(plan: Prestep, dataset: str, days: np.ndarray) -> dict[str, Evaluation]:
    """The pre-step's evaluations by read, every one scoring the same dates.

    The learning curve varies the train window at the newest cut. The staleness curve
    moves the cut back by whole blocks and holds the window at the longest one, so age
    is not confounded with the train length. A fit ``k`` blocks old for one block is
    the fresh fit of the block ``k`` earlier, so the memo serves it: the staleness
    curve costs ``ages`` fits in all.
    """
    first = int(np.searchsorted(days, np.datetime64(plan.first_block)))
    whole = (len(days) - first) // plan.block * plan.block
    after = days[-1] + np.timedelta64(1, "D")
    end = np.append(days, after)[first + whole]

    def scored(age: int, window: int | None, name: str) -> Evaluation:
        split = CalendarWalkForward(
            first_cutoff=str(days[first - age * plan.block]),
            unit="day",
            step=plan.block,
            test_units=plan.block,
            horizon=age + 1,
            embargo_timestamps=plan.embargo,
            end=str(end),
            train_units=window,
        )
        return Evaluation(
            dataset, split, plan.scorer, plan.scorer_params, name=f"prestep {name}"
        )

    reads = {"full history": scored(0, None, "full history")}
    for window in plan.windows:
        reads[f"window {window}"] = scored(0, window, f"window {window}")
    for k in range(1, plan.ages + 1):
        name = f"age {k * plan.block}"
        reads[name] = scored(k, max(plan.windows), name)
    return reads


def loss(short: np.ndarray, base: np.ndarray, length: int, plan: Prestep) -> Loss:
    """What ``short`` loses against ``base``, on both metrics, with its interval."""

    def read(metric: str) -> tuple[float, float, float]:
        sign = 1.0 if plan.scorer.directions[metric] == "max" else -1.0
        n = len(base)
        delta = sign * _difference(base, short, plan.scorer.metrics, metric)
        se = _spread([(base, short)], plan, metric, n)
        reach = analytics._t_quantile(1 - plan.alpha / 2, _df(n, plan)) * se
        return delta, delta - reach, delta + reach

    return Loss(length, *read(plan.statistic), *read(plan.metric))


def noise(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    plan: Prestep,
    lengths: Sequence[int],
) -> tuple[Noise, ...]:
    """The paired difference's standard error at each length, from every scored date.

    Each resample draws blocks of ``dependence`` dates from the whole scored history,
    not from inside one window of the given length: a short window rarely holds its
    share of unusual dates, so its own spread understates the noise.
    """
    read = []
    for length in lengths:
        se = _spread(pairs, plan, plan.metric, length)
        read.append(Noise(length, se, _reach(length, plan) * se))
    return tuple(read)


def dates_needed(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]], plan: Prestep, effect: float
) -> int:
    """The fewest dates whose smallest detectable effect is ``effect`` or less.

    The standard error is resampled once, at the length of the scored history, and
    scaled by the square root of the length.
    """
    n = len(pairs[0][0])
    se = _spread(pairs, plan, plan.metric, n)

    def shows(length: int) -> bool:
        return _reach(length, plan) * se * math.sqrt(n / length) <= effect

    lo = hi = 2 * plan.dependence
    while not shows(hi):
        lo, hi = hi, 2 * hi
        if hi > 10**7:
            raise Refused(
                f"no val range under {hi} dates would show an effect of {effect} in "
                f"{plan.metric}; its paired standard error is {se:.3g} over {n} dates"
            )
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if shows(mid) else (mid, hi)
    return hi


def shares(
    level: np.ndarray,
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    days: np.ndarray,
    plan: Prestep,
) -> tuple[Share, ...]:
    """The share of the decision metric's variance each label's dates carry.

    A date's influence is how far the metric moves when the date is left out, and a
    label's share is its part of the summed squared influences. For a mean that is its
    part of the variance; for a ratio it is the same read to first order.
    """
    if not plan.labelled:
        return ()
    metrics, name = plan.scorer.metrics, plan.metric
    own = _influence(lambda keep: metrics(level[keep])[name], len(level))
    paired = np.mean(
        [
            _influence(
                lambda keep, a=a, b=b: _difference(a[keep], b[keep], metrics, name),
                len(level),
            )
            for a, b in pairs
        ],
        axis=0,
    )
    read = []
    for label, listed in plan.labelled.items():
        at = np.isin(days, np.array(listed, "datetime64[D]"))
        parts = [
            float(x[at].sum() / x.sum()) if x.sum() else 0.0 for x in (own, paired)
        ]
        read.append(Share(label, int(at.sum()), float(at.mean()), *parts))
    return tuple(read)


def recommend(
    plan: Prestep,
    windows: Sequence[Loss],
    ages: Sequence[Loss],
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    available: int,
    test: int,
) -> Split:
    """The split the reads support, in dates.

    The floor is the shortest window that is affordable and whose longer neighbours
    all are; without one it is the full history. When a window beats the full history
    outright, old rows mislead the fit and the best such window is named as a rolling
    train window. A fit is refit before the first age that is not affordable. The val
    range is the length the noise read asks for, rounded up to whole refit steps,
    since a walk-forward drops a part step. When the dates left over the floor cannot
    hold it, it is cut to what they can hold and named a direction check.
    """
    floor = None
    for window in sorted(windows, key=lambda w: -w.dates):
        if not window.affordable(plan.tolerance):
            break
        floor = window.dates
    better = [w for w in windows if w.high < 0]
    rolling = min(better, key=lambda w: w.delta).dates if better else None
    refit = plan.block * (len(ages) + 1)
    for age in ages:
        if not age.affordable(plan.tolerance):
            refit = age.dates
            break
    needed = dates_needed(pairs, plan, plan.target_effect)
    whole = math.ceil(needed / refit) * refit
    least = floor or max(w.dates for w in windows)
    room = max(available - least, 0) // refit * refit
    val = min(whole, room)
    n = len(pairs[0][0])
    se = _spread(pairs, plan, plan.metric, n) * math.sqrt(n)

    def shown(length: int) -> float:
        return _reach(length, plan) * se / math.sqrt(length) if length else math.inf

    normal = statistics.NormalDist()
    signal = plan.target_effect * math.sqrt(val) / se if val else 0.0
    power = normal.cdf(signal - normal.inv_cdf(1 - plan.alpha / 2)) if val else 0.0
    return Split(
        floor,
        rolling,
        refit,
        refit > max((a.dates for a in ages), default=0),
        needed,
        val,
        test,
        available - val,
        shown(val),
        shown(test),
        power,
        CONFIRMATION if val >= needed else DIRECTION,
    )


# Private Functions ====================================================================


def _days(rows: Dataset, recorded: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The dates before the provisional test range, and the dates it holds."""
    test = recorded["test_from"]
    if rows.ts is None:
        raise Refused("the pre-step sizes ranges in dates; the dataset has no clock")
    if test is None or recorded.get("val_from") is not None:
        raise Refused(
            "record the pre-step's dataset with a provisional test_from and no "
            "val_from: the first keeps the test range unread, and the second is what "
            "the pre-step sizes"
        )
    days = rows.ts.astype("datetime64[D]")
    return np.unique(days[rows.external_rows : test]), np.unique(days[test:])


def _refuse_plan(plan: Prestep, days: np.ndarray) -> int:
    """Refuse a plan the reads cannot answer; return the first scored date's index."""
    first = int(np.searchsorted(days, np.datetime64(dates.as_date(plan.first_block))))
    need = max(plan.windows) + plan.ages * plan.block
    if first < need:
        raise Refused(
            f"{first} dates come before first_block={plan.first_block}, and a window "
            f"of {max(plan.windows)} at an age of {plan.ages * plan.block} needs "
            f"{need}; a shorter history would be read as the longer window"
        )
    if not plan.seeds and plan.saved is None:
        raise Refused(
            "the noise read pairs two pipelines: give seeds of the reference, two "
            "saved pipelines, or both"
        )
    for seed in plan.seeds:
        moved = changes(plan.reference, seed)
        if len(moved) != 1:
            raise Refused(
                f"seed {seed.name or seed.id} differs from the reference in "
                f"{sorted(moved)}; a seed differs in one field, and the pre-step reads "
                "no candidate"
            )
    for metric in (plan.metric, plan.statistic):
        if metric not in plan.scorer.directions:
            raise Refused(f"the scorer gives {metric} no direction")
    return first


def _by_date(
    ledger: Ledger, evaluation: Evaluation, pipeline: Pipeline, rows: Dataset
) -> np.ndarray:
    """A pipeline's stored series under an evaluation, one row per scored date."""
    found = ledger.sql(
        "SELECT score FROM score_latest WHERE evaluation = ? AND pipeline = ?",
        (evaluation.id, pipeline.id),
    )
    table, fold_rows = analytics._table(ledger, found[0]["score"])
    folds = evaluation.split.folds(rows)
    counts = [len(rows.date_starts(*f.test)) - 1 for f in folds]
    if fold_rows != counts:
        raise Refused(
            f"the scorer's series has {sum(fold_rows)} rows over {sum(counts)} scored "
            "dates; the pre-step needs a scorer that returns one row per date"
        )
    return table


def _difference(a: np.ndarray, b: np.ndarray, metrics: Metrics, metric: str) -> float:
    return float(metrics(a)[metric]) - float(metrics(b)[metric])


def _spread(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    plan: Prestep,
    metric: str,
    length: int,
) -> float:
    """The root mean square over pairs of the resampled difference's deviation."""
    n = len(pairs[0][0])
    count = math.ceil(length / plan.dependence)
    if n < 2 * plan.dependence:
        raise Refused(f"{n} scored dates do not hold two blocks of {plan.dependence}")
    random = np.random.default_rng(analytics.SEED)
    starts = random.integers(
        0, n - plan.dependence + 1, (analytics.RESAMPLES, count, 1)
    )
    at = (starts + np.arange(plan.dependence)).reshape(analytics.RESAMPLES, -1)
    at = at[:, :length]
    metrics = plan.scorer.metrics
    variances = [
        np.var([_difference(a[i], b[i], metrics, metric) for i in at], ddof=1)
        for a, b in pairs
    ]
    se = math.sqrt(float(np.mean(variances)))
    if not se:
        raise Refused(
            f"the paired difference in {metric} never moves; the two pipelines predict "
            "the same, so check that the seed reaches the fit"
        )
    return se


def _df(length: int, plan: Prestep) -> int:
    return max(math.ceil(length / plan.dependence) - 1, 1)


def _reach(length: int, plan: Prestep) -> float:
    """The smallest detectable effect in standard errors at a length."""
    df = _df(length, plan)
    return analytics._t_quantile(1 - plan.alpha / 2, df) + analytics._t_quantile(
        plan.power, df
    )


def _influence(metric: Callable[[np.ndarray], float], n: int) -> np.ndarray:
    """The squared, centred change in a metric when each row is left out."""
    keep = ~np.eye(n, dtype=bool)
    left_out = np.array([metric(row) for row in keep])
    return (left_out - left_out.mean()) ** 2


def _labels_in(
    plan: Prestep, days: np.ndarray, split: Split
) -> dict[str, dict[str, int]]:
    """How many of each label's dates fall in each recommended range."""
    cuts = np.cumsum([0, split.train, split.val, split.test])
    ranges = dict(zip(("train", "val", "test"), itertools.pairwise(cuts), strict=True))
    return {
        label: {
            name: int(np.isin(days[lo:hi], np.array(listed, "datetime64[D]")).sum())
            for name, (lo, hi) in ranges.items()
        }
        for label, listed in plan.labelled.items()
    }


def _markdown(sizing: Sizing) -> str:
    plan = sizing.plan
    level = f"{1 - plan.alpha:.0%}"
    lines = [
        f"## Split sizing, {datetime.date.today()}",
        "",
        f"Dataset `{sizing.dataset}`, reference `{plan.reference.name}` "
        f"(`{plan.reference.id}`). Lengths are dates with rows. The provisional test "
        "range was not read.",
        "",
        f"**Learning curve** ({plan.statistic} decides; loss against full history, "
        f"{level} interval)",
        "",
        *_loss_table("train window", sizing.windows, plan),
        "",
        f"**Staleness** (loss against a fresh fit, both on {max(plan.windows)} dates)",
        "",
        *_loss_table("age at least", sizing.ages, plan),
        "",
        f"**Noise of a paired difference in {plan.metric}** (from "
        f"{sizing.noise_from}, {plan.alpha:.0%} two-sided, {plan.power:.0%} power)",
        "",
        "| dates | standard error | smallest effect it can show |",
        "|---|---|---|",
        *(
            f"| {n.dates} | {n.se:.3g} | {n.smallest_effect:.3g} |"
            for n in sizing.noise
        ),
    ]
    if sizing.shares:
        lines += [
            "",
            f"**Labelled dates** (share of the variance of {plan.metric})",
            "",
            "| label | of dates | of the reference | of a difference "
            "| in train | in val | in test |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in sizing.shares:
            held = sizing.labels_in[s.label]
            lines.append(
                f"| {s.label} | {s.of_dates:.1%} | {s.of_metric:.0%} "
                f"| {s.of_difference:.0%} | {held['train']} | {held['val']} "
                f"| {held['test']} |"
            )
    return "\n".join([*lines, "", *_recommended(sizing)]) + "\n"


def _loss_table(name: str, losses: Sequence[Loss], plan: Prestep) -> list[str]:
    return [
        f"| {name} | loss in {plan.statistic} | interval | read "
        f"| loss in {plan.metric} | interval |",
        "|---|---|---|---|---|---|",
        *(
            f"| {r.dates} | {r.delta:+.3g} | {r.low:+.3g} to {r.high:+.3g} "
            f"| {r.verdict(plan.tolerance)} | {r.metric_delta:+.3g} "
            f"| {r.metric_low:+.3g} to {r.metric_high:+.3g} |"
            for r in losses
        ),
    ]


def _recommended(sizing: Sizing) -> list[str]:
    plan, split = sizing.plan, sizing.split
    floor = (
        f"{split.train_floor} dates"
        if split.train_floor
        else "the full history: no shorter window was shown to be affordable"
    )
    rolling = (
        f" Full history loses to a shorter one here, so fit on a rolling window: "
        f"{split.rolling} dates did best of those tried."
        if split.rolling
        else ""
    )
    longest = " (the oldest age tried; it may last longer)"
    val = (
        f"- **Val:** {split.val} dates, a **{split.kind}**. A target effect of "
        f"{plan.target_effect:g} needs {split.val_needed}; {split.val} show "
        f"{split.val_smallest_effect:.3g}."
    )
    if split.kind == DIRECTION:
        val += (
            f" The dataset cannot afford the length. A true effect of "
            f"{plan.target_effect:g} would be resolved {split.val_power:.0%} of the "
            "time, so a pass here is not a confirmation."
        )
    if sizing.noise_from == "seeds":
        val += (
            " The noise is between seeds of one model. Two different models differ "
            "more, so read this length as a minimum."
        )
    return [
        "### Recommended split",
        "",
        f"- **Train:** {split.train} dates. Floor: {floor}.{rolling}",
        f"- **Refit in val and test:** every {split.refit_every} dates or sooner"
        f"{longest if split.refit_is_tested_limit else ''}.",
        val,
        f"- **Test:** {split.test} dates as provisionally held, which show "
        f"{split.test_smallest_effect:.3g}.",
    ]
