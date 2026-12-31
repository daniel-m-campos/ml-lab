"""What follows a read: the nominated treatment as fitted, its test on later
windows or held-back rows, the rule read on the same recipe, and shared
factors compared with an earlier stage.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ml_lab import analytics, reads
from ml_lab.designs import Column, fraction
from ml_lab.experiment import Evaluation, Pipeline
from ml_lab.ledger import Event, Ledger, Refused, note
from ml_lab.reads import Effect, Rule
from ml_lab.splits import Holdout
from ml_lab.stages.declared import Stage, scoring_id
from ml_lab.stages.reading import (
    StageRead,
    _by_window,
    _effect_in,
    _effect_out,
    _in,
    _out,
    _seed_mean,
    _table,
    _weighted,
    recorded,
)
from ml_lab.stages.registered import (
    _on,
    _registered,
    _resolved,
    _scored,
    _scores,
    _windows,
)


@dataclasses.dataclass(frozen=True, eq=False)
class Fitted:
    """The nominated treatment as fitted, against the reference.

    Attributes
    ----------
    gain : Effect
        Its response less the reference's in each window, signed so that positive
        is better, with the day-weighted mean and its standard error.
    predicted : float
        What the effects added up to: ``Read.predicted``.
    """

    gain: Effect
    predicted: float


@dataclasses.dataclass(frozen=True, eq=False)
class Forward:
    """A nomination on the windows that came after its read: its only test.

    Attributes
    ----------
    evaluation : str
        The evaluation on the longer dataset the windows were scored under.
    labels : tuple[str, ...]
        The windows the read did not have.
    days : tuple[int, ...]
        Their scored days.
    gain : Effect
        The nominated treatment less the reference in each of those windows,
        signed so that positive is better; its standard error is not a number with
        one window.
    before : float
        The same gain over the windows the read used, where the treatment was
        chosen.
    """

    evaluation: str
    labels: tuple[str, ...]
    days: tuple[int, ...]
    gain: Effect
    before: float


@dataclasses.dataclass(frozen=True)
class HeldBack:
    """A nomination on the rows the dataset held back from every choice: its test
    when the rows have no clock.

    Attributes
    ----------
    evaluation : str
        The val evaluation the rows were scored under.
    rows : int
        The scoring units paired.
    seeds : int
        The seeds of the nominated treatment paired with seeds of the reference.
    gain : float
        The nominated treatment's deciding metric less the reference's on those
        rows, the mean over the seed pairs, signed so that positive is better.
    se : float
        Its standard error by a paired bootstrap over the rows, given the fits.
    low, high : float
        The interval by that bootstrap, at ``1 - alpha``.
    before : float
        The gain on the folds the read used, where the treatment was chosen.
    checks : int
        How many nominations the dataset's held-back rows have checked, this one
        included.
    alpha : float
        ``0.05 / checks``: the checks of one range share one error rate, so a
        later check is read at a stricter level than the first.
    """

    evaluation: str
    rows: int
    seeds: int
    gain: float
    se: float
    low: float
    high: float
    before: float
    checks: int = 1
    alpha: float = 0.05


@dataclasses.dataclass(frozen=True)
class SameRecipe:
    """The reference's seeds split in two and read as if the halves were two
    treatments, so that anything the read finds is false.

    Attributes
    ----------
    seeds : int
        The reference's seeds the splits were made from.
    splits : int
        The splits read.
    nominated : float
        The share of them the stage's rule nominated.
    expected : float
        The share the rule nominates on one factor with nothing true, by
        simulation: what ``nominated`` should be near. The splits share seeds, so
        ``nominated`` is a rough figure.
    """

    seeds: int
    splits: int
    nominated: float
    expected: float


@dataclasses.dataclass(frozen=True)
class Carried:
    """One factor's effect in two stages, to see whether it carried over a move of
    the reference.

    Attributes
    ----------
    factor : str
        The factor's name.
    level : str
        The level compared: ``"slope"`` for a numeric factor, an option's level
        for a categorical one.
    unit : str
        What the effects are per: a unit of the numeric field, or the option.
    earlier, later : float
        The effect in each stage, over the windows both read.
    difference : float
        ``later - earlier``.
    se : float
        The standard error of the difference from its scatter across those
        windows.
    t : float
        ``difference / se``.
    windows : int
        The windows both stages read.
    """

    factor: str
    level: str
    unit: str
    earlier: float
    later: float
    difference: float
    se: float
    t: float
    windows: int


SPLITS = 200
"""The most ways the reference's seeds are split in two by ``same_recipe``."""


HELD_BACK = "held-back"


TAIL_DRAWS = 25
"""The resamples a held-back check keeps in each tail of its interval, at least."""


# Public Functions ===================================================================


def fitted(ledger: Ledger, stage: Stage) -> Fitted | None:
    """The nominated treatment's own result against the reference's, window by
    window, once both are scored; None before the read, before the fit, and when
    no factor moved.

    The effects add up to a gain that reads high, since the moves were chosen for
    their effects. The treatment as fitted is the number to report.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    result = recorded(ledger, stage)
    if result is None or not any(result.read.chosen.values()):
        return None
    gap = _gain(ledger, stage, result, _on(ledger, result.evaluation), result.labels)
    if gap is None:
        return None
    return Fitted(_weighted("treatment", gap, result.days), result.read.predicted)


def forward(ledger: Ledger, stage: Stage) -> Forward | None:
    """The nominated treatment on the windows that came after its read.

    Rows appended to the dataset add windows no read has seen. Once the reference
    and the nominated treatment are scored on the longer dataset, which fits only
    the new windows, their difference there is the forward test of the nomination.
    The first call that finds new windows records them.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    stage : Stage
        A stage that was read; its evaluation resolves to the newest dataset.

    Returns
    -------
    Forward | None
        The gain on the new windows beside the gain on the read's; None before the
        read, when no factor moved, when the dataset has no later window, or while
        the two are not scored on it.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    _refuse_exploratory(stage, "a forward read")
    result = recorded(ledger, stage)
    if result is None or not any(result.read.chosen.values()):
        return None
    evaluation = _resolved(ledger, stage.evaluation)
    labels, days = _windows(ledger, evaluation)
    new = [i for i, label in enumerate(labels) if label not in result.labels]
    if evaluation.id == result.evaluation or not new:
        return None
    gap = _gain(ledger, stage, result, evaluation.dataset_id, labels)
    if gap is None:
        return None
    old = [i for i in range(len(labels)) if i not in new]
    weights = np.asarray(days, dtype=np.float64)
    before = float(weights[old] @ gap[old] / weights[old].sum()) if old else np.nan
    found = Forward(
        evaluation.id,
        tuple(labels[i] for i in new),
        tuple(int(days[i]) for i in new),
        _weighted("treatment", gap[new], [days[i] for i in new]),
        before,
    )
    event = _registered(ledger, stage)
    seen = [
        e
        for e in ledger.events(type=Event.READ, stream=event["stream"])
        if e["payload"]["kind"] == "forward"
        and e["payload"]["stage"] == event["id"]
        and e["payload"]["evaluation"] == evaluation.id
    ]
    if not seen:
        ledger.append(
            Event.READ,
            event["stream"],
            stage.name,
            {
                "kind": "forward",
                "stage": event["id"],
                "name": stage.name,
                "evaluation": evaluation.id,
                "deciding": stage.deciding,
                "labels": list(found.labels),
                "days": list(found.days),
                "gain": _effect_out(found.gain),
                "before": _out(found.before),
                "outcome": result.read.outcome,
            },
        )
    return found


def forwarded(ledger: Ledger, stage: Stage) -> Forward | None:
    """The newest forward read a stage has on record, or None when it has none.

    It reads no score and writes nothing, so a report can print it; ``forward``
    is the call that looks at new windows and records what it finds.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    event = _registered(ledger, stage)
    seen = [
        e["payload"]
        for e in ledger.events(type=Event.READ, stream=event["stream"])
        if e["payload"]["kind"] == "forward" and e["payload"]["stage"] == event["id"]
    ]
    if not seen:
        return None
    held = seen[-1]
    return Forward(
        held["evaluation"],
        tuple(held["labels"]),
        tuple(held["days"]),
        _effect_in(held["gain"]),
        _in(held["before"]),
    )


def check_evaluation(ledger: Ledger, stage: Stage) -> Evaluation | None:
    """The evaluation that checks a stage's nomination on the rows its dataset
    holds back, or None when the dataset holds none back.

    A study chooses at ingest: ``record(val_from=...)`` keeps a range no fold of
    the stage's evaluation may read, and this evaluation trains before it and
    scores it once per pipeline.
    """
    evaluation = _resolved(ledger, stage.evaluation)
    held = ledger.event(Event.DATASET, evaluation.dataset_id)["payload"]
    start = held.get("val_from")
    if start is None:
        return None
    end = held["rows"] if held.get("test_from") is None else held["test_from"]
    return dataclasses.replace(
        evaluation,
        split=Holdout(train_size=int(start), test_size=int(end) - int(start)),
        val=True,
        test=False,
        name="held back",
    )


def plan_check(
    ledger: Ledger, stage: Stage
) -> list[tuple[Evaluation, list[Pipeline]]] | None:
    """Name the pipelines the held-back rows will score, before they do.

    The first call records a note tagged ``plan`` about the reference's and the
    nominated treatment's pipelines, which is what lets a val evaluation score
    them. Each must have been declared by a run already.

    Returns
    -------
    list[tuple[Evaluation, list[Pipeline]]] | None
        Each check evaluation with the pipelines to run under it: one for the
        reference and the nominated treatment together, or one each when a
        scorer's factor moved; None when the stage is not read, nominated
        nothing, or its dataset holds no rows back.
    """
    _refuse_exploratory(stage, "a check on the held-back rows")
    result = recorded(ledger, stage)
    evaluation = check_evaluation(ledger, stage)
    if result is None or evaluation is None or not any(result.read.chosen.values()):
        return None
    base = list(stage.replicates[stage.layout.reference].values())
    moved = list(stage.nominated(result.read.chosen).values())
    wanted = [*base, *moved]
    planned = {
        row["about"]
        for row in ledger.sql("SELECT about FROM note_about WHERE tag = 'plan'")
    }
    fresh = list(dict.fromkeys(p.id for p in wanted if p.id not in planned))
    if fresh:
        note(
            ledger,
            f"stage {stage.name}: the nominated treatment against the reference on "
            f"the held-back rows, by {stage.deciding}; nominated at a bar of "
            f"{result.read.share:.0%} of its null",
            about=fresh,
            tag="plan",
        )
    ours = _check_under(stage, result, evaluation)
    if ours.id == evaluation.id:
        return [(evaluation, wanted)]
    return [(evaluation, base), (ours, moved)]


def held_back(ledger: Ledger, stage: Stage) -> HeldBack | None:
    """The nominated treatment against the reference on the held-back rows.

    Each seed of the nominated treatment is paired with a seed of the reference,
    and the deciding metric's difference is resampled over the rows by a paired
    bootstrap. The first call that finds both scored records the result; the val
    evaluation scores each pipeline once.

    Returns
    -------
    HeldBack | None
        The gain with its interval; None before the read, when no factor moved,
        when the dataset holds no rows back, or while the two are not scored there.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    _refuse_exploratory(stage, "a check on the held-back rows")
    kept = checked(ledger, stage)
    if kept is not None:
        return kept
    result = recorded(ledger, stage)
    evaluation = check_evaluation(ledger, stage)
    if result is None or evaluation is None or not any(result.read.chosen.values()):
        return None
    base = stage.replicates[stage.layout.reference]
    moved = stage.nominated(result.read.chosen)
    shared = [seed for seed in moved if seed in base]
    pairs = (
        [(moved[seed], base[seed]) for seed in shared]
        if shared
        else list(zip(moved.values(), base.values(), strict=False))
    )
    ours = _check_under(stage, result, evaluation)
    keys = [key for a, b in pairs for key in ((ours.id, a.id), (evaluation.id, b.id))]
    scored = _scored(ledger, keys)
    if any(key not in scored for key in keys):
        return None
    sign = -1.0 if evaluation.scorer.directions.get(stage.deciding) == "min" else 1.0
    checks = 1 + sum(
        e["payload"]["kind"] == HELD_BACK
        and e["payload"]["dataset"] == evaluation.dataset_id
        for e in ledger.events(type=Event.READ)
    )
    alpha = analytics.ALPHA / checks
    found = [
        analytics._paired_metric(
            ledger,
            scored[(ours.id, mine.id)]["id"],
            scored[(evaluation.id, theirs.id)]["id"],
            evaluation.scorer.metrics,
            stage.deciding,
            resamples=max(analytics.RESAMPLES, math.ceil(TAIL_DRAWS * 2 / alpha)),
            alpha=alpha,
        )
        for mine, theirs in pairs
    ]
    gain = sign * float(np.mean([f.delta for f in found]))
    edges = sorted(
        sign * float(np.mean([getattr(f, side) for f in found]))
        for side in ("low", "high")
    )
    own = fitted(ledger, stage)
    out = HeldBack(
        evaluation=evaluation.id,
        rows=found[0].n,
        seeds=len(pairs),
        gain=gain,
        se=float(np.mean([f.se for f in found])),
        low=edges[0],
        high=edges[1],
        before=float("nan") if own is None else own.gain.mean,
        checks=checks,
        alpha=alpha,
    )
    event = _registered(ledger, stage)
    ledger.append(
        Event.READ,
        event["stream"],
        stage.name,
        {
            "kind": HELD_BACK,
            "stage": event["id"],
            "dataset": evaluation.dataset_id,
            "name": stage.name,
            "deciding": stage.deciding,
            "outcome": result.read.outcome,
            **dataclasses.asdict(out),
            "before": _out(out.before),
        },
    )
    return out


def checked(ledger: Ledger, stage: Stage) -> HeldBack | None:
    """The held-back check a stage has on record, or None when it has none. It
    reads no score and writes nothing, so a report can print it.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    event = _registered(ledger, stage)
    seen = [
        e["payload"]
        for e in ledger.events(type=Event.READ, stream=event["stream"])
        if e["payload"]["kind"] == HELD_BACK and e["payload"]["stage"] == event["id"]
    ]
    if not seen:
        return None
    held = seen[-1]
    names = [f.name for f in dataclasses.fields(HeldBack)]
    return HeldBack(**{n: held[n] for n in names} | {"before": _in(held["before"])})


def same_recipe(ledger: Ledger, stage: Stage) -> SameRecipe | None:
    """How often the stage's rule nominates when nothing is true, measured on the
    stage's own data: an A/A check.

    The reference's seeds are split into two halves in up to ``SPLITS`` ways. The
    halves are the same recipe, so each split is read as a design of one factor
    whose effect is false by construction, with the real learner, the real blocks
    and whatever dependence they have. It reads only the reference's scores, which
    no choice depends on, and writes nothing.

    Returns
    -------
    SameRecipe | None
        The share of splits nominated beside the share the rule expects; None
        before the read or with fewer than four seeds of the reference.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    result = recorded(ledger, stage)
    seeds = list(stage.replicates[stage.layout.reference].values())
    if result is None or len(seeds) < 4:
        return None
    scored = _scores(ledger, result.evaluation, [p.id for p in seeds])
    if any(p.id not in scored for p in seeds):
        return None
    rule = Rule(**_registered(ledger, stage)["payload"]["rule"])
    table = _table(
        scored, [[p.id for p in seeds]], stage.deciding, result.labels, stage.name
    )[0]
    half = len(seeds) // 2
    every = [
        pair for pair in itertools.combinations(range(2 * half), half) if 0 in pair
    ]
    random = np.random.default_rng(rule.seed)
    if len(every) > SPLITS:
        every = [every[i] for i in random.choice(len(every), SPLITS, replace=False)]
    design = fraction([Column("same")])
    hits = 0
    for pair in every:
        rest = [k for k in range(2 * half) if k not in pair]
        values = np.vstack([table[list(pair)].mean(axis=0), table[rest].mean(axis=0)])
        hits += reads.read(design, values, result.days, rule).nominated
    expected = reads.power(design.columns, len(result.days), 1.0, (), rule)[0]
    return SameRecipe(len(seeds), len(every), hits / len(every), expected.nominates)


def carried(ledger: Ledger, earlier: Stage, later: Stage) -> tuple[Carried, ...]:
    """Each factor two read stages share, with its effect in both.

    When a recipe is established the reference moves to it and the next design is
    centred there. An effect measured around the old reference is expected to hold
    around the new one; this reads whether it did. A numeric factor is compared as
    a slope per unit of its field, since its levels moved with the reference. A
    categorical option is compared when its level is the same in both.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    earlier, later : Stage
        Two stages of one backbone, both read.

    Returns
    -------
    tuple[Carried, ...]
        One row per numeric factor and per shared option, over the windows both
        stages read; empty when they share no factor or fewer than two windows.

    Raises
    ------
    Refused
        When a stage is not registered or not read.
    """
    events = [_registered(ledger, earlier), _registered(ledger, later)]
    found = [recorded(ledger, earlier), recorded(ledger, later)]
    if found[0] is None or found[1] is None:
        raise Refused(
            f"carried compares two stages that were read; {earlier.name} or "
            f"{later.name} was not"
        )
    first, second = found[0], found[1]
    shared = [label for label in first.labels if label in second.labels]
    if len(shared) < 2:
        return ()
    at = [[r.labels.index(label) for label in shared] for r in (first, second)]
    days = [second.days[i] for i in at[1]]
    factors = [{f["name"]: f for f in e["payload"]["factors"]} for e in events]
    out = []
    for name in factors[0].keys() & factors[1].keys():
        for level, unit, scales, codes in _shared_levels(
            factors[0][name], factors[1][name]
        ):
            series = [
                _by_window(read.read, name, code)[rows] / scale
                for read, code, rows, scale in zip(
                    (first, second), codes, at, scales, strict=True
                )
            ]
            was = _weighted(name, series[0], days)
            now = _weighted(name, series[1], days)
            gap = _weighted(name, series[1] - series[0], days)
            out.append(
                Carried(
                    name,
                    level,
                    unit,
                    was.mean,
                    now.mean,
                    gap.mean,
                    gap.se,
                    gap.t,
                    len(shared),
                )
            )
    return tuple(sorted(out, key=lambda row: (row.factor, row.level)))


# Private Functions ==================================================================


def _refuse_exploratory(stage: Stage, what: str):
    if stage.exploratory:
        raise Refused(
            f"stage {stage.name} is exploratory and has no nomination for {what} "
            "to test. Carry what it suggests into a deciding stage, as a treatment "
            "beside the reference; that stage's check tests it"
        )


def _check_under(stage: Stage, result: StageRead, check: Evaluation) -> Evaluation:
    """The held-back evaluation the nominated treatment is scored under: the
    check's own, with the scorer's params of the nomination.
    """
    ours = stage.treatment(result.read.chosen).evaluation
    if scoring_id(ours) == scoring_id(stage.evaluation):
        return check
    return dataclasses.replace(
        check, scorer_params=ours.scorer_params, name=f"{check.name} of {ours.name}"
    )


def _gain(
    ledger: Ledger,
    stage: Stage,
    result: StageRead,
    dataset: str,
    labels: Sequence[str],
) -> np.ndarray | None:
    """The nominated treatment's deciding response less the reference's in each
    window of a dataset, each under its own evaluation, signed so that positive
    is better; None while either has a seed without a score there. After an uneven
    read the reference is the seeds of it that have one.
    """
    ours = dataclasses.replace(
        stage.treatment(result.read.chosen).evaluation, dataset_id=dataset
    )
    theirs = dataclasses.replace(stage.evaluation, dataset_id=dataset)
    chosen = [(ours.id, p.id) for p in stage.nominated(result.read.chosen).values()]
    reference = [
        (theirs.id, p.id) for p in stage.replicates[stage.layout.reference].values()
    ]
    scored = _scored(ledger, chosen + reference)
    if result.missing:
        reference = [p for p in reference if p in scored]
    if not reference or any(p not in scored for p in chosen + reference):
        return None
    table = _table(scored, [chosen, reference], stage.deciding, labels, stage.name)
    means = _seed_mean(table)
    directions = stage.evaluation.scorer.directions
    sign = -1 if directions.get(stage.deciding) == "min" else 1
    return sign * (means[0] - means[1])


def _shared_levels(
    first: dict[str, Any], second: dict[str, Any]
) -> list[tuple[str, str, tuple[float, float], tuple[int, int]]]:
    """What two registrations of one factor can be compared on: per comparison its
    level, its unit, each stage's divisor and each stage's level index.
    """
    if first["numeric"] and second["numeric"]:
        steps = [_step(first), _step(second)]
        if steps[0] is None or steps[1] is None or first["fields"] != second["fields"]:
            return []
        unit = f"per unit of {first['fields'][0]}"
        return [("slope", unit, (steps[0], steps[1]), (1, 1))]
    if first["numeric"] or second["numeric"]:
        return []
    out = []
    for code, level in second["levels"].items():
        same = [c for c, held in first["levels"].items() if held == level]
        if same and first["reference"] == second["reference"]:
            said = json.dumps(level, sort_keys=True, default=str)
            out.append((said, "the option", (1.0, 1.0), (int(same[0]), int(code))))
    return out


def _step(factor: dict[str, Any]) -> float | None:
    """The distance from a numeric factor's reference to its high level, when it
    moves one numeric field.
    """
    if len(factor["fields"]) != 1:
        return None
    field = factor["fields"][0]
    if "1" not in factor["levels"]:
        return None
    high, centre = factor["levels"]["1"].get(field), factor["reference"].get(field)
    numbers = all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in (high, centre)
    )
    return float(high - centre) if numbers and high != centre else None
