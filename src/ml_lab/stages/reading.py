"""The one read of a registered stage, and its scores and series described
after it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from ml_lab import analytics, reads
from ml_lab.declarations import nested
from ml_lab.designs import Design
from ml_lab.ledger import Event, Ledger, Refused
from ml_lab.reads import Components, Effect, Grid, Read, Rule
from ml_lab.stages.declared import Stage, scoring_id
from ml_lab.stages.registered import (
    _keys,
    _reads,
    _registered,
    _scored,
    _scores,
    absolute,
)


class Anchored:
    """How an anchor compares with the score it had when the stage was registered."""

    PENDING = "not refitted"
    REPRODUCED = "reproduced"
    DIFFERS = "differs"


@dataclasses.dataclass(frozen=True)
class Anchor:
    """One anchor's check.

    Attributes
    ----------
    pipeline : str
        The anchor's pipeline id.
    name : str
        Its name.
    state : str
        ``"not refitted"`` while the stage's run has not fitted it again,
        ``"reproduced"`` when it was and every prediction is byte for byte the
        earlier one, ``"differs"`` when one is not.
    detail : str
        For ``"differs"``, the folds that moved.
    """

    pipeline: str
    name: str
    state: str
    detail: str = ""


@dataclasses.dataclass(frozen=True, eq=False)
class StageRead:
    """A stage's one read, as recorded.

    Attributes
    ----------
    stage : str
        The registered stage's event id.
    name : str
        The stage's name.
    evaluation : str
        The evaluation id the treatments were scored under.
    deciding : str
        The metric that decided.
    labels : tuple[str, ...]
        The windows' fold labels.
    days : tuple[int, ...]
        The scored days of each window.
    read : Read
        The read of the deciding response.
    grid : Grid
        Every factor's effect on every response.
    fixed : tuple[str, ...]
        The responses declared fixed, shown and not counted.
    anchors : tuple[Anchor, ...]
        The anchors' checks.
    looks : int
        The stage reads these days have had, this one included.
    false_expected : float
        The nominations expected from those reads with nothing true: the sum of
        ``1 - bar`` over them.
    copies : tuple[str, ...]
        Treatments whose seeds predict identically: the seed reaches nothing
        random in them, so their replicates are one treatment counted several times.
    seed_sd : float | None
        The standard deviation between seeds of one treatment in one window,
        pooled; None without replicates.
    levels : dict[str, str]
        The nominated treatment's absolute level per factor.
    treatment : str
        The nominated treatment's pipeline id, before seeding.
    at : float | None
        When the read was recorded.
    components : Components | None
        Where the deciding response's noise is, in closed form; None when a
        treatment misses a seed in some window, and for a stage that crosses
        factors of the pipeline with factors of the scorer.
    missing : tuple[str, ...]
        The fits that had no score when the stage was read uneven, as treatment and
        seed; empty for a stage read whole.
    means : tuple[Effect, ...]
        For each factor with more than three levels, each level's response less
        the reference level's, averaged over the treatments run at each: what
        the fitted terms are checked against where an effect levels off.
    ahead : tuple[dict[str, Any], ...]
        The treatments fitted with a declared preparation that read rows outside
        a fit's train rows, each with the preparation's ``name``, its
        ``range_start`` and ``range_end``, ``reads_target`` and how many rows lay
        ``outside``: their scores are not out of sample for what it learned.
    exploratory : bool
        Whether the stage explores: its read suggests and nominates nothing.
    reads : int
        Which read of the stage this is; past 1 only for an exploratory stage,
        which is read once per registration.
    suggested : str
        The scorer setting of the treatment the read chose, as
        ``scoring_id`` names it, whichever dataset it is scored on.
    scorer_code : str | None
        The key of the scorer's code every score the read took was computed by:
        a hash over the modules its functions reach. A corrected scorer has
        another, and a read does not mix two.
    """

    stage: str
    name: str
    evaluation: str
    deciding: str
    labels: tuple[str, ...]
    days: tuple[int, ...]
    read: Read
    grid: Grid
    fixed: tuple[str, ...]
    anchors: tuple[Anchor, ...]
    looks: int
    false_expected: float
    copies: tuple[str, ...]
    seed_sd: float | None
    levels: dict[str, str]
    treatment: str
    at: float | None = None
    components: Components | None = None
    missing: tuple[str, ...] = ()
    scorer_code: str | None = None
    means: tuple[Effect, ...] = ()
    exploratory: bool = False
    reads: int = 1
    suggested: str = ""
    ahead: tuple[dict[str, Any], ...] = ()


EXPLORED = "explored: the rule would nominate"


EXPLORED_NOTHING = "explored: the rule would not nominate"


# Public Functions ===================================================================


def anchors(ledger: Ledger, stage: Stage) -> tuple[Anchor, ...]:
    """Check each anchor of a registered stage against the score it had then.

    Registering a stage retracts its anchors' fits, so the stage's run fits them
    again under new ids. An anchor reproduces when every fold's predictions are
    byte for byte the ones behind the score it had at registration.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    event = _registered(ledger, stage)
    evaluation = event["payload"]["evaluation"]
    listed = event["payload"]["anchors"]
    now = _scores(ledger, evaluation, [a["pipeline"] for a in listed])
    out = []
    for anchor in listed:
        latest = now.get(anchor["pipeline"])
        if latest is None or latest["id"] == anchor["score"]:
            state, detail = Anchored.PENDING, ""
        else:
            before = ledger.event(Event.SCORE, anchor["score"])["payload"]
            moved = _moved_folds(ledger, before, latest["payload"])
            state = Anchored.DIFFERS if moved else Anchored.REPRODUCED
            detail = ", ".join(moved)
        out.append(Anchor(anchor["pipeline"], anchor["name"], state, detail))
    return tuple(out)


def read(ledger: Ledger, stage: Stage, *, uneven: bool = False) -> StageRead:
    """Read a registered stage once, by its registered rule.

    Each treatment's response in each window is the mean over its seeds. The deciding
    response is read by ``ml_lab.reads.read``; every response is read into the
    grid. The read is recorded with the count of reads the backbone's days have
    had.

    A stage whose fits did not all come back is uneven. Read with ``uneven``, each
    treatment is the mean of the seeds it has, a treatment with none is left out,
    and every window is fitted by least squares on the rest. A score covers every
    window, so each window lacks the same fits and the standard errors stay
    exact; the read records what was missing.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    stage : Stage
        The stage, as registered.
    uneven : bool, optional
        Read the stage on the scores it has, when a fit cannot be had.

    Returns
    -------
    StageRead
        The read, as recorded.

    Raises
    ------
    Refused
        When the stage is not registered or was changed since, was read before
        (``recorded`` returns that read), a treatment has no score and ``uneven``
        is not set, the reference has none, the treatments that have one cannot
        separate the model's terms, the treatments' scores do not share the
        registered windows, or an anchor has not reproduced.
    """
    event = _registered(ledger, stage)
    payload = event["payload"]
    evaluation = payload["evaluation"]
    backbone = event["stream"]
    before = [
        e for e in _reads(ledger, backbone) if e["payload"]["stage"] == event["id"]
    ]
    if before:
        raise Refused(
            f"stage {stage.name} was read already: {before[0]['payload']['outcome']}"
            ". A stage is read once; ml_lab.stages.recorded returns that read"
        )
    checks = anchors(ledger, stage)
    failed = [a for a in checks if a.state != Anchored.REPRODUCED]
    if failed:
        said = "; ".join(f"{a.name or a.pipeline} {a.state} {a.detail}" for a in failed)
        raise Refused(
            f"stage {stage.name}: anchors do not reproduce ({said.strip()}). The "
            "stage's treatments count only once the earlier ones come back exactly: "
            "lab run the stage's pipelines to refit one not refitted, and for one that "
            "differs find what changed in the code, the data or the environment"
        )
    rows = _keys(payload)
    scored = _scored(ledger, [key for row in rows for key in row])
    missing = tuple(
        f"{treatment['name'] or key[1]} seed {seed}"
        for treatment, row in zip(payload["treatments"], rows, strict=True)
        for seed, key in zip(treatment["seeds"], row, strict=True)
        if key not in scored
    )
    if missing and not uneven:
        raise Refused(
            f"stage {stage.name}: {list(missing)} have no score under the stage's "
            "evaluation; lab run the stage first, or read the stage "
            "on the scores it has when a fit cannot be had: lab read --uneven"
        )
    codes = sorted({str(s["payload"].get("scorer_code")) for s in scored.values()})
    if len(codes) > 1:
        raise Refused(
            f"stage {stage.name}: its scores were computed by {len(codes)} versions "
            f"of the scorer's code ({', '.join(codes)}), so their figures do not "
            "compare. lab run the stage, which scores every treatment by the code "
            "as it is now"
        )
    layout = stage.layout
    held = None
    if missing:
        held = np.array([any(p in scored for p in row) for row in rows])
        if not held[layout.reference]:
            raise Refused(
                f"stage {stage.name}: the reference has no score under evaluation "
                f"{evaluation}, and nothing is read without it"
            )
    labels = tuple(w["label"] for w in payload["windows"])
    days = tuple(w["days"] for w in payload["windows"])
    metrics = _metrics(stage, scored, rows)
    tables = {m: _table(scored, rows, m, labels, stage.name) for m in metrics}
    directions = stage.evaluation.scorer.directions
    rule = Rule(**payload["rule"])
    result = reads.read(
        layout,
        _seed_mean(tables[stage.deciding]),
        days,
        rule,
        directions.get(stage.deciding, "max"),
        stage.terms,
        held,
    )
    if not payload["clock"]:
        result = dataclasses.replace(
            result, outcome=result.outcome.replace("all days", "all rows")
        )
    if payload["exploratory"]:
        result = dataclasses.replace(
            result, outcome=EXPLORED if result.nominated else EXPLORED_NOTHING
        )
    fixed = tuple(r.metric for r in stage.responses if r.fixed)
    means = {m: _seed_mean(t) for m, t in tables.items()}
    free = {m: t for m, t in means.items() if m not in fixed}
    described = reads.grid(layout, free, days, rule, directions, held=held)
    if fixed:
        kept = {m: t for m, t in means.items() if m in fixed}
        shown = reads.grid(layout, kept, days, rule, directions, held=held).effects
        described = dataclasses.replace(
            described, effects={m: (described.effects | shown)[m] for m in means}
        )
    earlier = _reads(ledger, backbone)
    bars = [e["payload"]["bar"] for e in earlier] + [rule.bar]
    chosen = stage.treatment(result.chosen)
    out = StageRead(
        stage=event["id"],
        name=stage.name,
        evaluation=evaluation,
        deciding=stage.deciding,
        labels=labels,
        days=days,
        read=result,
        grid=described,
        fixed=fixed,
        anchors=checks,
        looks=len(bars),
        false_expected=float(sum(1 - bar for bar in bars)),
        copies=_copies(
            ledger, scored, [t["name"] for t in payload["treatments"]], rows
        ),
        seed_sd=_seed_sd(tables[stage.deciding]),
        levels=chosen.said,
        treatment=chosen.pipeline.id,
        components=(
            None
            if missing or stage.crossed
            else _components(layout, tables[stage.deciding], stage.terms)
        ),
        missing=missing,
        scorer_code=next(
            (s["payload"].get("scorer_code") for s in scored.values()), None
        ),
        means=_level_means(
            layout,
            means[stage.deciding],
            days,
            directions.get(stage.deciding, "max"),
            held,
        ),
        ahead=_looks_ahead(
            ledger, stage, [t["name"] for t in payload["treatments"]], rows, scored
        ),
        exploratory=payload["exploratory"],
        reads=1 + sum(e["payload"]["name"] == stage.name for e in earlier),
        suggested=scoring_id(chosen.evaluation),
    )
    ledger.append(Event.READ, backbone, stage.name, _packed(out, rule))
    return recorded(ledger, stage) or out


def recorded(ledger: Ledger, stage: Stage) -> StageRead | None:
    """A registered stage's read as it was recorded, or None before the read. It
    reads no score, so printing a report again is not another look.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    event = _registered(ledger, stage)
    found = [
        e
        for e in _reads(ledger, event["stream"])
        if e["payload"]["stage"] == event["id"]
    ]
    return _unpacked(found[0]) if found else None


def run_scores(ledger: Ledger, stage: Stage) -> list[dict[int, dict[str, Any]]]:
    """Per row of a read stage's design, each seed's score event: what a
    description of the stage is built from. A seed without a score is left out.

    Raises
    ------
    Refused
        When the stage is not registered, or was not read: its scores are
        described after the one read, not looked at before it.
    """
    event = _registered(ledger, stage)
    if recorded(ledger, stage) is None:
        raise Refused(
            f"stage {stage.name} was not read; its treatments are described after the "
            "read, by the rule it registered"
        )
    treatments = event["payload"]["treatments"]
    rows = _keys(event["payload"])
    scored = _scored(ledger, [key for row in rows for key in row])
    return [
        {
            int(seed): scored[key]
            for seed, key in zip(treatment["seeds"], row, strict=True)
            if key in scored
        }
        for treatment, row in zip(treatments, rows, strict=True)
    ]


def series(
    ledger: Ledger, stage: Stage, columns: Sequence[str] | None = None
) -> pl.DataFrame:
    """A read stage's stored series: one row per treatment, seed, window and
    scoring unit.

    Every figure beside the deciding response is a function of the units: the
    worst one, the largest fall of a running sum, a ratio of two sums. This
    reads the series blobs the scores already hold and writes nothing, so a
    figure added after the run needs no new score.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    stage : Stage
        A stage that was read.
    columns : Sequence[str], optional
        The series columns to return; every column the scorer stored when not
        given.

    Returns
    -------
    pl.DataFrame
        The columns ``treatment`` (the design's row), ``treatment_name``,
        ``seed``, ``window`` and ``unit``: the unit's key when the scorer names
        one (``Scorer.unit``), else its position in its window. Then per factor
        ``<factor>``, the level index, and ``<factor> value``, the level in
        absolute units; then ``scorer_code``, the key of the scorer's code the
        score was computed by, and the series columns. A treatment or seed
        without a score has no rows.

    Raises
    ------
    Refused
        When the stage is not registered or not read (its series are described
        after the read, as its scores are), or a column is not one the scorer
        stored.
    """
    scores = run_scores(ledger, stage)
    registered = _registered(ledger, stage)["payload"]
    levels = absolute(registered)
    frames = []
    for treatment, values, seeds in zip(
        registered["treatments"], levels, scores, strict=True
    ):
        for seed, score in seeds.items():
            arrays, fold_rows = analytics.stored(ledger, score["id"])
            key = score["payload"]["series"].get("unit")
            wanted = [c for c in (columns or arrays) if c != key]
            unknown = [c for c in wanted if c not in arrays]
            if unknown:
                raise Refused(
                    f"stage {stage.name}: {unknown} are not among the series' "
                    f"columns {list(arrays)}"
                )
            labels = [fold["label"] for fold in score["payload"]["folds"]]
            place = np.concatenate([np.arange(n) for n in fold_rows])
            frames.append(
                pl.DataFrame(
                    {
                        "window": np.repeat(labels, fold_rows),
                        "unit": arrays[key] if key else place,
                        **{c: arrays[c] for c in wanted},
                    }
                ).select(
                    pl.lit(treatment["row"]).alias("treatment"),
                    pl.lit(treatment["name"]).alias("treatment_name"),
                    pl.lit(seed).alias("seed"),
                    "window",
                    "unit",
                    *(
                        column
                        for name, level in treatment["levels"].items()
                        for column in (
                            pl.lit(int(level)).alias(name),
                            pl.lit(values[name]).alias(f"{name} value"),
                        )
                    ),
                    pl.lit(score["payload"].get("scorer_code")).alias("scorer_code"),
                    *wanted,
                )
            )
    return pl.concat(frames) if frames else pl.DataFrame()


# Private Functions ==================================================================


def _moved_folds(
    ledger: Ledger, before: dict[str, Any], after: dict[str, Any]
) -> list[str]:
    """The labels of the folds both scores of one pipeline hold whose prediction
    bytes differ.
    """
    was = {f["label"]: before["predictions"][str(f["fold"])] for f in before["folds"]}
    moved = []
    for fold in after["folds"]:
        earlier = was.get(fold["label"])
        now = after["predictions"][str(fold["fold"])]
        if earlier is not None and _blob(ledger, earlier) != _blob(ledger, now):
            moved.append(fold["label"])
    return moved


def _blob(ledger: Ledger, prediction: str) -> str:
    return ledger.event(Event.PREDICTIONS, prediction)["payload"]["blob"]["sha"]


def _metrics(
    stage: Stage, scored: Mapping[Any, dict[str, Any]], rows: Sequence[Sequence[Any]]
) -> list[str]:
    """The responses to read, the deciding one first."""
    first = next(p for row in rows for p in row if p in scored)
    held = list(scored[first]["payload"]["folds"][0]["metrics"])
    named = [r.metric for r in stage.responses] or held
    unknown = [m for m in (stage.deciding, *named) if m not in held]
    if unknown:
        raise Refused(
            f"stage {stage.name}: responses {unknown} are not among the scorer's "
            f"metrics {held}"
        )
    return list(dict.fromkeys((stage.deciding, *named)))


def _table(
    scored: Mapping[Any, dict[str, Any]],
    rows: Sequence[Sequence[Any]],
    metric: str,
    labels: Sequence[str],
    name: str,
) -> np.ndarray:
    """A metric per treatment, seed and window: ``(treatments, seeds, windows)``, NaN
    where a treatment has fewer seeds than the most or a seed has no score.
    """
    width = max(len(row) for row in rows)
    out = np.full((len(rows), width, len(labels)), np.nan)
    for i, row in enumerate(rows):
        for j, pipeline in enumerate(row):
            if pipeline not in scored:
                continue
            folds = scored[pipeline]["payload"]["folds"]
            if [f["label"] for f in folds] != list(labels):
                raise Refused(
                    f"stage {name}: a treatment's score has windows "
                    f"{[f['label'] for f in folds]}, the stage registered "
                    f"{list(labels)}"
                )
            out[i, j] = [f["metrics"][metric] for f in folds]
    return out


def _weighted(
    name: str, values: np.ndarray, days: Sequence[float] | np.ndarray
) -> Effect:
    """A per-window series as an effect: its day-weighted mean and the standard
    error from its scatter across windows, not a number with one window.
    """
    weights = np.asarray(days, dtype=np.float64)
    share = weights / weights.sum()
    mean = float(share @ values)
    n = len(values)
    if n < 2:
        return Effect(name, 0, mean, float("nan"), float("nan"), values)
    se = float(np.sqrt((share**2 @ (values - mean) ** 2) * n / (n - 1)))
    t = mean / se if se > 0 else float(np.sign(mean) * np.inf) if mean else 0.0
    return Effect(name, 0, mean, se, t, values)


def _by_window(read: Read, factor: str, level: int) -> np.ndarray:
    return next(
        e.by_window for e in read.effects if e.factor == factor and e.level == level
    )


def _components(design: Design, table: np.ndarray, terms: str) -> Components | None:
    """The deciding response's variance components, or None for a table they
    cannot be read from.
    """
    try:
        return reads.components(design, table, terms)
    except Refused:
        return None


def _looks_ahead(
    ledger: Ledger,
    stage: Stage,
    names: Sequence[str],
    rows: Sequence[Sequence[Any]],
    scored: Mapping[Any, dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Per treatment whose fits were given a declared preparation that read rows
    outside their train rows: the treatment, the preparation and its rows.
    """
    if not any(p.prepared for held in stage.pipelines for p in nested(held)):
        return ()
    out: list[dict[str, Any]] = []
    for name, row in zip(names, rows, strict=True):
        ids = [scored[key]["id"] for key in row if key in scored]
        found = ledger.sql(
            "SELECT p.name, p.range_start, p.range_end, p.reads_target, "
            "MAX(p.outside) AS outside FROM score_fit s "
            "JOIN fit_prepared p ON p.fit = s.fit "
            f"WHERE s.score IN ({', '.join('?' * len(ids))}) AND p.outside > 0 "
            "GROUP BY p.name, p.range_start, p.range_end, p.reads_target "
            "ORDER BY p.name",
            tuple(ids),
        )
        out += [{"treatment": name, **held} for held in found]
    return tuple(out)


def _level_means(
    design: Design,
    values: np.ndarray,
    days: Sequence[float],
    direction: str,
    held: np.ndarray | None,
) -> tuple[Effect, ...]:
    """Per factor with more than three levels, each level's response less the
    reference level's in each window, averaged over the treatments that have a
    response at each, signed so that positive is better.
    """
    kept = np.ones(len(values), dtype=bool) if held is None else held
    signed = values if direction == "max" else -values
    out = []
    for j, column in enumerate(design.columns):
        levels = design.levels[:, j]
        found = sorted(set(levels[kept].tolist()))
        if len(found) <= 3 or 0 not in found:
            continue
        base = signed[kept & (levels == 0)].mean(axis=0)
        for level in found:
            if level:
                gap = signed[kept & (levels == level)].mean(axis=0) - base
                out.append(
                    dataclasses.replace(_weighted(column.name, gap, days), level=level)
                )
    return tuple(out)


def _seed_mean(table: np.ndarray) -> np.ndarray:
    """A treatment's response per window as the mean over the seeds it has; NaN for
    a treatment with none.
    """
    counts = (~np.isnan(table)).sum(axis=1)
    return np.where(
        counts > 0, np.nansum(table, axis=1) / np.maximum(counts, 1), np.nan
    )


def _seed_sd(table: np.ndarray) -> float | None:
    """The pooled standard deviation between seeds of one treatment in one window."""
    counts = (~np.isnan(table)).sum(axis=1)
    if (counts < 2).all():
        return None
    mean = np.nansum(table, axis=1) / np.maximum(counts, 1)
    squares = np.nansum((table - mean[:, None, :]) ** 2, axis=1)
    variance = squares[counts >= 2] / (counts[counts >= 2] - 1)
    return float(np.sqrt(variance.mean()))


def _copies(
    ledger: Ledger,
    scored: dict[Any, dict[str, Any]],
    names: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> tuple[str, ...]:
    """The treatments whose seeds all predict the same bytes in every fold."""
    out = []
    for name, row in zip(names, rows, strict=True):
        pipelines = [key for key in row if key in scored]
        if len(pipelines) < 2:
            continue
        blobs = {
            tuple(
                _blob(ledger, prediction)
                for _, prediction in sorted(scored[p]["payload"]["predictions"].items())
            )
            for p in pipelines
        }
        if len(blobs) == 1:
            out.append(name or pipelines[0][1])
    return tuple(out)


def _packed(result: StageRead, rule: Rule) -> dict[str, Any]:
    """A read as the JSON its event holds; an infinite value is stored as text,
    since the log stores a non-finite float as null.
    """
    held = result.read
    return {
        "kind": "stage",
        "bar": rule.bar,
        "outcome": held.outcome,
        "stage": result.stage,
        "name": result.name,
        "evaluation": result.evaluation,
        "deciding": result.deciding,
        "labels": list(result.labels),
        "days": list(result.days),
        "read": {
            "effects": [_effect_out(e) for e in held.effects],
            "chosen": held.chosen,
            "statistic": _out(held.statistic),
            "share": held.share,
            "patterns": held.patterns,
            "nominated": held.nominated,
            "predicted": held.predicted,
            "row": held.row,
            "persistence": held.persistence,
            "curvature": _effect_out(held.curvature) if held.curvature else None,
            "spread": held.spread,
            "terms": held.terms,
            "interactions": [_effect_out(e) for e in held.interactions],
            "joined": list(held.joined),
            "aliased": list(held.aliased),
        },
        "grid": {
            "effects": {
                name: [_effect_out(e) for e in effects]
                for name, effects in result.grid.effects.items()
            },
            "level": result.grid.level,
            "clear": result.grid.clear,
            "cells": result.grid.cells,
            "by_chance": result.grid.by_chance,
            "share": result.grid.share,
        },
        "fixed": list(result.fixed),
        "anchors": [dataclasses.asdict(a) for a in result.anchors],
        "looks": result.looks,
        "false_expected": result.false_expected,
        "copies": list(result.copies),
        "missing": list(result.missing),
        "seed_sd": result.seed_sd,
        "levels": result.levels,
        "treatment": result.treatment,
        "scorer_code": result.scorer_code,
        "means": [_effect_out(e) for e in result.means],
        "ahead": list(result.ahead),
        "exploratory": result.exploratory,
        "reads": result.reads,
        "suggested": result.suggested,
        "components": (
            dataclasses.asdict(result.components) if result.components else None
        ),
    }


def _unpacked(event: dict[str, Any]) -> StageRead:
    """A read rebuilt from its event."""
    body = event["payload"]
    held = body["read"]
    result = Read(
        effects=tuple(_effect_in(e) for e in held["effects"]),
        chosen=held["chosen"],
        statistic=_in(held["statistic"]),
        share=held["share"],
        patterns=held["patterns"],
        nominated=held["nominated"],
        predicted=held["predicted"],
        row=held["row"],
        persistence=held["persistence"],
        curvature=_effect_in(held["curvature"]) if held["curvature"] else None,
        spread=held["spread"],
        outcome=body["outcome"],
        terms=held["terms"],
        interactions=tuple(_effect_in(e) for e in held["interactions"]),
        joined=tuple(held["joined"]),
        aliased=tuple(held["aliased"]),
    )
    table = body["grid"]
    described = Grid(
        effects={
            name: tuple(_effect_in(e) for e in effects)
            for name, effects in table["effects"].items()
        },
        level=table["level"],
        clear=table["clear"],
        cells=table["cells"],
        by_chance=table["by_chance"],
        share=table["share"],
    )
    return StageRead(
        stage=body["stage"],
        name=body["name"],
        evaluation=body["evaluation"],
        deciding=body["deciding"],
        labels=tuple(body["labels"]),
        days=tuple(body["days"]),
        read=result,
        grid=described,
        fixed=tuple(body["fixed"]),
        anchors=tuple(Anchor(**a) for a in body["anchors"]),
        looks=body["looks"],
        false_expected=body["false_expected"],
        copies=tuple(body["copies"]),
        seed_sd=body["seed_sd"],
        levels=body["levels"],
        treatment=body["treatment"],
        scorer_code=body["scorer_code"],
        means=tuple(_effect_in(e) for e in body["means"]),
        ahead=tuple(body["ahead"]),
        exploratory=body["exploratory"],
        reads=body["reads"],
        suggested=body["suggested"],
        at=event["at"],
        components=(
            Components(**(noise | {"effects": tuple(map(tuple, noise["effects"]))}))
            if (noise := body["components"])
            else None
        ),
        missing=tuple(body["missing"]),
    )


def _effect_out(effect: Effect) -> dict[str, Any]:
    return {
        "factor": effect.factor,
        "level": effect.level,
        "mean": effect.mean,
        "se": effect.se,
        "t": _out(effect.t),
        "by_window": [float(v) for v in effect.by_window],
    }


def _effect_in(held: dict[str, Any]) -> Effect:
    return Effect(
        held["factor"],
        held["level"],
        held["mean"],
        held["se"],
        _in(held["t"]),
        np.array(held["by_window"]),
    )


def _out(value: float) -> float | str:
    return float(value) if np.isfinite(value) else str(float(value))


def _in(value: float | str) -> float:
    return float(value)
