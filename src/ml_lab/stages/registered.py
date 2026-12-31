"""A stage on the record: registered before its treatments are scored, on the
stream of its folds, with what later steps look up there.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ml_lab import identity, reads
from ml_lab.dataset import lineage, load, resolve
from ml_lab.experiment import Evaluation, Pipeline, changes
from ml_lab.ledger import Event, Ledger, Refused, note
from ml_lab.reads import PERSISTENT, Power
from ml_lab.stages.declared import Factor, Stage, _level, scoring_id


class Status:
    """What the record says about a factor."""

    OPEN = "open"
    REFERENCE = "settled at reference"
    ALTERNATIVE = "settled at alternative"
    UNREADABLE = "not readable in this backbone"
    ALL = (OPEN, REFERENCE, ALTERNATIVE, UNREADABLE)


_POWER: dict[tuple[Any, ...], tuple[Power, ...]] = {}
"""Power tables already simulated in this process, by everything they depend on:
the simulation is seeded, so the same inputs give the same table.
"""


FOLDS = (5, 10, 20)
"""The fold counts a stage without a clock is shown its power at."""


PESSIMISTIC = 0.3
"""The persistence and the correlation a stage's second power table takes when the
first assumed them to be zero.
"""


# Public Functions ===================================================================


def register(ledger: Ledger, stage: Stage) -> str:
    """Record a stage before any of its treatments is scored.

    The event holds the question, the design with its aliases, every treatment's
    pipelines, the anchors with the scores they have now (their fits are retracted,
    so the stage's run fits them again), the deciding response, the
    rule and the power statement: the chance the read nominates at each effect size
    in ``stage.effects``, the share of studies that nominate with nothing true, and
    the passengers. Each factor is recorded with its absolute levels and the count
    of options it has had so far.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    stage : Stage
        The stage to register.

    Returns
    -------
    str
        The stage's event id; registering the same stage again returns it and
        writes nothing.

    Raises
    ------
    Refused
        When a factor is neither numeric nor categorical, a variant changes
        nothing, the design's factors are not the stage's, a new treatment already has a
        score under the evaluation, the backbone has an earlier stage and no anchor
        is named, an anchor has no score, the name is taken on the backbone by a
        stage with other treatments, another rule or another deciding response, the
        deciding metric is not one the scorer declares, or the windows cannot serve
        the rule.
    """
    evaluation = _resolved(ledger, stage.evaluation)
    _refuse_declaration(stage)
    backbone = _backbone(ledger, evaluation)
    found = ledger.events(type=Event.STAGE, stream=backbone, key=stage.name)
    if found and not _grown(found[-1]["payload"], stage):
        return _registered(ledger, stage)["id"]
    layout = stage.layout
    labels, days = _windows(ledger, evaluation)
    clock = _clock(ledger, evaluation)
    taken = _power_inputs(ledger, backbone, stage, clock)
    rule = dataclasses.replace(stage.rule, together=taken["together"])

    def table(
        persistence: float, correlation: float, folds: int | None = None
    ) -> list[dict[str, Any]]:
        """The power table; with ``folds``, as it would be had the same rows been
        cut into that many equal folds, where an effect inside one fold is noisier
        in proportion.
        """
        blocks = len(days) if folds is None else folds
        spread = taken["spread"] * float(np.sqrt(blocks / len(days)))
        weights = tuple(days) if folds is None else None
        asked = (
            tuple(f.column for f in stage.factors),
            layout.levels.tobytes(),
            blocks,
            spread,
            tuple(stage.effects),
            rule,
            stage.real,
            persistence,
            weights,
            stage.terms,
            correlation,
        )
        if asked not in _POWER:
            _POWER[asked] = reads.power(
                [f.column for f in stage.factors],
                blocks,
                spread,
                stage.effects,
                rule,
                real=stage.real,
                persistence=persistence,
                days=weights,
                design=layout,
                terms=stage.terms,
                correlation=correlation,
            )
        return [dataclasses.asdict(row) for row in _POWER[asked]]

    worse = {
        name: max(taken[name], PESSIMISTIC) if name in taken["assumed"] else taken[name]
        for name in ("persistence", "correlation")
    }
    replicates = stage.replicates
    earlier = _stages(ledger, backbone)
    levels = layout.levels.tolist()
    placed = stage.treatments
    names = [t.name for t in placed]
    scorings = [
        dataclasses.replace(t.evaluation, dataset_id=evaluation.dataset_id)
        for t in placed
    ]
    known = {
        (treatment["scoring"], pipeline)
        for event in earlier
        for treatment in event["payload"]["treatments"]
        for pipeline in treatment["seeds"].values()
    }
    rows = [
        [(scoring.id, p.id) for p in row.values()]
        for scoring, row in zip(scorings, replicates, strict=True)
    ]
    fresh = [
        [(scoring_id(scoring), pipeline) not in known for _, pipeline in row]
        for scoring, row in zip(scorings, rows, strict=True)
    ]
    before = [not any(row) for row in fresh]
    scored = _scored(ledger, [key for row in rows for key in row])
    held = _anchor_scores(ledger, evaluation.id, earlier, stage.anchors)
    seen = [
        name
        for i, (name, row) in enumerate(zip(names, rows, strict=True))
        if i != layout.reference
        and any(new and key in scored for new, key in zip(fresh[i], row, strict=True))
    ]
    if seen:
        raise Refused(
            f"stage {stage.name}: treatments {seen} already have scores under the "
            "stage's evaluation. A stage is registered before its treatments are "
            "scored; "
            "treatments an earlier stage registered are carried, and these are in none"
        )
    settled = _fitted_already(ledger, evaluation, earlier, stage.pipelines)
    if stage.exploratory and (not settled or stage.anchors):
        raise Refused(
            f"stage {stage.name}: an exploratory stage fits nothing, so every "
            "pipeline of it has a score on these folds already and it names no "
            "anchor to fit again. Fit its pipelines in a deciding stage, or lab run "
            "the reference under the stage's evaluation, then register it"
        )
    if earlier and not stage.anchors and not settled:
        raise Refused(
            f"stage {stage.name}: the backbone has {len(earlier)} earlier stages "
            "and this one names no anchors. List a few earlier treatments as anchors, "
            "so "
            "the read can check that they still reproduce"
        )
    unscored = [p.name or p.id for p in stage.anchors if p.id not in held]
    if unscored:
        raise Refused(
            f"stage {stage.name}: anchors {unscored} have no score under this "
            "backbone's evaluations; an anchor is a treatment an earlier stage scored"
        )
    aliases = layout.aliases()
    payload = {
        "name": stage.name,
        "question": stage.question,
        "evaluation": evaluation.id,
        "scoring": scoring_id(evaluation),
        "exploratory": stage.exploratory,
        "explored": _explored(ledger, backbone, stage),
        "reference": stage.reference.id,
        "deciding": stage.deciding,
        "responses": [dataclasses.asdict(r) for r in stage.responses],
        "rule": dataclasses.asdict(rule),
        "asked": _asked(stage),
        "clock": clock,
        "terms": stage.terms,
        "factors": [_factor_payload(stage, f) for f in stage.factors],
        "design": {
            "levels": layout.levels.tolist(),
            "reference": layout.reference,
            "generators": list(layout.generators),
            "resolution": aliases.resolution,
            "mains": {k: list(v) for k, v in aliases.mains.items()},
            "pairs": [list(group) for group in aliases.pairs],
        },
        "treatments": [
            {
                "row": i,
                "name": names[i],
                "levels": dict(zip(layout.factors, levels[i], strict=True)),
                "said": placed[i].said,
                "seeds": {str(seed): p.id for seed, p in row.items()},
                "evaluation": scorings[i].id,
                "scoring": scoring_id(scorings[i]),
                "carried": before[i],
            }
            for i, row in enumerate(replicates)
        ],
        "anchors": [
            {"pipeline": p.id, "name": p.name, "score": held[p.id]["id"]}
            for p in stage.anchors
        ],
        "windows": [
            {"label": label, "days": int(n)}
            for label, n in zip(labels, days, strict=True)
        ],
        "power": {
            "spread": taken["spread"],
            "persistence": taken["persistence"],
            "correlation": taken["correlation"],
            "real": stage.real,
            "carried": taken["carried"],
            "assumed": list(taken["assumed"]),
            "table": table(taken["persistence"], taken["correlation"]),
            "pessimistic": (
                worse | {"table": table(worse["persistence"], worse["correlation"])}
                if taken["assumed"]
                else None
            ),
            "by_folds": (
                None
                if clock
                else [
                    {
                        "folds": folds,
                        "table": table(
                            taken["persistence"], taken["correlation"], folds
                        ),
                    }
                    for folds in FOLDS
                ]
            ),
        },
    }
    stage_id = identity.content_hash({"stage": payload})
    ledger.append(Event.STAGE, backbone, stage.name, payload, id=stage_id)
    for factor in stage.factors:
        _register_factor(ledger, backbone, stage, factor)
    if stage.anchors:
        note(
            ledger,
            f"anchor of stage {stage.name}: fitted again to check it reproduces",
            about=[p.id for p in stage.anchors],
            tag="retract",
        )
    return stage_id


def registration(ledger: Ledger, stage: Stage) -> dict[str, Any]:
    """A registered stage as its event holds it: the question, the factors with
    their absolute levels, the design with its aliases, the treatments, the anchors, the
    rule, the windows and the power statement.

    Raises
    ------
    Refused
        When the stage is not registered, or declares other treatments, another rule or
        another deciding response than it registered.
    """
    return _registered(ledger, stage)["payload"]


def power_statement(ledger: Ledger, stage: Stage) -> tuple[Power, ...]:
    """The power table a registered stage committed to.

    Raises
    ------
    Refused
        When the stage is not registered.
    """
    payload = _registered(ledger, stage)["payload"]
    return tuple(Power(**row) for row in payload["power"]["table"])


def absolute(registered: Mapping[str, Any]) -> list[dict[str, float | str]]:
    """Per treatment of a registration, each factor's level in absolute units: a
    number when every level of the factor moves one field to a number, the
    level's name otherwise.
    """
    numbers = {held["name"]: _numbers(held) for held in registered["factors"]}

    def level(name: str, index: int, said: str) -> float | str:
        held = numbers[name]
        return said if held is None else held[index]

    return [
        {
            name: level(name, int(index), treatment["said"][name])
            for name, index in treatment["levels"].items()
        }
        for treatment in registered["treatments"]
    ]


def settle(
    ledger: Ledger, evaluation: Evaluation, factor: str, status: str, text: str
) -> str:
    """Record a factor's status on a backbone: settled at the reference, settled at
    an alternative, not readable here, or open again.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    evaluation : Evaluation
        An evaluation on the study's folds.
    factor : str
        A registered factor's name.
    status : str
        One of ``Status.ALL``.
    text : str
        Why.

    Returns
    -------
    str
        The event id.

    Raises
    ------
    Refused
        When the status is unknown, the text is blank, or no stage on the backbone
        registered the factor.
    """
    backbone = _backbone(ledger, _resolved(ledger, evaluation))
    events = ledger.events(type=Event.FACTOR, stream=backbone, key=factor)
    if status not in Status.ALL or not text.strip() or not events:
        raise Refused(
            f"settle takes a factor registered on the folds of {backbone}, a status "
            f"among {Status.ALL} and a reason; got {factor!r}, {status!r}"
        )
    payload = {**events[-1]["payload"], "status": status, "text": text, "stage": None}
    return ledger.append(Event.FACTOR, backbone, factor, payload)


def looks(ledger: Ledger, evaluation: Evaluation) -> list[dict[str, Any]]:
    """The stage reads a backbone's days have had, oldest first: per read the stage,
    when, its bar and its outcome.
    """
    backbone = _backbone(ledger, _resolved(ledger, evaluation))
    return [
        {
            "stage": e["payload"]["name"],
            "at": e["at"],
            "actor": e["actor"],
            "bar": e["payload"]["bar"],
            "outcome": e["payload"]["outcome"],
        }
        for e in _reads(ledger, backbone)
    ]


def seed_spread(seed_sd: float, stage: Stage) -> float:
    """The spread of an effect across windows that seed noise alone would give: a
    floor for ``Stage.spread`` when no earlier stage has measured it.

    A numeric factor's effect is half the difference of two means of half the
    factorial treatments each. Effects also vary between windows for real, which this
    leaves out, so the power it buys is an upper bound.

    Parameters
    ----------
    seed_sd : float
        The standard deviation between seeds of one treatment in one window, as
        ``StageRead.seed_sd`` reports or as replicates of the reference show.
    stage : Stage
        The stage about to be registered, for its treatments and seeds.

    Returns
    -------
    float
        The floor, for the factor kind with the larger one.
    """
    layout = stage.layout
    treatments = len(layout.signs) or len(layout.levels)
    seeds = max(len(stage.seeds), 1) if stage.seeded else 1
    numeric = seed_sd / np.sqrt(treatments * seeds)
    least = min(
        (
            int((layout.factorial[:, j] == code).sum())
            for j, f in enumerate(stage.factors)
            if not f.numeric
            for code in (0, *f.codes)
        ),
        default=0,
    )
    categorical = seed_sd * np.sqrt(2 / (least * seeds)) if least else 0.0
    return float(max(numeric, categorical))


# Private Functions ==================================================================


def _resolved(ledger: Ledger, evaluation: Evaluation) -> Evaluation:
    """The evaluation with its dataset selector resolved to an id, as a run does."""
    return dataclasses.replace(
        evaluation, dataset_id=resolve(ledger, evaluation.dataset_id)
    )


def _backbone(ledger: Ledger, evaluation: Evaluation) -> str:
    """The id a study's record is kept under: the evaluation's split on the oldest
    dataset its dataset extends. Every scorer and every setting of one scored on
    the same folds shares the stages, the factors and the count of reads, since a
    read through any metric is a look at those folds; appended rows keep them.
    """
    chain = lineage(ledger, evaluation.dataset_id)
    root = chain[0][0] if chain else evaluation.dataset_id
    return identity.content_hash(
        {"folds": {"dataset": root, "split": evaluation.split}}
    )


def _refuse_declaration(stage: Stage):
    for factor in stage.factors:
        sides = (factor.low is not None) + (factor.high is not None)
        kinds = (sides > 0) + bool(factor.options) + factor.stepped
        if sides == 1 or kinds != 1:
            raise Refused(
                f"factor {factor.name}: give field, centre and step for a numeric "
                "factor (or low and high, its two variants), or options for a "
                "categorical one"
            )
        if factor.scorer and (not factor.stepped or factor.whole):
            raise Refused(
                f"factor {factor.name}: a scorer's factor is declared by "
                "scorer_field, centre and step, and is never a whole-plot factor, "
                "since changing it fits nothing"
            )
        if factor.grid and not factor.stepped:
            raise Refused(
                f"factor {factor.name}: a grid's factor is declared by a centre and "
                "a step, so that a level can sit any number of steps away"
            )
        if factor.stepped:
            _refuse_steps(stage, factor)
    names = tuple(f.name for f in stage.factors)
    if stage.layout.factors != names:
        raise Refused(
            f"stage {stage.name}: the design is over {stage.layout.factors} and "
            f"the stage's factors are {names}"
        )
    for factor in stage.factors:
        if factor.scorer:
            continue
        moved = [
            sorted(changes(stage.reference, v))
            for code in _codes(stage, factor)
            if (v := factor.variant(code, stage.reference)) is not None
        ]
        if not all(moved):
            raise Refused(
                f"factor {factor.name}: a level declares nothing the reference "
                "does not; a variant is the reference with something replaced"
            )
        if factor.numeric and any(fields != moved[0] for fields in moved):
            raise Refused(
                f"factor {factor.name}: its levels move {moved}; a numeric factor "
                "moves the same fields at every level"
            )
    columns = [f.column for f in stage.factors]
    if list(stage.layout.columns) != columns:
        raise Refused(
            f"stage {stage.name}: the design's factors differ in kind or options "
            "from the stage's"
        )
    if stage.deciding not in stage.evaluation.scorer.directions:
        raise Refused(
            f"stage {stage.name}: the deciding metric {stage.deciding!r} has no "
            f"direction in the scorer's: {sorted(stage.evaluation.scorer.directions)}"
        )
    if stage.seeded is None and (stage.seeds or stage.reference_seeds):
        raise Refused(
            f"stage {stage.name}: seeds need seeded(pipeline, seed), which declares "
            "a replicate"
        )
    if not stage.effects:
        raise Refused(
            f"stage {stage.name}: name the effect sizes worth finding in effects, so "
            "the power statement says what this stage can show"
        )


def _asked(stage: Stage) -> dict[str, Any]:
    """What a stage declares of the inputs a registration resolves: None where it
    leaves the value to the last read on its windows.
    """

    def number(value: float | None) -> float | None:
        return None if value is None else float(value)

    return {
        "spread": number(stage.spread),
        "persistence": number(stage.persistence),
        "correlation": number(stage.correlation),
        "together": stage.rule.together,
    }


def _power_inputs(
    ledger: Ledger, backbone: str, stage: Stage, clock: bool
) -> dict[str, Any]:
    """The spread, persistence and correlation a stage's power statement takes, and
    how many adjacent windows flip together: each as declared, else carried from
    the last read on the backbone, else assumed.

    The carried spread is rebuilt for this stage: an effect's true variance across
    windows, plus the noise inside a window at this stage's seeds and design.
    Without components it is the earlier read's spread as measured. Folds without
    a clock have no order, so nothing persists between them and each flips alone.
    """
    earlier = _reads(ledger, backbone)
    last = earlier[-1]["payload"] if earlier else None
    assumed: list[str] = []
    spread = stage.spread
    if spread is None and last is None:
        raise Refused(
            f"stage {stage.name}: no stage has been read on these windows, so the "
            "power statement has no spread to carry. Name Stage.spread: "
            "seed_spread of the reference's replicates is a floor"
        )
    if spread is None and last is not None:
        spread = _carried_spread(last, stage)
    persistence = stage.persistence
    if persistence is None and not clock:
        persistence = 0.0
    if persistence is None:
        persistence = max(float(last["read"]["persistence"]), 0.0) if last else 0.0
        assumed += [] if last else ["persistence"]
    correlation = stage.correlation
    if correlation is None:
        held = (last or {}).get("components") or {}
        known = held.get("correlation")
        correlation = 0.0 if known is None else min(max(float(known), 0.0), 0.95)
        assumed += [] if known is not None else ["correlation"]
    together = stage.rule.together
    if together is None:
        together = 2 if clock and persistence > PERSISTENT else 1
    return {
        "spread": float(spread or 0.0),
        "persistence": float(persistence),
        "correlation": float(correlation),
        "together": together,
        "carried": last["name"] if last else None,
        "assumed": tuple(assumed),
    }


def _carried_spread(last: dict[str, Any], stage: Stage) -> float:
    """The spread of a main effect across windows that an earlier read's components
    predict for this stage.
    """
    noise = last.get("components")
    measured = float(last["read"]["spread"])
    if not noise or noise["within"] is None:
        return measured
    seeds = max(len(stage.seeds), 1) if stage.seeded else 1
    within = noise["within"]
    if noise["compared"] is not None:
        within = max(noise["unit"] or 0.0, 0.0) + noise["compared"] / seeds
    variance = max(noise["average"], 0.0) + within * reads.reach(stage.layout)
    return float(np.sqrt(variance)) if variance > 0 else measured


def _refuse_steps(stage: Stage, factor: Factor):
    """Refuse a stepped factor the reference does not sit at the centre of."""
    reference = stage.reference
    centre, step = factor.centre, factor.step
    places = (factor.field, factor.at, factor.scorer_field)
    log = factor.scale == "log"
    sound = (
        centre is not None
        and step is not None
        and factor.scale in ("linear", "log")
        and (step > 1 and centre > 0 if log else step > 0)
        and factor.axial >= 1
        and sum(place is not None for place in places) == 1
    )
    if not sound or centre is None:
        raise Refused(
            f"factor {factor.name}: a stepped factor takes a centre, a step above "
            "zero (on a log scale a ratio above 1 and a centre above zero), an "
            "axial distance of 1 or more, and one of field, at and scorer_field; got "
            f"centre={centre}, step={step}, scale={factor.scale!r}, "
            f"axial={factor.axial}"
        )
    if factor.at is not None:
        if changes(reference, factor.at(factor.value(0))):
            raise Refused(
                f"factor {factor.name}: at(centre) is not the reference pipeline; "
                "the reference sits at every numeric factor's centre"
            )
        return
    if factor.scorer_field is not None:
        held = getattr(stage.evaluation.scorer_params, factor.scorer_field, None)
        if held is None or isinstance(held, bool) or held != factor.value(0):
            raise Refused(
                f"factor {factor.name}: the evaluation's scorer_params hold "
                f"{factor.scorer_field}={held!r} and the factor's centre is "
                f"{centre}; the stage's evaluation sits at every scorer factor's "
                "centre"
            )
        return
    held = getattr(reference.params, str(factor.field), None)
    if held is None or isinstance(held, bool) or held != factor.value(0):
        raise Refused(
            f"factor {factor.name}: the reference's params hold "
            f"{factor.field}={held!r} and the factor's centre is {centre}; the "
            "reference sits at every numeric factor's centre"
        )


def _codes(stage: Stage, factor: Factor) -> tuple[int, ...]:
    """The level indices the stage's design holds for a factor, beside 0."""
    column = stage.layout.levels[:, stage.layout.factors.index(factor.name)]
    return tuple(int(code) for code in np.unique(column) if code)


def _clock(ledger: Ledger, evaluation: Evaluation) -> bool:
    """Whether the evaluation's dataset has a clock: its blocks are then windows of
    days, and without one they are folds of rows.
    """
    return load(ledger, evaluation.dataset_id).ts is not None


def _windows(ledger: Ledger, evaluation: Evaluation) -> tuple[list[str], list[int]]:
    """The evaluation's fold labels and the scored days of each: distinct dates on
    a dataset with a clock, rows on one without.
    """
    rows = load(ledger, evaluation.dataset_id)
    folds = evaluation.split.folds(rows)
    if rows.ts is None:
        return [f.label for f in folds], [f.test[1] - f.test[0] for f in folds]
    dates = rows.ts.astype("datetime64[D]")
    return (
        [f.label for f in folds],
        [len(np.unique(dates[f.test[0] : f.test[1]])) for f in folds],
    )


def _factor_payload(stage: Stage, factor: Factor) -> dict[str, Any]:
    """A factor as its registration holds it: each level of the stage's design in
    absolute values, and for a stepped factor its centre, step and scale.
    """
    reference, codes = stage.reference, _codes(stage, factor)
    if factor.scorer:
        place = f"scorer_params.{factor.scorer_field}"
        levels = {str(code): {place: factor.value(code)} for code in codes}
        before = {place: factor.value(0)}
    else:
        variants = [factor.variant(code, reference) for code in codes]
        levels = {
            str(code): _level(reference, v)
            for code, v in zip(codes, variants, strict=True)
        }
        before = {
            field: before
            for v in variants
            if v is not None
            for field, (before, _) in changes(reference, v).items()
        }
    fields = sorted({field for held in levels.values() for field in held})
    return {
        "name": factor.name,
        "numeric": factor.numeric,
        "whole": factor.whole,
        "scorer": factor.scorer,
        "grid": factor.grid,
        "because": list(factor.because),
        "fields": fields,
        "reference": before,
        "levels": levels,
        "steps": (
            {
                "centre": factor.centre,
                "step": factor.step,
                "scale": factor.scale,
                "axial": factor.axial,
            }
            if factor.stepped
            else None
        ),
    }


def _register_factor(ledger: Ledger, backbone: str, stage: Stage, factor: Factor):
    payload = _factor_payload(stage, factor)
    earlier = ledger.events(type=Event.FACTOR, stream=backbone, key=factor.name)
    tried = {
        json.dumps(level, sort_keys=True, default=str)
        for event in earlier
        for level in event["payload"]["levels"].values()
    } | {
        json.dumps(level, sort_keys=True, default=str)
        for level in json.loads(json.dumps(payload["levels"], default=str)).values()
    }
    ledger.append(
        Event.FACTOR,
        backbone,
        factor.name,
        {
            **payload,
            "status": Status.OPEN,
            "text": stage.question,
            "stage": stage.name,
            "tried": len(tried),
        },
    )


def _stages(ledger: Ledger, backbone: str) -> list[dict[str, Any]]:
    return ledger.events(type=Event.STAGE, stream=backbone)


def _reads(ledger: Ledger, backbone: str) -> list[dict[str, Any]]:
    """The stage reads on a backbone, oldest first; a forward read is not one."""
    events = ledger.events(type=Event.READ, stream=backbone)
    return [e for e in events if e["payload"]["kind"] == "stage"]


def _anchor_scores(
    ledger: Ledger,
    evaluation: str,
    earlier: list[dict[str, Any]],
    listed: Sequence[Pipeline],
) -> dict[str, dict[str, Any]]:
    """Per anchor that has one, its latest score under the stage's evaluation or,
    failing that, under the newest earlier stage's that scored it.
    """
    ids = [p.id for p in listed]
    out: dict[str, dict[str, Any]] = {}
    held = [evaluation, *(e["payload"]["evaluation"] for e in reversed(earlier))]
    for candidate in dict.fromkeys(held):
        for pipeline, score in _scores(ledger, candidate, ids).items():
            out.setdefault(pipeline, score)
    return out


def _registered(ledger: Ledger, stage: Stage) -> dict[str, Any]:
    backbone = _backbone(ledger, _resolved(ledger, stage.evaluation))
    found = ledger.events(type=Event.STAGE, stream=backbone, key=stage.name)
    if not found:
        raise Refused(
            f"stage {stage.name} is not registered on the folds of {backbone}; "
            "register it before its treatments are scored"
        )
    event = found[-1]
    held, now = _committed(event["payload"]), _declared(stage)
    changed = [part for part in now if held[part] != now[part]]
    if changed:
        raise Refused(
            f"stage {stage.name} declares other {', '.join(changed)} than it "
            "registered. A registered stage does not change; register the new one "
            "under a new name"
        )
    return event


def _declared(stage: Stage) -> dict[str, Any]:
    """What a stage commits to at registration, by part, from its declaration
    alone: the parts a read, a report or a power statement takes from the stage.
    """
    layout = stage.layout
    return {
        "question": stage.question,
        "evaluation": scoring_id(stage.evaluation),
        "exploratory": stage.exploratory,
        "reference": stage.reference.id,
        "factors": [_factor_payload(stage, f) for f in stage.factors],
        "design": [layout.levels.tolist(), layout.reference],
        "treatments": [
            {str(seed): p.id for seed, p in row.items()} for row in stage.replicates
        ],
        "anchors": [p.id for p in stage.anchors],
        "deciding response": stage.deciding,
        "responses": [dataclasses.asdict(r) for r in stage.responses],
        "rule": dataclasses.asdict(stage.rule),
        "terms": stage.terms,
        "power inputs": [
            _asked(stage) | {"together": None},
            int(stage.real),
            [float(e) for e in stage.effects],
        ],
    }


def _committed(payload: dict[str, Any]) -> dict[str, Any]:
    """The same parts as ``_declared``, from a registration's payload. The power
    table's first row is the case with nothing true, which no stage declares.
    """
    power = payload["power"]
    return {
        "question": payload["question"],
        "evaluation": payload["scoring"],
        "exploratory": payload["exploratory"],
        "reference": payload["reference"],
        "factors": payload["factors"],
        "design": [payload["design"]["levels"], payload["design"]["reference"]],
        "treatments": [treatment["seeds"] for treatment in payload["treatments"]],
        "anchors": [anchor["pipeline"] for anchor in payload["anchors"]],
        "deciding response": payload["deciding"],
        "responses": payload["responses"],
        "rule": payload["rule"] | {"together": payload["asked"]["together"]},
        "terms": payload["terms"],
        "power inputs": [
            payload["asked"] | {"together": None},
            int(power["real"]),
            [float(row["effect"]) for row in power["table"][1:]],
        ],
    }


def _scores(
    ledger: Ledger, evaluation: str, pipelines: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Per pipeline id that has one, its latest score event under the evaluation."""
    out: dict[str, dict[str, Any]] = {}
    wanted = list(dict.fromkeys(pipelines))
    for start in range(0, len(wanted), 500):
        part = wanted[start : start + 500]
        marks = ", ".join("?" * len(part))
        rows = ledger.sql(
            "SELECT pipeline, score FROM score_latest WHERE evaluation = ? "
            f"AND pipeline IN ({marks})",
            (evaluation, *part),
        )
        for row in rows:
            out[row["pipeline"]] = ledger.event(Event.SCORE, row["score"])
    return out


def _identities(stage: Stage) -> list[tuple[str, tuple[tuple[str, str], ...]]]:
    """Per treatment of a stage, what tells it from another: its scorer setting
    and its pipeline per seed.
    """
    return [
        (
            scoring_id(treatment.evaluation),
            tuple(sorted((str(s), p.id) for s, p in row.items())),
        )
        for treatment, row in zip(stage.treatments, stage.replicates, strict=True)
    ]


def _grown(payload: dict[str, Any], stage: Stage) -> bool:
    """Whether a stage is an exploratory one registered again with treatments
    added: the same stage in everything but its design. False for any other
    stage, which ``_registered`` holds to its registration.

    Raises
    ------
    Refused
        When a treatment the stage registered is gone.
    """
    if not (stage.exploratory and payload["exploratory"]):
        return False
    was, now = _committed(payload), _declared(stage)
    grows = ("factors", "design", "treatments")
    if any(was[part] != now[part] for part in now if part not in grows):
        return False
    before = {
        (t["scoring"], tuple(sorted(t["seeds"].items()))) for t in payload["treatments"]
    }
    after = set(_identities(stage))
    if before == after:
        return False
    if not before <= after:
        raise Refused(
            f"stage {stage.name}: an exploratory stage grows. Registered again it "
            f"holds every treatment it had, and {len(before - after)} are gone"
        )
    return True


def _explored(ledger: Ledger, backbone: str, stage: Stage) -> list[dict[str, str]]:
    """The exploratory stages on these folds whose last read suggested a
    treatment this stage holds, each with the part it plays here: the reference,
    or a treatment beside it. A level chosen on these folds looks better on them
    than it is, so a deciding stage records where its levels came from.
    """
    if stage.exploratory:
        return []
    last: dict[str, dict[str, Any]] = {}
    for event in _reads(ledger, backbone):
        if event["payload"]["exploratory"]:
            last[event["payload"]["name"]] = event["payload"]
    reference = (scoring_id(stage.evaluation), stage.reference.id)
    held = {(scoring_id(t.evaluation), t.pipeline.id) for t in stage.treatments}
    out = []
    for name, read in last.items():
        key = (read["suggested"], read["treatment"])
        moved = any(read["read"]["chosen"].values())
        if moved and key == reference:
            out.append({"stage": name, "as": "reference"})
        elif moved and key in held:
            out.append({"stage": name, "as": "treatment"})
    return out


def _keys(payload: dict[str, Any]) -> list[list[tuple[str, str]]]:
    """Per treatment of a registration, each seed's score key: the evaluation the
    treatment is scored under and the seed's pipeline.
    """
    return [
        [
            (treatment["evaluation"], pipeline)
            for pipeline in treatment["seeds"].values()
        ]
        for treatment in payload["treatments"]
    ]


def _scored(
    ledger: Ledger, keys: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], dict[str, Any]]:
    """Per key that has one, the latest score of its pipeline under its evaluation."""
    wanted: dict[str, list[str]] = {}
    for evaluation, pipeline in keys:
        wanted.setdefault(evaluation, []).append(pipeline)
    return {
        (evaluation, pipeline): score
        for evaluation, pipelines in wanted.items()
        for pipeline, score in _scores(ledger, evaluation, pipelines).items()
    }


def _on(ledger: Ledger, evaluation: str) -> str:
    """The dataset id a declared evaluation scores."""
    return ledger.event(Event.EVALUATION, evaluation)["payload"]["dataset"]


def _fitted_already(
    ledger: Ledger,
    evaluation: Evaluation,
    earlier: list[dict[str, Any]],
    listed: Sequence[Pipeline],
) -> bool:
    """Whether every pipeline has a score on these folds of this dataset already,
    under the stage's evaluation or one an earlier stage scored under: the stage
    then fits nothing, and has nothing for an anchor to check.
    """
    held = [evaluation.id]
    for event in reversed(earlier):
        held += [key[0] for row in _keys(event["payload"]) for key in row]
    left = {p.id for p in listed}
    for candidate in dict.fromkeys(held):
        declared = ledger.latest(Event.EVALUATION, candidate)
        if declared is None or declared["payload"]["dataset"] != evaluation.dataset_id:
            continue
        left -= set(_scores(ledger, candidate, sorted(left)))
    return not left


def _numbers(factor: Mapping[str, Any]) -> dict[int, float] | None:
    """A registered factor's levels as numbers, by level index with the reference
    at 0, when every level moves one field to a number; None otherwise.
    """
    fields = factor["fields"]
    if len(fields) != 1:
        return None
    held = {0: factor["reference"].get(fields[0])}
    held |= {
        int(code): level.get(fields[0]) for code, level in factor["levels"].items()
    }
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in held.values()
    ):
        return None
    return {code: float(value) for code, value in held.items()}
