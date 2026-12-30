"""Batches: a design registered before its runs, read once, on one growing record.

A study works on one backbone, an evaluation: a dataset, its walk-forward windows and
its scorer. Everything tried on it is a factor with named levels, and every set of
runs is a batch. A batch is registered before any of its runs is scored: its
question, its design, the response that decides, the rule of the read and what that
rule can detect. ``lab run`` then fits and scores its pipelines like any others, and
``read`` reads them once, by the registered rule.

The record is the ledger's own. A run is a pipeline, so its absolute levels are its
declared fields (a depth of 6, not "high"), and coding against a reference happens
when a batch is read. Three event types are added: ``factor_registered``,
``batch_registered`` and ``read_recorded``. Looking at scores before the read is not
prevented; reads are counted and the count is reported.

Examples
--------
>>> batch = Batch(  # doctest: +SKIP
...     name="screen", question="does any capacity knob help?",
...     evaluation=walk_forward, reference=ridge,
...     factors=(Factor("alpha", low=ridge_low, high=ridge_high),
...              Factor("lagged", options=(ridge_lagged,))),
...     deciding="pnl", spread=0.4, effects=(0.3, 0.6))
>>> register(ledger, batch)  # doctest: +SKIP
>>> result = read(ledger, batch)  # after lab run  # doctest: +SKIP
>>> result.read.outcome  # doctest: +SKIP
'nominated on all days'
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ml_lab import identity, reads
from ml_lab.dataset import lineage, load, resolve
from ml_lab.designs import Column, Design, fraction
from ml_lab.experiment import Evaluation, Pipeline, changes, merge
from ml_lab.ledger import Event, Ledger, Refused, note
from ml_lab.reads import Effect, Grid, Power, Read, Rule


class Status:
    """What the record says about a factor."""

    OPEN = "open"
    REFERENCE = "settled at reference"
    ALTERNATIVE = "settled at alternative"
    UNREADABLE = "not readable in this backbone"
    ALL = (OPEN, REFERENCE, ALTERNATIVE, UNREADABLE)


class Anchored:
    """How an anchor compares with the score it had when the batch was registered."""

    PENDING = "not refitted"
    REPRODUCED = "reproduced"
    DIFFERS = "differs"


@dataclasses.dataclass(frozen=True)
class Factor:
    """One thing a study varies, as variants of the reference pipeline.

    A numeric factor has the reference at its centre and a variant on each side. A
    categorical factor has the reference at its default level and one to three
    options. A variant is the reference with something replaced, as ``merge`` takes
    it, so a level's absolute values are the fields the variant declares.

    Attributes
    ----------
    name : str
        The factor's name on the record.
    low, high : Pipeline | None
        A numeric factor's variants below and above the reference.
    options : tuple[Pipeline, ...]
        A categorical factor's alternatives to the reference level.
    whole : bool
        Whether the factor is expensive to change: the rest of the design is
        repeated inside each of its levels, so a cached level serves a whole plot.
    because : tuple[str, ...]
        The batches whose reads put the factor on the list, by name. A factor
        chosen after looking at the same days was chosen by those days.
    """

    name: str
    low: Pipeline | None = None
    high: Pipeline | None = None
    options: tuple[Pipeline, ...] = ()
    whole: bool = False
    because: tuple[str, ...] = ()

    @property
    def numeric(self) -> bool:
        return self.low is not None or self.high is not None

    @property
    def column(self) -> Column:
        return Column(self.name, self.numeric, max(len(self.options), 1), self.whole)

    @property
    def codes(self) -> tuple[int, ...]:
        """The level indices beside the reference's 0."""
        return (-1, 1) if self.numeric else tuple(range(1, len(self.options) + 1))

    def variant(self, level: int) -> Pipeline | None:
        """The variant at a level index; None at the reference."""
        if level == 0:
            return None
        if self.numeric:
            return self.low if level < 0 else self.high
        return self.options[level - 1]


@dataclasses.dataclass(frozen=True)
class Response:
    """A metric the read describes.

    Attributes
    ----------
    metric : str
        The metric's name, as the scorer's ``metrics`` returns it.
    description : str
        What it measures, for the report.
    fixed : bool
        Whether the comparison's own rules hold it equal across runs, as an
        activity rate matched between models is. Such a response cannot respond,
        so it is shown and left out of the count of clear cells; score the runs
        under a second, unmatched evaluation to read it.
    """

    metric: str
    description: str = ""
    fixed: bool = False


@dataclasses.dataclass(frozen=True)
class Batch:
    """A set of runs and how they will be read, declared before any is scored.

    Attributes
    ----------
    name : str
        The batch's name on the backbone.
    question : str
        What the batch is run to answer.
    evaluation : Evaluation
        The backbone: a walk-forward evaluation, whose folds are the windows.
    reference : Pipeline
        The reference recipe the design is centred on.
    factors : tuple[Factor, ...]
        The factors varied.
    deciding : str
        The one metric that decides; every other response is description.
    spread : float
        The standard deviation of a factor's effect across windows, measured
        before the run: ``Read.spread`` of an earlier batch, or
        ``seed_spread`` from replicates of the reference, which is a floor.
    effects : tuple[float, ...]
        The true effect sizes the power statement is made for.
    rule : Rule
        The rule of the read.
    runs : int | None
        The factorial runs of the cheap factors; the full factorial when None.
    design : Design | None
        The design, when it augments an earlier batch's (``fold_over``,
        ``add_factor``); laid out by ``fraction`` when None.
    seeds : tuple[int, ...]
        The replicates of every run; none without ``seeded``.
    reference_seeds : tuple[int, ...]
        The replicates of the reference, ``seeds`` when empty.
    seeded : Callable | None
        ``seeded(pipeline, seed) -> pipeline``, how a replicate is declared.
    responses : tuple[Response, ...]
        The responses described; every metric the scorer returns when empty.
    anchors : tuple[Pipeline, ...]
        Earlier runs the batch fits again. Registering the batch retracts their
        fits, so its run refits them, and each must reproduce its earlier
        predictions byte for byte before the batch is read.
    persistence : float
        The correlation of an effect between adjacent windows the power statement
        assumes: ``Read.persistence`` of an earlier batch.
    real : int
        How many factors the power statement gives a true effect.
    """

    name: str
    question: str
    evaluation: Evaluation
    reference: Pipeline
    factors: tuple[Factor, ...]
    deciding: str
    spread: float
    effects: tuple[float, ...]
    rule: Rule = Rule()
    runs: int | None = None
    design: Design | None = None
    seeds: tuple[int, ...] = ()
    reference_seeds: tuple[int, ...] = ()
    seeded: Callable[[Pipeline, int], Pipeline] | None = None
    responses: tuple[Response, ...] = ()
    anchors: tuple[Pipeline, ...] = ()
    persistence: float = 0.0
    real: int = 1

    @property
    def layout(self) -> Design:
        """The design: the one given, or a fraction of the factors."""
        if self.design is not None:
            return self.design
        return fraction([f.column for f in self.factors], self.runs)

    @property
    def combinations(self) -> list[Pipeline]:
        """One pipeline per row of the design's levels, before seeding."""
        return [self.combination(row) for row in self.layout.levels.tolist()]

    @property
    def replicates(self) -> list[dict[int, Pipeline]]:
        """Per row of the design's levels, its pipelines by seed; one under seed 0
        when the batch is not seeded.
        """
        layout = self.layout
        out = []
        for i, pipeline in enumerate(self.combinations):
            seeds = self.seeds
            if i == layout.reference and self.reference_seeds:
                seeds = self.reference_seeds
            out.append(self._seeded(pipeline, seeds))
        return out

    @property
    def pipelines(self) -> list[Pipeline]:
        """Every pipeline of the batch, each id once: the runs, then the anchors.
        A study module hands this to ``lab run`` as its ``pipelines``.
        """
        listed = [p for row in self.replicates for p in row.values()]
        listed += list(self.anchors)
        return list({p.id: p for p in listed}.values())

    def combination(self, levels: Sequence[int]) -> Pipeline:
        """The reference moved to the given level index of each factor."""
        moved = [
            (factor, int(level))
            for factor, level in zip(self.factors, levels, strict=True)
            if level
        ]
        if not moved:
            return self.reference
        variants = [v for f, level in moved if (v := f.variant(level)) is not None]
        label = ",".join(
            f"{f.name}={_said(self.reference, f, f.variant(level))}"
            for f, level in moved
        )
        base = self.reference.name or "reference"
        return merge(self.reference, *variants, name=f"{base}[{label}]")

    def nominated(self, chosen: dict[str, int]) -> dict[int, Pipeline]:
        """The nominated combination's pipelines by seed, to fit when the design
        did not run it.
        """
        pipeline = self.combination([chosen[f.name] for f in self.factors])
        return self._seeded(pipeline, self.seeds)

    def _seeded(
        self, pipeline: Pipeline, seeds: tuple[int, ...]
    ) -> dict[int, Pipeline]:
        if self.seeded is None or not seeds:
            return {0: pipeline}
        out = {}
        for seed in seeds:
            made = self.seeded(pipeline, seed)
            out[seed] = made.named(f"{pipeline.name}#{seed}")
        return out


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
        ``"not refitted"`` while the batch's run has not fitted it again,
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
class Fitted:
    """The nominated combination as fitted, against the reference.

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
        The nominated combination less the reference in each of those windows,
        signed so that positive is better; its standard error is not a number with
        one window.
    before : float
        The same gain over the windows the read used, where the combination was
        chosen.
    """

    evaluation: str
    labels: tuple[str, ...]
    days: tuple[int, ...]
    gain: Effect
    before: float


@dataclasses.dataclass(frozen=True)
class Carried:
    """One factor's effect in two batches, to see whether it carried over a move of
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
        The effect in each batch, over the windows both read.
    difference : float
        ``later - earlier``.
    se : float
        The standard error of the difference from its scatter across those
        windows.
    t : float
        ``difference / se``.
    windows : int
        The windows both batches read.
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


@dataclasses.dataclass(frozen=True, eq=False)
class BatchRead:
    """A batch's one read, as recorded.

    Attributes
    ----------
    batch : str
        The registered batch's event id.
    name : str
        The batch's name.
    evaluation : str
        The evaluation id the runs were scored under.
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
        The batch reads these days have had, this one included.
    false_expected : float
        The nominations expected from those reads with nothing true: the sum of
        ``1 - bar`` over them.
    copies : tuple[str, ...]
        Combinations whose seeds predict identically: the seed reaches nothing
        random in them, so their replicates are one run counted several times.
    seed_sd : float | None
        The standard deviation between seeds of one combination in one window,
        pooled; None without replicates.
    levels : dict[str, str]
        The nominated combination's absolute level per factor.
    combination : str
        The nominated combination's pipeline id, before seeding.
    at : float | None
        When the read was recorded.
    """

    batch: str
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
    combination: str
    at: float | None = None


# Public Functions ===================================================================


def register(ledger: Ledger, batch: Batch) -> str:
    """Record a batch before any of its runs is scored.

    The event holds the question, the design with its aliases, every run's
    pipelines, the anchors with the scores they have now (their fits are retracted,
    so the batch's run fits them again), the deciding response, the
    rule and the power statement: the chance the read nominates at each effect size
    in ``batch.effects``, the share of studies that nominate with nothing true, and
    the passengers. Each factor is recorded with its absolute levels and the count
    of options it has had so far.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    batch : Batch
        The batch to register.

    Returns
    -------
    str
        The batch's event id; registering the same batch again returns it and
        writes nothing.

    Raises
    ------
    Refused
        When a factor is neither numeric nor categorical, a variant changes
        nothing, the design's factors are not the batch's, a new run already has a
        score under the evaluation, the backbone has an earlier batch and no anchor
        is named, an anchor has no score, the name is taken on the backbone by a
        batch with other runs, another rule or another deciding response, the
        deciding metric is not one the scorer declares, or the windows cannot serve
        the rule.
    """
    evaluation = _resolved(ledger, batch.evaluation)
    _refuse_declaration(batch)
    backbone = _backbone(ledger, evaluation)
    if ledger.events(type=Event.BATCH, stream=backbone, key=batch.name):
        return _registered(ledger, batch)["id"]
    layout = batch.layout
    labels, days = _windows(ledger, evaluation)
    table = reads.power(
        [f.column for f in batch.factors],
        len(days),
        batch.spread,
        batch.effects,
        batch.rule,
        real=batch.real,
        persistence=batch.persistence,
        days=days,
    )
    replicates = batch.replicates
    earlier = _batches(ledger, backbone)
    known = {
        pipeline
        for event in earlier
        for run in event["payload"]["runs"]
        for pipeline in run["seeds"].values()
    }
    reference = set(p.id for p in replicates[layout.reference].values())
    scored = _scores(ledger, evaluation.id, [p.id for p in batch.pipelines])
    held = _anchor_scores(ledger, evaluation.id, earlier, batch.anchors)
    fresh = [
        p
        for row in replicates
        for p in row.values()
        if p.id not in known and p.id not in reference
    ]
    seen = [p.name or p.id for p in fresh if p.id in scored]
    if seen:
        raise Refused(
            f"batch {batch.name}: runs {seen} already have scores under evaluation "
            f"{evaluation.id}. A batch is registered before its runs are scored; "
            "runs an earlier batch registered are carried, and these are in none"
        )
    if earlier and not batch.anchors:
        raise Refused(
            f"batch {batch.name}: the backbone has {len(earlier)} earlier batches "
            "and this one names no anchors. List a few earlier runs as anchors, so "
            "the read can check that they still reproduce"
        )
    unscored = [p.name or p.id for p in batch.anchors if p.id not in held]
    if unscored:
        raise Refused(
            f"batch {batch.name}: anchors {unscored} have no score under this "
            "backbone's evaluations; an anchor is a run an earlier batch scored"
        )
    aliases = layout.aliases()
    combinations = batch.combinations
    levels = layout.levels.tolist()
    payload = {
        "name": batch.name,
        "question": batch.question,
        "evaluation": evaluation.id,
        "reference": batch.reference.id,
        "deciding": batch.deciding,
        "responses": [dataclasses.asdict(r) for r in batch.responses],
        "rule": dataclasses.asdict(batch.rule),
        "factors": [_factor_payload(batch.reference, f) for f in batch.factors],
        "design": {
            "levels": layout.levels.tolist(),
            "reference": layout.reference,
            "generators": list(layout.generators),
            "resolution": aliases.resolution,
            "mains": {k: list(v) for k, v in aliases.mains.items()},
            "pairs": [list(group) for group in aliases.pairs],
        },
        "runs": [
            {
                "row": i,
                "name": combinations[i].name,
                "levels": dict(zip(layout.factors, levels[i], strict=True)),
                "said": {
                    f.name: _said(batch.reference, f, f.variant(code))
                    for f, code in zip(batch.factors, levels[i], strict=True)
                },
                "seeds": {str(seed): p.id for seed, p in row.items()},
                "carried": all(p.id in known for p in row.values()),
            }
            for i, row in enumerate(replicates)
        ],
        "anchors": [
            {"pipeline": p.id, "name": p.name, "score": held[p.id]["id"]}
            for p in batch.anchors
        ],
        "windows": [
            {"label": label, "days": int(n)}
            for label, n in zip(labels, days, strict=True)
        ],
        "power": {
            "spread": batch.spread,
            "persistence": batch.persistence,
            "real": batch.real,
            "table": [dataclasses.asdict(row) for row in table],
        },
    }
    batch_id = identity.content_hash({"batch": payload})
    ledger.append(Event.BATCH, backbone, batch.name, payload, id=batch_id)
    for factor in batch.factors:
        _register_factor(ledger, backbone, batch, factor)
    if batch.anchors:
        note(
            ledger,
            f"anchor of batch {batch.name}: fitted again to check it reproduces",
            about=[p.id for p in batch.anchors],
            tag="retract",
        )
    return batch_id


def registration(ledger: Ledger, batch: Batch) -> dict[str, Any]:
    """A registered batch as its event holds it: the question, the factors with
    their absolute levels, the design with its aliases, the runs, the anchors, the
    rule, the windows and the power statement.

    Raises
    ------
    Refused
        When the batch is not registered, or declares other runs, another rule or
        another deciding response than it registered.
    """
    return _registered(ledger, batch)["payload"]


def power_statement(ledger: Ledger, batch: Batch) -> tuple[Power, ...]:
    """The power table a registered batch committed to.

    Raises
    ------
    Refused
        When the batch is not registered.
    """
    payload = _registered(ledger, batch)["payload"]
    return tuple(Power(**row) for row in payload["power"]["table"])


def anchors(ledger: Ledger, batch: Batch) -> tuple[Anchor, ...]:
    """Check each anchor of a registered batch against the score it had then.

    Registering a batch retracts its anchors' fits, so the batch's run fits them
    again under new ids. An anchor reproduces when every fold's predictions are
    byte for byte the ones behind the score it had at registration.

    Raises
    ------
    Refused
        When the batch is not registered.
    """
    event = _registered(ledger, batch)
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


def read(ledger: Ledger, batch: Batch) -> BatchRead:
    """Read a registered batch once, by its registered rule.

    Each run's response in each window is the mean over its seeds. The deciding
    response is read by ``ml_lab.reads.read``; every response is read into the
    grid. The read is recorded with the count of reads the backbone's days have
    had.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    batch : Batch
        The batch, as registered.

    Returns
    -------
    BatchRead
        The read, as recorded.

    Raises
    ------
    Refused
        When the batch is not registered or was changed since, was read before
        (``recorded`` returns that read), a run has no score, the runs' scores do
        not share the registered windows, or an anchor has not reproduced.
    """
    event = _registered(ledger, batch)
    payload = event["payload"]
    evaluation = payload["evaluation"]
    backbone = event["stream"]
    before = [
        e for e in _reads(ledger, backbone) if e["payload"]["batch"] == event["id"]
    ]
    if before:
        raise Refused(
            f"batch {batch.name} was read already: {before[0]['payload']['outcome']}"
            ". A batch is read once; ml_lab.batches.recorded returns that read"
        )
    checks = anchors(ledger, batch)
    failed = [a for a in checks if a.state != Anchored.REPRODUCED]
    if failed:
        said = "; ".join(f"{a.name or a.pipeline} {a.state} {a.detail}" for a in failed)
        raise Refused(
            f"batch {batch.name}: anchors do not reproduce ({said.strip()}). The "
            "batch's runs count only once the earlier runs come back exactly: lab "
            "run the batch's pipelines to refit one not refitted, and for one that "
            "differs find what changed in the code, the data or the environment"
        )
    rows = [list(run["seeds"].values()) for run in payload["runs"]]
    scored = _scores(ledger, evaluation, [p for row in rows for p in row])
    missing = [
        run["name"] or run["seeds"]
        for run, row in zip(payload["runs"], rows, strict=True)
        if any(p not in scored for p in row)
    ]
    if missing:
        raise Refused(
            f"batch {batch.name}: runs {missing} have no score under evaluation "
            f"{evaluation}; lab run the batch's pipelines first"
        )
    labels = tuple(w["label"] for w in payload["windows"])
    days = tuple(w["days"] for w in payload["windows"])
    metrics = _metrics(batch, scored, rows)
    tables = {m: _table(scored, rows, m, labels, batch.name) for m in metrics}
    directions = batch.evaluation.scorer.directions
    layout = batch.layout
    result = reads.read(
        layout,
        _seed_mean(tables[batch.deciding]),
        days,
        batch.rule,
        directions.get(batch.deciding, "max"),
    )
    fixed = tuple(r.metric for r in batch.responses if r.fixed)
    means = {m: _seed_mean(t) for m, t in tables.items()}
    free = {m: t for m, t in means.items() if m not in fixed}
    described = reads.grid(layout, free, days, batch.rule, directions)
    if fixed:
        held = {m: t for m, t in means.items() if m in fixed}
        shown = reads.grid(layout, held, days, batch.rule, directions).effects
        described = dataclasses.replace(
            described, effects={m: (described.effects | shown)[m] for m in means}
        )
    earlier = _reads(ledger, backbone)
    bars = [e["payload"]["bar"] for e in earlier] + [batch.rule.bar]
    combination = batch.combination([result.chosen[f.name] for f in batch.factors])
    out = BatchRead(
        batch=event["id"],
        name=batch.name,
        evaluation=evaluation,
        deciding=batch.deciding,
        labels=labels,
        days=days,
        read=result,
        grid=described,
        fixed=fixed,
        anchors=checks,
        looks=len(bars),
        false_expected=float(sum(1 - bar for bar in bars)),
        copies=_copies(ledger, scored, payload["runs"]),
        seed_sd=_seed_sd(tables[batch.deciding]),
        levels={
            f.name: _said(batch.reference, f, f.variant(result.chosen[f.name]))
            for f in batch.factors
        },
        combination=combination.id,
    )
    ledger.append(Event.READ, backbone, batch.name, _packed(out, batch.rule))
    return recorded(ledger, batch) or out


def recorded(ledger: Ledger, batch: Batch) -> BatchRead | None:
    """A registered batch's read as it was recorded, or None before the read. It
    reads no score, so printing a report again is not another look.

    Raises
    ------
    Refused
        When the batch is not registered.
    """
    event = _registered(ledger, batch)
    found = [
        e
        for e in _reads(ledger, event["stream"])
        if e["payload"]["batch"] == event["id"]
    ]
    return _unpacked(found[0]) if found else None


def fitted(ledger: Ledger, batch: Batch) -> Fitted | None:
    """The nominated combination's own result against the reference's, window by
    window, once both are scored; None before the read, before the fit, and when
    no factor moved.

    The effects add up to a gain that reads high, since the moves were chosen for
    their effects. The combination as fitted is the number to report.

    Raises
    ------
    Refused
        When the batch is not registered.
    """
    result = recorded(ledger, batch)
    if result is None or not any(result.read.chosen.values()):
        return None
    gap = _gain(ledger, batch, result, result.evaluation, result.labels)
    if gap is None:
        return None
    return Fitted(_weighted("combination", gap, result.days), result.read.predicted)


def forward(ledger: Ledger, batch: Batch) -> Forward | None:
    """The nominated combination on the windows that came after its read.

    Rows appended to the dataset add windows no read has seen. Once the reference
    and the nominated combination are scored on the longer dataset, which fits only
    the new windows, their difference there is the forward test of the nomination.
    The first call that finds new windows records them.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    batch : Batch
        A batch that was read; its evaluation resolves to the newest dataset.

    Returns
    -------
    Forward | None
        The gain on the new windows beside the gain on the read's; None before the
        read, when no factor moved, when the dataset has no later window, or while
        the two are not scored on it.

    Raises
    ------
    Refused
        When the batch is not registered.
    """
    result = recorded(ledger, batch)
    if result is None or not any(result.read.chosen.values()):
        return None
    evaluation = _resolved(ledger, batch.evaluation)
    labels, days = _windows(ledger, evaluation)
    new = [i for i, label in enumerate(labels) if label not in result.labels]
    if evaluation.id == result.evaluation or not new:
        return None
    gap = _gain(ledger, batch, result, evaluation.id, labels)
    if gap is None:
        return None
    old = [i for i in range(len(labels)) if i not in new]
    weights = np.asarray(days, dtype=np.float64)
    before = float(weights[old] @ gap[old] / weights[old].sum()) if old else np.nan
    found = Forward(
        evaluation.id,
        tuple(labels[i] for i in new),
        tuple(int(days[i]) for i in new),
        _weighted("combination", gap[new], [days[i] for i in new]),
        before,
    )
    event = _registered(ledger, batch)
    seen = [
        e
        for e in ledger.events(type=Event.READ, stream=event["stream"])
        if e["payload"]["kind"] == "forward"
        and e["payload"]["batch"] == event["id"]
        and e["payload"]["evaluation"] == evaluation.id
    ]
    if not seen:
        ledger.append(
            Event.READ,
            event["stream"],
            batch.name,
            {
                "kind": "forward",
                "batch": event["id"],
                "name": batch.name,
                "evaluation": evaluation.id,
                "deciding": batch.deciding,
                "labels": list(found.labels),
                "days": list(found.days),
                "gain": _effect_out(found.gain),
                "before": _out(found.before),
                "outcome": result.read.outcome,
            },
        )
    return found


def forwarded(ledger: Ledger, batch: Batch) -> Forward | None:
    """The newest forward read a batch has on record, or None when it has none.

    It reads no score and writes nothing, so a report can print it; ``forward``
    is the call that looks at new windows and records what it finds.

    Raises
    ------
    Refused
        When the batch is not registered.
    """
    event = _registered(ledger, batch)
    seen = [
        e["payload"]
        for e in ledger.events(type=Event.READ, stream=event["stream"])
        if e["payload"]["kind"] == "forward" and e["payload"]["batch"] == event["id"]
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


def carried(ledger: Ledger, earlier: Batch, later: Batch) -> tuple[Carried, ...]:
    """Each factor two read batches share, with its effect in both.

    When a recipe is established the reference moves to it and the next design is
    centred there. An effect measured around the old reference is expected to hold
    around the new one; this reads whether it did. A numeric factor is compared as
    a slope per unit of its field, since its levels moved with the reference. A
    categorical option is compared when its level is the same in both.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    earlier, later : Batch
        Two batches of one backbone, both read.

    Returns
    -------
    tuple[Carried, ...]
        One row per numeric factor and per shared option, over the windows both
        batches read; empty when they share no factor or fewer than two windows.

    Raises
    ------
    Refused
        When a batch is not registered or not read.
    """
    events = [_registered(ledger, earlier), _registered(ledger, later)]
    found = [recorded(ledger, earlier), recorded(ledger, later)]
    if found[0] is None or found[1] is None:
        raise Refused(
            f"carried compares two batches that were read; {earlier.name} or "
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


def run_scores(ledger: Ledger, batch: Batch) -> list[dict[int, dict[str, Any]]]:
    """Per row of a read batch's design, each seed's score event: what a
    description of the batch is built from.

    Raises
    ------
    Refused
        When the batch is not registered, or was not read: its scores are
        described after the one read, not looked at before it.
    """
    event = _registered(ledger, batch)
    if recorded(ledger, batch) is None:
        raise Refused(
            f"batch {batch.name} was not read; its runs are described after the "
            "read, by the rule it registered"
        )
    runs = event["payload"]["runs"]
    held = [p for run in runs for p in run["seeds"].values()]
    scored = _scores(ledger, event["payload"]["evaluation"], held)
    return [{int(seed): scored[p] for seed, p in run["seeds"].items()} for run in runs]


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
        The backbone.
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
        When the status is unknown, the text is blank, or no batch on the backbone
        registered the factor.
    """
    backbone = _backbone(ledger, _resolved(ledger, evaluation))
    events = ledger.events(type=Event.FACTOR, stream=backbone, key=factor)
    if status not in Status.ALL or not text.strip() or not events:
        raise Refused(
            f"settle takes a factor registered on evaluation {backbone}, a status "
            f"among {Status.ALL} and a reason; got {factor!r}, {status!r}"
        )
    payload = {**events[-1]["payload"], "status": status, "text": text, "batch": None}
    return ledger.append(Event.FACTOR, backbone, factor, payload)


def looks(ledger: Ledger, evaluation: Evaluation) -> list[dict[str, Any]]:
    """The batch reads a backbone's days have had, oldest first: per read the batch,
    when, its bar and its outcome.
    """
    backbone = _backbone(ledger, _resolved(ledger, evaluation))
    return [
        {
            "batch": e["payload"]["name"],
            "at": e["at"],
            "actor": e["actor"],
            "bar": e["payload"]["bar"],
            "outcome": e["payload"]["outcome"],
        }
        for e in _reads(ledger, backbone)
    ]


def seed_spread(seed_sd: float, batch: Batch) -> float:
    """The spread of an effect across windows that seed noise alone would give: a
    floor for ``Batch.spread`` when no earlier batch has measured it.

    A numeric factor's effect is half the difference of two means of half the
    factorial runs each. Effects also vary between windows for real, which this
    leaves out, so the power it buys is an upper bound.

    Parameters
    ----------
    seed_sd : float
        The standard deviation between seeds of one run in one window, as
        ``BatchRead.seed_sd`` reports or as replicates of the reference show.
    batch : Batch
        The batch about to be registered, for its runs and seeds.

    Returns
    -------
    float
        The floor, for the factor kind with the larger one.
    """
    layout = batch.layout
    runs = len(layout.signs)
    seeds = max(len(batch.seeds), 1) if batch.seeded else 1
    numeric = seed_sd / np.sqrt(runs * seeds)
    least = min(
        (
            int((layout.factorial[:, j] == code).sum())
            for j, f in enumerate(batch.factors)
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
    """The id a study's record is kept under: the evaluation on the oldest dataset
    its dataset extends, so appended rows keep the batches, the factors and the
    count of reads.
    """
    chain = lineage(ledger, evaluation.dataset_id)
    root = chain[0][0] if chain else evaluation.dataset_id
    return dataclasses.replace(evaluation, dataset_id=root).id


def _refuse_declaration(batch: Batch):
    for factor in batch.factors:
        sides = (factor.low is not None) + (factor.high is not None)
        if sides == 1 or (sides and factor.options) or not (sides or factor.options):
            raise Refused(
                f"factor {factor.name}: give low and high for a numeric factor, or "
                "options for a categorical one"
            )
        moved = [
            sorted(changes(batch.reference, v))
            for code in factor.codes
            if (v := factor.variant(code)) is not None
        ]
        if not all(moved):
            raise Refused(
                f"factor {factor.name}: a level declares nothing the reference "
                "does not; a variant is the reference with something replaced"
            )
        if factor.numeric and moved[0] != moved[1]:
            raise Refused(
                f"factor {factor.name}: low moves {moved[0]} and high moves "
                f"{moved[1]}; a numeric factor moves the same fields both ways"
            )
    names = tuple(f.name for f in batch.factors)
    if batch.layout.factors != names:
        raise Refused(
            f"batch {batch.name}: the design is over {batch.layout.factors}, the "
            f"batch's factors are {names}"
        )
    columns = [f.column for f in batch.factors]
    if list(batch.layout.columns) != columns:
        raise Refused(
            f"batch {batch.name}: the design's factors differ in kind or options "
            "from the batch's"
        )
    if batch.deciding not in batch.evaluation.scorer.directions:
        raise Refused(
            f"batch {batch.name}: the deciding metric {batch.deciding!r} has no "
            f"direction in the scorer's: {sorted(batch.evaluation.scorer.directions)}"
        )
    if batch.seeded is None and (batch.seeds or batch.reference_seeds):
        raise Refused(
            f"batch {batch.name}: seeds need seeded(pipeline, seed), which declares "
            "a replicate"
        )
    if not batch.effects:
        raise Refused(
            f"batch {batch.name}: name the effect sizes worth finding in effects, so "
            "the power statement says what this batch can show"
        )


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


def _factor_payload(reference: Pipeline, factor: Factor) -> dict[str, Any]:
    levels = {
        str(code): _level(reference, factor.variant(code)) for code in factor.codes
    }
    fields = sorted({field for held in levels.values() for field in held})
    return {
        "name": factor.name,
        "numeric": factor.numeric,
        "whole": factor.whole,
        "because": list(factor.because),
        "fields": fields,
        "reference": {
            field: before
            for code in factor.codes
            if (v := factor.variant(code)) is not None
            for field, (before, _) in changes(reference, v).items()
        },
        "levels": levels,
    }


def _level(reference: Pipeline, variant: Pipeline | None) -> dict[str, Any]:
    """A level's absolute values: the fields the variant moves, with its values."""
    if variant is None:
        return {}
    return {field: after for field, (_, after) in changes(reference, variant).items()}


def _said(reference: Pipeline, factor: Factor, variant: Pipeline | None) -> str:
    """A level in a few characters: the value when the variant moves one field to a
    number or a short string, else the variant's name or its side.
    """
    if variant is None:
        return "reference"
    held = _level(reference, variant)
    if len(held) == 1:
        (value,) = held.values()
        if isinstance(value, (int, float)) or (
            isinstance(value, str) and len(value) <= 24 and "." not in value
        ):
            return str(value)
    if variant.name:
        return variant.name
    if factor.numeric:
        return "low" if variant is factor.low else "high"
    return f"option {factor.options.index(variant) + 1}"


def _register_factor(ledger: Ledger, backbone: str, batch: Batch, factor: Factor):
    payload = _factor_payload(batch.reference, factor)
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
            "text": batch.question,
            "batch": batch.name,
            "tried": len(tried),
        },
    )


def _batches(ledger: Ledger, backbone: str) -> list[dict[str, Any]]:
    return ledger.events(type=Event.BATCH, stream=backbone)


def _reads(ledger: Ledger, backbone: str) -> list[dict[str, Any]]:
    """The batch reads on a backbone, oldest first; a forward read is not one."""
    events = ledger.events(type=Event.READ, stream=backbone)
    return [e for e in events if e["payload"]["kind"] == "batch"]


def _anchor_scores(
    ledger: Ledger,
    evaluation: str,
    earlier: list[dict[str, Any]],
    listed: Sequence[Pipeline],
) -> dict[str, dict[str, Any]]:
    """Per anchor that has one, its latest score under the batch's evaluation or,
    failing that, under the newest earlier batch's that scored it.
    """
    ids = [p.id for p in listed]
    out: dict[str, dict[str, Any]] = {}
    held = [evaluation, *(e["payload"]["evaluation"] for e in reversed(earlier))]
    for candidate in dict.fromkeys(held):
        for pipeline, score in _scores(ledger, candidate, ids).items():
            out.setdefault(pipeline, score)
    return out


def _registered(ledger: Ledger, batch: Batch) -> dict[str, Any]:
    backbone = _backbone(ledger, _resolved(ledger, batch.evaluation))
    found = ledger.events(type=Event.BATCH, stream=backbone, key=batch.name)
    if not found:
        raise Refused(
            f"batch {batch.name} is not registered on evaluation {backbone}; "
            "register it before its runs are scored"
        )
    event = found[-1]
    held, now = _committed(event["payload"]), _declared(batch)
    changed = [part for part in now if held[part] != now[part]]
    if changed:
        raise Refused(
            f"batch {batch.name} declares other {', '.join(changed)} than it "
            "registered. A registered batch does not change; register the new one "
            "under a new name"
        )
    return event


def _declared(batch: Batch) -> dict[str, Any]:
    """What a batch commits to at registration, by part, from its declaration
    alone: the parts a read, a report or a power statement takes from the batch.
    """
    layout = batch.layout
    return {
        "question": batch.question,
        "reference": batch.reference.id,
        "factors": [_factor_payload(batch.reference, f) for f in batch.factors],
        "design": [layout.levels.tolist(), layout.reference],
        "runs": [
            {str(seed): p.id for seed, p in row.items()} for row in batch.replicates
        ],
        "anchors": [p.id for p in batch.anchors],
        "deciding response": batch.deciding,
        "responses": [dataclasses.asdict(r) for r in batch.responses],
        "rule": dataclasses.asdict(batch.rule),
        "power inputs": [
            float(batch.spread),
            float(batch.persistence),
            int(batch.real),
            [float(e) for e in batch.effects],
        ],
    }


def _committed(payload: dict[str, Any]) -> dict[str, Any]:
    """The same parts as ``_declared``, from a registration's payload. The power
    table's first row is the case with nothing true, which no batch declares.
    """
    power = payload["power"]
    return {
        "question": payload["question"],
        "reference": payload["reference"],
        "factors": payload["factors"],
        "design": [payload["design"]["levels"], payload["design"]["reference"]],
        "runs": [run["seeds"] for run in payload["runs"]],
        "anchors": [anchor["pipeline"] for anchor in payload["anchors"]],
        "deciding response": payload["deciding"],
        "responses": payload["responses"],
        "rule": payload["rule"],
        "power inputs": [
            float(power["spread"]),
            float(power["persistence"]),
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
    batch: Batch, scored: dict[str, dict[str, Any]], rows: list[list[str]]
) -> list[str]:
    """The responses to read, the deciding one first."""
    held = list(scored[rows[0][0]]["payload"]["folds"][0]["metrics"])
    named = [r.metric for r in batch.responses] or held
    unknown = [m for m in (batch.deciding, *named) if m not in held]
    if unknown:
        raise Refused(
            f"batch {batch.name}: responses {unknown} are not among the scorer's "
            f"metrics {held}"
        )
    return list(dict.fromkeys((batch.deciding, *named)))


def _table(
    scored: dict[str, dict[str, Any]],
    rows: list[list[str]],
    metric: str,
    labels: Sequence[str],
    name: str,
) -> np.ndarray:
    """A metric per run, seed and window: ``(runs, seeds, windows)``, NaN where a
    run has fewer seeds than the most.
    """
    width = max(len(row) for row in rows)
    out = np.full((len(rows), width, len(labels)), np.nan)
    for i, row in enumerate(rows):
        for j, pipeline in enumerate(row):
            folds = scored[pipeline]["payload"]["folds"]
            if [f["label"] for f in folds] != list(labels):
                raise Refused(
                    f"batch {name}: a run's score has windows "
                    f"{[f['label'] for f in folds]}, the batch registered "
                    f"{list(labels)}"
                )
            out[i, j] = [f["metrics"][metric] for f in folds]
    return out


def _gain(
    ledger: Ledger,
    batch: Batch,
    result: BatchRead,
    evaluation: str,
    labels: Sequence[str],
) -> np.ndarray | None:
    """The nominated combination's deciding response less the reference's in each
    window of an evaluation, signed so that positive is better; None while either
    has a seed without a score there.
    """
    chosen = [p.id for p in batch.nominated(result.read.chosen).values()]
    reference = [p.id for p in batch.replicates[batch.layout.reference].values()]
    scored = _scores(ledger, evaluation, chosen + reference)
    if any(p not in scored for p in chosen + reference):
        return None
    table = _table(scored, [chosen, reference], batch.deciding, labels, batch.name)
    means = _seed_mean(table)
    directions = batch.evaluation.scorer.directions
    sign = -1 if directions.get(batch.deciding) == "min" else 1
    return sign * (means[0] - means[1])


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


def _shared_levels(
    first: dict[str, Any], second: dict[str, Any]
) -> list[tuple[str, str, tuple[float, float], tuple[int, int]]]:
    """What two registrations of one factor can be compared on: per comparison its
    level, its unit, each batch's divisor and each batch's level index.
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
    high, centre = factor["levels"]["1"].get(field), factor["reference"].get(field)
    numbers = all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in (high, centre)
    )
    return float(high - centre) if numbers and high != centre else None


def _seed_mean(table: np.ndarray) -> np.ndarray:
    """A run's response per window as the mean over the seeds it has."""
    return np.nanmean(table, axis=1)


def _seed_sd(table: np.ndarray) -> float | None:
    """The pooled standard deviation between seeds of one run in one window."""
    values = table
    counts = (~np.isnan(values)).sum(axis=1)
    if (counts < 2).all():
        return None
    with np.errstate(invalid="ignore"):
        variance = np.nanvar(values, axis=1, ddof=1)
    return float(np.sqrt(np.nanmean(variance[counts >= 2])))


def _copies(
    ledger: Ledger, scored: dict[str, dict[str, Any]], runs: list[dict[str, Any]]
) -> tuple[str, ...]:
    """The runs whose seeds all predict the same bytes in every fold."""
    out = []
    for run in runs:
        pipelines = list(run["seeds"].values())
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
            out.append(run["name"] or pipelines[0])
    return tuple(out)


def _packed(result: BatchRead, rule: Rule) -> dict[str, Any]:
    """A read as the JSON its event holds; an infinite value is stored as text,
    since the log stores a non-finite float as null.
    """
    held = result.read
    return {
        "kind": "batch",
        "bar": rule.bar,
        "outcome": held.outcome,
        "batch": result.batch,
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
        "seed_sd": result.seed_sd,
        "levels": result.levels,
        "combination": result.combination,
    }


def _unpacked(event: dict[str, Any]) -> BatchRead:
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
    return BatchRead(
        batch=body["batch"],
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
        combination=body["combination"],
        at=event["at"],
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
