"""Stages: a design registered before its treatments, read once, on one growing record.

A study works on one backbone, an evaluation: a dataset, its walk-forward windows and
its scorer. Everything tried on it is a factor with named levels, and every set of
treatments is a stage. A stage is registered before any of its treatments is scored: its
question, its design, the response that decides, the rule of the read and what that
rule can detect. ``lab run`` then fits and scores its pipelines like any others, and
``read`` reads them once, by the registered rule.

The record is the ledger's own. A treatment is a pipeline, so its absolute levels are
its declared fields (a depth of 6, not "high"), and coding against a reference happens
when a stage is read. Three event types are added: ``factor_registered``,
``stage_registered`` and ``read_recorded``. Looking at scores before the read is not
prevented; reads are counted and the count is reported.

Examples
--------
>>> stage = Stage(  # doctest: +SKIP
...     name="screen", question="does any capacity knob help?",
...     evaluation=walk_forward, reference=ridge,
...     factors=(Factor("alpha", low=ridge_low, high=ridge_high),
...              Factor("lagged", options=(ridge_lagged,))),
...     deciding="pnl", spread=0.4, effects=(0.3, 0.6))
>>> register(ledger, stage)  # doctest: +SKIP
>>> result = read(ledger, stage)  # after lab run  # doctest: +SKIP
>>> result.read.outcome  # doctest: +SKIP
'nominated on all days'
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from ml_lab import analytics, identity, reads
from ml_lab.dataset import lineage, load, resolve
from ml_lab.declarations import nested
from ml_lab.designs import Column, Design, fraction
from ml_lab.experiment import Evaluation, Pipeline, changes, merge
from ml_lab.ledger import Event, Ledger, Refused, note
from ml_lab.reads import PERSISTENT, Components, Effect, Grid, Power, Read, Rule
from ml_lab.splits import Holdout
from ml_lab.terms import MAIN


class Status:
    """What the record says about a factor."""

    OPEN = "open"
    REFERENCE = "settled at reference"
    ALTERNATIVE = "settled at alternative"
    UNREADABLE = "not readable in this backbone"
    ALL = (OPEN, REFERENCE, ALTERNATIVE, UNREADABLE)


class Anchored:
    """How an anchor compares with the score it had when the stage was registered."""

    PENDING = "not refitted"
    REPRODUCED = "reproduced"
    DIFFERS = "differs"


@dataclasses.dataclass(frozen=True)
class Factor:
    """One thing a study varies, as variants of the reference pipeline.

    A numeric factor has the reference at its centre and a level on each side. It
    is declared by the params field it moves, with the centre and the step, so
    that a pipeline can be built at any level: the axial treatments of a response
    surface, or a design centred somewhere new. A categorical factor has the
    reference at its default level and one to three options. A variant is the
    reference with something replaced, as ``merge`` takes it, so a level's
    absolute values are the fields the variant declares.

    Attributes
    ----------
    name : str
        The factor's name on the record.
    field : str | None
        The field of the reference's params a numeric factor moves.
    centre : float | None
        The value at the reference, which the reference's params must hold.
    step : float | None
        The distance from the centre to the low and the high level; with a log
        scale, the ratio between them, above 1.
    scale : str
        ``"linear"``: a level is ``centre + steps * step``. ``"log"``: it is
        ``centre * step ** steps``.
    integer : bool
        Whether every level must be a whole number; one that is not is refused.
    axial : float
        How many steps from the centre the axial treatments sit. At 1 they are the
        low and high levels, which keeps a bounded factor inside its range.
    at : Callable[[float], Pipeline] | None
        In place of ``field``, a function from a value to the pipeline at it, for
        a factor that moves several fields; ``at(centre)`` must be the reference.
    grid : bool
        Whether a level index counts steps from the centre, any whole number of
        them, in place of the low, high and axial levels: a factor of a grid,
        which ``ml_lab.designs.listed`` and ``grid`` lay out.
    scorer_field : str | None
        In place of ``field``, the field of the evaluation's ``scorer_params`` the
        factor moves: a rule of the scorer, not of the pipeline. The pipeline is
        the same at every level, so its fits are shared and only the score is
        computed again. The evaluation's scorer params hold the centre.
    low, high : Pipeline | None
        A numeric factor given as its two variants. It has no other level, so it
        serves a stage with no axial treatments.
    options : tuple[Pipeline, ...]
        A categorical factor's alternatives to the reference level.
    whole : bool
        Whether the factor is expensive to change: the rest of the design is
        repeated inside each of its levels, so a cached level serves a whole plot.
    because : tuple[str, ...]
        The stages whose reads put the factor on the list, by name. A factor
        chosen after looking at the same days was chosen by those days.
    """

    name: str
    low: Pipeline | None = None
    high: Pipeline | None = None
    options: tuple[Pipeline, ...] = ()
    whole: bool = False
    because: tuple[str, ...] = ()
    field: str | None = None
    centre: float | None = None
    step: float | None = None
    scale: str = "linear"
    integer: bool = False
    axial: float = 1.0
    at: Callable[[float], Pipeline] | None = None
    scorer_field: str | None = None
    grid: bool = False

    @property
    def scorer(self) -> bool:
        """Whether the factor moves the scorer's params and leaves the pipeline."""
        return self.scorer_field is not None

    @property
    def stepped(self) -> bool:
        """Whether the factor is declared by a centre and a step."""
        return self.step is not None

    @property
    def numeric(self) -> bool:
        return self.stepped or self.low is not None or self.high is not None

    @property
    def column(self) -> Column:
        return Column(
            self.name,
            self.numeric,
            max(len(self.options), 1),
            self.whole,
            self.axial if self.stepped and not self.grid else 1.0,
            self.grid,
        )

    @property
    def codes(self) -> tuple[int, ...]:
        """The level indices beside the reference's 0."""
        return (-1, 1) if self.numeric else tuple(range(1, len(self.options) + 1))

    def value(self, level: int) -> float | int:
        """A stepped factor's value at a level index: -1 and 1 a step from the
        centre, -2 and 2 its axial treatments; for a grid's factor, the index is
        the count of steps.

        Raises
        ------
        Refused
            When the factor is not stepped, or is an integer factor and the value
            is not a whole number.
        """
        if self.centre is None or self.step is None:
            raise Refused(
                f"factor {self.name} has a level only where it was given a "
                "pipeline; declare it with field, centre and step to build others"
            )
        steps = float(level)
        if abs(level) == 2 and not self.grid:
            steps = float(np.sign(level) * self.axial)
        if self.scale == "log":
            value = self.centre * self.step**steps
        else:
            value = self.centre + steps * self.step
        value = float(f"{value:.12g}")
        if abs(value) < 1e-12 * max(abs(self.centre), abs(self.step)):
            value = 0.0
        if not self.integer:
            return value
        if abs(value - round(value)) > 1e-9:
            raise Refused(
                f"factor {self.name}: level {level} is {value:g}, not a whole "
                "number; choose a centre, a step and an axial distance that land "
                "on whole numbers"
            )
        return round(value)

    def variant(self, level: int, reference: Pipeline | None = None) -> Pipeline | None:
        """The variant at a level index; None at the reference and at every level
        of a scorer's factor, which leaves the pipeline. A stepped factor builds
        it from ``reference``.
        """
        if level == 0 or self.scorer:
            return None
        if self.stepped:
            value = self.value(level)
            if self.at is not None:
                built = self.at(value)
                same = built.name if reference is None else reference.name
                if built.name in ("", same):
                    return built.named(f"{value:g}")
                return built
            if reference is None or self.field is None:
                raise Refused(
                    f"factor {self.name}: a level is built from the reference "
                    "pipeline and the field it moves"
                )
            return reference.with_params(**{self.field: value})
        if self.numeric:
            if abs(level) != 1:
                raise Refused(
                    f"factor {self.name} was given as two pipelines and has no "
                    f"level {level}; declare it with field, centre and step"
                )
            return self.low if level < 0 else self.high
        return self.options[level - 1]

    def evaluated(self, level: int, evaluation: Evaluation) -> Evaluation:
        """The evaluation at a level index: its scorer params with the factor's
        field at the level's value. The evaluation itself at the reference and for
        a factor of the pipeline.
        """
        if level == 0 or self.scorer_field is None:
            return evaluation
        params = evaluation.scorer_params
        if not dataclasses.is_dataclass(params) or isinstance(params, type):
            raise Refused(
                f"factor {self.name}: the evaluation's scorer_params are "
                f"{type(params).__name__}, and a scorer's factor moves a field of a "
                "dataclass"
            )
        moved = dataclasses.replace(params, **{self.scorer_field: self.value(level)})
        return dataclasses.replace(evaluation, scorer_params=moved)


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
        Whether the comparison's own rules hold it equal across treatments, as an
        activity rate matched between models is. Such a response cannot respond,
        so it is shown and left out of the count of clear cells; score the treatments
        under a second, unmatched evaluation to read it.
    """

    metric: str
    description: str = ""
    fixed: bool = False


@dataclasses.dataclass(frozen=True)
class Stage:
    """A set of treatments and how they will be read, declared before any is scored.

    Attributes
    ----------
    name : str
        The stage's name on the backbone.
    question : str
        What the stage is run to answer.
    evaluation : Evaluation
        The evaluation the treatments are scored under; its folds are the blocks.
        A study's record is kept by those folds, whatever the scorer.
    reference : Pipeline
        The reference recipe the design is centred on.
    factors : tuple[Factor, ...]
        The factors varied.
    deciding : str
        The one metric that decides; every other response is description.
    effects : tuple[float, ...]
        The true effect sizes the power statement is made for.
    spread : float | None
        The standard deviation of a factor's effect across windows that the power
        statement assumes. None carries it from the last read on these windows:
        that read's components, at this stage's seeds and design. A study's first
        stage names it, from ``seed_spread`` of the reference's replicates, which
        is a floor, or from a guess.
    rule : Rule
        The rule of the read.
    size : int | None
        The factorial treatments of the cheap factors; the full factorial when None.
    design : Design | None
        The design, when it augments an earlier stage's (``fold_over``,
        ``add_factor``); laid out by ``fraction`` when None.
    seeds : tuple[int, ...]
        The replicates of every treatment; none without ``seeded``.
    reference_seeds : tuple[int, ...]
        The replicates of the reference, ``seeds`` when empty.
    seeded : Callable | None
        ``seeded(pipeline, seed) -> pipeline``, how a replicate is declared.
    responses : tuple[Response, ...]
        The responses described; every metric the scorer returns when empty.
    anchors : tuple[Pipeline, ...]
        Earlier treatments the stage fits again. Registering the stage retracts their
        fits, so its run refits them, and each must reproduce its earlier
        predictions byte for byte before the stage is read.
    persistence : float | None
        The correlation of an effect between adjacent windows the power statement
        assumes. None carries it from the last read on these windows, and is zero
        for a study's first stage.
    correlation : float | None
        The correlation between two factors' effects across windows the power
        statement assumes, carried or zero in the same way.
    real : int
        How many factors the power statement gives a true effect.
    terms : str
        The terms of the model the read fits in each block, as
        ``ml_lab.terms.model`` takes them: ``"main"`` for a screen,
        ``"interactions"`` to add every two-factor interaction, ``"quadratic"`` to
        add the squared term of every numeric factor.
    exploratory : bool
        Whether the stage explores and decides nothing. It may be registered
        again with treatments added and read again, each read counted as a look
        at its folds. It is allowed only where it fits nothing: every pipeline
        has its fits on these folds, so a treatment costs a score. What it
        suggests is chosen on these folds and tested by none of them: it enters
        a deciding stage as a treatment, and that stage's check on later windows
        or held-back rows tests it.
    """

    name: str
    question: str
    evaluation: Evaluation
    reference: Pipeline
    factors: tuple[Factor, ...]
    deciding: str
    effects: tuple[float, ...]
    spread: float | None = None
    rule: Rule = Rule()
    size: int | None = None
    design: Design | None = None
    seeds: tuple[int, ...] = ()
    reference_seeds: tuple[int, ...] = ()
    seeded: Callable[[Pipeline, int], Pipeline] | None = None
    responses: tuple[Response, ...] = ()
    anchors: tuple[Pipeline, ...] = ()
    persistence: float | None = None
    real: int = 1
    terms: str = MAIN
    correlation: float | None = None
    exploratory: bool = False

    @property
    def layout(self) -> Design:
        """The design: the one given, or a fraction of the factors."""
        if self.design is not None:
            return self.design
        return fraction([f.column for f in self.factors], self.size)

    @property
    def treatments(self) -> list[Pipeline]:
        """One pipeline per row of the design's levels, before seeding."""
        return [self.treatment(row) for row in self.layout.levels.tolist()]

    @property
    def replicates(self) -> list[dict[int, Pipeline]]:
        """Per row of the design's levels, its pipelines by seed; one under seed 0
        when the stage is not seeded.
        """
        layout = self.layout
        out = []
        for i, pipeline in enumerate(self.treatments):
            seeds = self.seeds
            if i == layout.reference and self.reference_seeds:
                seeds = self.reference_seeds
            out.append(self._seeded(pipeline, seeds))
        return out

    @property
    def pipelines(self) -> list[Pipeline]:
        """Every pipeline of the stage, each id once: the treatments, then the anchors.
        A study module hands this to ``lab run`` as its ``pipelines``.
        """
        listed = [p for row in self.replicates for p in row.values()]
        listed += list(self.anchors)
        return list({p.id: p for p in listed}.values())

    def treatment(self, levels: Sequence[int]) -> Pipeline:
        """The reference moved to the given level index of each factor."""
        moved = [
            (factor, int(level))
            for factor, level in zip(self.factors, levels, strict=True)
            if level and not factor.scorer
        ]
        if not moved:
            return self.reference
        variants = [
            v
            for f, level in moved
            if (v := f.variant(level, self.reference)) is not None
        ]
        label = ",".join(f"{f.name}={self.said(f, level)}" for f, level in moved)
        base = self.reference.name or "reference"
        return merge(self.reference, *variants, name=f"{base}[{label}]")

    def scoring(self, levels: Sequence[int]) -> Evaluation:
        """The evaluation a treatment is scored under: the stage's, with the
        scorer's params moved to the given level index of each scorer's factor.
        """
        out = self.evaluation
        moved = []
        for factor, level in zip(self.factors, levels, strict=True):
            if factor.scorer and level:
                out = factor.evaluated(int(level), out)
                moved.append(f"{factor.name}={self.said(factor, int(level))}")
        if not moved:
            return self.evaluation
        base = self.evaluation.name or "evaluation"
        return dataclasses.replace(out, name=f"{base}[{','.join(moved)}]")

    def said(self, factor: Factor, level: int) -> str:
        """A factor's level in a few characters, as the record names it."""
        if factor.scorer:
            return f"{factor.value(level):g}" if level else "reference"
        return _said(self.reference, factor, factor.variant(level, self.reference))

    def label(self, levels: Sequence[int]) -> str:
        """A treatment's name: its pipeline's, and after ``@`` the scorer's levels
        that differ from the stage's evaluation.
        """
        name = self.treatment(levels).name
        moved = ",".join(
            f"{f.name}={self.said(f, int(level))}"
            for f, level in zip(self.factors, levels, strict=True)
            if f.scorer and level
        )
        return f"{name}@{moved}" if moved else name

    @property
    def scored(self) -> bool:
        """Whether a factor of the stage moves the scorer's params."""
        return any(f.scorer for f in self.factors)

    @property
    def crossed(self) -> bool:
        """Whether the stage holds factors of the pipeline and of the scorer."""
        return self.scored and any(not f.scorer for f in self.factors)

    @property
    def scorings(self) -> list[Evaluation]:
        """The evaluation of each row of the design's levels."""
        return [self.scoring(row) for row in self.layout.levels.tolist()]

    @property
    def evaluations(self) -> list[Evaluation]:
        """Every evaluation of the stage, each once, the stage's own first. A study
        module hands this to ``lab run`` as its ``evaluations``.
        """
        listed = [self.evaluation, *self.scorings]
        return list({scoring_id(e): e for e in listed}.values())

    def under(self, evaluation: Evaluation) -> list[Pipeline]:
        """The pipelines the stage scores under one of its evaluations, each id
        once: the treatments of that scorer setting, and under the stage's own
        evaluation the anchors too.
        """
        wanted = scoring_id(evaluation)
        listed = [
            p
            for row, scoring in zip(self.replicates, self.scorings, strict=True)
            if scoring_id(scoring) == wanted
            for p in row.values()
        ]
        if wanted == scoring_id(self.evaluation):
            listed += list(self.anchors)
        return list({p.id: p for p in listed}.values())

    def nominated(self, chosen: dict[str, int]) -> dict[int, Pipeline]:
        """The nominated treatment's pipelines by seed, to fit when the design
        did not run it.
        """
        pipeline = self.treatment([chosen[f.name] for f in self.factors])
        return self._seeded(pipeline, self.seeds)

    def nominated_under(self, chosen: dict[str, int]) -> Evaluation:
        """The evaluation the nominated treatment is scored under."""
        return self.scoring([chosen[f.name] for f in self.factors])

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
    scoring : str
        The evaluation id the nominated treatment is scored under: the stage's
        own unless a scorer's factor moved.
    means : tuple[Effect, ...]
        For each factor with more than three levels, each level's response less
        the reference level's, averaged over the treatments run at each: what
        the fitted terms are checked against where an effect levels off.
    ahead : tuple[str, ...]
        The treatments fitted with a declared preparation that read rows outside
        a fit's train rows, each with the rows it read: their scores are not out
        of sample for what that preparation learned.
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
    scoring: str = ""
    scorer_code: str | None = None
    means: tuple[Effect, ...] = ()
    exploratory: bool = False
    reads: int = 1
    suggested: str = ""
    ahead: tuple[str, ...] = ()


_POWER: dict[tuple[Any, ...], tuple[Power, ...]] = {}
"""Power tables already simulated in this process, by everything they depend on:
the simulation is seeded, so the same inputs give the same table.
"""
FOLDS = (5, 10, 20)
SPLITS = 200
"""The most ways the reference's seeds are split in two by ``same_recipe``."""
"""The fold counts a stage without a clock is shown its power at."""
HELD_BACK = "held-back"
EXPLORED = "explored: the rule would nominate"
EXPLORED_NOTHING = "explored: the rule would not nominate"
TAIL_DRAWS = 25
"""The resamples a held-back check keeps in each tail of its interval, at least."""
PESSIMISTIC = 0.3
"""The persistence and the correlation a stage's second power table takes when the
first assumed them to be zero.
"""


# Public Functions ===================================================================


def scoring_id(evaluation: Evaluation) -> str:
    """An evaluation's id but for its dataset: what tells one scorer setting from
    another, whichever dataset selector each holds.
    """
    return dataclasses.replace(evaluation, dataset_id="").id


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
    names = [stage.label(row) for row in levels]
    scorings = [
        dataclasses.replace(e, dataset_id=evaluation.dataset_id) for e in stage.scorings
    ]
    known = {
        (treatment.get("scoring", event["payload"].get("scoring")), pipeline)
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
                "said": {
                    f.name: stage.said(f, int(code))
                    for f, code in zip(stage.factors, levels[i], strict=True)
                },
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
    treatment = stage.treatment([result.chosen[f.name] for f in stage.factors])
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
        levels={f.name: stage.said(f, result.chosen[f.name]) for f in stage.factors},
        treatment=treatment.id,
        components=(
            None
            if missing or stage.crossed
            else _components(layout, tables[stage.deciding], stage.terms)
        ),
        missing=missing,
        scoring=dataclasses.replace(
            stage.nominated_under(result.chosen), dataset_id=_on(ledger, evaluation)
        ).id,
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
        suggested=scoring_id(stage.nominated_under(result.chosen)),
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
            arrays, fold_rows = analytics._stored(ledger, score["id"])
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
    reference = stage.reference
    variants = {code: factor.variant(code, reference) for code in _codes(stage, factor)}
    levels = {str(code): _level(reference, v) for code, v in variants.items()}
    before = {
        field: before
        for v in variants.values()
        if v is not None
        for field, (before, _) in changes(reference, v).items()
    }
    if factor.scorer:
        place = f"scorer_params.{factor.scorer_field}"
        levels = {str(code): {place: factor.value(code)} for code in variants}
        before = {place: factor.value(0)}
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


def _refuse_exploratory(stage: Stage, what: str):
    if stage.exploratory:
        raise Refused(
            f"stage {stage.name} is exploratory and has no nomination for {what} "
            "to test. Carry what it suggests into a deciding stage, as a treatment "
            "beside the reference; that stage's check tests it"
        )


def _identities(stage: Stage) -> list[tuple[str, tuple[tuple[str, str], ...]]]:
    """Per treatment of a stage, what tells it from another: its scorer setting
    and its pipeline per seed.
    """
    return [
        (scoring_id(scoring), tuple(sorted((str(s), p.id) for s, p in row.items())))
        for scoring, row in zip(stage.scorings, stage.replicates, strict=True)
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
    if not (stage.exploratory and payload.get("exploratory")):
        return False
    was, now = _committed(payload), _declared(stage)
    grows = ("factors", "design", "treatments")
    if any(was[part] != now[part] for part in now if part not in grows):
        return False
    before = {
        (t.get("scoring"), tuple(sorted(t["seeds"].items())))
        for t in payload["treatments"]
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
        if event["payload"].get("exploratory"):
            last[event["payload"]["name"]] = event["payload"]
    reference = (scoring_id(stage.evaluation), stage.reference.id)
    held = {
        (scoring_id(scoring), pipeline.id)
        for scoring, pipeline in zip(stage.scorings, stage.treatments, strict=True)
    }
    named = {name for factor in stage.factors for name in factor.because}
    out = []
    for name, read in last.items():
        key = (read["suggested"], read["treatment"])
        moved = any(read["read"]["chosen"].values())
        if moved and key == reference:
            out.append({"stage": name, "as": "reference"})
        elif moved and key in held:
            out.append({"stage": name, "as": "treatment"})
        elif name in named:
            out.append({"stage": name, "as": "factor"})
    return out


def _keys(payload: dict[str, Any]) -> list[list[tuple[str, str]]]:
    """Per treatment of a registration, each seed's score key: the evaluation the
    treatment is scored under and the seed's pipeline.
    """
    return [
        [
            (treatment.get("evaluation", payload["evaluation"]), pipeline)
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


def _check_under(stage: Stage, result: StageRead, check: Evaluation) -> Evaluation:
    """The held-back evaluation the nominated treatment is scored under: the
    check's own, with the scorer's params of the nomination.
    """
    ours = stage.nominated_under(result.read.chosen)
    if scoring_id(ours) == scoring_id(stage.evaluation):
        return check
    return dataclasses.replace(
        check, scorer_params=ours.scorer_params, name=f"{check.name} of {ours.name}"
    )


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
        stage.nominated_under(result.read.chosen), dataset_id=dataset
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
) -> tuple[str, ...]:
    """Per treatment whose fits were given a declared preparation that read rows
    outside their train rows: the treatment, the preparation and its rows.
    """
    declared = any(p.prepared for held in stage.pipelines for p in nested(held))
    if not declared:
        return ()
    out = []
    for name, row in zip(names, rows, strict=True):
        ids = [scored[key]["id"] for key in row if key in scored]
        if not ids:
            continue
        marks = ", ".join("?" * len(ids))
        found = ledger.sql(
            "SELECT p.name, p.range_start, p.range_end, p.reads_target, "
            "MAX(p.outside) AS outside FROM score_fit s "
            "JOIN fit_prepared p ON p.fit = s.fit "
            f"WHERE s.score IN ({marks}) AND p.outside > 0 "
            "GROUP BY p.name, p.range_start, p.range_end, p.reads_target "
            "ORDER BY p.name",
            tuple(ids),
        )
        out += [
            f"{name}: {held['name']} read rows {held['range_start']} to "
            f"{held['range_end']}"
            + (" with their targets" if held["reads_target"] else "")
            + f", up to {held['outside']} of them outside a fit's train rows"
            for held in found
        ]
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
        "scoring": result.scoring,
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
        scoring=body.get("scoring") or body["evaluation"],
        scorer_code=body.get("scorer_code"),
        means=tuple(_effect_in(e) for e in body.get("means", [])),
        ahead=tuple(body.get("ahead", ())),
        exploratory=body.get("exploratory", False),
        reads=body.get("reads", 1),
        suggested=body.get("suggested", ""),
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
