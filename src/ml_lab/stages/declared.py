"""What a study declares: factors, a stage and the treatments of its design."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ml_lab.designs import Column, Design, fraction
from ml_lab.experiment import Evaluation, Pipeline, changes, merge
from ml_lab.ledger import Refused
from ml_lab.reads import Rule
from ml_lab.terms import MAIN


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
        """A pipeline factor's variant at a level index; None at the reference. A
        stepped factor builds it from ``reference``.
        """
        if level == 0:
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
        """A scorer factor's evaluation at a level index: the scorer's params with
        the factor's field at the level's value.
        """
        params = evaluation.scorer_params
        if (
            self.scorer_field is None
            or not dataclasses.is_dataclass(params)
            or isinstance(params, type)
        ):
            raise Refused(
                f"factor {self.name}: the evaluation's scorer_params are "
                f"{type(params).__name__}, and a scorer's factor moves a field of a "
                "dataclass"
            )
        moved = dataclasses.replace(params, **{self.scorer_field: self.value(level)})
        return dataclasses.replace(evaluation, scorer_params=moved)


@dataclasses.dataclass(frozen=True)
class Treatment:
    """A row of a design as it is run.

    Attributes
    ----------
    pipeline : Pipeline
        The reference moved to the row's level of each factor of the pipeline.
    evaluation : Evaluation
        The stage's evaluation, with the scorer's params at the row's level of
        each factor of the scorer: what the pipeline is scored under.
    said : dict[str, str]
        Each factor's level in a few characters, as the record names it.
    name : str
        The pipeline's name, and after ``@`` the scorer's levels that moved.
    """

    pipeline: Pipeline
    evaluation: Evaluation
    said: dict[str, str]
    name: str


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
    def treatments(self) -> list[Treatment]:
        """One treatment per row of the design's levels, before seeding."""
        return [self.treatment(row) for row in self.layout.levels.tolist()]

    @property
    def replicates(self) -> list[dict[int, Pipeline]]:
        """Per row of the design's levels, its pipelines by seed; one under seed 0
        when the stage is not seeded.
        """
        layout = self.layout
        out = []
        for i, treatment in enumerate(self.treatments):
            seeds = self.seeds
            if i == layout.reference and self.reference_seeds:
                seeds = self.reference_seeds
            out.append(self._seeded(treatment.pipeline, seeds))
        return out

    @property
    def pipelines(self) -> list[Pipeline]:
        """Every pipeline of the stage, each id once: the treatments, then the anchors.
        A study module hands this to ``lab run`` as its ``pipelines``.
        """
        listed = [p for row in self.replicates for p in row.values()]
        listed += list(self.anchors)
        return list({p.id: p for p in listed}.values())

    def treatment(self, levels: Sequence[int] | Mapping[str, int]) -> Treatment:
        """The reference and the stage's evaluation moved to a level index of each
        factor, given in the factors' order or by factor name. A factor of the
        pipeline moves the pipeline, one of the scorer the evaluation.
        """
        if isinstance(levels, Mapping):
            levels = [levels[f.name] for f in self.factors]
        evaluation, variants = self.evaluation, []
        said: dict[str, str] = {}
        fitted, scored = [], []
        for factor, level in zip(self.factors, map(int, levels), strict=True):
            if factor.scorer and level:
                evaluation = factor.evaluated(level, evaluation)
                said[factor.name] = f"{factor.value(level):g}"
                scored.append(f"{factor.name}={said[factor.name]}")
                continue
            variant = None if factor.scorer else factor.variant(level, self.reference)
            said[factor.name] = _said(self.reference, factor, variant)
            if variant is not None:
                variants.append(variant)
                fitted.append(f"{factor.name}={said[factor.name]}")
        pipeline = self.reference
        if variants:
            base = self.reference.name or "reference"
            pipeline = merge(
                self.reference, *variants, name=f"{base}[{','.join(fitted)}]"
            )
        if not scored:
            return Treatment(pipeline, self.evaluation, said, pipeline.name)
        moved = ",".join(scored)
        base = self.evaluation.name or "evaluation"
        evaluation = dataclasses.replace(evaluation, name=f"{base}[{moved}]")
        return Treatment(pipeline, evaluation, said, f"{pipeline.name}@{moved}")

    @property
    def scored(self) -> bool:
        """Whether a factor of the stage moves the scorer's params."""
        return any(f.scorer for f in self.factors)

    @property
    def crossed(self) -> bool:
        """Whether the stage holds factors of the pipeline and of the scorer."""
        return self.scored and any(not f.scorer for f in self.factors)

    @property
    def evaluations(self) -> list[Evaluation]:
        """Every evaluation of the stage, each once, the stage's own first. A study
        module hands this to ``lab run`` as its ``evaluations``.
        """
        listed = [self.evaluation, *(t.evaluation for t in self.treatments)]
        return list({scoring_id(e): e for e in listed}.values())

    def under(self, evaluation: Evaluation) -> list[Pipeline]:
        """The pipelines the stage scores under one of its evaluations, each id
        once: the treatments of that scorer setting, and under the stage's own
        evaluation the anchors too.
        """
        wanted = scoring_id(evaluation)
        listed = [
            p
            for row, treatment in zip(self.replicates, self.treatments, strict=True)
            if scoring_id(treatment.evaluation) == wanted
            for p in row.values()
        ]
        if wanted == scoring_id(self.evaluation):
            listed += list(self.anchors)
        return list({p.id: p for p in listed}.values())

    def nominated(self, chosen: Mapping[str, int]) -> dict[int, Pipeline]:
        """The nominated treatment's pipelines by seed, to fit when the design
        did not run it.
        """
        return self._seeded(self.treatment(chosen).pipeline, self.seeds)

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


# Public Functions ===================================================================


def scoring_id(evaluation: Evaluation) -> str:
    """An evaluation's id but for its dataset: what tells one scorer setting from
    another, whichever dataset selector each holds.
    """
    return dataclasses.replace(evaluation, dataset_id="").id


# Private Functions ==================================================================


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
