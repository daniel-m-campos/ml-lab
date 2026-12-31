"""What an experiment is made of: pipelines, the scorer and the evaluation.

An experiment module exposes ``pipelines`` and ``evaluations``; ``lab run`` reads both
by name. A pipeline's ``params``, an evaluation's ``scorer_params`` and a
``postprocess_config`` are frozen dataclasses when given. Declarations are frozen
dataclasses hashed by canonical serialization; see docs/spec.md. A function in a
declaration is any module-level function, named by its dotted path. A name is a label
and does not enter its hash; a field at its default is left out, so adding a defaulted
field keeps every id. Identity is declaration only: code changes are caught by the fit
memo, not by hashing files.

Examples
--------
>>> Pipeline(fit, predict, save, load, "arrow-arrays", params)  # doctest: +SKIP
>>> Scorer(squared_error, metrics=mean, directions={"mse": "min"})  # doctest: +SKIP
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import json
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from ml_lab import formats, identity
from ml_lab._older import older
from ml_lab.identity import Refused


@dataclasses.dataclass(frozen=True)
class Scorer:
    """``series(pred, dataset, rows, scorer_params) -> series`` with the code that
    reads its series.

    The series is ``(rows,)`` or ``(rows, c)`` with one row per scoring unit: a
    prediction, or a day for a cross-sectional metric such as a daily Sharpe. A scalar
    or an empty series is refused. ``metrics`` runs per fold and over the concatenated
    folds, and the pooled value equals the row-weighted fold mean only for a metric
    that adds over rows. It reruns on the stored series alone, so the series carries
    what it needs. Only ``series`` enters the evaluation id; ``metrics`` and
    ``directions`` are code under the memo, and each score records the directions it
    was scored under. ``series`` is a module-level function; ``metrics`` may be a
    lambda. Keep the scorer in its own module: a fit's memo covers every module its
    functions import, so a scorer beside ``fit`` refits on a scorer edit.

    Parameters
    ----------
    series : Callable
        ``series(pred, dataset, rows, scorer_params) -> series``.
    metrics : Callable
        ``metrics(series) -> dict``; applied to a copy per fold and over the
        concatenated folds.
    directions : dict[str, str]
        Metric name to ``"max"`` or ``"min"``; comparisons read it.
    columns : tuple[str, ...], optional
        Names for the series' columns, stored with the blob so it reads without the
        scorer's code; ``"0"``, ``"1"``, ... when absent. A count mismatch is refused.
    unit : str, optional
        The column of ``columns`` that is a scoring unit's key, as a number: a
        date as days, a row index. ``ml_lab.stages.series`` returns it as each
        row's ``unit``; without it a unit is known by its position in its fold.
    """

    series: Callable
    metrics: Callable = dataclasses.field(metadata={"label": True})
    directions: dict[str, str] = dataclasses.field(metadata={"label": True})
    columns: tuple[str, ...] = dataclasses.field(default=(), metadata={"label": True})
    unit: str = dataclasses.field(default="", metadata={"label": True})


TRAIN = "train"


@dataclasses.dataclass(frozen=True)
class Prepared:
    """Something a fit is given that was computed over a declared range of rows.

    A fit sees its fold's train rows and nothing else. A list of inputs chosen
    once over a long history, or bin edges fixed once over every row, reads more
    than that, and arrives as a constant in ``params`` with no record of the rows
    it saw. Declared here, the rows are on record: the object enters the fit id,
    each fit names what it was given, and ``fit_prepared`` lists whether the rows
    reach outside the fit's train rows. ``Pipeline.prepare`` is the same thing in
    short, for the commonest case.

    Parameters
    ----------
    function : Callable
        ``function(dataset, rows, params) -> object``, with ``dataset`` a
        ``FitView`` blank outside ``rows``, the segments it may read. Built once
        per function, params, dataset and rows within a run, frozen, and handed
        as ``dataset.given[name]`` to the preparations declared after it, to
        ``prepare`` and to ``fit``.
    name : str
        The key the fit reads it under.
    rows : tuple[int, int] | str
        ``"train"``: the fold's own train segments, so one is built per train
        range. A ``(start, end)`` pair of row indices: that
        range for every fold, so one is built for all of them.
    params : Any
        A frozen dataclass handed to the function.
    reads_target : bool
        Whether the function reads the target columns. Without it they are blank
        in its view; with it the range must end before the dataset's val and
        test rows.
    """

    function: Callable
    name: str
    rows: Any = TRAIN
    params: Any = None
    reads_target: bool = False


@dataclasses.dataclass(frozen=True)
class Pipeline:
    """How a training range becomes a model, a model becomes predictions, and a model
    becomes bytes.

    The slots are the three scopes of a time-ordered evaluation, not a chain of
    transforms, and a function's slot says what it may read. ``features`` has
    dataset scope: the whole dataset without its target columns, computed and stored
    once per dataset, function, code and environment. ``prepare`` and ``fit`` have
    fold scope: the prefix up to the train end with every column blank outside the
    train segments, once per train range. ``predict`` and ``postprocess`` have range
    scope: the prefix up to the end of the range they predict, with targets masked,
    once per fit and range. A function belongs in the broadest scope of what it
    reads, so a per-fold standardiser lives in ``fit`` and ``predict``, and
    composition within a scope is the object ``fit`` returns, an sklearn pipeline
    included.

    Variants are ``dataclasses.replace``: ``replace(p, postprocess=clip,
    postprocess_config=Clip(at=3.0), name="gbt_clip")`` shares every fit and raw
    prediction with ``p``, since the fit id reads ``fit_declaration`` and the raw
    prediction id excludes ``postprocess``. A params class must live in a module its
    function imports (``params`` beside ``fit``, ``predict_config`` beside
    ``predict``, ``postprocess_config`` beside ``postprocess``), so an edited default
    is caught by the memo.

    Parameters
    ----------
    fit : Callable | None
        ``fit(dataset, train, params) -> model``, with ``dataset`` a ``FitView``. A
        blend's ``fit`` may take a fourth positional parameter and then learns from
        its members: it receives their out-of-fold predictions over the train
        segments, ``splits.oof_folds`` cutting the train rows into contiguous blocks,
        each member fit on the rows outside a block, purged as the evaluation
        purges, and predicting it; every inner fit and prediction is memoized like
        the fold's own. ``fit=None`` declares a stateless blend: no
        model, no fit recorded, ``predict`` receives None as the model, and the
        predictions hash the members' fit ids; ``mean_blend`` declares one.
    predict : Callable
        ``predict(model, dataset, rows) -> predictions`` over the fold's test range.
        A blend's takes the members' predictions over the range as its fourth
        argument, and ``predict_config`` follows as the last argument when given.
    save, load : Callable | None
        ``save(model) -> bytes`` and ``load(bytes) -> model``, a round trip in
        ``format``; None only with ``fit=None``.
    format : str | None
        One of ``formats.KNOWN``; None only with ``fit=None``.
    params : Any
        A frozen dataclass handed to ``fit``; it enters the fit id.
    features : Callable | tuple[Callable, ...] | None
        ``features(dataset) -> {name: array}`` adds one column per array; a tuple
        adds each function's columns in order, every one memoized, probed and shared
        on its own, with no name collisions. The columns are read through
        ``dataset.column`` and ``dataset.matrix`` by the names in
        ``dataset.computed_columns``; a column no function reads is never loaded, so
        a learned selection lives in ``fit`` and costs only the columns it keeps.
        Their order is part of a fit's identity and of what the model sees (a
        booster samples and constrains features by position), so a reordering
        refits and may change results. A blend without its own ``features`` sees its
        members' computed columns when every member declares the same functions.
    postprocess : Callable | None
        ``postprocess(predictions, dataset, rows, postprocess_config)``, the cheap
        stateless step after ``predict``: neutralise, clip, rank.
    postprocess_config : Any
        A frozen dataclass for ``postprocess``; it enters the prediction id and not
        the fit's.
    predict_config : Any
        A frozen dataclass for ``predict`` (a rule baseline's feature and sign, a
        seeded random baseline's seed); it enters the raw prediction id and not the
        fit's, so variants share fits.
    prepare : Callable | None
        ``prepare(dataset, train) -> object``, fit-time preprocessing pipelines
        share: a binned booster dataset, an encoded matrix. It is a ``Prepared``
        in short: one over the fold's train rows that reads their targets, takes
        no params and reaches ``fit`` as ``dataset.prepared``. Built last, so it is
        given what ``prepared`` built, once per train range within a run, so
        pipelines that differ in params pay for it once. It enters the fit id
        with ``fit``'s code; a run rebuilds it. Its arrays are frozen; a fit must
        not change it.
    prepared : tuple[Prepared, ...]
        What the fit is given that was computed over declared rows, each a
        ``Prepared``: by default the fold's train rows, or one fixed range for
        every fold, which may reach past a fold's train rows and is recorded as
        doing so. Each enters the fit id, so a change of range refits.
    members : tuple[Pipeline, ...]
        A blend's members, whose fits and predictions are memoized on their own.
    name : str
        A label; it does not enter the id.
    """

    fit: Callable | None
    predict: Callable
    save: Callable | None = None
    load: Callable | None = None
    format: str | None = None
    params: Any = None
    features: Callable | tuple[Callable, ...] | None = None
    postprocess: Callable | None = None
    postprocess_config: Any = None
    predict_config: Any = None
    prepare: Callable | None = None
    members: tuple[Pipeline, ...] = ()
    name: str = dataclasses.field(default="", metadata={"label": True})
    prepared: tuple[Prepared, ...] = ()

    def __post_init__(self):
        if isinstance(self.features, tuple) and len(self.features) < 2:
            one = self.features[0] if self.features else None
            object.__setattr__(self, "features", one)

    @property
    def id(self) -> str:
        return identity.content_hash(self)

    @property
    def stateless(self) -> bool:
        """Whether the pipeline is a stateless blend: ``fit=None``, so no model."""
        return self.fit is None

    @property
    def learns_from_members(self) -> bool:
        """Whether ``fit`` receives the members' out-of-fold predictions: a blend whose
        ``fit`` takes a fourth positional parameter.
        """
        if self.fit is None or not self.members:
            return False
        return _positional(self.fit) > 3

    @property
    def feature_functions(self) -> tuple[Callable, ...]:
        """The features functions as a tuple, however declared."""
        if self.features is None:
            return ()
        return self.features if isinstance(self.features, tuple) else (self.features,)

    @property
    def preparations(self) -> tuple[Prepared, ...]:
        """What a fit is given, in the order it is built: ``prepared``, then
        ``prepare`` as the preparation it is, one over the fold's train rows that
        reads their targets and has no name.
        """
        if self.prepare is None:
            return self.prepared
        return (*self.prepared, Prepared(self.prepare, "", reads_target=True))

    @property
    def functions(self) -> tuple[Callable, ...]:
        steps = (
            *self.feature_functions,
            *(step.function for step in self.prepared),
            self.prepare,
            self.fit,
            self.predict,
            self.save,
            self.load,
            self.postprocess,
        )
        own = tuple(s for s in steps if s is not None)
        return own + tuple(s for m in self.members for s in m.functions)

    @property
    def fit_declaration(self) -> dict[str, Any]:
        """What a fit depends on: the fit, save and load functions, the format and the
        params.
        """
        return {
            "fit": self.fit,
            "save": self.save,
            "load": self.load,
            "format": self.format,
            "params": self.params,
            **({"prepare": self.prepare} if self.prepare is not None else {}),
        }

    def with_params(self, **changes: Any) -> Pipeline:
        """A copy with params fields replaced."""
        return dataclasses.replace(
            self, params=dataclasses.replace(self.params, **changes)
        )

    def named(self, name: str) -> Pipeline:
        return dataclasses.replace(self, name=name)


def _positional(func: Callable) -> int:
    """Positional parameters of a function."""
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return sum(p.kind in kinds for p in inspect.signature(func).parameters.values())


def mean_blend(*members: Pipeline, name: str = "") -> Pipeline:
    """A stateless blend: the mean of its members' predictions, no fit recorded.

    Parameters
    ----------
    *members : Pipeline
        At least two pipelines whose predictions are averaged.
    name : str, optional
        The blend's label; ``mean_blend(*seeds, name="gbt_seed5")`` is a seed set.

    Returns
    -------
    Pipeline
        The blend, with ``fit=None`` and ``mean_predict``.

    Raises
    ------
    Refused
        With fewer than two members.
    """
    if len(members) < 2:
        raise Refused("mean_blend takes at least two members")
    return Pipeline(fit=None, predict=mean_predict, members=members, name=name)


def rank_blend(*members: Pipeline, name: str = "") -> Pipeline:
    """A learned blend: the mean of its members' ranks, each member's prediction
    ranked against that member's out-of-fold predictions over the train segments.

    A rank over the predicted range reads later rows, so the tool's prefix probe
    refuses it; ranking against the fit's own distribution is row-causal and gives
    the same order over a range the members' calibrations differ on. The fit is
    ``rank_fit`` and the model the members' sorted out-of-fold predictions, so a
    rank blend costs each member the inner fits a learned blend costs.

    Parameters
    ----------
    *members : Pipeline
        At least two pipelines whose one-column predictions are ranked.
    name : str, optional
        The blend's label.

    Returns
    -------
    Pipeline
        The blend, with ``rank_fit`` and ``rank_predict``.

    Raises
    ------
    Refused
        With fewer than two members.
    """
    if len(members) < 2:
        raise Refused("rank_blend takes at least two members")
    return Pipeline(
        fit=rank_fit,
        predict=rank_predict,
        save=formats.arrays_save,
        load=formats.arrays_load,
        format=formats.Format.ARROW_ARRAYS,
        members=members,
        name=name,
    )


def rank_fit(
    dataset: Any, train: Any, params: None, members: list[Any]
) -> dict[str, np.ndarray]:
    """Each member's out-of-fold predictions over the train segments, sorted: the
    distribution ``rank_predict`` ranks against.

    Parameters
    ----------
    dataset : FitView
        Unused; the view ``fit`` receives.
    train : Segments
        Unused; the train segments.
    params : None
        A rank blend has no params.
    members : list
        The members' out-of-fold predictions over the train segments.

    Returns
    -------
    dict[str, np.ndarray]
        The sorted predictions by member position.

    Raises
    ------
    Refused
        When a member predicts more than one column.
    """
    return {str(i): np.sort(_one_column(m, i)) for i, m in enumerate(members)}


def rank_predict(
    model: dict[str, np.ndarray],
    dataset: Any,
    rows: tuple[int, int],
    members: list[Any],
) -> np.ndarray:
    """The mean over members of each prediction's quantile in that member's sorted
    out-of-fold predictions, in (0, 1].

    Parameters
    ----------
    model : dict[str, np.ndarray]
        What ``rank_fit`` returned.
    dataset : Any
        Unused; the view ``predict`` receives.
    rows : tuple[int, int]
        The range predicted.
    members : list
        The members' predictions over the range.

    Returns
    -------
    np.ndarray
        One quantile mean per row.
    """
    quantiles = [
        np.searchsorted(model[str(i)], _one_column(m, i), "right") / len(model[str(i)])
        for i, m in enumerate(members)
    ]
    return np.mean(quantiles, axis=0)


def mean_predict(
    model: None, dataset: Any, rows: tuple[int, int], members: list[Any]
) -> Any:
    """The members' predictions averaged, whatever their width.

    Parameters
    ----------
    model : None
        A stateless blend has no model.
    dataset : Any
        Unused; the view ``predict`` receives.
    rows : tuple[int, int]
        The range predicted.
    members : list
        The members' predictions over the range.

    Returns
    -------
    Any
        Their mean over the members' axis.
    """
    return np.mean(np.stack(members, axis=0), axis=0)


def pipeline_fields(pipeline: Pipeline) -> dict[str, Any]:
    """A pipeline's declaration as flat fields, named as the ``pipeline_field`` view
    names them: ``fit`` holds a function's dotted path, ``params.alpha`` a params
    field, ``features[1]`` the second features function, ``members[0].fit`` a
    member's. A field at its default is listed with that value, so two pipelines
    compare level by level; an empty slot (no ``postprocess``) is absent.

    Examples
    --------
    >>> pipeline_fields(ridge)["params.alpha"]  # doctest: +SKIP
    0.5
    """
    flat: dict[str, Any] = {}
    _flatten(identity.canonical(pipeline, defaults=True), "", flat)
    flat.pop("__type__", None)
    return flat


def changes(base: Pipeline, variant: Pipeline) -> dict[str, tuple[Any, Any]]:
    """What ``variant`` declares differently from ``base``: per field, named as
    ``pipeline_fields`` names it, the base's value and the variant's, a default
    included, and None where a side does not have the field (no ``postprocess``, a
    params class without it). Two pipelines with the same id have no changes.
    """
    before, after = pipeline_fields(base), pipeline_fields(variant)
    return {
        field: (before.get(field), after.get(field))
        for field in sorted(before.keys() | after.keys())
        if before.get(field) != after.get(field)
    }


def merge(base: Pipeline, *variants: Pipeline, name: str = "") -> Pipeline:
    """One pipeline holding every variant's changes to ``base``.

    A variant is ``base`` with something replaced: a params field, a function, an
    added features function. ``merge`` applies each variant's changes to ``base``,
    field by field inside a params or config dataclass of the base's class, so two
    variants that move different fields combine. Features functions a variant
    appended to the base's are appended in variant order, since column order is part
    of a fit's identity. A params field declared to append,
    ``dataclasses.field(default=(), metadata={"merge": "append"})``, combines the
    same way: each variant's additions to the base's tuple are kept, in variant
    order. That is the slot for what a fit learns from its train rows, an encoding
    or a second model's column: the fit reads a tuple of learners from its params,
    so two candidates that each add one merge. Two variants that change one field to
    different values are two levels of one factor and are refused, naming every
    such field with its variants.

    Parameters
    ----------
    base : Pipeline
        The pipeline every variant was made from.
    *variants : Pipeline
        Variants of ``base``.
    name : str, optional
        The merged pipeline's label; the variants' names joined by ``+`` when not
        given.

    Returns
    -------
    Pipeline
        ``base`` with every variant's changes; ``base`` itself, renamed, when no
        variant changes anything.

    Raises
    ------
    Refused
        When no variant is given, or two variants change one field differently.

    Examples
    --------
    >>> both = merge(ridge, ridge.with_params(alpha=0.5), clipped)  # doctest: +SKIP
    >>> sorted(changes(ridge, both))  # doctest: +SKIP
    ['params.alpha', 'postprocess', 'postprocess_config.at']
    """
    if not variants:
        raise Refused("merge needs at least one variant of the base pipeline")
    labelled = [(v.name or v.id, v) for v in variants]
    clashes: list[str] = []
    merged = _merged(base, labelled, "", clashes)
    if clashes:
        raise Refused(
            "; ".join(clashes)
            + "; they are two levels of one factor, so merge one of each"
        )
    label = name or "+".join(who for who, _ in labelled)
    return dataclasses.replace(merged, name=label)


def factorial(
    base: Pipeline, *variants: Pipeline, half: bool = False
) -> dict[tuple[str, ...], Pipeline]:
    """Every on and off combination of the variants' changes to ``base``.

    A two-level factorial design: each variant is a factor that is on or off, and
    each combination is one pipeline, the ``merge`` of the variants switched on.
    Scored under one evaluation, the design gives each variant's main effect as an
    average over every setting of the others, and each pair's interaction, which a
    run of one change at a time cannot show; ``ml_lab.effects`` reads both. ``k``
    variants make ``2 ** k`` pipelines.

    ``half=True`` keeps the combinations that leave an even number of variants off,
    the merge of all among them: half the pipelines, at the price of aliasing. With
    three variants each main effect is aliased with the interaction of the other
    two; with four the main effects are clear and the interactions alias in pairs;
    from five on, main effects and two-way interactions are clear of each other.

    Parameters
    ----------
    base : Pipeline
        The pipeline every variant was made from.
    *variants : Pipeline
        Named variants of ``base``, as ``merge`` takes them.
    half : bool, optional
        Keep the half fraction; it needs at least three variants.

    Returns
    -------
    dict[tuple[str, ...], Pipeline]
        Per combination, keyed by the names of the variants switched on in the
        order given: ``()`` is ``base``, one name is that variant, more are their
        merge under the names joined by ``+``.

    Raises
    ------
    Refused
        When fewer than two variants are given (three with ``half``), a variant has
        no name or shares one, or ``merge`` refuses the variants.

    Examples
    --------
    >>> design = factorial(ridge, shrunk, wide)  # doctest: +SKIP
    >>> list(design)  # doctest: +SKIP
    [(), ('shrunk',), ('wide',), ('shrunk', 'wide')]
    >>> pipelines = list(design.values())  # doctest: +SKIP
    """
    older(
        "factorial",
        "declare the changes as the factors of an ml_lab.stages.Stage, which lays "
        "out its own treatments",
    )
    names = [v.name for v in variants]
    least = 3 if half else 2
    if len(variants) < least or "" in names or len(set(names)) < len(names):
        raise Refused(
            f"factorial(half={half}) needs at least {least} variants, each under "
            f"its own name; got {names}"
        )
    merge(base, *variants)
    design: dict[tuple[str, ...], Pipeline] = {}
    for size in range(len(variants) + 1):
        if half and (len(variants) - size) % 2:
            continue
        for on in itertools.combinations(variants, size):
            key = tuple(v.name for v in on)
            design[key] = merge(base, *on) if len(on) > 1 else (on or (base,))[0]
    return design


@dataclasses.dataclass(frozen=True)
class Fitted:
    """What ``fit`` returns when it has facts to record beside the model.

    The round count an inner validation chose, the best iteration, a learned
    threshold. The model is saved and loaded as if returned alone; the facts are
    recorded with the fit and shown as ``event_fit.facts``, so a per-fold choice
    reads with SQL instead of from the model bytes. Facts are provenance, not
    identity: they enter no id.

    Attributes
    ----------
    model : Any
        The model, as ``save`` takes it.
    facts : dict[str, Any]
        JSON values; a numpy array or scalar is recorded by its values.
    """

    model: Any
    facts: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """How every pipeline on a dataset is scored: a split into folds, a scorer and its
    params. ``dataset_id`` is a selector, resolved at run as ``lab run --dataset``
    resolves one: a source, an id or an id prefix. Splits live in ``ml_lab.splits``;
    any frozen dataclass with ``folds(dataset) -> list[Fold]`` works. ``name`` is a
    label. A sweep is a list of ``dataclasses.replace(base,
    scorer_params=SimParams(t), name=f"cost{t}")``; the scorer's params class must
    live in a module the scorer imports. Only a ``test`` evaluation validates on
    the dataset's test range (``record(test_from=...)``), it validates nothing
    before that range, and it scores each pipeline once. Only a ``val`` evaluation
    validates on the dataset's val range (``record(val_from=...)``), it validates
    nothing else, trains before the range and scores each pipeline once: the rows a
    result chosen on the earlier rows is checked on, before the test range is read.
    """

    dataset_id: str
    split: Any
    scorer: Scorer
    scorer_params: Any = None
    test: bool = False
    name: str = dataclasses.field(default="", metadata={"label": True})
    val: bool = False

    @property
    def id(self) -> str:
        return identity.content_hash(self)

    @property
    def once(self) -> bool:
        """Whether each pipeline id is scored once: a test or a val evaluation."""
        return self.test or self.val


def _one_column(values: Any, member: int) -> np.ndarray:
    """A member's predictions as one float column."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1:
        raise Refused(
            f"rank_blend ranks one column per member; member {member} predicts "
            f"{array.shape[1:]} columns"
        )
    return array


def _flatten(value: Any, path: str, flat: dict[str, Any]):
    """Write the leaves of a canonical declaration into ``flat`` under dotted paths,
    a function under the path of the slot that holds it.
    """
    if isinstance(value, dict) and set(value) == {"__function__"}:
        flat[path] = value["__function__"]
    elif isinstance(value, dict):
        for key, held in value.items():
            _flatten(held, f"{path}.{key}" if path else key, flat)
    elif isinstance(value, list):
        for index, held in enumerate(value):
            _flatten(held, f"{path}[{index}]", flat)
    elif value is not None:
        flat[path] = value


def _merged(
    base: Any,
    variants: list[tuple[str, Any]],
    path: str,
    clashes: list[str],
    append: bool = False,
) -> Any:
    """``base`` with the variants' changes at ``path``, recursing into a dataclass
    every changed variant shares with it. A field that appends keeps each variant's
    additions; two different values anywhere else are written to ``clashes``.
    """
    changed = [(who, v) for who, v in variants if not _same(v, base)]
    if not changed:
        return base
    shared = dataclasses.is_dataclass(base) and not isinstance(base, type)
    if shared and all(type(v) is type(base) for _, v in changed):
        fields = {
            f.name: _merged(
                getattr(base, f.name),
                [(who, getattr(v, f.name)) for who, v in changed],
                f"{path}.{f.name}" if path else f.name,
                clashes,
                f.metadata.get("merge") == "append",
            )
            for f in dataclasses.fields(base)
            if f.init and not f.metadata.get("label")
        }
        return dataclasses.replace(cast(Any, base), **fields)
    if path == "features" or append:
        appended = _appended(base, changed)
        if appended is not None:
            return appended
    (who, value), *rest = changed
    for other, held in rest:
        if not _same(held, value):
            clashes.append(
                f"{who} and {other} both change {path}, to "
                f"{json.dumps(identity.canonical(value))} and "
                f"{json.dumps(identity.canonical(held))}"
            )
            break
    return value


def _appended(base: Any, changed: list[tuple[str, Any]]) -> Any:
    """The base's items followed by those each variant appended, in variant order
    and once each; None when a variant did anything but append.
    """
    kept = _items(base)
    held = [identity.content_hash(item) for item in kept]
    added: list[Any] = []
    seen = set(held)
    for _, value in changed:
        own = _items(value)
        if [identity.content_hash(item) for item in own[: len(kept)]] != held:
            return None
        for item in own[len(kept) :]:
            key = identity.content_hash(item)
            if key not in seen:
                seen.add(key)
                added.append(item)
    return (*kept, *added)


def _items(value: Any) -> tuple[Any, ...]:
    """A features slot or an appending field as a tuple, however declared."""
    if value is None:
        return ()
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def _same(a: Any, b: Any) -> bool:
    return identity.content_hash(a) == identity.content_hash(b)
