"""One pipeline through a run: its memoized feature sets, fits and predictions.

``RunContext`` is what every pipeline of one run shares; ``Steps`` computes one
pipeline's ids, looks each up, and computes and records what the log lacks, behind
the probes in ``ml_lab.guards``. Its feature sets are a ``ml_lab.features.Features``.
A blend holds one ``Steps`` per member.

Examples
--------
>>> steps = context.steps(pipeline)  # doctest: +SKIP
>>> fit_id = steps.fit(fold, 0)  # doctest: +SKIP
>>> steps.predictions(fit_id, fold, 0, fold.test)  # doctest: +SKIP
'7c1e...'
"""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ml_lab import formats, identity
from ml_lab.dataset import (
    Dataset,
    FitView,
    Lag,
    Range,
    Segments,
)
from ml_lab.declarations import step_functions
from ml_lab.experiment import TRAIN, Evaluation, Fitted, Pipeline, Prepared
from ml_lab.features import Features, FeatureSet
from ml_lab.guards import (
    cuts,
    frozen,
    noted,
    one_per_row,
    refuse_changed,
    refuse_lazy_imports,
)
from ml_lab.ledger import Event, Ledger, Refused
from ml_lab.provenance import lock_text
from ml_lab.splits import Fold, oof_folds

# Public Functions ===================================================================


@dataclasses.dataclass
class RunReport:
    """What a run wrote; ``run`` is empty when every feature set, fit, prediction and
    score already existed. In a dry run the computed counts are what a run would
    compute. Each count is per run: a feature set or fit two pipelines share counts
    once, and one already in ``planned`` from an earlier call of the same dry run
    counts in neither column, so the CLI's totals over several evaluations count
    shared work once. ``failed`` maps a failed pipeline's name to its error,
    ``failed_ids`` holds its id.
    """

    run: str = ""
    features_computed: int = 0
    fits_computed: int = 0
    predictions_computed: int = 0
    scores_recorded: int = 0
    features_reused: int = 0
    fits_reused: int = 0
    predictions_reused: int = 0
    scores_reused: int = 0
    failed: dict[str, str] = dataclasses.field(default_factory=dict)
    failed_ids: set[str] = dataclasses.field(default_factory=set)


PARQUET = formats.Format.PARQUET


FIT_HINT = (
    "targets and features are NaN outside the train segments; read them with "
    "dataset.column(name, train)"
)


@dataclasses.dataclass
class RunContext:
    """What every pipeline of one run shares."""

    ledger: Ledger
    dataset: Dataset
    targets: dict[str, Lag]
    evaluation: Evaluation
    root: pathlib.Path
    report: RunReport
    start: Callable[[], str]
    log: Callable[[str], None]
    dry: bool
    planned: set[str]
    features: dict[str, FeatureSet] = dataclasses.field(default_factory=dict)
    steps_of: dict[str, Steps] = dataclasses.field(default_factory=dict)
    prepared: dict[str, Any] = dataclasses.field(default_factory=dict)
    lineage: tuple[tuple[str, int], ...] = ()

    def home(self, rows: int) -> str:
        """The dataset a computation that reads the first ``rows`` rows is keyed by:
        the oldest dataset this one extends that holds them all, else this one. Work
        keyed by an ancestor is the ancestor's own, so rows appended later refit
        nothing fitted before.
        """
        for ancestor, held in self.lineage:
            if held >= rows:
                return ancestor
        return self.evaluation.dataset_id

    def steps(self, pipeline: Pipeline) -> Steps:
        """The run's one ``Steps`` per pipeline id, so a shared member fits once."""
        if pipeline.id not in self.steps_of:
            self.steps_of[pipeline.id] = Steps(self, pipeline)
        return self.steps_of[pipeline.id]


class Steps:
    """One pipeline's memoized features, fits and predictions; a blend holds one per
    member. ``run`` is what every pipeline of the run shares.
    """

    def __init__(self, run: RunContext, pipeline: Pipeline):
        self.run = run
        self.pipeline = pipeline
        self.name = pipeline.name or pipeline.id
        self.members = [run.steps(m) for m in pipeline.members]
        functions = pipeline.feature_functions
        shared = {m.features.functions for m in self.members}
        if not functions and len(shared) == 1:
            functions = shared.pop()
        self.features = Features(run, self.name, pipeline, functions)
        self.shas = identity.import_shas(pipeline.functions, self.run.root)
        self.functions = step_functions(pipeline)
        self.step_shas = {
            step: identity.import_shas(functions, self.run.root)
            for step, functions in self.functions.items()
        }
        self.step_keys = {
            step: identity.code_keys(functions, self.run.root)
            for step, functions in self.functions.items()
        }
        self.dists = identity.imported_dists(pipeline.functions, self.run.root)
        self.locks = {
            step: lock_text(identity.imported_dists(functions, self.run.root))
            for step, functions in self.functions.items()
        }
        self.env_lock = {
            "sha": identity.bytes_hash(self.locks["fit"].encode()),
            "format": formats.Format.TEXT,
        }
        self.models: dict[str, Any] = {}
        self.pending: dict[str, _Pending] = {}
        self.fits: dict[tuple[tuple[int, int], ...], str] = {}
        self.widths: dict[str, tuple[int, ...]] = {}
        self.retracted: int | None = None

    def fit(self, fold: Fold, index: int) -> str:
        """The fit id of the fold's train segments, computed once per run."""
        train: Segments = tuple((lo, hi) for lo, hi in fold.train)
        if train not in self.fits:
            self.fits[train] = self._fit(fold, index)
        return self.fits[train]

    def _fit(self, fold: Fold, index: int) -> str:
        train = [list(seg) for seg in fold.train]
        member_fits = [m.fit(fold, index) for m in self.members]
        home = self.run.home(max(hi for _, hi in fold.train))
        columns_id = self.features.columns_id(home)
        retracted = self._retractions()
        if self.pipeline.stateless:
            return identity.content_hash(
                {
                    "stateless": True,
                    "members": member_fits,
                    **({"features": columns_id} if columns_id else {}),
                }
            )
        fit = _declared(self.pipeline.fit, self.name, "fit")
        train_preds = (
            self._train_predictions(fold, index)
            if self.pipeline.learns_from_members
            else []
        )
        given = [self._given(step, fold) for step in self.pipeline.prepared]
        fit_id = identity.content_hash(
            {
                "dataset": home,
                "pipeline": self.pipeline.fit_declaration,
                "train": train,
                "code_keys": self.step_keys["fit"],
                "env_lock": self.env_lock["sha"],
                **({"members": member_fits} if self.members else {}),
                **({"member_predictions": train_preds} if train_preds else {}),
                **({"features": columns_id} if columns_id else {}),
                **({"retracted": retracted} if retracted else {}),
                **({"prepared": [held["id"] for held in given]} if given else {}),
            }
        )
        if fit_id in self.run.planned:
            return fit_id
        if self.run.ledger.latest(Event.FIT, fit_id) is not None:
            self.run.report.fits_reused += 1
            self.run.planned.add(fit_id)
            return fit_id
        if self.run.dry:
            self.run.planned.add(fit_id)
            self.run.report.fits_computed += 1
            why = self._why(fold.label, train, retracted)
            self.run.log(f"would fit {self.name} {fold.label}: {why}")
            return fit_id
        visible = self._fit_view(
            self.features.visible(max(hi for _, hi in fold.train)).train_view(
                fold.train
            ),
            fold,
        )
        if given:
            built = {
                step.name: self._build(step, held, fold)
                for step, held in zip(self.pipeline.prepared, given, strict=True)
            }
            visible = dataclasses.replace(visible, given=built)
        if self.pipeline.prepare is not None:
            prepared = self._prepare(self.pipeline.prepare, visible, fold, columns_id)
            visible = dataclasses.replace(visible, prepared=prepared)
        inputs = (
            [
                [
                    np.concatenate([load_predictions(self.run.ledger, p) for p in ids])
                    for ids in train_preds
                ]
            ]
            if train_preds
            else []
        )
        run_id = self.run.start()
        loaded = set(sys.modules)
        why = self._why(fold.label, train, retracted)
        self.run.log(f"fitting {self.name} {fold.label}")
        started = time.perf_counter()
        model = noted(
            f"fit on fold {fold.label}; {FIT_HINT}",
            fit,
            visible,
            fold.train,
            self.pipeline.params,
            *inputs,
        )
        duration = time.perf_counter() - started
        facts = None
        if isinstance(model, Fitted):
            facts = _facts(self.name, model.facts)
            model = model.model
        blob = self._model_blob(model)
        load = _declared(self.pipeline.load, self.name, "load")
        self.models[fit_id] = load(self.run.ledger.get_blob(blob["sha"]))
        self._check_imports("fit", loaded)
        self._unchanged("fit")
        self.run.ledger.put_blob(self.locks["fit"].encode())
        self.pending[fit_id] = _Pending(
            model,
            why,
            {
                "pipeline": self.pipeline.id,
                "run": run_id,
                "train": train,
                "label": fold.label,
                "import_shas": self.shas,
                "code_keys": self.step_keys["fit"],
                "env_lock": self.env_lock,
                "duration_s": duration,
                "model": blob,
                **({"members": member_fits} if self.members else {}),
                **({"member_predictions": train_preds} if train_preds else {}),
                **({"features": columns_id} if columns_id else {}),
                **({"retracted": retracted} if retracted else {}),
                **({"facts": facts} if facts is not None else {}),
                **({"prepared": given} if given else {}),
            },
        )
        self.run.report.fits_computed += 1
        return fit_id

    def predictions(
        self,
        fit_id: str,
        fold: Fold,
        index: int,
        rows: Range,
        train: Segments | None = None,
    ) -> str:
        """The prediction id over ``rows``: the fold's test range, or with ``train`` a
        block of an out-of-fold cut, seen with every column blank outside ``train``
        as a learned blend's fit sees it. A range that reads rows the oldest dataset
        of the lineage does not hold names the dataset that first held them, since a
        fit keyed by an ancestor may predict rows appended in more than one way.
        """
        member_fits = [m.fit(fold, index) for m in self.members]
        member_preds = [
            m.predictions(f, fold, index, rows, train)
            for m, f in zip(self.members, member_fits, strict=True)
        ]
        read = self.run.home(rows[1])
        raw_id = identity.content_hash(
            {
                "fit": fit_id,
                "range": list(rows),
                **({"dataset": read} if read != self.run.home(0) else {}),
                "predict": self.pipeline.predict,
                "code_keys": self.step_keys["predict"],
                "env_lock": identity.bytes_hash(self.locks["predict"].encode()),
                **({"members": member_preds} if self.members else {}),
                **(
                    {"predict_config": self.pipeline.predict_config}
                    if self.pipeline.predict_config is not None
                    else {}
                ),
            }
        )
        pred_id = raw_id
        if self.pipeline.postprocess is not None:
            pred_id = identity.content_hash(
                {
                    "raw": raw_id,
                    "postprocess": self.pipeline.postprocess,
                    "postprocess_config": self.pipeline.postprocess_config,
                    "code_keys": self.step_keys["postprocess"],
                    "env_lock": identity.bytes_hash(self.locks["postprocess"].encode()),
                }
            )
        if pred_id in self.run.planned:
            return pred_id
        if self.run.ledger.latest(Event.PREDICTIONS, pred_id):
            self.run.report.predictions_reused += 1
            self.run.planned.add(pred_id)
            return pred_id
        if self.run.dry:
            raw_missing = raw_id not in self.run.planned and not self.run.ledger.latest(
                Event.PREDICTIONS, raw_id
            )
            self.run.report.predictions_computed += 1 + (
                raw_missing and raw_id != pred_id
            )
            self.run.planned.update((raw_id, pred_id))
            return pred_id
        config = self.pipeline.predict_config
        where: dict[str, Any] = {
            "fit": fit_id,
            "range": list(rows),
            "fold": index,
            **({"members": member_preds} if self.members else {}),
            **(
                {"predict_config": identity.canonical(config)}
                if config is not None
                else {}
            ),
        }
        visible = self.features.visible(rows[1])
        if train is not None:
            visible = visible.train_view(train)
        visible = visible.masked(self.run.targets, rows[0])
        self.run.start()
        if self.run.ledger.latest(Event.PREDICTIONS, raw_id) is not None:
            raw = load_predictions(self.run.ledger, raw_id)
        else:
            inputs = [load_predictions(self.run.ledger, p) for p in member_preds]

            def predict(model: Any, view: Dataset, part: Range) -> np.ndarray:
                head = part[1] - rows[0]
                extra = [[a[:head] for a in inputs]] if self.members else []
                if config is not None:
                    extra.append(config)
                return np.asarray(
                    noted(
                        f"predict on fold {fold.label}",
                        self.pipeline.predict,
                        model,
                        view,
                        part,
                        *extra,
                    )
                )

            loaded = set(sys.modules)
            model = self._model(fit_id)
            self._unchanged("predict")
            raw = self._checked_rows("predict", predict(model, visible, rows), rows)
            if fit_id in self.pending:
                self._record_fit(fit_id, fold, raw, lambda m: predict(m, visible, rows))
            self._probe(
                "predict",
                raw,
                lambda v, part: predict(self._model(fit_id, fresh=True), v, part),
                visible,
                rows,
            )
            self._check_imports("predict", loaded)
            if self.pipeline.postprocess is None and train is None:
                self._refuse_non_finite("predict", raw, fold, rows)
            raw = self._write(raw_id, raw, where)
            self.run.log(f"predictions {self.name} rows {rows[0]}:{rows[1]}")
        if self.pipeline.postprocess is not None:
            config = self.pipeline.postprocess_config
            postprocess = functools.partial(
                noted, f"postprocess on fold {fold.label}", self.pipeline.postprocess
            )
            self._unchanged("postprocess")
            loaded = set(sys.modules)
            post = self._checked_rows(
                "postprocess", postprocess(raw, visible, rows, config), rows
            )
            self._probe(
                "postprocess",
                post,
                lambda view, part: postprocess(
                    raw[: part[1] - rows[0]], view, part, config
                ),
                visible,
                rows,
            )
            self._check_imports("postprocess", loaded)
            if train is None:
                self._refuse_non_finite("postprocess", post, fold, rows)
            self._write(
                pred_id,
                post,
                {
                    **where,
                    "raw": raw_id,
                    "postprocess": identity.canonical(self.pipeline.postprocess),
                    "postprocess_config": identity.canonical(config),
                },
            )
            self.run.log(f"postprocess {self.name} rows {rows[0]}:{rows[1]}")
        return pred_id

    def _given(self, step: Prepared, fold: Fold) -> dict[str, Any]:
        """A declared preparation as a fit records it: its id, the rows it reads,
        and how many of them lie outside the fit's train rows.

        The id covers the declaration, the dataset that holds the rows, the rows
        and the feature columns the function can read. The function's code is
        under the fit's own memo.
        """
        train = [list(seg) for seg in fold.train]
        rows = train if step.rows == TRAIN else [list(step.rows)]
        end = max(hi for _, hi in rows)
        home = self.run.home(end)
        columns_id = self.features.columns_id(home)
        inside = sum(
            max(0, min(hi, top) - max(lo, bottom))
            for lo, hi in rows
            for bottom, top in train
        )
        return {
            "id": identity.content_hash(
                {
                    "prepared": step,
                    "dataset": home,
                    "rows": rows,
                    **({"features": columns_id} if columns_id else {}),
                }
            ),
            "name": step.name,
            "function": identity.function_ref(step.function),
            "scope": TRAIN if step.rows == TRAIN else "range",
            "rows": rows,
            "outside": sum(hi - lo for lo, hi in rows) - inside,
            "reads_target": step.reads_target,
        }

    def _build(self, step: Prepared, held: dict[str, Any], fold: Fold) -> Any:
        """What a declared preparation builds: once per run for each id, so every
        fold shares a fixed range's object and every pipeline that declares it.
        """
        if held["id"] not in self.run.prepared:
            rows: Segments = tuple((lo, hi) for lo, hi in held["rows"])
            data = self.features.visible(max(hi for _, hi in rows))
            if not step.reads_target:
                data = data.masked(data.reveal, 0)
            view = dataclasses.replace(
                self._fit_view(data.train_view(rows), fold), train=rows
            )
            started = time.perf_counter()
            self.run.prepared[held["id"]] = frozen(
                noted(
                    f"preparation {step.name} on rows {held['rows']}",
                    step.function,
                    view,
                    rows,
                    step.params,
                )
            )
            duration = time.perf_counter() - started
            self.run.log(f"prepared {step.name} for {self.name} {duration:.1f}s")
        return self.run.prepared[held["id"]]

    def _prepare(
        self, prepare: Callable, visible: FitView, fold: Fold, columns_id: str | None
    ) -> Any:
        """What ``prepare`` builds for the fold's train range.

        Built once per run across every pipeline declaring the same function, code,
        environment, dataset, feature columns and train segments.
        """
        if not hasattr(self, "prepare_key"):
            self.prepare_key = {
                "prepare": prepare,
                "code_keys": identity.code_keys((prepare,), self.run.root),
                "env_lock": identity.bytes_hash(
                    lock_text(
                        identity.imported_dists((prepare,), self.run.root)
                    ).encode()
                ),
            }
        key = identity.content_hash(
            {
                **self.prepare_key,
                "dataset": self.run.evaluation.dataset_id,
                "train": [list(seg) for seg in fold.train],
                **({"features": columns_id} if columns_id else {}),
            }
        )
        if key not in self.run.prepared:
            started = time.perf_counter()
            self.run.prepared[key] = frozen(
                noted(f"prepare on fold {fold.label}", prepare, visible, fold.train)
            )
            duration = time.perf_counter() - started
            self.run.log(f"prepare {self.name} {fold.label} {duration:.1f}s")
        return self.run.prepared[key]

    def _record_fit(
        self, fit_id: str, fold: Fold, loaded: np.ndarray, predict: Callable
    ):
        """Append a fit once its reloaded model predicts its first range as the
        fitted one did, so a save that drops state is refused, not recorded.
        """
        pending = self.pending.pop(fit_id)
        again = np.asarray(predict(pending.model))
        refuse_changed(f"{self.name}: fit {fold.label}", "prediction", again, loaded)
        self.run.ledger.append(
            Event.FIT,
            self.run.evaluation.dataset_id,
            fit_id,
            pending.payload,
            id=fit_id,
        )
        seconds = pending.payload["duration_s"]
        self.run.log(f"fit {self.name} {fold.label} {seconds:.1f}s: {pending.why}")

    def _fit_view(self, data: Dataset, fold: Fold) -> FitView:
        """``data`` as the fit of ``fold`` sees it, with the evaluation's embargo."""
        split = self.run.evaluation.split
        return FitView(
            data,
            fold.train,
            embargo_rows=getattr(split, "embargo_rows", 0),
            embargo_timestamps=getattr(split, "embargo_timestamps", 0),
        )

    def _train_predictions(self, fold: Fold, index: int) -> list[list[str]]:
        """The members' out-of-fold prediction ids over the fold's train segments, in
        row order: each member fit on the train rows outside a block of the cut and
        predicting the block through the fold's train view.
        """
        inner = oof_folds(
            self._fit_view(self.run.dataset, fold), fold.train, fold.label
        )
        return [
            [
                m.predictions(m.fit(f, index), f, index, f.test, fold.train)
                for f in inner
            ]
            for m in self.members
        ]

    def _unchanged(self, step: str):
        """Refuse to record a sha for code that is not the code that ran."""
        now = identity.import_shas(self.functions[step], self.run.root)
        moved = sorted(
            k
            for k in set(now) | set(self.step_shas[step])
            if now.get(k) != self.step_shas[step].get(k)
        )
        if moved:
            raise Refused(f"{self.name}: source changed during the run: {moved}; rerun")

    def _model_blob(self, model: Any) -> dict[str, Any]:
        """The saved model; a zip is portable iff every member's format is."""
        payload = _declared(self.pipeline.save, self.name, "save")(model)
        used = {"model": _declared(self.pipeline.format, self.name, "format")}
        if self.pipeline.format == formats.Format.ZIP:
            used = formats.zip_formats(payload)
            bad = sorted(
                f for f in used.values() if f not in formats.KNOWN or f == "zip"
            )
            if bad:
                raise Refused(
                    f"{self.name}: zip members declare formats {bad}; each must be "
                    "one of formats.KNOWN other than zip"
                )
        return {
            "sha": self.run.ledger.put_blob(payload),
            "format": self.pipeline.format,
            "portable": all(formats.KNOWN[f] for f in used.values()),
        }

    def _retractions(self) -> int:
        """How many notes tagged ``retract`` are about this pipeline. The count enters
        the fit id, so a retraction refits the pipeline under a new id and leaves the
        retracted fits, predictions and scores in the log.
        """
        if self.retracted is None:
            (row,) = self.run.ledger.sql(
                "SELECT COUNT(*) AS n FROM note_about WHERE tag = 'retract' "
                "AND about = ?",
                (self.pipeline.id,),
            )
            self.retracted = int(row["n"])
        return self.retracted

    def _why(self, label: str, train: list[list[int]], retracted: int = 0) -> str:
        """Why a fit is computed: a retraction of the pipeline, or the inputs that
        moved against the nearest earlier fit of this pipeline, by id or name, and
        label, the one with the fewest moved, the newest among ties.
        """
        if retracted:
            return f"retracted by {retracted} note{'' if retracted == 1 else 's'}"
        rows = self.run.ledger.sql(
            "SELECT f.dataset, f.train, f.code_keys, f.env_lock, (SELECT d.payload "
            "FROM event d WHERE d.type = 'pipeline_declared' AND d.key = f.pipeline "
            "LIMIT 1) AS declared FROM event_fit f JOIN event_pipeline p "
            "ON p.id = f.pipeline WHERE (f.pipeline = ? OR p.name = ?) "
            "AND f.label = ? ORDER BY f.seq DESC",
            (self.pipeline.id, self.pipeline.name, label),
        )
        if not rows:
            return "no earlier fit of this pipeline and label"
        now = self.step_keys["fit"]
        params = identity.content_hash(self.pipeline.params)

        def moved(row: dict[str, Any]) -> list[str]:
            before = json.loads(row["code_keys"])
            files = sorted(
                k for k in set(before) | set(now) if before.get(k) != now.get(k)
            )
            declared = json.loads(row["declared"])["params"]
            return [
                reason
                for reason, differs in (
                    (
                        "dataset changed",
                        row["dataset"] != self.run.evaluation.dataset_id,
                    ),
                    ("params changed", identity.content_hash(declared) != params),
                    (f"code changed: {', '.join(files)}", bool(files)),
                    (
                        "environment lock changed",
                        json.loads(row["env_lock"])["sha"] != self.env_lock["sha"],
                    ),
                    ("train segments changed", json.loads(row["train"]) != train),
                )
                if differs
            ]

        nearest = min((moved(r) for r in rows), key=len)
        return "; ".join(nearest) or "members or feature columns changed"

    def _probe(
        self,
        step: str,
        output: np.ndarray,
        compute: Callable[[Dataset, Range], Any],
        visible: Dataset,
        rows: Range,
    ):
        """Rerun the function on the rows before each cut of ``cuts``, with its array
        inputs cut there, and require the predictions before it to stand; every computed
        range, before it is written.
        """
        lo, hi = rows
        for at in cuts(visible, lo, hi):
            again = np.asarray(compute(visible.upto(at), (lo, at)))
            refuse_changed(
                f"{self.name}: {step}", "prediction", output, again, at=at, first=lo
            )

    def _checked_rows(self, step: str, output: Any, rows: Range) -> np.ndarray:
        values = one_per_row(f"{self.name}: {step} returned", output, rows)
        n = rows[1] - rows[0]
        width = self.widths.setdefault(step, values.shape[1:])
        if values.shape[1:] != width:
            raise Refused(
                f"{self.name}: {step} returned shape {values.shape} at rows "
                f"{rows[0]}:{rows[1]} and shape ({n}, {', '.join(map(str, width))}) "
                f"on an earlier fold; the width is a property of {step}"
            )
        return values

    def _refuse_non_finite(
        self, step: str, values: np.ndarray, fold: Fold, rows: Range
    ):
        bad = ~np.isfinite(np.asarray(values, np.float64)).reshape(len(values), -1)
        bad = np.flatnonzero(bad.any(axis=1))
        if bad.size:
            raise Refused(
                f"{self.name}: {step} returned a non-finite value on {bad.size} of "
                f"{len(values)} rows of fold {fold.label}, the first at row "
                f"{rows[0] + bad[0]}; a scored prediction is finite, so fill or drop "
                f"them in {step}"
            )

    def _check_imports(self, step: str, loaded: set[str]):
        """Check each computation of a step before its write, so an import on a later
        fold is named as one.
        """
        refuse_lazy_imports(self.pipeline, self.run.root, self.dists, loaded, step)

    def _model(self, fit_id: str, fresh: bool = False) -> Any:
        """The fit's model loaded from its saved bytes once per run, or with ``fresh`` a
        new load, so a probe meets no state an earlier predict left in the model.
        """
        if self.pipeline.stateless:
            return None
        if fresh or fit_id not in self.models:
            fit = self.run.ledger.event(Event.FIT, fit_id)
            load = _declared(self.pipeline.load, self.name, "load")
            model = load(self.run.ledger.get_blob(fit["payload"]["model"]["sha"]))
            if fresh:
                return model
            self.models[fit_id] = model
        return self.models[fit_id]

    def _write(self, pred_id: str, pred: Any, payload: dict[str, Any]) -> np.ndarray:
        values = np.asarray(pred, dtype=np.float64)
        blob = {
            "sha": self.run.ledger.put_blob(formats.series_save(values)),
            "format": PARQUET,
        }
        self.run.ledger.append(
            Event.PREDICTIONS,
            self.run.evaluation.dataset_id,
            pred_id,
            {**payload, "blob": blob},
            id=pred_id,
        )
        self.run.report.predictions_computed += 1
        return values


def load_predictions(ledger: Ledger, pred_id: str) -> np.ndarray:
    event = ledger.event(Event.PREDICTIONS, pred_id)
    return formats.series_load(ledger.get_blob(event["payload"]["blob"]["sha"]))


# Private Functions ==================================================================


@dataclasses.dataclass(frozen=True)
class _Pending:
    """A fit computed and not yet recorded: it is appended once its reloaded model
    predicts its first range as the fitted one did.
    """

    model: Any
    why: str
    payload: dict[str, Any]


def _facts(name: str, facts: Any) -> dict[str, Any]:
    """A fit's facts as the log stores them: a dict of JSON values."""
    if not isinstance(facts, dict):
        raise Refused(
            f"{name}: fit returned Fitted with facts of type "
            f"{type(facts).__name__}; facts are a dict of JSON values"
        )
    try:
        return json.loads(json.dumps(facts, default=_fact))
    except (TypeError, ValueError, Refused) as error:
        raise Refused(f"{name}: fit facts are not JSON values: {error}") from error


def _fact(value: Any) -> Any:
    """A fact as JSON.

    An array or numpy scalar by its values, anything else as a declaration
    canonicalises it.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return identity.canonical(value)


def _declared[T](value: T | None, name: str, slot: str) -> T:
    """A slot of a fitting pipeline, which ``refuse_half_declared`` made sure of."""
    if value is None:
        raise Refused(f"pipeline {name}: {slot} is not declared")
    return value
