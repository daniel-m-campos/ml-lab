"""The ledger story on synthetic data: ingest, declare, run, read back with SQL.

Every event type in docs/spec.md is written and read back; what each function refuses is
pinned here.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import importlib
import importlib.metadata
import importlib.util
import io
import itertools
import json
import math
import os
import pathlib
import platform
import py_compile
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import threading
import types
from collections.abc import Iterator
from typing import Any

import numpy as np
import polars as pl
import pytest

import ml_lab
from ml_lab import (
    analytics,
    cli,
    dates,
    declarations,
    features,
    formats,
    guards,
    identity,
    provenance,
    runs,
    splits,
)
from ml_lab.dataset import (
    Dataset,
    FitView,
    Range,
    Segments,
    data_id,
    load,
    record,
    resolve,
    rows_load,
    rows_save,
    stratified_order,
)
from ml_lab.experiment import Evaluation, Pipeline, Scorer
from ml_lab.ledger import SCHEMA_VERSION, VIEWS_VERSION, Event, Ledger, Refused
from ml_lab.panel import Panel
from ml_lab.steps import load_predictions
from tests import synthetic

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


@pytest.fixture
def ledger(tmp_path) -> Ledger:
    return Ledger(tmp_path / "ml-lab")


@pytest.fixture
def dataset(ledger: Ledger) -> str:
    return synthetic.dataset(ledger)


@pytest.fixture
def evaluation(dataset: str):
    return synthetic.evaluation(dataset)


@pytest.fixture
def scratch(request) -> Iterator[pathlib.Path]:
    """A directory under the repo, so inside a run's code root, that git ignores."""
    path = REPO / ".scratch" / re.sub(r"\W", "_", request.node.name)
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path)


def _run(ledger, evaluation, *pipelines, **kwargs):
    return runs.run(ledger, list(pipelines), evaluation, code_root=REPO, **kwargs)


def _count(ledger, source: str, *params) -> int:
    return ledger.sql(f"SELECT COUNT(*) AS n FROM {source}", params)[0]["n"]


def _types(ledger) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in ledger.events():
        out[e["type"]] = out.get(e["type"], 0) + 1
    return out


def _load_series(ledger, sha: str) -> np.ndarray:
    return np.column_stack(list(formats.arrays_load(ledger.get_blob(sha)).values()))


def _latest(ledger, evaluation) -> dict[str, str]:
    rows = ledger.sql(
        "SELECT p.name, l.score FROM score_latest l "
        "JOIN event_pipeline p ON p.id = l.pipeline "
        "WHERE l.evaluation = ?",
        (evaluation.id,),
    )
    return {r["name"]: r["score"] for r in rows}


def _repo(
    root: pathlib.Path, files: dict[str, str] | None = None, commit: bool = True
) -> pathlib.Path:
    for name, text in (files or {"a.py": "x = 1\n"}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    git = ["git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    if commit:
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "a"], check=True)
    return root


def _editable(
    tmp_path: pathlib.Path,
    monkeypatch,
    name: str,
    single: bool = False,
    study: pathlib.Path | None = None,
) -> pathlib.Path:
    """An editable install ``name`` of a git repo, and a study module
    ``<name>_functions`` in ``study`` whose fit reads ``a.SCALE``; returns the module or
    package the install serves.

    A package holds modules ``a`` and ``b``; a ``single`` module install is ``a``.
    """
    site, repo = tmp_path / "site", tmp_path / "tool"
    study = study or tmp_path / "study"
    info = site / f"{name}-0.1.dist-info"
    for directory in (info, study):
        directory.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n"
    )
    (info / "direct_url.json").write_text(
        json.dumps({"url": repo.as_uri(), "dir_info": {"editable": True}})
    )
    if single:
        _repo(repo, {f"{name}.py": "SCALE = 1.0\n"})
    else:
        _repo(
            repo,
            {
                f"{name}/__init__.py": "",
                f"{name}/a.py": "SCALE = 1.0\n",
                f"{name}/b.py": "def main():\n    return 0\n",
            },
        )
    imported = f"import {name} as a" if single else f"from {name} import a"
    (study / f"{name}_functions.py").write_text(
        f"{imported}\n"
        "from tests import synthetic\n"
        "def fit(dataset, train, config):\n"
        "    model = synthetic.ridge_fit(dataset, train, config)\n"
        "    return synthetic.RidgeModel(model.weights * a.SCALE, model.bias)\n"
    )
    for path in (site, repo, study):
        monkeypatch.syspath_prepend(path)
    return repo / (f"{name}.py" if single else name)


def _module(name: str, source: str) -> types.ModuleType:
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(textwrap.dedent(source), module.__dict__)
    return module


def _dataset(n: int = 48, **extra: np.ndarray) -> Dataset:
    random = np.random.default_rng(0)
    columns = {"x": random.standard_normal(n), "y": random.standard_normal(n), **extra}
    clock = np.datetime64("2025-01-01", "ns") + np.arange(n).astype("timedelta64[h]")
    return Dataset(columns, clock)


def _record(ledger: Ledger, dataset: Dataset, **reveal) -> str:
    return record(
        ledger,
        dataset,
        source="s",
        params={},
        targets=("y",),
        reveal=reveal or None,
    )


def _strings(*values: str | None) -> np.ndarray:
    return np.array([None if v is None else "".join(list(v)) for v in values], object)


def nan_safe_blend_fit(dataset: Dataset, train, config, members) -> object:
    x = np.nan_to_num(np.column_stack(members))
    y = dataset.column(synthetic.TARGET, train)
    return synthetic.BlendModel(np.linalg.lstsq(x, y, rcond=None)[0])


def _nested(member):
    inner = dataclasses.replace(
        synthetic.blend(member, synthetic.ridge(3)), fit=nan_safe_blend_fit, name="in"
    )
    return dataclasses.replace(
        synthetic.blend(inner, synthetic.ridge(6)), fit=nan_safe_blend_fit, name="out"
    )


LAZY_FUNCTIONS = """
from tests import synthetic


def lazy_fit(dataset, train, config):
    import {helper}
    return synthetic.ridge_fit(dataset, train, config)


def lazy_predict(model, dataset, rows):
    import {helper}
    return synthetic.ridge_predict(model, dataset, rows)
"""


def _lazy_functions(scratch, tag: str):
    helper = f"lazy_helper_{tag}"
    (scratch / f"{helper}.py").write_text("K = 1\n")
    code = scratch / f"lazy_functions_{tag}.py"
    code.write_text(LAZY_FUNCTIONS.format(helper=helper))
    return cli._load(str(code)), helper


def _score(ledger: Ledger, score: str, pipeline: str, values: list[float]):
    folds = [
        {"fold": i, "label": str(i), "metrics": {"m": v}} for i, v in enumerate(values)
    ]
    payload = {"pipeline": pipeline, "folds": folds, "aggregate": {"m": 0.0}}
    ledger.append(Event.SCORE, "e", score, payload, id=score)


# Dataset ==============================================================================


def _loaded(pipeline: Pipeline, ledger: Ledger, sha: str) -> Any:
    """A recorded model through the pipeline's load, which a fitting pipeline has."""
    assert pipeline.load is not None
    return pipeline.load(ledger.get_blob(sha))


def test_ingesting_the_same_recipe_twice_appends_one_event(ledger):
    assert synthetic.dataset(ledger) == synthetic.dataset(ledger)
    assert _types(ledger) == {Event.DATASET: 1}


def test_the_dataset_id_is_the_data_not_the_recipe(ledger, dataset):
    same_rows = synthetic.dataset(ledger, seed=7)
    assert same_rows == dataset
    rows = synthetic.generate(
        start="2025-01-01", months=12, rows_per_day=20, seed=7, drift_at="2025-07-01"
    )
    targets = (synthetic.TARGET,)
    with pytest.raises(Refused, match=f"these rows are dataset {dataset}, recorded"):
        record(ledger, rows, source="other", params={"v": 2}, targets=targets)
    assert synthetic.dataset(ledger, seed=8) != dataset
    assert _types(ledger) == {Event.DATASET: 2}


def test_the_dataset_blob_opens_with_polars_alone(ledger, dataset):
    event = ledger.latest(Event.DATASET, dataset)
    assert event["payload"]["blob"]["format"] == "parquet"
    table = pl.read_parquet(
        io.BytesIO(ledger.get_blob(event["payload"]["blob"]["sha"]))
    )
    assert (
        synthetic.TARGET in table.columns and table.height == event["payload"]["rows"]
    )
    assert ledger.sql("SELECT source FROM event_dataset")[0] == {"source": "synthetic"}


def test_a_target_that_is_not_numeric_is_refused_at_ingest(ledger):
    rows = Dataset({"x": np.arange(4.0), "class": _strings("1", "2", "1", "2")})
    with pytest.raises(TypeError, match="encode labels as numbers"):
        record(ledger, rows, source="toy", params={}, targets=("class",))
    flags = Dataset({"x": np.arange(4.0), "up": np.array([True, False, True, False])})
    assert record(ledger, flags, source="toy", params={}, targets=("up",))


def test_a_string_column_hashes_by_its_values_not_its_objects():
    def dataset(*values):
        return Dataset({"c": _strings(*values), "x": np.arange(3.0)})

    a = dataset("ab", None, "c")
    assert data_id(a) == data_id(dataset("ab", None, "c"))
    assert data_id(a) != data_id(dataset("ab", "", "c"))
    assert data_id(a) != data_id(dataset("ab", None, "d"))
    assert data_id(rows_load(rows_save(a))) == data_id(a)
    with pytest.raises(Refused, match="not a str, number or None"):
        data_id(Dataset({"c": np.array([b"raw", "s"], object)}))


def test_a_column_named_ts_is_refused(ledger):
    dataset = Dataset({"ts": np.arange(5.0), "y": np.ones(5)})
    with pytest.raises(ValueError, match="clock's name"):
        rows_save(dataset)
    with pytest.raises(ValueError, match="clock's name"):
        _record(ledger, dataset)


def test_record_refuses_zero_rows(ledger):
    with pytest.raises(ValueError, match="at least one row"):
        _record(ledger, _dataset(0))


def test_record_names_its_cleaning_steps_in_the_recipe(ledger):
    rows = _dataset()
    dataset_id = record(
        ledger, rows, source="s", targets=["y"], steps=(synthetic.generate,)
    )
    recipe = ledger.latest(Event.DATASET, dataset_id)["payload"]["recipe"]
    (step,) = recipe["steps"]
    assert step["function"] == "tests.synthetic:generate"
    assert (
        "tests/synthetic.py" in step["code_keys"] and "numpy" in step["distributions"]
    )
    steps = [np.sort, len]
    recorded = record(ledger, _dataset(3), source="u", targets=["y"], steps=steps)
    recipe = ledger.latest(Event.DATASET, recorded)["payload"]["recipe"]
    assert [s["function"] for s in recipe["steps"]] == ["numpy:sort", "builtins:len"]
    assert "numpy" in recipe["steps"][0]["distributions"]
    with pytest.raises(Refused, match="recorded from source 's' with another recipe"):
        record(ledger, rows, source="s", targets=["y"])
    with pytest.raises(Refused, match="not a module-level function"):
        record(ledger, rows, source="t", targets=["y"], steps=(lambda f: f,))


def test_record_keeps_source_params_and_targets_as_the_recipe(ledger):
    dataset_id = record(ledger, _dataset(), source="s", targets=("y",))
    recipe = ledger.latest(Event.DATASET, dataset_id)["payload"]["recipe"]
    assert recipe == {"source": "s", "params": {}, "targets": {"y": None}}


def test_record_refuses_the_same_rows_under_another_recipe(ledger):
    dataset_id = record(ledger, _dataset(), source="s", targets=("y",))
    assert record(ledger, _dataset(), source="s", targets=("y",)) == dataset_id
    with pytest.raises(Refused, match="recorded from source 's' with another recipe"):
        record(ledger, _dataset(), source="t", targets=("y",))
    with pytest.raises(Refused, match="another recipe"):
        record(ledger, _dataset(), source="s", targets=("y",), params={"k": 1})
    assert _count(ledger, "event_dataset") == 1


def test_a_stratified_order_puts_each_class_in_proportion_in_every_block():
    y = np.repeat([0, 1, 2], [900, 80, 20])
    order = stratified_order(y, seed=3)
    assert sorted(order) == list(range(1000))
    blocks = y[order].reshape(10, 100)
    assert all(np.bincount(b, minlength=3).tolist() == [90, 8, 2] for b in blocks)
    assert not np.all(np.diff(order[y[order] == 0]) > 0)
    assert np.array_equal(order, stratified_order(y, seed=3))
    assert not np.array_equal(order, stratified_order(y, seed=4))


def test_a_reveal_lag_is_a_non_negative_timedelta_or_an_int_from_one(ledger):
    dataset_id = _record(ledger, _dataset(), y=np.timedelta64(3600 * 10**9, "ns"))
    payload = ledger.latest(Event.DATASET, dataset_id)["payload"]
    assert payload["recipe"]["targets"]["y"] == 3600.0
    with pytest.raises(TypeError, match="float"):
        _record(ledger, _dataset(), y=1.5)
    for lag in (datetime.timedelta(hours=-1), np.timedelta64(-1, "h")):
        with pytest.raises(ValueError, match="negative"):
            _record(ledger, _dataset(), y=lag)
    for lag in (0, -1):
        with pytest.raises(Refused, match="starts at 1; a same-date reveal is a"):
            _record(ledger, _dataset(), y=lag)


def test_record_refuses_no_targets_and_a_column_that_is_not_1d(ledger):
    with pytest.raises(Refused, match="at least one target; without one nothing"):
        record(ledger, _dataset(), source="s", params={}, targets=())
    wide = _dataset(4, w=np.zeros((4, 2)))
    with pytest.raises(Refused, match=r"\{'w': \(4, 2\)\}; a column is 1-D"):
        _record(ledger, wide)


def test_a_test_range_starts_at_a_row_kept_in_the_payload_and_the_id(ledger):
    open_id = _record(ledger, _dataset())
    by_row = record(
        ledger,
        _dataset(),
        source="s",
        params={},
        targets=("y",),
        test_from=40,
    )
    by_date = record(
        ledger,
        _dataset(),
        source="s",
        params={},
        targets=("y",),
        test_from="2025-01-02T15:30",
    )
    assert by_row == by_date != open_id
    assert ledger.latest(Event.DATASET, by_row)["payload"]["test_from"] == 40
    assert ledger.latest(Event.DATASET, open_id)["payload"]["test_from"] is None
    with pytest.raises(Refused, match="a test range starts after the first row"):
        record(
            ledger,
            _dataset(),
            source="s",
            params={},
            targets=("y",),
            test_from="2026-01-01",
        )


def test_a_test_from_row_inside_a_timestamp_starts_at_its_first_row(ledger):
    clock = np.datetime64("2025-01-01", "ns") + np.repeat(np.arange(12), 4).astype(
        "timedelta64[h]"
    )
    rows = Dataset(_dataset().columns, clock)
    kwargs = {"source": "s", "params": {}, "targets": ("y",)}
    by_row = record(ledger, rows, test_from=22, **kwargs)
    by_date = record(ledger, rows, test_from="2025-01-01T05:00", **kwargs)
    assert by_row == by_date
    assert ledger.latest(Event.DATASET, by_row)["payload"]["test_from"] == 20


def test_an_integer_reveal_lag_counts_dates_with_rows(ledger):
    rows = synthetic.generate(
        start="2025-01-01", months=12, rows_per_day=20, seed=7, drift_at="2025-07-01"
    )

    def recorded(reveal=None):
        return record(
            ledger,
            rows,
            source="synthetic",
            params={},
            targets=(synthetic.TARGET,),
            reveal=reveal,
        )

    by_date = recorded({synthetic.TARGET: 1})
    by_time = recorded({synthetic.TARGET: datetime.timedelta(1)})
    assert by_date != by_time != recorded()
    recipe = ledger.events(Event.DATASET, key=by_date)[0]["payload"]["recipe"]
    assert recipe["targets"][synthetic.TARGET] == {"dates": 1}
    evaluation = synthetic.evaluation(by_date)
    base = synthetic.ridge(1)
    known = synthetic.featured(base, synthetic.label_one_date_back, "known")
    early = synthetic.featured(base, synthetic.label_one_row_back, "early")
    report = _run(ledger, evaluation, known, early)
    assert set(report.failed) == {"early"}
    assert "before its reveal lag" in report.failed["early"]
    dataset = load(ledger, by_date)
    at = dataset.index_of("2025-03-03")
    masked = dataset.masked({synthetic.TARGET: 1}, at).columns[synthetic.TARGET]
    assert np.isnan(masked[at:]).all() and not np.isnan(masked[:at]).any()
    masked = dataset.masked({synthetic.TARGET: 2}, at).columns[synthetic.TARGET]
    assert np.isnan(masked[at - 20]) and not np.isnan(masked[at - 21])


# Declarations =========================================================================


def test_a_pipeline_name_is_a_label_and_a_config_change_is_a_new_id():
    a = synthetic.ridge(3)
    assert a.named("other").id == a.id
    assert a.with_params(alpha=2.0).id != a.id


def test_the_package_exports_what_a_project_imports():
    assert sorted(ml_lab.__all__) == [
        "Dataset",
        "Evaluation",
        "Factor",
        "FitView",
        "Fitted",
        "Fold",
        "Ledger",
        "Pipeline",
        "Prepared",
        "Range",
        "Response",
        "Rule",
        "Scorer",
        "Segments",
        "Stage",
        "changes",
        "effects",
        "factorial",
        "inner_split",
        "leave_one_out",
        "load",
        "mean_blend",
        "merge",
        "note",
        "paired",
        "paired_metric",
        "paired_sets",
        "pipeline_fields",
        "predictions",
        "rank_blend",
        "record",
        "smallest_detectable",
    ]
    assert ml_lab.record is record and ml_lab.Fold is splits.Fold


def test_an_evaluation_names_its_dataset_by_an_id_prefix(ledger, dataset, evaluation):
    short = dataclasses.replace(evaluation, dataset_id=dataset[:6])
    assert _run(ledger, short, synthetic.ridge(1)).scores_recorded == 1
    assert ledger.sql("SELECT dataset FROM event_evaluation")[0]["dataset"] == dataset
    assert _run(ledger, evaluation, synthetic.ridge(1)).run == ""
    other = synthetic.dataset(ledger, seed=8)
    common = os.path.commonprefix([dataset, other])
    both = dataclasses.replace(evaluation, dataset_id=common)
    with pytest.raises(Refused, match=f"2 matches .*prefix: {dataset}, {other}"):
        _run(ledger, both, synthetic.ridge(1))
    unknown = dataclasses.replace(evaluation, dataset_id="zzz")
    with pytest.raises(Refused, match="dataset zzz: 0 matches .*lab ingest first"):
        _run(ledger, unknown, synthetic.ridge(1))


def test_adding_a_defaulted_field_keeps_the_id_and_a_rename_reaches_the_views(
    ledger, evaluation
):
    old = dataclasses.make_dataclass("Config", [("alpha", float)], frozen=True)
    new = dataclasses.make_dataclass(
        "Config",
        [
            ("alpha", float),
            ("include", tuple, dataclasses.field(default=())),
            ("clip", float, dataclasses.field(default=math.nan)),
        ],
        frozen=True,
    )
    assert identity.content_hash(old(1.0)) == identity.content_hash(new(1.0))
    assert identity.content_hash(new(1.0, ("x",))) != identity.content_hash(old(1.0))
    _run(ledger, evaluation, synthetic.ridge(1))
    _run(ledger, evaluation, synthetic.ridge(1).named("renamed"))
    assert set(_latest(ledger, evaluation)) == {"renamed"}
    assert _count(ledger, "event_pipeline") == 1
    assert len(ledger.events(Event.PIPELINE)) == 2


def test_a_config_class_its_function_does_not_import_is_refused(ledger, evaluation):
    @dataclasses.dataclass(frozen=True)
    class Far:
        train_window_months: int = 3
        alpha: float = 1.0

    far = dataclasses.replace(synthetic.ridge(3), params=Far())
    with pytest.raises(Refused, match="define it beside the fit function"):
        _run(ledger, evaluation, synthetic.ridge(1), far)
    deep = dataclasses.replace(
        synthetic.ridge(3),
        params=synthetic.RidgeConfig(3, 1.0, ({"far": Far()},)),  # type: ignore[arg-type]
    )
    with pytest.raises(Refused, match="Far is defined in tests/test_ledger_story.py"):
        _run(ledger, evaluation, deep)
    with pytest.raises(Refused, match="define it beside the scorer function"):
        _run(
            ledger,
            dataclasses.replace(evaluation, scorer_params=Far()),
            synthetic.ridge(1),
        )
    scaled = dataclasses.replace(
        synthetic.ridge(3), postprocess=synthetic.scale, postprocess_config=Far()
    )
    with pytest.raises(Refused, match="define it beside the postprocess function"):
        _run(ledger, evaluation, scaled)
    assert _types(ledger) == {Event.DATASET: 1}


HELD_FUNCTIONS = """
import dataclasses

from tests import synthetic


@dataclasses.dataclass(frozen=True)
class Cfg:
    knobs: tuple = ()


def fit(dataset, train, config):
    model = synthetic.ridge_fit(dataset, train, synthetic.RidgeConfig(1, 1.0))
    return synthetic.RidgeModel(model.weights * config.knobs[0]["by"](), model.bias)
"""

HELD_KNOBS = """
import dataclasses


def scale():
    return 1.0


@dataclasses.dataclass(frozen=True)
class Inner:
    scale: float = 1.0
"""


def test_a_function_a_config_holds_at_any_depth_joins_the_fit_closure(
    ledger, evaluation, scratch
):
    (scratch / "functions_held.py").write_text(HELD_FUNCTIONS)
    (scratch / "knobs_held.py").write_text(HELD_KNOBS)
    functions = cli._load(str(scratch / "functions_held.py"))
    knobs = cli._load(str(scratch / "knobs_held.py"))
    config = functions.Cfg(({"by": knobs.scale},))
    held = dataclasses.replace(synthetic.ridge(1), fit=functions.fit, params=config)
    first = _run(ledger, evaluation, held)
    assert first.fits_computed > 0 and _run(ledger, evaluation, held).run == ""
    (scratch / "knobs_held.py").write_text(HELD_KNOBS.replace("1.0", "-1.0", 1))
    assert _run(ledger, evaluation, held).fits_computed == first.fits_computed
    inner = dataclasses.replace(held, params=functions.Cfg((knobs.Inner(),)))
    with pytest.raises(Refused, match="Inner is defined in .*knobs_held.py, which the"):
        _run(ledger, evaluation, inner)


@pytest.mark.parametrize(
    "broken",
    [
        dataclasses.replace(synthetic.ridge(1), features=("f0_lag",)),
        _nested(dataclasses.replace(synthetic.ridge(1), predict="ridge_predict")),
    ],
    ids=["features", "member of a member's predict"],
)
def test_a_slot_that_is_not_a_function_is_refused_before_anything_is_written(
    ledger, evaluation, broken
):
    with pytest.raises(Refused, match="holds a str, not a function"):
        _run(ledger, evaluation, broken)
    assert _types(ledger) == {Event.DATASET: 1}


def test_a_lambda_a_closure_or_a_partial_in_a_slot_is_refused(ledger, evaluation):
    def local_fit(dataset, train, config):
        return synthetic.ridge_fit(dataset, train, config)

    for slot, held in [
        ("features", lambda dataset: {}),
        ("fit", local_fit),
        ("predict", functools.partial(synthetic.ridge_predict)),
    ]:
        p = dataclasses.replace(synthetic.ridge(1), **{slot: held})
        with pytest.raises(Refused, match="is not a module-level function of"):
            _run(ledger, evaluation, p)
    message = "<lambda>' is not a module-level function of tests.test_ledger_story"
    with pytest.raises(Refused, match=message):
        identity.function_ref(lambda: None)
    assert identity.function_ref(synthetic.ridge_fit) == "tests.synthetic:ridge_fit"
    assert _types(ledger) == {Event.DATASET: 1}


@pytest.mark.parametrize("dry", [False, True])
def test_a_split_whose_folds_moved_under_one_declaration_is_refused(
    ledger, dataset, evaluation, monkeypatch, dry
):
    _run(ledger, evaluation, synthetic.ridge(1))
    folds = evaluation.split.folds(load(ledger, dataset))
    monkeypatch.setattr(type(evaluation.split), "folds", lambda self, s: folds[1:])
    with pytest.raises(Refused, match="yields other folds") as refused:
        _run(ledger, evaluation, synthetic.ridge(3), dry=dry)
    assert "ml_lab.splits:CalendarWalkForward" in str(refused.value)
    assert "delete" not in str(refused.value)


def test_a_blend_fit_of_three_parameters_predicts_no_train_range_and_four_do(
    ledger, evaluation
):
    fixed = dataclasses.replace(
        synthetic.blend(synthetic.ridge(1), synthetic.ridge(3)),
        fit=synthetic.equal_fit,
        name="equal",
    )
    _run(ledger, evaluation, fixed)
    assert _count(ledger, "event_prediction") == _count(ledger, "event_fit")
    assert "equal" in _latest(ledger, evaluation)
    learned = dataclasses.replace(fixed, fit=synthetic.blend_fit, name="learned")
    assert not _run(ledger, evaluation, learned).failed
    members = (
        "SELECT json_extract(payload, '$.member_predictions') AS members FROM event "
        "WHERE type = 'fit_computed' AND json_extract(payload, '$.pipeline') = ?"
    )
    assert all(r["members"] is None for r in ledger.sql(members, (fixed.id,)))
    assert all(r["members"] is not None for r in ledger.sql(members, (learned.id,)))


def test_a_learned_blend_fits_on_its_members_out_of_fold_predictions(
    ledger, evaluation
):
    one, three = synthetic.ridge(1), synthetic.ridge(3)
    learned = synthetic.blend(one, three)
    assert not _run(ledger, evaluation, learned).failed
    folds = json.loads(
        ledger.sql("SELECT folds FROM event_evaluation WHERE id = ?", (evaluation.id,))[
            0
        ]["folds"]
    )
    for fold in folds:
        inner = ledger.sql(
            "SELECT train FROM event_fit WHERE pipeline = ? AND label LIKE ?",
            (one.id, f"{fold['label']} oof %"),
        )
        assert len(inner) == splits.OOF_SPLITS
        recorded = ledger.sql(
            "SELECT json_extract(payload, '$.member_predictions') AS members "
            "FROM event WHERE type = 'fit_computed' "
            "AND json_extract(payload, '$.pipeline') = ? "
            "AND json_extract(payload, '$.label') = ?",
            (learned.id, fold["label"]),
        )
        members = json.loads(recorded[0]["members"])
        assert len(members) == 2
        blocks = []
        for pred_id in members[0]:
            row = ledger.sql(
                "SELECT fit, range_start, range_end FROM event_prediction WHERE id = ?",
                (pred_id,),
            )[0]
            train = json.loads(
                ledger.sql("SELECT train FROM event_fit WHERE id = ?", (row["fit"],))[
                    0
                ]["train"]
            )
            block = (row["range_start"], row["range_end"])
            assert all(hi <= block[0] or lo >= block[1] for lo, hi in train)
            blocks.append(block)
        covered = sum(hi - lo for lo, hi in blocks)
        assert covered == sum(hi - lo for lo, hi in fold["train"])
        assert blocks == sorted(blocks)


def test_a_rank_blend_ranks_against_its_members_train_predictions(ledger, evaluation):
    one, three = synthetic.ridge(1), synthetic.ridge(3)
    ranked = ml_lab.rank_blend(one, three, name="ranked")
    report = _run(ledger, evaluation, ranked)
    assert not report.failed, report.failed
    values = ml_lab.predictions(ledger, evaluation.id, ranked.id).values
    assert values.min() > 0 and values.max() <= 1
    with pytest.raises(Refused, match="at least two members"):
        ml_lab.rank_blend(one)


def test_lab_run_summarises_each_evaluation_against_a_reference(
    ledger, dataset, scratch, capsys
):
    shared = scratch / "ref.py"
    shared.write_text(
        "from tests import synthetic\n"
        "pipelines = [synthetic.ridge(1), synthetic.ridge(3)]\n"
        "def evaluations(d):\n    return [synthetic.evaluation(d)]\n"
    )
    args = ["--root", str(ledger.root), "run", str(shared)]
    assert cli.main([*args, "--reference", "ridge_1m"]) == 0
    out = capsys.readouterr().out
    line = (
        r"^  pnl ridge_3m: \S+ ±\S+ over \d+ folds, fit \S+ s; "
        r"delta [+-]\S+ ±\S+, t [+-]\S+, wins "
    )
    found = re.search(
        line + r"\d+/(\d+) vs ridge_1m, smallest detectable (\S+); score \w+$",
        out,
        re.M,
    )
    assert found, out
    (pair,) = ledger.sql(
        "SELECT delta_std, n_folds FROM head_to_head WHERE name = 'ridge_3m' "
        "AND reference_name = 'ridge_1m' AND metric = 'pnl'"
    )
    reach = ml_lab.smallest_detectable(pair["delta_std"], pair["n_folds"])
    assert int(found[1]) == pair["n_folds"] and found[2] == f"{reach:.5g}"
    assert cli.main(args) == 0
    assert re.search(
        r"^  pnl ridge_3m: \S+ ±\S+ over \d+ folds, fit \S+ s; score \w+$",
        capsys.readouterr().out,
        re.M,
    )
    twice = scratch / "twice.py"
    twice.write_text("from tests import synthetic\npipelines = [synthetic.ridge(1)]\n")
    assert cli.main([*args, str(twice), "--reference", "ridge_1m"]) == 0
    assert "vs ridge_1m" in capsys.readouterr().out
    assert cli.main([*args, "--reference", "nope"]) == 1
    assert "matches 0 of the pipelines run" in capsys.readouterr().err


def test_a_pair_whose_fits_ran_on_two_hosts_is_flagged(
    ledger, dataset, scratch, capsys, monkeypatch
):
    module = scratch / "hosts.py"
    module.write_text(
        "from tests import synthetic\n"
        "pipelines = [synthetic.ridge(1), synthetic.ridge(3)]\n"
        "def evaluations(d):\n    return [synthetic.evaluation(d)]\n"
    )
    evaluation = synthetic.evaluation(dataset)
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    monkeypatch.setattr(platform, "node", lambda: "another-host")
    args = ["--root", str(ledger.root), "run", str(module), "--reference", "ridge_1m"]
    assert cli.main(args) == 0
    assert re.search(r"vs ridge_1m \(fits on several hosts\)", capsys.readouterr().out)
    flagged = {
        (r["name"], r["reference_name"]): r["mixed_hosts"]
        for r in ledger.sql(
            "SELECT name, reference_name, mixed_hosts FROM head_to_head "
            "WHERE metric = 'pnl'"
        )
    }
    assert flagged[("ridge_3m", "ridge_1m")] == flagged[("ridge_6m", "ridge_3m")] == 1
    assert flagged[("ridge_6m", "ridge_1m")] == flagged[("ridge_1m", "ridge_6m")] == 0
    hosts = {r["hosts"] for r in ledger.sql("SELECT hosts FROM score_host")}
    assert hosts == {1}


def test_a_dry_run_counts_shared_work_once_as_the_run_does(
    ledger, dataset, scratch, capsys
):
    shared = scratch / "shared.py"
    shared.write_text(
        "import dataclasses\nfrom tests import synthetic\n"
        "one, three = synthetic.ridge(1), synthetic.ridge(3)\n"
        "scaled = dataclasses.replace(one, postprocess=synthetic.scale, "
        "postprocess_config=2.0, name='scaled')\n"
        "pipelines = [one, three, scaled, synthetic.blend(one, three)]\n"
        "def evaluations(d):\n"
        "    return [dataclasses.replace(synthetic.evaluation(d, cost=c), name=f'c{c}')"
        " for c in (0.001, 0.01)]\n"
    )
    args = ["--root", str(ledger.root), "run", str(shared)]
    counts = r"(?<!reused )fits (\d+), predictions (\d+), scores (\d+)"
    assert cli.main([*args, "--dry-run"]) == 0
    dry = re.findall(counts, capsys.readouterr().out)
    assert cli.main(args) == 0
    real = re.findall(counts, capsys.readouterr().out)
    assert dry == real and dry[1] == ("0", "0", "4")


def test_lab_run_refuses_a_lambda_once(ledger, dataset, scratch, capsys):
    probe = scratch / "probe.py"
    probe.write_text(
        "import dataclasses\nfrom tests import synthetic\n"
        "bare = lambda dataset: {}\n"
        "pipelines = [dataclasses.replace(synthetic.ridge(3), features=bare)]\n"
        "def evaluations(d):\n"
        "    return [dataclasses.replace(synthetic.evaluation(d, cost=c), name=f'c{c}')"
        " for c in (0.001, 0.01)]\n"
    )
    assert cli.main(["--root", str(ledger.root), "run", str(probe)]) == 1
    err = capsys.readouterr().err
    assert err.count("lab run:") == 1
    assert "'<lambda>' is not a module-level function of probe" in err
    assert _types(ledger) == {Event.DATASET: 1}


def test_one_lab_run_scores_every_pipeline_under_each_named_evaluation(
    ledger, dataset, scratch, capsys
):
    sweep = scratch / "sweep.py"
    sweep.write_text(
        "import dataclasses\nfrom tests import synthetic\n"
        "pipelines = synthetic.pipelines[:2]\n"
        "def evaluations(d):\n"
        "    return [dataclasses.replace(synthetic.evaluation(d, cost=c), name=f'c{c}')"
        " for c in (0.001, 0.01)]\n"
    )
    assert cli.main(["--root", str(ledger.root), "run", str(sweep)]) == 0
    out = capsys.readouterr().out
    assert re.search(r"evaluation [0-9a-f]{16} c0\.001\n", out) and " c0.01\n" in out
    assert [m.group(1) for m in re.finditer(r"pipeline [0-9a-f]{16} (\w+)\n", out)] == [
        p.name for p in synthetic.pipelines[:2]
    ]
    rows = ledger.sql(
        "SELECT evaluation_name AS e, COUNT(*) AS n FROM score_latest GROUP BY 1"
    )
    assert {r["e"]: r["n"] for r in rows} == {"c0.001": 2, "c0.01": 2}
    assert _count(ledger, "event_fit") == 2 * len(
        synthetic.evaluation(dataset).split.folds(load(ledger, dataset))
    )


def test_any_evaluation_field_change_is_a_new_evaluation_id(dataset, evaluation):
    cost = synthetic.evaluation(dataset, cost=0.01)
    one = dataclasses.replace(
        evaluation, split=dataclasses.replace(evaluation.split, horizon=2)
    )
    assert len({evaluation.id, cost.id, one.id}) == 3


def test_the_schedule_is_embargoed_and_stored_once_in_the_evaluation_event(
    ledger, dataset, evaluation
):
    data = load(ledger, dataset)
    folds = evaluation.split.folds(data)
    assert len(folds) >= evaluation.split.min_folds
    for fold in folds:
        skipped = synthetic.clock(data)[fold.train[-1][1] : fold.test[0]]
        assert len(np.unique(skipped)) == evaluation.split.embargo_timestamps
    _run(ledger, evaluation, synthetic.ridge(3))
    stored = ledger.latest(Event.EVALUATION, evaluation.id)["payload"]
    assert (
        len(stored["folds"]) == len(folds)
        and stored["metrics"] == evaluation.scorer.directions
    )
    config = ledger.sql("SELECT scorer_params FROM event_evaluation")[0][
        "scorer_params"
    ]
    assert json.loads(config) == {
        "__type__": "tests.synthetic:SimConfig",
        "cost": 0.001,
    }


def test_row_splits_make_disjoint_embargoed_folds(ledger, dataset):
    data = load(ledger, dataset)
    n = data.rows
    folds = splits.ContiguousKFold(n_splits=4, embargo_rows=10).folds(data)
    assert [f.label for f in folds] == [f"block {i}" for i in range(4)]
    assert folds[0].train == ((folds[0].test[1] + 10, n),)
    middle = folds[1]
    lo, hi = middle.test
    assert middle.train == ((0, lo - 10), (hi + 10, n))
    assert sum(hi - lo for lo, hi in (f.test for f in folds)) == n
    (hold,) = splits.Holdout(train_size=0.8, embargo_rows=5).folds(data)
    cut = data.boundary(round(0.8 * n))
    assert cut is not None
    assert hold.train == ((0, cut),) and hold.test[0] == cut + 5


def test_row_splits_cut_on_timestamp_boundaries():
    stamps = np.datetime64("2000-01-01T00:00:00", "s") + np.arange(10).astype(
        "timedelta64[s]"
    )
    dataset = Dataset({"x": np.zeros(70)}, np.repeat(stamps, 7))
    folds = splits.ContiguousKFold(n_splits=3).folds(dataset)
    assert [f.test for f in folds] == [(0, 21), (21, 42), (42, 70)]
    (hold,) = splits.Holdout(0.75).folds(dataset)
    assert hold.train == ((0, 49),) and hold.test == (49, 70)
    (walk,) = splits.WalkForward(45, 70, 20, min_folds=1).folds(dataset)
    assert walk.train == ((0, 42),) and walk.test == (42, 63)
    bare = Dataset({"x": np.zeros(70)})
    assert splits.Holdout(0.75).folds(bare)[0].train == ((0, 52),)
    assert splits.Holdout(52).folds(bare) == splits.Holdout(0.75).folds(bare)
    assert splits.Holdout(49).folds(dataset) == splits.Holdout(0.75).folds(dataset)
    blocks = splits.ContiguousKFold(n_splits=3, train_size=49).folds(dataset)
    assert [f.test for f in blocks] == [(0, 14), (14, 28), (28, 49)]
    with pytest.raises(Refused, match="a fraction, or an int count of rows"):
        splits.Holdout(True).folds(bare)


def test_a_grouped_split_cuts_on_group_starts_and_refuses_a_recurring_group():
    groups = np.repeat([3, 1, 4, 5, 9], [7, 13, 5, 11, 4])
    dataset = Dataset({"g": groups, "x": np.zeros(40)})
    folds = splits.ContiguousKFold(n_splits=3, group="g").folds(dataset)
    assert [f.test for f in folds] == [(0, 7), (7, 25), (25, 40)]
    (hold,) = splits.Holdout(0.6, group="g").folds(dataset)
    assert hold.train == ((0, 20),) and hold.test == (20, 40)
    mixed = Dataset({"g": np.array([1, 1, 2, 1]), "x": np.zeros(4)})
    with pytest.raises(Refused, match="group g=1 recurs at row 3 after another"):
        splits.Holdout(group="g").folds(mixed)


def test_a_kfold_stops_where_holdout_cuts_and_keeps_its_id(ledger, dataset):
    data = load(ledger, dataset)
    folds = splits.ContiguousKFold(n_splits=5, train_size=0.8).folds(data)
    (hold,) = splits.Holdout(train_size=0.8).folds(data)
    ends = [hi for f in folds for _, hi in [*f.train, f.test]]
    assert max(ends) == hold.train[0][1]
    assert identity.content_hash(
        splits.ContiguousKFold(n_splits=5)
    ) == identity.content_hash(splits.ContiguousKFold(n_splits=5, train_size=1.0))


def test_a_kfold_tiles_the_rows_after_the_external_rows_and_never_scores_it():
    dataset = Dataset({"x": np.zeros(70)}, external_rows=10)
    folds = splits.ContiguousKFold(n_splits=3).folds(dataset)
    assert [f.test for f in folds] == [(10, 30), (30, 50), (50, 70)]
    assert all(f.train[0][0] == 0 and f.train[0][1] >= 10 for f in folds)
    plain = splits.ContiguousKFold(n_splits=3).folds(Dataset({"x": np.zeros(60)}))
    assert [(lo - 10, hi - 10) for f in folds for lo, hi in [f.test]] == [
        f.test for f in plain
    ]
    with pytest.raises(Refused, match="inside the dataset's 10 external rows"):
        splits.ContiguousKFold(n_splits=3, train_size=10).folds(dataset)


def test_the_out_of_fold_cut_skips_the_external_rows_and_trains_on_it():
    view = FitView(Dataset({"x": np.zeros(70)}, external_rows=10), ((0, 70),))
    folds = splits.oof_folds(view, ((0, 70),), "block 0")
    assert [f.test for f in folds] == [(10, 22), (22, 34), (34, 46), (46, 58), (58, 70)]
    assert folds[0].train == ((0, 10), (22, 70))
    assert folds[-1].train == ((0, 58),)
    assert splits.inner_split(view, ((0, 70),), 30) == (((0, 40),), (40, 70))
    with pytest.raises(Refused, match="after the dataset's 10 external rows"):
        splits.inner_split(view, ((0, 70),), 65)


def test_external_rows_is_recorded_snapped_and_enters_the_id(ledger):
    open_id = _record(ledger, _dataset())
    kwargs: dict[str, Any] = {"source": "s", "params": {}, "targets": ("y",)}
    headed = record(ledger, _dataset(), external_rows=4, **kwargs)
    assert headed != open_id
    assert ledger.latest(Event.DATASET, headed)["payload"]["external_rows"] == 4
    assert load(ledger, headed).external_rows == 4
    assert load(ledger, open_id).external_rows == 0
    heads = ledger.sql("SELECT id, external_rows FROM event_dataset")
    assert {r["id"]: r["external_rows"] for r in heads} == {open_id: 0, headed: 4}
    clock = np.datetime64("2025-01-01", "ns") + np.repeat(np.arange(12), 4).astype(
        "timedelta64[h]"
    )
    snapped = record(
        ledger, Dataset(_dataset().columns, clock), external_rows=22, **kwargs
    )
    assert ledger.latest(Event.DATASET, snapped)["payload"]["external_rows"] == 20
    with pytest.raises(
        Refused, match="no row to judge before the test range at row 40"
    ):
        record(ledger, _dataset(), external_rows=40, test_from=40, **kwargs)
    with pytest.raises(Refused, match="no row to judge before the end at row 48"):
        record(ledger, _dataset(), external_rows=48, **kwargs)
    with pytest.raises(TypeError, match="a count of leading rows"):
        record(ledger, _dataset(), external_rows=kwargs.get("none", 4.0), **kwargs)


def _headed(ledger: Ledger, head: int = 200) -> tuple[str, int]:
    rows = synthetic.generate(
        start="2025-01-01", months=12, rows_per_day=20, seed=7, drift_at="2025-07-01"
    )
    dataset = record(
        ledger,
        rows,
        source="synthetic",
        params={"head": head},
        targets=(synthetic.TARGET,),
        external_rows=head,
    )
    return dataset, rows.rows


def test_an_evaluation_that_scores_an_external_row_is_refused(ledger):
    dataset, n = _headed(ledger)
    split = splits.Holdout(train_size=100)
    with pytest.raises(
        Refused,
        match=rf"fold holdout validates rows 100 to {n}, inside the dataset's 200 ",
    ):
        _run(ledger, synthetic.evaluation(dataset, split=split), synthetic.ridge(1))


def test_a_fit_reads_the_external_rows_on_its_view(ledger):
    dataset, n = _headed(ledger)
    split = splits.ContiguousKFold(n_splits=3)
    folds = split.folds(load(ledger, dataset))
    assert folds[0].test[0] == 200 and folds[-1].test[1] == n
    headed = dataclasses.replace(
        synthetic.ridge(0), fit=synthetic.headed_fit, name="headed"
    )
    assert not _run(ledger, synthetic.evaluation(dataset, split=split), headed).failed
    facts = ledger.sql(
        "SELECT json_extract(facts, '$.external_rows') AS head FROM event_fit "
        "WHERE pipeline = ?",
        (headed.id,),
    )
    assert len(facts) == 3 and all(r["head"] == 200 for r in facts)


def test_a_fit_with_features_reads_the_external_rows_on_its_view(ledger):
    dataset, n = _headed(ledger)
    rows = load(ledger, dataset)
    train = ((0, 300), (400, n))
    assert splits.judged(rows, train) == ((200, 300), (400, n))
    assert splits.external(rows, train) == ((0, 200),)
    assert splits.judged(rows, ((0, 150),)) == ()
    assert splits.external(rows, ((250, n),)) == ()
    split = splits.ContiguousKFold(n_splits=3)
    headed = dataclasses.replace(synthetic.ridge(0), fit=synthetic.headed_fit)
    featured = synthetic.featured(headed, synthetic.doubled_f0, "headed_x2")
    assert not _run(ledger, synthetic.evaluation(dataset, split=split), featured).failed
    facts = ledger.sql(
        "SELECT json_extract(facts, '$.external_rows') AS head FROM event_fit "
        "WHERE pipeline = ?",
        (featured.id,),
    )
    assert len(facts) == 3 and all(r["head"] == 200 for r in facts)


def test_a_clockless_dataset_fits_on_segments_and_refuses_walk_forward(ledger):
    bare = Dataset(
        {
            "f0": np.arange(100.0),
            "f1": np.ones(100),
            "f2": np.zeros(100),
            "ret_1": np.arange(100.0),
        }
    )
    assert bare.matrix(("f0", "f1"), ((0, 10), (90, 100))).shape == (20, 2)
    assert bare.matrix(("f0",)).shape == (100, 1) and bare.column("f1").sum() == 100
    with pytest.raises(Refused, match="no timestamps; use a row-based split"):
        splits.CalendarWalkForward(first_cutoff="2025-01-01").folds(bare)
    train = ((0, 50), (60, 100))
    view = ml_lab.FitView(bare.train_view(train), train)
    assert synthetic.ridge_fit(
        view, train, synthetic.RidgeConfig(0, 1.0)
    ).weights.shape == (3,)


def test_row_walk_forward_steps_by_rows(ledger, dataset):
    data = load(ledger, dataset)
    plain = splits.WalkForward(
        first_cutoff_rows=1000, step_rows=500, test_rows=500, embargo_rows=10
    )
    folds = plain.folds(data)
    assert len(folds) == (data.rows - 1000) // 500
    assert folds[0].train == ((0, 990),) and folds[0].test == (1000, 1500)
    assert folds[1].label == "row 1500"
    later = dataclasses.replace(plain, horizon=2).folds(data)
    assert [f.test for f in later] == [f.test for f in folds[1:]]
    assert [f.train for f in later] == [f.train for f in folds[:-1]]
    sliding = dataclasses.replace(plain, max_train_rows=600).folds(data)
    assert [f.train for f in sliding[:2]] == [((390, 990),), ((890, 1490),)]
    evaluation = synthetic.evaluation(dataset, split=plain)
    report = _run(ledger, evaluation, synthetic.ridge(0))
    assert report.fits_computed == len(folds) and report.scores_recorded == 1


def test_a_day_walk_forward_steps_over_dates_with_rows():
    days = np.array(
        [
            "2019-06-07",
            "2019-06-10",
            "2019-06-11",
            "2019-06-12",
            "2019-06-13",
            "2019-06-14",
        ],
        "datetime64[D]",
    )
    hours = np.array([9, 15], "timedelta64[h]")
    dataset = Dataset({"x": np.arange(12.0)}, (days[:, None] + hours).ravel())
    folds = splits.CalendarWalkForward("2019-06-08", unit="day", min_folds=1).folds(
        dataset
    )
    assert [f.label for f in folds] == [f"2019-06-1{d}" for d in range(5)]
    assert folds[0].test == (2, 4) and folds[0].train == ((0, 2),)
    assert folds[-1].test == (10, 12)
    with pytest.raises(Refused, match=r"no train rows: \['2019-06-07'\]"):
        splits.CalendarWalkForward("2019-06-07", unit="day", min_folds=1).folds(dataset)
    with pytest.raises(Refused, match="0 months from the first cutoff"):
        splits.CalendarWalkForward("2019-06-12").folds(dataset)


def test_a_calendar_split_stops_at_end_and_embargoes_whole_timestamps():
    d = np.arange(np.datetime64("2021-01-04"), np.datetime64("2022-06-25"))
    d = d[np.is_busday(d)]
    dataset = Dataset({"x": np.arange(d.size, dtype=float)}, d)
    folds = splits.CalendarWalkForward(
        "2021-03-01",
        step=2,
        test_units=2,
        embargo_timestamps=2,
        end="2021-12-06",
        min_folds=1,
    ).folds(dataset)
    last = max(synthetic.clock(dataset)[f.test[1] - 1] for f in folds)
    assert last < np.datetime64("2021-12-06")
    gaps = [
        len(np.unique(synthetic.clock(dataset)[f.train[0][1] : f.test[0]]))
        for f in folds
    ]
    assert gaps == [2] * len(folds) and len(folds) == 4


def test_a_calendar_split_rolls_a_train_window_of_whole_units():
    d = np.arange(np.datetime64("2021-01-04"), np.datetime64("2022-06-25"))
    d = d[np.is_busday(d)]
    dataset = Dataset({"x": np.arange(d.size, dtype=float)}, d)
    growing = splits.CalendarWalkForward("2021-06-01", end="2022-01-01")
    rolling = dataclasses.replace(growing, train_units=3)
    folds = rolling.folds(dataset)
    assert [f.test for f in folds] == [f.test for f in growing.folds(dataset)]
    for fold in folds:
        cutoff = dates.as_date(fold.label)
        start, end = fold.train[0]
        assert start == dataset.index_of(dates.add_months(cutoff, -3))
        assert end == dataset.index_of(cutoff)
    days = splits.CalendarWalkForward("2021-06-01", unit="day", train_units=5)
    for fold in days.folds(dataset)[:3]:
        start, end = fold.train[0]
        assert end - start == 5
    assert rolling != growing and rolling.train_units == 3
    with pytest.raises(Refused, match="train_units"):
        dataclasses.replace(growing, train_units=0).folds(dataset)


def test_a_month_split_that_drops_the_tail_says_how_to_score_it(ledger, dataset):
    data = load(ledger, dataset)
    split = splits.CalendarWalkForward(first_cutoff="2025-11-01", horizon=2)
    with pytest.raises(Refused, match="set end=2026-01-01 or later") as info:
        split.folds(data)
    assert "use unit='day'" in str(info.value)


def test_a_later_horizon_scores_the_next_window_and_shares_every_fit(
    ledger, dataset, evaluation
):
    data = load(ledger, dataset)
    later = dataclasses.replace(
        evaluation, split=dataclasses.replace(evaluation.split, horizon=2)
    )
    near, far = evaluation.split.folds(data), later.split.folds(data)
    assert [f.train for f in far] == [f.train for f in near[:-1]]
    assert [f.test for f in far] == [f.test for f in near[1:]]
    _run(ledger, evaluation, synthetic.ridge(3))
    report = _run(ledger, later, synthetic.ridge(3))
    assert report.fits_computed == 0 and report.fits_reused == len(far)
    assert report.predictions_computed == len(far) and report.scores_recorded == 1


def test_the_clock_keeps_nanoseconds_and_the_dataset_id_sees_them():
    t0 = np.datetime64("2019-06-10T09:00:00", "ns")
    a = Dataset({"x": np.zeros(2)}, t0 + np.array([1, 2], "timedelta64[ns]"))
    b = Dataset({"x": np.zeros(2)}, t0 + np.array([1, 3], "timedelta64[ns]"))
    assert data_id(a) != data_id(b)
    assert np.array_equal(synthetic.clock(rows_load(rows_save(a))), synthetic.clock(a))


# Identity =============================================================================


def test_a_docstring_edit_keeps_the_code_key_and_a_code_edit_moves_it():
    source = b'def f(x):\n    """Adds one."""\n    return x + 1\n'
    reworded = b'def f(x):\n    """Adds\n    one more."""\n    return x + 1\n'
    assert identity.code_key(source) == identity.code_key(reworded)
    assert identity.code_key(source) == identity.code_key(
        b'def f(x):\n    ""\n    return x + 1\n'
    )
    assert identity.code_key(source) == identity.code_key(
        b"def f(x):\n    return x+1\n"
    )
    assert identity.code_key(source) != identity.code_key(
        b'def f(x):\n    """Adds one."""\n    return x + 2\n'
    )


def test_two_dataclasses_with_one_qualname_in_two_modules_differ():
    source = """
        import dataclasses
        @dataclasses.dataclass(frozen=True)
        class Split:
            rows: int
    """
    a = _module("twin_split_a", source)
    b = _module("twin_split_b", source)
    assert identity.content_hash(a.Split(5)) != identity.content_hash(b.Split(5))


def test_dict_keys_keep_their_type():
    assert identity.content_hash({1: 0.5}) != identity.content_hash({"1": 0.5})
    assert identity.content_hash({1: 0.5}) != identity.content_hash({"int:1": 0.5})
    assert identity.canonical({1: "a", "1": "b"}) == {"1": "b", '["int", 1]': "a"}


def test_signature_annotations_and_import_order_keep_the_code_key():
    source = b"import os\nimport re\n\ndef f(x: int) -> int:\n    return x\n"
    reworded = b"import re\nimport os\n\ndef f(x: 'float') -> float:\n    return x\n"
    assert identity.code_key(source) == identity.code_key(reworded)
    assert identity.code_key(source) != identity.code_key(
        source.replace(b"return x", b"return x + 1")
    )


def test_a_default_the_memo_cannot_see_stays_in_the_id():
    source = """
        import dataclasses
        @dataclasses.dataclass(frozen=True)
        class Knob:
            scale: float = 1.0
    """
    knob = _module("sourceless_knob", source).Knob()
    assert identity.canonical(knob) == {
        "__type__": "sourceless_knob:Knob",
        "scale": 1.0,
    }
    assert identity.canonical(synthetic.BlendConfig()) == {
        "__type__": "tests.synthetic:BlendConfig"
    }


def test_a_reached_module_the_memo_cannot_see_is_refused(tmp_path, monkeypatch):
    for directory in ("lib", "root"):
        (tmp_path / directory).mkdir()
        monkeypatch.syspath_prepend(tmp_path / directory)
    (tmp_path / "lib" / "far_lib.py").write_text("K = 1\n")
    (tmp_path / "root" / "near_functions.py").write_text(
        "import numpy\nimport far_lib\n\ndef fit(dataset, train, config):\n"
        "    return far_lib.K\n"
    )
    fit = importlib.import_module("near_functions").fit
    with pytest.raises(
        Refused, match=r"far_lib.py is reached .* outside the code root"
    ):
        identity.refuse_unseen_code((fit,), tmp_path / "root")
    identity.refuse_unseen_code((fit,), tmp_path)
    source = tmp_path / "root" / "stale_functions.py"
    source.write_text("def fit(dataset, train, config):\n    return +1.0\n")
    py_compile.compile(str(source), importlib.util.cache_from_source(str(source)))
    stat = source.stat()
    source.write_text("def fit(dataset, train, config):\n    return -1.0\n")
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    stale = importlib.import_module("stale_functions").fit
    assert stale(None, None, None) == 1.0
    with pytest.raises(Refused, match="ran from bytecode .* that is not its source"):
        identity.refuse_unseen_code((stale,), tmp_path)


def test_a_module_named_like_the_standard_library_is_owned_by_its_file(
    tmp_path, monkeypatch
):
    for directory in ("lib", "root"):
        (tmp_path / directory).mkdir()
    (tmp_path / "lib" / "calendar.py").write_text("def sign():\n    return 1.0\n")
    spec = importlib.util.spec_from_file_location(
        "calendar", tmp_path / "lib" / "calendar.py"
    )
    assert spec is not None and spec.loader is not None
    shadow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shadow)
    monkeypatch.setitem(sys.modules, "calendar", shadow)
    monkeypatch.syspath_prepend(tmp_path / "root")
    (tmp_path / "root" / "calendar_functions.py").write_text(
        "import calendar\nimport json\n\ndef fit(dataset, train, config):\n"
        "    return calendar.sign()\n"
    )
    fit = importlib.import_module("calendar_functions").fit
    with pytest.raises(Refused, match=r"lib/calendar.py is reached .* outside"):
        identity.refuse_unseen_code((fit,), tmp_path / "root")


def test_a_fork_shadowing_an_installed_distribution_is_refused(tmp_path, monkeypatch):
    site, fork, root = (tmp_path / d for d in ("site", "fork", "root"))
    info = site / "fork_tool-1.0.dist-info"
    for directory in (info, site / "fork_tool", fork / "fork_tool", root):
        directory.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: fork_tool\nVersion: 1.0\n"
    )
    (info / "RECORD").write_text("fork_tool/__init__.py,,\n")
    for directory in (site, fork):
        (directory / "fork_tool" / "__init__.py").write_text("SCALE = 1.0\n")
        monkeypatch.syspath_prepend(directory)
    for name in ("forked", "installed"):
        (root / f"{name}_functions.py").write_text(
            "import fork_tool\n\ndef fit(dataset, train, config):\n"
            "    return fork_tool.SCALE\n"
        )
    monkeypatch.syspath_prepend(root)
    forked = importlib.import_module("forked_functions").fit
    with pytest.raises(Refused, match=r"fork/fork_tool/__init__.py is reached"):
        identity.refuse_unseen_code((forked,), root)
    monkeypatch.delitem(sys.modules, "fork_tool")
    monkeypatch.syspath_prepend(site)
    installed = importlib.import_module("installed_functions").fit
    identity.refuse_unseen_code((installed,), root)


def test_a_numpy_bool_is_a_bool():
    assert identity.canonical(np.bool_(True)) is True


def test_a_module_imported_for_a_constant_is_in_the_closure(tmp_path, monkeypatch):
    package = tmp_path / "const_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "knobs.py").write_text("SCALE = 2.0\n")
    (package / "model.py").write_text(
        "from .knobs import SCALE\ndef fit(dataset, train, config):\n    return SCALE\n"
    )
    (package / "other.py").write_text("from .knobs import SCALE\n")
    monkeypatch.syspath_prepend(tmp_path)
    model = importlib.import_module("const_pkg.model")
    importlib.import_module("const_pkg.other")
    shas = identity.import_shas((model.fit,), tmp_path)
    assert "const_pkg/knobs.py" in shas and "const_pkg/other.py" not in shas


def test_a_namespace_package_submodule_is_in_the_closure(tmp_path, monkeypatch):
    (tmp_path / "ns_pkg").mkdir()
    (tmp_path / "ns_pkg" / "helpers.py").write_text("def two():\n    return 2\n")
    (tmp_path / "ns_pkg_model.py").write_text(
        "import ns_pkg.helpers\n"
        "def fit(dataset, train, config):\n"
        "    return ns_pkg.helpers.two()\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    model = importlib.import_module("ns_pkg_model")
    assert "ns_pkg/helpers.py" in identity.import_shas((model.fit,), tmp_path)


def test_the_tools_own_editable_install_is_a_version_in_the_lock():
    functions = synthetic.ridge(1).functions
    dists = identity.imported_dists(functions, REPO)
    assert dists[identity.TOOL] == importlib.metadata.version(identity.TOOL)
    reached = {m.__name__ for m in identity.imports(functions, REPO)}
    assert "ml_lab.dataset" in reached and "ml_lab.analytics" not in reached
    assert identity.TOOL in identity.editable_roots(functions, REPO)


def test_an_editable_single_module_install_hashes_its_source(tmp_path, monkeypatch):
    source = _editable(tmp_path, monkeypatch, "single_tool", single=True)
    fit = importlib.import_module("single_tool_functions").fit
    before = identity.imported_dists((fit,), tmp_path / "study")["single_tool"]
    source.write_text("SCALE = 2.0\n")
    identity._editable_source.cache_clear()
    assert identity.imported_dists((fit,), tmp_path / "study")["single_tool"] != before


def test_an_editable_lock_covers_the_modules_the_functions_reach(tmp_path, monkeypatch):
    package = _editable(tmp_path, monkeypatch, "lock_tool")
    fit = importlib.import_module("lock_tool_functions").fit

    def lock() -> str:
        identity._editable_source.cache_clear()
        return identity.imported_dists((fit,), tmp_path / "study")[package.name]

    before = lock()
    (package / "b.py").write_text("def main():\n    return 1\n")
    assert lock() == before
    (package / "a.py").write_text("SCALE = 2.0\n")
    assert lock() != before


def test_one_process_fits_under_one_lock_and_records_the_tool_commit(
    ledger, tmp_path, monkeypatch, scratch
):
    package = _editable(tmp_path, monkeypatch, "run_tool", study=scratch)
    fit = importlib.import_module("run_tool_functions").fit
    head = subprocess.run(
        ["git", "-C", package.parent, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (package / "b.py").write_text("def main():\n    return 1\n")
    evaluation = synthetic.evaluation(synthetic.dataset(ledger))
    pipeline = dataclasses.replace(synthetic.ridge(1), fit=fit, name="tool")

    def run() -> runs.RunReport:
        return runs.run(ledger, [pipeline], evaluation, code_root=REPO)

    first = run()
    assert not first.failed and first.fits_computed > 0
    (package / "a.py").write_text("SCALE = 2.0\n")
    assert run().fits_computed == 0
    assert len(ledger.sql("SELECT DISTINCT env_lock FROM event_fit")) == 1
    started = ledger.latest(Event.RUN, first.run)["payload"]["editable"]
    assert started[package.name]["commit"] == head
    assert started[package.name]["dirty"] is True
    editable = ledger.sql("SELECT editable FROM event_run")[0]["editable"]
    assert json.loads(editable)[package.name]["commit"] == head


# Dataset ==============================================================================


def test_computed_columns_are_read_from_their_store_not_memory(tmp_path):
    rows = synthetic.generate(
        start="2025-01-01", months=1, rows_per_day=4, seed=1, drift_at="2025-01-20"
    )
    store = tmp_path / "f.parquet"
    lag = np.arange(rows.rows, dtype=np.int32)
    pl.DataFrame({"f0_lag": lag}).write_parquet(store)
    dataset = Dataset(rows.columns, rows.ts, ("f0_lag",), {"f0_lag": store})
    assert "f0_lag" not in dataset.columns
    assert dataset.column("f0_lag", (3, 7)).tolist() == [3, 4, 5, 6]
    assert dataset.column("f0_lag", ((0, 2), (5, 6))).tolist() == [0, 1, 5]
    matrix = dataset.matrix(("f0", "f0_lag"), (2, 5))
    assert matrix.dtype == np.float64 and matrix[:, 1].tolist() == [2.0, 3.0, 4.0]
    view = dataset.upto(10)
    assert view.rows == 10 and view.column("f0_lag", (8, 10)).tolist() == [8, 9]
    with pytest.raises(ValueError, match="visible before the cutoff"):
        view.column("f0_lag", (8, 11))
    with pytest.raises(KeyError, match=r"computed columns \['f0_lag'\]"):
        dataset.column("f9", (0, 1))


def test_a_fit_view_blanks_every_column_outside_its_train_segments(tmp_path):
    store = tmp_path / "f.parquet"
    pl.DataFrame({"lag": np.arange(6, dtype=np.int32)}).write_parquet(store)
    clock = np.datetime64("2025-01-01", "ns") + np.arange(6).astype("timedelta64[h]")
    columns = {"x": np.arange(6), "s": _strings(*"abcdef"), "t": clock}
    full = Dataset(columns, clock, ("lag",), {"lag": store})
    view = full.train_view(((0, 2), (4, 6)))
    assert np.isnan(view.columns["x"][2:4]).all() and view.columns["x"][4] == 4.0
    assert view.columns["s"].tolist() == ["a", "b", None, None, "e", "f"]
    assert np.isnat(view.columns["t"][2:4]).all()
    assert synthetic.clock(view)[3] == clock[3]
    lag = view.matrix(("x", "lag"))[:, 1]
    assert np.isnan(lag[2:4]).all() and lag[5] == 5.0
    assert np.isnan(view.upto(3).column("lag", (2, 3))).all()


@pytest.mark.parametrize("segment", [(-1, 0), (-3, 10), (5, 4)])
def test_a_segment_below_row_zero_or_reversed_is_refused(tmp_path, segment):
    store = tmp_path / "f.parquet"
    pl.DataFrame({"f": np.arange(100.0)}).write_parquet(store)
    view = Dataset({"x": np.zeros(100)}, None, ("f",), {"f": store}).upto(10)
    for name in ("x", "f"):
        with pytest.raises(ValueError, match=rf"segment \({segment[0]}, "):
            view.column(name, segment)


def test_timestamps_with_a_nat_are_refused():
    ts = np.array(["2025-01-01", "NaT"], dtype="datetime64[s]")
    with pytest.raises(ValueError, match="NaT"):
        Dataset({"x": np.zeros(2)}, ts)


# Run ==================================================================================


def test_a_run_posts_fits_predictions_and_one_score_and_a_rerun_writes_nothing(
    ledger, dataset, evaluation
):
    folds = evaluation.split.folds(load(ledger, dataset))
    first = _run(ledger, evaluation, synthetic.ridge(3))
    assert first.fits_computed == len(folds)
    assert first.predictions_computed == len(folds)
    assert first.scores_recorded == 1
    before = len(ledger.events())
    second = _run(ledger, evaluation, synthetic.ridge(3))
    assert (
        second.fits_computed,
        second.predictions_computed,
        second.scores_recorded,
    ) == (0, 0, 0)
    assert (second.fits_reused, second.predictions_reused, second.scores_reused) == (
        len(folds),
        len(folds),
        1,
    )
    assert second.run == "" and ledger.events()[before:] == []


def test_adding_a_pipeline_costs_only_its_own_fits(ledger, dataset, evaluation):
    folds = evaluation.split.folds(load(ledger, dataset))
    _run(ledger, evaluation, synthetic.ridge(3))
    report = _run(ledger, evaluation, synthetic.ridge(3), synthetic.ridge(6))
    assert report.fits_computed == len(folds) and report.scores_recorded == 1
    assert report.fits_reused == len(folds) and report.scores_reused == 1
    assert len(ledger.events(Event.RUN)) == 2


def test_functions_see_only_the_rows_before_their_cutoff(ledger, dataset, evaluation):
    folds = evaluation.split.folds(load(ledger, dataset))
    synthetic.SEEN_ROWS.clear()
    peeking = dataclasses.replace(synthetic.ridge(1), fit=synthetic.peeking_fit)
    _run(ledger, evaluation, peeking)
    assert synthetic.SEEN_ROWS == [fold.train[-1][1] for fold in folds]
    first = load(ledger, dataset).upto(10)
    assert first.rows == 10 and first.column("f0", (8, 10)).shape == (2,)
    numpy_range = (np.int64(8), np.int64(10))
    assert first.column("f0", numpy_range).shape == (2,)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="before"):
        first.matrix(("f0",), (8, 12))


def test_targets_are_hidden_inside_the_test_range(ledger, dataset, evaluation):
    cheat = dataclasses.replace(synthetic.ridge(1), predict=synthetic.cheating_predict)
    error = _run(ledger, evaluation, cheat).failed["ridge_1m"]
    assert re.search(r"non-finite value on (\d+) of \1 rows of fold 2025-05-01", error)
    assert not ledger.events(Event.PREDICTIONS)


def raising_predict(model, dataset: Dataset, rows: Range) -> np.ndarray:
    raise ValueError("no predict")


def raising_postprocess(pred, dataset: Dataset, rows: Range, config) -> np.ndarray:
    raise ValueError("no postprocess")


@pytest.mark.parametrize(
    "change", [{"predict": raising_predict}, {"postprocess": raising_postprocess}]
)
def test_a_predict_or_postprocess_that_raises_is_recorded_with_its_fold(
    ledger, evaluation, change
):
    p = dataclasses.replace(synthetic.ridge(1), **change, name="raises")
    stage = next(iter(change))
    error = _run(ledger, evaluation, p).failed["raises"]
    assert error == f"ValueError: no {stage}; {stage} on fold 2025-05-01"
    assert ledger.sql("SELECT error FROM event_failure")[0]["error"] == error


def memorised_f0_fit(dataset: Dataset, train, config) -> synthetic.RidgeModel:
    return synthetic.RidgeModel(dataset.column("f0", (0, dataset.rows)), 0.0)


def rows_known_predict(model, dataset: Dataset, rows: Range) -> np.ndarray:
    """How many f0 values the view shows before the range."""
    known = np.isfinite(dataset.column("f0", (0, rows[0]))).sum()
    return np.full(rows[1] - rows[0], float(known))


def test_a_fit_and_an_in_sample_member_see_no_column_outside_the_train_segments(
    ledger, dataset
):
    evaluation = synthetic.evaluation(dataset, split=splits.ContiguousKFold(n_splits=3))
    (lo, hi) = evaluation.split.folds(load(ledger, dataset))[1].test
    memo = dataclasses.replace(
        synthetic.ridge(0), fit=memorised_f0_fit, predict=rows_known_predict
    )
    assert not _run(ledger, evaluation, synthetic.blend(memo)).failed
    (fit,) = ledger.sql(
        "SELECT model FROM event_fit WHERE pipeline = ? AND label = 'block 1'",
        (memo.id,),
    )
    f0 = _loaded(memo, ledger, fit["model"]).weights
    assert np.isnan(f0[lo:hi]).all() and not np.isnan(np.r_[f0[:lo], f0[hi:]]).any()
    (member,) = ledger.sql(
        "SELECT id FROM event_prediction WHERE fold = 1 AND range_start = ?", (hi,)
    )
    assert (load_predictions(ledger, member["id"]) == lo).all()


def test_a_kfold_fit_that_memorizes_labels_replays_none(ledger, dataset):
    evaluation = synthetic.evaluation(dataset, split=splits.ContiguousKFold(n_splits=3))
    peek = dataclasses.replace(
        synthetic.ridge(0),
        name="peek",
        fit=synthetic.label_memory_fit,
        predict=synthetic.label_replay_predict,
    )
    assert not _run(ledger, evaluation, peek).failed
    for e in ledger.events(Event.PREDICTIONS):
        assert not np.nan_to_num(load_predictions(ledger, e["id"])).any()


def test_a_fold_training_on_an_unrevealed_label_is_refused(ledger):
    dataset = synthetic.panel(
        ledger, reveal={synthetic.TARGET: datetime.timedelta(minutes=2)}
    )
    bare = splits.WalkForward(200, 50, 50, min_folds=2)
    evaluation = synthetic.evaluation(dataset, split=bare)
    for dry in (True, False):
        with pytest.raises(
            Refused,
            match=r"4 folds train.*rows 198 to 199 whose ret_1 .*0:02:00.*purge 1 "
            r"more timestamps \(2 rows\) from the end of each train range, by "
            r"raising the split's embargo_rows or embargo_timestamps",
        ):
            _run(ledger, evaluation, synthetic.ridge(0), dry=dry)
    assert not ledger.events(Event.EVALUATION)


@dataclasses.dataclass(frozen=True)
class OverlapSplit:
    def folds(self, dataset):
        return [splits.Fold("f0", ((0, 3000),), (2500, 3500))]


@pytest.mark.parametrize("dry", [False, True])
def test_a_fold_whose_train_overlaps_its_test_range_is_refused(ledger, dataset, dry):
    evaluation = synthetic.evaluation(dataset, split=OverlapSplit())
    with pytest.raises(
        Refused,
        match=r"fold f0 trains on segment \(0, 3000\), which overlaps its "
        r"test range \(2500, 3500\)",
    ):
        _run(ledger, evaluation, synthetic.ridge(0), dry=dry)
    assert not ledger.events(Event.EVALUATION)


def test_a_predict_that_reads_the_future_inside_its_range_is_refused(
    ledger, dataset, evaluation
):
    peek = dataclasses.replace(synthetic.ridge(1), predict=synthetic.peeking_predict)
    report = _run(ledger, evaluation, peek)
    assert "predict read past row" in report.failed["ridge_1m"]
    assert ledger.events(Event.SCORE) == []


def opening_mean(dataset: Dataset, rows: Range) -> np.ndarray:
    """Each row's f0 mean over the first five rows of its date in ``rows``: those five
    read later rows of their date.
    """
    day = synthetic.clock(dataset)[rows[0] : rows[1]].astype("datetime64[D]")
    _, at = np.unique(day, return_inverse=True)
    opening = np.arange(len(at)) - np.searchsorted(at, at) < 5
    x = np.where(opening, dataset.column("f0", rows), 0.0)
    return (np.bincount(at, x) / np.bincount(at, opening))[at]


def opening_predict(model, dataset: Dataset, rows: Range) -> np.ndarray:
    return synthetic.ridge_predict(model, dataset, rows) + opening_mean(dataset, rows)


def opening_features(dataset: Dataset) -> dict[str, np.ndarray]:
    return {"f0_lag": opening_mean(dataset, (0, dataset.rows))}


def test_the_probes_cut_inside_a_date_however_the_calendar_falls(ledger):
    rows = synthetic.generate(
        start="2025-01-01", months=3, rows_per_day=20, seed=7, drift_at="2025-02-01"
    )
    assert rows.rows // 6 % 20 == 0
    dataset = record(ledger, rows, source="s", params={}, targets=(synthetic.TARGET,))
    two_days = splits.CalendarWalkForward(
        "2025-02-01", unit="day", step=20, test_units=2, embargo_timestamps=1
    )
    evaluation = synthetic.evaluation(dataset, split=two_days)
    sixths = synthetic.featured(synthetic.ridge(1), opening_features, "sixths")
    window = dataclasses.replace(
        synthetic.ridge(1), predict=opening_predict, name="window"
    )
    report = _run(ledger, evaluation, sixths, window)
    assert "features read past row 341" in report.failed["sixths"]
    assert "predict read past row" in report.failed["window"]


def next_date_predict(model, dataset: Dataset, rows: Range) -> np.ndarray:
    """Each row's ridge prediction plus the next date's mean f0 in ``rows``."""
    _, at = np.unique(synthetic.clock(dataset)[rows[0] : rows[1]], return_inverse=True)
    means = np.bincount(at, dataset.column("f0", rows)) / np.bincount(at)
    return synthetic.ridge_predict(model, dataset, rows) + np.r_[means[1:], 0.0][at]


def test_a_two_date_range_of_a_daily_cross_section_is_probed(ledger):
    f0, f1, f2, y = np.random.default_rng(4).standard_normal((4, 600))
    ts = np.datetime64("2025-01-01T16:00", "ns") + (np.arange(600) // 10).astype(
        "timedelta64[D]"
    )
    columns = {"f0": f0, "f1": f1, "f2": f2, synthetic.TARGET: y}
    daily = record(
        ledger, Dataset(columns, ts), source="d", targets=(synthetic.TARGET,)
    )
    evaluation = synthetic.evaluation(daily, split=splits.WalkForward(300, 20, 20))
    peek = dataclasses.replace(
        synthetic.ridge(0), predict=next_date_predict, name="peek"
    )
    report = _run(ledger, evaluation, synthetic.ridge(0), peek)
    assert set(report.failed) == {"peek"}
    assert "predict read past row 310" in report.failed["peek"]


def memo_fit(dataset: ml_lab.FitView, train: Segments, config) -> dict:
    return {"ridge": synthetic.ridge_fit(dataset, train, config), "seen": {}}


def memo_save(model: dict) -> bytes:
    return synthetic.ridge_save(model["ridge"])


def memo_load(payload: bytes) -> dict:
    return {"ridge": synthetic.ridge_load(payload), "seen": {}}


def memo_peeking_predict(model: dict, dataset: Dataset, rows: Range) -> np.ndarray:
    """``peeking_predict`` answered from a per-row memo the model keeps."""
    fresh = synthetic.peeking_predict(model["ridge"], dataset, rows)
    seen = model["seen"]
    return np.array(
        [seen.setdefault(r, v) for r, v in zip(range(*rows), fresh, strict=True)]
    )


def test_the_probe_predicts_with_a_model_no_earlier_call_touched(ledger, evaluation):
    memo = dataclasses.replace(
        synthetic.ridge(1),
        fit=memo_fit,
        save=memo_save,
        load=memo_load,
        predict=memo_peeking_predict,
        name="memo",
    )
    report = _run(ledger, evaluation, memo)
    assert "predict read past row" in report.failed["memo"]


def test_rounding_passes_the_probe_and_a_leak_is_sized(ledger, evaluation):
    full = np.array([1.0, -2.0, 4.0, np.nan])
    guards.refuse_changed("x", "prediction", full, full[:3] + 1e-10, at=3)
    guards.refuse_changed("x", "prediction", full, full, at=None)
    with pytest.raises(Refused, match="3 of 3 rows moved") as info:
        guards.refuse_changed("x", "prediction", full, full[:3] + 1e-6, at=3, first=10)
    assert "at row 10" in str(info.value) and "read past row 3" in str(info.value)
    assert "2.5e-07 of the largest |prediction| 4" in str(info.value)
    with pytest.raises(Refused) as info:
        guards.refuse_changed("x", "prediction", full, np.array([1.0, -2.0, 4.0, 0.0]))
    assert str(info.value) == (
        "x: the model reloaded from its saved bytes predicts prediction 0 at row 3 "
        "where the fitted one predicts nan, and 1 of 4 rows moved by up to 0, 0 of "
        "the largest |prediction| 4 where rounding is allowed up to 1e-09, so save "
        "must keep what predict reads and predict must be deterministic"
    )
    wobbly = dataclasses.replace(synthetic.ridge(1), predict=synthetic.jittery_predict)
    report = _run(ledger, evaluation, wobbly)
    assert not report.failed and "ridge_1m" in _latest(ledger, evaluation)


def scalar_predict(model, dataset: Dataset, rows) -> float:
    return 0.0


def first_row_postprocess(pred: np.ndarray, dataset: Dataset, rows, config):
    return pred[:1]


def two_column_predict(model, dataset: Dataset, rows) -> np.ndarray:
    one = synthetic.ridge_predict(model, dataset, rows)
    return np.column_stack([one, -one])


def widening_predict(model, dataset: Dataset, rows) -> np.ndarray:
    one = synthetic.ridge_predict(model, dataset, rows)
    return one if rows[0] < 3000 else np.column_stack([one, one])


def member_sum_predict(model, dataset: Dataset, rows, members: list) -> np.ndarray:
    (only,) = members
    assert only.shape == (rows[1] - rows[0], 2)
    return only


def column_gap(pred: np.ndarray, dataset: Dataset, rows, config) -> np.ndarray:
    assert pred.shape == (rows[1] - rows[0], 2)
    return pred[:, 0] - pred[:, 1]


gap_scorer = Scorer(
    column_gap, metrics=lambda s: {"gap": float(np.mean(s))}, directions={"gap": "max"}
)


def test_a_predict_of_k_columns_is_stored_scored_and_blended_as_such(ledger, dataset):
    wide = dataclasses.replace(synthetic.ridge(1), predict=two_column_predict)
    blend = dataclasses.replace(
        synthetic.blend(wide), predict=member_sum_predict, name="column_blend"
    )
    evaluation = dataclasses.replace(synthetic.evaluation(dataset), scorer=gap_scorer)
    report = _run(ledger, evaluation, wide, blend)
    assert report.failed == {} and report.scores_recorded == 2
    first = ledger.sql("SELECT id, range_start, range_end FROM event_prediction")[0]
    stored = load_predictions(ledger, first["id"])
    assert stored.shape == (first["range_end"] - first["range_start"], 2)
    sha = ledger.sql("SELECT blob FROM event_prediction WHERE id = ?", (first["id"],))
    frame = pl.read_parquet(io.BytesIO(ledger.get_blob(sha[0]["blob"])))
    assert frame.columns == ["prediction_0", "prediction_1"]
    query = "SELECT pooled FROM board WHERE name = 'ridge_1m'"
    assert ledger.sql(query)[0]["pooled"] > 0


def test_a_predict_whose_width_changes_between_folds_is_refused(ledger, evaluation):
    p = dataclasses.replace(synthetic.ridge(1), predict=widening_predict, name="wide")
    report = _run(ledger, evaluation, p)
    assert "the width is a property of predict" in report.failed["wide"]


@pytest.mark.parametrize(
    "change", [{"predict": scalar_predict}, {"postprocess": first_row_postprocess}]
)
def test_an_output_that_is_not_one_row_per_range_row_is_refused(
    ledger, evaluation, change
):
    p = dataclasses.replace(synthetic.ridge(1), **change, name="shaped")
    report = _run(ledger, evaluation, p)
    assert f"{next(iter(change))} returned shape" in report.failed["shaped"]
    assert "one row per row of the range" in report.failed["shaped"]
    rows = ledger.sql("SELECT id, range_start, range_end FROM event_prediction")
    assert all(
        len(load_predictions(ledger, r["id"])) == r["range_end"] - r["range_start"]
        for r in rows
    )


def test_a_module_edited_during_the_run_is_refused_not_recorded(ledger, tmp_path):
    code = tmp_path / "functions_e.py"
    code.write_text(
        (REPO / "tests" / "synthetic.py").read_text().replace("SYN", "SYNE")
    )
    module = cli._load(str(code))
    evaluation = module.evaluation(module.dataset(ledger))
    editing = dataclasses.replace(module.ridge(1), fit=module.self_editing_fit)
    report = runs.run(ledger, [editing], evaluation, code_root=tmp_path)
    assert "source changed during the run" in report.failed["ridge_1m"]
    assert ledger.events(Event.FIT) == []


def test_a_features_function_runs_once_for_two_pipelines_and_a_lookahead_is_refused(
    ledger, evaluation
):
    synthetic.FEATURE_CALLS.clear()
    a = synthetic.featured(synthetic.ridge(1))
    b = synthetic.featured(synthetic.ridge(3))
    report = _run(ledger, evaluation, a, b)
    n = load(ledger, evaluation.dataset_id).rows
    sixths = [j * n // 6 for j in range(1, 7)]
    cuts = synthetic.FEATURE_CALLS[1:]
    assert not report.failed and cuts == sorted(cuts)
    assert [
        sum(lo < c < hi for c in cuts) for lo, hi in itertools.pairwise(sixths)
    ] == [2] * 5
    assert sum(c % 20 == 1 for c in cuts) >= 5
    rows = ledger.sql("SELECT columns, probe_rows FROM event_feature")
    assert len(rows) == 1 and json.loads(rows[0]["columns"]) == ["f0_lag"]
    assert json.loads(rows[0]["probe_rows"]) == cuts
    assert _count(ledger, "event_fit") == report.fits_computed
    assert set(_latest(ledger, evaluation)) == {"ridge_1m_lag", "ridge_3m_lag"}
    assert a.id != synthetic.ridge(1).id
    leaky = synthetic.featured(synthetic.ridge(1), synthetic.next_f0, "leaky")
    copier = synthetic.featured(synthetic.ridge(1), synthetic.target_copy, "copier")
    report = _run(ledger, evaluation, leaky, copier)
    assert "features read past row" in report.failed["leaky"]
    assert synthetic.TARGET in report.failed["copier"]
    assert _count(ledger, "event_feature") == 1


def test_a_features_tuple_is_one_event_per_function_shared_with_one_function_pipelines(
    ledger, evaluation
):
    both = synthetic.featured(
        synthetic.ridge(3), (synthetic.lagged_f0, synthetic.lagged_f1), "both"
    )
    both = dataclasses.replace(
        both,
        params=dataclasses.replace(
            both.params, columns=synthetic.FEATURES + ("f0_lag", "f1_lag")
        ),
    )
    assert both.feature_functions == (synthetic.lagged_f0, synthetic.lagged_f1)
    report = _run(ledger, evaluation, both, synthetic.featured(synthetic.ridge(1)))
    assert not report.failed
    rows = ledger.sql("SELECT columns FROM event_feature ORDER BY seq")
    assert [json.loads(r["columns"]) for r in rows] == [["f0_lag"], ["f1_lag"]]
    weights = {
        r["pipeline"]: _loaded(both, ledger, r["model"]).weights.shape
        for r in ledger.sql("SELECT pipeline, model FROM event_fit")
    }
    assert weights[both.id] == (5,)
    features = {r["features"] for r in ledger.sql("SELECT features FROM event_fit")}
    assert len(features) == 2


def other_f0_lag(dataset: Dataset) -> dict[str, np.ndarray]:
    return {"f0_lag": np.full(dataset.rows, 7.0)}


@pytest.mark.parametrize("second", [other_f0_lag, synthetic.lagged_f0])
def test_features_functions_naming_one_column_are_refused(ledger, evaluation, second):
    p = synthetic.featured(synthetic.ridge(1), (synthetic.lagged_f0, second), "clash")
    report = _run(ledger, evaluation, p)
    assert "name the same columns ['f0_lag']" in report.failed["clash"]
    assert _count(ledger, "event_fit") == 0


def prefix_named_features(dataset: Dataset) -> dict[str, np.ndarray]:
    """Names its column by whether it sees more than 7000 rows."""
    name = "whole" if dataset.rows > 7000 else "part"
    return {name: dataset.columns["f0"].copy()}


def test_a_features_function_whose_names_change_with_the_prefix_is_refused(
    ledger, evaluation
):
    p = dataclasses.replace(
        synthetic.ridge(1), features=prefix_named_features, name="shifty"
    )
    report = _run(ledger, evaluation, p)
    assert report.failed["shifty"].startswith("Refused: shifty: features name columns")
    assert "['whole']" in report.failed["shifty"]
    assert "['part'] on the rows before" in report.failed["shifty"]


def test_a_dry_run_names_the_moved_module_and_writes_nothing(ledger, tmp_path):
    code = tmp_path / "functions_d.py"
    code.write_text((REPO / "tests" / "synthetic.py").read_text())
    module = cli._load(str(code))
    evaluation = module.evaluation(module.dataset(ledger))
    runs.run(ledger, [module.ridge(3)], evaluation, code_root=tmp_path)
    code.write_text(code.read_text().replace("0.01 * np.sum", "0.02 * np.sum"))
    seq = ledger.sql("SELECT max(seq) AS m FROM event")[0]["m"]
    blobs, lines = set(ledger.blobs.iterdir()), []
    report = runs.run(
        ledger,
        [module.ridge(3), module.featured(module.ridge(3))],
        evaluation,
        code_root=tmp_path,
        dry=True,
        log=lines.append,
    )
    folds = len(evaluation.split.folds(load(ledger, evaluation.dataset_id)))
    assert report.run == "" and report.fits_computed == 2 * folds
    assert report.scores_recorded == 2 and not report.failed
    would = [line for line in lines if line.startswith("would fit")]
    assert len(would) == 2 * folds
    plain = [line for line in would if "ridge_3m " in line]
    assert len(plain) == folds and all(
        line.endswith(": code changed: functions_d.py") for line in plain
    )
    lag = [line for line in would if "ridge_3m_lag" in line]
    assert len(lag) == folds and all(
        line.endswith("no earlier fit of this pipeline and label") for line in lag
    )
    assert ledger.sql("SELECT max(seq) AS m FROM event")[0]["m"] == seq
    assert set(ledger.blobs.iterdir()) == blobs
    assert _count(ledger, "event_feature") == 0


def test_the_fit_reason_names_the_input_that_moved_against_the_nearest_fit(
    ledger, tmp_path
):
    code = tmp_path / "functions_r.py"
    code.write_text((REPO / "tests" / "synthetic.py").read_text())
    module = cli._load(str(code))
    dataset = module.dataset(ledger)
    evaluation = module.evaluation(dataset, split=splits.Holdout(train_size=0.8))
    runs.run(ledger, [module.ridge(3)], evaluation, code_root=tmp_path)
    original = code.read_text()
    code.write_text(original.replace("0.01 * np.sum", "0.02 * np.sum"))
    runs.run(ledger, [module.ridge(3)], evaluation, code_root=tmp_path)
    code.write_text(original)
    shorter = module.evaluation(dataset, split=splits.Holdout(train_size=0.7))
    lines = []
    runs.run(
        ledger,
        [module.ridge(3)],
        shorter,
        code_root=tmp_path,
        dry=True,
        log=lines.append,
    )
    would = [line for line in lines if line.startswith("would fit")]
    assert would == ["would fit ridge_3m holdout: train segments changed"]


def test_a_postprocess_shares_the_fit_and_is_its_own_prediction(
    ledger, dataset, evaluation
):
    folds = evaluation.split.folds(load(ledger, dataset))
    plain = synthetic.ridge(1)
    doubled = dataclasses.replace(
        plain, postprocess=synthetic.scale, postprocess_config=2.0, name="ridge_1m_x2"
    )
    assert doubled.id != plain.id
    report = _run(ledger, evaluation, plain, doubled)
    assert report.fits_computed == len(folds) and report.fits_reused == len(folds)
    assert report.predictions_computed == 2 * len(folds)
    assert report.predictions_reused == 0 and report.scores_recorded == 2
    post = [e for e in ledger.events(Event.PREDICTIONS) if "raw" in e["payload"]]
    assert len(post) == len(folds)
    assert post[0]["payload"]["postprocess_config"] == 2.0
    raw = load_predictions(ledger, post[0]["payload"]["raw"])
    assert np.allclose(load_predictions(ledger, post[0]["id"]), 2 * raw)
    again = _run(ledger, evaluation, plain, doubled)
    assert again.run == "" and again.predictions_reused == 2 * len(folds)


def test_a_postprocess_config_enters_the_prediction_id_and_shares_the_fit(
    ledger, evaluation
):
    doubled = dataclasses.replace(
        synthetic.ridge(1),
        postprocess=synthetic.scale,
        postprocess_config=2.0,
        name="x2",
    )
    tripled = dataclasses.replace(doubled, postprocess_config=3.0, name="x3")
    assert tripled.id != doubled.id
    first = _run(ledger, evaluation, doubled)
    report = _run(ledger, evaluation, tripled)
    assert report.fits_computed == 0 and report.fits_reused == first.fits_computed
    assert report.predictions_computed == first.predictions_computed // 2
    post = [e for e in ledger.events(Event.PREDICTIONS) if "raw" in e["payload"]]
    by_config = {e["payload"]["postprocess_config"]: e for e in post}
    assert len(post) == 2 * report.predictions_computed and set(by_config) == {2, 3}
    tripled_values = load_predictions(ledger, by_config[3.0]["id"])
    raw = load_predictions(ledger, by_config[3.0]["payload"]["raw"])
    assert np.allclose(tripled_values, 3 * raw)
    assert len({e["payload"]["raw"] for e in post}) == report.predictions_computed


def test_a_blend_reuses_its_members_fits_and_predictions(ledger, dataset, evaluation):
    folds = evaluation.split.folds(load(ledger, dataset))
    one, three = synthetic.ridge(1), synthetic.ridge(3)
    _run(ledger, evaluation, one, three)
    report = _run(ledger, evaluation, synthetic.blend(one, three))
    inner = 2 * splits.OOF_SPLITS
    assert report.fits_reused == 2 * len(folds)
    assert report.fits_computed == (1 + inner) * len(folds)
    assert report.predictions_reused == 2 * len(folds)
    assert report.predictions_computed == (1 + inner) * len(folds)
    assert report.scores_recorded == 1
    blended = [e for e in ledger.events(Event.PREDICTIONS) if "members" in e["payload"]]
    first = blended[0]
    parts = [load_predictions(ledger, p) for p in first["payload"]["members"]]
    assert np.allclose(load_predictions(ledger, first["id"]), np.mean(parts, axis=0))
    fit = ledger.latest(Event.FIT, first["payload"]["fit"])
    assert len(fit["payload"]["members"]) == 2
    stands_on = _count(
        ledger, "score_fit WHERE pipeline = ?", synthetic.blend(one, three).id
    )
    assert stands_on == 3 * len(folds)
    assert _run(ledger, evaluation, synthetic.blend(one, three)).run == ""
    assert _run(
        ledger, evaluation, synthetic.blend(one, three, shrink=0.5)
    ).fits_computed == len(folds)


def test_a_member_postprocess_change_refits_a_learned_blend(ledger, evaluation):
    member = synthetic.ridge(1)
    first = _run(ledger, evaluation, synthetic.blend(member))
    shifted = dataclasses.replace(
        member, postprocess=synthetic.scale, postprocess_config=2.0, name="x2"
    )
    second = _run(ledger, evaluation, synthetic.blend(shifted))
    assert not first.failed and not second.failed
    assert first.fits_computed == (2 + splits.OOF_SPLITS) * second.fits_computed > 0


def test_every_fit_of_a_nested_blend_names_a_declared_pipeline(ledger, evaluation):
    report = _run(ledger, evaluation, _nested(synthetic.ridge(1)))
    assert not report.failed, report.failed
    undeclared = ledger.sql(
        "SELECT DISTINCT f.pipeline FROM event_fit f LEFT JOIN event_pipeline p "
        "ON p.id = f.pipeline WHERE p.id IS NULL"
    )
    assert not undeclared and _count(ledger, "event_pipeline") == 5


def test_a_member_listed_twice_is_fit_once(ledger, evaluation):
    r = synthetic.ridge(1)
    blend = dataclasses.replace(synthetic.blend(r, r), fit=synthetic.equal_fit)
    report = _run(ledger, evaluation, blend)
    assert not report.failed, report.failed
    assert report.fits_computed == _count(ledger, "event_fit")


def test_a_blend_sees_its_members_shared_computed_columns(ledger, evaluation):
    a = synthetic.featured(synthetic.ridge(1))
    b = synthetic.featured(synthetic.ridge(3))
    shifted = dataclasses.replace(
        synthetic.blend(a, b),
        fit=synthetic.equal_fit,
        postprocess=synthetic.add_f0_lag,
        name="shifted",
    )
    report = _run(ledger, evaluation, shifted)
    assert not report.failed and shifted.feature_functions == ()
    assert _count(ledger, "event_feature") == 1
    mixed = dataclasses.replace(shifted, members=(a, synthetic.ridge(3)), name="mixed")
    report = _run(ledger, evaluation, mixed)
    assert "computed columns []" in report.failed["mixed"]


def test_pickle_is_marked_not_portable_and_an_unknown_format_is_refused(
    ledger, dataset, evaluation
):
    pickled = dataclasses.replace(
        synthetic.ridge(1),
        save=formats.pickle_save,
        load=formats.pickle_load,
        format=formats.Format.PICKLE,
    )
    _run(ledger, evaluation, pickled)
    assert ledger.sql("SELECT portable FROM event_fit")[0]["portable"] == 0
    with pytest.raises(Refused, match="'tar', not one of"):
        _run(ledger, evaluation, dataclasses.replace(pickled, format="tar"))


def test_a_zip_model_is_portable_only_if_every_member_is(ledger, evaluation):
    zipped = dataclasses.replace(
        synthetic.ridge(1),
        save=synthetic.zip_save,
        load=synthetic.zip_load,
        format=formats.Format.ZIP,
    )
    pickled = dataclasses.replace(
        zipped,
        save=synthetic.zip_pickle_save,
        load=synthetic.zip_pickle_load,
        name="zp",
    )
    _run(ledger, evaluation, zipped, pickled)
    rows = ledger.sql("SELECT pipeline, format, portable, model FROM event_fit")
    assert {(r["pipeline"], r["format"], r["portable"]) for r in rows} == {
        (zipped.id, "zip", 1),
        (pickled.id, "zip", 0),
    }
    sha = next(r["model"] for r in rows if r["pipeline"] == zipped.id)
    assert _loaded(zipped, ledger, sha).weights.shape == (3,)
    assert formats.zip_load(ledger.get_blob(sha))["note.txt"] == b"ridge"


def test_a_formatter_pass_keeps_every_fit_and_a_code_edit_refits(ledger, tmp_path):
    code = tmp_path / "functions_f.py"
    code.write_text((REPO / "tests" / "synthetic.py").read_text())
    module = cli._load(str(code))
    evaluation = module.evaluation(module.dataset(ledger))
    runs.run(ledger, [module.ridge(3)], evaluation, code_root=tmp_path)
    sha = ledger.events(Event.FIT)[0]["payload"]["import_shas"]["functions_f.py"]
    code.write_text(
        code.read_text()
        .replace('"""Yesterday', '"""   Yesterday')
        .replace("Xc = X - x_mean", "Xc = (X - x_mean)  # centred")
        + "\n# noop\n"
    )
    report = runs.run(ledger, [module.ridge(3)], evaluation, code_root=tmp_path)
    assert report.run == "" and report.fits_computed == report.predictions_computed == 0
    assert (
        ledger.events(Event.FIT)[0]["payload"]["import_shas"]["functions_f.py"] == sha
    )
    code.write_text(
        code.read_text().replace("Xc = (X - x_mean)", "Xc = X - 2 * x_mean")
    )
    module = importlib.reload(module)
    evaluation = module.evaluation(evaluation.dataset_id)
    assert (
        runs.run(
            ledger, [module.ridge(3)], evaluation, code_root=tmp_path
        ).fits_computed
        > 0
    )


def test_a_feature_edit_that_keeps_the_columns_keeps_every_fit(
    ledger, evaluation, scratch
):
    code = scratch / "feat_k.py"
    code.write_text(
        "import numpy as np\n\n\n"
        "def lag(dataset):\n    f0 = dataset.columns['f0']\n"
        "    return {'f0_lag': np.concatenate([[np.nan], f0[:-1]])}\n"
    )
    module = cli._load(str(code))
    featured = synthetic.featured(synthetic.ridge(3), module.lag)
    _run(ledger, evaluation, featured)
    code.write_text(
        code.read_text().replace(
            "np.concatenate([[np.nan], f0[:-1]])", "np.r_[np.nan, f0[:-1]]"
        )
    )
    module = importlib.reload(module)
    featured = synthetic.featured(synthetic.ridge(3), module.lag)
    report = _run(ledger, evaluation, featured)
    assert _count(ledger, "event_feature") == 2
    assert report.fits_computed == report.predictions_computed == 0
    rows = ledger.sql("SELECT DISTINCT features FROM event_fit")
    assert len(rows) == 1 and rows[0]["features"]


def test_fit_and_predict_read_the_computed_columns_in_function_order(
    ledger, evaluation
):
    a = synthetic.featured(synthetic.ridge(3))
    _run(ledger, evaluation, a, synthetic.ridge(1))
    weights = {
        r["pipeline"]: _loaded(a, ledger, r["model"]).weights.shape
        for r in ledger.sql("SELECT pipeline, model FROM event_fit")
    }
    assert weights[a.id] == (4,) and weights[synthetic.ridge(1).id] == (3,)


def test_fits_land_on_the_dataset_stream_and_scores_on_the_evaluation_stream(
    ledger, dataset, evaluation
):
    _run(ledger, evaluation, synthetic.ridge(3))
    assert {e["stream"] for e in ledger.events(Event.FIT)} == {dataset}
    assert {e["stream"] for e in ledger.events(Event.PREDICTIONS)} == {dataset}
    assert {e["stream"] for e in ledger.events(Event.SCORE)} == {evaluation.id}


def test_a_scoring_change_refits_nothing_and_writes_a_new_score(
    ledger, dataset, evaluation
):
    _run(ledger, evaluation, synthetic.ridge(3))
    report = _run(ledger, synthetic.evaluation(dataset, cost=0.01), synthetic.ridge(3))
    assert report.fits_computed == 0 and report.scores_recorded == 1
    assert len(ledger.events(Event.SCORE)) == 2
    directions = {"pnl": "min", "turnover": "min"}
    scorer = dataclasses.replace(evaluation.scorer, directions=directions)
    flipped = dataclasses.replace(evaluation, scorer=scorer)
    report = _run(ledger, flipped, synthetic.ridge(3))
    assert flipped.id == evaluation.id and report.scores_recorded == 1


def doubled(pred: np.ndarray, dataset: Dataset, rows: Range, config) -> np.ndarray:
    return 2 * pred


def test_a_postprocess_reaching_another_distribution_shares_the_fits(
    ledger, evaluation
):
    first = _run(ledger, evaluation, synthetic.ridge(1))
    post = dataclasses.replace(
        synthetic.ridge(1), postprocess=doubled, postprocess_config=0, name="x2"
    )
    report = _run(ledger, evaluation, post)
    assert report.fits_computed == 0 and report.fits_reused == first.fits_computed


@dataclasses.dataclass(frozen=True)
class TwinLabelSplit:
    def folds(self, dataset):
        return [splits.Fold("twin", ((0, c),), (c, c + 500)) for c in (2000, 3000)]


def test_folds_sharing_a_label_fit_apart_and_a_split_refuses_them(ledger, dataset):
    evaluation = synthetic.evaluation(dataset, split=TwinLabelSplit())
    report = _run(ledger, evaluation, synthetic.ridge(1))
    assert report.fits_computed == 2 and not report.failed
    with pytest.raises(Refused, match=r"fold labels \['twin'\] twice"):
        splits._at_least(TwinLabelSplit().folds(None), 1)


def test_a_test_range_is_validated_by_a_test_evaluation_once(ledger):
    rows = synthetic.generate(
        start="2025-01-01", months=12, rows_per_day=20, seed=7, drift_at="2025-07-01"
    )
    dataset = record(
        ledger,
        rows,
        source="test",
        params={},
        targets=(synthetic.TARGET,),
        test_from="2025-11-01",
    )
    tail = load(ledger, dataset).index_of("2025-11-01")
    with pytest.raises(
        Refused,
        match=rf"not a test .* fold 2025-11-01 validates rows {tail} to \d+, past "
        rf"row {tail}",
    ):
        _run(ledger, synthetic.evaluation(dataset), synthetic.ridge(1))
    month = splits.CalendarWalkForward("2025-05-01", embargo_timestamps=1)
    ended = dataclasses.replace(month, end="2025-11-01")
    validation = synthetic.evaluation(dataset, split=ended)
    assert _run(ledger, validation, synthetic.ridge(1)).scores_recorded == 1
    after = dataclasses.replace(month, first_cutoff="2025-11-01", min_folds=2)
    test = dataclasses.replace(synthetic.evaluation(dataset, split=after), test=True)
    assert _run(ledger, test, synthetic.ridge(1)).scores_recorded == 1
    assert _run(ledger, test, synthetic.ridge(1)).scores_reused == 1
    scorer = dataclasses.replace(test.scorer, directions={"pnl": "min"})
    again = dataclasses.replace(test, scorer=scorer)
    for dry in (True, False):
        error = _run(ledger, again, synthetic.ridge(1), dry=dry).failed["ridge_1m"]
        assert re.search(
            rf"test evaluation {test.id} already scored pipeline ridge_1m as score "
            r"\w+; a test evaluation scores each pipeline once",
            error,
        )
    without_test = synthetic.evaluation(synthetic.dataset(ledger))
    with pytest.raises(
        Refused, match="is a test evaluation and dataset .* has no test range"
    ):
        _run(ledger, dataclasses.replace(without_test, test=True), synthetic.ridge(1))


@dataclasses.dataclass(frozen=True)
class RowsSplit:
    train: tuple[tuple[int, int], ...]
    test: tuple[int, int]

    def folds(self, dataset):
        return [splits.Fold("rows", self.train, self.test)]


def _with_test(ledger: Ledger, generate=synthetic.generate) -> tuple[str, int, int]:
    rows = generate(
        start="2025-01-01", months=4, rows_per_day=4, seed=7, drift_at="2025-03-01"
    )
    dataset = record(
        ledger,
        rows,
        source="test",
        params={},
        targets=(synthetic.TARGET,),
        test_from="2025-04-01",
    )
    return dataset, rows.index_of("2025-04-01"), rows.rows


def test_an_evaluation_that_is_not_a_test_evaluation_trains_before_the_test_range(
    ledger,
):
    dataset, tail, n = _with_test(ledger)
    split = RowsSplit(((0, 200), (tail, n)), (200, tail))
    with pytest.raises(
        Refused, match=rf"fold rows trains on rows {tail} to {n}, past row {tail}"
    ):
        _run(ledger, synthetic.evaluation(dataset, split=split), synthetic.ridge(1))


def test_a_test_evaluation_validates_the_test_range_and_trains_before_it(ledger):
    dataset, tail, n = _with_test(ledger)
    refused = {
        rf"is a test .* fold rows validates rows 200 to {n}, before row {tail}": (
            RowsSplit(((0, 200),), (200, n))
        ),
        rf"is a test .* fold rows validates rows 200 to 300, before row {tail}": (
            RowsSplit(((0, 200),), (200, 300))
        ),
        rf"fold rows trains on rows 0 to {tail + 40}, past row {tail}": (
            RowsSplit(((0, tail + 40),), (tail + 40, n))
        ),
    }
    for message, split in refused.items():
        test = synthetic.evaluation(dataset, split=split)
        with pytest.raises(Refused, match=message):
            _run(ledger, dataclasses.replace(test, test=True), synthetic.ridge(1))
    test = synthetic.evaluation(dataset, split=RowsSplit(((0, tail),), (tail, n)))
    report = _run(ledger, dataclasses.replace(test, test=True), synthetic.ridge(1))
    assert report.scores_recorded == 1


def _with_val(ledger: Ledger, test: bool = True) -> tuple[str, int, int, int]:
    rows = synthetic.generate(
        start="2025-01-01", months=4, rows_per_day=4, seed=7, drift_at="2025-03-01"
    )
    dataset = record(
        ledger,
        rows,
        source="with_val",
        params={},
        targets=(synthetic.TARGET,),
        val_from="2025-03-01",
        test_from="2025-04-01" if test else None,
    )
    tail = rows.index_of("2025-04-01") if test else rows.rows
    return dataset, rows.index_of("2025-03-01"), tail, rows.rows


def test_a_val_range_is_recorded_before_the_test_range_and_enters_the_id(ledger):
    rows = _dataset()
    kwargs = {"source": "rows", "params": {}, "targets": ("y",)}
    plain = record(ledger, rows, **kwargs)
    with_val = record(ledger, rows, val_from=30, test_from=40, **kwargs)
    assert with_val != plain != record(ledger, rows, test_from=40, **kwargs)
    assert ledger.latest(Event.DATASET, with_val)["payload"]["val_from"] == 30
    assert ledger.latest(Event.DATASET, plain)["payload"]["val_from"] is None
    listed = ledger.sql("SELECT id, val_from FROM event_dataset")
    assert {r["id"]: r["val_from"] for r in listed}[with_val] == 30
    refused = {
        "val_from 40 is row 40 and the test range is row 40": (40, 40),
        "val_from 0 is row 0 and the end is row": (0, None),
    }
    for message, (val, test) in refused.items():
        with pytest.raises(Refused, match=message):
            record(ledger, rows, val_from=val, test_from=test, **kwargs)
    with pytest.raises(Refused, match="no row to judge before the val range at row 30"):
        record(ledger, rows, external_rows=30, val_from=30, **kwargs)


def test_a_val_range_is_scored_once_by_a_val_evaluation(ledger):
    dataset, start, tail, n = _with_val(ledger)
    held = RowsSplit(((0, start),), (start, tail))
    plain = synthetic.evaluation(dataset, split=held)
    with pytest.raises(
        Refused,
        match=rf"not a val evaluation and fold rows validates rows {start} to {tail}, "
        rf"past row {start} where the dataset's val range starts",
    ):
        _run(ledger, plain, synthetic.ridge(1))
    val = dataclasses.replace(plain, val=True)
    assert val.id != plain.id
    ridge = synthetic.ridge(1)
    before = synthetic.evaluation(dataset, split=RowsSplit(((0, 100),), (100, start)))
    for dry in (True, False):
        with pytest.raises(
            Refused,
            match=rf"val evaluation {val.id} lists ridge_1m, which no run "
            "has declared; .* score them under the cross-validation evaluation first",
        ):
            _run(ledger, val, ridge, dry=dry)
    with pytest.raises(Refused, match="a note is about ids the log holds"):
        ml_lab.note(ledger, "check ridge_1m on val", tag="plan", about=[ridge.id])
    assert _run(ledger, before, ridge).scores_recorded == 1
    ml_lab.note(ledger, "ridge_1m is the reference", tag="decision", about=[ridge.id])
    for dry in (True, False):
        with pytest.raises(
            Refused,
            match=rf"val evaluation {val.id} lists ridge_1m, which no plan "
            rf"names; .* --tag plan --about {ridge.id}",
        ):
            _run(ledger, val, ridge, dry=dry)
    ml_lab.note(ledger, "check ridge_1m on val", tag="plan", about=[ridge.id])
    assert _run(ledger, val, synthetic.ridge(1)).scores_recorded == 1
    assert _run(ledger, val, synthetic.ridge(1)).scores_reused == 1
    (declared,) = ledger.sql(
        "SELECT val, test FROM event_evaluation WHERE id = ?", (val.id,)
    )
    assert (declared["val"], declared["test"]) == (1, 0)
    scorer = dataclasses.replace(val.scorer, directions={"pnl": "min"})
    again = dataclasses.replace(val, scorer=scorer)
    error = _run(ledger, again, synthetic.ridge(1)).failed["ridge_1m"]
    assert re.search(
        rf"val evaluation {val.id} already scored pipeline ridge_1m as "
        r"score \w+; a val evaluation scores each pipeline once",
        error,
    )
    test = synthetic.evaluation(dataset, split=RowsSplit(((0, tail),), (tail, n)))
    report = _run(ledger, dataclasses.replace(test, test=True), synthetic.ridge(1))
    assert report.scores_recorded == 1
    ml_lab.note(ledger, "a second look", tag="retract", about=[ridge.id])
    retried = _run(ledger, val, synthetic.ridge(1))
    assert not retried.scores_recorded
    assert "a val evaluation scores each pipeline once" in (retried.failed["ridge_1m"])


def test_a_val_evaluation_validates_its_range_and_trains_before_it(ledger):
    dataset, start, tail, n = _with_val(ledger)
    refused = {
        rf"is a val .* fold rows validates rows 100 to {tail}, before row {start}": (
            RowsSplit(((0, 100),), (100, tail))
        ),
        rf"is a val .* fold rows validates rows {start} to {n}, past row {tail} "
        rf"where the dataset's test range starts; .* Holdout\(train_size={start}, "
        rf"test_size={tail - start}\)": RowsSplit(((0, start),), (start, n)),
        rf"fold rows trains on rows 0 to {start + 20}, past row {start} where the "
        "dataset's val range starts": (
            RowsSplit(((0, start + 20),), (start + 20, tail))
        ),
    }
    for message, split in refused.items():
        val = synthetic.evaluation(dataset, split=split)
        with pytest.raises(Refused, match=message):
            _run(ledger, dataclasses.replace(val, val=True), synthetic.ridge(1))
    inside = RowsSplit(((0, 100), (start, tail)), (100, start))
    with pytest.raises(
        Refused, match=rf"fold rows trains on rows {start} to {tail}, past row {start}"
    ):
        _run(ledger, synthetic.evaluation(dataset, split=inside), synthetic.ridge(1))
    both = synthetic.evaluation(dataset, split=RowsSplit(((0, start),), (start, tail)))
    with pytest.raises(Refused, match="is both a test and a val evaluation"):
        both = dataclasses.replace(both, val=True, test=True)
        _run(ledger, both, synthetic.ridge(1))
    without_val = synthetic.evaluation(synthetic.dataset(ledger))
    with pytest.raises(
        Refused, match="is a val evaluation and dataset .* has no val range"
    ):
        _run(ledger, dataclasses.replace(without_val, val=True), synthetic.ridge(1))


def test_lab_run_refuses_an_unplanned_val_score_and_counts_the_planned(
    ledger, scratch, capsys
):
    dataset, start, tail, n = _with_val(ledger)
    module = scratch / "val.py"
    module.write_text(
        "import dataclasses\n"
        "from ml_lab import splits\n"
        "from tests import synthetic\n"
        "pipelines = [synthetic.ridge(1)]\n"
        "def evaluations(d):\n"
        f"    held = splits.Holdout(train_size={start}, test_size={tail - start})\n"
        "    return [dataclasses.replace(synthetic.evaluation(d, split=held), "
        "val=True, name='val')]\n"
    )
    args = ["--root", str(ledger.root), "run", str(module)]
    assert cli.main(args) == 1
    assert "lists ridge_1m, which no run has declared" in capsys.readouterr().err
    before = synthetic.evaluation(dataset, split=RowsSplit(((0, 100),), (100, start)))
    _run(ledger, before, synthetic.ridge(1))
    ml_lab.note(ledger, "val", tag="plan", about=[synthetic.ridge(1).id])
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "  val range: 1 pipeline scored on it so far" in out
    assert "comparisons" not in out
    assert re.search(
        r"^  pnl ridge_1m: \S+ over 1 fold, fit \S+ s; score \w+$", out, re.M
    )
    more = [synthetic.ridge(3), synthetic.ridge(6)]
    _run(ledger, before, *more)
    ml_lab.note(ledger, "two more", tag="plan", about=[p.id for p in more])
    three = scratch / "val_three.py"
    three.write_text(
        module.read_text().replace(
            "[synthetic.ridge(1)]",
            "[synthetic.ridge(1), synthetic.ridge(3), synthetic.ridge(6)]",
        )
    )
    assert cli.main([*args[:-1], str(three)]) == 0
    assert (
        "  val range: 3 pipelines scored on it so far, so 2 comparisons against a "
        "reference: read each interval at alpha=0.025 (0.05 / 2)\n"
    ) in capsys.readouterr().out


def test_a_val_range_without_a_test_range_runs_to_the_end(ledger):
    dataset, start, tail, n = _with_val(ledger, test=False)
    assert tail == n
    split = splits.Holdout(train_size=start)
    with pytest.raises(
        Refused, match="not a val evaluation and fold holdout validates"
    ):
        _run(ledger, synthetic.evaluation(dataset, split=split), synthetic.ridge(1))
    val = dataclasses.replace(synthetic.evaluation(dataset, split=split), val=True)
    before = synthetic.evaluation(dataset, split=RowsSplit(((0, 100),), (100, start)))
    _run(ledger, before, synthetic.ridge(1))
    ml_lab.note(ledger, "val", tag="plan", about=[synthetic.ridge(1).id])
    assert _run(ledger, val, synthetic.ridge(1)).scores_recorded == 1


def test_a_holdout_scores_a_test_size_after_its_cut(ledger):
    dataset, start, tail, n = _with_val(ledger)
    rows = load(ledger, dataset)
    (fold,) = splits.Holdout(train_size=start, test_size=tail - start).folds(rows)
    assert (fold.train, fold.test) == (((0, start),), (start, tail))
    assert splits.Holdout(train_size=start).folds(rows)[0].test == (start, n)
    with pytest.raises(Refused, match=rf"test_size={n} ends the scored range at row"):
        splits.Holdout(train_size=start, test_size=n).folds(rows)
    with pytest.raises(Refused, match="test_size='half': a fraction, or an int"):
        splits.Holdout(train_size=start, test_size="half").folds(rows)  # type: ignore[arg-type]
    same = synthetic.evaluation(dataset, split=splits.Holdout(train_size=start))
    explicit = dataclasses.replace(
        same, split=splits.Holdout(train_size=start, test_size=None)
    )
    assert same.id == explicit.id


def test_a_test_evaluation_rerun_after_a_code_edit_is_refused_before_it_fits(
    ledger, tmp_path
):
    code = tmp_path / "functions_s.py"
    code.write_text(
        (REPO / "tests" / "synthetic.py").read_text().replace("SYN", "SYNS")
    )
    module = cli._load(str(code))
    dataset, tail, n = _with_test(ledger, module.generate)
    split = splits.Holdout(train_size=tail / n)
    test = dataclasses.replace(module.evaluation(dataset, split=split), test=True)
    runs.run(ledger, [module.ridge(1)], test, code_root=tmp_path)
    before = _types(ledger)
    code.write_text(code.read_text().replace("0.01 * np.sum", "0.02 * np.sum"))
    module = cli._load(str(code))
    report = runs.run(ledger, [module.ridge(1)], test, code_root=tmp_path)
    assert "a test evaluation scores each pipeline once" in report.failed["ridge_1m"]
    after = _types(ledger)
    assert after.pop(Event.FAILED) == 1 and after.pop(Event.RUN) == 2
    assert after == {k: v for k, v in before.items() if k != Event.RUN}


def test_two_runs_racing_on_a_test_evaluation_score_a_pipeline_once(
    ledger, scratch, tmp_path
):
    dataset, tail, n = _with_test(ledger)
    gate = tmp_path / "gate"
    gate.mkdir()
    race = scratch / "race.py"
    race.write_text(
        "import os, pathlib, time\n"
        "from ml_lab.experiment import Evaluation, Scorer\n"
        "from ml_lab.splits import Holdout\n"
        "from tests import synthetic\n"
        "pipelines = [synthetic.ridge(1)]\n"
        "def gated(pred, dataset, rows, config):\n"
        "    gate = pathlib.Path(os.environ['RACE_GATE'])\n"
        "    (gate / os.environ['ML_LAB_ACTOR']).touch()\n"
        "    deadline = time.monotonic() + 60\n"
        "    while len(list(gate.iterdir())) < 2 and time.monotonic() < deadline:\n"
        "        time.sleep(0.01)\n"
        "    return synthetic.sign_sim(pred, dataset, rows, config)\n"
        "scorer = Scorer(gated, synthetic.sim_metrics, "
        "{'pnl': os.environ['ML_LAB_ACTOR']})\n"
        "def evaluations(d):\n"
        f"    split = Holdout(train_size={tail / n!r})\n"
        "    return [Evaluation(d, split, scorer, synthetic.SimConfig(0.001), "
        "test=True, name='test')]\n"
    )
    paths = [str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "RACE_GATE": str(gate)}
    command = [sys.executable, "-m", "ml_lab.cli", "--root", str(ledger.root), "run"]
    racers = [
        subprocess.Popen(
            [*command, str(race), "--dataset", dataset],
            env={**env, "ML_LAB_ACTOR": direction},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for direction in ("max", "min")
    ]
    outs = [r.communicate(timeout=300)[0].decode() for r in racers]
    assert sorted(r.returncode for r in racers) == [0, 1], outs
    assert _count(ledger, "event_score") == 1
    (failure,) = ledger.sql("SELECT error FROM event_failure")
    assert "a test evaluation scores each pipeline once" in failure["error"]


def test_a_fit_carries_code_identity_and_its_model_reloads_without_pickle(
    ledger, evaluation
):
    pipeline = synthetic.ridge(3)
    _run(ledger, evaluation, pipeline)
    fit = ledger.events(Event.FIT)[0]
    payload = fit["payload"]
    assert "tests/synthetic.py" in payload["import_shas"]
    assert payload["model"]["format"] == "arrow-arrays"
    lock = dict(
        line.split("==", 1)
        for line in ledger.get_blob(payload["env_lock"]["sha"]).decode().split()
    )
    assert {"python", "numpy", "polars"} <= set(lock) and "pytest" not in lock
    assert lock[identity.TOOL] == importlib.metadata.version(identity.TOOL)
    run = ledger.latest(Event.RUN, payload["run"])
    assert "commit" in run["payload"]["git"]
    model = _loaded(pipeline, ledger, payload["model"]["sha"])
    assert model.weights.shape == (3,)


def test_the_run_commit_reads_back_without_quoting(ledger, evaluation):
    _run(ledger, evaluation, synthetic.ridge(3))
    commit = ledger.events(Event.RUN)[0]["payload"]["git"]["commit"]
    assert ledger.sql("SELECT code_commit FROM event_run") == [{"code_commit": commit}]


def test_a_changed_source_file_is_a_new_fit_and_score_but_the_same_pipeline(
    ledger, tmp_path
):
    code = tmp_path / "functions_v.py"
    code.write_text(
        (REPO / "tests" / "synthetic.py").read_text().replace("SYN", "SYNV")
    )
    module = cli._load(str(code))
    dataset = module.dataset(ledger)
    evaluation = module.evaluation(dataset)
    pipeline = module.ridge(3)
    runs.run(ledger, [pipeline], evaluation, code_root=tmp_path)
    first_score = _latest(ledger, evaluation)["ridge_3m"]
    code.write_text(code.read_text().replace("0.01 * np.sum", "0.02 * np.sum"))
    module = cli._load(str(code))
    report = runs.run(ledger, [module.ridge(3)], evaluation, code_root=tmp_path)
    assert module.ridge(3).id == pipeline.id
    assert report.fits_computed > 0 and report.scores_recorded == 1
    assert _latest(ledger, evaluation)["ridge_3m"] != first_score
    assert ledger.latest(Event.SCORE, first_score) is not None


def test_a_changed_scorer_rescores_without_refitting(ledger, tmp_path):
    functions = tmp_path / "functions_w.py"
    functions.write_text(
        (REPO / "tests" / "synthetic.py").read_text().replace("SYN", "SYNW")
    )
    scoring = tmp_path / "scoring_w.py"
    scoring.write_text(
        "import numpy as np\n"
        "from ml_lab.experiment import Scorer\n"
        "from functions_w import TARGET, sim_metrics\n\n"
        "def sim(pred, dataset, rows, config):\n"
        "    truth = dataset.column(TARGET, rows)\n"
        "    flips = np.abs(np.diff(np.sign(pred), prepend=0.0))\n"
        "    return np.column_stack([np.sign(pred) * truth - 0.001 * flips, flips])\n"
        'scorer = Scorer(sim, sim_metrics, {"pnl": "max", "turnover": "min"})\n'
    )
    module = cli._load(str(functions))
    evaluation = dataclasses.replace(
        module.evaluation(module.dataset(ledger)),
        scorer=cli._load(str(scoring)).scorer,
    )
    runs.run(ledger, [module.ridge(3)], evaluation, code_root=tmp_path)
    first = _latest(ledger, evaluation)["ridge_3m"]
    scoring.write_text(scoring.read_text().replace("0.001 * flips", "0.002 * flips"))
    changed = dataclasses.replace(evaluation, scorer=cli._load(str(scoring)).scorer)
    report = runs.run(ledger, [module.ridge(3)], changed, code_root=tmp_path)
    assert report.fits_computed == 0 and report.scores_recorded == 1
    assert _latest(ledger, evaluation)["ridge_3m"] != first


def test_a_failing_pipeline_is_recorded_and_the_rest_continue_and_a_rerun_resumes(
    ledger, dataset, evaluation
):
    folds = evaluation.split.folds(load(ledger, dataset))
    synthetic.FLAKY_CALLS.clear()
    flaky = synthetic.flaky()
    report = _run(ledger, evaluation, flaky, synthetic.ridge(1))
    assert list(report.failed) == ["flaky"] and "boom" in report.failed["flaky"]
    assert report.failed["flaky"].endswith(
        f"; fit on fold {folds[2].label}; targets and features are NaN outside the "
        "train segments; read them with dataset.column(name, train)"
    )
    assert report.fits_computed == 2 + len(folds) and report.scores_recorded == 1
    failure = ledger.sql("SELECT pipeline, error FROM event_failure")[0]
    assert failure["pipeline"] == flaky.id and "boom" in failure["error"]
    event = ledger.events(Event.FAILED, key=flaky.id)[-1]
    assert (
        "RuntimeError" in ledger.get_blob(event["payload"]["traceback"]["sha"]).decode()
    )
    again = _run(ledger, evaluation, flaky)
    assert again.fits_computed == len(folds) - 2 and again.scores_recorded == 1
    assert set(_latest(ledger, evaluation)) == {"flaky", "ridge_1m"}
    assert _count(ledger, "event_failure") == 0


def test_a_fit_that_imports_a_distribution_lazily_is_refused():
    pipeline = synthetic.ridge(3)
    dists = identity.imported_dists(pipeline.functions, REPO)
    before_pytest = {name for name in sys.modules if not name.startswith("pytest")}
    with pytest.raises(Refused, match="distributions \\[.*'pytest'"):
        guards.refuse_lazy_imports(pipeline, REPO, dists, before_pytest, "fit")


@pytest.mark.parametrize("stage", ["fit", "predict"])
def test_a_function_that_imports_a_repo_module_lazily_is_refused(
    ledger, evaluation, scratch, stage
):
    module, helper = _lazy_functions(scratch, stage)
    lazy = getattr(module, f"lazy_{stage}")
    p = dataclasses.replace(synthetic.ridge(1), **{stage: lazy}, name="lazy")
    report = _run(ledger, evaluation, p)
    assert f"{stage} imported lazily" in report.failed["lazy"]
    assert helper in report.failed["lazy"]
    assert _count(ledger, "event_prediction") == 0


def test_a_lazy_import_of_an_installed_submodule_is_not_a_repo_module(
    ledger, evaluation, scratch
):
    code = scratch / "lazy_venv_functions.py"
    code.write_text(LAZY_FUNCTIONS.format(helper="numpy.ma"))
    module = cli._load(str(code))
    p = dataclasses.replace(synthetic.ridge(1), predict=module.lazy_predict, name="pt")
    report = _run(ledger, evaluation, p)
    assert not report.failed and "pt" in _latest(ledger, evaluation)


def test_a_lazy_import_from_outside_the_code_root_is_refused(
    ledger, evaluation, scratch, tmp_path, monkeypatch
):
    (tmp_path / "outside_helper.py").write_text("K = 1\n")
    monkeypatch.syspath_prepend(tmp_path)
    code = scratch / "lazy_outside_functions.py"
    code.write_text(LAZY_FUNCTIONS.format(helper="outside_helper"))
    module = cli._load(str(code))
    p = dataclasses.replace(synthetic.ridge(1), fit=module.lazy_fit, name="out")
    report = _run(ledger, evaluation, p)
    assert "fit imported lazily: modules ['outside_helper']" in report.failed["out"]


def test_a_lazy_import_on_a_later_fold_is_named_as_one(ledger, evaluation, scratch):
    (scratch / "late_helper.py").write_text("K = 1\n")
    code = scratch / "late_functions.py"
    code.write_text(
        "from tests import synthetic\nSEEN = []\n\n"
        "def late_fit(dataset, train, config):\n"
        "    if SEEN:\n        import late_helper\n"
        "    SEEN.append(train)\n"
        "    return synthetic.ridge_fit(dataset, train, config)\n"
    )
    module = cli._load(str(code))
    p = dataclasses.replace(synthetic.ridge(1), fit=module.late_fit, name="late")
    failed = _run(ledger, evaluation, p).failed["late"]
    assert "fit imported lazily: modules ['late_helper']" in failed
    assert len(module.SEEN) == 2


def test_a_scorer_that_imports_a_repo_module_lazily_is_refused(
    ledger, evaluation, scratch
):
    (scratch / "scorer_helper.py").write_text("K = 1\n")
    code = scratch / "lazy_scorer.py"
    code.write_text(
        "from tests import synthetic\n\n"
        "def series(pred, dataset, rows, config):\n"
        "    import scorer_helper\n"
        "    return synthetic.sign_sim(pred, dataset, rows, config)\n"
    )
    scorer = dataclasses.replace(
        synthetic.sign_scorer, series=cli._load(str(code)).series
    )
    evaluation = dataclasses.replace(evaluation, scorer=scorer)
    report = _run(ledger, evaluation, synthetic.ridge(1))
    assert (
        "scorer imported lazily: modules ['scorer_helper']" in report.failed["ridge_1m"]
    )
    assert _count(ledger, "event_score") == 0


def test_the_run_records_the_resolution_file_when_present(ledger, evaluation):
    _run(ledger, evaluation, synthetic.ridge(3))
    run = ledger.events(Event.RUN)[0]["payload"]
    assert run["resolution"] is None or run["resolution"]["path"].startswith(
        ("uv.lock", "requirements")
    )


# Provenance ===========================================================================


def test_untracked_function_modules_are_in_the_run_diff(ledger, tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "new_functions.py").write_text("y = 2\n")
    git = provenance.git_state(ledger, repo)
    diff = ledger.get_blob(git["diff"]["sha"]).decode()
    assert git["dirty"] and "new_functions.py" in diff and "+y = 2" in diff


def test_a_large_untracked_file_is_named_in_the_run_diff_not_diffed(ledger, tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "big.csv").write_bytes(b"0" * (provenance.UNTRACKED_DIFF_CAP + 1))
    (repo / "b.py").write_text("y = 2\n")
    diff = ledger.get_blob(provenance.git_state(ledger, repo)["diff"]["sha"]).decode()
    assert "+y = 2" in diff and "not diffed: big.csv" in diff
    assert "+000" not in diff
    assert not (repo / ".git" / "index").read_bytes().count(b"b.py")


def test_git_keeps_the_raw_bytes_of_a_file_that_is_not_utf8(ledger, tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "a.py").write_bytes(b"x = '\xe9t\xe9'\n")
    git = provenance.git_state(ledger, repo)
    assert git["dirty"] and b"+x = '\xe9t\xe9'" in ledger.get_blob(git["diff"]["sha"])


def test_git_survives_a_dangling_untracked_symlink(ledger, tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "link.py").symlink_to(repo / "gone.py")
    (repo / "b.py").write_text("y = 2\n")
    git = provenance.git_state(ledger, repo)
    assert b"+y = 2" in ledger.get_blob(git["diff"]["sha"])


def test_git_before_the_first_commit_records_the_untracked_code(ledger, tmp_path):
    git = provenance.git_state(ledger, _repo(tmp_path / "repo", commit=False))
    assert git["commit"] is None and git["dirty"] is True
    assert b"+x = 1" in ledger.get_blob(git["diff"]["sha"])


def test_a_failing_git_leaves_no_fit_under_an_unrecorded_run(
    ledger, evaluation, monkeypatch
):
    def broken(ledger, root):
        raise RuntimeError("git broke")

    monkeypatch.setattr(provenance, "git_state", broken)
    with pytest.raises(RuntimeError, match="git broke"):
        _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(3))
    assert _count(ledger, "event_run") == _count(ledger, "event_fit") == 0
    assert _count(ledger, "event_failure") == 0


# Command line =========================================================================


def test_fy_run_merges_pipelines_from_several_modules_and_defaults_the_dataset(
    ledger, dataset, evaluation, scratch, capsys
):
    extra = scratch / "agent7.py"
    extra.write_text("from tests.synthetic import ridge\npipelines = [ridge(12)]\n")
    by_path = str(REPO / "tests" / "synthetic.py")
    assert cli.main(["--root", str(ledger.root), "run", by_path, str(extra)]) == 0
    out = capsys.readouterr().out
    assert "scores 4" in out and "fit ridge_12m " in out and "score ridge_12m " in out
    assert set(_latest(ledger, evaluation)) == {
        "ridge_1m",
        "ridge_3m",
        "ridge_6m",
        "ridge_12m",
    }
    again = ["--root", str(ledger.root), "run", by_path, "--dataset", dataset[:6]]
    assert cli.main(again) == 0
    assert "up to date" in capsys.readouterr().out


def test_fy_run_refuses_bad_experiments(ledger, dataset, scratch, capsys):
    extra = scratch / "bare.py"
    extra.write_text("from tests.synthetic import ridge\npipelines = [ridge(12)]\n")
    root = ["--root", str(ledger.root)]
    assert cli.main([*root, "run", str(extra)]) == 1
    assert "0 modules declare evaluations" in capsys.readouterr().err
    assert cli.main([*root, "run", "nope.decl"]) == 1
    assert "No module named 'nope'" in capsys.readouterr().err
    assert cli.main([*root, "run", "tests.synthetic", "--dataset", "zzz"]) == 1
    assert "0 matches" in capsys.readouterr().err
    empty = scratch / "none.py"
    empty.write_text("from tests.synthetic import evaluations\npipelines = []\n")
    assert cli.main([*root, "run", str(empty)]) == 1
    assert "no pipelines declared" in capsys.readouterr().err


def test_fy_run_refuses_a_shared_ledger_without_dataset_and_takes_a_source(
    ledger, dataset, evaluation, capsys
):
    record(
        ledger,
        synthetic.generate(
            start="2025-01-01", months=2, rows_per_day=5, seed=1, drift_at="2025-02-01"
        ),
        source="other",
        params={},
        targets=(synthetic.TARGET,),
    )
    root = ["--root", str(ledger.root)]
    assert cli.main([*root, "run", "tests.synthetic"]) == 1
    assert "several sources" in capsys.readouterr().err
    assert cli.main([*root, "run", "tests.synthetic", "--dataset", "synthetic"]) == 0
    assert set(_latest(ledger, evaluation)) == {"ridge_1m", "ridge_3m", "ridge_6m"}


def test_lab_run_and_ingest_refuse_a_project_outside_a_git_repo(
    ledger, dataset, tmp_path, capsys
):
    outside = tmp_path / "outside.py"
    outside.write_text("from tests.synthetic import dataset, evaluations, pipelines\n")
    written = len(ledger.events())
    for verb in ("run", "ingest"):
        assert cli.main(["--root", str(ledger.root), verb, str(outside)]) == 1
        err = capsys.readouterr().err
        assert (
            f"lab {verb}: {outside.resolve()} is not inside a git repository; git init"
            in err
        )
    assert len(ledger.events()) == written


def test_two_names_on_one_declaration_are_refused(ledger, evaluation):
    with pytest.raises(Refused, match="ridge_1m and twin"):
        _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(1).named("twin"))
    assert Event.PIPELINE not in _types(ledger)


def test_fy_run_refuses_a_root_without_a_ledger_and_creates_none(tmp_path, capsys):
    empty = tmp_path / "empty"
    assert cli.main(["--root", str(empty), "run", "tests.synthetic"]) == 1
    assert f"no ledger at {empty.resolve()}" in capsys.readouterr().err
    assert not empty.exists()
    assert cli.main(["--root", str(empty), "ingest", "tests.synthetic"]) == 0
    run = ["--root", str(empty), "run", "tests.synthetic", "--dataset", "zzz"]
    assert cli.main(run) == 1
    assert f"0 matches in {empty.resolve()}" in capsys.readouterr().err


def test_lab_run_flushes_each_progress_line(ledger, dataset, monkeypatch):
    class Recording(io.StringIO):
        flushed = ""

        def flush(self):
            self.flushed = self.getvalue()

    out = Recording()
    monkeypatch.setattr(sys, "stdout", out)

    def fake(ledger, pipelines, evaluation, *, log, **kwargs):
        log("fit ridge_1m 2025-05-01 0.1s")
        assert out.flushed.endswith("fit ridge_1m 2025-05-01 0.1s\n")
        return runs.RunReport()

    monkeypatch.setattr(runs, "run", fake)
    assert cli.main(["--root", str(ledger.root), "run", "tests.synthetic"]) == 0


def test_a_source_written_by_two_actors_resolves_to_the_actors_own(
    ledger, dataset, evaluation, monkeypatch, capsys
):
    monkeypatch.setenv("ML_LAB_ACTOR", "other-agent")
    second = synthetic.dataset(ledger, seed=8)
    assert second != dataset
    assert resolve(ledger, "synthetic") == second
    assert resolve(ledger, None) == second
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")
    assert resolve(ledger, "synthetic") == dataset
    monkeypatch.setenv("ML_LAB_ACTOR", "stranger")
    with pytest.raises(Refused, match="several actors, none by stranger") as info:
        resolve(ledger, "synthetic")
    assert dataset[:8] in str(info.value) and "other-agent" in str(info.value)
    with pytest.raises(Refused, match="several actors"):
        resolve(ledger, None)
    assert resolve(ledger, dataset[:8]) == dataset
    assert cli.main(["--root", str(ledger.root), "run", "tests.synthetic"]) == 1
    assert "several actors" in capsys.readouterr().err


def test_lab_run_and_ingest_refuse_an_unset_actor(ledger, dataset, monkeypatch, capsys):
    monkeypatch.delenv("ML_LAB_ACTOR")
    written = len(ledger.events())
    for verb in ("run", "ingest"):
        assert cli.main(["--root", str(ledger.root), verb, "tests.synthetic"]) == 1
        assert "set ML_LAB_ACTOR to the person or agent" in capsys.readouterr().err
    assert len(ledger.events()) == written


def test_lab_takes_the_root_before_or_after_the_verb(ledger, dataset, capsys):
    assert cli.main(["run", "--root", str(ledger.root), "tests.synthetic"]) == 0
    assert cli.main(["--root", str(ledger.root), "run", "tests.synthetic"]) == 0
    assert "up to date" in capsys.readouterr().out


def test_lab_run_hashes_from_the_git_root_of_the_evaluations_module(
    ledger, dataset, tmp_path, monkeypatch
):
    seen = {}

    def fake(ledger, pipelines, evaluation, **kwargs):
        seen.update(kwargs)
        return runs.RunReport()

    monkeypatch.setattr(runs, "run", fake)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    agent = tmp_path / "agent_root.py"
    agent.write_text(
        "import dataclasses\nfrom tests import synthetic\n\n"
        "def fit(dataset, train, config):\n"
        "    return synthetic.ridge_fit(dataset, train, config)\n\n"
        "pipelines = [dataclasses.replace(synthetic.ridge(12), fit=fit)]\n"
    )
    run = ["--root", str(ledger.root), "run", str(agent), "tests.synthetic"]
    assert cli.main(run) == 0 and sys.dont_write_bytecode
    assert seen["code_root"] == REPO and "experiments" not in seen


def test_lab_run_skips_a_failed_pipeline_in_later_evaluations(
    ledger, dataset, scratch, capsys
):
    sweep = scratch / "skip.py"
    sweep.write_text(
        "import dataclasses\nfrom tests import synthetic\n"
        "pipelines = [synthetic.ridge(1), dataclasses.replace(synthetic.ridge(3), "
        "predict=synthetic.peeking_predict, name='peek')]\n"
        "def evaluations(d):\n"
        "    return [dataclasses.replace(synthetic.evaluation(d, cost=c), name=f'c{c}')"
        " for c in (0.001, 0.01)]\n"
    )
    assert cli.main(["--root", str(ledger.root), "run", str(sweep)]) == 1
    out = capsys.readouterr().out
    assert out.count("lab run: peek failed") == 1
    assert "failed, skipped in later evaluations: peek" in out
    assert re.search(r"total over 2 evaluations: computed fits \d+", out)
    assert _count(ledger, "event_failure") == 1 and _count(ledger, "score_latest") == 2


def test_lab_run_skips_only_the_failed_id_of_two_pipelines_sharing_a_name(
    ledger, dataset, scratch, capsys
):
    sweep = scratch / "twins.py"
    sweep.write_text(
        "import dataclasses\nfrom tests import synthetic\n"
        "pipelines = [dataclasses.replace(synthetic.ridge(3), "
        "predict=synthetic.peeking_predict, name='ridge'), "
        "synthetic.ridge(1).named('ridge')]\n"
        "def evaluations(d):\n"
        "    return [dataclasses.replace(synthetic.evaluation(d, cost=c), name=f'c{c}')"
        " for c in (0.001, 0.01)]\n"
    )
    assert cli.main(["--root", str(ledger.root), "run", str(sweep)]) == 1
    assert capsys.readouterr().out.count("lab run: ridge failed") == 1
    rows = ledger.sql("SELECT evaluation_name, pipeline FROM score_latest")
    assert sorted(r["evaluation_name"] for r in rows) == ["c0.001", "c0.01"]
    assert {r["pipeline"] for r in rows} == {synthetic.ridge(1).id}


# Read back ============================================================================


def test_the_views_read_with_sqlite_alone(ledger, dataset, evaluation, tmp_path):
    folds = evaluation.split.folds(load(ledger, dataset))
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    db = sqlite3.connect(tmp_path / "ml-lab" / "ml_lab.sqlite")
    metrics = len(evaluation.scorer.directions)
    assert db.execute("SELECT COUNT(*) FROM score_fold").fetchone()[0] == (
        2 * len(folds) * metrics
    )
    assert db.execute("SELECT COUNT(*) FROM score_aggregate").fetchone()[0] == (
        2 * metrics
    )
    assert db.execute("SELECT COUNT(*) FROM score_latest").fetchone()[0] == 2
    assert db.execute("SELECT COUNT(*) FROM event_fit").fetchone()[0] == 2 * len(folds)
    assert db.execute("SELECT COUNT(*) FROM score_fit").fetchone()[0] == 2 * len(folds)
    assert (
        db.execute("SELECT SUM(duration_s) FROM score_fit").fetchone()
        == db.execute("SELECT SUM(duration_s) FROM event_fit").fetchone()
    )
    assert db.execute("SELECT DISTINCT source FROM score_latest").fetchall() == [
        ("synthetic",)
    ]
    scored, folds_, std, sha = db.execute(
        "SELECT score, n_folds, fold_std, series FROM score_aggregate"
    ).fetchone()
    assert folds_ == len(folds) and std > 0
    stored = ledger.latest(Event.SCORE, scored)["payload"]["series"]
    assert stored["sha"] == sha
    assert len(_load_series(ledger, sha)) == sum(stored["fold_rows"])
    assert db.execute("SELECT resolution, pipelines FROM event_run").fetchone()[1]
    recipe, start, end = db.execute(
        "SELECT recipe, span_start, span_end FROM event_dataset"
    ).fetchone()
    assert "targets" in json.loads(recipe) and start < end
    assert db.execute("SELECT DISTINCT dataset FROM event_score").fetchall() == [
        (dataset,)
    ]
    assert json.loads(
        db.execute("SELECT directions FROM event_evaluation").fetchone()[0]
    ) == dict(evaluation.scorer.directions)
    runs_ = {r for (r,) in db.execute("SELECT id FROM event_run")}
    assert {r for (r,) in db.execute("SELECT DISTINCT run FROM score_fit")} == runs_


def test_board_reads_names_and_values_without_a_join(ledger, evaluation):
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    rows = ledger.sql("SELECT * FROM board WHERE metric = 'pnl'")
    joined = ledger.sql(
        "SELECT l.name, a.pooled FROM score_latest l "
        "JOIN score_aggregate a ON a.score = l.score "
        "WHERE a.metric = 'pnl'"
    )
    assert {r["name"]: r["pooled"] for r in rows} == {
        r["name"]: r["pooled"] for r in joined
    }
    assert list(rows[0])[:5] == ["source", "evaluation_name", "name", "actor", "metric"]
    assert rows[0]["source"] == "synthetic" and rows[0]["n_folds"] > 1


def test_an_agent_ranks_and_pairs_against_the_house_score_it_reuses(
    ledger, evaluation, monkeypatch
):
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    monkeypatch.setenv("ML_LAB_ACTOR", "agent")
    report = _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(3))
    assert (report.scores_reused, report.scores_recorded) == (1, 1)
    rows = ledger.sql(
        "SELECT actor, name, direction, rank, fold_mean FROM board "
        "WHERE metric = 'pnl' ORDER BY rank"
    )
    assert {r["name"]: r["actor"] for r in rows} == {
        "ridge_1m": "tester",
        "ridge_3m": "agent",
        "ridge_6m": "tester",
    }
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert [r["fold_mean"] for r in rows] == sorted(
        (r["fold_mean"] for r in rows), reverse=True
    )
    pairs = ledger.sql(
        "SELECT actor, reference_name FROM head_to_head "
        "WHERE name = 'ridge_3m' AND metric = 'pnl'"
    )
    assert {(r["actor"], r["reference_name"]) for r in pairs} == {
        ("agent", "ridge_1m"),
        ("agent", "ridge_6m"),
    }
    flipped = {
        m: "min" if d == "max" else "max"
        for m, d in evaluation.scorer.directions.items()
    }
    scorer = dataclasses.replace(evaluation.scorer, directions=flipped)
    _run(ledger, dataclasses.replace(evaluation, scorer=scorer), synthetic.ridge(6))
    latest = ledger.sql("SELECT name, actor FROM score_latest")
    assert {r["name"]: r["actor"] for r in latest} == {
        "ridge_1m": "tester",
        "ridge_3m": "agent",
        "ridge_6m": "agent",
    }


def test_pair_fold_holds_the_pairs_head_to_head_sums(ledger, evaluation):
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    where = "WHERE name = 'ridge_1m' AND metric = 'pnl'"
    pairs = ledger.sql(f"SELECT * FROM pair_fold {where} ORDER BY fold")
    (row,) = ledger.sql(f"SELECT * FROM head_to_head {where}")
    delta = np.array([p["value"] - p["reference_value"] for p in pairs])
    assert np.allclose(delta, [p["delta"] for p in pairs])
    assert len(pairs) == row["n_folds"] and np.isclose(delta.mean(), row["delta_mean"])
    assert sum(p["win"] for p in pairs) == row["wins"]
    assert {p["reference_name"] for p in pairs} == {"ridge_6m"}
    folds = evaluation.split.folds(load(ledger, evaluation.dataset_id))
    assert [p["label"] for p in pairs] == [f.label for f in folds]


def test_a_retract_note_refits_a_pipeline_under_new_ids(ledger, evaluation):
    one, six = synthetic.ridge(1), synthetic.ridge(6)
    first = _run(ledger, evaluation, one, six)
    assert first.fits_computed and not _run(ledger, evaluation, one, six).fits_computed
    before = _latest(ledger, evaluation)
    ml_lab.note(ledger, "fit under a tool bug", tag="retract", about=[one.id])
    current = "SELECT name, current FROM board WHERE metric = 'pnl' ORDER BY name"
    assert [r["current"] for r in ledger.sql(current)] == [0, 1]
    lines: list[str] = []
    dry = _run(ledger, evaluation, one, six, dry=True, log=lines.append)
    assert dry.fits_computed == first.fits_computed // 2
    assert any("would fit ridge_1m" in x and "retracted by 1 note" in x for x in lines)
    again = _run(ledger, evaluation, one, six)
    assert again.fits_computed == dry.fits_computed and again.scores_recorded == 1
    after = _latest(ledger, evaluation)
    assert after["ridge_1m"] != before["ridge_1m"]
    assert after["ridge_6m"] == before["ridge_6m"]
    assert [r["current"] for r in ledger.sql(current)] == [1, 1]
    marked = ledger.sql(
        "SELECT COUNT(*) AS n FROM event WHERE type = 'fit_computed' "
        "AND json_extract(payload, '$.retracted') = 1"
    )
    assert marked[0]["n"] == again.fits_computed
    assert not _run(ledger, evaluation, one, six).fits_computed


def test_merge_applies_every_variants_changes_to_the_base():
    base = synthetic.ridge(3)
    shrunk = base.with_params(alpha=0.5).named("shrunk")
    scaled = dataclasses.replace(
        base, postprocess=synthetic.scale, postprocess_config=2.0, name="scaled"
    )
    lagged = dataclasses.replace(base, features=synthetic.lagged_f0, name="lagged")
    assert ml_lab.changes(base, shrunk) == {"params.alpha": (1.0, 0.5)}
    assert ml_lab.changes(base, base.named("other")) == {}
    mixed = synthetic.blend(base, shrunk, shrink=0.0)
    assert ml_lab.changes(mixed, synthetic.blend(base, shrunk, shrink=0.5)) == {
        "params.shrink": (0.0, 0.5)
    }
    both = ml_lab.merge(base, shrunk, scaled, lagged)
    assert both.name == "shrunk+scaled+lagged"
    assert ml_lab.changes(base, both) == {
        "features": (None, "tests.synthetic:lagged_f0"),
        "params.alpha": (1.0, 0.5),
        "postprocess": (None, "tests.synthetic:scale"),
        "postprocess_config": (None, 2.0),
    }
    by_hand = dataclasses.replace(
        base.with_params(alpha=0.5),
        postprocess=synthetic.scale,
        postprocess_config=2.0,
        features=synthetic.lagged_f0,
    )
    assert both.id == by_hand.id
    assert ml_lab.merge(base, shrunk, shrunk.named("again")).id == shrunk.id
    assert ml_lab.merge(base, base.named("same"), name="kept").id == base.id
    other = dataclasses.replace(base, features=synthetic.lagged_f1_as_f0, name="other")
    stacked = ml_lab.merge(base, lagged, other)
    assert stacked.features == (synthetic.lagged_f0, synthetic.lagged_f1_as_f0)
    on_top = dataclasses.replace(
        lagged, features=(synthetic.lagged_f0, synthetic.lagged_f1_as_f0), name="on_top"
    )
    assert ml_lab.merge(lagged, on_top, lagged.with_params(alpha=0.5)).features == (
        synthetic.lagged_f0,
        synthetic.lagged_f1_as_f0,
    )
    with pytest.raises(
        Refused,
        match=r"shrunk and strong both change params.alpha, to 0.5 and 4.0; they are "
        "two levels of one factor",
    ):
        ml_lab.merge(base, shrunk, base.with_params(alpha=4.0).named("strong"))
    swapped = dataclasses.replace(lagged, features=synthetic.lagged_f1_as_f0)
    with pytest.raises(Refused, match="both change features"):
        ml_lab.merge(lagged, on_top, swapped.named("swapped"))
    with pytest.raises(Refused, match="merge needs at least one variant"):
        ml_lab.merge(base)
    wide = base.with_params(columns=(*synthetic.FEATURES, "a")).named("wide")
    wider = base.with_params(columns=(*synthetic.FEATURES, "b", "a")).named("wider")
    assert ml_lab.merge(base, wide, wider, shrunk).params.columns == (
        *synthetic.FEATURES,
        "a",
        "b",
    )
    narrow = base.with_params(columns=("f0",)).named("narrow")
    slow = base.with_params(train_window_months=6, alpha=4.0).named("slow")
    with pytest.raises(Refused) as refused:
        ml_lab.merge(base, shrunk, wide, slow, narrow)
    assert re.search(
        r"shrunk and slow both change params.alpha, to 0.5 and 4.0; wide and narrow "
        r"both change params.columns, to .*; they are two levels of one factor",
        str(refused.value),
    )


def _factors() -> tuple[Pipeline, Pipeline, Pipeline, Pipeline]:
    base = synthetic.ridge(3)
    shrunk = base.with_params(alpha=50.0).named("shrunk")
    slow = base.with_params(train_window_months=6).named("slow")
    scaled = dataclasses.replace(
        base, postprocess=synthetic.scale, postprocess_config=2.0, name="scaled"
    )
    return base, shrunk, slow, scaled


def test_factorial_lays_out_every_combination_of_the_variants():
    base, shrunk, slow, scaled = _factors()
    full = ml_lab.factorial(base, shrunk, slow, scaled)
    assert list(full) == [
        (),
        ("shrunk",),
        ("slow",),
        ("scaled",),
        ("shrunk", "slow"),
        ("shrunk", "scaled"),
        ("slow", "scaled"),
        ("shrunk", "slow", "scaled"),
    ]
    assert full[()] is base and full["slow",] is slow
    assert full["shrunk", "scaled"].id == ml_lab.merge(base, shrunk, scaled).id
    assert full["shrunk", "scaled"].name == "shrunk+scaled"
    assert len({p.id for p in full.values()}) == 8
    half = ml_lab.factorial(base, shrunk, slow, scaled, half=True)
    assert list(half) == [
        ("shrunk",),
        ("slow",),
        ("scaled",),
        ("shrunk", "slow", "scaled"),
    ]
    wide = base.with_params(columns=(*synthetic.FEATURES, "a")).named("wide")
    four = ml_lab.factorial(base, shrunk, slow, scaled, wide, half=True)
    assert len(four) == 8 and () in four and all(len(on) % 2 == 0 for on in four)
    with pytest.raises(Refused, match="needs at least 2 variants"):
        ml_lab.factorial(base, shrunk)
    with pytest.raises(Refused, match="needs at least 3 variants"):
        ml_lab.factorial(base, shrunk, slow, half=True)
    with pytest.raises(Refused, match="each under its own name"):
        ml_lab.factorial(base, shrunk, slow.named("shrunk"))
    with pytest.raises(Refused, match="each under its own name"):
        ml_lab.factorial(base, shrunk, slow.named(""))
    with pytest.raises(Refused, match="two levels of one factor"):
        ml_lab.factorial(base, shrunk, base.with_params(alpha=4.0).named("strong"))


def test_effects_reads_main_effects_and_interactions_fold_by_fold(ledger, evaluation):
    base, shrunk, slow, scaled = _factors()
    full = ml_lab.factorial(base, shrunk, slow, scaled)
    _run(ledger, evaluation, *full.values())

    def folds(pipeline: Pipeline) -> np.ndarray:
        rows = ledger.sql(
            "SELECT s.value FROM score_fold s JOIN score_latest l ON l.score = s.score"
            " WHERE l.pipeline = ? AND s.metric = 'pnl' ORDER BY s.fold",
            (pipeline.id,),
        )
        return np.array([r["value"] for r in rows])

    y = {on: folds(pipeline) for on, pipeline in full.items()}
    read = ml_lab.effects(ledger, evaluation.id, "pnl", full)
    assert [e.factors for e in read] == [
        ("shrunk",),
        ("slow",),
        ("scaled",),
        ("shrunk", "slow"),
        ("shrunk", "scaled"),
        ("slow", "scaled"),
    ]
    assert all(e.aliases == () for e in read)
    by = {e.factors: e for e in read}
    on = np.mean([v for k, v in y.items() if "shrunk" in k], axis=0)
    off = np.mean([v for k, v in y.items() if "shrunk" not in k], axis=0)
    main = by["shrunk",]
    assert main.n_folds == len(on) > 1 and np.isclose(main.effect, (on - off).mean())
    assert main.std is not None and main.se is not None and main.t is not None
    assert np.isclose(main.std, (on - off).std(ddof=1))
    assert np.isclose(main.se, main.std / np.sqrt(main.n_folds))
    assert np.isclose(main.t, main.effect / main.se)
    with_slow = np.mean(
        [
            y[k] - y[tuple(n for n in k if n != "shrunk")]
            for k in y
            if "shrunk" in k and "slow" in k
        ],
        axis=0,
    )
    without_slow = np.mean(
        [
            y[k] - y[tuple(n for n in k if n != "shrunk")]
            for k in y
            if "shrunk" in k and "slow" not in k
        ],
        axis=0,
    )
    pair = by["shrunk", "slow"]
    assert np.isclose(pair.effect, ((with_slow - without_slow) / 2).mean())

    two = ml_lab.factorial(base, shrunk, slow)
    small = {e.factors: e for e in ml_lab.effects(ledger, evaluation.id, "pnl", two)}
    alone = (y["shrunk",] - y[()] + y["shrunk", "slow"] - y["slow",]) / 2
    assert np.isclose(small["shrunk",].effect, alone.mean())
    apart = (y["shrunk", "slow"] - y["slow",] - (y["shrunk",] - y[()])) / 2
    assert np.isclose(small["shrunk", "slow"].effect, apart.mean())

    half = ml_lab.factorial(base, shrunk, slow, scaled, half=True)
    fraction = ml_lab.effects(ledger, evaluation.id, "pnl", half)
    assert [(e.factors, e.aliases) for e in fraction] == [
        (("shrunk",), (("slow", "scaled"),)),
        (("slow",), (("shrunk", "scaled"),)),
        (("scaled",), (("shrunk", "slow"),)),
    ]
    summed = by["shrunk",].effect + by["slow", "scaled"].effect
    assert np.isclose(fraction[0].effect, summed)

    with pytest.raises(Refused, match="each on in exactly half the pipelines"):
        ml_lab.effects(ledger, evaluation.id, "pnl", {(): base, ("shrunk",): shrunk})
    lopsided = {k: v for k, v in full.items() if k != ()}
    with pytest.raises(Refused, match="each on in exactly half the pipelines"):
        ml_lab.effects(ledger, evaluation.id, "pnl", lopsided)
    ragged = {
        k: full[k]
        for k in [("shrunk",), ("slow",), ("shrunk", "scaled"), ("slow", "scaled")]
    }
    with pytest.raises(Refused, match="neither separable from nor aliased with"):
        ml_lab.effects(ledger, evaluation.id, "pnl", ragged)
    unscored = ml_lab.factorial(
        base, shrunk, base.with_params(train_window_months=9).named("idle")
    )
    with pytest.raises(Refused, match="no latest score"):
        ml_lab.effects(ledger, evaluation.id, "pnl", unscored)
    holdout = dataclasses.replace(evaluation, split=splits.Holdout(0.7), name="one")
    _run(ledger, holdout, *two.values())
    single = ml_lab.effects(ledger, holdout.id, "pnl", two)
    assert all(e.n_folds == 1 and e.std is None and e.t is None for e in single)


def test_pipeline_field_lists_each_declared_field_of_a_pipeline(ledger, evaluation):
    base = synthetic.ridge(3)
    shrunk = base.with_params(alpha=0.5).named("shrunk")
    blend = ml_lab.mean_blend(base, shrunk, name="pair")
    _run(ledger, evaluation, base, shrunk, blend)
    listed = ledger.sql("SELECT pipeline, field, value FROM pipeline_field")
    for pipeline in (base, shrunk, blend):
        own = {r["field"]: r["value"] for r in listed if r["pipeline"] == pipeline.id}
        assert own == ml_lab.pipeline_fields(pipeline)
    fields = ml_lab.pipeline_fields(blend)
    assert fields["members[1].params.alpha"] == 0.5
    assert fields["predict"] == "ml_lab.experiment:mean_predict" and "fit" not in fields
    effect = ledger.sql(
        "SELECT f.value, h.delta_mean FROM head_to_head h "
        "JOIN pipeline_field f ON f.pipeline = h.pipeline "
        "WHERE h.reference = ? AND h.metric = 'pnl' AND f.field = 'params.alpha'",
        (base.id,),
    )
    assert [r["value"] for r in effect] == [0.5]


def test_paired_sums_the_row_differences_of_two_scores(ledger, dataset, evaluation):
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    (row,) = ledger.sql(
        "SELECT score, reference_score, pooled_delta FROM head_to_head "
        "WHERE name = 'ridge_1m' AND metric = 'pnl'"
    )
    a, b = row["score"], row["reference_score"]
    result = ml_lab.paired(ledger, a, b, "pnl")
    series = {
        r["score"]: formats.arrays_load(ledger.get_blob(r["series"]))["pnl"]
        for r in ledger.sql("SELECT score, series FROM score_aggregate")
    }
    d = series[a] - series[b]
    assert result.n == len(d) and np.isclose(result.pooled_delta, row["pooled_delta"])
    assert np.isclose(result.se_iid, np.sqrt(len(d)) * d.std(ddof=1))
    assert result.se_chunk is None
    blocked = ml_lab.paired(ledger, a, b, "pnl", 1).se_chunk
    assert blocked is not None and np.isclose(blocked, result.se_iid, 0.1)
    blocked = ml_lab.paired(ledger, a, b, "pnl", 500)
    assert blocked.se_chunk == ml_lab.paired(ledger, a, b, "pnl", 500).se_chunk
    with pytest.warns(DeprecationWarning, match="block_rows is now chunk_rows"):
        renamed = ml_lab.paired(ledger, a, b, "pnl", block_rows=500)
    with pytest.warns(DeprecationWarning, match="se_block is now se_chunk"):
        assert renamed.se_block == blocked.se_chunk
    holdout = synthetic.evaluation(dataset, split=splits.Holdout(0.7))
    _run(ledger, holdout, synthetic.ridge(1))
    other = _latest(ledger, holdout)["ridge_1m"]
    with pytest.raises(Refused, match="cover different rows"):
        ml_lab.paired(ledger, a, other, "pnl")


def test_a_renamed_split_keeps_its_ids_and_its_old_name_for_a_release():
    with pytest.warns(DeprecationWarning, match="BlockedKFold is now ContiguousKFold"):
        old = splits.BlockedKFold
    assert old is splits.ContiguousKFold
    declared = identity.canonical(splits.ContiguousKFold(5, embargo_rows=3))
    assert declared == {
        "__type__": "ml_lab.splits:BlockedKFold",
        "n_splits": 5,
        "embargo_rows": 3,
    }
    with pytest.raises(AttributeError, match="has no attribute 'KFold'"):
        splits.KFold  # noqa: B018


def _sharpe(series: np.ndarray) -> dict[str, float]:
    pnl = series[:, 0]
    return {"sharpe": float(pnl.mean() / pnl.std()), "pnl": float(pnl.sum())}


def test_smallest_detectable_is_the_t_reach_of_the_folds():
    known = {(0.975, 4): 2.7764451, (0.8, 4): 0.9409646, (0.975, 1): 12.7062047}
    known |= {(0.995, 10): 3.1692727, (0.975, 1000): 1.9623391, (0.5, 3): 0.0}
    for (p, df), t in known.items():
        assert np.isclose(analytics._t_quantile(p, df), t, atol=1e-6), (p, df)
        assert np.isclose(analytics._t_quantile(1 - p, df), -t, atol=1e-6), (p, df)
    five = ml_lab.smallest_detectable(1.0, 5)
    assert np.isclose(five, (2.7764451 + 0.9409646) / np.sqrt(5))
    assert ml_lab.smallest_detectable(2.0, 5) == 2 * five
    assert ml_lab.smallest_detectable(1.0, 5, power=0.5) < five
    assert ml_lab.smallest_detectable(1.0, 5, alpha=0.01) > five
    assert ml_lab.smallest_detectable(1.0, 20) < five
    assert ml_lab.smallest_detectable(0.0, 5) == 0
    with pytest.raises(Refused, match="needs at least two folds"):
        ml_lab.smallest_detectable(1.0, 1)
    with pytest.raises(Refused, match="alpha=0 is not strictly between 0 and 1"):
        ml_lab.smallest_detectable(1.0, 5, alpha=0)
    with pytest.raises(Refused, match="power=1.0 is not strictly between"):
        ml_lab.smallest_detectable(1.0, 5, power=1.0)


def test_leave_one_out_reads_each_contribution_as_an_interval(ledger, evaluation):
    full, three, six = synthetic.ridge(1), synthetic.ridge(3), synthetic.ridge(6)
    _run(ledger, evaluation, full, three, six)
    without = {"three": three.id, "six": six.id}
    pairs = {
        r["reference"]: r
        for r in ledger.sql(
            "SELECT reference, delta_mean, delta_std, n_folds FROM head_to_head "
            "WHERE pipeline = ? AND metric = 'pnl'",
            (full.id,),
        )
    }
    read = ml_lab.leave_one_out(ledger, evaluation.id, "pnl", full.id, without, 0.0)
    assert [c.change for c in read] == ["three", "six"]
    for c in read:
        pair = pairs[c.pipeline]
        reach = analytics._t_quantile(0.975, c.n_folds - 1) / np.sqrt(c.n_folds)
        assert c.n_folds == pair["n_folds"]
        assert np.isclose(c.delta_mean, pair["delta_mean"])
        assert np.isclose(c.delta_std, pair["delta_std"])
        assert np.isclose(c.low, c.delta_mean - reach * c.delta_std)
        assert np.isclose(c.high, c.delta_mean + reach * c.delta_std)
        expected = "drop" if c.high < 0 else "keep" if c.low > 0 else "undecided"
        assert c.verdict == expected
    top = max(c.high for c in read)
    far = ml_lab.leave_one_out(ledger, evaluation.id, "pnl", full.id, without, top + 1)
    assert {c.verdict for c in far} == {"drop"}
    wide = ml_lab.leave_one_out(
        ledger, evaluation.id, "pnl", full.id, without, 0.0, alpha=0.001
    )
    assert all(
        w.low < c.low and w.high > c.high for w, c in zip(wide, read, strict=True)
    )
    cost = ml_lab.leave_one_out(
        ledger, evaluation.id, "turnover", full.id, {"six": six.id}, 0.0
    )
    (turnover,) = ledger.sql(
        "SELECT delta_mean FROM head_to_head WHERE pipeline = ? AND reference = ? "
        "AND metric = 'turnover'",
        (full.id, six.id),
    )
    assert np.isclose(cost[0].delta_mean, -turnover["delta_mean"])
    with pytest.raises(Refused, match="name at least one merge"):
        ml_lab.leave_one_out(ledger, evaluation.id, "pnl", full.id, {}, 0.0)
    with pytest.raises(Refused, match="a floor of 0 or more"):
        ml_lab.leave_one_out(ledger, evaluation.id, "pnl", full.id, without, -1.0)
    with pytest.raises(Refused, match="no latest score"):
        ml_lab.leave_one_out(ledger, evaluation.id, "pnl", full.id, {"x": "nope"}, 0)
    holdout = dataclasses.replace(evaluation, split=splits.Holdout(0.7), name="one")
    _run(ledger, holdout, full, six)
    with pytest.raises(Refused, match="at least two folds; at one fold read"):
        ml_lab.leave_one_out(ledger, holdout.id, "pnl", full.id, {"six": six.id}, 0)
    nodir = dataclasses.replace(
        evaluation,
        scorer=dataclasses.replace(synthetic.sign_scorer, directions={}),
        name="nodir",
    )
    _run(ledger, nodir, full, six)
    with pytest.raises(Refused, match="needs a metric with a direction"):
        ml_lab.leave_one_out(ledger, nodir.id, "pnl", full.id, {"six": six.id}, 0)


def test_paired_metric_resamples_two_series_together(ledger, dataset, evaluation):
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    (row,) = ledger.sql(
        "SELECT score, reference_score, delta_mean, n_folds FROM head_to_head "
        "WHERE name = 'ridge_1m' AND metric = 'pnl'"
    )
    a, b = row["score"], row["reference_score"]
    summed = ml_lab.paired_metric(ledger, a, b, synthetic.sim_metrics, "pnl")
    assert summed.n_folds == row["n_folds"] == len(summed.fold_deltas)
    assert np.isclose(summed.delta, row["delta_mean"])
    assert summed.low < summed.delta < summed.high
    iid = ml_lab.paired(ledger, a, b, "pnl").se_iid / summed.n_folds
    assert np.isclose(summed.se, iid, rtol=0.15)
    ratio = ml_lab.paired_metric(ledger, a, b, _sharpe, "sharpe", resamples=200)
    again = ml_lab.paired_metric(ledger, a, b, _sharpe, "sharpe", resamples=200)
    assert ratio == again and ratio.se > 0 and ratio.resamples == 200
    blocked = ml_lab.paired_metric(ledger, a, b, _sharpe, "sharpe", 50, 200)
    assert blocked.delta == ratio.delta and blocked.se != ratio.se
    holdout = synthetic.evaluation(dataset, split=splits.Holdout(0.7))
    _run(ledger, holdout, synthetic.ridge(1), synthetic.ridge(6))
    one = _latest(ledger, holdout)
    (pair,) = ledger.sql(
        "SELECT t, delta_mean FROM head_to_head WHERE evaluation = ? "
        "AND name = 'ridge_1m' AND metric = 'pnl'",
        (holdout.id,),
    )
    single = ml_lab.paired_metric(
        ledger, one["ridge_1m"], one["ridge_6m"], _sharpe, "pnl", resamples=200
    )
    assert pair["t"] is None and single.n_folds == 1 and single.se > 0
    assert np.isclose(single.delta, pair["delta_mean"])
    with pytest.raises(Refused, match="cover different rows"):
        ml_lab.paired_metric(ledger, a, one["ridge_1m"], _sharpe, "sharpe")
    with pytest.raises(Refused, match=r"metrics returns \['pnl', 'sharpe'\], not auc"):
        ml_lab.paired_metric(ledger, a, b, _sharpe, "auc")
    with pytest.raises(Refused, match="a spread needs at least two resamples"):
        ml_lab.paired_metric(ledger, a, b, _sharpe, "sharpe", resamples=1)
    assert ratio.alpha == 0.05
    narrow = ml_lab.paired_metric(
        ledger, a, b, _sharpe, "sharpe", resamples=200, alpha=0.5
    )
    assert narrow.alpha == 0.5 and narrow.se == ratio.se
    assert ratio.low < narrow.low < narrow.high < ratio.high
    with pytest.raises(Refused, match="pass resamples of at least 400"):
        ml_lab.paired_metric(
            ledger, a, b, _sharpe, "sharpe", resamples=200, alpha=0.005
        )
    with pytest.raises(Refused, match="alpha=1 is not strictly between 0 and 1"):
        ml_lab.paired_metric(ledger, a, b, _sharpe, "sharpe", alpha=1)


def test_paired_pairs_a_refit_cadence_twin_over_the_same_rows(
    ledger, dataset, evaluation
):
    house = dataclasses.replace(
        evaluation,
        split=dataclasses.replace(evaluation.split, step=2, test_units=2),
        name="house",
    )
    _run(ledger, house, synthetic.ridge(1), synthetic.ridge(6))
    _run(ledger, evaluation, synthetic.ridge(1))
    data = load(ledger, dataset)
    assert [f.test for f in house.split.folds(data)] != [
        f.test for f in evaluation.split.folds(data)
    ]
    slow, fast = _latest(ledger, house)["ridge_1m"], _latest(ledger, evaluation)
    result = ml_lab.paired(ledger, slow, fast["ridge_1m"], "pnl")
    assert result.n == data.rows - data.index_of("2025-05-01")
    assert len(result.fold_deltas) == len(house.split.folds(data))
    assert np.isclose(sum(result.fold_deltas), result.pooled_delta)
    same = ml_lab.paired(ledger, slow, _latest(ledger, house)["ridge_6m"], "pnl")
    (row,) = ledger.sql(
        "SELECT delta FROM pair_fold WHERE score = ? AND reference_score = ? "
        "AND metric = 'pnl' AND fold = 0",
        (slow, _latest(ledger, house)["ridge_6m"]),
    )
    assert np.isclose(same.fold_deltas[0], row["delta"])
    overlapping = dataclasses.replace(
        evaluation,
        split=dataclasses.replace(evaluation.split, step=1, test_units=2),
        name="overlapping",
    )
    _run(ledger, overlapping, synthetic.ridge(1), synthetic.ridge(6))
    both = _latest(ledger, overlapping)
    paired = ml_lab.paired(ledger, both["ridge_1m"], both["ridge_6m"], "pnl")
    assert paired.n > data.rows - data.index_of("2025-05-01")
    with pytest.raises(Refused, match="not in row order"):
        ml_lab.paired(ledger, both["ridge_1m"], slow, "pnl")
    sweep = dataclasses.replace(
        overlapping, scorer_params=synthetic.SimConfig(0.01), name="sweep"
    )
    _run(ledger, sweep, synthetic.ridge(1))
    swept = ml_lab.paired(
        ledger, both["ridge_1m"], _latest(ledger, sweep)["ridge_1m"], "pnl"
    )
    assert swept.n == paired.n
    elsewhere = synthetic.evaluation(synthetic.dataset(ledger, seed=8))
    _run(ledger, elsewhere, synthetic.ridge(1))
    with pytest.raises(Refused, match="different datasets"):
        ml_lab.paired(
            ledger, fast["ridge_1m"], _latest(ledger, elsewhere)["ridge_1m"], "pnl"
        )


def test_head_to_head_is_the_fold_by_fold_difference_and_the_series_is_named(
    ledger, evaluation
):
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    scores = _latest(ledger, evaluation)
    values = {}
    for name, score in scores.items():
        rows = ledger.sql(
            "SELECT value FROM score_fold WHERE score = ? AND metric = 'pnl' "
            "ORDER BY fold",
            (score,),
        )
        values[name] = np.array([r["value"] for r in rows])
    d = values["ridge_1m"] - values["ridge_6m"]
    row = ledger.sql(
        "SELECT * FROM head_to_head WHERE name = 'ridge_1m' AND reference_name = "
        "'ridge_6m' AND metric = 'pnl'"
    )[0]
    assert row["n_folds"] == len(d) and row["wins"] == int((d > 0).sum())
    assert np.isclose(row["delta_mean"], d.mean())
    assert np.isclose(row["delta_std"], d.std(ddof=1))
    assert np.isclose(row["t"], d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    sha = ledger.sql("SELECT series FROM score_aggregate LIMIT 1")
    assert list(formats.arrays_load(ledger.get_blob(sha[0]["series"]))) == [
        "pnl",
        "flips",
    ]


def test_head_to_head_names_its_evaluation_and_reconciles_with_the_pooled_value(
    ledger, evaluation
):
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    row = ledger.sql(
        "SELECT * FROM head_to_head WHERE name = 'ridge_1m' AND reference_name = "
        "'ridge_6m' AND metric = 'pnl'"
    )[0]
    assert (row["evaluation_name"], row["source"]) == ("", "synthetic")
    agg = {
        r["score"]: r
        for r in ledger.sql(
            "SELECT score, pooled, fold_mean FROM score_aggregate WHERE metric = 'pnl'"
        )
    }
    a, b = agg[row["score"]], agg[row["reference_score"]]
    assert np.isclose(row["pooled_delta"], a["pooled"] - b["pooled"])
    assert np.isclose(row["delta_mean"], a["fold_mean"] - b["fold_mean"])


def test_wins_follow_the_direction_recorded_with_each_score(
    ledger, tmp_path, monkeypatch
):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    functions = tmp_path / "functions_x.py"
    functions.write_text(
        (REPO / "tests" / "synthetic.py").read_text().replace("SYN", "SYNX")
    )
    scoring = tmp_path / "scoring_x.py"
    scoring.write_text(
        "from ml_lab.experiment import Scorer\n"
        "from functions_x import sign_sim, sim_metrics\n\n"
        "def sim(pred, dataset, rows, config):\n"
        "    return sign_sim(pred, dataset, rows, config)\n"
        'scorer = Scorer(sim, sim_metrics, {"pnl": "max", "turnover": "min"})\n'
    )
    module = cli._load(str(functions))
    evaluation = dataclasses.replace(
        module.evaluation(module.dataset(ledger)),
        scorer=cli._load(str(scoring)).scorer,
    )
    pipelines = [module.ridge(1), module.ridge(3)]
    runs.run(ledger, pipelines, evaluation, code_root=tmp_path)
    query = (
        "SELECT n_folds, wins FROM head_to_head WHERE name = 'ridge_1m' "
        "AND metric = 'pnl'"
    )
    (before,) = ledger.sql(query)
    declared = evaluation.id
    scoring.write_text(scoring.read_text().replace('"pnl": "max"', '"pnl": "min"'))
    scorer = importlib.reload(cli._load(str(scoring))).scorer
    flipped = dataclasses.replace(evaluation, scorer=scorer)
    assert flipped.id == declared
    runs.run(ledger, pipelines, flipped, code_root=tmp_path)
    (after,) = ledger.sql(query)
    assert 0 < before["wins"] < before["n_folds"]
    assert after["wins"] == before["n_folds"] - before["wins"]


def test_board_and_wins_rank_a_metric_by_its_newest_direction(ledger, evaluation):
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(6))
    flipped = {"pnl": "min", "turnover": "min"}
    scorer = dataclasses.replace(evaluation.scorer, directions=flipped)
    _run(ledger, dataclasses.replace(evaluation, scorer=scorer), synthetic.ridge(6))
    rows = ledger.sql(
        "SELECT direction, rank, fold_mean FROM board WHERE metric = 'pnl' "
        "ORDER BY rank"
    )
    assert [(r["direction"], r["rank"]) for r in rows] == [("min", 1), ("min", 2)]
    assert rows[0]["fold_mean"] < rows[1]["fold_mean"]
    pairs = ledger.sql("SELECT wins, n_folds FROM head_to_head WHERE metric = 'pnl'")
    assert sum(r["wins"] for r in pairs) == pairs[0]["n_folds"]


def test_a_one_fold_holdout_pairs_the_stored_series_by_row(ledger, dataset):
    holdout = synthetic.evaluation(dataset, split=splits.Holdout(0.7))
    _run(ledger, holdout, synthetic.ridge(1), synthetic.ridge(6))
    row = ledger.sql(
        "SELECT * FROM head_to_head WHERE name = 'ridge_1m' AND metric = 'pnl'"
    )[0]
    assert row["n_folds"] == 1 and row["delta_std"] is None and row["t"] is None
    series = ledger.sql(
        "SELECT score, series, fold_rows FROM score_aggregate "
        "WHERE metric = 'pnl' AND score IN (?, ?)",
        (row["score"], row["reference_score"]),
    )
    assert series[0]["fold_rows"] == series[1]["fold_rows"]
    pnl = {
        r["score"]: formats.arrays_load(ledger.get_blob(r["series"]))["pnl"]
        for r in series
    }
    d = pnl[row["score"]] - pnl[row["reference_score"]]
    assert np.isclose(d.sum(), row["pooled_delta"]) and d.std(ddof=1) > 0


def test_the_log_reads_as_it_stood(ledger, evaluation):
    _run(ledger, evaluation, synthetic.ridge(6))
    before = ledger.events()[-1]["seq"]
    _run(ledger, evaluation, synthetic.ridge(1))
    assert _count(ledger, "event_score WHERE seq <= ?", before) == 1
    assert len(ledger.events(Event.SCORE)) == 2


def test_connecting_drops_views_a_previous_build_left_behind(ledger):
    ledger._db.execute("CREATE VIEW paired_score AS SELECT * FROM head_to_head")
    names = Ledger(ledger.root).sql("SELECT name FROM sqlite_master WHERE type='view'")
    assert "paired_score" not in {r["name"] for r in names}


def _nan_metrics(series):
    return {"ic": float("nan")}


def nan_score(pred, dataset, rows, config):
    return np.zeros(rows[1] - rows[0])


nan_scorer = Scorer(nan_score, _nan_metrics, {"ic": "max"})


def test_a_non_finite_metric_fails_the_pipeline_naming_the_fold(ledger, evaluation):
    nan_evaluation = dataclasses.replace(
        evaluation, scorer=nan_scorer, scorer_params=None
    )
    error = _run(ledger, nan_evaluation, synthetic.ridge(3)).failed["ridge_3m"]
    assert "metrics ['ic'] are not finite on fold 2025-05-01" in error
    assert not ledger.events(Event.SCORE) and _count(ledger, "event_failure") == 1


def scalar_series(pred, dataset, rows, config):
    return np.float64(0.0)


def daily_series(pred, dataset, rows, config):
    starts = dataset.date_starts(*rows)[:-1] - rows[0]
    pnl = np.sign(pred) * dataset.column(synthetic.TARGET, rows)
    return np.add.reduceat(pnl, starts)


def _daily_metrics(series):
    return {"sharpe": float(series.mean() / series.std())}


scalar_scorer = Scorer(scalar_series, _nan_metrics, {"ic": "max"})
daily_scorer = Scorer(daily_series, _daily_metrics, {"sharpe": "max"})


def test_a_series_has_one_row_per_scoring_unit_and_a_scalar_is_refused(
    ledger, dataset, evaluation
):
    daily = dataclasses.replace(evaluation, scorer=daily_scorer, scorer_params=None)
    assert not _run(ledger, daily, synthetic.ridge(1)).failed
    folds = evaluation.split.folds(load(ledger, dataset))
    days = [
        len(
            np.unique(
                synthetic.clock(load(ledger, dataset))[lo:hi].astype("datetime64[D]")
            )
        )
        for lo, hi in (f.test for f in folds)
    ]
    (row,) = ledger.sql("SELECT fold_rows FROM score_aggregate")
    assert json.loads(row["fold_rows"]) == days
    scalar = dataclasses.replace(evaluation, scorer=scalar_scorer)
    error = _run(ledger, scalar, synthetic.ridge(1)).failed["ridge_1m"]
    assert error.endswith(
        "the scorer's series on fold 2025-05-01 has shape (): the series function "
        "returned a scalar; return one row per scoring unit, a row or a day"
    )


@dataclasses.dataclass(frozen=True)
class DottedSplit:
    def folds(self, dataset):
        cuts = (2000, 3000, 4000)
        return [
            splits.Fold(f"f{k}", ((0, c),), (c, c + 500)) for k, c in enumerate(cuts)
        ]


def _dotted_metrics(series):
    return {"hit.rate": float((series > 0).mean())}


def dotted_score(pred, dataset, rows, config):
    return np.sign(pred) * dataset.column(synthetic.TARGET, rows)


dotted_scorer = Scorer(dotted_score, _dotted_metrics, {"hit.rate": "max"})


def _sorting_metrics(series):
    series.sort(axis=0)
    return synthetic.sim_metrics(series)


def test_a_metrics_function_that_sorts_its_series_changes_nothing_stored(
    ledger, evaluation
):
    sorting = dataclasses.replace(
        evaluation,
        scorer=dataclasses.replace(synthetic.sign_scorer, metrics=_sorting_metrics),
    )
    _run(ledger, evaluation, synthetic.ridge(1))
    _run(ledger, sorting, synthetic.ridge(1))
    rows = ledger.sql("SELECT series, pooled FROM score_aggregate WHERE metric = 'pnl'")
    assert len(rows) == 2 and rows[0]["series"] == rows[1]["series"]
    assert math.isclose(rows[0]["pooled"], rows[1]["pooled"])


def test_a_dotted_metric_keeps_its_series_and_counts_wins(ledger, dataset):
    evaluation = Evaluation(
        dataset_id=dataset, split=DottedSplit(), scorer=dotted_scorer
    )
    _run(ledger, evaluation, synthetic.ridge(1), synthetic.ridge(3))
    rows = ledger.sql("SELECT series, fold_rows FROM score_aggregate")
    assert rows and all(r["series"] and r["fold_rows"] for r in rows)
    rows = ledger.sql("SELECT wins FROM head_to_head")
    assert rows and all(r["wins"] is not None for r in rows)


def _two_scores(ledger: Ledger, values: list[float]):
    ledger.append(Event.DATASET, "d", "d", {"source": "s"}, id="d")
    ledger.append(Event.EVALUATION, "e", "e", {"dataset": "d", "metrics": {}})
    for p in ("a", "b"):
        ledger.append(Event.PIPELINE, p, p, {"name": p})
    _score(ledger, "sa", "a", values)
    _score(ledger, "sb", "b", [0.0] * len(values))


def test_fold_and_delta_std_survive_a_large_metric_offset(ledger):
    _two_scores(ledger, [1e9 + i * i for i in range(4)])
    std = pytest.approx(np.std([0, 1, 4, 9], ddof=1), rel=1e-6)
    (row,) = ledger.sql("SELECT fold_std FROM score_aggregate WHERE score = 'sa'")
    assert row["fold_std"] == std
    (row,) = ledger.sql("SELECT delta_std FROM head_to_head WHERE pipeline = 'a'")
    assert row["delta_std"] == std


def test_a_null_fold_metric_is_left_out_of_the_fold_count_and_spread(ledger):
    _two_scores(ledger, [1.0, float("nan"), 4.0, 9.0])
    std = pytest.approx(np.std([1.0, 4.0, 9.0], ddof=1))
    query = "SELECT n_folds, fold_std FROM score_aggregate WHERE score = 'sa'"
    (row,) = ledger.sql(query)
    assert (row["n_folds"], row["fold_std"]) == (3, std)
    (row,) = ledger.sql(
        "SELECT n_folds, delta_std FROM head_to_head WHERE pipeline = 'a'"
    )
    assert (row["n_folds"], row["delta_std"]) == (3, std)


def _auc(series: np.ndarray) -> dict[str, float]:
    p, y = series[:, 0], series[:, 1] == 1
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n1, n0 = y.sum(), (~y).sum()
    return {"auc": float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))}


def auc_series(pred: np.ndarray, dataset: Dataset, rows: Range, config: None):
    return np.column_stack([pred, dataset.column("y", rows)])


auc_score = Scorer(auc_series, _auc, {"auc": "max"}, ("p", "y"))


def prior_fit(dataset: Dataset, train: Segments, config: None) -> float:
    return float(np.mean(np.concatenate([dataset.column("y", s) for s in train])))


def prior_predict(model: float, dataset: Dataset, rows: Range) -> np.ndarray:
    return np.full(rows[1] - rows[0], model)


def prior_save(model: float) -> bytes:
    return formats.arrays_save({"p": np.array([model])})


def prior_load(payload: bytes) -> float:
    return float(formats.arrays_load(payload)["p"][0])


def test_a_constant_per_fold_scores_auc_one_half_by_fold_mean_not_pooled(ledger):
    rate = np.repeat([0.1, 0.3, 0.5, 0.7], 100)
    y = (np.random.default_rng(1).random(400) < rate).astype(float)
    rows = Dataset({"x": np.zeros(400), "y": y})
    dataset = record(ledger, rows, source="auc", params={}, targets=("y",))
    evaluation = Evaluation(
        dataset, splits.WalkForward(100, 100, 100, min_folds=3), auc_score
    )
    prior = Pipeline(
        prior_fit, prior_predict, prior_save, prior_load, "arrow-arrays", name="p"
    )
    assert not _run(ledger, evaluation, prior).failed
    row = ledger.sql("SELECT * FROM board")[0]
    assert row["n_folds"] == 3 and row["fold_mean"] == 0.5 and row["pooled"] != 0.5
    assert list(row).index("fold_mean") < list(row).index("pooled")


# Storage ==============================================================================


def test_concurrent_connects_rebuild_the_views_whole(tmp_path):
    failures = []

    def connect():
        try:
            Ledger(tmp_path).sql("SELECT COUNT(*) FROM head_to_head")
        except Exception as e:
            failures.append(e)

    workers = [threading.Thread(target=connect) for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert failures == []


def test_a_ledger_from_before_a_view_change_reads_back_under_the_new_views(
    ledger, evaluation
):
    _run(ledger, evaluation, synthetic.ridge(3))
    ledger._db.executescript(
        "DROP VIEW event_run; CREATE VIEW event_run AS SELECT "
        "json_extract(payload,'$.git.commit') AS \"commit\" FROM event "
        "WHERE type='run_started'; PRAGMA user_version=18;"
    )
    commit = ledger.events(Event.RUN)[0]["payload"]["git"]["commit"]
    reopened = Ledger(ledger.root)
    assert reopened.sql("SELECT code_commit FROM event_run") == [
        {"code_commit": commit}
    ]
    assert reopened.sql("SELECT COUNT(*) AS n FROM board")[0]["n"] > 0


def test_a_ledger_at_an_older_event_schema_is_refused(ledger):
    ledger._db.execute("PRAGMA user_version=17")
    with pytest.raises(Refused, match="ledger schema 17, this build is 18; the log"):
        Ledger(ledger.root)


def test_ulids_sort_and_do_not_collide():
    ids = [identity.ulid() for _ in range(1000)]
    assert (
        all(len(i) == 26 for i in ids) and len(set(ids)) == 1000 and ids == sorted(ids)
    )


def test_blobs_are_written_atomically_under_their_sha(ledger):
    sha = ledger.put_blob(b"hello")
    assert (ledger.blobs / sha).exists() and ledger.get_blob(sha) == b"hello"
    assert sha == identity.bytes_hash(b"hello")
    assert not list(ledger.blobs.glob(".tmp-*"))


def test_git_blob_sha_matches_git():
    assert (
        identity.git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    )


def test_a_zip_member_named_like_the_manifest_is_refused():
    with pytest.raises(ValueError, match="manifest"):
        formats.zip_save({formats.MANIFEST: (formats.Format.TEXT, b"{}")})


def test_arrays_round_trip_when_every_array_is_empty():
    out = formats.arrays_load(formats.arrays_save({"e": np.zeros((0, 3))}))
    assert out["e"].shape == (0, 3)


def test_a_seconds_datetime_column_is_stored_in_nanoseconds():
    column = np.datetime64("2025-01-01", "s") + np.arange(48).astype("timedelta64[s]")
    loaded = rows_load(rows_save(_dataset(z=column)))
    np.testing.assert_array_equal(loaded.columns["z"], column.astype("datetime64[ns]"))


# Panel ================================================================================


def test_a_panel_pivots_a_dataset_by_time_and_key_and_back():
    ts = np.array(["2025-01-01"] * 2 + ["2025-01-02"], dtype="datetime64[s]")
    dataset = Dataset(
        {"stock": np.array([1, 2, 1]), "px": np.array([10.0, 20.0, 11.0])}, ts
    )
    panel = Panel(dataset, "stock")
    pivot = panel.pivot("px")
    assert panel.shape == (2, 2) and np.isnan(pivot[1, 1])
    assert np.array_equal(pivot[:, 0], [10.0, 11.0])
    assert np.array_equal(panel.unpivot(pivot), dataset.columns["px"])
    assert panel.pivot("px", dtype=np.float32).dtype == np.float32
    demeaned = pivot - np.nanmean(pivot, axis=1, keepdims=True)
    assert np.allclose(panel.unpivot(demeaned), [-5.0, 5.0, 0.0])
    assert Panel(dataset.upto(2), "stock").shape == (1, 2)
    universe = Panel(dataset.upto(2), "stock", universe=[1, 2, 3])
    assert universe.shape == (1, 3) and universe.universe.tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="is not in the universe"):
        Panel(dataset, "stock", universe=[1])
    with pytest.raises(ValueError, match="timestamps"):
        Panel(Dataset({"stock": np.array([1])}), "stock")


def test_a_refused_predict_records_nothing_and_every_rerun_refuses(ledger, dataset):
    peek = dataclasses.replace(synthetic.ridge(1), predict=synthetic.peeking_predict)
    for cost in (0.001, 0.002, 0.003):
        report = _run(ledger, synthetic.evaluation(dataset, cost=cost), peek)
        assert "predict read past row" in report.failed["ridge_1m"]
    assert Event.FAILED in _types(ledger)
    assert not ledger.events(Event.PREDICTIONS) and not ledger.events(Event.SCORE)


def test_a_postprocess_is_probed_with_its_predictions_cut(ledger, evaluation):
    centred = dataclasses.replace(
        synthetic.ridge(1), postprocess=synthetic.centre_window, name="centred"
    )
    report = _run(ledger, evaluation, centred)
    assert "postprocess read past row" in report.failed["centred"]


def test_a_save_that_drops_state_is_refused_before_its_fit_is_recorded(
    ledger, evaluation
):
    lossy = dataclasses.replace(synthetic.ridge(1), save=synthetic.biasless_save)
    report = _run(ledger, evaluation, lossy)
    assert "loaded from its saved bytes" in report.failed["ridge_1m"]
    assert not ledger.events(Event.FIT)


def test_rows_sharing_a_timestamp_are_one_instant_to_the_probe(ledger):
    split = splits.WalkForward(200, 50, 50, min_folds=2)
    evaluation = synthetic.evaluation(synthetic.panel(ledger), split=split)
    xs = dataclasses.replace(
        synthetic.ridge(0), predict=synthetic.demean_at_timestamp, name="xs"
    )
    peek = dataclasses.replace(synthetic.ridge(0), predict=synthetic.peeking_predict)
    report = _run(ledger, evaluation, xs, peek)
    assert set(report.failed) == {"ridge_0m"} and report.scores_recorded == 1


def test_a_revealed_target_is_a_feature_no_earlier_than_its_lag(ledger):
    split = splits.WalkForward(200, 50, 50, embargo_rows=2, min_folds=2)
    two = datetime.timedelta(minutes=2)
    dataset = synthetic.panel(ledger, reveal={synthetic.TARGET: two})
    assert dataset != synthetic.panel(ledger)
    evaluation = synthetic.evaluation(dataset, split=split)
    base = synthetic.ridge(0)
    known = synthetic.featured(base, synthetic.label_two_minutes_back, "known")
    early = synthetic.featured(base, synthetic.label_one_minute_back, "early")
    report = _run(ledger, evaluation, known, early)
    assert set(report.failed) == {"early"} and "f0_lag" in report.failed["early"]
    unrevealed = synthetic.evaluation(synthetic.panel(ledger), split=split)
    assert synthetic.TARGET in _run(ledger, unrevealed, known).failed["known"]


def label_one_date_back_or_zero(dataset: Dataset) -> dict[str, np.ndarray]:
    """The previous date's label at the same slot, zero on the first date."""
    return {"f0_lag": np.r_[np.zeros(20), dataset.columns[synthetic.TARGET][:-20]]}


def label_one_date_back_at_slot_three(dataset: Dataset) -> dict[str, np.ndarray]:
    """The previous date's label at its fourth slot on every row of the date, zero on
    the first date: known only from that slot on.
    """
    y = dataset.columns[synthetic.TARGET]
    return {"f0_lag": np.r_[np.zeros(20), y[np.arange(20, len(y)) // 20 * 20 - 17]]}


def test_a_revealed_target_read_before_its_lag_at_a_date_open_is_refused(ledger):
    rows = synthetic.generate(
        start="2025-01-01", months=3, rows_per_day=20, seed=7, drift_at="2025-02-01"
    )
    assert rows.rows // 6 % 20 == 0
    one_day = {synthetic.TARGET: datetime.timedelta(days=1)}
    dataset = record(
        ledger, rows, source="s", params={}, targets=(synthetic.TARGET,), reveal=one_day
    )
    split = splits.WalkForward(900, 300, 300, embargo_rows=20)
    evaluation = synthetic.evaluation(dataset, split=split)
    base = synthetic.ridge(0)
    known = synthetic.featured(base, label_one_date_back_or_zero, "known")
    early = synthetic.featured(base, label_one_date_back_at_slot_three, "early")
    report = _run(ledger, evaluation, known, early)
    assert set(report.failed) == {"early"}
    assert "read a revealed target before its reveal lag" in report.failed["early"]


def test_the_features_probe_catches_a_day_lookahead(ledger, dataset):
    no_embargo = splits.CalendarWalkForward(first_cutoff="2025-05-01")
    evaluation = synthetic.evaluation(dataset, split=no_embargo)
    day = synthetic.featured(synthetic.ridge(1), synthetic.day_mean, "day_mean")
    report = _run(ledger, evaluation, day)
    error = report.failed["day_mean"]
    assert "features read past row" in error and ": f0_lag at row" in error
    assert "of the largest |f0_lag|" in error


def test_a_dry_run_computes_probes_and_explains_a_new_feature_set(
    ledger, dataset, evaluation
):
    lines: list[str] = []
    lag = synthetic.featured(synthetic.ridge(1))
    report = _run(ledger, evaluation, lag, dry=True, log=lines.append)
    assert (report.features_computed, report.features_reused) == (1, 0)
    assert report.run == "" and not report.failed
    would = [line for line in lines if line.startswith("would compute features")]
    assert len(would) == 1 and re.fullmatch(
        r"would compute features ridge_1m_lag tests\.synthetic:lagged_f0 1 columns "
        r"\d+\.\ds: no earlier features of this function; probed at rows "
        r"\[\d+(, \d+)?\] only",
        would[0],
    )
    started = "computing features ridge_1m_lag tests.synthetic:lagged_f0"
    assert lines.index(started) < lines.index(would[0])
    assert _count(ledger, "event_feature") == 0 and not ledger.events(Event.RUN)
    leaky = synthetic.featured(synthetic.ridge(1), synthetic.next_f0, "leaky")
    report = _run(ledger, evaluation, leaky, dry=True, log=lines.append)
    assert "features read past row" in report.failed["leaky"]
    assert not ledger.events(Event.FAILED) and _count(ledger, "event_feature") == 0
    report = _run(ledger, evaluation, lag, log=lines.append)
    assert (report.features_computed, report.features_reused) == (1, 0)
    assert _count(ledger, "event_feature") == 1
    lines.clear()
    report = _run(ledger, evaluation, lag, dry=True, log=lines.append)
    assert (report.features_computed, report.features_reused) == (0, 1)
    assert not any(
        line.startswith(("would compute f", "computing f")) for line in lines
    )


def test_a_fit_and_a_feature_set_log_when_they_start(ledger, evaluation):
    lines: list[str] = []
    _run(ledger, evaluation, synthetic.featured(synthetic.ridge(1)), log=lines.append)
    assert lines[0] == "computing features ridge_1m_lag tests.synthetic:lagged_f0"
    assert lines[1].startswith("features ridge_1m_lag 1 columns ")
    starts = [
        i for i, line in enumerate(lines) if line.startswith("fitting ridge_1m_lag ")
    ]
    ends = [i for i, line in enumerate(lines) if line.startswith("fit ridge_1m_lag ")]
    assert starts and len(starts) == len(ends)
    assert all(s < e for s, e in zip(starts, ends, strict=True))


def test_the_features_reason_names_the_moved_module(ledger, tmp_path):
    code = tmp_path / "functions_feat.py"
    code.write_text((REPO / "tests" / "synthetic.py").read_text())
    module = cli._load(str(code))
    evaluation = module.evaluation(module.dataset(ledger))
    lag = module.featured(module.ridge(3))
    runs.run(ledger, [lag], evaluation, code_root=tmp_path)
    code.write_text(code.read_text().replace("[[np.nan], dataset", "[[0.0], dataset"))
    lines: list[str] = []
    report = runs.run(
        ledger, [lag], evaluation, code_root=tmp_path, dry=True, log=lines.append
    )
    assert report.features_computed == 1 and not report.failed
    would = [line for line in lines if line.startswith("would compute features")]
    assert len(would) == 1 and re.search(
        r": code changed: functions_feat\.py; probed at rows \[\d+(, \d+)?\] only$",
        would[0],
    )


def test_lab_run_counts_feature_sets_in_its_summary(ledger, dataset, scratch, capsys):
    module = scratch / "featured.py"
    module.write_text(
        "from tests import synthetic\n"
        "pipelines = [synthetic.featured(synthetic.ridge(1))]\n"
        "def evaluations(d):\n    return [synthetic.evaluation(d)]\n"
    )
    args = ["--root", str(ledger.root), "run", str(module)]
    assert cli.main([*args, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert re.search(
        r"^dry run: would compute features 1, fits \d+, predictions \d+, scores 1; "
        r"reused features 0, fits 0, predictions 0, scores 0$",
        out,
        re.M,
    )
    assert "probed on its first span only" in out
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert re.search(
        r"^run \w+: features 1, fits \d+, predictions \d+, scores 1$", out, re.M
    )
    assert cli.main([*args, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert re.search(
        r"^dry run: would compute features 0, fits 0, predictions 0, scores 0; "
        r"reused features 1, fits \d+, predictions \d+, scores 1$",
        out,
        re.M,
    )
    assert cli.main(args) == 0
    assert re.search(
        r"^up to date: 1 scores; 1 feature sets, \d+ fits and \d+ predictions reused, "
        r"nothing written$",
        capsys.readouterr().out,
        re.M,
    )


def test_a_run_reuses_the_feature_set_its_dry_run_computed(ledger, dataset, evaluation):
    lag = synthetic.featured(synthetic.ridge(1))
    n = load(ledger, dataset).rows
    synthetic.FEATURE_CALLS.clear()
    lines: list[str] = []
    _run(ledger, evaluation, lag, dry=True, log=lines.append)
    assert synthetic.FEATURE_CALLS.count(n) == 1
    planned = ledger.root / "planned"
    assert sorted(p.suffix for p in planned.iterdir()) == [".json", ".parquet"]
    features._PLANNED_FEATURES.clear()
    lines.clear()
    _run(ledger, evaluation, lag, dry=True, log=lines.append)
    assert synthetic.FEATURE_CALLS.count(n) == 1
    assert any(
        line.endswith("computed and probed by an earlier dry run") for line in lines
    )
    lines.clear()
    report = _run(ledger, evaluation, lag, log=lines.append)
    assert report.features_computed == 1 and synthetic.FEATURE_CALLS.count(n) == 1
    assert any(line.endswith(": from the dry run, probing") for line in lines)
    assert _count(ledger, "event_feature") == 1 and not list(planned.iterdir())
    assert report.scores_recorded == 1 and not report.failed


def test_a_run_records_the_gpus_nvidia_smi_reports(ledger, evaluation, monkeypatch):
    answers = {
        "--query-gpu=name,driver_version,memory.total": (
            "NVIDIA A100-SXM4-80GB, 550.54.15, 81920\n"
        ),
        None: "| NVIDIA-SMI 550.54.15  Driver Version: 550.54.15  CUDA Version: 12.4 |",
    }
    monkeypatch.setattr(
        provenance,
        "_command",
        lambda *args: answers[args[1] if len(args) > 1 else None],
    )
    _run(ledger, evaluation, synthetic.ridge(1))
    (row,) = ledger.sql("SELECT gpu, cuda FROM event_run")
    assert json.loads(row["gpu"]) == [
        {"name": "NVIDIA A100-SXM4-80GB", "driver": "550.54.15", "memory_mb": 81920}
    ]
    assert row["cuda"] == "12.4"
    monkeypatch.setattr(provenance, "_command", lambda *args: None)
    assert "gpu" not in provenance.host()
    answers["--query-gpu=name,driver_version,memory.total"] = (
        "NVIDIA A100, PCIe, 550.54.15, 81920\n"
        "NVIDIA A100 MIG 1g.10gb, 550.54.15, [N/A],\n\n"
    )
    monkeypatch.setattr(
        provenance,
        "_command",
        lambda *args: answers[args[1] if len(args) > 1 else None],
    )
    assert provenance.host()["gpu"] == [
        {"name": "NVIDIA A100, PCIe", "driver": "550.54.15", "memory_mb": 81920},
        {"name": "NVIDIA A100 MIG 1g.10gb", "driver": "550.54.15", "memory_mb": None},
    ]
    monkeypatch.setattr(provenance, "_gpus", lambda: 1 / 0)
    assert "gpu_error" in provenance.host()


def test_paired_sets_pairs_the_fold_means_of_two_sets(ledger, evaluation):
    one, three, six = synthetic.ridge(1), synthetic.ridge(3), synthetic.ridge(6)
    _run(ledger, evaluation, one, three, six)
    result = ml_lab.paired_sets(
        ledger, evaluation.id, "pnl", [one.id, three.id], [six.id]
    )
    values = {}
    for pipeline in (one, three, six):
        rows = ledger.sql(
            "SELECT s.value FROM score_fold s JOIN score_latest l ON l.score = s.score"
            " WHERE l.pipeline = ? AND s.metric = 'pnl' ORDER BY s.fold",
            (pipeline.id,),
        )
        values[pipeline.id] = np.array([r["value"] for r in rows])
    d = (values[one.id] + values[three.id]) / 2 - values[six.id]
    assert result.n_folds == len(d) and np.allclose(result.fold_deltas, d)
    assert np.isclose(result.delta_mean, d.mean())
    assert result.t is not None
    assert np.isclose(result.t, d.mean() * np.sqrt(len(d)) / d.std(ddof=1))
    assert result.wins == int((d > 0).sum())
    (row,) = ledger.sql(
        "SELECT delta_mean, t FROM head_to_head WHERE pipeline = ? AND reference = ? "
        "AND metric = 'pnl'",
        (one.id, six.id),
    )
    single = ml_lab.paired_sets(ledger, evaluation.id, "pnl", [one.id], [six.id])
    assert np.isclose(single.delta_mean, row["delta_mean"])
    assert single.t is not None and np.isclose(single.t, row["t"])
    with pytest.raises(Refused, match="no latest score"):
        ml_lab.paired_sets(ledger, evaluation.id, "pnl", [one.id], ["nope"])
    with pytest.raises(Refused, match="at least one pipeline id in each set"):
        ml_lab.paired_sets(ledger, evaluation.id, "pnl", [one.id], [])
    nodir = dataclasses.replace(
        evaluation,
        scorer=dataclasses.replace(synthetic.sign_scorer, directions={}),
        name="nodir",
    )
    _run(ledger, nodir, one, six)
    assert ml_lab.paired_sets(ledger, nodir.id, "pnl", [one.id], [six.id]).wins is None


def test_current_marks_the_id_the_newest_run_declared_under_a_name(ledger, evaluation):
    old = synthetic.ridge(1)
    _run(ledger, evaluation, old, synthetic.ridge(6))
    new = dataclasses.replace(old, params=synthetic.RidgeConfig(1, 2.0))
    assert new.name == old.name and new.id != old.id
    _run(ledger, evaluation, new, synthetic.ridge(6))
    rows = ledger.sql(
        "SELECT pipeline, current FROM board WHERE name = 'ridge_1m' "
        "AND metric = 'pnl' ORDER BY seq"
    )
    assert [(r["pipeline"], r["current"]) for r in rows] == [(old.id, 0), (new.id, 1)]
    assert (
        _count(
            ledger,
            "board",
        )
        == 6
        and _count(ledger, "board WHERE current = 1") == 4
    )
    pairs = ledger.sql(
        "SELECT pipeline, current, reference_current FROM head_to_head "
        "WHERE reference_name = 'ridge_6m' AND metric = 'pnl'"
    )
    assert {(r["pipeline"], r["current"], r["reference_current"]) for r in pairs} == {
        (old.id, 0, 1),
        (new.id, 1, 1),
    }
    (row,) = ledger.sql(
        "SELECT pipeline FROM pipeline_current WHERE evaluation = ? AND name = ?",
        (evaluation.id, "ridge_1m"),
    )
    assert row["pipeline"] == new.id
    _run(ledger, evaluation, old, new, synthetic.ridge(3))
    rows = ledger.sql(
        "SELECT pipeline, current FROM board WHERE name = 'ridge_1m' "
        "AND metric = 'pnl' ORDER BY seq"
    )
    assert [(r["pipeline"], r["current"]) for r in rows] == [(old.id, 1), (new.id, 1)]
    other = dataclasses.replace(
        evaluation, scorer_params=synthetic.SimConfig(0.01), name="other"
    )
    _run(ledger, other, dataclasses.replace(new, name="alias"))
    rows = ledger.sql(
        "SELECT evaluation_name, name, current FROM board WHERE pipeline = ? "
        "AND metric = 'pnl' ORDER BY seq",
        (new.id,),
    )
    assert [(r["evaluation_name"], r["current"]) for r in rows] == [
        ("", 1),
        ("other", 1),
    ]
    _run(
        ledger,
        evaluation,
        dataclasses.replace(new, name="renamed"),
        synthetic.ridge(12),
    )
    assert (
        _count(
            ledger,
            "score_latest WHERE pipeline = ? AND evaluation = ?",
            new.id,
            evaluation.id,
        )
        == 1
    )
    (row,) = ledger.sql(
        "SELECT name, current FROM board WHERE pipeline = ? AND evaluation = ? "
        "AND metric = 'pnl'",
        (new.id, evaluation.id),
    )
    assert row["name"] == "renamed" and row["current"] == 1
    (pair,) = ledger.sql(
        "SELECT n_folds FROM head_to_head WHERE pipeline = ? AND reference_name = "
        "'ridge_6m' AND evaluation = ? AND metric = 'pnl'",
        (new.id, evaluation.id),
    )
    folds = len(evaluation.split.folds(load(ledger, evaluation.dataset_id)))
    assert pair["n_folds"] == folds


def test_current_drops_an_evaluation_re_declared_under_its_name(ledger, evaluation):
    house = dataclasses.replace(evaluation, name="house")
    one = synthetic.ridge(1)
    _run(ledger, house, one)
    cheaper = dataclasses.replace(house, scorer_params=synthetic.SimConfig(0.01))
    assert cheaper.name == house.name and cheaper.id != house.id
    _run(ledger, cheaper, one)
    query = (
        "SELECT evaluation, current FROM board WHERE pipeline = ? AND metric = 'pnl' "
        "ORDER BY seq"
    )
    rows = ledger.sql(query, (one.id,))
    assert [(r["evaluation"], r["current"]) for r in rows] == [
        (house.id, 0),
        (cheaper.id, 1),
    ]
    (row,) = ledger.sql(
        "SELECT evaluation FROM evaluation_current WHERE name = 'house'"
    )
    assert row["evaluation"] == cheaper.id
    _run(ledger, house, one, synthetic.ridge(3))
    rows = ledger.sql(query, (one.id,))
    assert [(r["evaluation"], r["current"]) for r in rows] == [
        (house.id, 1),
        (cheaper.id, 0),
    ]
    _run(ledger, evaluation, one)
    rows = ledger.sql(query, (one.id,))
    assert (evaluation.id, 1) in [(r["evaluation"], r["current"]) for r in rows]
    assert _count(ledger, "evaluation_current") == 1
    elsewhere = dataclasses.replace(house, dataset_id=synthetic.dataset(ledger, seed=8))
    _run(ledger, elsewhere, one)
    rows = ledger.sql(query, (one.id,))
    current = {r["evaluation"] for r in rows if r["current"]}
    assert {house.id, elsewhere.id} <= current and cheaper.id not in current
    assert _count(ledger, "evaluation_current") == 2


def test_predictions_reads_the_latest_scored_test_predictions_in_fold_order(
    ledger, evaluation
):
    one = synthetic.ridge(1)
    mean = ml_lab.mean_blend(one, synthetic.ridge(3), name="mean")
    _run(ledger, evaluation, one, mean)
    folds = evaluation.split.folds(load(ledger, evaluation.dataset_id))
    for pipeline in (one, mean):
        read = ml_lab.predictions(ledger, evaluation.id, pipeline.id)
        assert read.ranges == tuple((lo, hi) for lo, hi in (f.test for f in folds))
        assert len(read.values) == sum(hi - lo for lo, hi in read.ranges)
        stored = [load_predictions(ledger, i) for i in read.ids]
        assert np.array_equal(read.values, np.concatenate(stored))
        assert [
            ledger.event(Event.PREDICTIONS, i)["payload"]["fold"] for i in read.ids
        ] == list(range(len(folds)))
        (row,) = ledger.sql(
            "SELECT score FROM score_latest WHERE evaluation = ? AND pipeline = ?",
            (evaluation.id, pipeline.id),
        )
        assert read.score == row["score"]
    with pytest.raises(Refused, match="no score of pipeline"):
        ml_lab.predictions(ledger, evaluation.id, synthetic.ridge(12).id)


def test_the_read_contract_names_its_versions_and_carries_the_concept_columns(
    ledger, dataset, evaluation
):
    (meta,) = ledger.sql("SELECT * FROM ml_lab")
    assert meta == {
        "schema": SCHEMA_VERSION,
        "views": VIEWS_VERSION,
        "version": ml_lab.__version__,
    }
    one = synthetic.ridge(1)
    _run(ledger, evaluation, one)
    (recorded,) = ledger.sql("SELECT targets, params, test_from FROM event_dataset")
    assert synthetic.TARGET in json.loads(recorded["targets"])
    assert json.loads(recorded["params"]) == {"seed": 7} or recorded["params"]
    assert recorded["test_from"] is None
    (declared,) = ledger.sql("SELECT split, test FROM event_evaluation")
    assert json.loads(declared["split"])["__type__"].endswith("CalendarWalkForward")
    assert declared["test"] == 0
    (latest,) = ledger.sql("SELECT at, score FROM score_latest")
    assert latest["at"] > 0
    ml_lab.note(ledger, "baseline", about=[one.id, latest["score"]], tag="tag")
    rows = ledger.sql("SELECT note, tag, text, about FROM note_about ORDER BY about")
    assert {r["about"] for r in rows} == {one.id, latest["score"]}
    assert {(r["tag"], r["text"]) for r in rows} == {("tag", "baseline")}
    (fit,) = ledger.sql(
        "SELECT fit FROM score_fit WHERE score = ? LIMIT 1", (latest["score"],)
    )
    (feature,) = ledger.sql("SELECT id FROM event_prediction LIMIT 1")
    ml_lab.note(ledger, "a fit and a prediction", about=[fit["fit"], feature["id"]])
    with pytest.raises(Refused, match="ids the log holds"):
        ml_lab.note(ledger, "nothing", about=["zzz"])


def test_a_fit_records_its_facts_beside_the_model(ledger, evaluation):
    plain = synthetic.ridge(1)
    facts = dataclasses.replace(plain, fit=synthetic.facts_fit, name="facts")
    _run(ledger, evaluation, plain, facts)
    rows = ledger.sql(
        "SELECT train, facts, model FROM event_fit WHERE pipeline = ? ORDER BY seq",
        (facts.id,),
    )
    for row in rows:
        recorded = json.loads(row["facts"])
        train = json.loads(row["train"])
        assert recorded["rows"] == sum(hi - lo for lo, hi in train)
        assert recorded["chosen"] == "ridge" and isinstance(recorded["bias"], float)
        assert len(recorded["weights"]) == 3 and recorded["n"] == recorded["rows"]
        assert (
            synthetic.ridge_load(ledger.get_blob(row["model"])).bias == recorded["bias"]
        )
    assert all(
        r["facts"] is None
        for r in ledger.sql(
            "SELECT facts FROM event_fit WHERE pipeline = ?", (plain.id,)
        )
    )
    assert _latest(ledger, evaluation).keys() == {"ridge_1m", "facts"}
    bad = dataclasses.replace(plain, fit=synthetic.bad_facts_fit, name="bad_facts")
    report = _run(ledger, evaluation, bad)
    assert "facts are not JSON values" in report.failed["bad_facts"]


def test_a_predict_config_enters_the_prediction_id_and_shares_the_fit(
    ledger, evaluation
):
    base = synthetic.ridge(1)
    plus = dataclasses.replace(
        base,
        predict=synthetic.sign_predict,
        predict_config=synthetic.SignConfig("f0", 1.0),
        name="sign_f0",
    )
    minus = dataclasses.replace(
        plus, predict_config=synthetic.SignConfig("f0", -1.0), name="sign_f0_neg"
    )
    assert len({base.id, plus.id, minus.id}) == 3
    first = _run(ledger, evaluation, base, plus)
    second = _run(ledger, evaluation, minus)
    folds = len(evaluation.split.folds(load(ledger, evaluation.dataset_id)))
    assert first.fits_computed == folds and second.fits_computed == 0
    assert second.fits_reused == folds and second.predictions_computed == folds
    rows = ledger.sql(
        "SELECT id, fit, predict_config FROM event_prediction "
        "WHERE predict_config IS NOT NULL ORDER BY seq"
    )
    assert len(rows) == 2 * folds
    configs = {json.loads(r["predict_config"]).get("sign", 1.0) for r in rows}
    assert configs == {1.0, -1.0}
    up, down = (load_predictions(ledger, r["id"]) for r in (rows[0], rows[folds]))
    assert rows[0]["fit"] == rows[folds]["fit"] and np.array_equal(up, -down)
    assert set(np.unique(up)) <= {-1.0, 0.0, 1.0}


def test_a_train_view_copies_only_the_columns_a_fit_reads(monkeypatch):
    wide = _dataset(40, **{f"w{i}": np.arange(40, dtype=float) for i in range(50)})
    copies: list[int] = []
    blanking = importlib.import_module("ml_lab.dataset")
    real = blanking._blank

    def counted(values, keep):
        copies.append(len(values))
        return real(values, keep)

    monkeypatch.setattr(blanking, "_blank", counted)
    view = wide.train_view(((0, 10), (20, 30)))
    assert view.rows == 40 and len(view.columns) == len(wide.columns)
    assert list(view.columns) == list(wide.columns) and "w7" in view.columns
    assert not copies
    w7 = view.column("w7")
    assert np.isnan(w7[10:20]).all() and np.isnan(w7[30:]).all()
    assert (w7[:10] == np.arange(10)).all() and copies == [40]
    assert np.array_equal(view.columns["w7"], w7, equal_nan=True) and copies == [40]
    assert view.matrix(["w7", "w8"], (0, 5)).shape == (5, 2) and copies == [40, 40]
    short = view.upto(25)
    assert short.rows == 25 and len(copies) == 2
    assert np.isnan(short.column("w9")[10:20]).all() and copies[-1] == 25
    assert short.column("w7").shape == (25,) and len(copies) == 3
    shorter = short.upto(5)
    assert (shorter.column("w1") == np.arange(5)).all() and copies[-1] == 5
    with pytest.raises(TypeError):
        del view.columns["w1"]
    view.columns["z"] = np.ones(40)
    assert "z" in view.columns and len(view.columns) == len(wide.columns) + 1
    assert list(view.columns)[-1] == "z" and view.matrix(["w1", "z"], (0, 3)).shape == (
        3,
        2,
    )
    assert "z" in view.upto(10).columns and view.upto(10).column("z").shape == (10,)


def test_inner_split_cuts_a_validation_tail_purged_as_the_evaluation_would(
    ledger, dataset, evaluation
):
    data = load(ledger, dataset)
    assert data.reveal == {synthetic.TARGET: None}
    data.reveal = {}
    train = ((0, 2000),)
    view = ml_lab.FitView(data.train_view(train), train)
    assert view.rows == data.rows and view.column("f0", (0, 3)).shape == (3,)
    assert np.isnan(view.columns["f0"][2000:]).all() and view.reveal == {}
    with pytest.raises(Refused, match="pass fit's dataset argument"):
        splits.inner_split(data, train, 0.1)  # type: ignore[arg-type]
    inner, valid = splits.inner_split(view, train, 0.1)
    assert valid == (1800, 2000) and inner == ((0, 1800),)
    assert splits.inner_split(view, train, 250)[1] == (1750, 2000)
    assert splits.inner_split(view, train, 0.1, embargo_timestamps=2)[0] == ((0, 1798),)
    view.data.reveal = {synthetic.TARGET: 1}
    assert splits.inner_split(view, train, 0.1)[0] == ((0, 1800),)
    view.data.reveal = {synthetic.TARGET: 2}
    assert splits.inner_split(view, train, 0.1)[0] == ((0, 1780),)
    view.data.reveal = {synthetic.TARGET: np.timedelta64(1, "D")}
    assert splits.inner_split(view, train, 0.1)[0] == ((0, 1781),)
    view.data.reveal = {synthetic.TARGET: None}
    assert splits.inner_split(view, train, 0.1)[0] == ((0, 1800),)
    view.data.reveal = {}
    short = ((0, 1500), (1700, 1800))
    assert splits.inner_split(view, short, 0.1) == (((0, 1500),), (1700, 1800))
    with pytest.raises(Refused, match="leaves no inner train or no validation"):
        splits.inner_split(view, ((1700, 1800),), 100)
    stamped = dataclasses.replace(view, embargo_timestamps=2)
    assert splits.inner_split(stamped, train, 0.1)[0] == ((0, 1798),)
    assert splits.inner_split(stamped, train, 0.1, embargo_timestamps=0)[0] == (
        (0, 1800),
    )
    rowed = dataclasses.replace(view, embargo_rows=5)
    assert splits.inner_split(rowed, train, 0.1)[0] == ((0, 1795),)
    assert splits.inner_split(rowed, train, 0.1, embargo_timestamps=1)[0] == (
        (0, 1794),
    )
    two = ((0, 500), (1000, 2000))
    assert splits.inner_split(view, two, 0.5) == (
        ((0, 500), (1000, 1250)),
        (1250, 2000),
    )
    assert splits.inner_split(view, two, 1000) == (((0, 500),), (1000, 2000))
    with pytest.raises(Refused, match="a count of rows, or a fraction"):
        splits.inner_split(view, train, 1.5)
    chooser = dataclasses.replace(
        synthetic.ridge(1), fit=synthetic.inner_fit, name="inner"
    )
    report = _run(ledger, evaluation, chooser)
    assert report.scores_recorded == 1 and not report.failed
    for row in ledger.sql("SELECT train, facts FROM event_fit"):
        facts, train = json.loads(row["facts"]), json.loads(row["train"])
        assert facts["alpha"] in (0.1, 1.0, 10.0)
        assert facts["validation"][1] == train[-1][1]
        assert facts["inner"][-1][1] == facts["validation"][0] - 1


def test_a_stateless_blend_records_no_fit_and_averages_its_members(
    ledger, dataset, evaluation
):
    one, three = synthetic.ridge(1), synthetic.ridge(3)
    mean = ml_lab.mean_blend(one, three, name="mean")
    folds = len(evaluation.split.folds(load(ledger, evaluation.dataset_id)))
    dry = _run(ledger, evaluation, mean, dry=True)
    assert dry.fits_computed == 2 * folds and dry.predictions_computed == 3 * folds
    report = _run(ledger, evaluation, mean)
    assert not report.failed and report.fits_computed == 2 * folds
    assert _count(ledger, "event_fit") == 2 * folds
    assert _count(ledger, "event_prediction") == 3 * folds
    scores = _latest(ledger, evaluation)
    assert set(scores) == {"mean"}
    blend = ledger.sql(
        "SELECT id, fit FROM event_prediction WHERE fit NOT IN "
        "(SELECT id FROM event_fit) ORDER BY seq"
    )
    assert len(blend) == folds
    members = {
        r["fit"]: r["id"]
        for r in ledger.sql("SELECT id, fit FROM event_prediction WHERE fold = 0")
    }
    first = [load_predictions(ledger, p) for p in members.values()]
    assert len(first) == 3
    averaged = load_predictions(ledger, blend[0]["id"])
    others = [p for p in first if not np.array_equal(p, averaged)]
    assert np.allclose(np.mean(np.stack(others, axis=0), axis=0), averaged)
    costed = ledger.sql(
        "SELECT COUNT(DISTINCT fit) AS n FROM score_fit WHERE score = ?",
        (scores["mean"],),
    )
    assert costed[0]["n"] == 2 * folds
    assert _run(ledger, evaluation, mean).fits_reused == 2 * folds
    with pytest.raises(Refused, match="needs members"):
        _run(
            ledger,
            evaluation,
            dataclasses.replace(one, fit=None, save=None, load=None, format=None),
        )
    with pytest.raises(Refused, match="no save, load or format"):
        _run(ledger, evaluation, dataclasses.replace(mean, format="zip"))
    with pytest.raises(Refused, match="needs save and load"):
        _run(ledger, evaluation, dataclasses.replace(one, save=None))
    with pytest.raises(Refused, match="at least two members"):
        ml_lab.mean_blend(one)
    with pytest.raises(Refused, match="no fit to read params"):
        _run(
            ledger,
            evaluation,
            dataclasses.replace(mean, params=synthetic.BlendConfig()),
        )
    featured = dataclasses.replace(
        mean,
        predict=synthetic.lagged_mean_predict,
        features=synthetic.lagged_f0,
        name="lag",
    )
    other = dataclasses.replace(
        featured, features=synthetic.lagged_f1_as_f0, name="lag_f1"
    )
    first = _run(ledger, evaluation, featured)
    second = _run(ledger, evaluation, other)
    assert first.predictions_computed == folds and second.predictions_computed == folds
    assert second.predictions_reused == 2 * folds
    assert (
        declarations.project_root([mean, one])
        == declarations.project_root([one])
        == REPO
    )


def test_a_note_records_text_about_ids_the_log_holds(
    ledger, dataset, evaluation, capsys
):
    one = synthetic.ridge(1)
    _run(ledger, evaluation, one)
    score = _latest(ledger, evaluation)["ridge_1m"]
    root = ["--root", str(ledger.root)]
    args = ["note", "ridge_1m is the reference", "--tag", "decision", "--about"]
    assert cli.main([*root, *args, one.id, score, dataset]) == 0
    note_id = capsys.readouterr().out.strip()
    (row,) = ledger.sql("SELECT id, actor, tag, text, about FROM event_note")
    assert row["id"] == note_id and row["actor"] == "tester"
    assert row["tag"] == "decision" and row["text"] == "ridge_1m is the reference"
    assert json.loads(row["about"]) == [one.id, score, dataset]
    assert cli.main([*root, "note", "try a seed set", "--tag", "idea"]) == 0
    assert _count(ledger, "event_note WHERE tag = 'idea'") == 1
    assert cli.main([*root, *args, "nope"]) == 1
    assert "ids ['nope'] are not in" in capsys.readouterr().err
    fit = ledger.sql("SELECT id FROM event_fit LIMIT 1")[0]["id"]
    assert cli.main([*root, *args, "decision"]) == 1
    assert cli.main([*root, *args, fit, note_id]) == 0
    assert cli.main([*root, *args, evaluation.id]) == 0
    with pytest.raises(Refused, match="needs text"):
        ml_lab.note(ledger, "  ")
    with pytest.raises(Refused, match="lowercase"):
        ml_lab.note(ledger, "x", tag="Decision")
    assert cli.main(["--root", str(ledger.root / "nope"), "note", "x"]) == 1
    assert "no ledger at" in capsys.readouterr().err


def test_a_prepare_step_is_built_once_per_train_range_and_shared(
    ledger, dataset, evaluation
):
    plain = dataclasses.replace(synthetic.ridge(0), name="plain")
    a = dataclasses.replace(
        plain,
        prepare=synthetic.centred_prepare,
        fit=synthetic.prepared_fit,
        name="prep_a",
    )
    b = dataclasses.replace(a, params=synthetic.RidgeConfig(0, 10.0), name="prep_b")
    assert len({plain.id, a.id, b.id}) == 3
    folds = len(evaluation.split.folds(load(ledger, dataset)))
    synthetic.PREPARE_CALLS.clear()
    assert not _run(ledger, evaluation, a, b, dry=True).failed
    assert not synthetic.PREPARE_CALLS
    report = _run(ledger, evaluation, plain, a, b)
    assert not report.failed and report.fits_computed == 3 * folds
    assert len(synthetic.PREPARE_CALLS) == folds
    fits = {
        r["pipeline"]: r["id"]
        for r in ledger.sql(
            "SELECT pipeline, id FROM event_fit WHERE label = ?", ("2025-05-01",)
        )
    }
    assert len({fits[plain.id], fits[a.id], fits[b.id]}) == 3
    preds = {
        r["pipeline"]: load_predictions(ledger, r["id"])
        for r in ledger.sql(
            "SELECT f.pipeline, p.id FROM event_prediction p JOIN event_fit f "
            "ON f.id = p.fit WHERE p.fold = 0"
        )
    }
    assert np.allclose(preds[plain.id], preds[a.id])
    assert not np.allclose(preds[plain.id], preds[b.id])
    again = _run(ledger, evaluation, a, b)
    assert again.fits_reused == 2 * folds and len(synthetic.PREPARE_CALLS) == folds
    with pytest.raises(Refused, match="module-level function"):
        _run(ledger, evaluation, dataclasses.replace(a, prepare=lambda d, t: None))
    mut = dataclasses.replace(a, fit=synthetic.mutating_fit, name="mut")
    c = dataclasses.replace(a, params=synthetic.RidgeConfig(0, 0.5), name="prep_c")
    report = _run(ledger, evaluation, mut, c)
    assert "read-only" in report.failed["mut"] and report.scores_recorded == 1
    dc = dataclasses.replace(
        a,
        prepare=synthetic.dataclass_prepare,
        fit=synthetic.dataclass_mutating_fit,
        name="dc",
    )
    assert "read-only" in _run(ledger, evaluation, dc).failed["dc"]
    held = guards.frozen({"m": synthetic, "t": synthetic.Prepared, "a": np.ones(2)})
    assert synthetic.FEATURE_CALLS is not None and not held["a"].flags.writeable
    deep: list = []
    node = deep
    for _ in range(200):
        node.append([])
        node = node[0]
    assert guards.frozen(deep) is deep
    with pytest.raises(Refused, match="timedelta64"):
        identity.content_hash({"lag": np.timedelta64(1, "D")})
    (row,) = ledger.sql(
        "SELECT model FROM event_fit WHERE pipeline = ? AND label = ?",
        (c.id, "2025-05-01"),
    )
    assert synthetic.ridge_load(ledger.get_blob(row["model"])).weights.any()


def test_a_planned_feature_file_that_cannot_be_read_is_recomputed(
    ledger, dataset, evaluation
):
    lag = synthetic.featured(synthetic.ridge(1))
    _run(ledger, evaluation, lag, dry=True)
    planned = ledger.root / "planned"
    for stale in planned.iterdir():
        stale.write_bytes(b"not a file the run can read")
    features._PLANNED_FEATURES.clear()
    synthetic.FEATURE_CALLS.clear()
    report = _run(ledger, evaluation, lag)
    assert not report.failed and report.features_computed == 1
    assert synthetic.FEATURE_CALLS.count(load(ledger, dataset).rows) == 1
    assert _count(ledger, "event_feature") == 1 and not list(planned.iterdir())


def test_the_older_analysis_path_warns_and_names_the_stage():
    none: Any = None
    calls = {
        "factorial": lambda: ml_lab.factorial(none),
        "paired": lambda: ml_lab.paired(none, "a", "b", "x"),
        "paired_metric": lambda: ml_lab.paired_metric(none, "a", "b", none, "x"),
        "paired_sets": lambda: ml_lab.paired_sets(none, "e", "m", [], []),
        "leave_one_out": lambda: ml_lab.leave_one_out(none, "e", "m", "p", {}, 0.0),
        "effects": lambda: ml_lab.effects(none, "e", "m", {}),
    }
    for name, call in calls.items():
        with pytest.warns(DeprecationWarning, match=f"{name} is the older") as caught:
            with pytest.raises((Refused, AttributeError, TypeError)):
                call()
        assert "goes in 0.5.0" in str(caught[0].message)
        assert "tage" in str(caught[0].message)
        assert caught[0].filename == __file__
