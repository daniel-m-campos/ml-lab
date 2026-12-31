# ml-lab

A local-first record of experimentation on frozen datasets with a fixed row order: time series when there is a clock, any tabular data once shuffled into one. Declare pipelines and evaluations in Python; `lab run` computes only what the log lacks, refuses the common leaks before recording anything, and writes every result as an event naming the code, data and environment behind it. Read with SQL.

- **Memo.** A fit, prediction or score is reused when the log holds one for the same data, declaration, code and environment. A rerun of an unchanged tree writes nothing.
- **Identity from content.** A dataset id is its rows, a pipeline id its declaration. Edit code and the affected fits rerun; edit a comment and nothing does. A fit's code key covers its functions' modules and every module they import, so an edit anywhere in those files refits: keep pipeline families and shared constants in their own modules. Names are labels.
- **Guards that refuse.** A function sees rows only up to where it may look; unknown labels are NaN; a fold that trains on labels revealed after its test range starts is refused; every prediction is recomputed on a shorter prefix and must agree.
- **Provenance.** A score names its run, predictions and fits; a run records the commit, dirty diff, host (GPUs, driver and CUDA version when `nvidia-smi` answers) and the tool's commit.

Six concepts: a **dataset** (rows in a fixed order, named targets), a **pipeline** (the functions that fit and predict, with their params), an **evaluation** (one dataset, one split, one scorer), a **score** (one pipeline under one evaluation, from exactly these predictions), a **run** (the provenance of one process) and a **note** (text about ids). Feature sets, fits and predictions are artifacts under a score. The first four are content-addressed, so the same work is never done twice. In OpenML's words: data, flow, task, and run is a score; the ledger file is the study. [docs/spec.md](docs/spec.md) has the table.

## Install

```
git clone git@github.com:daniel-m-campos/ml-lab.git
uv pip install -e ml-lab                 # Python 3.12, numpy, polars
```

Development: `uv pip install -e ".[dev]"` and `pytest`.

A study's code is hashed from the git repository `lab` runs in; a module reached from outside it must belong to an installed distribution, or the run is refused as code the memo cannot see. A study on `PYTHONPATH` alone is refused: install it editable (`uv pip install -e <study>`) or keep it in the repository. Prefer a path-based editable install, which static analysis resolves: hatchling and most build backends write one by default, and setuptools does with `--config-settings editable_mode=compat`; its default import-hook mode hides the package from pyright, which then needs the source directory in `extraPaths`. An editable install's lock entry hashes the modules a fit reaches, so an edit to it refits; ml-lab itself is the exception, in the lock by version alone however it is installed, with its commit under `run_started.editable`, so a pull of the tool refits nothing.

## The smallest project

`examples/minimal/project.py`, one file: synthetic rows, one ridge pipeline in two variants, one evaluation.

```
export ML_LAB_ROOT=$PWD/.ml-lab-minimal ML_LAB_ACTOR=$USER
lab ingest examples/minimal/project.py                  # prints the dataset id
lab run examples/minimal/project.py                     # fits 6, predictions 6, scores 2; a rerun writes nothing
sqlite3 -box $ML_LAB_ROOT/ml_lab.sqlite "SELECT name, metric, rank, round(fold_mean, 4) AS fold_mean, n_folds FROM board WHERE source = 'toy'"
```

```
┌──────────────┬────────┬──────┬───────────┬─────────┐
│     name     │ metric │ rank │ fold_mean │ n_folds │
├──────────────┼────────┼──────┼───────────┼─────────┤
│ ridge        │ mse    │ 1    │ 0.9933    │ 3       │
│ ridge_shrunk │ mse    │ 2    │ 0.9941    │ 3       │
└──────────────┴────────┴──────┴───────────┴─────────┘
```

```python
from __future__ import annotations

import dataclasses

import numpy as np

from ml_lab import formats
from ml_lab.dataset import Dataset, Range, Segments, record
from ml_lab.experiment import Evaluation, Pipeline, Scorer
from ml_lab.ledger import Ledger
from ml_lab.splits import WalkForward


def dataset(ledger: Ledger, rows: str = "5000") -> str:
    """Rows of one feature and one noisy target, in a fixed order; prints the id."""
    random = np.random.default_rng(0)
    x = random.normal(size=int(rows))
    y = 0.5 * x + random.normal(size=int(rows))
    return record(
        ledger,
        Dataset({"x": x, "y": y}),
        source="toy",
        params={"rows": rows},
        targets=("y",),
    )


@dataclasses.dataclass(frozen=True)
class RidgeParams:
    alpha: float = 1.0


def ridge_fit(dataset: Dataset, train: Segments, params: RidgeParams) -> np.ndarray:
    x = dataset.column("x", train)
    y = dataset.column("y", train)
    return np.array([x @ y / (x @ x + params.alpha)])


def ridge_predict(model: np.ndarray, dataset: Dataset, rows: Range) -> np.ndarray:
    return model[0] * dataset.column("x", rows)


def ridge_save(model: np.ndarray) -> bytes:
    return formats.arrays_save({"slope": model})


def ridge_load(payload: bytes) -> np.ndarray:
    return formats.arrays_load(payload)["slope"]


def squared_error(
    pred: np.ndarray, dataset: Dataset, rows: Range, params
) -> np.ndarray:
    return (pred - dataset.column("y", rows)) ** 2


mse = Scorer(
    squared_error,
    metrics=lambda series: {"mse": float(series.mean())},
    directions={"mse": "min"},
)


ridge = Pipeline(
    name="ridge",
    fit=ridge_fit,
    predict=ridge_predict,
    save=ridge_save,
    load=ridge_load,
    format=formats.Format.ARROW_ARRAYS,
    params=RidgeParams(),
)
pipelines = [ridge, ridge.with_params(alpha=100.0).named("ridge_shrunk")]


def evaluations(dataset: str) -> list[Evaluation]:
    return [
        Evaluation(
            name="validation",
            dataset_id=dataset,
            split=WalkForward(first_cutoff_rows=2000, step_rows=1000, test_rows=1000),
            scorer=mse,
        )
    ]
```

- **`Dataset(columns, ts=None)`**: equal-length 1-D numpy columns in a fixed order, optional sorted `ts`; `ml_lab.dataset.from_frame(frame)` builds one from polars. Functions read it with `dataset.column(name, rows)` and `dataset.matrix(cols, rows)`. `record` stores the rows and returns an id that is a hash of them; `targets` names the labels the tool hides, and an empty `targets` is refused. `steps=(clean, ...)` names the module-level functions that made the rows, the cleaning included, by dotted path and code keys in the recipe, so the log says which code dropped which rows. Extra `lab ingest` arguments reach `dataset(ledger, *args)` as strings.
- **`fit(dataset, train, params)`**: `train` is the train row segments and `dataset` a `FitView`: the dataset blank outside `train`, read as a `Dataset` is (`column`, `matrix`, `columns`, `ts`, `rows`, `index_of`, `date_at`, `computed_columns`, `reveal`), carrying the fold's `train`, the evaluation's `embargo_rows` and `embargo_timestamps`, and `prepared`. A fit sees targets and features as NaN outside its train segments, so it cannot read its validation block at all. Returns any object, or `Fitted(model, facts)` to record a dict of JSON facts beside the model (the round count an inner validation chose, a learned threshold), shown as `event_fit.facts`. A choice made on held-out rows stays inside `fit`: `inner, valid = ml_lab.inner_split(dataset, train, 0.1)` cuts the train segments into an inner train and a validation tail, purged by the evaluation's embargo and the dataset's reveal lags, both carried by the view, for early stopping and the like.
- **`predict(model, dataset, rows)`**: one row per row of the range, `(rows,)` or `(rows, k)`. Unknown labels inside the range are NaN. `Pipeline(predict_config=Rule(feature="f0"))` passes a frozen dataclass as the last argument, for a rule or seeded baseline; it enters the raw prediction id, not the fit's, so variants share fits. The tool recomputes the range on a shorter prefix and refuses the function if earlier rows changed: a feature reading later rows or a non-deterministic model is caught with the first moved row. The prefixes end at two timestamps drawn by a hash of the range, the one after a date's open and any other inside it, and each is predicted by a model freshly loaded from its saved bytes, so neither the calendar nor state kept in the model hides a read.
- **`save(model)` and `load(payload)`**: bytes in the pipeline's `format`, one of `formats.KNOWN`. `arrow-arrays` and `zip` open without Python; for sklearn, `formats.pickle_save` and `formats.pickle_load` with `format=formats.Format.PICKLE`, marked non-portable. A fit is recorded only after the reloaded model predicts its first range as the fitted one did.
- **`Scorer(series, metrics, directions)`**: `series(pred, dataset, rows, scorer_params)` returns the series stored for later paired tests. A series is `(rows,)` or `(rows, c)` with one row per scoring unit, a prediction or a day; `Scorer(columns=...)` names the columns. `metrics(series)` reduces a copy of it per fold (`fold_mean`, `fold_std`) and over the concatenated folds (`pooled`), so sorting it in place changes nothing stored. Only `series` enters the evaluation id; `metrics` and `directions` are code under the memo. Keep the scorer in its own module: a fit's memo covers every module its functions import.
- **`Pipeline`**: functions, `format` and `params`, a frozen dataclass in a module `fit` imports, so an edited default refits. Its fields are three scopes: dataset scope, `features`, computed once per dataset; fold scope, `prepare`, `fit`, `save`, `load`, `format` and `params`, which enter the fit id; range scope, `predict` with `predict_config` and `postprocess` with `postprocess_config`, which enter the prediction ids; and `members` for a blend. Its id is the declaration; `name` is a label outside it. A lambda, closure or method is refused in a `Pipeline` slot or as `Scorer.series`; `metrics` may be a lambda. `with_params` and `named` make variants, and `ml_lab.merge(base, a, b)` combines them: one pipeline holding every variant's changes to `base`, with features functions the variants appended kept in variant order, refused when two variants change one field to different values. A params field declared `dataclasses.field(default=(), metadata={"merge": "append"})` merges the same way, which is how learned columns compose: the fit reads a tuple of learners from its params, and two candidates that each add one merge into a fit that runs both. `ml_lab.factorial(base, a, b)` lays out every on and off combination of the variants as a dict keyed by the names switched on (`()` is the base), a two-level factorial design whose values go in `pipelines`; `half=True` keeps half of them, from three variants up. `ml_lab.effects(ledger, evaluation, metric, design)` then reads each variant's main effect, averaged over every setting of the others, and each pair's interaction, fold by fold with a standard error and t, and lists what a half fraction aliases. `ml_lab.changes(base, variant)` lists what a variant declares differently, and the `pipeline_field` view holds every pipeline's declared fields as rows, so `head_to_head JOIN pipeline_field USING (pipeline)` groups paired deltas by a field's value.
- **`Evaluation(dataset_id, split, scorer)`**: `evaluations(dataset_id)` returns the list every pipeline is scored under. A split is a frozen dataclass whose `folds(dataset)` returns `Fold(label, train, test)` items, so the ingest order is the split's design: shuffled rows make `ContiguousKFold` a random k-fold, rows reordered by `ml_lab.dataset.stratified_order(y)` a stratified one. The folds are recorded with the evaluation, and a split whose code moved them is refused.

## Evaluations and splits

An evaluation is a split and a scorer over one dataset. The split turns the dataset into folds, and a fold is train row segments and one test range. The tool fits on the train segments, predicts the test range with that fit and scores it against the real labels, so every scored prediction is out of sample for its fit; a fold whose test range overlaps its train segments is refused. The example's `WalkForward(first_cutoff_rows=2000, step_rows=1000, test_rows=1000)` gives:

| fold | trains on | test range |
|---|---|---|
| row 2000 | rows 0 to 2000 | rows 2000 to 3000 |
| row 3000 | rows 0 to 3000 | rows 3000 to 4000 |
| row 4000 | rows 0 to 4000 | rows 4000 to 5000 |

`ContiguousKFold(n_splits=5)` validates each of five blocks with the other four as train, `Holdout(train_size=0.8)` is one fold (`train_size` is a fraction, or an int count of rows, so the dataset's test range is named by its first row; `test_size` ends the scored range that many rows after the cut), `WalkForward(max_train_rows=1000)` trains on a rolling window, and `embargo_rows` drops rows between the two ranges. `group="g"` on `ContiguousKFold` or `Holdout` moves each cut to the first row of its group, so no group is split; a group that recurs after another is refused. Decay is another evaluation: `WalkForward(horizon=3)` scores the third block after each cutoff and shares every fit with `horizon=1` through the memo, so it costs predictions only.

Growing it:

- `Pipeline(features=f)` with `f(dataset) -> {name: array}`: columns computed once per dataset, shared by every pipeline declaring `f`, read by the names in `dataset.computed_columns`, probed on shorter prefixes cut as `predict`'s are, in each of the last five sixths of the rows. The order of the columns is part of a fit's identity and of what the model sees: a booster samples `feature_fraction` and places monotone constraints by position, so reordering features refits and changes results. Treat the order as a declared choice.
- `Pipeline(prepare=bin_rows)` with `bin_rows(dataset, train) -> object`, receiving the `FitView` a fit does: fit-time preprocessing built once per train range and feature columns within a run and shared by every pipeline declaring it, read by `fit` as `dataset.prepared`; it enters the fit id. It is a `Prepared` in short (see "Rows a fit did not train on" below), built after the declared ones and given them as `dataset.given`. The object is shared and read-only: its arrays are frozen, and a fit must not change it.
- `Pipeline(postprocess=clip, postprocess_config=Clip(at=3.0))`: a stateless step after `predict`, called as `clip(pred, dataset, rows, config)`; its config enters the prediction id, not the fit's.
- `Pipeline(members=(a, b))`: a blend whose `predict` takes the members' predictions as a fourth argument. `ml_lab.mean_blend(*seeds, name="gbt_seed5")` is a stateless one: `fit=None`, no model recorded, the mean of its members; declare your own with `Pipeline(fit=None, predict=combine, members=...)`. A blend whose `fit` takes a fourth positional parameter learns from its members: it receives their out-of-fold predictions over the train segments, each member fit on the train rows outside one of five contiguous blocks and predicting that block, purged as the evaluation purges, every inner fit memoized like any other. `ml_lab.rank_blend(a, b)` averages ranks instead: a rank over the predicted range reads later rows and the probe refuses it, so each member's prediction is ranked against that member's out-of-fold predictions, which the blend's fit learns.
- External rows: `record(..., external_rows=130_000)` marks the first 130,000 rows as rows a fit may learn from and no evaluation scores, such as another table of the same columns ingested ahead of the rows a model is judged on. `ContiguousKFold` tiles its blocks over the rows after them, so they match a split of the judged rows alone row for row; a fold whose scored range reaches into them is refused; a blend's out-of-fold cut skips them; and a fit reads the boundary as `dataset.external_rows` on its view, to learn from those rows apart from the ones it is judged on: `ml_lab.splits.judged(dataset, train)` is the train segments without the external rows and `ml_lab.splits.external(dataset, train)` the external rows alone. The count enters the dataset id, as the test range does.
- A val range: `record(..., val_from=3500, test_from=4000)` holds rows 3500 to 4000 back from every choice. The rows before it are the train rows: an evaluation that is neither a val nor a test evaluation is refused when a fold validates or trains past row 3500, so everything explored and picked reads the train rows, usually by cross-validation. `Evaluation(val=True)` validates the val range only, trains before it and scores each pipeline id once, as a test evaluation does: `Evaluation(dataset, Holdout(train_size=3500, test_size=500), mse, val=True, name="val")` in its own module is where a result chosen on the train rows is checked on rows no choice read, before the test range is spent. It scores only what was planned: `lab note "shrunk against ridge on val, bar +2 se" --tag plan --about <reference id> <candidate id>` names the pipelines first, a val run that lists any other is refused, and `lab run` ends by printing how many pipelines the range has scored. Past two, that is more than one comparison against a reference, and the line adds the alpha that shares 0.05 between them, `0.05 / comparisons`, to pass to `paired_metric(..., alpha=...)`. A test evaluation trains through the val range, so the test fit uses those labels. Without a test range the val range runs to the end.
- A test range: `record(..., test_from=4000)`, a row (the first row of its timestamp) or a date, holds the rows from there to the end back as the test set. An evaluation whose folds validate or train past it is refused unless it is `Evaluation(test=True)`, so validate on `ContiguousKFold(n_splits=4, train_size=0.8)` or a split that ends before it. A test evaluation validates the test range only and trains before it, or on test rows an earlier fold of it validated, so `Holdout(train_size=0.8)` cuts at row 4000 of 5000. It scores each pipeline id once, checked before any fit: a rerun after a code or scorer edit is refused even when its predictions match, and the later of two concurrent runs fails. The pick is the pipeline list committed in `test.py` before the run:

```python
from experiment import mse, pipelines as candidates

from ml_lab.experiment import Evaluation
from ml_lab.splits import Holdout

pipelines = [p for p in candidates if p.name == "ridge_shrunk"]


def evaluations(dataset: str) -> list[Evaluation]:
    return [Evaluation(dataset, Holdout(train_size=0.8), mse, test=True, name="test")]
```

## Time series

`Dataset(columns, ts)` adds a clock: sorted timestamps, several rows to a timestamp for a cross-section. Every row-based cut lands on the first row of its timestamp. `CalendarWalkForward(first_cutoff="2021-05-04")` cuts every month, or every day with rows with `unit="day"`, and scores the next `test_units` units after each cutoff; `horizon=3` is another evaluation that shares every fit; `train_units=12` trains on a rolling window of the last twelve units before each cutoff instead of everything before it. A label known after its row's timestamp declares a reveal lag, `record(..., reveal={"y": timedelta(days=1)})` or an integer count of later dates with rows (`1` is the next trading day's open); labels not yet known are NaN to `predict`. `embargo_timestamps` (or `embargo_rows`) drops the train rows just before each cutoff. `ml_lab.panel.Panel(dataset, key)` grids a cross-section by (time, key) inside a features function, with `pivot` and `unpivot`.

- **"folds train on labels revealed after their test range starts"**: the embargo is shorter than the reveal lag; the message says how many more timestamps to purge.
- **"a month is whole or dropped"**: the last month runs past the data; set `end=` or use `unit="day"`.

## A study as stages

A study is a series of stages. A stage is one designed experiment: it declares its treatments, the terms of its model and the rule of its read before any treatment is scored, and it is read once. Rows with a clock and rows without one take the same shape. A module that exposes `stage` is a registered design:

```python
# project/screen.py
import ml_lab
from ml_lab.experiment import Evaluation
from ml_lab.splits import CalendarWalkForward
from project.experiment import ridge, scorer

walk = Evaluation("toy", CalendarWalkForward("2021-05-04"), scorer, name="walk forward")

stage = ml_lab.Stage(
    name="screen",
    question="does more shrinkage or a lagged feature help?",
    evaluation=walk,                                   # its folds are the stage's blocks
    reference=ridge,                                   # alpha 1: the centre
    factors=(
        ml_lab.Factor("shrinkage", field="alpha", centre=1.0, step=10.0, scale="log"),
        ml_lab.Factor("lagged", options=(ridge.with_params(lagged=True),)),
    ),
    terms="main",                                      # or "interactions", or "quadratic"
    deciding="mse",                                    # one response decides
    effects=(0.01, 0.03),                              # the effect sizes the power table prints
    spread=0.02,                                       # a first stage names it; later stages carry it
    rule=ml_lab.Rule(bar=0.8, threshold=1.0),          # chosen from that table, before the run
)
```

```
lab register project/screen.py                        # before any treatment: prints the design, what it aliases and the power table
lab run project/screen.py                             # fits the stage's pipelines, each treatment under its own evaluation
lab read project/screen.py --report screen.html       # the one read, then the report; again prints the recorded read
```

**Blocks.** The evaluation's split declares the blocks. With a clock they are walk-forward windows, weighted by their days. Without one they are fixed folds, weighted by their rows: use `ContiguousKFold(10)`, order the rows at ingest with `stratified_order` so each fold holds every class in its share, and pass `group=` to keep groups whole. A learner with a seed adds `seeds=(1, 2, 3)` and `seeded=`, a function from a pipeline and a seed to the pipeline at that seed. Seeds are replicates: the recipe refit on the same folds.

**Factors.** A numeric factor is declared by the params field it moves, the value at the reference and the step, so a pipeline can be built at any level and each level is recorded in absolute units. A categorical factor lists its options. One factor is a candidate against the reference.

**Factors of the scorer.** When the scorer is a simulation with rules of its own, a rule is a factor too: `Factor("threshold", scorer_field="threshold", centre=0.08, step=2.0, scale="log")` moves a field of the evaluation's `scorer_params`. It can be crossed with the pipeline's factors in one stage. Treatments that differ in the scorer alone share their fits, so they cost a score each. A study's stages and its count of looks are kept by its folds, whatever the scorer or its settings.

**Terms.** `"main"` fits the main effects, for a screen. `"interactions"` adds the two-factor interactions. `"quadratic"` adds the squared terms of the numeric factors and needs the axial treatments `ml_lab.designs.composite` adds. What a design cannot separate is named as aliased before the run. For more than three levels of a factor, declare it `grid=True` and lay the stage out with `ml_lab.designs.grid` or `listed`; the report then prints each level's own gain beside the fitted terms.

**The read.** Each block is fitted by least squares, and an effect's standard error is its scatter across blocks. The read picks the moves that clear the threshold, then makes that same choice again under every sign pattern of the blocks, so the statistic is judged against a null that includes the choosing. The report also splits the noise into its sources: between seeds, between blocks, and how much each effect differs from block to block. A later stage's power table carries those numbers forward, so only a study's first stage names its spread.

**The test of a nomination.** A treatment is chosen and judged on the same rows, so the outcome is worded `nominated on all days`, or `on all rows`, and its test lies elsewhere. With a clock it is the days that come later: `lab ingest` records a dataset that extends the earlier one, only the new windows are fitted, and `lab read` prints the nomination on them. Without a clock the study chooses at ingest. Hold a val range back with `record(val_from=...)` and `lab read` scores the reference and the nominated treatment on it once. Hold nothing back and the report states the narrower claim.

**Exploring.** A stage declared `exploratory=True` may be registered again with treatments added and read once per registration. It is allowed only where it fits nothing, every read is a counted look, and it nominates nothing: what it suggests enters a deciding stage as a treatment, and that stage's check is its test.

**The series.** `ml_lab.stages.series(ledger, stage)` returns a read stage's stored series, one row per treatment, seed, block and scoring unit, for figures that are functions of the units: a worst day, a drawdown, a ratio of two sums.

**When a fit does not come back.** `lab read --uneven` reads the stage on the scores it has and the report names what was missing.

**Rows a fit did not train on.** A list of inputs chosen once over a long history reads more than a fold's train rows. Declare it as `Pipeline(prepared=(Prepared(choose, "inputs", rows=(0, 50_000)),))`: the fit reads it as `dataset.given["inputs"]`, the `fit_prepared` view lists the range beside each fit's train end, and a stage's report names the treatments that looked ahead.

**The next stage.** The report gives the fitted coefficients with their standard errors, and `ml_lab.mixed.table(ledger, stage)` gives every row with each factor's level in absolute units. Where to move next, a step along the gradient or a new centre, is planned by hand from those.

`ml_lab.designs` lays out fractions with their alias report, `ml_lab.reads.power` computes the power table, `ml_lab.sizing.walk_forward` sizes the split, and `ml_lab.mixed` (the `mixed` extra) fits the same model as a cross-check.

## Run and read

```
export ML_LAB_ROOT=$PWD/ledger ML_LAB_ACTOR=daniel   # ML_LAB_ACTOR is required: every write names its actor
lab ingest project/dataset.py 20                     # calls dataset(ledger, "20")
lab run project/experiment.py                        # the newest dataset when the ledger holds one source; otherwise --dataset <source or id prefix>
lab run project/experiment.py ideas/agent7.py        # pipelines from both files, the evaluations from one
lab run project/experiment.py --dry-run              # every id computed, nothing written: what would fit and why; a new feature set is computed and probed, and kept for the run that follows
lab run project/experiment.py --reference ridge_1m   # after each evaluation, one line per pipeline and metric: fold mean and spread, paired t and wins against the reference, and the smallest difference those folds would detect
lab note "ridge_shrunk replaces ridge" --tag decision --about <pipeline id> <score id>   # a record about ids the log holds, read from event_note
```

A pipeline that raises is recorded as a failure and the rest continue; `lab run` exits 1 naming it. Views over the log, in `ml_lab.sqlite`, for `sqlite3` or DuckDB:

```sql
SELECT name, actor, metric, direction, rank, fold_mean, fold_std, n_folds, pooled FROM board
WHERE source = 'toy' AND evaluation_name = 'validation' ORDER BY metric, rank;

SELECT name, reference_name, delta_mean, delta_std, t, wins, n_folds FROM head_to_head
WHERE source = 'toy' AND reference_name = 'ridge' AND metric = 'mse';
```

`board` holds the latest score per evaluation, pipeline and metric, whoever recorded it, and `current = 1` marks the ids the newest run that listed each name declared, so an edited pipeline's old id drops out of `WHERE current = 1` (a pipeline no run lists any more stays current under its last name), and an evaluation re-declared under its name on the same dataset, with another split or `scorer_params`, drops its old id's rows the same way, while an unnamed evaluation has nothing to supersede it; `direction` is the newest score's for that evaluation and metric, and `rank` (1 is the best) and `head_to_head`'s `wins` follow it, so a scorer edit that flips a direction reorders every row. `head_to_head` pairs pipelines fold by fold: `delta_mean` is name minus reference, `t` is fold-paired, `mixed_hosts` is 1 when the pair's fits ran on more than one host, and `pair_fold` holds the per-fold rows. The comparison functions in the rest of this paragraph, with `ml_lab.factorial` and `ml_lab.effects`, are the older analysis path: in 0.4.0 each call warns and names the stage step that replaces it, and 0.5.0 removes them. `ml_lab.smallest_detectable(delta_std, n_folds)` is the smallest true difference a fold-paired t test would detect, at 5% two-sided and 80% power by default (`1.66 * delta_std` at five folds); `lab run --reference` prints it beside each pair, so a small delta with a small t is read against what the folds could have shown. `ml_lab.paired_sets(ledger, evaluation, metric, [ids], [reference ids])` pairs a set against a set on the fold means, for a seed set as the reference. `ml_lab.leave_one_out(ledger, evaluation, metric, full_id, {"change": id_without_it}, floor)` reads what each change adds to a merged pipeline as the fold-paired interval of full minus without, signed so positive helps, with a verdict against the noise floor: `drop` when the whole interval is under the floor, `keep` when it is above zero and reaches the floor, `undecided` otherwise. For a metric that does not add over rows, `ml_lab.paired_metric(ledger, score_a, score_b, scorer.metrics, "auc")` resamples the two stored series together and returns the difference with its bootstrap standard error and its `1 - alpha` interval (95% by default), which is the paired read at one fold. At one fold, or between an evaluation and a refit-cadence twin whose finer folds cover the same rows, `ml_lab.paired` pairs the stored series row by row:

```python
from ml_lab import Ledger, paired

ledger = Ledger(".ml-lab-minimal")
score = {r["name"]: r["score"] for r in ledger.sql("SELECT name, score FROM board")}
paired(ledger, score["ridge_shrunk"], score["ridge"], "0", chunk_rows=250)
```

`ml_lab.note(ledger, text, about=[...], tag="decision")` writes what `lab note` writes, about any id the log holds; a note tagged `description` describes the id it is about, one tagged `tag` labels its ids, one tagged `study` names a study over the evaluations it is about, and `note_about` joins notes by id. `SELECT * FROM ml_lab` reports the schema and view versions a file carries, and the spec lists which view columns are promised. And `ml_lab.load(ledger, dataset_id)` reads a recorded dataset back. `ml_lab.predictions(ledger, evaluation_id, pipeline_id)` reads a pipeline's latest scored test predictions back, stitched in fold order with each fold's test range. Predictions are Parquet files under `blobs/sha256/`, named by `event_prediction.blob`. The event tables, views, blob formats, declined designs and what is deferred: [docs/spec.md](docs/spec.md).

## Trust boundary

The guards see what a function receives. A function that reads a file, an environment variable, module globals set elsewhere, `.base` or `as_strided` on a view, a train view's `columns._source`, or the feature store's path, or that caches across pipelines in a module global, or whose output depends on global random state, is outside the guards. The process is the trust boundary.

## Refusals you will meet

- **"read past row N"**: a function's output changed when recomputed on a shorter prefix; the first moved row and both values are named.
- **"the model loaded from its saved bytes predicts differently"**: `save` loses what `predict` reads.
- **"is defined in ..., which the fit function does not import"**: a params class outside the memo's reach.
- **"is not a module-level function of ..."**: a lambda, closure or method in a slot.
- **"imported lazily"**: an import inside a function body, or a library that imports on first use: a JIT's first compile pulls in its optional dependencies (numba loads cffi, pycparser and charset_normalizer), which the lock computed at declaration does not hold. Import the named distributions at module level beside the function, or warm the library up at import by calling the compiled function once on a tiny array, so what runs is what the lock covers.
- **"yields other folds than evaluation ... recorded"**: a split's code moved its folds; rename it or change a field.

## License

MIT, see [LICENSE](LICENSE).
