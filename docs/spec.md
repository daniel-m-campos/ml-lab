# ml-lab: the log

A local-first record of experimentation on frozen datasets whose rows are in a fixed order, time series among them. Git owns the code, a content-addressed blob store owns the bytes, an append-only event log owns what happened. People and agents write through two commands and read with SQL. Datasets, pipelines, evaluations, fits, predictions and scores are content-addressed, so the same work is never done twice and every number names the code, data and environment that produced it.

This file holds what the code cannot say for itself: the event and view tables, the blob formats, the designs declined with their reasons, and what is deferred. How each function behaves, what is refused and with which message, lives in the module docstrings and `tests/test_ledger_story.py`.

## Concepts

Six things a reader meets, and one family of artifacts under them. Identity is what the id hashes; a label never enters it. The hierarchy a frontend shows is ledger, dataset by `source`, evaluation, pipeline, score: the ledger file is the study, and nothing above an evaluation is a concept.

| concept | what it is | identity | labels | events | views | OpenML |
|---|---|---|---|---|---|---|
| dataset | rows in a fixed order with named targets, an optional auxiliary head (rows a fit may learn from and no evaluation scores), an optional confirmation range (rows only a confirming evaluation scores) and an optional sealed tail | the rows, the targets with their reveal lags, the auxiliary head's length, the confirmation range's first row, the sealed row | `source`, `params`, `steps` (the recipe) | `dataset_recorded` | `event_dataset` | Data |
| pipeline | how train rows become a model and a model becomes predictions | the declaration: functions by dotted path, format, params, configs, members | `name` | `pipeline_declared` | `event_pipeline`, `pipeline_current` | Flow, except that `params` is in the id, so a sweep is many pipelines |
| evaluation | one dataset, one split, one scorer, sealed, confirming or neither; its folds are recorded with it | `dataset_id`, `split`, the scorer's `series` path, `scorer_params`, `sealed`, `confirm` | `name`, the metric directions | `evaluation_declared` | `event_evaluation`, `evaluation_current` | Task |
| score | one pipeline under one evaluation from exactly these predictions, under this scorer code | evaluation, pipeline, prediction ids, scorer code keys, environment lock, directions | the actor and run that wrote it | `score_recorded`, and `pipeline_failed` as its absence | `event_score`, `score_latest`, `board`, `head_to_head`, `pair_fold`, `score_fit`, `event_failure` | Run |
| run | one process that wrote something: commit, dirty diff, lock, host, the pipelines it listed | a ULID, written only when something was computed | | `run_started` | `event_run`, `run_pipeline` | none; it is provenance |
| note | text under a tag about ids the log holds | a ULID | `tag`, `text`, `about` | `note_recorded` | `event_note`, `note_about` | none |
| artifacts: feature set, fit, predictions | the memo's units, reached from a score, never listed on their own | content ids | | `features_computed`, `fit_computed`, `predictions_computed` | `event_feature`, `event_fit`, `event_prediction` | the files under a run |

A score is what OpenML calls a run; a run here is the provenance of a process, which may write many scores. A dataset is named by a selector everywhere: a source, an id or an id prefix, resolved by `ml_lab.dataset.resolve`, which `lab run --dataset` and `Evaluation.dataset_id` go through.

## Three systems and a boundary

| concern | owner | what the log records |
|---|---|---|
| code | git | per run: commit, dirty flag, the dirty diff as a blob; per fit: the git blob sha of every repo module the pipeline's functions import, and the environment lock |
| bytes | the blob store, `blobs/sha256/` | dataset rows, models, predictions, diffs, each under its sha, in a format that opens without this Python environment |
| facts | the event log, `ml_lab.sqlite` | the ten event types below |

The log never stores what a function is, only a dotted path and the blob shas git computed for the files. Reproducing a number is the join: the log says which shas and which commit, git has the content, the blob store has the bytes.

## Schema

One table. Rows are only inserted.

The schema number, `PRAGMA user_version`, moves only when this table's layout or a payload shape changes, and a connect refuses a ledger at any other number. A view change keeps the number: every connect rebuilds the views, so it upgrades an existing ledger in place.

```sql
CREATE TABLE event (
  seq     INTEGER PRIMARY KEY,   -- global order
  id      TEXT UNIQUE,           -- content hash for objects, ULID for runs and failures
  type    TEXT,                  -- one of ten
  stream  TEXT,                  -- the dataset or evaluation it belongs to
  key     TEXT,                  -- what it is about
  at      REAL,
  actor   TEXT,                  -- "daniel" or "agent:<name>"
  host    TEXT,
  payload TEXT                   -- JSON, one shape per type, versioned
);
```

| type | stream | key | payload |
|---|---|---|---|
| dataset_recorded | dataset | dataset id = hash(`ts` bytes, column names, dtypes, values (numeric and datetime by bytes, strings by value, other objects refused), targets with reveal lags, the sealed tail's first row when declared, the auxiliary head's length when declared, the confirmation range's first row when declared) | source, the clock's span (`span_start`, `span_end` in the view), recipe (source, params, targets with reveal lags in seconds or as a count of dates, `steps`: the dotted path and code keys of each function `record(steps=...)` names, the cleaning included) as provenance, rows, `sealed_from` (the row the sealed tail starts at, or null; a row snaps to the first row of its timestamp), `auxiliary_rows` (the auxiliary head's length, 0 without one; it ends on the first row of the timestamp its count falls in, so no timestamp is split), `confirm_from` (the row the confirmation range starts at, or null; it snaps as `sealed_from` does and the range runs to the sealed tail, or to the end without one), blob sha. A dataset with no rows, an empty `targets`, a column that is not 1-D, a column named `ts` (the clock's name), a missing target, a target that is not numeric or boolean (targets are masked with NaN), a reveal lag naming a non-target, a reveal lag without a clock, a time lag that is negative, an integer lag below 1, a lag that is neither a timedelta nor an int, a `sealed_from` that leaves the sealed tail or the rows before it empty, a `confirm_from` that leaves the confirmation range or the rows before it empty, or an `auxiliary_rows` that is not a count or leaves no row to judge before the confirmation range, the sealed tail or the end is refused; so is recording rows the log holds under another source, params or steps, naming the earlier source, since the id is the rows and one event holds their recipe (the same recipe returns the id and writes nothing). A source is a label: `--dataset <source>` resolves to its newest dataset, or, when several actors wrote under it, to the newest the running actor recorded, and is refused with every actor's id when the running actor recorded none |
| pipeline_declared | pipeline | event id = hash(pipeline id, name); key = pipeline id = hash(declaration) | name and the declaration: fit, predict, save, load, features, prepare and postprocess as dotted paths, format, params, `predict_config`, `postprocess_config`, member declarations for a blend; the views show the newest name per id, and one run declaring one id under two names is refused |
| evaluation_declared | evaluation | event id = hash(evaluation id, name); key = evaluation id = hash(declaration) | name, dataset id (an `Evaluation(dataset_id=...)` prefix resolves at run as `--dataset` does), split, the dotted path of the scorer's `series`, `scorer_params`, `sealed` when true, `confirm` when true, metric directions as first declared (comparisons read each score's), the expanded folds (label, train segments, test range). Refused: a split that yields other folds under an unchanged declaration, too few folds, an empty test range, a fold label twice, or a `group` that recurs after another group; a fold whose test range overlaps its train segments; a fold whose test range reaches into the dataset's auxiliary head (`BlockedKFold` tiles its blocks over the rows after it, and `splits.oof_folds` cuts its blocks after it, so a blend's out-of-fold predictions cover the judged rows only); an evaluation that is not sealed validating past the dataset's `sealed_from`; a sealed evaluation on a dataset without one, or with a fold that validates rows before it; a fold that trains on a row of the sealed tail, unless an earlier fold of a sealed evaluation validated that row; an evaluation that is neither sealed nor confirming validating or training past the dataset's `confirm_from`; a confirming evaluation on a dataset without a confirmation range, with a fold that validates rows before the range or past the sealed tail, or with a fold that trains on a row of the range no earlier fold of it validated; an evaluation declared both sealed and confirming. A sealed evaluation trains through the confirmation range |
| run_started | evaluation | run id (ULID) | commit, dirty (tracked changes or untracked files), diff sha (one `git diff HEAD` over a temporary index holding untracked files; one over 1 MiB is named, not diffed), resolution file sha (`uv.lock` or `requirements*.txt`), host facts (hostname, system, machine, cpu count, python, and with `nvidia-smi` on the path the GPUs as name, driver and memory with the CUDA version, `gpu` and `cuda` in the view), the run's pipelines (id, name), and `editable`: per editable install the pipelines' functions reach, its git root's commit, dirty flag and diff |
| features_computed | dataset | feature id = hash(dataset, one features function's path, its code keys, its env lock sha) | pipeline id, run id, column names, the columns id (ordered names, dtypes and values, strings by value), import shas and code keys, the probe rows, duration, the columns as a Parquet blob; a tuple of functions is one event per function |
| fit_computed | dataset | fit id = hash(dataset, fit, save and load paths, format and params, `prepare`'s path when declared, train segments, the code keys of prepare, fit, save, load, the functions and dataclasses the params hold at any depth, the env lock sha of the distributions fit, save, load and the params' holdings import (ml-lab itself by version, never by its files), the feature columns id when the pipeline has features: the hash of its features functions' column ids in order) | run id, label, model sha, format and whether it is portable, import shas, env lock sha, duration, `facts` when `fit` returned `Fitted(model, facts)` (a dict of JSON values, provenance outside every id); a blend's fit also hashes and records its members' fit ids, and one that learns from them (a `fit` of four positional parameters) their out-of-fold prediction ids as `member_predictions`. A stateless blend (`fit=None` with members, no save, load, format, params or prepare) records no fit: its predictions hash its members' fit ids and its own feature columns id in its place, and `score_fit` reaches the members' fits through the prediction's members. A feature set, fit, prediction or postprocess whose module files changed on disk between the run's start and its write is refused, so a sha is never recorded for code that did not run; so is a reached `.py` module outside the code root that no installed distribution owns, whose edit would not refit. A code key is per module, not per function: an edit anywhere in a module the fit's functions import, directly or not, refits |
| predictions_computed | dataset | raw: hash(fit id, range, predict path, its code keys and env lock sha, `predict_config` when given); postprocessed: hash(raw id, postprocess path, `postprocess_config`, its code keys and env lock sha) | blob sha and format, fold index; a scored prediction with a non-finite value fails the pipeline as `pipeline_failed` naming the fold; a raw one names its `predict_config` when given, a postprocessed one its raw id, postprocess path and `postprocess_config`; a blend's names its members' prediction ids, and, only when the blend's `fit` takes four positional parameters, its members' out-of-fold predictions over the train segments are predictions too: `splits.oof_folds` cuts the train rows into `OOF_SPLITS` contiguous blocks, purged on both sides as the evaluation purges, each member is fit on the rows outside a block (a fit like any other, labelled `<fold label> oof <k>`) and predicts the block with every column blank outside the fold's train segments as the blend's fit sees them, under the same fold index and told apart by their range |
| score_recorded | evaluation | score id = hash(evaluation, pipeline, prediction ids, the code keys of the scorer's `series` and `metrics`, of what its params hold, the env lock sha of the distributions they import, the metric directions) | per-fold metrics with the fold label, the aggregate metrics over the concatenated folds (a non-finite metric fails the pipeline as `pipeline_failed` naming the fold), the scorer's metric directions and import shas, and the scorer's series as one `arrow-arrays` blob with the fold row counts, its columns named by `Scorer(columns=...)` or `0`, `1`, ..., so any uncertainty method can be run later; a series that is a scalar or empty, or whose column count `columns` disagrees with, fails the pipeline as `pipeline_failed`. Under a sealed evaluation each pipeline id is scored once: a second, different score of it fails the pipeline before any fit or prediction, since its ids are computed first, so an edit refuses even when its predictions match; the payload carries `sealed`, and a unique index over the sealed scores' (evaluation, pipeline) fails the later of two concurrent runs at the write. A confirming evaluation scores each pipeline id once by the same rule, with `confirm` in the payload and its own unique index |
| pipeline_failed | evaluation | pipeline id | run id, error, traceback sha |
| note_recorded | (none) | the tag: `note`, `idea`, `decision`, `refit` or any lowercase word | text and `about`, the ids it names (any id the log holds, a pipeline or evaluation id included, each refused unless the log holds it); written by `lab note` or `ml_lab.note`, read through `event_note` and `note_about`; a record of what was thought or decided, which nothing else reads. Three tags are conventions a reader may rely on: `description`, the newest note about one id describes it; `tag`, its text is a label on the ids it is about; `study`, its text names a study and `about` lists its evaluations, the newest note under one name winning. One tag is read by the tool: `plan`, whose `about` lists the pipelines a confirming evaluation may score. A confirming evaluation that lists a pipeline no `plan` note is about is refused before anything is written, in a dry run too; a note names only ids the log holds, so a planned pipeline was declared by an earlier run, and `seq` says the plan came before the score. The log is append-only, so an untag is a newer note, not a deletion |

Fits and predictions live on the dataset stream because a scoring change reuses them across evaluations. A score is "this pipeline, under this evaluation, from exactly these predictions"; a rerun that reproduces the same predictions writes no score, and a code change that changes them writes a new one.


### Views

Shipped as SQL in the same file so `sqlite3` shows them as tables; a connect drops and recreates them in one write transaction, so concurrent `lab run` processes never see a half-built set. The names say the layer: `board` and `head_to_head` are for reading and carry no prefix, with `pair_fold` the per-fold rows under `head_to_head`; `event_` is one event type as columns, for joins; `score_` is a building block over scores. `.tables event%` lists a layer.

The views are the read contract, for people, agents and frontends alike, in three tiers. Promised: `board`, `head_to_head`, `pair_fold`, `event_dataset`, `event_pipeline`, `event_evaluation`, `event_run`, `event_score`, `event_note`, `note_about`, `event_failure`. Building blocks, with the same promise: `score_fold`, `score_aggregate`, `score_latest`, `score_fit`, `run_pipeline`, `pipeline_current`, `evaluation_current`. Artifacts, which may move with a payload: `event_feature`, `event_fit`, `event_prediction`. A promised column is never renamed or removed without `views` moving in `SELECT * FROM ml_lab`, which also reports the schema number and the tool's version; columns are added freely. One ledger is one file, so a reader of several keeps the file as the key. The `event_` views carry `seq`, so `WHERE seq <= N` reads the log as it stood, except `event_pipeline` and `event_evaluation` (latest name), `event_failure` (dropped once a newer score exists) and `score_latest`, which read the whole log.

| view | definition |
|---|---|
| board | how each pipeline did: per (evaluation, pipeline, metric) `direction`, the newest score's per evaluation and metric (from its directions), so one metric has one ordering when two scores disagree, `rank` (1 is best, per evaluation and metric over every actor, by that direction over `fold_mean`; NULL without a direction or a `fold_mean`), `fold_mean`, `fold_std`, `n_folds` and `pooled`, in that order, with the dataset source, the evaluation and pipeline names and the actor who recorded the latest score first and the ids last, and `current`, 1 when the pipeline id is one the newest run that listed its name under the evaluation declared; `score_latest` joined to `score_aggregate` |
| head_to_head | is A better than B: per (evaluation, metric) and ordered pair of latest pipelines, whoever recorded each, with the evaluation name, dataset source and the first's actor, aggregated over `pair_fold`: `n_folds`, those where both metrics are non-null; `delta_mean`, the mean per-fold difference (the difference of the pair's `fold_mean`); `delta_std`, its sample std, NULL at one fold; `t`, fold-paired, n_folds - 1 degrees of freedom, independent folds assumed, NULL at one fold or zero spread; `wins`, the folds the first wins by `board`'s direction, the newest score's per evaluation and metric; `pooled_delta`, the difference of `pooled`. A comparison's noise is `delta_std`, not `board`'s `fold_std`; at one fold, pair the series with `ml_lab.paired`. `current` and `reference_current` flag the two ids as `board` does |
| pair_fold | head_to_head's per-fold pairs: evaluation, evaluation_name, source, actor, metric, fold, label, pipeline, name, reference, reference_name, value, reference_value, `delta` (value - reference_value), `win` (by the newest score's direction per evaluation and metric), `current` and `reference_current`, and the two score ids `score` and `reference_score` |
| event_dataset, event_pipeline, event_evaluation, event_run, event_feature, event_fit, event_prediction, event_score, event_failure, event_note | one event type each, payload fields as columns; `event_dataset` carries `span_start`, `span_end`, `recipe`, and from it `targets`, `params`, `sealed_from`, `auxiliary_rows` and `confirm_from`; `event_evaluation.scorer_params` is canonical, so a cost sweep's rows differ without names, `event_evaluation.split`, `sealed` and `confirm` are the declaration's, and `event_evaluation.directions` holds the metric directions as first declared; `event_run` carries `code_commit` (the run's `git.commit`), `editable` and `pipelines`; `event_score` carries its evaluation's `dataset`; `event_failure` carries the run and error until a newer score for its evaluation and pipeline |
| score_fold, score_aggregate | `score_recorded` unpacked per (fold, metric) and per metric, each with the metric's `direction` from the score's directions. `pooled` is `metrics` over the concatenated folds, `fold_mean` the mean of fold values; a null fold (a non-finite metric) is left out of `n_folds`, `fold_mean` and `fold_std`. For a metric that does not add over rows (AUC, a rank metric, a correlation, a Sharpe) they differ and can disagree in sign; a constant predictor whose constant moves across folds scores a pooled AUC off 0.5. So `board` lists `fold_mean` first. The aggregate row also carries `n_folds`, `fold_std`, the series blob sha and its `fold_rows` |
| score_latest | per (evaluation, pipeline), the newest score any actor recorded, with the actor who recorded it, the pipeline and evaluation names and the dataset's id and source joined on, so an agent pairs against a house score its run reused. A label is not an id: a declaration change under one name lists the name once per id, and the log cannot say which declaration the code holds (a rerun that reuses everything writes nothing), so a board filters on the id `lab run` prints, or on `current`: 1 when the pipeline id is one the newest run that listed its name under the evaluation declared (every id that run declared under the name, when it declared several) and, for a named evaluation, the evaluation id is the one the newest run or declaration under its name on its dataset declared (`evaluation_current`); an unnamed evaluation has nothing to supersede it. An edited pipeline's old id drops out; a pipeline no run lists any more stays current under its last name, since no run says it is gone; a run that reuses everything writes no run, so a revert to an earlier declaration shows as current after the next run that writes |
| run_pipeline, pipeline_current, evaluation_current | per run, the pipelines it declared (id, name) with the evaluation and the run's `seq`; per evaluation and name, the ids the newest run that listed the name declared, which `current` reads; per dataset and evaluation name, the id the newest run or declaration under them declared, which `current` also reads; two studies may both call their evaluation `validation` |
| ml_lab | one row: `schema`, `views`, `version`, what a reader asserts on before trusting a column |
| note_about | `event_note` with `about` unnested: one row per (note, id), with the tag and text, for a join on `about` |
| score_fit | one row per (score, fit): the fits a score stands on, including a blend's members, with the fit's pipeline, run, label and seconds |

The payload is JSON, so a shape change is a schema bump and an edited view, never a migration: a ledger at another schema number is refused, since the log is a cache of code plus data and is rebuilt by rerunning. Bumps are rare and batched; the next one renames the `metrics` key of `evaluation_declared` to `directions` and records the columns and dtypes of a dataset in `dataset_recorded`, which `data_id` already computes. Materialize a view only when a read is measured past a second.

## Blobs

Every sha reference in a payload carries a `format` from `formats.KNOWN`, which also says whether the format opens without this Python environment. Every shipped format does except `pickle`, admitted because scikit-learn has nothing else; a fit whose model is a pickle carries `portable = false`, so `SELECT ... FROM event_fit WHERE NOT portable` names the models hostage to the environment. A pipeline declaring a `format` outside the set is refused at run. `zip` is the container for a model that is a foreign file plus a few numbers: named members with a `formats.json` manifest naming each member's format, portable iff every member is; a member outside the set, a nested zip, or a member named `formats.json` is refused. `arrow-arrays` holds floats only, so a model that is names plus floats, such as a linear model over named columns, is a `zip` with an `arrow-arrays` member and a `text/plain` member holding the JSON list of names, portable today.

| blob | format name | bytes |
|---|---|---|
| dataset rows | `parquet` | Parquet, `ts` as a nanosecond timestamp column plus one numeric, datetime or string column per field |
| predictions | `parquet` | Parquet, one column `prediction`, or `prediction_0` to `prediction_{k-1}`; the row range is in the event |
| model | the pipeline's `format` | `save(model) -> bytes` and `load(bytes) -> model` as module-level functions; `formats.py` ships `arrow-arrays` (a dict of arrays as an Arrow IPC file) and the temp-file round trip for a library that saves to a path, `bonsai-msgpack` among them; a pipeline without them is refused at run |
| dirty diff | `text/x-diff` | the `git diff HEAD` text |
| declarations | not a blob: the JSON payload, re-imported by dotted path |

A blob's name is the sha256 of its bytes as stored, so identical content is written once and `fsck` can rehash and compare. The database cannot enforce a pointer into the filesystem; a missing blob is found by read or by `fsck`.

## Declined

Designs proposed by a study and declined, with the reason, so a round does not re-argue them. Each stands until its reason stops holding.

| proposal | kept instead | reason |
|---|---|---|
| hash source files into identities | identity is declaration only; a module's code key (syntax tree without comments, layout or docstrings) is under the memo, its git blob sha recorded beside it | a formatter pass or a comment edit must keep every id; a code edit must refit, which the memo does |
| scorer `metrics` and `directions` in the evaluation id; scorer path out of it so two studies pair | the evaluation id hashes the scorer's path and params; `metrics` and `directions` are code under the memo; each score carries the directions it was scored under; two studies share an evaluation by importing one scorer module | a scorer edit is a new score under the same evaluation, not a new evaluation; a copy at another path is another evaluation |
| `metrics(series, scorer_params)` | `metrics(series)` on the stored blob alone; a constant column (a holding period) carries what it needs; per-row params such as costs stay in the scorer body | the series must re-score without the scorer's code or params |
| strings in `arrow-arrays` | a `zip` with an `arrow-arrays` member and a `text/plain` member holding the JSON names | one dtype path in the format that also holds every score series |
| mask labels at the train end for a reveal lag | a fold that trains on a row whose label is not known at its test range's start is refused before declaration, naming the purge that clears it and the split's embargo field to raise | masking measures from the wrong instant and puts NaN labels into every lagged-target fit |
| a per-element ulp tolerance in the probes | within `1e-9` of the range's largest value (1024 ulps for narrower floats), NaNs equal | honest BLAS and layout differences stay under 3e-12 of scale, the smallest measured leak is 1e-7, and an ulp rule is unsound near zero |
| refit cadence as a pipeline property | an online variant that refits every N days is a split with growing train ranges, beside the house evaluation, paired at the series level when the test ranges concatenate to the same rows | a schedule is part of the evaluation; scores compare only within one |
| refuse when the editable tool is edited mid-run | sources read once per process; one `lab run` fits under one lock; `run_started.editable` records the tool's commit and diff | aborting every agent's run on every tool edit |
| `--evaluation` flag | the test evaluation lives in its own module, so `lab run` of the validation module never scores it | a flag is one typo from scoring the test set |
| `git read-tree HEAD` for the dirty diff index | the index is copied to a temp file and untracked files added with intent | `read-tree` drops staged, uncommitted files |
| fold slices as independent samples | several folds over one train range share one fit; slices of one day are serially dependent, their spread is a floor on the noise | `fold_std` over slices understates it |
| several test ranges per fold (horizons) | one test range per fold; a later horizon is another evaluation on the same cutoffs, sharing every fit through the memo; finer decay is read from the stored series | two levels where one does; the board had to be filtered by horizon before it could be averaged |
| a declared `Pipeline(outputs=...)` width | `predict` returns `(rows,)` or `(rows, k)`; the width is a property of the function | the declaration would say what the code already says and be checked only when the code runs |
| experiment modules in every id | the code root is the experiment module's git root; the experiment module is not hashed | adding a pipeline would refit every pipeline; a global set on a steps module from the experiment module is the trust boundary |
| latest score per actor | latest per (evaluation, pipeline) with the actor as a column | an agent must pair against the house baseline the memo reuses |
| a decision event for the pick | the sealed tail: a sealed evaluation scores each pipeline once; the pick is the committed pipeline list; `lab note --tag decision` records the reasoning and the ids it rests on, and decides nothing. The confirmation range asks for more, since it is read once per round and by several actors: a `plan` note must name a pipeline before a confirming evaluation scores it | reopen if "once" proves too blunt |

## Analytics

SQLite is the record; DuckDB is the analyst. `ATTACH 'ml_lab.sqlite' (TYPE sqlite)` queries the same views with columnar speed and hands frames to polars or pandas. Per-fold and aggregate metrics, and the fold-paired `t` on `head_to_head`, come from the views. A one-fold evaluation's paired test is row-paired: `ml_lab.paired(ledger, score_a, score_b, column, block_rows=None)` reads both scores' stored series, pairs them when their folds' test ranges cover the same rows in row order (one evaluation, or a refit-cadence twin with finer folds over the same rows), refuses them otherwise, and returns `pooled_delta` (the sum of the row differences, for a metric that sums over rows), its iid standard error, with `block_rows` a paired block-bootstrap one under a fixed seed, and `fold_deltas`, the row differences summed within each of the first score's folds, so a twin regroups into the house folds. `ml_lab.paired_sets(ledger, evaluation, metric, pipelines, references)` pairs two sets of pipeline ids fold by fold on their set means (a seed set against a seed set, a post-process over seeds against the seeds), with the fold-paired `t`, `wins` by the metric's direction and the per-fold deltas, so a seed set is a reference without one row per seed. A ratio metric wants a bootstrap of `metrics` over paired blocks, which the project owns. Nothing in the log is redesigned for analytics.

## Command line

```
lab ingest project/dataset.py <args>              # prints the dataset id
lab run project/experiment.py                   # the newest dataset when the ledger holds one source; otherwise --dataset <source or id prefix>
lab run project/experiment.py ideas/agent7.py   # pipelines from both, the evaluations from one
lab run project/experiment.py --dry-run         # what a run would compute and why; writes nothing, but computes and probes a new feature set and keeps it for the run that follows
lab note "pick ridge_shrunk: paired t 2.4 over 8 folds" --tag decision --about <pipeline id> <score id>
sqlite3 -box $ML_LAB_ROOT/ml_lab.sqlite "..."
```

Three verbs. `lab note` records text under a tag about ids the log holds, and refuses one it does not. A module is a dotted name importable from the current directory or a `.py` path, resolved by its package so its own imports work; two `.py` paths that import under one module name are refused. The ledger root is `ML_LAB_ROOT` or `--root`; only `lab ingest` creates a ledger, and `lab run` against a root without one refuses with the resolved path. Also refused: a root that is not a directory, an unset `ML_LAB_ACTOR` (every verb), an ingest module without `dataset()`, `pipelines` or `evaluations` that is not a list (or, for `evaluations`, a function), and an id prefix matching several datasets, with the matches listed. With a list of evaluations each names its own dataset, so `--dataset` selects nothing and refuses an evaluation declared on another dataset. Every write carries the actor. Extra `lab ingest` arguments reach `dataset(ledger, *args)` as strings.

Reads are SQL over the views. Five to start from:

```sql
-- how each pipeline did; rank 1 is best by direction
SELECT name, actor, metric, direction, rank, fold_mean, fold_std, n_folds, pooled FROM board
WHERE source = 'toy' AND evaluation_name = 'validation' ORDER BY metric, rank;

-- every pipeline against one reference; delta_mean is name minus reference
SELECT name, delta_mean, delta_std, t, wins, n_folds, pooled_delta FROM head_to_head
WHERE source = 'toy' AND reference_name = 'ridge' AND metric = 'mse';

-- one pair fold by fold
SELECT fold, label, value, reference_value, delta, win FROM pair_fold
WHERE name = 'ridge_shrunk' AND reference_name = 'ridge' AND metric = 'mse' ORDER BY fold;

-- what failed, and in which run
SELECT p.name, x.error, x.run, x.at FROM event_failure x JOIN event_pipeline p ON p.id = x.pipeline;

-- what each scored pipeline cost to fit
SELECT l.name, COUNT(*) AS fits, SUM(sf.duration_s) AS seconds FROM score_latest l
JOIN score_fit sf ON sf.score = l.score GROUP BY l.score ORDER BY seconds DESC;
```

## Later

| item | reopener |
|---|---|
| decisions: a baseline per evaluation, promote and reject on a score, a board with Pareto verdict and relative deltas, history | when reading the SQL by hand stops being how the evaluations are judged. Design kept: a score is content-addressed by its prediction ids, so a decision pins to content and new content needs a new decision; the baseline is the last promote; nothing is deleted, a retraction is a new decision. |
| ordering rule for incomparable sets | when reading deltas by hand costs more than a rule hides; a band makes dominance intransitive, so a rule needs a seating story |
| staged scoring with recorded gates | when a full simulation is expensive enough that screening must be recorded; until then two evaluations do it. The confirmation range is the first stage that is recorded: explore on the rows before it, confirm once on it, test once on the tail |
| one fit scored under several settings in one evaluation, inner selection steps, heads | when a sweep over `params` must be one evaluation. A hyperparameter picked on the metric inside `fit` is under the memo (the fit id covers the candidates in its params and the scorer's code keys when the fit imports it) and its per-fold choice and inner scores are recorded by returning `Fitted(model, facts)`; `splits.inner_split` cuts the inner validation range with the embargo and reveal lags applied, though nothing probes what `fit` does with it |
| a dataset declared as another plus an auxiliary head, with scores paired across the two on the rows they share | when the auxiliary head (`record(auxiliary_rows=n)`, the rows a fit may learn from and no evaluation scores) serves more than one study; today the head's dataset repeats the judged rows byte for byte under a new id, and a paired comparison of one pipeline with and without the head is a hand-written join of `score_fold` on fold index |
| `Final()` split for the production fit; deploy, bundle, refresh seating | a model goes to production from the log |
| materialized projections, typed payloads | when a view read passes a second, or the payload shapes stop moving |
| remote executors, agent journal, lineage export, a blob remote | when a run leaves the laptop |
| `lab merge` | a second machine |
| fit ids keyed by the visible prefix so a re-ingest keeps fits, and pairing across re-ingests | next PR; today a re-ingest refits everything |
| timezone-aware clocks and ingest order | next PR |
