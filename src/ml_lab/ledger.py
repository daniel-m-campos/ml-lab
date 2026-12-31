"""The ledger: one append-only SQLite table of events, SQL views over it, and a blob
store.

Every write is an insert with a global ``seq``, an actor and a host. Objects carry
content ids, runs and failures carry ULIDs, so two ledgers merge by id. Blobs live under
their sha256. The views: ``board`` and ``head_to_head`` for reading; ``pair_fold``,
the per-fold pairs ``head_to_head`` aggregates; ``event_dataset`` to
``event_failure``, one per event type; ``score_fold``, ``score_aggregate``,
``score_latest`` and ``score_fit`` as building blocks.

Examples
--------
>>> ledger = Ledger("/tmp/ml-lab-example")  # doctest: +SKIP
>>> ledger.append("pipeline_declared", "p1", "p1", {"name": "r"})  # doctest: +SKIP
'abc'
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import pathlib
import platform
import re
import sqlite3
import time
from collections.abc import Sequence
from typing import Any, Final

from ml_lab import identity
from ml_lab.identity import Refused

SCHEMA_VERSION = 18
VIEWS_VERSION = 1
"""The read contract's version: moves when a documented view column is renamed or
removed, never when one is added; ``SELECT * FROM ml_lab`` reports both."""
ACTOR_ENV = "ML_LAB_ACTOR"
BUSY_TIMEOUT_S = 5.0


class Event:
    """Event types."""

    DATASET: Final = "dataset_recorded"
    PIPELINE: Final = "pipeline_declared"
    EVALUATION: Final = "evaluation_declared"
    RUN: Final = "run_started"
    FEATURES: Final = "features_computed"
    FIT: Final = "fit_computed"
    PREDICTIONS: Final = "predictions_computed"
    SCORE: Final = "score_recorded"
    FAILED: Final = "pipeline_failed"
    NOTE: Final = "note_recorded"
    FACTOR: Final = "factor_registered"
    STAGE: Final = "stage_registered"
    READ: Final = "read_recorded"


DDL = """
CREATE TABLE IF NOT EXISTS event (
  seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, type TEXT NOT NULL,
  stream TEXT NOT NULL,
  key TEXT NOT NULL, at REAL NOT NULL, actor TEXT NOT NULL, host TEXT NOT NULL,
  payload TEXT NOT NULL CHECK (json_valid(payload)));
CREATE INDEX IF NOT EXISTS event_stream ON event(stream, type, seq);
CREATE INDEX IF NOT EXISTS event_key ON event(type, key, seq);
CREATE UNIQUE INDEX IF NOT EXISTS event_test_score
  ON event(stream, json_extract(payload,'$.pipeline'))
  WHERE type='score_recorded' AND json_extract(payload,'$.test');
CREATE UNIQUE INDEX IF NOT EXISTS event_val_score
  ON event(stream, json_extract(payload,'$.pipeline'))
  WHERE type='score_recorded' AND json_extract(payload,'$.val');
"""

VIEWS = """
CREATE VIEW event_dataset AS SELECT seq, id, at, actor,
  json_extract(payload,'$.source') AS source,
  json_extract(payload,'$.window[0]') AS span_start,
  json_extract(payload,'$.window[1]') AS span_end,
  json_extract(payload,'$.recipe') AS recipe,
  json_extract(payload,'$.recipe.targets') AS targets,
  json_extract(payload,'$.recipe.params') AS params,
  json_extract(payload,'$.test_from') AS test_from,
  COALESCE(json_extract(payload,'$.external_rows'), 0) AS external_rows,
  json_extract(payload,'$.val_from') AS val_from,
  json_extract(payload,'$.rows') AS rows, json_extract(payload,'$.blob.sha') AS blob,
  json_extract(payload,'$.blob.format') AS format
FROM event WHERE type='dataset_recorded';

CREATE VIEW event_pipeline AS SELECT seq, key AS id, at, actor,
  json_extract(payload,'$.name') AS name, json_extract(payload,'$.params') AS params,
  json_extract(payload,'$.declaration') AS declaration,
  COALESCE(json_extract(payload,'$.fields'), json_extract(payload,'$.declaration'))
    AS fields
FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY key ORDER BY seq DESC) AS rn
      FROM event WHERE type='pipeline_declared') WHERE rn = 1;

CREATE VIEW pipeline_field AS SELECT p.id AS pipeline, p.name,
  replace(replace(substr(t.fullkey, 3), '"', ''), '.__function__', '') AS field,
  t.value AS value
FROM event_pipeline p, json_tree(p.fields) t
WHERE t.type NOT IN ('object', 'array', 'null')
  AND replace(t.fullkey, '"', '') <> '$.__type__';

CREATE VIEW event_evaluation AS SELECT seq, key AS id, at, actor,
  json_extract(payload,'$.name') AS name,
  json_extract(payload,'$.dataset') AS dataset,
  json_extract(payload,'$.metrics') AS directions,
  json_extract(payload,'$.declaration.scorer_params') AS scorer_params,
  json_extract(payload,'$.declaration.split') AS split,
  COALESCE(json_extract(payload,'$.declaration.test'), 0) AS test,
  COALESCE(json_extract(payload,'$.declaration.val'), 0) AS val,
  json_extract(payload,'$.declaration') AS declaration,
  json_extract(payload,'$.folds') AS folds
FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY key ORDER BY seq DESC) AS rn
      FROM event WHERE type='evaluation_declared') WHERE rn = 1;

CREATE VIEW event_run AS SELECT seq, id, at, actor, host, stream AS evaluation,
  json_extract(payload,'$.git.commit') AS code_commit,
  json_extract(payload,'$.git.dirty') AS dirty,
  json_extract(payload,'$.git.diff.sha') AS diff,
  json_extract(payload,'$.resolution.path') AS resolution,
  json_extract(payload,'$.resolution.sha') AS resolution_sha,
  json_extract(payload,'$.editable') AS editable,
  json_extract(payload,'$.pipelines') AS pipelines,
  json_extract(payload,'$.host.gpu') AS gpu,
  json_extract(payload,'$.host.cuda') AS cuda
FROM event WHERE type='run_started';

CREATE VIEW run_pipeline AS SELECT r.seq, r.id AS run, r.stream AS evaluation,
  json_extract(p.value,'$.id') AS pipeline, json_extract(p.value,'$.name') AS name
FROM event r, json_each(r.payload,'$.pipelines') p WHERE r.type='run_started';

CREATE VIEW pipeline_current AS WITH newest AS MATERIALIZED (
  SELECT evaluation, name, MAX(seq) AS seq FROM run_pipeline GROUP BY evaluation, name)
SELECT r.evaluation, r.name, r.pipeline, r.run, r.seq FROM run_pipeline r
JOIN newest n ON n.evaluation = r.evaluation AND n.name = r.name AND n.seq = r.seq;

CREATE VIEW evaluation_current AS WITH named AS (
  SELECT json_extract(payload,'$.dataset') AS dataset,
    json_extract(payload,'$.name') AS name, key AS evaluation, seq FROM event
  WHERE type='evaluation_declared'
  UNION ALL
  SELECT json_extract(d.payload,'$.dataset'), json_extract(d.payload,'$.name'),
    r.stream, r.seq FROM event r
  JOIN event d ON d.type='evaluation_declared' AND d.key = r.stream
  WHERE r.type='run_started')
SELECT dataset, name, evaluation, seq FROM (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY dataset, name ORDER BY seq DESC) AS rn
  FROM named)
WHERE rn = 1 AND name <> '';

CREATE VIEW event_feature AS SELECT seq, id, at, actor, host, stream AS dataset,
  json_extract(payload,'$.pipeline') AS pipeline, json_extract(payload,'$.run') AS run,
  json_extract(payload,'$.columns') AS columns,
  json_extract(payload,'$.columns_id') AS columns_id,
  json_extract(payload,'$.import_shas') AS import_shas,
  json_extract(payload,'$.code_keys') AS code_keys,
  json_extract(payload,'$.probe_rows') AS probe_rows,
  json_extract(payload,'$.blob.sha') AS blob,
  json_extract(payload,'$.duration_s') AS duration_s
FROM event WHERE type='features_computed';

CREATE VIEW event_fit AS SELECT seq, id, at, actor, host, stream AS dataset,
  json_extract(payload,'$.pipeline') AS pipeline, json_extract(payload,'$.run') AS run,
  json_extract(payload,'$.train') AS train, json_extract(payload,'$.label') AS label,
  json_extract(payload,'$.env_lock') AS env_lock,
  json_extract(payload,'$.import_shas') AS import_shas,
  json_extract(payload,'$.code_keys') AS code_keys,
  json_extract(payload,'$.features') AS features,
  json_extract(payload,'$.model.sha') AS model,
  json_extract(payload,'$.model.format') AS format,
  json_extract(payload,'$.model.portable') AS portable,
  json_extract(payload,'$.duration_s') AS duration_s,
  json_extract(payload,'$.facts') AS facts
FROM event WHERE type='fit_computed';

CREATE VIEW fit_prepared AS SELECT f.id AS fit, f.stream AS dataset,
  json_extract(f.payload,'$.pipeline') AS pipeline,
  json_extract(f.payload,'$.label') AS label,
  json_extract(p.value,'$.id') AS prepared,
  json_extract(p.value,'$.name') AS name,
  json_extract(p.value,'$.function') AS function,
  json_extract(p.value,'$.scope') AS scope,
  json_extract(p.value,'$.rows') AS rows,
  (SELECT MIN(json_extract(r.value,'$[0]')) FROM json_each(p.value,'$.rows') r)
    AS range_start,
  (SELECT MAX(json_extract(r.value,'$[1]')) FROM json_each(p.value,'$.rows') r)
    AS range_end,
  (SELECT MAX(json_extract(t.value,'$[1]')) FROM json_each(f.payload,'$.train') t)
    AS train_end,
  (SELECT MAX(json_extract(r.value,'$[1]')) FROM json_each(p.value,'$.rows') r)
    > (SELECT MAX(json_extract(t.value,'$[1]')) FROM json_each(f.payload,'$.train') t)
    AS looks_ahead,
  json_extract(p.value,'$.outside') AS outside,
  json_extract(p.value,'$.reads_target') AS reads_target
FROM event f, json_each(f.payload,'$.prepared') p WHERE f.type='fit_computed';

CREATE VIEW event_prediction AS SELECT seq, id, at, stream AS dataset,
  json_extract(payload,'$.fit') AS fit,
  json_extract(payload,'$.range[0]') AS range_start,
  json_extract(payload,'$.range[1]') AS range_end,
  json_extract(payload,'$.fold') AS fold,
  json_extract(payload,'$.blob.sha') AS blob, json_extract(payload,'$.raw') AS raw,
  json_extract(payload,'$.predict_config') AS predict_config,
  json_extract(payload,'$.postprocess') AS postprocess
FROM event WHERE type='predictions_computed';

CREATE VIEW event_score AS SELECT seq, id, at, actor, stream AS evaluation,
  (SELECT json_extract(v.payload,'$.dataset') FROM event v
   WHERE v.type='evaluation_declared' AND v.key = event.stream LIMIT 1) AS dataset,
  json_extract(payload,'$.pipeline') AS pipeline, json_extract(payload,'$.run') AS run,
  json_extract(payload,'$.scorer_code') AS scorer_code
FROM event WHERE type='score_recorded';

CREATE VIEW score_fold AS SELECT e.id AS score, e.stream AS evaluation,
  json_extract(e.payload,'$.pipeline') AS pipeline,
  json_extract(f.value,'$.fold') AS fold,
  json_extract(f.value,'$.label') AS label,
  m.key AS metric, m.value AS value,
  json_extract(e.payload,'$.directions."' || m.key || '"') AS direction,
  json_extract(e.payload,'$.scorer_code') AS scorer_code
FROM event e, json_each(e.payload,'$.folds') f, json_each(f.value,'$.metrics') m
WHERE e.type='score_recorded';

CREATE VIEW score_aggregate AS SELECT e.id AS score,
  e.stream AS evaluation,
  json_extract(e.payload,'$.pipeline') AS pipeline,
  m.key AS metric,
  json_extract(e.payload,'$.directions."' || m.key || '"') AS direction,
  m.value AS pooled, f.n_folds, f.fold_mean,
  CASE WHEN f.n_folds > 1 THEN sqrt(f.ss / (f.n_folds - 1)) END AS fold_std,
  json_extract(e.payload,'$.series.sha') AS series,
  json_extract(e.payload,'$.series.fold_rows') AS fold_rows
FROM event e, json_each(e.payload,'$.aggregate') m
JOIN (SELECT score, metric, COUNT(value) AS n_folds, AVG(value) AS fold_mean,
             SUM((value - mean) * (value - mean)) AS ss
      FROM (SELECT *, AVG(value) OVER (PARTITION BY score, metric) AS mean
            FROM score_fold)
      GROUP BY score, metric) f
  ON f.score = e.id AND f.metric = m.key
WHERE e.type='score_recorded';

CREATE VIEW score_latest AS WITH c AS MATERIALIZED (
  SELECT DISTINCT evaluation, pipeline FROM pipeline_current),
v AS MATERIALIZED (SELECT evaluation FROM evaluation_current),
x AS MATERIALIZED (SELECT json_each.value AS pipeline, MAX(n.seq) AS seq
  FROM event n, json_each(n.payload,'$.about')
  WHERE n.type='note_recorded' AND n.key='retract' GROUP BY 1)
SELECT l.evaluation, e.name AS evaluation_name,
  l.pipeline, p.name, e.dataset, d.source, l.actor, l.score, l.run, l.seq, l.at,
  CASE WHEN c.pipeline IS NOT NULL AND (e.name = '' OR v.evaluation IS NOT NULL)
    AND (x.seq IS NULL OR x.seq < l.seq) THEN 1 ELSE 0 END AS current
FROM (SELECT evaluation, pipeline, actor, id AS score, run, seq, at,
        ROW_NUMBER() OVER (PARTITION BY evaluation, pipeline ORDER BY seq DESC) AS rn
      FROM event_score) l
JOIN event_pipeline p ON p.id = l.pipeline
JOIN event_evaluation e ON e.id = l.evaluation
JOIN event_dataset d ON d.id = e.dataset
LEFT JOIN c ON c.evaluation = l.evaluation AND c.pipeline = l.pipeline
LEFT JOIN v ON v.evaluation = l.evaluation
LEFT JOIN x ON x.pipeline = l.pipeline
WHERE l.rn = 1;

CREATE VIEW score_fit AS WITH RECURSIVE
preds(score, evaluation, pipeline, prediction) AS (
  SELECT s.id, s.stream, json_extract(s.payload,'$.pipeline'), p.value
  FROM event s, json_each(s.payload,'$.predictions') p WHERE s.type='score_recorded'
  UNION
  SELECT pp.score, pp.evaluation, pp.pipeline, m.value
  FROM preds pp
  JOIN event pr ON pr.type='predictions_computed' AND pr.id = pp.prediction,
  json_each(pr.payload,'$.members') m),
stands_on(score, evaluation, pipeline, fit) AS (
  SELECT pp.score, pp.evaluation, pp.pipeline, json_extract(pr.payload,'$.fit')
  FROM preds pp
  JOIN event pr ON pr.type='predictions_computed' AND pr.id = pp.prediction
  UNION
  SELECT so.score, so.evaluation, so.pipeline, m.value
  FROM stands_on so
  JOIN event f ON f.type='fit_computed' AND f.id = so.fit,
  json_each(f.payload,'$.members') m
)
SELECT DISTINCT so.score, so.evaluation, so.pipeline, f.id AS fit,
  json_extract(f.payload,'$.pipeline') AS fit_pipeline,
  json_extract(f.payload,'$.run') AS run,
  json_extract(f.payload,'$.label') AS label,
  json_extract(f.payload,'$.duration_s') AS duration_s
FROM stands_on so JOIN event f ON f.type='fit_computed' AND f.id = so.fit;

CREATE VIEW score_host AS SELECT sf.score, COUNT(DISTINCT f.host) AS hosts,
  MIN(f.host) AS host
FROM score_fit sf JOIN event f ON f.id = sf.fit GROUP BY sf.score;

CREATE VIEW board AS SELECT source, evaluation_name, name, actor, metric, direction,
  CASE WHEN direction IN ('max', 'min') AND fold_mean IS NOT NULL
    THEN RANK() OVER (PARTITION BY evaluation, metric
    ORDER BY CASE direction WHEN 'max' THEN -fold_mean ELSE fold_mean END
      NULLS LAST) END AS rank,
  fold_mean, fold_std, n_folds, pooled, current, evaluation, pipeline, score, run, seq
FROM (SELECT l.source, l.evaluation_name, l.name, l.actor, a.metric,
  FIRST_VALUE(a.direction) OVER (PARTITION BY l.evaluation, a.metric
    ORDER BY l.seq DESC) AS direction,
  a.fold_mean, a.fold_std, a.n_folds, a.pooled, l.current,
  l.evaluation, l.pipeline, l.score, l.run, l.seq
FROM score_latest l JOIN score_aggregate a ON a.score = l.score);

CREATE VIEW pair_fold AS WITH f AS MATERIALIZED (
  SELECT l.evaluation, l.evaluation_name, l.source, l.actor, l.pipeline, l.name,
    l.score, l.current, s.fold, s.label, s.metric, s.value,
    FIRST_VALUE(s.direction) OVER (PARTITION BY l.evaluation, s.metric
      ORDER BY l.seq DESC) AS direction
  FROM score_latest l JOIN score_fold s ON s.score = l.score)
SELECT a.evaluation, a.evaluation_name, a.source, a.actor, a.metric, a.fold, a.label,
  a.pipeline, a.name, b.pipeline AS reference, b.name AS reference_name,
  a.value, b.value AS reference_value, a.value - b.value AS delta,
  CASE a.direction WHEN 'max' THEN a.value > b.value
      WHEN 'min' THEN a.value < b.value END AS win,
  a.current, b.current AS reference_current,
  a.score, b.score AS reference_score
FROM f a JOIN f b ON b.evaluation = a.evaluation AND b.pipeline <> a.pipeline
  AND b.fold = a.fold AND b.metric = a.metric;

CREATE VIEW head_to_head AS WITH hosts AS MATERIALIZED (SELECT * FROM score_host),
d AS (
  SELECT *, AVG(delta) OVER (PARTITION BY score, reference_score, metric) AS mean
  FROM pair_fold),
h AS (SELECT evaluation, evaluation_name, source, actor, metric, pipeline, name,
  score, reference, reference_name, reference_score, current, reference_current,
  COUNT(delta) AS n_folds, AVG(delta) AS delta_mean,
  CASE WHEN COUNT(delta) > 1
       THEN sqrt(SUM((delta - mean) * (delta - mean)) / (COUNT(delta) - 1))
  END AS delta_std,
  SUM(win) AS wins
FROM d GROUP BY score, reference_score, metric)
SELECT h.*,
  json_extract(a.payload,'$.aggregate."' || h.metric || '"')
    - json_extract(b.payload,'$.aggregate."' || h.metric || '"') AS pooled_delta,
  delta_mean * sqrt(n_folds) / delta_std AS t,
  CASE WHEN COALESCE(ha.hosts, 1) > 1 OR COALESCE(hb.hosts, 1) > 1
    OR ha.host <> hb.host THEN 1 ELSE 0 END AS mixed_hosts
FROM h JOIN event a ON a.id = h.score JOIN event b ON b.id = h.reference_score
LEFT JOIN hosts ha ON ha.score = h.score
LEFT JOIN hosts hb ON hb.score = h.reference_score;

CREATE VIEW event_note AS SELECT seq, id, at, actor, key AS tag,
  json_extract(payload,'$.text') AS text, json_extract(payload,'$.about') AS about
FROM event WHERE type='note_recorded';

CREATE VIEW note_about AS SELECT n.seq, n.id AS note, n.at, n.actor, n.tag, n.text,
  a.value AS about
FROM event_note n, json_each(n.about) a;

CREATE VIEW event_factor AS SELECT seq, id, at, actor, stream AS backbone,
  key AS name, json_extract(payload,'$.status') AS status,
  json_extract(payload,'$.numeric') AS numeric,
  json_extract(payload,'$.whole') AS whole,
  json_extract(payload,'$.scorer') AS scorer,
  json_extract(payload,'$.stage') AS stage,
  json_extract(payload,'$.tried') AS tried,
  json_extract(payload,'$.fields') AS fields,
  json_extract(payload,'$.reference') AS reference,
  json_extract(payload,'$.levels') AS levels,
  json_extract(payload,'$.because') AS because,
  json_extract(payload,'$.text') AS text
FROM event WHERE type='factor_registered';

CREATE VIEW factor_current AS SELECT f.* FROM event_factor f
WHERE f.seq = (SELECT MAX(g.seq) FROM event_factor g
  WHERE g.backbone = f.backbone AND g.name = f.name);

CREATE VIEW event_stage AS SELECT seq, id, at, actor, stream AS backbone,
  json_extract(payload,'$.evaluation') AS evaluation,
  key AS name, json_extract(payload,'$.question') AS question,
  json_extract(payload,'$.reference') AS reference,
  json_extract(payload,'$.deciding') AS deciding,
  json_extract(payload,'$.rule') AS rule,
  json_extract(payload,'$.terms') AS terms,
  json_extract(payload,'$.design.resolution') AS resolution,
  json_extract(payload,'$.design.generators') AS generators,
  json_extract(payload,'$.design.mains') AS mains,
  json_extract(payload,'$.design.pairs') AS pairs,
  json_array_length(payload,'$.treatments') AS treatments,
  json_extract(payload,'$.anchors') AS anchors,
  json_extract(payload,'$.power') AS power,
  json_extract(payload,'$.exploratory') AS exploratory,
  json_extract(payload,'$.explored') AS explored
FROM event WHERE type='stage_registered';

CREATE VIEW stage_treatment AS SELECT b.id AS stage, b.key AS stage_name,
  b.stream AS backbone, COALESCE(json_extract(r.value,'$.evaluation'),
    json_extract(b.payload,'$.evaluation')) AS evaluation,
  json_extract(r.value,'$.row') AS treatment,
  json_extract(r.value,'$.name') AS treatment_name, s.key AS seed, s.value AS pipeline,
  json_extract(r.value,'$.carried') AS carried,
  json_extract(r.value,'$.levels') AS levels,
  json_extract(r.value,'$.said') AS said
FROM event b, json_each(b.payload,'$.treatments') r, json_each(r.value,'$.seeds') s
WHERE b.type='stage_registered' AND b.seq = (SELECT MAX(c.seq) FROM event c
  WHERE c.type='stage_registered' AND c.stream = b.stream AND c.key = b.key);

CREATE VIEW response_table AS SELECT r.backbone, r.evaluation, r.stage, r.stage_name,
  r.treatment, r.treatment_name,
  r.seed, r.pipeline, r.carried, r.levels, r.said, f.fold, f.label AS window,
  f.metric, f.value, f.scorer_code
FROM stage_treatment r
JOIN score_latest l ON l.evaluation = r.evaluation AND l.pipeline = r.pipeline
JOIN score_fold f ON f.score = l.score;

CREATE VIEW event_read AS SELECT seq, id, at, actor, stream AS backbone,
  json_extract(payload,'$.evaluation') AS evaluation,
  key AS stage_name, json_extract(payload,'$.stage') AS stage,
  json_extract(payload,'$.kind') AS kind,
  json_extract(payload,'$.outcome') AS outcome,
  json_extract(payload,'$.bar') AS bar,
  json_extract(payload,'$.looks') AS looks,
  json_extract(payload,'$.false_expected') AS false_expected,
  json_extract(payload,'$.deciding') AS deciding,
  json_extract(payload,'$.read.statistic') AS statistic,
  json_extract(payload,'$.read.share') AS share,
  json_extract(payload,'$.read.predicted') AS predicted,
  json_extract(payload,'$.read.chosen') AS chosen,
  json_extract(payload,'$.levels') AS levels,
  json_extract(payload,'$.treatment') AS treatment,
  json_extract(payload,'$.scorer_code') AS scorer_code,
  json_extract(payload,'$.exploratory') AS exploratory,
  json_extract(payload,'$.reads') AS reads
FROM event WHERE type='read_recorded';

CREATE VIEW event_failure AS SELECT seq, id, at, actor, host,
  stream AS evaluation,
  key AS pipeline, json_extract(payload,'$.run') AS run,
  json_extract(payload,'$.error') AS error
FROM event WHERE type='pipeline_failed' AND NOT EXISTS (
  SELECT 1 FROM event s WHERE s.type='score_recorded' AND s.stream = event.stream
    AND json_extract(s.payload,'$.pipeline') = event.key AND s.seq > event.seq);
"""


class Ledger:
    """One event table plus a content-addressed blob store under a root directory."""

    def __init__(self, root: str | pathlib.Path):
        self.root = pathlib.Path(root)
        self.blobs = self.root / "blobs" / "sha256"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(
            self.root / "ml_lab.sqlite", timeout=BUSY_TIMEOUT_S, isolation_level=None
        )
        self._db.row_factory = sqlite3.Row
        _wal(self._db)
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, SCHEMA_VERSION):
            raise Refused(
                f"ledger schema {version}, this build is {SCHEMA_VERSION}; the log is "
                "a cache of code plus data, delete the root and rerun"
            )
        views = self._db.execute("SELECT name FROM sqlite_master WHERE type='view'")
        shipped = VIEWS + _meta_view()
        names = {n for (n,) in views.fetchall()} | set(
            re.findall(r"VIEW (\w+)", shipped)
        )
        drops = "".join(f"DROP VIEW IF EXISTS {n};" for n in sorted(names))
        self._db.executescript(
            f"BEGIN IMMEDIATE; {DDL} {drops} {shipped} "
            f"PRAGMA user_version={SCHEMA_VERSION}; COMMIT;"
        )

    def __repr__(self) -> str:
        return f"Ledger({self.root})"

    # Events ---------------------------------------------------------------------------

    def append(
        self,
        type: str,
        stream: str,
        key: str,
        payload: dict[str, Any],
        *,
        id: str | None = None,
    ) -> str:
        """Insert one event and return its id; an existing id writes nothing. A
        non-finite float is stored as JSON null.
        """
        event_id = id or identity.ulid()
        text = json.dumps(payload, default=identity.canonical)
        if "NaN" in text or "Infinity" in text:
            text = json.dumps(json.loads(text, parse_constant=lambda c: None))
        self._db.execute(
            "INSERT INTO event (id, type, stream, key, at, actor, host, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
            (
                event_id,
                type,
                stream,
                key,
                time.time(),
                actor(),
                platform.node(),
                text,
            ),
        )
        return event_id

    def events(
        self,
        type: str | None = None,
        stream: str | None = None,
        key: str | None = None,
    ) -> list[dict[str, Any]]:
        """Events in seq order, filtered by any of type, stream and key."""
        clauses, params = [], []
        for column, value in (("type", type), ("stream", stream), ("key", key)):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return [
            _event(r)
            for r in self.sql(f"SELECT * FROM event {where} ORDER BY seq", params)
        ]

    def latest(self, type: str, key: str) -> dict[str, Any] | None:
        """The newest event of a type under a key, or None."""
        rows = self.events(type=type, key=key)
        return rows[-1] if rows else None

    def event(self, type: str, key: str) -> dict[str, Any]:
        """The newest event of a type under a key, which the log must hold."""
        found = self.latest(type, key)
        if found is None:
            raise Refused(f"no {type} event under {key} in {self.root.resolve()}")
        return found

    def sql(self, query: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        """Rows of any query or view as dicts."""
        return [dict(r) for r in self._db.execute(query, params).fetchall()]

    # Blobs ----------------------------------------------------------------------------

    def put_blob(self, payload: bytes) -> str:
        """Store bytes under their sha256 atomically; returns the sha."""
        sha = identity.bytes_hash(payload)
        path = self.blobs / sha
        if path.exists():
            return sha
        tmp = self.blobs / f".tmp-{identity.ulid()}"
        with open(tmp, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        return sha

    def get_blob(self, sha: str) -> bytes:
        return (self.blobs / sha).read_bytes()


def note(
    ledger: Ledger, text: str, *, about: Sequence[str] = (), tag: str = "note"
) -> str:
    """Record a note: an idea, a decision, a final refit, about ids in the log.

    A note is a record, not a verdict, and nothing reads it but ``event_note``.

    Parameters
    ----------
    ledger : Ledger
        Where the note is recorded.
    text : str
        The note.
    about : Sequence[str], optional
        Full ids of datasets, pipelines, evaluations, runs or scores the note is
        about, as ``lab`` prints them; each must be in the log.
    tag : str, optional
        The note's kind: lowercase letters, digits, ``_`` or ``-``.

    Returns
    -------
    str
        The note's event id.

    Raises
    ------
    Refused
        When the text is blank, the tag is malformed, or an id is not in the log.
    """
    if not text.strip():
        raise Refused("a note needs text")
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", tag):
        raise Refused(f"tag {tag!r}: lowercase letters, digits, _ or -")
    unknown = [i for i in about if not ledger.sql(_ABOUT, (i, i))]
    if unknown:
        raise Refused(
            f"ids {unknown} are not in {ledger.root.resolve()}; a note is about "
            "ids the log holds, as lab prints them"
        )
    return ledger.append(
        Event.NOTE, "", tag, {"text": text, "about": list(about), "tag": tag}
    )


_ABOUT = (
    "SELECT 1 FROM event WHERE id = ? OR (type IN ('pipeline_declared', "
    "'evaluation_declared') AND key = ?) LIMIT 1"
)
"""An id the log holds: any event's id, or a pipeline or evaluation id, whose
events are keyed by it."""


def actor() -> str:
    """Who is writing: ``ML_LAB_ACTOR``, refused when unset."""
    if not os.environ.get(ACTOR_ENV):
        raise Refused(
            f"set {ACTOR_ENV} to the person or agent writing; the ledger keeps one "
            "log for many writers"
        )
    return os.environ[ACTOR_ENV]


def _meta_view() -> str:
    """The one-row ``ml_lab`` view a reader asserts on: the schema and view versions
    and the tool's version.
    """
    version = importlib.metadata.version("ml-lab")
    return (
        f"CREATE VIEW ml_lab AS SELECT {SCHEMA_VERSION} AS schema, "
        f"{VIEWS_VERSION} AS views, '{version}' AS version;"
    )


def _wal(db: sqlite3.Connection):
    """Switch to WAL, retrying for the busy timeout: the switch needs an exclusive
    lock, and SQLite refuses it at once, without waiting, while another connection
    holds a write lock, as when several processes open a new ledger together.
    """
    deadline = time.monotonic() + BUSY_TIMEOUT_S
    while True:
        try:
            db.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.01)


def _event(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["payload"] = json.loads(out["payload"])
    return out
