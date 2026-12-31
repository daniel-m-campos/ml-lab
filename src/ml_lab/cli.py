"""``lab``: the command line over the log; reading is SQL over the views.

Declarations are plain module attributes, so a project may organize them freely: one
script, or ``dataset.py`` + ``functions.py`` + ``experiment.py``, or a file per idea.
``lab ingest`` calls ``dataset(ledger, *args)`` from a module, the extra arguments as
strings, and prints the id it returns. ``lab run`` takes one or
more modules, reads ``pipelines`` (a list of ``Pipeline``) from each and
``evaluations`` (a list of ``Evaluation``, or a function of the dataset id returning
one) from exactly one of them, so a file an agent wrote holding only new pipelines
runs beside the project's declarations; every pipeline is scored under every
evaluation. The code root the memo hashes from is the git root of the module that
declares the evaluations, and both verbs refuse a module outside a git repository; the
modules themselves join no id, so adding a pipeline to
one refits nothing else. A module is a dotted name importable from the current
directory or a ``.py`` path, imported without writing bytecode. The dataset defaults
to the newest one recorded when the ledger holds one source. The ledger root comes
from ``--root``, before or after the verb, or ``ML_LAB_ROOT`` (default ``.ml-lab``);
only ``lab ingest`` creates one, and ``lab run`` refuses a root without a ledger. The
actor comes from ``ML_LAB_ACTOR``; every verb refuses it unset.

A module that exposes ``stage``, an ``ml_lab.stages.Stage``, is a registered design:
``lab register`` records it before its treatments are scored and prints its design and
power statement, ``lab run`` fits its pipelines under its evaluation without the
module listing them, and ``lab read`` reads it once, fits the nominated treatment
when the design did not run it, scores the reference and that treatment on any
windows appended since, and prints the report. ``lab read`` again prints the
recorded read; it is not another look.

Examples
--------
$ export ML_LAB_ROOT=$PWD/ledger ML_LAB_ACTOR=daniel
$ lab ingest project/dataset.py 20
$ lab run project/experiment.py
$ lab run project/experiment.py ideas/agent7.py --dry-run
$ sqlite3 -box $ML_LAB_ROOT/ml_lab.sqlite "SELECT * FROM board"
$ lab register project/screen.py && lab run project/screen.py
$ lab read project/screen.py --report project/screen.html
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import pathlib
import sys
from collections.abc import Iterable
from typing import Any, cast

from ml_lab import analytics, dataset, identity, reads, reports, runs, stages
from ml_lab.experiment import Evaluation, Pipeline
from ml_lab.ledger import Event, Ledger, Refused, actor, note
from ml_lab.stages import Stage

DEFAULT_ROOT = ".ml-lab"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lab")
    parser.add_argument("--root", default=os.environ.get("ML_LAB_ROOT", DEFAULT_ROOT))
    rooted = argparse.ArgumentParser(add_help=False)
    rooted.add_argument("--root", default=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "ingest",
        parents=[rooted],
        help="call the module's dataset(ledger, *args); prints the id",
    )
    p.add_argument("module", help="module name or .py path exposing dataset()")
    p.add_argument("args", nargs="*")
    p.set_defaults(handler=_ingest)

    p = sub.add_parser(
        "run", parents=[rooted], help="fit, predict and score every declared pipeline"
    )
    p.add_argument(
        "experiments", nargs="+", help="modules or .py paths exposing pipelines"
    )
    p.add_argument(
        "--dataset",
        help="dataset id prefix or source name; default: the newest, when the ledger "
        "holds one source",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="write nothing; say what a run would compute and why, computing and "
        "probing a new feature set on its first span so its ids are real",
    )
    p.add_argument(
        "--reference",
        help="a pipeline name or id prefix among those run; each evaluation's "
        "summary then adds the paired t and wins against it",
    )
    p.set_defaults(handler=_run)

    p = sub.add_parser(
        "note", parents=[rooted], help="record an idea, decision or step as a note"
    )
    p.add_argument("text")
    p.add_argument(
        "--about",
        nargs="*",
        default=[],
        help="ids the note is about, as lab run prints",
    )
    p.add_argument(
        "--tag", default="note", help="its kind: note, idea, decision, refit"
    )
    p.set_defaults(handler=_note)

    p = sub.add_parser(
        "register",
        parents=[rooted],
        help="record a stage before it is scored; prints its design and power",
    )
    p.add_argument("module", help="module name or .py path exposing stage")
    p.set_defaults(handler=_register)

    p = sub.add_parser(
        "read",
        parents=[rooted],
        help="read a registered stage once, fit what it nominates, print the report",
    )
    p.add_argument("module", help="module name or .py path exposing stage")
    p.add_argument(
        "--report",
        action="append",
        default=[],
        help="also write the report to this path: .html for the page, else markdown",
    )
    p.add_argument(
        "--earlier",
        help="module of an earlier read stage, to compare shared factors with",
    )
    p.add_argument(
        "--uneven",
        action="store_true",
        help="read the stage on the scores it has, when a fit cannot be had",
    )
    p.add_argument(
        "--chunks",
        type=int,
        default=1,
        help="chunks each window is cut into for the mixed model",
    )
    p.set_defaults(handler=_read)

    args = parser.parse_args(argv)
    root = pathlib.Path(args.root)
    try:
        actor()
        if root.exists() and not root.is_dir():
            raise Refused(f"{root} is not a directory")
        if args.command != "ingest" and not (root / "ml_lab.sqlite").exists():
            raise Refused(
                f"no ledger at {root.resolve()}; set ML_LAB_ROOT or --root, or lab "
                "ingest to create one"
            )
        return args.handler(args, Ledger(root))
    except (Refused, KeyError, ImportError, SyntaxError) as refused:
        print(f"lab {args.command}: {refused}", file=sys.stderr)
        return 1


# Handlers =============================================================================


def _ingest(args: argparse.Namespace, ledger: Ledger) -> int:
    module = _load(args.module)
    ingest = getattr(module, "dataset", None)
    if ingest is None:
        raise Refused(f"{args.module} declares no dataset(ledger, *args)")
    _code_root(module)
    print(ingest(ledger, *args.args))
    return 0


def _note(args: argparse.Namespace, ledger: Ledger) -> int:
    """Print the id of the note recorded."""
    print(note(ledger, args.text, about=args.about, tag=args.tag))
    return 0


def _register(args: argparse.Namespace, ledger: Ledger) -> int:
    """Register the module's stage and print what it committed to."""
    module = _load(args.module)
    stage = _stage(module, args.module)
    _code_root(module)
    print(f"stage {stages.register(ledger, stage)} {stage.name}")
    print(stage.layout.markdown())
    print()
    print(reads.power_markdown(stages.power_statement(ledger, stage)))
    listed = stages.registration(ledger, stage)
    power = listed["power"]
    print(
        f"\nfor a spread of {power['spread']:.4g}, a persistence of "
        f"{power['persistence']:.2f} and a correlation of "
        f"{power['correlation']:.2f} between factors"
        + (f", carried from {power['carried']}" if power["carried"] else "")
    )
    if power["pessimistic"] is not None:
        worse = power["pessimistic"]
        print(
            f"\nno read has measured the {' or the '.join(power['assumed'])}; at "
            f"{worse['persistence']:.2f} and {worse['correlation']:.2f} the table "
            "reads:\n"
        )
        print(reads.power_markdown([reads.Power(**row) for row in worse["table"]]))
    fresh = sum(not held["carried"] for held in listed["treatments"])
    print(
        f"\n{len(stage.pipelines)} pipelines: {fresh} new treatments of "
        f"{len(listed['treatments'])}, {len(listed['anchors'])} anchors to fit again. "
        f"Next: lab run {args.module}, then lab read {args.module}"
    )
    return 0


def _read(args: argparse.Namespace, ledger: Ledger) -> int:
    """Read the module's stage once and print its report."""
    module = _load(args.module)
    stage = _stage(module, args.module)
    root = _code_root(module)
    result = stages.recorded(ledger, stage)
    if result is None:
        result = stages.read(ledger, stage, uneven=args.uneven)
        print(f"read {stage.name}: {result.read.outcome}")
    else:
        print(f"{stage.name} was read already; printing the recorded read")
    cheap = not stage.exploratory or all(f.scorer for f in stage.factors)
    if any(result.read.chosen.values()) and cheap:
        _fit_nominated(ledger, stage, result, root)
    later = None if stage.exploratory else stages.forward(ledger, stage)
    if later is not None:
        print(f"forward read on {len(later.labels)} later windows")
    earlier = _stage(_load(args.earlier), args.earlier) if args.earlier else None
    found = reports.report(ledger, stage, earlier=earlier, chunks=args.chunks)
    print()
    print(found.markdown())
    for path in args.report:
        text = found.html() if path.endswith((".html", ".htm")) else found.markdown()
        pathlib.Path(path).write_text(text)
        print(f"wrote {path}")
    return 0


def _run(args: argparse.Namespace, ledger: Ledger) -> int:
    """Every evaluation in turn, one shared plan; a pipeline that fails in one is
    skipped in the rest of this run and named once at the end, since failures are
    not memoized and a rerun retries it.
    """
    pipelines, evaluations, modules = _experiments(args, ledger)
    reference = _reference(pipelines, args.reference)
    home = next(m for m in modules if _declared(m, "evaluations") is not None)
    root = _code_root(home)
    paired = _paired(home)
    if not args.dry_run:
        _refuse_fits(ledger, home, evaluations, root)
    failed: dict[str, str] = {}
    failed_ids: set[str] = set()
    planned: set[str] = set()
    total = runs.RunReport()
    for pipeline in pipelines:
        print(f"pipeline {pipeline.id} {pipeline.name}".rstrip())
    for evaluation in evaluations:
        print(f"evaluation {evaluation.id} {evaluation.name}".rstrip())
        live = [p for p in pipelines if p.id not in failed_ids]
        if paired is not None:
            under = {p.id for p in paired.under(evaluation)}
            live = [p for p in live if p.id in under]
        if pipelines and not live:
            print("skipped: every pipeline failed above")
            continue
        report = runs.run(
            ledger,
            live,
            evaluation,
            code_root=root,
            log=lambda line: print(line, flush=True),
            dry=args.dry_run,
            planned=planned,
        )
        for name, error in report.failed.items():
            print(f"lab run: {name} failed: {error}")
        failed |= report.failed
        failed_ids |= report.failed_ids
        for field in dataclasses.fields(runs.RunReport):
            value = getattr(report, field.name)
            if isinstance(value, int):
                vars(total)[field.name] += value
        if args.dry_run:
            print(f"dry run: would compute {_counts(report)}; reused {_reuse(report)}")
        elif not report.run:
            print(
                f"up to date: {report.scores_reused} scores; {report.features_reused} "
                f"feature sets, {report.fits_reused} fits and "
                f"{report.predictions_reused} predictions reused, nothing written"
            )
        else:
            print(f"run {report.run}: {_counts(report)}")
        if not args.dry_run:
            scored = [p for p in live if p.id not in report.failed_ids]
            for line in _summary(ledger, evaluation, scored, reference):
                print(line)
        if evaluation.val:
            print(_val_reads(ledger, evaluation))
    if len(evaluations) > 1:
        verb = "would compute" if args.dry_run else "computed"
        print(
            f"total over {len(evaluations)} evaluations: {verb} {_counts(total)}; "
            f"reused {_reuse(total)}"
        )
    if args.dry_run and total.features_computed:
        print(
            "dry run: a new feature set is computed and probed on its first span "
            "only, or taken from an earlier dry run; the full probes and those of "
            "predict and postprocess run only in the real run"
        )
    if failed:
        print(f"failed, skipped in later evaluations: {', '.join(failed)}")
    return 1 if failed else 0


# Private Functions ====================================================================


def _reference(pipelines: list[Pipeline], selector: str | None) -> Pipeline | None:
    """The pipeline ``--reference`` names, by name or id prefix, or None without one;
    one pipeline listed by several modules counts once.
    """
    if selector is None:
        return None
    found = list(
        {
            p.id: p for p in pipelines if selector in (p.name, p.id[: len(selector)])
        }.values()
    )
    if len(found) != 1:
        names = ", ".join(f"{p.id} {p.name}".rstrip() for p in pipelines)
        raise Refused(
            f"--reference {selector!r} matches {len(found)} of the pipelines run: "
            f"{names}"
        )
    return found[0]


def _summary(
    ledger: Ledger,
    evaluation: Evaluation,
    pipelines: list[Pipeline],
    reference: Pipeline | None,
) -> list[str]:
    """One line per scored pipeline and metric: the fold mean and spread from
    ``board``, the fit seconds the score stands on, against ``reference`` the paired
    delta with its spread, the t and the wins from ``head_to_head``, marked when the
    pair's fits ran on several hosts, then the smallest difference those folds
    would detect, and the fits' numeric facts as ranges.
    """
    if not pipelines:
        return []
    ids = [p.id for p in pipelines]
    marks = ", ".join("?" * len(ids))
    rows = ledger.sql(
        "SELECT metric, name, pipeline, score, fold_mean, fold_std, n_folds FROM board "
        f"WHERE evaluation = ? AND pipeline IN ({marks}) ORDER BY metric, rank, name",
        (evaluation.id, *ids),
    )
    scores = sorted({r["score"] for r in rows})
    score_marks = ", ".join("?" * len(scores))
    fits = ledger.sql(
        "SELECT sf.score, SUM(sf.duration_s) AS seconds, "
        "json_group_array(f.facts) AS facts FROM score_fit sf "
        f"JOIN event_fit f ON f.id = sf.fit WHERE sf.score IN ({score_marks}) "
        "GROUP BY sf.score",
        tuple(scores),
    )
    costs = {r["score"]: r for r in fits}
    paired: dict[tuple[str, str], dict[str, Any]] = {}
    if reference is not None:
        paired = {
            (r["metric"], r["pipeline"]): r
            for r in ledger.sql(
                "SELECT metric, pipeline, delta_mean, delta_std, t, wins, n_folds, "
                "mixed_hosts "
                "FROM head_to_head "
                f"WHERE evaluation = ? AND reference = ? AND pipeline IN ({marks})",
                (evaluation.id, reference.id, *ids),
            )
        }
    lines = []
    for r in rows:
        label = r["name"] or r["pipeline"]
        line = f"  {r['metric']} {label}: {_number(r['fold_mean'])} "
        if r["n_folds"] == 1:
            line += "over 1 fold"
        else:
            line += f"±{_number(r['fold_std'])} over {r['n_folds']} folds"
        cost = costs.get(r["score"])
        if cost is not None:
            line += f", fit {_number(cost['seconds'])} s"
        pair = paired.get((r["metric"], r["pipeline"]))
        if pair is not None and reference is not None:
            against = reference.name or reference.id
            line += f"; delta {_number(pair['delta_mean'], '+')} "
            if pair["n_folds"] == 1:
                line += f"vs {against}, one fold: pair the scores with paired_metric"
            else:
                line += (
                    f"±{_number(pair['delta_std'])}, t {_number(pair['t'], '+')}, "
                    f"wins {pair['wins']}/{pair['n_folds']} vs {against}"
                )
            if pair["mixed_hosts"]:
                line += " (fits on several hosts)"
            if pair["n_folds"] > 1:
                reach = analytics.smallest_detectable(
                    pair["delta_std"], pair["n_folds"]
                )
                line += f", smallest detectable {_number(reach)}"
        if cost is not None:
            facts = _fact_ranges(json.loads(cost["facts"]))
            line += f"; {facts}" if facts else ""
        lines.append(f"{line}; score {r['score']}")
    return lines


def _val_reads(ledger: Ledger, evaluation: Evaluation) -> str:
    """How many pipelines the val evaluation has scored, so a reader sees how
    often the val range has been read, and past one comparison the alpha that
    shares 0.05 between them (Bonferroni), one pipeline being the reference.
    """
    (row,) = ledger.sql(
        "SELECT COUNT(DISTINCT pipeline) AS n FROM event_score WHERE evaluation = ?",
        (evaluation.id,),
    )
    plural = "" if row["n"] == 1 else "s"
    line = f"  val range: {row['n']} pipeline{plural} scored on it so far"
    comparisons = row["n"] - 1
    if comparisons > 1:
        line += (
            f", so {comparisons} comparisons against a reference: read each "
            f"interval at alpha={analytics.ALPHA / comparisons:.3g} "
            f"({analytics.ALPHA} / {comparisons})"
        )
    return line


def _fact_ranges(facts: list[str | None]) -> str:
    """The numeric keys of the fits' facts as ``key lo..hi`` over the fits."""
    spans: dict[str, list[float]] = {}
    for text in facts:
        for key, value in (json.loads(text) if text else {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                spans.setdefault(key, []).append(value)
    return ", ".join(
        f"{key} {_number(min(v))}..{_number(max(v))}" for key, v in spans.items()
    )


def _number(value: Any, sign: str = "") -> str:
    """A metric as five significant digits, or ``-`` when there is none."""
    if value is None:
        return "-"
    return f"{value:{sign}.5g}"


def _counts(report: runs.RunReport) -> str:
    """The computed counts of a report as one phrase, features first when any."""
    features = f"features {report.features_computed}, " if _featured(report) else ""
    return (
        f"{features}fits {report.fits_computed}, predictions "
        f"{report.predictions_computed}, scores {report.scores_recorded}"
    )


def _featured(report: runs.RunReport) -> bool:
    """Whether the report touched a feature set, so its counts name features."""
    return bool(report.features_computed or report.features_reused)


def _reuse(report: runs.RunReport) -> str:
    """The reused counts of a report as one phrase, in the order of ``_counts``."""
    features = f"features {report.features_reused}, " if _featured(report) else ""
    return (
        f"{features}fits {report.fits_reused}, predictions "
        f"{report.predictions_reused}, scores {report.scores_reused}"
    )


def _experiments(
    args: argparse.Namespace, ledger: Ledger
) -> tuple[list[Pipeline], list[Evaluation], list[Any]]:
    """Pipelines from every module named; the evaluations from the one module that
    declares them; the modules. Two names on one evaluation, or one name on two, are
    refused.
    """
    modules = [_load(spec) for spec in args.experiments]
    for m in modules:
        for attr in ("pipelines", "evaluations"):
            held = _declared(m, attr) or []
            if not (isinstance(held, (list, tuple)) or callable(held)):
                raise Refused(
                    f"{m.__name__}.{attr} is a {type(held).__name__}, not a list"
                )
    pipelines = [p for m in modules for p in _declared(m, "pipelines") or []]
    found = [held for m in modules if (held := _declared(m, "evaluations")) is not None]
    if len(found) != 1:
        raise Refused(
            f"{len(found)} modules declare evaluations across {args.experiments}; "
            "need one"
        )
    declared = found[0]
    evaluations = cast(
        "Iterable[Evaluation]",
        declared(dataset.resolve(ledger, args.dataset))
        if callable(declared)
        else declared,
    )
    evaluations = [
        dataclasses.replace(e, dataset_id=dataset.resolve(ledger, e.dataset_id))
        for e in evaluations
    ]
    if args.dataset and not callable(found[0]):
        chosen = dataset.resolve(ledger, args.dataset)
        off = [e.name or e.id for e in evaluations if e.dataset_id != chosen]
        if off:
            raise Refused(
                f"evaluations {off} are declared on another dataset than --dataset "
                f"{args.dataset} ({chosen[:8]}); a list of evaluations fixes its own"
            )
    names, ids = {e.name or e.id for e in evaluations}, {e.id for e in evaluations}
    if not (evaluations and len(names) == len(ids) == len(evaluations)):
        raise Refused(
            f"{len(evaluations)} evaluations, {len(names)} names, {len(ids)} ids; one "
            "name per evaluation and one evaluation per name"
        )
    return pipelines, evaluations, modules


def _declared(module: Any, attr: str) -> Any:
    """A module's ``pipelines`` or ``evaluations``: its own, or its stage's when it
    exposes a stage and not the attribute; None when it has neither.
    """
    if hasattr(module, attr):
        return getattr(module, attr)
    stage = getattr(module, "stage", None)
    if not isinstance(stage, Stage):
        return None
    return stage.pipelines if attr == "pipelines" else stage.evaluations


def _paired(module: Any) -> Stage | None:
    """The module's stage when it pairs pipelines with evaluations: one whose
    scorer's factors give it several evaluations, each scoring only the pipelines
    of its own treatments. None for a module that declares its own lists.
    """
    stage = getattr(module, "stage", None)
    declares = hasattr(module, "pipelines") or hasattr(module, "evaluations")
    if not isinstance(stage, Stage) or declares or not stage.scored:
        return None
    return stage


def _refuse_fits(
    ledger: Ledger, module: Any, evaluations: list[Evaluation], root: pathlib.Path
):
    """Refuse to run an exploratory stage that would fit a model: it scores fits
    that exist, and a fit changed since they were made is a search over fits.
    """
    stage = getattr(module, "stage", None)
    declares = hasattr(module, "pipelines") or hasattr(module, "evaluations")
    if not isinstance(stage, Stage) or declares or not stage.exploratory:
        return
    planned: set[str] = set()
    fits = sum(
        runs.run(
            ledger,
            stage.under(evaluation),
            evaluation,
            code_root=root,
            log=lambda line: None,
            dry=True,
            planned=planned,
        ).fits_computed
        for evaluation in evaluations
    )
    if fits:
        raise Refused(
            f"stage {stage.name} is exploratory and this run would fit {fits} "
            "models. An exploratory stage scores fits that exist; a change to a "
            "fit's code, data or environment since they were made refits them. "
            "Run the fits in a deciding stage first"
        )


def _stage(module: Any, spec: str) -> Stage:
    stage = getattr(module, "stage", None)
    if not isinstance(stage, Stage):
        raise Refused(f"{spec} declares no stage, an ml_lab.stages.Stage")
    return stage


def _fit_nominated(
    ledger: Ledger, stage: Stage, result: stages.StageRead, root: pathlib.Path
):
    """Score the reference and the nominated treatment under the evaluation the
    stage was read on and, when rows were appended since, under the one on the
    longer dataset, which fits only the new windows. When the dataset holds rows
    back, plan and score the two there, once. An exploratory stage scores what
    it suggests on the rows it was read on and nothing else: it has no
    nomination to test.
    """
    base = list(stage.replicates[stage.layout.reference].values())
    moved = list(stage.nominated(result.read.chosen).values())
    ours = stage.nominated_under(result.read.chosen)
    wanted = [(stage.evaluation, base), (ours, moved)]
    if stages.scoring_id(ours) == stages.scoring_id(stage.evaluation):
        wanted = [(stage.evaluation, [*base, *moved])]
    read_on = ledger.event(Event.EVALUATION, result.evaluation)["payload"]["dataset"]
    newest = dataset.resolve(ledger, stage.evaluation.dataset_id)
    for held in dict.fromkeys((read_on,) if stage.exploratory else (read_on, newest)):
        for declared, listed in wanted:
            report = runs.run(
                ledger,
                listed,
                dataclasses.replace(declared, dataset_id=held),
                code_root=root,
                log=lambda line: print(line, flush=True),
            )
            for name, error in report.failed.items():
                print(f"lab read: {name} failed: {error}")
            if report.run:
                print(f"run {report.run}: {_counts(report)}")
    if stage.exploratory:
        return
    check = stages.plan_check(ledger, stage)
    if check is None or stages.checked(ledger, stage) is not None:
        return
    for evaluation, listed in check:
        report = runs.run(
            ledger,
            listed,
            evaluation,
            code_root=root,
            log=lambda line: print(line, flush=True),
        )
        for name, error in report.failed.items():
            print(f"lab read: {name} failed on the held-back rows: {error}")
    found = stages.held_back(ledger, stage)
    if found is not None:
        span = f"{found.low:.4g} to {found.high:.4g}"
        print(f"held-back rows: gain {found.gain:.4g} ({span})")


def _code_root(module: Any) -> pathlib.Path:
    """The git root of the module's file, refused outside a repo: a run records the
    commit its code came from.
    """
    root = identity.repo_root(pathlib.Path(module.__file__))
    if not (root / ".git").exists():
        raise Refused(
            f"{module.__file__} is not inside a git repository; git init the project, "
            "since provenance names a commit"
        )
    return root


def _load(spec: str) -> Any:
    """Import a dotted name from the current directory, or a .py path by its package
    name, writing no bytecode, so a later run never reads a stale cache.
    """
    sys.dont_write_bytecode = True
    if spec.endswith(".py"):
        path = spec_path = pathlib.Path(spec).resolve()
        parts = [path.stem]
        while (path.parent / "__init__.py").exists():
            path = path.parent
            parts.insert(0, path.name)
        sys.path.insert(0, str(path.parent))
        spec = ".".join(parts)
        loaded = getattr(sys.modules.get(spec), "__file__", None)
        if loaded and pathlib.Path(loaded).resolve() != spec_path:
            raise Refused(
                f"{spec_path} and {loaded} both import as {spec}; put them in packages "
                "(a directory with __init__.py) or rename one"
            )
    else:
        sys.path.insert(0, os.getcwd())
    return importlib.import_module(spec)


if __name__ == "__main__":
    raise SystemExit(main())
