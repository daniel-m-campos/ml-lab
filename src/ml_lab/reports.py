"""The standard report of a read stage, as markdown or one HTML page.

A report prints what the read recorded and reads no score the read did not: the
outcome in its fixed wording, the nominated treatment with its own fit beside
what the effects predicted, every effect with its interval and window by window,
the grid of effects on every response, the noise in plain words, the mixed model,
the design with what it aliases, the power the stage registered, the anchors, and
how many times the days have been read. Printing it again is not another look.

Examples
--------
>>> print(report(ledger, stage).markdown())  # doctest: +SKIP
>>> page = report(ledger, stage).html()  # doctest: +SKIP
"""

from __future__ import annotations

import dataclasses
import datetime
import html
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from ml_lab import analytics, mixed, stages
from ml_lab.ledger import Ledger, Refused
from ml_lab.mixed import Mixed
from ml_lab.reads import Effect
from ml_lab.stages import (
    Carried,
    Fitted,
    Forward,
    HeldBack,
    SameRecipe,
    Stage,
    StageRead,
)
from ml_lab.terms import MAIN, QUADRATIC

SHADE_AT = 4.0
"""The size of ``t`` at which a grid cell is fully shaded."""


@dataclasses.dataclass(frozen=True)
class _Table:
    header: list[str]
    rows: list[list[str]]
    shade: list[list[float | None]] | None = None
    prose: bool = False


@dataclasses.dataclass(frozen=True)
class _Section:
    title: str
    text: list[str]
    tables: list[_Table] = dataclasses.field(default_factory=list)
    chart: tuple[list[str], list[float], int] | None = None


@dataclasses.dataclass(frozen=True, eq=False)
class Report:
    """Everything a stage's report prints.

    Attributes
    ----------
    registered : dict[str, Any]
        The stage as registered: its question, design, rule and power statement.
    result : StageRead
        The recorded read.
    fitted : Fitted | None
        The nominated treatment's own result, once it is scored.
    held : HeldBack | None
        The nomination on the rows the dataset held back, once checked.
    same : SameRecipe | None
        The reference's seeds read against themselves, when it has four or more.
    forward : Forward | None
        The nomination on windows that came after the read, once there are any.
    model : Mixed | None
        The mixed model, when statsmodels is installed and it fitted.
    carried : tuple[Carried, ...]
        The factors shared with an earlier stage, effect beside effect.
    looks : list[dict[str, Any]]
        The stage reads the backbone's days have had.
    """

    registered: dict[str, Any]
    result: StageRead
    fitted: Fitted | None
    forward: Forward | None
    model: Mixed | None
    carried: tuple[Carried, ...]
    looks: list[dict[str, Any]]
    held: HeldBack | None = None
    same: SameRecipe | None = None

    def markdown(self) -> str:
        """The report as markdown."""
        out: list[str] = []
        for i, section in enumerate(_sections(self)):
            out.append(f"{'#' if i == 0 else '##'} {section.title}")
            out += ["", *_spaced(section.text)]
            for table in section.tables:
                out += [
                    "| " + " | ".join(table.header) + " |",
                    "|" + "---|" * len(table.header),
                    *("| " + " | ".join(row) + " |" for row in table.rows),
                    "",
                ]
        return "\n".join(out).rstrip() + "\n"

    def html(self) -> str:
        """The report as one HTML page: the same sections, the grid shaded by ``t``
        and the nominated treatment's running gain drawn.
        """
        sections = _sections(self)
        body = []
        for i, section in enumerate(sections):
            tag = "h1" if i == 0 else "h2"
            body.append(f"<{tag}>{html.escape(section.title)}</{tag}>")
            body += [f"<p>{html.escape(line)}</p>" for line in section.text]
            if section.chart is not None:
                body.append(_chart(*section.chart))
            body += [_html_table(table) for table in section.tables]
        title = html.escape(sections[0].title)
        return _PAGE.format(title=title, body="\n".join(body))


# Public Functions ===================================================================


def report(
    ledger: Ledger,
    stage: Stage,
    *,
    earlier: Stage | None = None,
    chunks: int = 1,
    model: bool = True,
) -> Report:
    """Gather a read stage's report.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    stage : Stage
        A stage that was read.
    earlier : Stage, optional
        An earlier read stage to compare shared factors with, as after a move of
        the reference.
    chunks : int, optional
        The chunks each window is cut into for the mixed model.
    model : bool, optional
        Whether to fit the mixed model; it is skipped without statsmodels.

    Returns
    -------
    Report
        The report; ``markdown`` and ``html`` print it.

    Raises
    ------
    Refused
        When the stage is not registered or not read.
    """
    result = stages.recorded(ledger, stage)
    if result is None:
        raise Refused(
            f"stage {stage.name} was not read; a report prints a recorded read"
        )
    described = None
    if model:
        try:
            described = mixed.fit(ledger, stage, chunks=chunks)
        except Refused:
            described = None
    return Report(
        registered=stages.registration(ledger, stage),
        result=result,
        fitted=stages.fitted(ledger, stage),
        forward=stages.forwarded(ledger, stage),
        model=described,
        carried=stages.carried(ledger, earlier, stage) if earlier else (),
        looks=stages.looks(ledger, stage.evaluation),
        held=stages.checked(ledger, stage),
        same=stages.same_recipe(ledger, stage),
    )


UNEVEN = 2.0
"""The ratio of the longest window to the shortest past which a report warns that
its intervals run narrow.
"""


# Private Functions ==================================================================


def _sections(report: Report) -> list[_Section]:
    sections = [
        _outcome(report),
        _nomination(report),
        _effects(report),
        *([_interactions(report)] if report.result.read.terms != MAIN else []),
        _by_window(report),
        _grid(report),
        _noise(report),
    ]
    if report.model is not None:
        sections.append(_model(report.model))
    sections += [_design(report), _looks(report)]
    if report.forward is not None:
        sections.append(_later(report))
    if report.held is not None:
        sections.append(_held_back(report))
    if report.carried:
        sections.append(_carried(report))
    if report.registered["exploratory"]:
        sections = [
            s if i == 0 or s.title == LOOKS else _reworded(s, _SUGGESTS)
            for i, s in enumerate(sections)
        ]
    if report.registered["clock"]:
        return sections
    return [_reworded(section) for section in sections]


_FOLDS = (
    (r"\bWindows\b", "Folds"),
    (r"\bwindows\b", "folds"),
    (r"\bwindow\b", "fold"),
    (r"\bdays\b", "rows"),
)


_SUGGESTS = (
    (r"\bNominated\b", "Suggested"),
    (r"\bnominated\b", "suggested"),
    (r"\bnomination\b", "suggestion"),
    (r"\bnominates\b", "suggests"),
    (r"\bnominate\b", "suggest"),
)
LOOKS = "Looks at these days"


def _reworded(section: _Section, words: Sequence[tuple[str, str]] = _FOLDS) -> _Section:
    """A section in other words: by default those of a stage without a clock,
    whose blocks are folds of rows, so the prose and the headers say so. Cells
    are left as they are, but for a table whose cells are prose.
    """

    def said(text: str) -> str:
        for pattern, word in words:
            text = re.sub(pattern, word, text)
        return text

    return dataclasses.replace(
        section,
        title=said(section.title),
        text=[said(line) for line in section.text],
        tables=[
            dataclasses.replace(
                table,
                header=[said(h) for h in table.header],
                rows=[
                    [said(cell) if table.prose else cell for cell in row]
                    for row in table.rows
                ],
            )
            for table in section.tables
        ],
    )


def _held_back(report: Report) -> _Section:
    held = report.held
    assert held is not None
    clear = held.low > 0 or held.high < 0
    text = [
        f"The dataset holds {held.rows} scoring units back from every fold. On "
        f"them the nominated treatment gains {_n(held.gain)} over the reference "
        f"({1 - held.alpha:.4g} interval {_n(held.low)} to {_n(held.high)}, standard "
        f"error {_n(held.se)}), over {held.seeds} pairs of seeds.",
        f"Where the treatment was chosen, the gain was {_n(held.before)}. Only the "
        "held-back units test it, and they were scored once.",
        "The interval resamples the held-back units with the fitted models fixed: "
        "it says how these fits would do on other units like them, not how another "
        "training sample would.",
        "The interval excludes zero."
        if clear
        else "The interval includes zero, so the held-back units do not confirm it.",
    ]
    if held.checks > 1:
        text.append(
            f"This is check {held.checks} of these units. The checks of one range "
            f"share an error rate of 5%, so this interval is read at "
            f"{held.alpha:.4g}."
        )
    return _Section("The held-back rows", text)


def _model(model: Mixed) -> _Section:
    reached = ", ".join(f"{m} {v:.3f}" for m, v in model.likelihoods.items())
    text = [
        "The mixed model is a cross-check: the read above decides. It fits the "
        "same model in the same coding and reports the same comparisons, on "
        f"{model.rows} rows, one per treatment, seed, window and chunk. The "
        f"{model.method} fit was kept (log likelihoods: {reached})."
    ]
    if not model.agreed:
        text.append(
            "The optimisers did not agree: one stopped short of the optimum. Only "
            "the kept fit is to be read."
        )
    terms = [[t.name, _n(t.effect), _n(t.se), _n(t.z)] for t in model.terms]
    parts = [line.split(": ", 1) for line in model.words()]
    return _Section(
        "Mixed model",
        text,
        [
            _Table(["term", "effect", "se", "z"], terms),
            _Table(["standard deviation", "of"], parts, prose=True),
        ],
    )


def _outcome(report: Report) -> _Section:
    held, rule = report.result, report.registered["rule"]
    days = sum(held.days)
    if held.exploratory:
        would = "would nominate" if held.read.nominated else "would not nominate"
        lead = (
            f"An exploratory stage: this is read {held.reads} of it, and these "
            f"{days} days in {len(held.days)} windows have now been read "
            f"{held.looks} {'time' if held.looks == 1 else 'times'}. Its rule "
            f"{would}: the statistic sits above {held.read.share:.0%} of its "
            f"null, and the bar is {rule['bar']:.0%}. The stage decides nothing. "
            "What it points to was chosen on these windows and looks better on "
            "them than it is, so it enters a deciding stage as a treatment beside "
            "the reference, and that stage's check on later windows or on "
            "held-back rows is its test."
        )
    elif held.read.nominated:
        lead = (
            f"Nominated on all days. The treatment below was chosen and judged "
            f"on the same {days} days in {len(held.days)} windows, so nothing here "
            "tests it. "
        ) + _test_of(report)
    else:
        lead = (
            f"Not nominated. The statistic sits above {held.read.share:.0%} of its "
            f"null, under the bar of {rule['bar']:.0%}, on {days} days in "
            f"{len(held.days)} windows. The reference stays."
        )
    asked = f"Question: {report.registered['question']}"
    text = [asked, lead]
    if held.ahead:
        text.append(
            f"Looks ahead: {len(held.ahead)} of the stage's treatments were fitted "
            "with a preparation computed over rows outside the fit's train rows. "
            "Their scores are not out of sample for what that preparation learned: "
            + "; ".join(held.ahead)
            + "."
        )
    for found in report.registered["explored"]:
        part = {
            "reference": "this stage's reference",
            "treatment": "a treatment of this stage",
            "factor": "a factor of this stage",
        }[found["as"]]
        text.append(
            f"The exploratory stage {found['stage']} read these same windows "
            f"and pointed to {part}. A level chosen on these windows looks better "
            "on them than it is, so this read does not confirm it. It counts as "
            "confirmed only after a check on later windows or on held-back rows"
            + (
                ", and none is coming for it here: a reference is what the check "
                "compares against, not what it tests. Enter the level as a "
                "treatment beside the earlier reference to have it tested."
                if found["as"] == "reference"
                else "."
            )
        )
    if held.missing:
        fits = sum(len(t["seeds"]) for t in report.registered["treatments"])
        text.append(
            f"The stage is uneven: {len(held.missing)} of its {fits} fits have no "
            f"score ({'; '.join(held.missing)}). A treatment is the mean of the "
            "seeds it has, one with none is left out, and every window is fitted by "
            "least squares on the rest. Every window lacks the same fits, so the "
            "standard errors are still exact; the effects are less precise than the "
            "design planned."
            + (
                " The mixed model below weighs each row by what it has."
                if report.model is not None
                else ""
            )
        )
    return _Section(f"{held.name}: {held.read.outcome}", text)


def _test_of(report: Report) -> str:
    """Where a nomination's test is: later days with a clock, held-back rows
    without one, and nowhere when the study kept none.
    """
    if report.registered["clock"]:
        return "Its test is the days that come later."
    if report.held is not None:
        return "Its test is the held-back rows, further down."
    return (
        "No clock brings new rows and none were held back, so nothing will test "
        "it. The claim is the narrower one: on these fits and these rows the "
        "treatment did better, at a rate of false nominations the rule set."
    )


def _nomination(report: Report) -> _Section:
    held, rule = report.result, report.registered["rule"]
    read = held.read
    moved = [name for name, level in read.chosen.items() if level]
    if not moved:
        text = ["No factor's effect cleared the rule, so no treatment is nominated."]
        return _Section("The nomination", text)
    rows = [
        [
            factor["name"],
            _level(factor, 0),
            _level(factor, read.chosen[factor["name"]]),
        ]
        for factor in report.registered["factors"]
    ]
    text = [
        f"The summed effect of the moves is {_n(read.statistic)} standard errors. "
        f"That is above {read.share:.1%} of {read.patterns} sign patterns of the "
        f"windows, each with the choice made again; the bar is {rule['bar']:.0%}.",
        f"The effects add up to a gain of {_n(read.predicted)} in {held.deciding}. "
        "That number reads high, because the moves were chosen for their effects.",
    ]
    chart = None
    tables = [_Table(["factor", "reference", "nominated"], rows)]
    if report.fitted is None:
        text.append(
            "The treatment is not scored yet. Fit it and print this report "
            "again: its own result is the number to quote."
        )
    else:
        gain = report.fitted.gain
        text.append(
            f"As fitted, the treatment gains {_n(gain.mean)} over the reference "
            f"(standard error {_n(gain.se)}, t {_n(gain.t)}), against the "
            f"{_n(report.fitted.predicted)} the effects predicted."
        )
        running = _running(gain.by_window, held.days)
        tables.append(
            _Table(
                ["window", "days", "gain", "running gain"],
                [
                    [label, str(days), _n(value), _n(total)]
                    for label, days, value, total in zip(
                        held.labels, held.days, gain.by_window, running, strict=True
                    )
                ],
            )
        )
        chart = (list(held.labels), running, len(running))
        if report.forward is not None:
            after = report.forward
            both = np.concatenate([gain.by_window, after.gain.by_window])
            running = _running(both, [*held.days, *after.days])
            chart = ([*held.labels, *after.labels], running, len(held.labels))
    return _Section("The nomination", text, tables, chart)


def _effects(report: Report) -> _Section:
    held = report.result
    reach = analytics._t_quantile(0.975, len(held.days) - 1)
    factors = {f["name"]: f for f in report.registered["factors"]}
    rows = []
    for effect in held.read.effects:
        chosen = held.read.chosen[effect.factor]
        moved = chosen == effect.level or (chosen == -1 and effect.level == 1)
        far = bool(factors[effect.factor].get("grid")) and chosen not in (0, 1)
        rows.append(
            [
                effect.factor,
                _move(factors[effect.factor], effect.level),
                _n(effect.mean),
                _n(effect.se),
                f"{_n(effect.mean - reach * effect.se)} to "
                f"{_n(effect.mean + reach * effect.se)}",
                _n(effect.t),
                (
                    f"yes (to {_level(factors[effect.factor], chosen)})"
                    if far
                    else {True: "yes", False: ""}[moved]
                    + (
                        " (to the low side)"
                        if chosen == -1 and effect.level == 1
                        else ""
                    )
                ),
            ]
        )
    text = [
        f"Each effect is a gain in {held.deciding} over the reference, positive "
        "when better. Its standard error is its scatter across the windows, "
        "weighted by days, and the interval is 95% on that scatter."
    ]
    if max(held.days) > UNEVEN * min(held.days):
        text.append(
            f"The longest window holds {max(held.days)} days and the shortest "
            f"{min(held.days)}. Past a range of {UNEVEN:g} to 1 the intervals here "
            "are a few percent too narrow; the nomination's null is not affected."
        )
    curve = held.read.curvature
    if curve is not None:
        side = "beats" if curve.mean > 0 else "trails"
        text.append(
            f"Curvature: the reference {side} what the effects predict at it by "
            f"{_n(abs(curve.mean))} (t {_n(curve.t)}). A positive, clear curvature "
            "says the best level lies inside the range tried, not at its edge."
        )
    header = ["factor", "move", "effect", "se", "95% interval", "t", "moved"]
    tables = [_Table(header, rows)]
    if held.means:
        text.append(
            "A factor with more than three levels also shows each level's own "
            "gain over the reference level, averaged over the treatments run at "
            "it. The fitted terms draw a line or a parabola through these; where "
            "an effect levels off, the level means are the ones to trust."
        )
        tables.append(
            _Table(
                ["factor", "level", "gain over the reference level", "se", "t"],
                [
                    [
                        mean.factor,
                        _level(factors[mean.factor], mean.level),
                        _n(mean.mean),
                        _n(mean.se),
                        _n(mean.t),
                    ]
                    for mean in held.means
                ],
            )
        )
    return _Section(f"Effects on {held.deciding}", text, tables)


def _interactions(report: Report) -> _Section:
    """The terms past the main effects: each interaction's contrasts and each
    squared term, with whether the term took part in the choice.
    """
    held = report.result
    read = held.read
    reach = analytics._t_quantile(0.975, len(held.days) - 1)
    rows = []
    for effect in read.interactions:
        term = ":".join(part.split("=")[0] for part in effect.factor.split(":"))
        rows.append(
            [
                effect.factor,
                _n(effect.mean),
                _n(effect.se),
                f"{_n(effect.mean - reach * effect.se)} to "
                f"{_n(effect.mean + reach * effect.se)}",
                _n(effect.t),
                "yes" if term in read.joined else "",
            ]
        )
    squared = read.terms == QUADRATIC
    text = [
        "The model fitted in each window holds every two-factor interaction"
        + (" and the squared term of every numeric factor." if squared else "."),
        "An interaction is how far a pair of levels is from what the two main "
        "effects add up to, with a numeric factor one step above the reference. "
        "A main effect above is averaged over the levels of the other factors.",
        "A term took part in the choice of the treatment when one of its rows is "
        "more than the rule's threshold of standard errors from zero: "
        + (", ".join(read.joined) if read.joined else "none did")
        + ".",
    ]
    if read.aliased:
        text.append(
            "The design cannot separate every interaction. "
            + "; ".join(read.aliased)
            + ". An effect on the left of each statement is carried by what is on "
            "its right."
        )
    header = ["term", "effect", "se", "95% interval", "t", "took part"]
    return _Section("Interactions", text, [_Table(header, rows)])


def _by_window(report: Report) -> _Section:
    held = report.result
    factors = {f["name"]: f for f in report.registered["factors"]}
    names = [
        f"{e.factor} {_move(factors[e.factor], e.level)}" for e in held.read.effects
    ]
    rows = [
        [label, str(days), *(_n(e.by_window[i]) for e in held.read.effects)]
        for i, (label, days) in enumerate(zip(held.labels, held.days, strict=True))
    ]
    shade = [
        [None, None, *(_scaled(e.by_window[i], e) for e in held.read.effects)]
        for i in range(len(held.labels))
    ]
    text = ["An effect that holds shows the same sign in most windows."]
    return _Section(
        "Each effect by window", text, [_Table(["window", "days", *names], rows, shade)]
    )


def _grid(report: Report) -> _Section:
    held = report.result
    grid = held.grid
    factors = {f["name"]: f for f in report.registered["factors"]}
    responses = list(grid.effects)
    first = grid.effects[responses[0]]
    rows, shade = [], []
    for c, effect in enumerate(first):
        cells = [grid.effects[r][c] for r in responses]
        rows.append(
            [
                f"{effect.factor} {_move(factors[effect.factor], effect.level)}",
                *(f"{_n(cell.mean)} (t {_n(cell.t)})" for cell in cells),
            ]
        )
        shade.append([None, *(float(np.clip(cell.t, -9, 9)) for cell in cells)])
    counted = [r for r in responses if r not in held.fixed]
    text = [
        f"{held.deciding} decides; the other responses are description. Each cell "
        "is an effect in its response's units, positive when better, with its t.",
        f"{grid.clear} of the {grid.cells} cells over {', '.join(counted)} are at "
        f"or past a t of {_n(grid.level)}. With nothing true about "
        f"{grid.by_chance:.1f} would be, and {grid.share:.0%} of the null has at "
        f"least {grid.clear}.",
    ]
    if held.fixed:
        text.append(
            f"{', '.join(held.fixed)}: held fixed by the comparison's own rules, "
            "so it cannot respond and is not counted. Score the treatments under an "
            "unmatched evaluation to read it."
        )
    header = ["move", *(_response(report, r) for r in responses)]
    return _Section("Every response", text, [_Table(header, rows, shade)])


def _noise(report: Report) -> _Section:
    held = report.result
    read = held.read
    windows = len(held.days)
    text = [
        f"Across windows, one factor's effect has a standard deviation of "
        f"{_n(read.spread)}. This is the number a later stage's power statement "
        "takes as its spread.",
    ]
    if report.registered["clock"]:
        text.append(
            f"Between adjacent windows the effects correlate at "
            f"{read.persistence:.2f}; with no persistence that reads about "
            f"{-1 / windows:.2f}. A clearly positive value means the sign-flip null "
            "is too lenient unless adjacent windows flip together."
        )
    if held.seed_sd is not None:
        text.append(
            f"Between seeds of one treatment in one window the standard "
            f"deviation is {_n(held.seed_sd)}."
        )
    if held.copies:
        text.append(
            f"Seeds that predict identically, so their replicates are one treatment "
            f"counted several times: {', '.join(held.copies)}. The seed reaches "
            "nothing random in these treatments."
        )
    same = report.same
    if same is not None:
        text.append(
            f"The same recipe against itself: the reference's {same.seeds} seeds "
            f"were split in two {same.splits} ways and each split read by this "
            f"stage's rule. {same.nominated:.0%} were nominated, where the rule "
            f"expects {same.expected:.0%} with nothing true. The splits share "
            "seeds, so the figure is rough; one far above the expected share says "
            "the windows are not as independent as the null takes them to be."
        )
    kinds = {bool(f.get("scorer")) for f in report.registered["factors"]}
    if True in kinds:
        text.append(
            "Treatments that differ in the scorer's levels alone share a fit, so "
            "they share that fit's seed noise, and it cancels when two of them are "
            "compared. The standard errors above come from each effect's scatter "
            "across windows, so they hold for a factor of the scorer and for a "
            "factor of the pipeline alike."
            + (
                " The split of the noise by source is left out: it takes one "
                "share of seed noise for every pair of treatments, and here a "
                "pair that shares a fit and a pair that does not are different."
                if len(kinds) == 2
                else ""
            )
        )
    noise = held.components
    if noise is None:
        return _Section("Noise", text)
    text.append(
        "The table splits the noise by source, in closed form. The read does not "
        "use it: its standard errors come from the scatter across windows "
        "directly. A later stage's power statement does."
    )
    if noise.shared is not None:
        text.append(
            f"The treatments share {max(noise.shared, 0.0):.0%} of their seed noise, "
            "which cancels when two are compared; the seed noise that reaches a "
            "comparison is the second row."
        )
    if noise.correlation is not None:
        text.append(
            f"Two factors' effects move together across windows at a correlation "
            f"of {noise.correlation:.2f}, pooled over pairs of factors."
        )
    rows = [
        ["between windows, of the level every treatment shares", _sd(noise.block)],
        *(
            [
                ["between seeds of one treatment in one window", _sd(noise.pure)],
                ["the part of that which reaches a comparison", _sd(noise.compared)],
            ]
            if noise.pure is not None
            else []
        ),
        *(
            [["one treatment in one window, beyond its seeds", _sd(noise.unit)]]
            if noise.unit is not None
            else []
        ),
        *(
            [f"{label}: its true change from window to window", _sd(value)]
            for label, value in noise.effects
        ),
        [
            "the average over main effects, carried to the next stage",
            _sd(noise.average),
        ],
    ]
    table = _Table(["source", "standard deviation"], rows, prose=True)
    return _Section("Noise", text, [table])


def _sd(variance: float | None) -> str:
    """A variance as its standard deviation; one at or below zero is not above the
    noise it was separated from.
    """
    if variance is None:
        return ""
    if variance <= 0:
        return "0 (not distinguishable from noise)"
    return _n(float(np.sqrt(variance)))


def _design(report: Report) -> _Section:
    held = report.registered
    design, power = held["design"], held["power"]
    said = {
        0: "given as a list and fitted by least squares",
        2: "resolution II",
        3: "resolution III",
        4: "resolution IV",
        5: "resolution V or higher",
    }[design["resolution"]]
    text = [
        f"{len(held['treatments'])} treatments over {len(held['factors'])} factors, "
        f"{said}, read by this rule: {_rule(held['rule'])}."
    ]
    if design["generators"]:
        text.append("Generators: " + ", ".join(design["generators"]) + ".")
    shared = {m: a for m, a in design["mains"].items() if a}
    if shared:
        text.append(
            "A main effect that shares its contrast with interactions cannot be "
            "told from them: "
            + "; ".join(f"{m} with {', '.join(a)}" for m, a in shared.items())
            + "."
        )
    tied = [group for group in design["pairs"] if len(group) > 1]
    if tied:
        text.append(
            "Interactions that share a contrast: "
            + "; ".join(" = ".join(group) for group in tied)
            + "."
        )
    text.append(
        f"Power as registered, for a spread of {_n(power['spread'])}, a "
        f"persistence of {power['persistence']:.2f} between adjacent windows and a "
        f"correlation of {power['correlation']:.2f} between factors, with "
        f"{power['real']} real factor: how often the read nominates, how many real "
        "factors the nomination keeps and how many it moves by chance."
    )
    if power["carried"]:
        text.append(
            f"What the stage did not name of these was carried from the read of "
            f"{power['carried']}."
        )
    header = ["true effect", "nominates", "real factors kept", "passengers"]
    tables = [_Table(header, _power_rows(power["table"]))]
    worse = power["pessimistic"]
    if worse is not None:
        text.append(
            f"No read had measured the {' or the '.join(power['assumed'])}, so "
            "the first table takes zero. The second takes "
            f"{worse['persistence']:.2f} and {worse['correlation']:.2f}: where the "
            "two tables differ, the answer rests on a number nobody has measured."
        )
        tables.append(_Table(header, _power_rows(worse["table"])))
    for cut in power["by_folds"] or []:
        tables.append(
            _Table(
                [f"at {cut['folds']} folds: true effect", *header[1:]],
                _power_rows(cut["table"]),
            )
        )
    if power["by_folds"]:
        text.append(
            "The last tables are the same rows cut into 5, 10 and 20 folds. More "
            "folds know the noise better and cost as many more fits."
        )
    if report.result.anchors:
        tables.append(
            _Table(
                ["anchor", "state"],
                [
                    [a.name or a.pipeline, f"{a.state} {a.detail}".strip()]
                    for a in report.result.anchors
                ],
            )
        )
        text.append(
            "Anchors are earlier treatments fitted again; each reproduced its earlier "
            "predictions byte for byte before this stage was read."
        )
    return _Section("Design and power", text, tables)


def _power_rows(table: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            "nothing true" if row["effect"] == 0 else _n(row["effect"]),
            f"{row['nominates']:.2f}",
            f"{row['kept']:.2f}",
            f"{row['passengers']:.2f}",
        ]
        for row in table
    ]


def _looks(report: Report) -> _Section:
    held = report.result
    past = report.looks[: held.looks]
    text = [
        f"These days have been read {held.looks} "
        f"{'time' if held.looks == 1 else 'times'}, this read included. With "
        f"nothing true, about {held.false_expected:.1f} of those reads would "
        "nominate. The selection correction covers the choice inside a stage, not "
        "the choice of what to try next after seeing these days."
    ]
    because = {
        f["name"]: f["because"] for f in report.registered["factors"] if f["because"]
    }
    if because:
        text.append(
            "On the list because of earlier reads of the same days: "
            + "; ".join(f"{name} (after {', '.join(b)})" for name, b in because.items())
            + "."
        )
    rows = [
        [
            look["stage"],
            datetime.datetime.fromtimestamp(look["at"]).strftime("%Y-%m-%d"),
            look["actor"],
            f"{look['bar']:.0%}",
            look["outcome"],
        ]
        for look in past
    ]
    return _Section(
        LOOKS,
        text,
        [_Table(["stage", "read on", "by", "bar", "outcome"], rows)],
    )


def _later(report: Report) -> _Section:
    after = report.forward
    assert after is not None
    gain = after.gain
    text = [
        f"{len(after.labels)} windows came after the read. On them the nominated "
        f"treatment gains {_n(gain.mean)} over the reference"
        + (
            f" (standard error {_n(gain.se)}, t {_n(gain.t)})."
            if len(after.labels) > 1
            else "; one window gives no standard error."
        ),
        f"On the windows the read used, where the treatment was chosen, the "
        f"gain was {_n(after.before)}. Only the later windows test it.",
    ]
    rows = [
        [label, str(days), _n(value)]
        for label, days, value in zip(
            after.labels, after.days, gain.by_window, strict=True
        )
    ]
    return _Section(
        "Windows after the read", text, [_Table(["window", "days", "gain"], rows)]
    )


def _carried(report: Report) -> _Section:
    rows = [
        [
            row.factor,
            row.level,
            row.unit,
            _n(row.earlier),
            _n(row.later),
            _n(row.difference),
            _n(row.se),
            _n(row.t),
        ]
        for row in report.carried
    ]
    text = [
        f"Factors this stage shares with an earlier one, over the "
        f"{report.carried[0].windows} windows both read. An effect that carried "
        "over a move of the reference shows a difference inside its noise."
    ]
    header = ["factor", "level", "per", "earlier", "now", "difference", "se", "t"]
    return _Section("Carried over from the earlier stage", text, [_Table(header, rows)])


def _spaced(text: Sequence[str]) -> list[str]:
    out: list[str] = []
    for block in text:
        out += [block, ""]
    return out


def _level(factor: dict[str, Any], code: int) -> str:
    """A factor's level in a few characters: its value when it moves one field."""
    held = factor["reference"] if code == 0 else factor["levels"].get(str(code))
    if held is None:
        steps = factor["steps"]
        if steps["scale"] == "log":
            return f"{steps['centre'] * steps['step'] ** code:g}"
        return f"{steps['centre'] + code * steps['step']:g}"
    if len(held) == 1:
        (value,) = held.values()
        return str(value)
    if code == 0:
        return "reference"
    if factor["numeric"]:
        return "low" if code < 0 else "high"
    return f"option {code}"


def _move(factor: dict[str, Any], code: int) -> str:
    return f"{_level(factor, 0)} to {_level(factor, code)}"


def _response(report: Report, metric: str) -> str:
    described = {r["metric"]: r["description"] for r in report.registered["responses"]}
    note = described.get(metric)
    return f"{metric} ({note})" if note else metric


def _rule(rule: dict[str, Any]) -> str:
    choice = (
        f"a factor moves when its effect clears {_n(rule['threshold'])} times its "
        "standard error"
        if rule["incumbent"]
        else "every factor takes its better level"
    )
    flips = (
        "each window flips alone"
        if rule["together"] == 1
        else f"adjacent windows flip {rule['together']} together"
    )
    return f"{choice}, the bar is {rule['bar']:.0%} of the sign-flip null, {flips}"


def _running(values: np.ndarray, days: Sequence[float]) -> list[float]:
    """The day-weighted gain accumulated window by window, over all the days."""
    weights = np.asarray(days, dtype=np.float64)
    return list(np.cumsum(values * weights) / weights.sum())


def _scaled(value: float, effect: Effect) -> float:
    """A window's effect on the scale a cell is shaded by: in units of the effect's
    spread across windows.
    """
    spread = float(np.std(effect.by_window))
    return float(np.clip(value / spread, -9, 9)) if spread > 0 else 0.0


def _n(value: float) -> str:
    if value != value:
        return "n/a"
    if value in (float("inf"), float("-inf")):
        return "∞" if value > 0 else "-∞"
    return f"{value:.3g}"


def _html_table(table: _Table) -> str:
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in table.header)
    lines = [f"<table><thead><tr>{head}</tr></thead><tbody>"]
    for i, row in enumerate(table.rows):
        cells = []
        for j, cell in enumerate(row):
            tone = table.shade[i][j] if table.shade else None
            style = "" if tone is None else f' style="background:{_tone(tone)}"'
            cells.append(f"<td{style}>{html.escape(cell)}</td>")
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines.append("</tbody></table>")
    return "\n".join(lines)


def _tone(value: float) -> str:
    """A cell's background: blue for better, orange for worse, clear at zero."""
    strength = min(abs(value) / SHADE_AT, 1.0) * 0.55
    hue = "42, 120, 214" if value > 0 else "217, 95, 14"
    return f"rgba({hue}, {strength:.2f})"


def _chart(labels: list[str], running: list[float], read: int) -> str:
    """The running gain as a line: the windows the read used, then, past a marker,
    the windows that came after.
    """
    width, height, pad = 640, 220, 36
    values = [0.0, *running]
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    step = (width - 2 * pad) / max(len(values) - 1, 1)

    def at(i: int, value: float) -> tuple[float, float]:
        return pad + i * step, height - pad - (value - low) / span * (height - 2 * pad)

    points = [at(i, v) for i, v in enumerate(values)]
    before = " ".join(f"{x:.1f},{y:.1f}" for x, y in points[: read + 1])
    after = " ".join(f"{x:.1f},{y:.1f}" for x, y in points[read:])
    zero = at(0, 0.0)[1]
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Running gain of the nominated treatment over the reference">',
        f'<line class="axis" x1="{pad}" y1="{zero:.1f}" x2="{width - pad}" '
        f'y2="{zero:.1f}"/>',
        f'<polyline class="read" points="{before}"/>',
    ]
    if read < len(running):
        x = points[read][0]
        parts += [
            f'<line class="mark" x1="{x:.1f}" y1="{pad / 2}" x2="{x:.1f}" '
            f'y2="{height - pad}"/>',
            f'<text x="{x + 6:.1f}" y="{pad / 2 + 10}">after the read</text>',
            f'<polyline class="later" points="{after}"/>',
        ]
    x, y = points[-1]
    parts += [
        f'<text x="{x - 4:.1f}" y="{y - 8:.1f}" text-anchor="end">'
        f"{_n(values[-1])}</text>",
        f'<text x="{pad}" y="{height - 10}">{html.escape(labels[0])}</text>',
        f'<text x="{width - pad}" y="{height - 10}" text-anchor="end">'
        f"{html.escape(labels[-1])}</text>",
        "</svg>",
        '<p class="caption">Running gain of the nominated treatment over the '
        "reference, weighted by days.</p>",
    ]
    return "\n".join(parts)


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: light dark; --ink: #1b1f24; --soft: #5b6470; --line: #d6dae0;
  --page: #ffffff; --blue: #2a78d6; --orange: #d95f0e; }}
@media (prefers-color-scheme: dark) {{ :root {{ --ink: #e6e9ee; --soft: #9aa3ae;
  --line: #3a4048; --page: #16181c; --blue: #6aa9f0; --orange: #f08c4a; }} }}
body {{ font: 15px/1.5 system-ui, sans-serif; color: var(--ink);
  background: var(--page); max-width: 60rem; margin: 2rem auto; padding: 0 1rem; }}
h1 {{ font-size: 1.5rem; }} h2 {{ font-size: 1.15rem; margin-top: 2rem; }}
p {{ max-width: 46rem; }} .caption {{ color: var(--soft); font-size: 0.85rem; }}
table {{ border-collapse: collapse; margin: 0.75rem 0 1.25rem; font-size: 0.9rem; }}
th, td {{ border-bottom: 1px solid var(--line); padding: 0.3rem 0.7rem;
  text-align: right; font-variant-numeric: tabular-nums; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ color: var(--soft); font-weight: 600; }}
svg {{ max-width: 100%; height: auto; }}
svg text {{ fill: var(--soft); font-size: 11px; }}
svg .axis {{ stroke: var(--line); stroke-width: 1; }}
svg .mark {{ stroke: var(--soft); stroke-width: 1; stroke-dasharray: 3 3; }}
svg polyline {{ fill: none; stroke-width: 2; stroke-linejoin: round; }}
svg .read {{ stroke: var(--blue); }} svg .later {{ stroke: var(--orange); }}
</style>
</head>
<body>
{body}
</body>
</html>
"""
