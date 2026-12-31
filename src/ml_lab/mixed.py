"""A mixed model beside the read, as a cross-check.

The read decides: it is the plain test of each effect against its scatter across
windows, with the selection corrected. The mixed model is fitted beside it to the
same model, in the same sum-to-zero coding, on one row per treatment, seed, window
and chunk:

- fixed effects: the columns of the stage's terms, as ``ml_lab.terms.model``
  builds them;
- random parts: the window, a chunk within its window, a treatment within its
  chunk, and one variance per term for how the term differs by window;
- the residual: the noise between seeds of one treatment in one chunk.

``table`` is also the material for a model of one's own: every row with its
response, its weight, each factor's level in absolute units and the coded columns.

It reports the comparisons the read reports: an option against the reference, a
numeric factor's slope per step, and an interaction's contrasts. On a balanced
stage the two agree. On an uneven one the read is still exact, and the mixed model
weighs each row by what it has, so its estimates are the more precise.

Leaving out the treatment within its chunk treats seeds as independent observations
and understates every standard error, so that part is kept whenever a treatment has
several seeds. A term of a factor with three or more levels shares one variance
over its sum-to-zero columns, which gives the reference level more of it than the
others. An optimiser can report convergence well short of the optimum, so the model
is fitted with at least two and the higher likelihood is kept. It needs
statsmodels: ``pip install ml-lab[mixed]``.

Examples
--------
>>> described = fit(ledger, stage, chunks=2)  # doctest: +SKIP
>>> print(described.markdown())  # doctest: +SKIP
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from ml_lab import analytics, reads, stages
from ml_lab.ledger import Ledger, Refused
from ml_lab.stages import Stage
from ml_lab.terms import Model, model

METHODS = ("powell", "lbfgs")
AGREE = 0.01
"""How far below the best log likelihood another optimiser may stop and still be
said to agree."""
WORDS = {
    "window": "a window's own level, the same for every treatment in it",
    "chunk": "a chunk's level within its window",
    "plot": (
        "a whole plot's level: treatments sharing a level of the expensive factor, "
        "or the fit they were scored from"
    ),
    "cell": "a treatment's level within its chunk, shared by its seeds",
    "residual": "the noise between seeds of one treatment in one chunk",
}


@dataclasses.dataclass(frozen=True)
class Term:
    """One fixed effect.

    Attributes
    ----------
    name : str
        The comparison: a factor, with its option when it has several, or an
        interaction's contrast.
    effect : float
        The comparison's size in the response's own units, as the read reports
        it: an option less the reference, or a numeric factor's slope per step.
    se : float
        Its standard error under the model.
    z : float
        ``effect / se``.
    """

    name: str
    effect: float
    se: float
    z: float


@dataclasses.dataclass(frozen=True)
class Mixed:
    """A fitted mixed model.

    Attributes
    ----------
    terms : tuple[Term, ...]
        The fixed effects, the intercept left out.
    components : dict[str, float]
        The standard deviation of each random part and of the residual:
        ``window``, ``chunk``, ``plot``, ``cell``, ``<term> by window`` and
        ``residual``, whichever the model held.
    method : str
        The optimiser whose fit was kept.
    likelihoods : dict[str, float]
        The restricted log likelihood each optimiser reached.
    agreed : bool
        Whether every optimiser came within ``AGREE`` of the best. When not, an
        optimiser stopped short and only the kept fit is to be read.
    rows : int
        The rows fitted.
    """

    terms: tuple[Term, ...]
    components: dict[str, float]
    method: str
    likelihoods: dict[str, float]
    agreed: bool
    rows: int

    def words(self) -> list[str]:
        """The noise components in plain words, largest first."""
        out = []
        for name, sd in sorted(self.components.items(), key=lambda item: -item[1]):
            if name.endswith(" by window"):
                term = name.removesuffix(" by window")
                said = f"how much the effect of {term} differs from window to window"
            else:
                said = WORDS[name]
            out.append(f"{sd:.4g}: {said}")
        return out

    def markdown(self) -> str:
        """The fixed effects, the components and the optimisers as markdown."""
        lines = ["| term | effect | se | z |", "|---|---|---|---|"]
        lines += [
            f"| {t.name} | {t.effect:.4g} | {t.se:.4g} | {t.z:.2f} |"
            for t in self.terms
        ]
        lines += ["", "Standard deviations, largest first:"]
        lines += [f"- {line}" for line in self.words()]
        reached = ", ".join(f"{m} {v:.3f}" for m, v in self.likelihoods.items())
        lines += ["", f"Kept the {self.method} fit of {self.rows} rows ({reached})."]
        if not self.agreed:
            lines.append(
                "The optimisers did not agree: one stopped short of the optimum. "
                "Only the kept fit is to be read."
            )
        return "\n".join(lines)


# Public Functions ===================================================================


def table(
    ledger: Ledger, stage: Stage, metric: str | None = None, chunks: int = 1
) -> pl.DataFrame:
    """A read stage as one row per treatment, seed, window and chunk.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    stage : Stage
        A stage that was read.
    metric : str, optional
        The response; the deciding one when not given.
    chunks : int, optional
        The equal consecutive parts each window's scored rows are cut into. With
        more than one, the metric is computed again on each part of the stored
        series, as the scorer computes it per window.

    Returns
    -------
    pl.DataFrame
        The columns ``treatment``, ``seed``, ``window``, ``chunk``, ``plot``
        (the levels of the whole-plot factors, empty without any; in a stage with
        a scorer's factor, the fit the row was scored from: the levels of the
        pipeline's factors and the seed), ``weight`` (the
        window's scored days, or a fold's rows) and ``y``; then per factor
        ``<factor> value``, its level in absolute units: a number when every
        level moves one field to a number, the level's name otherwise; then
        one column per column of the stage's model but the intercept, in
        sum-to-zero coding and named as ``ml_lab.terms.model`` labels them: a
        numeric factor's steps from the reference, a categorical option's 1 with
        -1 at the reference, and their products for the terms past the main
        effects. A fit without a score has no rows.

    Raises
    ------
    Refused
        When the stage is not registered or not read, or ``chunks`` is less than
        one.
    """
    if chunks < 1:
        raise Refused(f"chunks={chunks}: a window is cut into one or more chunks")
    metric = metric or stage.deciding
    levels = stage.layout.levels
    metrics = stage.evaluation.scorer.metrics
    scores = stages.run_scores(ledger, stage)
    fit = _model(stage, scores)
    registered = stages.registration(ledger, stage)
    weights = {w["label"]: w["days"] for w in registered["windows"]}
    values = {held["name"]: _values(held) for held in registered["factors"]}
    rows: list[dict[str, Any]] = []
    for i, seeds in enumerate(scores):
        said = registered["treatments"][i]["said"]
        absolute = {
            f"{name} value": _absolute(values[name], int(level), said[name])
            for name, level in zip(stage.layout.factors, levels[i], strict=True)
        }
        coded = dict(zip(fit.labels[1:], map(float, fit.design[i, 1:]), strict=True))
        plot = "|".join(
            str(int(level))
            for factor, level in zip(stage.factors, levels[i], strict=True)
            if factor.whole or (stage.scored and not factor.scorer)
        )
        for seed, score in seeds.items():
            folds = score["payload"]["folds"]
            if chunks == 1:
                parts = [[fold["metrics"][metric]] for fold in folds]
            else:
                series, fold_rows = analytics._table(ledger, score["id"])
                cuts = np.cumsum([0, *fold_rows])
                parts = [
                    [
                        float(metrics(part.copy())[metric])
                        for part in np.array_split(series[lo:hi], chunks)
                    ]
                    for lo, hi in zip(cuts, cuts[1:], strict=False)
                ]
            for fold, held in zip(folds, parts, strict=True):
                for chunk, value in enumerate(held):
                    rows.append(
                        {
                            "treatment": registered["treatments"][i]["name"] or str(i),
                            "seed": seed,
                            "window": fold["label"],
                            "chunk": chunk,
                            "plot": f"{plot}#{seed}" if stage.scored else plot,
                            "weight": weights[fold["label"]] / len(held),
                            "y": float(value),
                            **absolute,
                            **coded,
                        }
                    )
    return pl.DataFrame(rows)


def describe(
    frame: pl.DataFrame,
    columns: Sequence[str],
    *,
    terms: Mapping[str, Sequence[str]] | None = None,
    comparisons: Mapping[str, Mapping[str, float]] | None = None,
    methods: Sequence[str] = METHODS,
) -> Mixed:
    """Fit the mixed model to a long table.

    Parameters
    ----------
    frame : pl.DataFrame
        One row per treatment, seed, window and chunk, as ``table`` returns it.
    columns : Sequence[str]
        The coded columns to fit as fixed effects.
    terms : Mapping[str, Sequence[str]], optional
        Per term, its columns: each term gets one variance for how it differs by
        window, shared over its columns. Every column is its own term when not
        given.
    comparisons : Mapping[str, Mapping[str, float]], optional
        What to report: per name, a combination of the fixed coefficients as
        column to weight. Every column's own coefficient when not given.
    methods : Sequence[str], optional
        The optimisers to fit with, at least two.

    Returns
    -------
    Mixed
        The fit with the highest restricted log likelihood.

    Raises
    ------
    Refused
        When statsmodels is not installed, fewer than two optimisers are given, a
        column is missing, there are fewer than three windows, or no optimiser
        returns a fit.
    """
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError as missing:
        raise Refused(
            "the mixed model needs statsmodels: pip install 'ml-lab[mixed]'"
        ) from missing
    terms = {c: [c] for c in columns} if terms is None else terms
    comparisons = {c: {c: 1.0} for c in columns} if comparisons is None else comparisons
    held = ["window", "chunk", "treatment", "y", *columns]
    named = [c for group in (*terms.values(), *comparisons.values()) for c in group]
    absent = [c for c in held if c not in frame]
    absent += [c for c in dict.fromkeys(named) if c not in columns]
    if len(methods) < 2 or absent or frame["window"].n_unique() < 3:
        raise Refused(
            "the mixed model takes at least two optimisers, three windows and the "
            f"columns {held}; got methods {list(methods)}, missing {absent}, "
            f"{frame['window'].n_unique() if 'window' in frame else 0} windows"
        )
    safe = {name: f"x{i}" for i, name in enumerate(columns)}
    data = pd.DataFrame(
        {
            "y": frame["y"].to_numpy(),
            "window": frame["window"].cast(pl.String).to_numpy(),
            **{safe[name]: frame[name].to_numpy().astype(float) for name in columns},
        }
    )
    components: dict[str, str] = {}
    chunk = frame["chunk"].cast(pl.String)
    treatment = frame["treatment"].cast(pl.String)
    if chunk.n_unique() > 1:
        data["chunk"] = ("b" + chunk).to_numpy()
        components["chunk"] = "0 + C(chunk)"
    plot = frame["plot"].cast(pl.String) if "plot" in frame else None
    if plot is not None and plot.n_unique() > 1:
        data["plot"] = ("p" + plot).to_numpy()
        components["plot"] = "0 + C(plot)"
    cells = frame.group_by(["window", "chunk", "treatment"]).len()["len"]
    if cells.to_numpy().max() > 1:
        data["cell"] = (chunk + "|" + treatment).to_numpy()
        components["cell"] = "0 + C(cell)"
    slopes = {f"t{i}": name for i, name in enumerate(terms)}
    components |= {
        key: "0 + " + " + ".join(safe[c] for c in terms[name])
        for key, name in slopes.items()
    }
    formula = "y ~ " + " + ".join(safe.values())
    fits: dict[str, Any] = {}
    for method in methods:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fits[method] = smf.mixedlm(
                    formula,
                    data,
                    groups="window",
                    re_formula="1",
                    vc_formula=components,
                ).fit(reml=True, method=method)
            except (ValueError, np.linalg.LinAlgError):
                continue
    fits = {m: f for m, f in fits.items() if np.isfinite(f.llf)}
    if not fits:
        raise Refused(
            f"no optimiser among {list(methods)} fitted the mixed model; the read "
            "stands without it"
        )
    likelihoods = {m: float(f.llf) for m, f in fits.items()}
    method = max(likelihoods, key=lambda m: likelihoods[m])
    best = fits[method]
    fixed = list(safe.values())
    beta = best.params[fixed].to_numpy()
    covariance = best.cov_params().loc[fixed, fixed].to_numpy()
    return Mixed(
        terms=tuple(
            _compared(name, [weights.get(c, 0.0) for c in columns], beta, covariance)
            for name, weights in comparisons.items()
        ),
        components=_components(best, slopes),
        method=method,
        likelihoods=likelihoods,
        agreed=len(fits) == len(methods)
        and max(likelihoods.values()) - min(likelihoods.values()) <= AGREE,
        rows=len(data),
    )


def fit(
    ledger: Ledger, stage: Stage, metric: str | None = None, chunks: int = 1
) -> Mixed:
    """The mixed model of a read stage: ``describe`` on ``table``, with the
    stage's terms and the comparisons its read reports.

    Raises
    ------
    Refused
        As ``table`` and ``describe`` refuse.
    """
    frame = table(ledger, stage, metric, chunks)
    fit = _model(stage, stages.run_scores(ledger, stage))
    columns = list(fit.labels[1:])
    compare, moves = reads._comparisons(stage.layout, fit)
    comparisons = {
        _named(stage, move.factor, move.level): dict(
            zip(columns, map(float, row[1:]), strict=True)
        )
        for move, row in zip(moves, compare, strict=True)
    }
    comparisons |= {
        label: dict(zip(columns, map(float, row[1:]), strict=True))
        for (_, label), row in zip(fit.named, fit.contrasts, strict=True)
    }
    grouped = {term.name: [fit.labels[c] for c in term.columns] for term in fit.terms}
    return describe(frame, columns, terms=grouped, comparisons=comparisons)


# Private Functions ==================================================================


def _model(stage: Stage, scores: Sequence[Mapping[int, Any]]) -> Model:
    """The stage's model on the treatments that have a score, as its read fitted
    it.
    """
    held = np.array([bool(seeds) for seeds in scores])
    return model(stage.layout, stage.terms, None if held.all() else held)


def _values(factor: Mapping[str, Any]) -> dict[int, float] | None:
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


def _absolute(numbers: dict[int, float] | None, level: int, said: str) -> float | str:
    return said if numbers is None else numbers[level]


def _named(stage: Stage, factor: str, level: int) -> str:
    """A comparison's name: the factor, with the option when it has several."""
    column = next(f.column for f in stage.factors if f.name == factor)
    if column.numeric or column.options == 1:
        return factor
    return f"{factor}[{level}]"


def _compared(
    name: str, weights: Sequence[float], beta: np.ndarray, covariance: np.ndarray
) -> Term:
    """A combination of the fixed coefficients with its standard error."""
    row = np.asarray(weights, dtype=np.float64)
    effect = float(row @ beta)
    se = float(np.sqrt(max(float(row @ covariance @ row), 0.0)))
    return Term(name, effect, se, effect / se if se > 0 else float("nan"))


def _components(best: Any, slopes: Mapping[str, str]) -> dict[str, float]:
    """The standard deviation of each random part and of the residual."""
    out = {"window": float(np.sqrt(max(float(best.cov_re.iloc[0, 0]), 0.0)))}
    for name, variance in zip(best.model.exog_vc.names, best.vcomp, strict=True):
        if name in slopes:
            name = f"{slopes[name]} by window"
        out[name] = float(np.sqrt(max(float(variance), 0.0)))
    out["residual"] = float(np.sqrt(best.scale))
    return out
