"""A mixed model beside the read, as description.

The read decides: it is the plain test of each effect against its scatter across
windows, with the selection corrected. The mixed model is fitted beside it to say
where the noise is, in one row per run (a combination and a seed), window and block:

- fixed effects: the factors, and groups of aliased pairs when asked for;
- random parts: the window, a block within its window, a combination within its
  block, and each factor's own slope by window;
- the residual: the noise between seeds of one combination in one block.

Leaving out the combination within its block treats seeds as independent runs and
understates every standard error, so that part is kept whenever a combination has
several seeds. A slope by block is not identifiable with one or two blocks a window
and is not fitted. An optimiser can report convergence well short of the optimum,
so the model is fitted with at least two and the higher likelihood is kept. On a
balanced design the model agrees with the read, which is why the read decides. It
needs statsmodels: ``pip install ml-lab[mixed]``.

Examples
--------
>>> described = fit(ledger, batch, blocks=2)  # doctest: +SKIP
>>> print(described.markdown())  # doctest: +SKIP
"""

from __future__ import annotations

import dataclasses
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from ml_lab import analytics, batches
from ml_lab.batches import Batch
from ml_lab.ledger import Ledger, Refused

METHODS = ("powell", "lbfgs")
AGREE = 0.01
"""How far below the best log likelihood another optimiser may stop and still be
said to agree."""
WORDS = {
    "window": "a window's own level, the same for every run in it",
    "block": "a block's level within its window",
    "plot": "a whole plot's level: the runs sharing one level of the expensive factor",
    "cell": "a combination's level within its block, shared by its seeds",
    "residual": "the noise between seeds of one combination in one block",
}


@dataclasses.dataclass(frozen=True)
class Term:
    """One fixed effect.

    Attributes
    ----------
    name : str
        The factor's column, or two joined by ``:`` for an aliased pair.
    effect : float
        The coefficient: the response's change per coded unit, in its own units.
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
        ``window``, ``block``, ``plot``, ``cell``, ``<factor> by window`` and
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
                factor = name.removesuffix(" by window")
                said = f"how much the effect of {factor} differs from window to window"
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
    ledger: Ledger, batch: Batch, metric: str | None = None, blocks: int = 1
) -> pl.DataFrame:
    """A read batch as one row per run, window and block.

    Parameters
    ----------
    ledger : Ledger
        The study's ledger.
    batch : Batch
        A batch that was read.
    metric : str, optional
        The response; the deciding one when not given.
    blocks : int, optional
        The equal consecutive parts each window's scored rows are cut into. With
        more than one, the metric is computed again on each part of the stored
        series, as the scorer computes it per window.

    Returns
    -------
    pl.DataFrame
        The columns ``combination``, ``seed``, ``window``, ``block``, ``plot``
        (the levels of the whole-plot factors, empty without any) and ``y``, then
        one coded column per numeric factor (-1, 0, 1), per categorical factor
        with one option (0, 1), and per option of one with several
        (``<factor>_<option>``).

    Raises
    ------
    Refused
        When the batch is not registered or not read, or ``blocks`` is less than
        one.
    """
    if blocks < 1:
        raise Refused(f"blocks={blocks}: a window is cut into one or more blocks")
    metric = metric or batch.deciding
    levels = batch.layout.levels
    combinations = batch.combinations
    metrics = batch.evaluation.scorer.metrics
    rows: list[dict[str, Any]] = []
    for i, seeds in enumerate(batches.run_scores(ledger, batch)):
        coded = _coded(batch, levels[i])
        plot = "|".join(
            str(int(level))
            for factor, level in zip(batch.factors, levels[i], strict=True)
            if factor.whole
        )
        for seed, score in seeds.items():
            folds = score["payload"]["folds"]
            if blocks == 1:
                parts = [[fold["metrics"][metric]] for fold in folds]
            else:
                series, fold_rows = analytics._table(ledger, score["id"])
                cuts = np.cumsum([0, *fold_rows])
                parts = [
                    [
                        float(metrics(part.copy())[metric])
                        for part in np.array_split(series[lo:hi], blocks)
                    ]
                    for lo, hi in zip(cuts, cuts[1:], strict=False)
                ]
            for fold, held in zip(folds, parts, strict=True):
                for block, value in enumerate(held):
                    rows.append(
                        {
                            "combination": combinations[i].name or str(i),
                            "seed": seed,
                            "window": fold["label"],
                            "block": block,
                            "plot": plot,
                            "y": float(value),
                            **coded,
                        }
                    )
    return pl.DataFrame(rows)


def describe(
    frame: pl.DataFrame,
    factors: Sequence[str],
    *,
    pairs: Sequence[tuple[str, str]] = (),
    methods: Sequence[str] = METHODS,
) -> Mixed:
    """Fit the mixed model to a long table.

    Parameters
    ----------
    frame : pl.DataFrame
        One row per run, window and block, as ``table`` returns it.
    factors : Sequence[str]
        The coded columns to fit as fixed effects, each with a slope by window.
    pairs : Sequence[tuple[str, str]], optional
        Two-factor interactions to add as fixed effects: one pair from each group
        of aliased pairs the design can read.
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
    held = ["window", "block", "combination", "y", *factors]
    absent = [c for c in held + [c for pair in pairs for c in pair] if c not in frame]
    if len(methods) < 2 or absent or frame["window"].n_unique() < 3:
        raise Refused(
            "the mixed model takes at least two optimisers, three windows and the "
            f"columns {held}; got methods {list(methods)}, missing {absent}, "
            f"{frame['window'].n_unique() if 'window' in frame else 0} windows"
        )
    safe = {name: re.sub(r"\W", "_", name) for name in factors}
    data = pd.DataFrame(
        {
            "y": frame["y"].to_numpy(),
            "window": frame["window"].cast(pl.String).to_numpy(),
            **{safe[name]: frame[name].to_numpy().astype(float) for name in factors},
        }
    )
    fixed = list(safe.values())
    names = dict(zip(fixed, factors, strict=True))
    for a, b in pairs:
        column = f"{safe[a]}_x_{safe[b]}"
        data[column] = data[safe[a]] * data[safe[b]]
        fixed.append(column)
        names[column] = f"{a}:{b}"
    components: dict[str, str] = {}
    block = frame["block"].cast(pl.String)
    combination = frame["combination"].cast(pl.String)
    if block.n_unique() > 1:
        data["block"] = ("b" + block).to_numpy()
        components["block"] = "0 + C(block)"
    plot = frame["plot"].cast(pl.String) if "plot" in frame else None
    if plot is not None and plot.n_unique() > 1:
        data["plot"] = ("p" + plot).to_numpy()
        components["plot"] = "0 + C(plot)"
    cells = frame.group_by(["window", "block", "combination"]).len()["len"]
    if cells.to_numpy().max() > 1:
        data["cell"] = (block + "|" + combination).to_numpy()
        components["cell"] = "0 + C(cell)"
    components |= {f"{column}_window": f"0 + {column}" for column in safe.values()}
    formula = "y ~ " + " + ".join(fixed)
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
    return Mixed(
        terms=tuple(
            Term(
                names[column],
                float(best.params[column]),
                float(best.bse[column]),
                float(best.params[column] / best.bse[column]),
            )
            for column in fixed
        ),
        components=_components(best, names),
        method=method,
        likelihoods=likelihoods,
        agreed=len(fits) == len(methods)
        and max(likelihoods.values()) - min(likelihoods.values()) <= AGREE,
        rows=len(data),
    )


def fit(
    ledger: Ledger,
    batch: Batch,
    metric: str | None = None,
    blocks: int = 1,
    pairs: Sequence[tuple[str, str]] = (),
) -> Mixed:
    """The mixed model of a read batch: ``describe`` on ``table``, every coded
    column a fixed effect.

    Raises
    ------
    Refused
        As ``table`` and ``describe`` refuse.
    """
    frame = table(ledger, batch, metric, blocks)
    known = {"combination", "seed", "window", "block", "plot", "y"}
    return describe(frame, [c for c in frame.columns if c not in known], pairs=pairs)


# Private Functions ==================================================================


def _coded(batch: Batch, levels: Sequence[int]) -> dict[str, float]:
    """A run's coded columns: a numeric factor's level index, an indicator per
    option of a categorical one.
    """
    out: dict[str, float] = {}
    for factor, level in zip(batch.factors, levels, strict=True):
        if factor.numeric or len(factor.options) == 1:
            out[factor.name] = float(level)
        else:
            for code in factor.codes:
                out[f"{factor.name}_{code}"] = float(level == code)
    return out


def _components(best: Any, names: Mapping[str, str]) -> dict[str, float]:
    """The standard deviation of each random part and of the residual."""
    out = {"window": float(np.sqrt(max(float(best.cov_re.iloc[0, 0]), 0.0)))}
    for name, variance in zip(best.model.exog_vc.names, best.vcomp, strict=True):
        if name.endswith("_window"):
            name = f"{names[name.removesuffix('_window')]} by window"
        out[name] = float(np.sqrt(max(float(variance), 0.0)))
    out["residual"] = float(np.sqrt(best.scale))
    return out
