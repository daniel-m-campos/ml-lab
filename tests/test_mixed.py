"""The mixed model on tables whose variance components are planted."""

from __future__ import annotations

import pathlib

import numpy as np
import polars as pl
import pytest

from ml_lab import mixed, reports, runs, stages
from ml_lab.ledger import Ledger, Refused
from tests import factored

pytest.importorskip("statsmodels")
REPO = pathlib.Path(__file__).resolve().parents[1]
LEVELS = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


def _planted(windows: int = 40, chunks: int = 2, seeds: int = 3) -> pl.DataFrame:
    """Three factors: ``a`` helps by 0.5 everywhere, ``b`` not at all, ``c`` by
    -0.3 on average with a slope that differs by 0.6 from window to window.
    """
    random = np.random.default_rng(3)
    rows = []
    for w in range(windows):
        level, slope = random.normal(0, 1.0), random.normal(0, 0.6)
        for chunk in range(chunks):
            within = random.normal(0, 0.5)
            for i, (a, b, c) in enumerate(LEVELS):
                cell = random.normal(0, 0.3)
                for seed in range(seeds):
                    y = 0.5 * a + (slope - 0.3) * c + level + within + cell
                    rows.append(
                        {
                            "treatment": f"c{i}",
                            "seed": seed,
                            "window": f"w{w}",
                            "chunk": chunk,
                            "plot": "",
                            "y": y + random.normal(0, 0.2),
                            "a": float(a),
                            "b": float(b),
                            "c": float(c),
                        }
                    )
    return pl.DataFrame(rows)


def test_planted_effects_and_components_are_recovered():
    described = mixed.describe(_planted(), ["a", "b", "c"])
    terms = {t.name: t for t in described.terms}
    sd = described.components

    assert terms["a"].effect == pytest.approx(0.5, abs=0.03) and terms["a"].z > 10
    assert abs(terms["b"].z) < 2.5
    assert terms["c"].effect == pytest.approx(-0.3, abs=0.25)
    assert sd["c by window"] == pytest.approx(0.6, rel=0.3)
    assert sd["a by window"] < 0.1 and sd["b by window"] < 0.1
    assert sd["cell"] == pytest.approx(0.3, rel=0.25)
    assert sd["residual"] == pytest.approx(0.2, rel=0.1)
    assert sd["chunk"] == pytest.approx(0.5, rel=0.3)
    assert set(described.likelihoods) == set(mixed.METHODS)
    assert described.likelihoods[described.method] == max(
        described.likelihoods.values()
    )


def test_a_slope_that_differs_by_window_widens_its_standard_error():
    terms = {t.name: t for t in mixed.describe(_planted(), ["a", "b", "c"]).terms}

    assert terms["c"].se > 3 * terms["a"].se


def test_one_chunk_and_one_seed_drop_the_parts_they_cannot_show():
    frame = _planted(windows=12, chunks=1, seeds=1)
    frame = frame.with_columns((pl.col("a") * pl.col("b")).alias("a:b"))

    described = mixed.describe(frame, ["a", "b", "c", "a:b"])

    assert "chunk" not in described.components and "cell" not in described.components
    assert [t.name for t in described.terms] == ["a", "b", "c", "a:b"]
    assert "a:b by window" in described.components
    assert "the noise between seeds" in "\\n".join(described.words())
    assert "| a:b |" in described.markdown()


def test_a_term_shares_one_variance_and_a_comparison_combines_coefficients():
    frame = _planted(windows=12, chunks=1, seeds=2)

    described = mixed.describe(
        frame,
        ["a", "b", "c"],
        terms={"ab": ["a", "b"], "c": ["c"]},
        comparisons={"a twice": {"a": 2.0}, "a less c": {"a": 1.0, "c": -1.0}},
    )
    plain = {t.name: t for t in mixed.describe(frame, ["a", "b", "c"]).terms}
    terms = {t.name: t for t in described.terms}

    assert set(described.components) == {
        "window",
        "cell",
        "ab by window",
        "c by window",
        "residual",
    }
    assert terms["a twice"].effect == pytest.approx(2 * plain["a"].effect, rel=0.02)
    assert terms["a less c"].effect == pytest.approx(
        plain["a"].effect - plain["c"].effect, rel=0.02
    )
    with pytest.raises(Refused, match=r"missing \['d'\]"):
        mixed.describe(frame, ["a", "b", "c"], terms={"d": ["d"]})


def test_an_optimiser_that_stops_short_is_reported_and_the_better_fit_kept():
    """On this table lbfgs reports convergence several units of log likelihood
    short of powell, which is why two are fitted.
    """
    described = mixed.describe(_planted(), ["a", "b", "c"])

    short = described.likelihoods["powell"] - described.likelihoods["lbfgs"]
    assert described.method == "powell" and short > 1
    assert not described.agreed
    assert "did not agree" in described.markdown()


@pytest.mark.parametrize(
    ("frame", "kwargs", "message"),
    [
        (_planted(windows=2), {}, "three windows"),
        (_planted(windows=4), {"methods": ("powell",)}, "at least two optimisers"),
        (_planted(windows=4).drop("c"), {}, "missing \\['c'\\]"),
    ],
)
def test_describe_refuses_what_it_cannot_fit(frame, kwargs, message):
    with pytest.raises(Refused, match=message):
        mixed.describe(frame, ["a", "b", "c"], **kwargs)


def test_a_read_stage_is_described_by_window_and_chunk(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    stage = factored.stage()
    stages.register(ledger, stage)
    with pytest.raises(Refused, match="was not read"):
        mixed.table(ledger, stage)
    assert not runs.run(
        ledger, stage.pipelines, stage.evaluation, code_root=REPO
    ).failed
    result = stages.read(ledger, stage)

    whole = mixed.table(ledger, stage)
    halves = mixed.table(ledger, stage, chunks=2)
    described = mixed.fit(ledger, stage, chunks=2)

    assert whole.shape == (18 * 10, 13) and halves.shape == (18 * 10 * 2, 13)
    assert set(whole["jitter value"].unique()) == {0.2, 0.6, 1.0}
    assert whole["weight"].unique().to_list() == [60]
    assert halves["weight"].unique().to_list() == [30]
    assert set(whole["skip value"].unique()) == {0.0, 1.0}
    assert set(whole["jitter"].unique()) == {-1.0, 0.0, 1.0}
    assert set(whole["skip"].unique()) == {-1.0, 1.0}
    paired = halves.group_by(["treatment", "seed", "window"]).agg(pl.col("y").mean())
    joined = paired.join(whole, on=["treatment", "seed", "window"])
    assert np.allclose(joined["y"], joined["y_right"])
    terms = {t.name: t for t in described.terms}
    effects = {e.factor: e for e in result.read.effects}
    assert terms["skip"].effect == pytest.approx(effects["skip"].mean, rel=0.05)
    assert terms["jitter"].effect == pytest.approx(effects["jitter"].mean, rel=0.05)
    assert terms["skip"].z < -5


def test_an_uneven_stage_is_fitted_on_the_rows_it_has(tmp_path):
    ledger = Ledger(tmp_path / "ml-lab")
    factored.ingest(ledger)
    stage = factored.stage()
    stages.register(ledger, stage)
    gone = {stage.replicates[1][2].id, *(p.id for p in stage.replicates[3].values())}
    kept = [p for p in stage.pipelines if p.id not in gone]
    assert not runs.run(ledger, kept, stage.evaluation, code_root=REPO).failed
    result = stages.read(ledger, stage, uneven=True)

    frame = mixed.table(ledger, stage)
    described = mixed.fit(ledger, stage)
    text = reports.report(ledger, stage).markdown()

    assert len(frame) == 15 * 10
    terms = {t.name: t for t in described.terms}
    effects = {e.factor: e for e in result.read.effects}
    assert terms["skip"].effect == pytest.approx(effects["skip"].mean, rel=0.05)
    assert terms["skip"].z == pytest.approx(effects["skip"].t, rel=0.25)
    assert "The mixed model below weighs each row by what it has." in text
    assert "The mixed model is a cross-check: the read above decides." in text
