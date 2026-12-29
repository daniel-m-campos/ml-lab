"""The pre-step on worlds whose right answers are planted (``tests/drifting.py``)."""

from __future__ import annotations

import dataclasses
import math
import pathlib

import numpy as np
import pytest

from ml_lab import analytics, sizing
from ml_lab.dataset import Dataset
from ml_lab.ledger import Ledger, Refused
from tests import drifting

REPO = pathlib.Path(__file__).resolve().parents[1]
TURN = 2 * math.pi / 1200


@pytest.fixture(autouse=True)
def actor(monkeypatch):
    monkeypatch.setenv("ML_LAB_ACTOR", "tester")


@pytest.fixture
def ledger(tmp_path) -> Ledger:
    return Ledger(tmp_path / "ml-lab")


def _plan(**fields) -> sizing.Prestep:
    base = sizing.Prestep(
        reference=drifting.reference,
        seeds=(drifting.seeded(1), drifting.seeded(2)),
        scorer=drifting.scorer,
        metric="money",
        statistic="ic",
        target_effect=0.05,
        tolerance=0.01,
        first_block=drifting.day(380),
        block=20,
        windows=(10, 30, 240),
        labelled={"loud": drifting.LOUD_DATES},
    )
    return dataclasses.replace(base, **fields)


def _size(ledger: Ledger, plan: sizing.Prestep, rows: Dataset) -> sizing.Sizing:
    dataset = drifting.ingest(ledger, rows)
    return sizing.prestep(ledger, plan, dataset, code_root=REPO)


def _means(*scales: float) -> sizing.Prestep:
    """A plan for the plain functions: one column, its mean as both metrics."""
    scorer = dataclasses.replace(
        drifting.scorer, metrics=lambda s: {"money": s.mean(), "ic": s.mean()}
    )
    return _plan(scorer=scorer, dependence=1)


@pytest.fixture(scope="module")
def still(tmp_path_factory) -> tuple[Ledger, sizing.Sizing]:
    """The default plan read once on the still world, with the ledger it wrote."""
    ledger = Ledger(tmp_path_factory.mktemp("still") / "ml-lab")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ML_LAB_ACTOR", "tester")
        return ledger, _size(ledger, _plan(), drifting.world(turn=0.0))


# A still world: history is worth what least squares says, and a fit does not age ======


def test_a_still_world_needs_history_and_never_ages(still):
    _, read = still
    by_window = {w.dates: w for w in read.windows}
    for window in (10, 30):
        planted = drifting.QUALITY * (drifting.kept(500) - drifting.kept(window))
        assert by_window[window].low < planted < by_window[window].high
        assert by_window[window].verdict(0.01) == "costs"
    assert by_window[240].verdict(0.01) == "affordable"
    assert read.split.train_floor == 240 and read.split.rolling is None
    assert {a.verdict(0.01) for a in read.ages} == {"affordable"}
    assert read.split.refit_is_tested_limit
    assert read.split.refit_every == 20 * 7


def test_the_reads_size_a_walk_forward_over_every_date(still):
    ledger, read = still

    walk = sizing.walk_forward(ledger, read)

    assert (walk.history, walk.window, walk.rolling) == (240, 140, None)
    assert walk.windows == (drifting.DATES - 240) // 140
    assert walk.split.first_cutoff == drifting.day(240)
    assert (walk.split.step, walk.split.test_units) == (140, 140)
    assert walk.split.train_units is None
    assert "4 windows give 16 sign patterns" in walk.markdown()


# A turning world: old rows mislead, and a fit ages at a known rate ====================


def test_a_turning_world_ages_at_the_planted_rate(ledger):
    plan = _plan(windows=(30, 60), first_block=drifting.day(200))
    read = _size(ledger, plan, drifting.world(turn=TURN))
    assert {w.verdict(plan.tolerance) for w in read.windows} == {"gains"}
    assert read.split.rolling in plan.windows
    assert "fit on a rolling window" in read.markdown()
    walk = sizing.walk_forward(ledger, read)
    assert walk.split.train_units == read.split.rolling
    assert f"train on the last {read.split.rolling} dates" in walk.markdown()
    assert len(walk.split.folds(drifting.world(turn=TURN))) == walk.windows
    for age in read.ages:
        planted = drifting.stale_loss(TURN, 60, 20, age.dates)
        slack = 1.5 * (age.high - age.low) / 2
        assert abs(age.delta - planted) < slack
    planted = {
        k: drifting.stale_loss(TURN, 60, 20, k) for k in (a.dates for a in read.ages)
    }
    first_large = min(k for k, lost in planted.items() if lost > plan.tolerance)
    assert read.split.refit_every <= first_large
    assert not read.split.refit_is_tested_limit


# The noise read =======================================================================


def test_the_noise_read_recovers_a_planted_spread():
    """4% of dates five times as loud: the deviation is sqrt(0.96 + 0.04 * 25)."""
    random = np.random.default_rng(1)
    scale = np.where(np.arange(5000) % 25 == 0, 5.0, 1.0)
    pair = (scale * random.standard_normal(5000), np.zeros(5000))
    planted = math.sqrt(0.96 + 0.04 * 25)
    plan = _means()
    for read in sizing.noise([pair], plan, (20, 80, 320)):
        assert read.se == pytest.approx(planted / math.sqrt(read.dates), rel=0.1)
    needed = sizing.dates_needed([pair], plan, effect=0.25)
    assert needed == pytest.approx((2.80 * planted / 0.25) ** 2, rel=0.12)


def test_a_short_window_understates_its_own_noise():
    random = np.random.default_rng(2)
    scale = np.where(random.random(6000) < 0.04, 5.0, 1.0)
    d = scale * random.standard_normal(6000)
    (whole,) = sizing.noise([(d, np.zeros(6000))], _means(), (20,))
    inside = [w.std(ddof=1) / math.sqrt(20) for w in d.reshape(-1, 20)]
    assert np.median(inside) < 0.85 * whole.se


def test_two_models_that_predict_the_same_are_refused():
    same = np.ones(100)
    with pytest.raises(Refused, match="never moves"):
        sizing.noise([(same, same)], _means(), (20,))


# Unequal dates ========================================================================


def test_loud_dates_carry_their_planted_share(still):
    _, read = still
    (loud,) = read.shares
    share = 0.04 * drifting.LOUD**2 / (0.04 * drifting.LOUD**2 + 0.96)
    assert loud.of_dates == pytest.approx(0.04)
    assert loud.of_metric == pytest.approx(share, abs=0.15)
    assert loud.of_difference == pytest.approx(share, abs=0.15)
    assert sum(read.labels_in["loud"].values()) == len(drifting.LOUD_DATES)


# The recommendation ===================================================================


def _loss(dates: int, delta: float, half: float) -> sizing.Loss:
    interval = (delta, delta - half, delta + half)
    return sizing.Loss(dates, *interval, *interval)


def _pair(n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    return np.random.default_rng(3).standard_normal(n), np.zeros(n)


def test_an_unresolved_loss_is_not_an_affordable_one():
    """The noisy read that resolves nothing must not buy the shortest window."""
    vague, sharp = _loss(20, 0.005, 0.05), _loss(20, 0.0, 0.004)
    assert vague.low <= 0 and vague.verdict(0.01) == "not shown"
    assert sharp.verdict(0.01) == "affordable"
    plan = _means()
    split = sizing.recommend(plan, [vague], [vague], [_pair()], 1000, 100)
    assert split.train_floor is None and split.refit_every == 20
    split = sizing.recommend(plan, [sharp], [sharp], [_pair()], 1000, 100)
    assert split.train_floor == 20 and split.refit_is_tested_limit


def test_the_floor_needs_every_longer_window_to_be_affordable():
    losses = [_loss(20, 0.0, 0.004), _loss(60, 0.02, 0.004), _loss(120, 0.0, 0.004)]
    split = sizing.recommend(_means(), losses, [], [_pair()], 1000, 100)
    assert split.train_floor == 120


def test_a_length_the_dataset_cannot_afford_is_a_direction_check():
    good = [_loss(100, 0.0, 0.004)]
    plan = dataclasses.replace(_means(), target_effect=0.2)
    split = sizing.recommend(plan, good, [], [_pair()], 1000, 100)
    assert split.kind == sizing.CONFIRMATION
    assert split.val >= split.val_needed and split.val % split.refit_every == 0
    assert split.val_smallest_effect <= 0.2 and split.val_power > 0.78
    short = sizing.recommend(plan, good, [], [_pair()], 200, 100)
    assert short.kind == sizing.DIRECTION and short.val == 100
    assert short.val_smallest_effect > 0.2 and short.val_power < 0.6


# The provisional test range, the memo and the refusals ================================


def test_the_reads_never_see_the_provisional_test_range(tmp_path):
    rows = drifting.world(turn=TURN)
    plan = _plan(windows=(30, 60), ages=2, lengths=(20,))
    clean = _size(Ledger(tmp_path / "a"), plan, rows)
    columns = {k: v.copy() for k, v in rows.columns.items()}
    columns["y"][(drifting.DATES - drifting.HELD) * drifting.PER :] = 1e6
    spoiled = _size(Ledger(tmp_path / "b"), plan, Dataset(columns, rows.ts))
    assert clean.dataset != spoiled.dataset
    assert clean.windows == spoiled.windows and clean.ages == spoiled.ages
    assert clean.noise == spoiled.noise and clean.split == spoiled.split


def test_the_staleness_curve_costs_one_fit_an_age(still):
    ledger, _ = still
    plan = _plan()
    blocks = (drifting.DATES - drifting.HELD - 380) // plan.block
    curve = blocks * (1 + len(plan.windows))
    (row,) = ledger.sql("SELECT COUNT(*) AS n FROM event_fit")
    assert row["n"] == curve + plan.ages + blocks * len(plan.seeds)
    before = len(ledger.events())
    _size(ledger, plan, drifting.world(turn=0.0))
    assert len(ledger.events()) == before, "a repeat must write nothing"


def test_a_plan_the_reads_cannot_answer_is_refused(ledger):
    rows = drifting.world(turn=0.0)
    for fields, why in {
        "history": ({"first_block": drifting.day(300)}, "needs 360"),
        "pair": ({"seeds": ()}, "the noise read pairs two"),
        "candidate": (
            {
                "seeds": (
                    dataclasses.replace(
                        drifting.reference, params=drifting.Params(0.1, 1)
                    ),
                )
            },
            "a seed differs in one field",
        ),
        "rows": (
            {"scorer": dataclasses.replace(drifting.scorer, series=drifting.by_row)},
            "one row per date",
        ),
    }.values():
        with pytest.raises(Refused, match=why):
            _size(ledger, _plan(**fields), rows)
    held = drifting.ingest(ledger, rows, "held", val_from=drifting.day(700))
    with pytest.raises(Refused, match="no val_from"):
        sizing.prestep(ledger, _plan(), held, code_root=REPO)


def test_the_table_names_a_direction_check_and_the_seed_caveat(still):
    ledger, _ = still
    text = _size(
        ledger, _plan(target_effect=0.001), drifting.world(turn=0.0)
    ).markdown()
    assert "a **direction check**" in text and "is not a confirmation" in text
    assert "read this length as a minimum" in text
    assert f"{analytics.POWER:.0%} power" in text
