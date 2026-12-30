"""A study without a clock: the still world's rows with their dates taken away, so a
block is a fold of rows. The reference leaves the first feature out, which holds
half the signal, so using it is a change with a real gain.
"""

from __future__ import annotations

import dataclasses

from ml_lab.dataset import Dataset, record
from ml_lab.experiment import Evaluation, Scorer
from ml_lab.ledger import Ledger
from ml_lab.splits import ContiguousKFold
from ml_lab.stages import Factor, Stage
from tests import drifting, factored

ROWS, TRAIN = 18_000, 15_000

scorer = Scorer(
    drifting.by_row, drifting.averages, {"money": "max", "ic": "max"}, ("money", "ic")
)
reference = factored.reference.with_params(skip=1).named("ols without the first")
first = Factor("first", options=(reference.with_params(skip=0).named("with it"),))
jitter = Factor("jitter", field="jitter", centre=0.6, step=0.4)
salt = Factor("salt", options=(reference.with_params(salt=1),))
evaluation = Evaluation(
    "clockless", ContiguousKFold(10, train_size=TRAIN), scorer, name="ten folds"
)


def ingest(ledger: Ledger, held_back: bool = True) -> str:
    rows = drifting.world(turn=0.0)
    columns = {k: v[:ROWS] for k, v in rows.columns.items()}
    kept = Dataset(columns if held_back else {k: v[:TRAIN] for k, v in columns.items()})
    return record(
        ledger,
        kept,
        source="clockless",
        targets=("y",),
        val_from=TRAIN if held_back else None,
    )


def stage(**fields) -> Stage:
    base = Stage(
        name="screen",
        question="does the first feature, less jitter or another salt help?",
        evaluation=evaluation,
        reference=reference,
        factors=(first, jitter, salt),
        deciding="money",
        effects=(0.05,),
        spread=0.05,
        seeds=(1, 2),
        seeded=factored.seeded,
    )
    return dataclasses.replace(base, **fields)
