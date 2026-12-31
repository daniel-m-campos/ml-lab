"""ml-lab: a local-first ledger of experimentation on frozen datasets."""

from __future__ import annotations

import importlib.metadata

from ml_lab.analytics import (
    effects,
    leave_one_out,
    paired,
    paired_metric,
    paired_sets,
    predictions,
    smallest_detectable,
)
from ml_lab.dataset import Dataset, FitView, Range, Segments, load, record
from ml_lab.experiment import (
    Evaluation,
    Fitted,
    Pipeline,
    Prepared,
    Scorer,
    changes,
    factorial,
    mean_blend,
    merge,
    pipeline_fields,
    rank_blend,
)
from ml_lab.ledger import Ledger, note
from ml_lab.reads import Rule
from ml_lab.splits import Fold, inner_split
from ml_lab.stages import Factor, Response, Stage

__version__ = importlib.metadata.version("ml-lab")
__all__ = [
    # declaring a study: the ledger, its datasets, pipelines and evaluations
    "Ledger",
    "Dataset",
    "record",
    "Pipeline",
    "Prepared",
    "Scorer",
    "Evaluation",
    # writing a pipeline's functions
    "FitView",
    "Fitted",
    "Fold",
    "Range",
    "Segments",
    "inner_split",
    "mean_blend",
    "rank_blend",
    # combining variants of one pipeline
    "merge",
    "factorial",
    "changes",
    "pipeline_fields",
    # declaring a stage: a design registered before its runs and read once
    "Stage",
    "Factor",
    "Response",
    "Rule",
    # reading the log back
    "load",
    "predictions",
    "paired",
    "paired_metric",
    "paired_sets",
    "smallest_detectable",
    "leave_one_out",
    "effects",
    "note",
]
