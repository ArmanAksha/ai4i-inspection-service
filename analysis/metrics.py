"""Shared inspection metric and the result contract for model evaluations.

data_checks.py and feasibility.py both import from here and never from each
other, so either one can be changed or replaced on its own.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET = "Machine failure"
MACHINES, BUDGET, SHIFTS, SEED = 200, 10, 2000, 42


@dataclass(frozen=True)
class ModelEvaluationResult:
    """What a model evaluation returns, whichever model produced it.

    predictions has one row per scored record: UDI, risk_score and actual.
    f1_score and feature_importance are optional. Nothing uses them yet.
    """

    recall_at_10: float
    precision_at_10: float
    predictions: pd.DataFrame
    f1_score: float | None = None
    feature_importance: pd.DataFrame | None = None


def recall_at_budget(rows: pd.DataFrame, score: pd.Series) -> tuple[float, float]:
    """Pooled recall and precision over simulated shifts.

    One shift is 200 rows drawn without replacement. The 10 highest scores
    are inspected. Ties are broken at random.
    """
    rng = np.random.default_rng(SEED)
    y = rows[TARGET].to_numpy()
    s = score.to_numpy(dtype=float)
    caught = failures = 0
    for _ in range(SHIFTS):
        idx = rng.choice(len(rows), MACHINES, replace=False)
        order = np.lexsort((rng.random(MACHINES), -s[idx]))
        caught += y[idx[order[:BUDGET]]].sum()
        failures += y[idx].sum()
    return caught / failures, caught / (SHIFTS * BUDGET)
