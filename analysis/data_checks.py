"""Reproduce the measured figures quoted in design.md.

Usage: python data_checks.py path/to/ai4i2020.csv
Needs pandas and numpy. No model is trained here.
"""
import sys

import numpy as np
import pandas as pd

MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TARGET = "Machine failure"
MACHINES, BUDGET, SHIFTS, SEED = 200, 10, 2000, 42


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


def main(path: str) -> None:
    df = pd.read_csv(path)
    print(f"rows {len(df)}, missing {int(df.isna().sum().sum())}, "
          f"unique Product ID {df['Product ID'].nunique()}")
    print(f"failures {df[TARGET].sum()} ({df[TARGET].mean():.2%})")

    any_mode = df[MODES].any(axis=1)
    print(f"failures with a mode flag set: {(any_mode & (df[TARGET] == 1)).sum()}")
    print(f"failures with no mode flag:    {(~any_mode & (df[TARGET] == 1)).sum()}")
    print(f"mode flag set but no failure:  {(any_mode & (df[TARGET] == 0)).sum()}")

    print("\nrecall@10 by held-out block of 2,000 consecutive rows")
    table = {}
    for block, rows in df.groupby((df["UDI"] - 1) // 2000):
        scores = {
            "random": pd.Series(0, index=rows.index),
            "tool wear": rows["Tool wear [min]"],
            "perfect": rows[TARGET],
        }
        table[block + 1] = {"failures": rows[TARGET].sum()} | {
            name: recall_at_budget(rows, score)[0] for name, score in scores.items()
        }
    result = pd.DataFrame(table).T
    print(result.round(3).to_string())
    print("mean", result.drop(columns="failures").mean().round(3).to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
