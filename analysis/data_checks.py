"""Reproduce the measured figures quoted in design.md.

Usage: python data_checks.py path/to/ai4i2020.csv
Needs pandas and numpy. No model is trained here.
"""
import sys

import pandas as pd

from metrics import TARGET, recall_at_budget

MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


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
