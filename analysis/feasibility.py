"""Throwaway check that the quality target is reachable. Not a project result.

Usage: python feasibility.py path/to/ai4i2020.csv
Needs pandas, numpy and scikit-learn.
"""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from metrics import TARGET, ModelEvaluationResult, recall_at_budget


def evaluate(df: pd.DataFrame) -> list[ModelEvaluationResult]:
    """Hold out each block of 2,000 rows once. Return one result per block."""
    X = df[[c for c in df.columns if "[" in c]].assign(
        type_code=df["Type"].map({"L": 0, "M": 1, "H": 2})
    )
    block = (df["UDI"] - 1) // 2000
    results = []
    for b in range(5):
        held_out = block == b
        model = RandomForestClassifier(300, random_state=0, n_jobs=-1)
        model.fit(X[~held_out], df.loc[~held_out, TARGET])
        rows = df[held_out]
        score = pd.Series(model.predict_proba(X[held_out])[:, 1], index=rows.index)
        recall, precision = recall_at_budget(rows, score)
        predictions = pd.DataFrame(
            {"UDI": rows["UDI"], "risk_score": score, "actual": rows[TARGET]}
        )
        results.append(ModelEvaluationResult(recall, precision, predictions))
    return results


def main(path: str) -> None:
    results = evaluate(pd.read_csv(path))
    for number, result in enumerate(results, start=1):
        print(f"block {number}: recall@10 {result.recall_at_10:.3f}")
    print(f"mean {sum(r.recall_at_10 for r in results) / len(results):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
