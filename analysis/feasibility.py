"""Throwaway check that the quality target is reachable. Not a project result.

Usage: python feasibility.py path/to/ai4i2020.csv
Needs pandas, numpy and scikit-learn.
"""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from data_checks import TARGET, recall_at_budget

df = pd.read_csv(sys.argv[1])
X = df[[c for c in df.columns if "[" in c]].assign(
    type_code=df["Type"].map({"L": 0, "M": 1, "H": 2})
)
block = (df["UDI"] - 1) // 2000
recalls = []
for b in range(5):
    held_out = block == b
    model = RandomForestClassifier(300, random_state=0, n_jobs=-1)
    model.fit(X[~held_out], df.loc[~held_out, TARGET])
    score = pd.Series(model.predict_proba(X[held_out])[:, 1])
    recalls.append(recall_at_budget(df[held_out], score)[0])
    print(f"block {b + 1}: recall@10 {recalls[-1]:.3f}")
print(f"mean {sum(recalls) / 5:.3f}")
