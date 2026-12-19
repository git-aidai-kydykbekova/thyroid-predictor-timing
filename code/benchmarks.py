"""Descriptive statistics and single-variable benchmark rules (Section 3.1).
Run from the repository root: python code/benchmarks.py"""
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import confusion_matrix
df = pd.read_csv("data/Thyroid_Diff.csv"); y = (df.Recurred == "Yes").astype(int).values
print(f"patients {len(df)}, recurrences {y.sum()} ({y.mean():.1%}), exact duplicate rows {df.duplicated().sum()}")
ct = pd.crosstab(df.Response, df.Recurred); chi2 = chi2_contingency(ct)[0]
print(f"Response vs Recurred: Cramer's V = {np.sqrt(chi2/(len(df)*(min(ct.shape)-1))):.3f}"); print(ct)
print(pd.crosstab(df.M, df.Recurred))
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=20261209).split(df, y))
def rule(col, pos):
    r = []
    for _, te in splits:
        pr = df.iloc[te][col].isin(pos).astype(int).values
        tn, fp, fn, tp = confusion_matrix(y[te], pr, labels=[0, 1]).ravel()
        r.append(((tp+tn)/len(te), tp/(tp+fn), tn/(tn+fp)))
    return np.mean(r, 0)
for lab, col, pos in [("Response incomplete", "Response", ["Structural Incomplete", "Biochemical Incomplete"]),
                      ("ATA risk intermediate/high", "Risk", ["High", "Intermediate"])]:
    a, s, sp = rule(col, pos); print(f"{lab:28s} accuracy {a:.3f} sensitivity {s:.3f} specificity {sp:.3f}")
print(f"{'Majority class':28s} accuracy {1-y.mean():.3f}")
