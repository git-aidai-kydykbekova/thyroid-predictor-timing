"""Corrected full-power run (v2). Fixes blockers 2-5 from the audit.

Changes from v1:
  * per-fold metrics are SAVED (v1 kept only summaries, so nothing could be re-tested)
  * predictions stored per repeat, shape [repeats, patients] -> one prediction per patient
    per repeat, so calibration/DCA never count a patient more than once
  * OneHotEncoder(drop="first") -> 40 columns, EPV = 108/40 = 2.70, reported honestly
  * identical outer splits for every feature set and model, so all comparisons are paired

Usage (from the repository root):
    python code/run_v2.py <feature_set>            # main analysis
    python code/run_v2.py S4_full --dedup          # duplicate-row sensitivity analysis
"""
import sys, os, json, time, warnings, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

RNG, N_SPLITS, N_REPEATS = 20261209, 5, 10
OUT = "results"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv("data/Thyroid_Diff.csv")
DEDUP = "--dedup" in sys.argv
if DEDUP:
    df = df.drop_duplicates().reset_index(drop=True)
    OUT = "results_dedup"; os.makedirs(OUT, exist_ok=True)
y = (df["Recurred"] == "Yes").astype(int).values

BASELINE = ["Age", "Gender", "Smoking", "Hx Smoking", "Hx Radiothreapy"]
PRE      = ["Thyroid Function", "Physical Examination", "Adenopathy"]
SURG     = ["Pathology", "Focality", "T", "N", "M", "Stage", "Risk"]
SETS = {
    "S1_baseline":       BASELINE,
    "S2_pre_treatment":  BASELINE + PRE,
    "S3_post_surgical":  BASELINE + PRE + SURG,
    "S3b_no_Risk_Stage": BASELINE + PRE + [c for c in SURG if c not in ("Risk", "Stage")],
    "S4_full":           BASELINE + PRE + SURG + ["Response"],
    "R_response_only":   ["Response"],
}

def pre(cols):
    num = [c for c in cols if c == "Age"]; cat = [c for c in cols if c != "Age"]
    parts = []
    if num: parts.append(("num", StandardScaler(), num))
    if cat: parts.append(("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat))
    return ColumnTransformer(parts)

GRIDS = {
    "LogReg": ({"clf__C": [0.03, 0.3, 3.0], "clf__penalty": ["l1", "l2"]},
               lambda: LogisticRegression(max_iter=5000, solver="liblinear")),
    "RandomForest": ({"clf__max_depth": [3, None], "clf__min_samples_leaf": [1, 5]},
                     lambda: RandomForestClassifier(n_estimators=150, random_state=RNG, n_jobs=1)),
    "XGBoost": ({"clf__max_depth": [2, 4], "clf__learning_rate": [0.05, 0.2]},
                lambda: XGBClassifier(n_estimators=200, random_state=RNG, eval_metric="logloss",
                                      tree_method="hist", n_jobs=1, verbosity=0)),
}

name = sys.argv[1]; cols = SETS[name]; X = df[cols]
splits = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                      random_state=RNG).split(X, y))
n_cols = len(pre(cols).fit(X).get_feature_names_out())
print(f"{name}: {len(cols)} variables -> {n_cols} model columns; {len(splits)} outer folds")

store = {"set": name, "n_columns": int(n_cols), "models": {}}
for mname, (grid, make) in GRIDS.items():
    t0 = time.time()
    rows, P, chosen = [], np.full((N_REPEATS, len(y)), np.nan), []
    for i, (tr, te) in enumerate(splits):
        pipe = Pipeline([("pre", pre(cols)), ("clf", make())])
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=3, n_jobs=-1).fit(X.iloc[tr], y[tr])
        p = gs.predict_proba(X.iloc[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
        rows.append({"fold": i, "repeat": i // N_SPLITS,
                     "auc": roc_auc_score(y[te], p),
                     "pr_auc": average_precision_score(y[te], p),
                     "brier": brier_score_loss(y[te], p),
                     "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                     "ppv": tp / (tp + fp) if (tp + fp) else float("nan"),
                     "accuracy": (tp + tn) / len(te)})
        P[i // N_SPLITS, te] = p
        chosen.append(json.dumps(gs.best_params_, sort_keys=True))
    store["models"][mname] = {
        "per_fold": rows,
        "best_params_counts": {k: chosen.count(k) for k in sorted(set(chosen))},
    }
    np.save(f"{OUT}/pred_{name}_{mname}.npy", P)
    a = np.array([r["auc"] for r in rows])
    print(f"  {mname:13s} mean AUC {a.mean():.4f}  ({time.time()-t0:.0f}s)")

json.dump(store, open(f"{OUT}/{name}.json", "w"), indent=1)
np.save(f"{OUT}/y.npy", y)
print("saved")
