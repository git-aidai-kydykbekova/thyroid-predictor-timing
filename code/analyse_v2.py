"""Corrected statistics on the v2 outputs.

  1. Corrected 95% CI for each mean AUC (Nadeau-Bengio variance correction for
     overlapping training sets in repeated k-fold CV).
  2. Paired comparisons on identical folds, corrected resampled t-test, with CI of the difference.
  3. Equivalence (TOST) against a margin fixed in advance in this script: 0.02 AUC.
  4. Calibration and decision curves from ONE prediction per patient
     (mean over the 10 repeats) - never 3,830 pooled rows.
"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve

R = "results"
SETS = ["S1_baseline", "S2_pre_treatment", "S3_post_surgical", "S3b_no_Risk_Stage",
        "S4_full", "R_response_only"]
MODELS = ["LogReg", "RandomForest", "XGBoost"]
K, NS = 50, 5
CORR = 1 / K + (1 / NS) / (1 - 1 / NS)        # Nadeau-Bengio factor
TCRIT = stats.t.ppf(0.975, K - 1)
MARGIN = 0.02                                   # equivalence margin, fixed before analysis

D = {s: json.load(open(f"{R}/{s}.json")) for s in SETS}
y = np.load(f"{R}/y.npy")

def fold(s, m, key="auc"):
    return np.array([r[key] for r in D[s]["models"][m]["per_fold"]])

def ci_mean(a):
    se = np.sqrt(CORR * a.var(ddof=1))
    return a.mean(), a.mean() - TCRIT * se, a.mean() + TCRIT * se

out = {"design": {"outer_folds": K, "repeats": 10, "inner_cv": 3, "seed": 20261209,
                  "encoding": "one-hot, drop='first'", "margin": MARGIN}, "performance": {}}

print("=" * 92)
print("TABLE A. Discrimination with corrected 95% CI (Nadeau-Bengio), 50 outer folds")
print("=" * 92)
for s in SETS:
    out["performance"][s] = {"n_columns": D[s]["n_columns"]}
    line = f"{s:20s} cols={D[s]['n_columns']:2d} "
    for m in MODELS:
        mu, lo, hi = ci_mean(fold(s, m))
        sens = fold(s, m, "sensitivity").mean(); acc = fold(s, m, "accuracy").mean()
        out["performance"][s][m] = {"auc": [mu, lo, hi], "sensitivity": sens, "accuracy": acc,
            "specificity": fold(s, m, "specificity").mean(),
            "ppv": float(np.nanmean(fold(s, m, "ppv")))}
        line += f"| {m[:3]} {mu:.3f} [{lo:.3f},{hi:.3f}] "
    print(line)

print("\nEPV = 108 events / 40 model columns (full set) =", round(108 / D["S4_full"]["n_columns"], 2))

def paired(a, b):
    d = a - b
    se = np.sqrt(CORR * d.var(ddof=1))
    t = d.mean() / se
    p = 2 * (1 - stats.t.cdf(abs(t), K - 1))
    lo, hi = d.mean() - TCRIT * se, d.mean() + TCRIT * se
    eq = "EQUIVALENT" if (lo > -MARGIN and hi < MARGIN) else "not shown equivalent"
    return dict(diff=d.mean(), lo=lo, hi=hi, t=t, p=p, wins=int((d > 0).sum()), tost=eq)

COMPS = [
 ("Full vs Response alone (XGB)",       ("S4_full","XGBoost"),          ("R_response_only","XGBoost")),
 ("Full vs Response alone (LogReg)",    ("S4_full","LogReg"),           ("R_response_only","LogReg")),
 ("Full vs Response alone (RF)",        ("S4_full","RandomForest"),     ("R_response_only","RandomForest")),
 ("Adding Response to S3 (XGB)",        ("S4_full","XGBoost"),          ("S3_post_surgical","XGBoost")),
 ("Adding surgery to S2 (XGB)",         ("S3_post_surgical","XGBoost"), ("S2_pre_treatment","XGBoost")),
 ("Adding pre-treatment to S1 (XGB)",   ("S2_pre_treatment","XGBoost"), ("S1_baseline","XGBoost")),
 ("XGB vs LogReg, full",                ("S4_full","XGBoost"),          ("S4_full","LogReg")),
 ("RF vs LogReg, full",                 ("S4_full","RandomForest"),     ("S4_full","LogReg")),
 ("XGB vs LogReg, post-surgical",       ("S3_post_surgical","XGBoost"), ("S3_post_surgical","LogReg")),
 ("RF vs LogReg, post-surgical",        ("S3_post_surgical","RandomForest"), ("S3_post_surgical","LogReg")),
 ("XGB vs LogReg, pre-treatment",       ("S2_pre_treatment","XGBoost"), ("S2_pre_treatment","LogReg")),
]
print("\n" + "=" * 92)
print(f"TABLE B. Paired comparisons, corrected t({K-1}); equivalence margin +/-{MARGIN}")
print("=" * 92)
out["comparisons"] = {}
for lab, a, b in COMPS:
    r = paired(fold(*a), fold(*b))
    out["comparisons"][lab] = r
    print(f"{lab:34s} diff {r['diff']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]  "
          f"p={r['p']:.3f}  wins {r['wins']:2d}/50  {r['tost']}")

# ---------------- calibration: one prediction per patient
def cal(p):
    pc = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(pc / (1 - pc)).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, max_iter=5000).fit(lp, y)
    # calibration-in-the-large: intercept with slope fixed at 1 (offset model)
    from scipy.optimize import minimize_scalar
    nll = lambda a: -np.sum(y * (a + lp.ravel()) - np.log1p(np.exp(a + lp.ravel())))
    citl = minimize_scalar(nll).x
    return float(lr.coef_[0][0]), float(citl), float(brier_score_loss(y, p))

print("\n" + "=" * 92)
print("TABLE C. Calibration, one prediction per patient (n = 383), mean over 10 repeats")
print("=" * 92)
out["calibration"] = {}
PM = {}
for s in ["S2_pre_treatment", "S3_post_surgical", "S4_full", "R_response_only"]:
    for m in MODELS:
        P = np.load(f"{R}/pred_{s}_{m}.npy"); p = np.nanmean(P, axis=0); PM[(s, m)] = p
        slope, citl, b = cal(p)
        out["calibration"][f"{s}|{m}"] = dict(slope=slope, citl=citl, brier=b, n=int(len(p)))
        print(f"{s:20s} {m:13s} slope {slope:6.2f}  CITL {citl:+.3f}  Brier {b:.4f}  n={len(p)}")

# ---------------- figures
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.grid":True,"grid.alpha":.25,
                     "axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300,"savefig.bbox":"tight"})
COL = {"LogReg":"#4C72B0","RandomForest":"#DD8452","XGBoost":"#55A868"}
TT = {"S2_pre_treatment":"Pre-treatment","S3_post_surgical":"Post-surgical","S4_full":"Full (+ Response)"}

fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))
for a, s in zip(ax, TT):
    a.plot([0,1],[0,1],"k--",lw=1,label="Perfect")
    for m in MODELS:
        fo, mp = calibration_curve(y, PM[(s,m)], n_bins=8, strategy="quantile")
        a.plot(mp, fo, "o-", color=COL[m], lw=1.6, ms=5, label=m)
    a.set_xlim(0,1); a.set_ylim(0,1); a.set_xlabel("Predicted probability"); a.set_title(TT[s])
ax[0].set_ylabel("Observed frequency"); ax[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Calibration — one prediction per patient (n = 383), averaged over 10 repeats", y=1.03)
plt.savefig("figures/Figure2_calibration.png"); plt.close()

def nb(p, t):
    n = len(y); pr = p >= t
    return np.sum(pr & (y==1))/n - np.sum(pr & (y==0))/n * t/(1-t)
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4)); th = np.linspace(.01, .8, 80); prev = y.mean()
for a, s in zip(ax, TT):
    a.plot(th, [prev-(1-prev)*t/(1-t) for t in th], color="#999", lw=1.4, label="Treat all")
    a.axhline(0, color="k", lw=1.2, label="Treat none")
    for m in MODELS: a.plot(th, [nb(PM[(s,m)], t) for t in th], color=COL[m], lw=1.8, label=m)
    a.set_ylim(-.05,.32); a.set_xlim(0,.8); a.set_xlabel("Threshold probability"); a.set_title(TT[s])
ax[0].set_ylabel("Net benefit"); ax[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Decision curve analysis — one prediction per patient (n = 383)", y=1.03)
plt.savefig("figures/Figure3_decision_curves.png"); plt.close()

# hyperparameter stability
print("\n" + "=" * 92)
print("TABLE D. Hyperparameter stability (how often the same configuration won across 50 folds)")
print("=" * 92)
out["hyperparameter_stability"] = {}
for s in ["S3_post_surgical", "S4_full"]:
    for m in MODELS:
        c = D[s]["models"][m]["best_params_counts"]; top = max(c.values())
        out["hyperparameter_stability"][f"{s}|{m}"] = {"distinct_configs": len(c), "modal_share": top/K}
        print(f"{s:20s} {m:13s} {len(c)} distinct winning configs; modal one won {top}/50")

json.dump(out, open("results/results_v2_summary.json","w"), indent=1, default=float)
print("\nsaved summary + 2 figures")
