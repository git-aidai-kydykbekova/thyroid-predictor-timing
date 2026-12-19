"""Holm-adjusted P values (Table 3, Table S2) and per-fold AUC distributions (Fig. S1).
Run after analyse_v2.py: python code/holm_and_folds.py"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
s = json.load(open("results/results_v2_summary.json"))["comparisons"]
order = ["Adding pre-treatment to S1 (XGB)","Adding surgery to S2 (XGB)","Adding Response to S3 (XGB)",
         "Full vs Response alone (LogReg)","Full vs Response alone (RF)","Full vs Response alone (XGB)",
         "XGB vs LogReg, full","RF vs LogReg, full","RF vs LogReg, post-surgical","XGB vs LogReg, pre-treatment"]
p = np.array([s[k]["p"] for k in order]); m = len(p); holm = np.empty(m); run = 0
for r, i in enumerate(np.argsort(p)): run = max(run, min(1, (m-r)*p[i])); holm[i] = run
for k, a, h in zip(order, p, holm): print(f"{k:38s} P={a:.4f} Holm={h:.4f}")
json.dump(dict(zip(order, holm.tolist())), open("results/holm.json", "w"), indent=1)
plt.rcParams.update({"font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})
sets = ["S1_baseline","S2_pre_treatment","S3_post_surgical","S4_full","R_response_only"]
lab = ["Baseline","Pre-treatment","Post-surgical","Full","Response alone"]
cols = [("LogReg","#4C72B0"),("RandomForest","#DD8452"),("XGBoost","#55A868")]
fig, ax = plt.subplots(figsize=(10, 4)); pos = 0; ticks = []
for st in sets:
    D = json.load(open(f"results/{st}.json"))
    for mm, c in cols:
        b = ax.boxplot([r["auc"] for r in D["models"][mm]["per_fold"]], positions=[pos], widths=.6, patch_artist=True)
        b["boxes"][0].set_facecolor(c); pos += 1
    ticks.append(pos-2); pos += 1
ax.set_xticks(ticks); ax.set_xticklabels(lab); ax.set_ylabel("AUC in each outer fold (n = 50)")
ax.legend(handles=[Patch(color=c, label=l) for l, c in cols], frameon=False, loc="lower right")
plt.savefig("figures/FigureS1_fold_distributions.png")
