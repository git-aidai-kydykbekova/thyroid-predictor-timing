"""Thresholds at which each model fails to exceed treat-all and treat-none (Section 3.5).
Run after the main analysis: python code/dca_thresholds.py"""
import numpy as np
y = np.load("results/y.npy"); prev = y.mean()
def nb(p, t): pr = p >= t; return np.sum(pr & (y == 1))/len(y) - np.sum(pr & (y == 0))/len(y)*t/(1-t)
for s in ["S2_pre_treatment", "S3_post_surgical", "S4_full"]:
    for m in ["LogReg", "RandomForest", "XGBoost"]:
        p = np.nanmean(np.load(f"results/pred_{s}_{m}.npy"), axis=0)
        bad = [round(float(t), 2) for t in np.arange(0.05, 0.801, 0.01) if nb(p, t) <= max(prev-(1-prev)*t/(1-t), 0)+1e-9]
        print(f"{s:17s} {m:12s} no net benefit at thresholds: {bad if bad else 'none'}; "
              f"NB at 0.3/0.5/0.7 = {nb(p,.3):.3f}/{nb(p,.5):.3f}/{nb(p,.7):.3f}")
