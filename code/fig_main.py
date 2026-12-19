import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.grid':True,'grid.alpha':.25,
                     'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'savefig.bbox':'tight'})
P=json.load(open('results/results_v2_summary.json'))['performance']
sets=["S1_baseline","S2_pre_treatment","S3_post_surgical","S4_full"]
lab=["Baseline\nhistory","+ Pre-treatment\nassessment","+ Surgery and\npathology","+ Response to\ntherapy (full)"]
M=["LogReg","RandomForest","XGBoost"]; C=["#4C72B0","#DD8452","#55A868"]; N=["Logistic regression","Random forest","XGBoost"]
fig,(a1,a2)=plt.subplots(1,2,figsize=(12.6,4.9)); x=np.arange(4); w=.26
a1.axhspan(0.80,0.91,color="#999",alpha=.18,lw=0)
a1.text(3.42,0.855,"Independent cohorts\n(median 0.86, IQR 0.80–0.91)*",fontsize=7.6,ha="right",va="center",color="#444")
a1.axhline(0.99,color="#7a0035",ls=":",lw=1.2); a1.text(-.45,0.995,"UCI-derived studies, median 0.99*",fontsize=7.6,color="#7a0035",va="bottom")
r=P["R_response_only"]["XGBoost"]["auc"][0]
a1.axhline(r,color="#C44E52",ls="--",lw=1.2); a1.text(-.45,r-.008,f"Response to therapy alone ({r:.3f})",fontsize=7.6,color="#C44E52",va="top")
for i,(m,c,n) in enumerate(zip(M,C,N)):
    mu=[P[s][m]["auc"][0] for s in sets]; lo=[mu[j]-P[s][m]["auc"][1] for j,s in enumerate(sets)]; hi=[P[s][m]["auc"][2]-mu[j] for j,s in enumerate(sets)]
    a1.errorbar(x+(i-1)*w,mu,yerr=[lo,hi],fmt="o",color=c,ms=6,capsize=3,lw=1.4,label=n)
a1.set_xticks(x); a1.set_xticklabels(lab,fontsize=8.6); a1.set_ylim(.58,1.02); a1.set_ylabel("ROC-AUC, mean and corrected 95% CI")
a1.set_title("(a) Discrimination by predictor availability",fontsize=10); a1.legend(frameon=False,fontsize=8.3,loc="lower right")
for i,(m,c,n) in enumerate(zip(M,C,N)):
    se=[P[s][m]["sensitivity"] for s in sets]; a2.plot(x,se,"o-",color=c,lw=1.8,ms=6,label=n)
a2.set_xticks(x); a2.set_xticklabels(lab,fontsize=8.6); a2.set_ylim(0,1); a2.set_ylabel("Sensitivity at threshold 0.5")
a2.set_title("(b) Proportion of recurrences identified",fontsize=10); a2.legend(frameon=False,fontsize=8.3,loc="lower right")
fig.text(0.01,-0.04,"* Reference values reported by Solis-Pazmino et al. (Thyroid 2026) for UCI-derived and independent tabular studies. 50 outer folds (5-fold × 10 repeats); "
         "confidence intervals use the Nadeau–Bengio correction.",fontsize=7.6,color="#444")
plt.savefig("figures/Figure1_main.png"); print("fig ok")
