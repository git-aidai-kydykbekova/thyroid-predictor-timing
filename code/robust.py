"""Robustness analyses requested in review.
  A  seeds:   key results under 3 further outer-split seeds (5x5 = 25 folds each)
  B  logreg:  sensitivity of logistic regression to regularisation choice
              (fixed L2 C=1; wide grid tuned by log-loss instead of AUC)
  C  regroup: cervical adenopathy moved from pre-treatment to post-surgical
Usage: python3 robust.py A|B|C
"""
import sys, json, warnings, numpy as np, pandas as pd
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

df = pd.read_csv("data/Thyroid_Diff.csv"); y = (df.Recurred == "Yes").astype(int).values
B = ["Age","Gender","Smoking","Hx Smoking","Hx Radiothreapy"]; PRE = ["Thyroid Function","Physical Examination","Adenopathy"]
SURG = ["Pathology","Focality","T","N","M","Stage","Risk"]
SETS = {"S2": B+PRE, "S3": B+PRE+SURG, "S4": B+PRE+SURG+["Response"], "R": ["Response"]}

def pre(cols):
    num=[c for c in cols if c=="Age"]; cat=[c for c in cols if c!="Age"]; p=[]
    if num: p.append(("n",StandardScaler(),num))
    if cat: p.append(("c",OneHotEncoder(handle_unknown="ignore",drop="first"),cat))
    return ColumnTransformer(p)
LR  = lambda: (LogisticRegression(max_iter=5000,solver="liblinear"), {"clf__C":[0.03,0.3,3.0],"clf__penalty":["l1","l2"]})
XGB = lambda: (XGBClassifier(n_estimators=200,random_state=0,eval_metric="logloss",tree_method="hist",n_jobs=1,verbosity=0),
               {"clf__max_depth":[2,4],"clf__learning_rate":[0.05,0.2]})

def run(cols, make, seed, reps=5, scoring="roc_auc", grid_override=None):
    est, grid = make(); grid = grid_override if grid_override is not None else grid
    sp = list(RepeatedStratifiedKFold(n_splits=5,n_repeats=reps,random_state=seed).split(df,y))
    a=[]; P=np.full((reps,len(y)),np.nan)
    for i,(tr,te) in enumerate(sp):
        pipe=Pipeline([("pre",pre(cols)),("clf",est)])
        m = GridSearchCV(pipe,grid,scoring=scoring,cv=3,n_jobs=-1).fit(df[cols].iloc[tr],y[tr]) if grid else pipe.fit(df[cols].iloc[tr],y[tr])
        p=m.predict_proba(df[cols].iloc[te])[:,1]; a.append(roc_auc_score(y[te],p)); P[i//5,te]=p
    return np.array(a), np.nanmean(P,0)

def paired(a,b,K):
    d=a-b; se=np.sqrt((1/K+0.25)*d.var(ddof=1)); t=d.mean()/se
    return d.mean(), 2*(1-stats.t.cdf(abs(t),K-1))
def slope(p):
    p=np.clip(p,1e-6,1-1e-6); lp=np.log(p/(1-p)).reshape(-1,1)
    return LogisticRegression(C=1e9,max_iter=5000).fit(lp,y).coef_[0][0]

mode=sys.argv[1]; out={}
if mode=="A":
    for seed in [11, 2024, 777]:
        r={}
        for s in ["S3","S4","R"]:
            for nm,mk in [("LR",LR),("XGB",XGB)]:
                r[f"{s}|{nm}"]=run(SETS[s],mk,seed)[0]
        K=25
        d1,p1=paired(r["S4|XGB"],r["R|XGB"],K); d2,p2=paired(r["S4|XGB"],r["S3|XGB"],K); d3,p3=paired(r["S4|XGB"],r["S4|LR"],K)
        out[seed]={k:float(v.mean()) for k,v in r.items()} | {"full_vs_resp":[d1,p1],"add_resp":[d2,p2],"xgb_vs_lr":[d3,p3]}
        print(f"seed {seed:5d}: S2? - | S3 LR {r['S3|LR'].mean():.3f} XGB {r['S3|XGB'].mean():.3f} | S4 LR {r['S4|LR'].mean():.3f} XGB {r['S4|XGB'].mean():.3f} | R {r['R|XGB'].mean():.3f}"
              f" || full-vs-resp {d1:+.4f} (p={p1:.2f}) add-resp {d2:+.4f} (p={p2:.3f}) xgb-vs-lr {d3:+.4f} (p={p3:.2f})")
if mode=="B":
    for s in ["S3","S4","R"]:
        a1,p1=run(SETS[s],LR,20261209,grid_override={})                        # default C=1, L2
        LRfix=lambda: (LogisticRegression(max_iter=5000,solver="liblinear",C=1.0,penalty="l2"),{})
        a1,p1=run(SETS[s],LRfix,20261209)
        wide={"clf__C":[0.001,0.01,0.1,1,10,100,1000],"clf__penalty":["l1","l2"]}
        a2,p2=run(SETS[s],LR,20261209,scoring="neg_log_loss",grid_override=wide)
        out[s]={"fixedC1":[float(a1.mean()),float(slope(p1))],"wide_logloss":[float(a2.mean()),float(slope(p2))]}
        print(f"{s}: LR fixed C=1 AUC {a1.mean():.3f} slope {slope(p1):.2f} | wide grid tuned by log-loss AUC {a2.mean():.3f} slope {slope(p2):.2f}")
if mode=="C":
    S2a=B+["Thyroid Function","Physical Examination"]          # adenopathy moved to post-surgical
    for nm,mk in [("LR",LR),("XGB",XGB)]:
        a,_=run(S2a,mk,20261209,reps=10)
        out[nm]=float(a.mean()); print(f"S2 without adenopathy, {nm}: AUC {a.mean():.3f}")
json.dump(out,open(f"results/robust_{mode}.json","w"),indent=1,default=float)
