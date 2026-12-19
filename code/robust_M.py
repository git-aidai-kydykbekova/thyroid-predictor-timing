exec(open('code/robust.py').read().split('mode=sys.argv[1]')[0])
S2M = B+PRE+["M"]                       # variant A: distant metastasis known before surgery
S3  = B+PRE+["Pathology","Focality","T","N","M","Stage","Risk"]   # unchanged: M already post-surgical in main analysis
out={}
for nm,mk in [("LR",LR),("XGB",XGB)]:
    a,_=run(S2M,mk,20261209,reps=10); out[nm]=float(a.mean()); print(f"Pre-treatment + M, {nm}: AUC {a.mean():.3f}")
import json; json.dump(out,open('results/robust_M.json','w'))
