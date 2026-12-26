"""Paired removal test: same test tracks, with the artist's tracks in / out of training.

Usage: python scripts/mert_artist_removal.py --features mert_selected_layer.npz --splits splits --out results/artist_removal
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mert_cond_grl import *
def fit(split,seed): 
    E,pr,b=train(split,0.0,"none",seed); return pr.argmax(1)==y
out=[]; os.makedirs(ARGS.out,exist_ok=True)
for sp in range(3):
    s=f"random_{sp}"; orig=SP[s].split.values.copy(); tr=orig=="training"; te=orig=="test"
    rng=np.random.default_rng(sp); A=rng.permutation(np.intersect1d(art[te],art[tr])); folds=[A[::2],A[1::2]]
    testart=set(art[te])
    for sd in range(3):
        full=fit(s,sd)
        for f,T in enumerate(folds):
            tgt=te&np.isin(art,T); rem=np.where(tr&np.isin(art,T))[0]
            # control: same number per genre, drawn from training tracks of artists absent from the test set
            ctl=[]; r2=np.random.default_rng(100*sp+f)
            for g in range(8):
                pool=np.where(tr&(y==g)&~np.isin(art,list(testart)))[0]; n=(y[rem]==g).sum(); 
                ctl+=list(r2.choice(pool,min(n,len(pool)),replace=False))
            res={}
            for name,ix in [("removed",rem),("control",ctl)]:
                p=orig.copy(); p[ix]="dropped"; SP[s]=SP[s].assign(split=p); res[name]=fit(s,sd); SP[s]=SP[s].assign(split=orig)
            for i in np.where(tgt)[0]: out.append((s,sd,f,TID[i],art[i],y[i],int(full[i]),int(res["removed"][i]),int(res["control"][i]),len(rem),len(ctl)))
        pd.DataFrame(out,columns="split seed fold track_id artist genre full removed control n_rem n_ctl".split()).to_csv(f"{ARGS.out}/mert_predictions.csv",index=False)
