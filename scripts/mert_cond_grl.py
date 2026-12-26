"""Genre-conditional artist-adversarial training of the MERT adapter (final sprint).

Same adapter, artist head, optimiser and lr as the progress report. Two changes:
 1. Protocol: lambda ramps to its full value within RAMP epochs and only epochs >= RAMP
    can be selected, so the chosen checkpoint has really been trained against the adversary.
 2. mode="cond": the artist softmax is restricted to artists of the track's own genre, so the
    reversed gradient carries artist information beyond genre, not genre itself.

Usage: python scripts/mert_cond_grl.py --features mert_layers_sel.npz --splits splits --out results/mert_grl
Finished runs in <out>/runs.jsonl are skipped, so the script can be restarted.
"""
import argparse, json, math, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
from src.models.cond_grl import ConditionalArtistHead, genre_artist_mask, ramp_lambda
from src.models.grl import ArtistHead
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
torch.set_num_threads(1)
EPOCHS, RAMP, BS = 50, 10, 256

ap=argparse.ArgumentParser(); ap.add_argument("--features",required=True); ap.add_argument("--splits",default="splits"); ap.add_argument("--out",default="results/mert_grl"); ARGS=ap.parse_args()
d=np.load(ARGS.features); TID=d["track_id"]; LAYERS=list(d["layers"]); FEAT=d["embedding"]
# layer with the best validation macro-F1 on each split (results/mert_layers/layer_probe_all.csv)
LAYER=dict(artist_0=7,artist_1=6,artist_2=6,random_0=7,random_1=6,random_2=5)
SP={s:pd.read_csv(f"{ARGS.splits}/{s}.csv").set_index("track_id").loc[TID] for s in ["artist_0","artist_1","artist_2","random_0","random_1","random_2"]}
G=sorted(SP["artist_0"].genre_top.unique()); y=SP["artist_0"].genre_top.map({g:i for i,g in enumerate(G)}).values
art=SP["artist_0"].artist_id.values

def train(split,lam,mode,seed,layer=None,hidden=512,emb=128):
    X0=FEAT[:,LAYERS.index(layer or LAYER[split])].astype(np.float32)
    torch.manual_seed(seed); np.random.seed(seed)
    part=SP[split].split.values; tr=np.where(part=="training")[0]; va=np.where(part=="validation")[0]
    X=torch.tensor((X0-X0[tr].mean(0))/(X0[tr].std(0)+1e-6)); yt=torch.tensor(y)
    if hidden: net=nn.Sequential(nn.Dropout(.1),nn.Linear(768,hidden),nn.ReLU(),nn.Dropout(.3),nn.Linear(hidden,emb),nn.ReLU())
    elif emb: net=nn.Sequential(nn.Dropout(.1),nn.Linear(768,emb),nn.ReLU())
    else: net=nn.Sequential(nn.Identity()); emb=768
    drop=nn.Dropout(.3); fc=nn.Linear(emb,8); P=list(net.parameters())+list(fc.parameters())
    if lam>0:
        arts=np.unique(art[tr]); m={a:i for i,a in enumerate(arts)}
        ai=torch.tensor([m.get(a,-100) for a in art]); adv=ConditionalArtistHead(128,genre_artist_mask(yt[tr],ai[tr],8,len(arts))) if mode=="cond" else ArtistHead(128,len(arts))
        P+=list(adv.parameters())
    opt=torch.optim.AdamW(P,lr=1e-3,weight_decay=1e-2); spe=math.ceil(len(tr)/BS); best=(-1,)
    for ep in range(EPOCHS):
        net.train(); drop.train(); perm=np.random.permutation(tr)
        for it in range(spe):
            i=torch.as_tensor(perm[it*BS:(it+1)*BS]); z=net(X[i]); loss=F.cross_entropy(fc(drop(z)),yt[i])
            if lam>0:
                adv.lambd=ramp_lambda(ep*spe+it,spe,RAMP,lam)
                lo=adv(z,yt[i]) if mode=="cond" else adv(z)
                loss=loss+F.cross_entropy(lo,ai[i])
            opt.zero_grad(); loss.backward(); opt.step()
        if ep>=RAMP:
            net.eval()
            with torch.no_grad(): v=fc(net(X[va])).argmax(1).numpy()
            f=f1_score(y[va],v,average="macro")
            if f>best[0]: best=(f,ep,{k:t.clone() for k,t in net.state_dict().items()},{k:t.clone() for k,t in fc.state_dict().items()},(v==y[va]).mean())
    net.load_state_dict(best[2]); fc.load_state_dict(best[3]); net.eval()
    with torch.no_grad(): z=net(X); pr=F.softmax(fc(z),1)
    return z.numpy(),pr.numpy(),best

def probe(E,split):
    part=SP[split].split.values; tr=np.where(part=="training")[0]
    c=pd.Series(art[tr]).value_counts(); keep=set(c[c>=6].index); a,b=[],[]
    for k in sorted(keep):
        t=tr[art[tr]==k]; a+=list(t[::2]); b+=list(t[1::2])
    mu,sd=E[a].mean(0),E[a].std(0)+1e-6
    m=LogisticRegression(C=1.0,max_iter=2000).fit((E[a]-mu)/sd,art[a]); S=m.decision_function((E[b]-mu)/sd)
    ok=np.zeros((8,len(m.classes_)),bool); ix={k:i for i,k in enumerate(m.classes_)}
    for t in a+b: ok[y[t],ix[art[t]]]=True
    within=m.classes_[np.where(ok[y[b]],S,-np.inf).argmax(1)]
    return (m.classes_[S.argmax(1)]==art[b]).mean(),(within==art[b]).mean(),len(keep)

def sim(E,split):
    part=SP[split].split.values; tr=part=="training"; m=part=="test"
    Z=((E-E[tr].mean(0))/(E[tr].std(0)+1e-6))[m]; g,a=y[m],art[m]; Z/=np.linalg.norm(Z,axis=1,keepdims=True); S=Z@Z.T
    T=S.copy(); T[a[:,None]==a[None]]=-9; top=np.argsort(-T,1)[:,:10]; gp=(g[top]==g[:,None]).mean(); v=[]
    for k in np.unique(a):
        i=np.where(a==k)[0]
        if len(i)<2: continue
        j=np.where((g==g[i[0]])&(a!=k))[0]; v.append(S[np.ix_(i,i)][np.triu_indices(len(i),1)].mean()-S[np.ix_(i,j)].mean())
    return gp,float(np.mean(v))

def evaluate(E,pr,split):
    te=SP[split].split.values=="test"; p=pr[te].argmax(1); gp,asm=sim(E,split); a,w,n=probe(E,split)
    return dict(test_acc=(p==y[te]).mean(),test_f1=f1_score(y[te],p,average="macro"),gp10=gp,asm=asm,probe=a,probe_within=w,n_art=n)

if __name__=="__main__":
    cfg=[(s,0.0,"none",sd) for s in SP for sd in range(3)]
    cfg+=[(s,l,m,sd) for sd in range(3) for s in ["artist_0","artist_1","artist_2"] for l in [.1,.3,1.,3.,10.] for m in ["uncond","cond"]]
    os.makedirs(f"{ARGS.out}/runs",exist_ok=True); log=f"{ARGS.out}/runs.jsonl"
    done={(r["split"],r["lam"],r["mode"],r["seed"]) for r in map(json.loads,open(log))} if os.path.exists(log) else set()
    cfg=[c for c in cfg if c not in done]
    out=open(log,"a")
    for c in cfg:
        t=time.time(); E,pr,b=train(*c); r=dict(split=c[0],layer=LAYER[c[0]],lam=c[1],mode=c[2],seed=c[3],val_f1=b[0],val_acc=b[4],best_ep=b[1],**evaluate(E,pr,c[0]),sec=time.time()-t)
        np.savez_compressed(f"{ARGS.out}/runs/{c[0]}_{c[2]}_lam{c[1]:g}_seed{c[3]}.npz",track_id=TID,embedding=E.astype(np.float16),probs=pr.astype(np.float32))
        out.write(json.dumps({k:(float(v) if isinstance(v,np.floating) else v) for k,v in r.items()})+"\n"); out.flush()
