"""Adapter size and MERT layer ablation, no GRL, three artist-disjoint splits x three seeds.

Usage: python scripts/mert_adapter_ablation.py --features mert_layers_sel.npz --out results/adapter_ablation
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mert_cond_grl import *

VARIANTS = {"linear": dict(hidden=0, emb=0), "1-layer 128": dict(hidden=0), "hidden 128": dict(hidden=128),
            "hidden 1024": dict(hidden=1024), "emb 32": dict(emb=32), "emb 256": dict(emb=256),
            "layer 4": dict(layer=4), "layer 10": dict(layer=10)}
rows = []
os.makedirs(ARGS.out, exist_ok=True)
for name, options in VARIANTS.items():
    for s in ["artist_0", "artist_1", "artist_2"]:
        te = SP[s].split.values == "test"
        for sd in range(3):
            _, pr, best = train(s, 0.0, "none", sd, **options)
            p = pr[te].argmax(1)
            rows.append(dict(name=name, split=s, seed=sd, val_f1=best[0], test_acc=(p == y[te]).mean(),
                             test_f1=f1_score(y[te], p, average="macro")))
            pd.DataFrame(rows).to_csv(f"{ARGS.out}/results.csv", index=False)
