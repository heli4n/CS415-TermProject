"""Artist-removal effect for the CNN and MERT, 95% CI (bootstrap over test artists).

Usage (repo root): python scripts/artist_removal_stats.py
"""
import numpy as np
import pandas as pd

COLS = ["full", "removed", "control"]
data = {m: pd.read_csv(f"results/artist_removal/{m.lower()}_predictions.csv") for m in ["CNN", "MERT"]}
artists = np.unique(data["CNN"].artist)
assert (artists == np.unique(data["MERT"].artist)).all()
draws = np.random.default_rng(0).integers(0, len(artists), (5000, len(artists)))
effect = {}
for name, d in data.items():
    g = d.groupby("artist")
    t = g[COLS].sum().assign(n=g.size()).loc[artists].values.astype(float)
    total, boot = t.sum(0), t[draws].sum(1)
    print(name, {c: round(100 * total[i] / total[3], 1) for i, c in enumerate(COLS)}, "seeds:", d.seed.nunique())
    effect[name] = 100 * (total[2] - total[1]) / total[3], 100 * (boot[:, 2] - boot[:, 1]) / boot[:, 3]
effect["MERT - CNN"] = effect["MERT"][0] - effect["CNN"][0], effect["MERT"][1] - effect["CNN"][1]
for name, (m, b) in effect.items():
    lo, hi = np.percentile(b, [2.5, 97.5])
    print(f"{name}: control - removed = {m:+.1f} [{lo:.1f}, {hi:.1f}]")
