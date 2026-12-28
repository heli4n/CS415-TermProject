"""Main table of the final report: random vs artist-disjoint accuracy, gaps and 95% CIs.

Confidence intervals resample test artists AND training seeds, so they include training
variance. Models are paired: every model sees the same resampled artists.

Usage (repo root):
    python scripts/final_tables.py [--logmel logmel_stats.npz]
Reads test_predictions_{split}.csv from results/cnn and results/mert_grl. The log-mel
baseline is refitted only if logmel_stats.npz (written by the CNN notebook) is given.
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

PAIRS = [(f"random_{k}", f"artist_{k}") for k in range(3)]
SPLITS = [s for p in PAIRS for s in p]


def load_split(s):
    return pd.read_csv(f"splits/{s}.csv").set_index("track_id").sort_index()


def load_runs(folder):
    out = {s: {} for s in SPLITS}
    for s in SPLITS:
        f = f"{folder}/test_predictions_{s}.csv"
        if os.path.exists(f):
            d = pd.read_csv(f).set_index("track_id")
            out[s] = {k: d[c] for k in range(3) if (c := f"none_lam0_seed{k}") in d}
    return out


def fit_logmel(path, sp, y):
    d = np.load(path)
    X = pd.DataFrame(np.hstack([d["mean"], d["std"]]), index=d["track_id"])
    out = {}
    for s in SPLITS:
        part = sp[s].split
        tr, va, te = (part.index[part == p] for p in ("training", "validation", "test"))
        sc = StandardScaler().fit(X.loc[tr])
        best = max((LogisticRegression(C=c, max_iter=3000).fit(sc.transform(X.loc[tr]), y[tr])
                    for c in (1e-3, 1e-2, 1e-1, 1, 10)),
                   key=lambda m: f1_score(y[va], m.predict(sc.transform(X.loc[va])), average="macro"))
        out[s] = {0: pd.Series(best.predict(sc.transform(X.loc[te])), index=te)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cnn", default="results/cnn"); ap.add_argument("--mert", default="results/mert_grl")
    ap.add_argument("--logmel"); ap.add_argument("--out", default="results/final_tables")
    ap.add_argument("--boot", type=int, default=5000); a = ap.parse_args()
    sp = {s: load_split(s) for s in SPLITS}
    genres = sorted(sp["artist_0"].genre_top.unique())
    y = sp["artist_0"].genre_top.map({g: i for i, g in enumerate(genres)})
    models = {}
    if a.logmel:
        models["Log-mel + LR"] = fit_logmel(a.logmel, sp, y)
    models["CNN"], models["MERT + adapter"] = load_runs(a.cnn), load_runs(a.mert)

    rng, boot, point, rows = np.random.default_rng(0), {}, {}, []
    draws = {}
    for s in SPLITS:
        te = sp[s].index[sp[s].split == "test"]
        _, ix = np.unique(sp[s].artist_id[te], return_inverse=True)
        n = np.bincount(ix)
        draws[s] = (te, ix, n, rng.integers(0, len(n), (a.boot, len(n))))
    for m, runs in models.items():
        for s in SPLITS:
            if not runs[s]:
                print(f"MISSING: {m} {s}"); continue
            te, ix, n, k = draws[s]
            ok = np.array([(runs[s][q].loc[te].values == y[te].values) for q in sorted(runs[s])], float)
            f1 = [f1_score(y[te], runs[s][q].loc[te], average="macro") for q in sorted(runs[s])]
            per_seed = np.array([np.bincount(ix, r) for r in ok])                    # seeds x artists
            sd = rng.integers(0, len(ok), (a.boot, len(ok)))
            size = n[k].sum(1)
            acc = np.stack([per_seed[q][k].sum(1) / size for q in range(len(ok))], 1)  # boot x seeds
            boot[m, s] = np.take_along_axis(acc, sd, 1).mean(1)
            point[m, s] = ok.mean()
            rows.append(dict(model=m, split=s, seeds=len(ok), acc=100 * ok.mean(),
                             acc_sd=100 * ok.mean(1).std(ddof=1) if len(ok) > 1 else np.nan, f1=100 * np.mean(f1)))
    t = pd.DataFrame(rows)

    def ci(p, b):
        lo, hi = np.percentile(b, [2.5, 97.5]); return f"{100 * p:+.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    print("\nAccuracy / macro-F1 (%), mean over seeds"); print(t.round(1).to_string(index=False))
    gap = {}
    print("\nGap random - artist-disjoint (points) [95% CI, artists and seeds resampled]")
    for m in models:
        done = [p for p in PAIRS if (m, p[0]) in point and (m, p[1]) in point]
        for r, q in done:
            print(f"  {m:15s} {r[-1]}: {ci(point[m, r] - point[m, q], boot[m, r] - boot[m, q])}")
        if len(done) == 3:
            gap[m] = (np.mean([point[m, r] - point[m, q] for r, q in PAIRS]),
                      np.mean([boot[m, r] - boot[m, q] for r, q in PAIRS], 0))
            print(f"  {m:15s} mean: {ci(*gap[m])}")
    c, e = "CNN", "MERT + adapter"
    if c in gap and e in gap:
        print("  CNN gap - MERT gap:", ci(gap[c][0] - gap[e][0], gap[c][1] - gap[e][1]))
    print("\nCNN vs MERT on the same test set (exact McNemar, same seed number)")
    for s in SPLITS:
        te = draws[s][0]
        for q in sorted(set(models[c][s]) & set(models[e][s])):
            A, B = (models[k][s][q].loc[te].values == y[te].values for k in (c, e))
            n1, n2 = int((A & ~B).sum()), int((B & ~A).sum())
            print(f"  {s} seed {q}: only CNN right {n1}, only MERT right {n2}, p = {binomtest(n1, n1 + n2).pvalue:.3f}")
    os.makedirs(a.out, exist_ok=True); t.to_csv(f"{a.out}/accuracy.csv", index=False)


if __name__ == "__main__":
    main()
