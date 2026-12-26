"""Confidence intervals for the MERT GRL sweep and the artist-removal test.

Bootstrap over test artists. GRL: seeds are averaged per track, then the three artist-disjoint
splits are averaged. Usage (from the repo root): python scripts/mert_stats.py
"""
import numpy as np
import pandas as pd

SPLITS = ["artist_0", "artist_1", "artist_2"]
rng = np.random.default_rng(0)
tables = {s: pd.read_csv(f"results/mert_grl/test_predictions_{s}.csv") for s in SPLITS + ["random_0", "random_1", "random_2"]}


def correct(split, run):
    d = tables[split]
    return np.mean([d[f"{run}_seed{k}"] == d.genre for k in range(3)], 0)


def grl_diff(a, b, n_boot=4000):
    means, boots = [], []
    for s in SPLITS:
        diff = correct(s, a) - correct(s, b)
        _, ix = np.unique(tables[s].artist_id, return_inverse=True)
        total, n = np.bincount(ix, diff), np.bincount(ix)
        k = rng.integers(0, len(n), (n_boot, len(n)))
        means.append(diff.mean())
        boots.append(total[k].sum(1) / n[k].sum(1))
    lo, hi = np.percentile(np.mean(boots, 0), [2.5, 97.5])
    return f"{100 * np.mean(means):+.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def split_gap(n_boot=4000):
    """Accuracy gap random_k - artist_k without GRL, averaged over the three pairs."""
    means, boots = [], []
    for k in range(3):
        acc = {}
        for s in (f"random_{k}", f"artist_{k}"):
            c = correct(s, "none_lam0")
            _, ix = np.unique(tables[s].artist_id, return_inverse=True)
            total, n = np.bincount(ix, c), np.bincount(ix)
            b = rng.integers(0, len(n), (n_boot, len(n)))
            acc[s] = c.mean(), total[b].sum(1) / n[b].sum(1)
        r, a = acc[f"random_{k}"], acc[f"artist_{k}"]
        means.append(r[0] - a[0])
        boots.append(r[1] - a[1])
    lo, hi = np.percentile(np.mean(boots, 0), [2.5, 97.5])
    return f"{100 * np.mean(means):+.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


print("GRL, accuracy difference in points, 95% CI")
for lam in ["0.1", "0.3", "1", "3", "10"]:
    print(f"lam {lam:>3}  cond-none {grl_diff(f'cond_lam{lam}', 'none_lam0')}"
          f"  uncond-none {grl_diff(f'uncond_lam{lam}', 'none_lam0')}"
          f"  cond-uncond {grl_diff(f'cond_lam{lam}', f'uncond_lam{lam}')}")

d = pd.read_csv("results/artist_removal/mert_predictions.csv")
print("\nArtist removal, accuracy (%):", (100 * d[["full", "removed", "control"]].mean()).round(1).to_dict())
g = d.groupby("artist")[["full", "removed", "control"]].sum().assign(n=d.groupby("artist").size())
b = g.values[rng.integers(0, len(g), (5000, len(g)))].sum(1)
for name, i, j in [("control-removed", 2, 1), ("full-removed", 0, 1), ("full-control", 0, 2)]:
    t = g.values.sum(0)
    lo, hi = np.percentile(100 * (b[:, i] - b[:, j]) / b[:, 3], [2.5, 97.5])
    print(f"{name}: {100 * (t[i] - t[j]) / t[3]:+.1f} [{lo:.1f}, {hi:.1f}]")

print("\nRandom minus artist-disjoint accuracy, no GRL:", split_gap())
