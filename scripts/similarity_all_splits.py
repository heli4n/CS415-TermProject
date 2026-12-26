#!/usr/bin/env python3
"""GP@k and ASM for every saved run on the six splits (ECS-67).

Reads the embedding files the notebooks already write, so CNN, MERT and log-mel
numbers all come from the same code:

* ``--runs NAME=DIR``: every ``.npz`` under DIR whose run name looks like
  ``artist_0_cond_lam3_seed1`` (either ``<run>.npz`` or ``<run>/emb.npz``), with
  ``track_id`` and ``embedding`` for all tracks. Artist-removal runs
  (``..._removed_fold0``) are skipped, they do not use the plain splits.
* ``--logmel-stats FILE``: ``features/logmel_stats.npz`` from the CNN notebook
  (``track_id``, ``mean``); gives the mean log-mel reference without the cache.

Embeddings are z-scored with the split's training tracks, then the metrics are
computed on its test tracks. Seeds are averaged first, then the three splits of
each type are reported as mean +- sample std.

    python scripts/similarity_all_splits.py \
        --runs cnn=cs415_final/cnn mert=results/mert_grl/runs \
        --logmel-stats cs415_final/features/logmel_stats.npz \
        --out-dir results/similarity
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines.logmel_logreg import PARTITION_ALIASES  # noqa: E402
from src.eval import similarity  # noqa: E402

SPLITS = [f"{kind}_{k}" for kind in ("random", "artist") for k in range(3)]
RUN_NAME = re.compile(r"(?P<split>(?:random|artist)_\d+)(?:_(?P<mode>none|cond|uncond))?"
                      r"_lam(?P<lam>\d+(?:\.\d+)?)(?:_seed(?P<seed>\d+))?(?P<tag>.*)")
RUN_COLS = ["model", "mode", "lam", "split", "seed"]


def parse_run_name(name: str) -> dict | None:
    """Fields of a run name; None if it is not a run on one of the plain splits."""
    m = RUN_NAME.fullmatch(name)
    if m is None or m["tag"] or m["split"] not in SPLITS:
        return None
    lam = float(m["lam"])
    # the progress-report notebooks had no mode in the name: plain GRL if lambda > 0
    mode = m["mode"] or ("uncond" if lam > 0 else "none")
    return {"split": m["split"], "mode": mode, "lam": lam, "seed": int(m["seed"] or 0)}


def find_runs(root: Path) -> list[tuple[Path, dict]]:
    if not root.is_dir():
        raise FileNotFoundError(f"no such directory: {root}")
    runs = []
    for path in sorted(root.rglob("*.npz")):
        name = path.parent.name if path.stem == "emb" else path.stem
        run = parse_run_name(name)
        if run is None:
            print(f"skipped {path}: not a plain split run", file=sys.stderr)
        else:
            runs.append((path, run))
    if not runs:
        raise ValueError(f"no runs found under {root}")
    return runs


def read_splits(splits_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for s in SPLITS:
        d = pd.read_csv(splits_dir / f"{s}.csv").set_index("track_id")
        out[s] = d.assign(split=d["split"].replace(PARTITION_ALIASES))
    return out


def evaluate_split(track_id: np.ndarray, emb: np.ndarray, split: pd.DataFrame, k: int = 10) -> dict:
    """Metrics on the split's test tracks; every track of the split must be there."""
    pos = pd.Index(track_id).get_indexer(split.index)
    if (pos < 0).any():
        raise ValueError(f"{(pos < 0).sum()} of {len(pos)} tracks of the split have no embedding")
    z = similarity.standardize(emb[pos], (split["split"] == "train").to_numpy())
    test = (split["split"] == "test").to_numpy()
    res = similarity.evaluate({"embedding": z[test], "genre": split["genre_top"].to_numpy()[test],
                               "artist_id": split["artist_id"].to_numpy()[test]}, k)
    return {"n_test": res.pop("n_tracks"), **{key: v for key, v in res.items() if key != "n_artists"}}


def summarize(runs: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Mean over seeds, then mean and sample std over the splits of each type."""
    metrics = [f"gp@{k}", f"gp@{k}_unfiltered", "asm"]
    per_split = runs.groupby(["model", "mode", "lam", "split"], as_index=False)[metrics].mean()
    per_split["split_type"] = per_split["split"].str.split("_").str[0]
    g = per_split.groupby(["model", "mode", "lam", "split_type"])
    out = g[metrics].agg(["mean", "std"])
    out.columns = [f"{m}_{stat}" for m, stat in out.columns]
    out.insert(0, "n_splits", g.size())
    return out.reset_index()


def markdown_table(summary: pd.DataFrame, k: int = 10) -> str:
    def cell(row, m):
        sd = row[f"{m}_std"]
        return f"{row[f'{m}_mean']:.3f}" + ("" if np.isnan(sd) else f" ± {sd:.3f}")

    lines = [f"| model | GRL | λ | splits | GP@{k} | GP@{k} unfiltered | ASM |", "|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r['model']} | {r['mode']} | {r['lam']:g} | {r['split_type']} ×{r['n_splits']} | "
                     f"{cell(r, f'gp@{k}')} | {cell(r, f'gp@{k}_unfiltered')} | {cell(r, 'asm')} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", default=[], metavar="NAME=DIR")
    ap.add_argument("--logmel-stats", type=Path, default=None)
    ap.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "splits")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, default=Path("results/similarity"))
    args = ap.parse_args(argv)
    if not args.runs and args.logmel_stats is None:
        ap.error("give --runs and/or --logmel-stats")

    splits, rows = read_splits(args.splits_dir), []
    if args.logmel_stats is not None:
        with np.load(args.logmel_stats) as f:
            tid, mean = f["track_id"], f["mean"]
        for s in SPLITS:
            rows.append({"model": "logmel", "mode": "none", "lam": 0.0, "split": s, "seed": 0,
                         **evaluate_split(tid, mean, splits[s], args.k)})
    for spec in args.runs:
        name, sep, root = spec.partition("=")
        if not (name and sep and root):
            ap.error(f"--runs needs NAME=DIR, got '{spec}'")
        for path, run in find_runs(Path(root)):
            with np.load(path) as f:
                tid, emb = f["track_id"], f["embedding"]
            rows.append({"model": name, **run, **evaluate_split(tid, emb, splits[run["split"]], args.k)})

    runs = pd.DataFrame(rows).sort_values(RUN_COLS, ignore_index=True)
    dup = runs[runs.duplicated(RUN_COLS, keep=False)]
    if len(dup):
        raise ValueError(f"the same run was found twice:\n{dup[RUN_COLS].to_string(index=False)}")
    summary = summarize(runs, args.k)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out_dir / "runs.csv", index=False)
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    print(markdown_table(summary, args.k))
    print(f"\n{len(runs)} runs -> {args.out_dir}")
    return summary


if __name__ == "__main__":
    main()
