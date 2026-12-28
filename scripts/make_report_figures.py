#!/usr/bin/env python3
"""Report figures (ECS-66), made from the result files in ``results/``.

Writes to ``docs/report/figures/`` (PDF for LaTeX, PNG for slides and video):

* ``method``:      model with the genre head and the conditional artist adversary
* ``grl_lambda``:  what plain and conditional GRL change as lambda grows
* ``confusion``:   genre confusion matrix of MERT without GRL on unseen artists
* ``prediction_examples.tex``: right / wrong example tracks

    python scripts/make_report_figures.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)     # timestamp notes while embedding fonts

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIST_SPLITS = ("artist_0", "artist_1", "artist_2")
SEEDS = (0, 1, 2)

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
MODES = {"cond": ("Conditional GRL", "#257de0", "o"), "uncond": ("Plain GRL", "#f47230", "s")}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "mathtext.fontset": "cm", "pdf.fonttype": 42, "savefig.dpi": 300,
})


# --------------------------------------------------------------------- data
def grl_changes(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Change of ``metric`` against the no-GRL run of the same split (seeds averaged)."""
    d = results[results["split"].isin(ARTIST_SPLITS)]
    per_split = d.groupby(["mode", "lam", "split"])[metric].mean()
    diff = per_split - per_split.loc[("none", 0.0)].reindex(per_split.index, level="split")
    diff = diff.drop(index="none", level="mode")
    return diff.groupby(level=["mode", "lam"]).agg(["mean", "min", "max"]).reset_index()


def load_predictions(results_dir: Path) -> pd.DataFrame:
    """Test predictions of the artist-disjoint splits, one row per split and track."""
    return pd.concat([pd.read_csv(results_dir / "mert_grl" / f"test_predictions_{s}.csv").assign(split=s)
                      for s in ARTIST_SPLITS], ignore_index=True)


def confusion(pred: pd.DataFrame, run: str, n: int = 8) -> np.ndarray:
    """Rows: true genre, columns: prediction; share of the row, all splits and seeds pooled."""
    cm = np.zeros((n, n))
    for k in SEEDS:
        np.add.at(cm, (pred["genre"], pred[f"{run}_seed{k}"]), 1)
    return cm / cm.sum(1, keepdims=True)


def example_groups(pred: pd.DataFrame, run: str) -> dict[str, pd.DataFrame]:
    """Tracks on which all three seeds agree (per run), grouped by what GRL did to them."""
    base = pred[[f"none_lam0_seed{k}" for k in SEEDS]].to_numpy()
    grl = pred[[f"{run}_seed{k}" for k in SEEDS]].to_numpy()
    same = (base == base[:, :1]).all(1) & (grl == grl[:, :1]).all(1)
    d = pred.loc[same, ["track_id", "genre"]].assign(base=base[same, 0], grl=grl[same, 0])
    b, g = d["base"] == d["genre"], d["grl"] == d["genre"]
    return {"right": d[b & g], "wrong": d[~b & ~g & (d["base"] == d["grl"])],
            "fixed": d[~b & g], "broken": d[b & ~g]}


def removal_flips(removal: pd.DataFrame) -> dict[str, int]:
    """Tracks whose result flips in all three seeds when their artist leaves the training set
    and does not flip when as many control tracks leave."""
    r = removal.groupby(["split", "track_id"])[["full", "removed", "control"]].sum()
    lost = (r["full"] == 3) & (r["control"] == 3) & (r["removed"] == 0)
    gained = (r["full"] == 0) & (r["control"] == 0) & (r["removed"] == 3)
    return {"tracks": len(r), "right_only_with_artist": int(lost.sum()), "right_only_without_artist": int(gained.sum())}


def pick(group: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """n random tracks with different genres, so the examples are not hand-picked."""
    shuffled = group.drop_duplicates("track_id").sort_values("track_id").sample(frac=1, random_state=seed)
    return shuffled.drop_duplicates("genre").head(n)


# ------------------------------------------------------------------ figures
def save(fig, out_dir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        meta = {"CreationDate": None} if ext == "pdf" else None    # same input, same file
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03, metadata=meta)
    plt.close(fig)


def plot_lambda(results: pd.DataFrame, out_dir: Path) -> None:
    panels = [("test_acc", 100, "Test accuracy\npoints, higher is better"),
              ("probe_within", 100, "Within-genre artist probe\npoints, lower is better"),
              ("gp10", 1, "GP@10\nhigher is better"), ("asm", 1, "ASM\nlower is better")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.15), constrained_layout=True)
    for ax, (metric, scale, title) in zip(axes, panels):
        ch = grl_changes(results, metric)
        ax.axhline(0, color=INK2, lw=1, ls=(0, (5, 3)), zorder=1)
        for i, (mode, (label, color, marker)) in enumerate(MODES.items()):
            d = ch[ch["mode"] == mode].sort_values("lam")
            x = d["lam"] * (0.95 if i == 0 else 1.05)               # keep the error bars apart
            ax.errorbar(x, scale * d["mean"], yerr=scale * np.array([d["mean"] - d["min"], d["max"] - d["mean"]]),
                        color=color, marker=marker, ms=4.5, mec="white", mew=0.7, lw=1.6, elinewidth=0.8,
                        label=label, zorder=3 - 0.1 * i)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        ax.minorticks_off()
        ax.set_xlim(0.075, 15)
        ax.set_title(title, loc="left")
        ax.set_xlabel("λ")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Change vs. no GRL")
    axes[0].annotate("no GRL", (15, 0), xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
                     fontsize=6.5, color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    save(fig, out_dir, "grl_lambda")


def plot_confusion(cm: np.ndarray, genres: list[str], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 3.1), constrained_layout=True)
    ax.imshow(cm, cmap=BLUES, vmin=0, vmax=max(0.8, cm.max()))
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > 0.4 else INK)
    ax.set_xticks(range(len(genres)), genres, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(genres)), genres)
    ax.set_xticks(np.arange(len(genres) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(genres) - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted genre")
    ax.set_ylabel("True genre")
    save(fig, out_dir, "confusion")


def plot_method(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    ax.set(xlim=(0, 146), ylim=(0, 49))
    ax.axis("off")
    frozen, trained, adv = ("#efefef", "#9c9c9c"), ("#e4f0fd", "#257de0"), ("#ece8fc", "#6a4ce2")

    def box(x, y, w, h, title, sub="", style=trained):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=style[0], ec=style[1], lw=0.9))
        ax.text(x + w / 2, y + h / 2 + (1.9 * (1 + sub.count("\n")) if sub else 0), title, ha="center",
                va="center", fontsize=8, fontweight="bold")
        if sub:
            ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center", fontsize=6.5, color=INK2,
                    linespacing=1.25)

    def arrow(a, b, color=INK2, ls="-", rad=0.0, lw=1.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    top, mid, bottom, h = 34, 20.5, 7, 13                # row positions and box height
    box(0, mid, 13, h, "Audio", "30 s clip", ("#ffffff", INK2))
    box(19, top, 17, h, "Log-mel", "128 bands", frozen)
    box(41, top, 18, h, "CNN", "from scratch")
    box(19, bottom, 17, h, "MERT", "frozen, 1 layer", frozen)
    box(41, bottom, 18, h, "Adapter", "2-layer MLP")
    box(66, mid, 20, h, "Embedding z", "128-d")
    box(110, top, 21, h, "Genre head", "8 genres")
    box(94, bottom, 11, h, "GRL", "× (−λ)", adv)
    box(110, bottom, 21, h, "Artist head", "artists of the\ntrack's genre", adv)
    y_top, y_mid, y_bottom = (y + h / 2 for y in (top, mid, bottom))
    for a, b in [((13, y_mid + 2), (19, y_top)), ((13, y_mid - 2), (19, y_bottom)),
                 ((36, y_top), (41, y_top)), ((36, y_bottom), (41, y_bottom)),
                 ((59, y_top), (66, y_mid + 2)), ((59, y_bottom), (66, y_mid - 2)),
                 ((86, y_mid + 2), (110, y_top)), ((86, y_mid - 2), (94, y_bottom + 2)),
                 ((105, y_bottom), (110, y_bottom)), ((131, y_top), (135, y_top)), ((131, y_bottom), (135, y_bottom))]:
        arrow(a, b)
    ax.text(136, y_top, r"$\mathcal{L}_{\mathrm{genre}}$", va="center", fontsize=9)
    ax.text(136, y_bottom, r"$\mathcal{L}_{\mathrm{artist}}$", va="center", fontsize=9)
    ax.text(39.5, y_mid, "one of the two encoders", ha="center", va="center", fontsize=6.5, color=INK2, style="italic")
    # reversed gradient on its way back to the encoder
    arrow((94, bottom + 2.5), (76, mid), color=adv[1], ls=(0, (4, 2)), rad=-0.4, lw=1.2)
    ax.text(78, bottom - 1, "reversed gradient", ha="center", va="center", fontsize=6.5, color=INK)
    save(fig, out_dir, "method")


# -------------------------------------------------------------------- table
GROUP_TEXT = {
    "right": "Right with and without GRL",
    "wrong": "Same mistake with and without GRL",
    "fixed": "Right only with conditional GRL",
    "broken": "Right only without GRL",
}


def examples_table(groups: dict[str, pd.DataFrame], genres: list[str], n: int = 2) -> str:
    lines = [r"\begin{tabular}{rlll}", r"  \toprule",
             r"  Track & True genre & No GRL & Conditional GRL \\"]
    for key, text in GROUP_TEXT.items():
        lines += [r"  \midrule", rf"  \multicolumn{{4}}{{l}}{{\emph{{{text}}} ({len(groups[key])} tracks)}} \\"]
        for r in pick(groups[key], n).itertuples():
            lines.append(f"  {r.track_id} & {genres[r.genre]} & {genres[r.base]} & {genres[r.grl]} \\\\")
    return "\n".join(lines + [r"  \bottomrule", r"\end{tabular}"]) + "\n"


def main(argv: list[str] | None = None) -> dict[str, pd.DataFrame]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--splits", type=Path, default=REPO_ROOT / "splits")
    ap.add_argument("--run", default="cond_lam3", help="GRL run used for the example tracks")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "report" / "figures")
    args = ap.parse_args(argv)

    genres = sorted(pd.read_csv(args.splits / "artist_0.csv")["genre_top"].unique())   # label order of the runs
    results = pd.read_csv(args.results / "mert_grl" / "results.csv")
    pred = load_predictions(args.results)
    groups = example_groups(pred, args.run)

    args.out.mkdir(parents=True, exist_ok=True)
    plot_method(args.out)
    plot_lambda(results, args.out)
    plot_confusion(confusion(pred, "none_lam0", len(genres)), genres, args.out)
    (args.out / "prediction_examples.tex").write_text(examples_table(groups, genres))
    print("examples:", {k: len(v) for k, v in groups.items()}, f"of {len(pred)} test tracks")
    print("artist removal:", removal_flips(pd.read_csv(args.results / "artist_removal" / "mert_predictions.csv")))
    print("->", args.out)
    return groups


if __name__ == "__main__":
    main()
