"""Tests for scripts/make_report_figures.py (ECS-66)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import make_report_figures as fig  # noqa: E402


def test_grl_changes_are_paired_by_split():
    rows = []
    for i, split in enumerate(fig.ARTIST_SPLITS):
        base = 0.5 + 0.1 * i                                  # splits differ in difficulty
        for seed, noise in ((0, -0.01), (1, 0.01)):           # cancels in the seed mean
            rows.append((split, "none", 0.0, seed, base + noise))
            rows.append((split, "cond", 3.0, seed, base - 0.01 * i + noise))
    rows.append(("random_0", "none", 0.0, 0, 0.99))           # random splits are ignored
    d = pd.DataFrame(rows, columns=["split", "mode", "lam", "seed", "test_acc"])
    ch = fig.grl_changes(d, "test_acc")
    assert len(ch) == 1
    assert ch.loc[0, ["mean", "min", "max"]].tolist() == pytest.approx([-0.01, -0.02, 0.0])


def predictions(rows):
    cols = ["track_id", "genre"] + [f"{r}_seed{k}" for r in ("none_lam0", "cond_lam3") for k in range(3)]
    return pd.DataFrame(rows, columns=cols)


def test_example_groups_and_confusion():
    pred = predictions([
        (1, 0, 0, 0, 0, 0, 0, 0),      # right
        (2, 0, 1, 1, 1, 1, 1, 1),      # wrong, same mistake
        (3, 0, 1, 1, 1, 0, 0, 0),      # fixed
        (4, 1, 1, 1, 1, 0, 0, 0),      # broken
        (5, 1, 1, 0, 1, 1, 1, 1),      # seeds disagree: not an example
        (6, 1, 0, 0, 0, 2, 2, 2),      # wrong twice, but differently
    ])
    groups = fig.example_groups(pred, "cond_lam3")
    assert {k: v["track_id"].tolist() for k, v in groups.items()} == \
        {"right": [1], "wrong": [2], "fixed": [3], "broken": [4]}
    np.testing.assert_allclose(fig.confusion(pred, "none_lam0", n=2), [[3 / 9, 6 / 9], [4 / 9, 5 / 9]])


def test_removal_flips():
    rows = [(1, 1, 0, 1)] * 3 + [(2, 0, 1, 0)] * 3 + [(3, 1, 0, 0)] * 3 + [(4, 1, 0, 1), (4, 1, 1, 1), (4, 1, 0, 1)]
    d = pd.DataFrame(rows, columns=["track_id", "full", "removed", "control"]).assign(split="random_0")
    assert fig.removal_flips(d) == {"tracks": 4, "right_only_with_artist": 1, "right_only_without_artist": 1}


def test_pick_is_reproducible_and_covers_different_genres():
    g = pd.DataFrame({"track_id": range(30), "genre": np.arange(30) % 3})
    a, b = fig.pick(g, 3), fig.pick(g.sample(frac=1, random_state=5), 3)
    assert a["track_id"].tolist() == b["track_id"].tolist()
    assert a["genre"].nunique() == 3


def test_figures_from_the_repo_results(tmp_path):
    groups = fig.main(["--out", str(tmp_path)])
    assert all(len(g) >= 2 for g in groups.values())
    for name in ("method", "grl_lambda", "confusion"):
        assert (tmp_path / f"{name}.pdf").stat().st_size > 5000
        assert (tmp_path / f"{name}.png").exists()
    # the committed table is the one the script produces
    committed = REPO_ROOT / "docs" / "report" / "figures" / "prediction_examples.tex"
    assert (tmp_path / "prediction_examples.tex").read_text() == committed.read_text()
