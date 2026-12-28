"""Tests for scripts/similarity_reference.py and similarity_all_splits.py (ECS-67)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import similarity_all_splits as all_splits  # noqa: E402
import similarity_reference as reference  # noqa: E402


@pytest.fixture()
def data(tmp_path):
    """240 tracks, 40 artists, 2 genres; split files use the ECS-15 column names and labels."""
    rng = np.random.default_rng(0)
    artist = np.repeat(np.arange(40), 6)
    genre = np.where(artist % 2, "Rock", "Pop")
    tid = np.arange(240) * 3 + 2
    emb = rng.normal(size=(40, 12))[artist] + 0.5 * rng.normal(size=(240, 12)) + 5
    emb[:, :2] += np.where(artist % 2, 2, -2)[:, None]
    splits = tmp_path / "splits"
    splits.mkdir()
    labels = np.array(["training"] * 6 + ["validation", "test", "test", "test"])
    for s in all_splits.SPLITS:
        kind, seed = s.split("_")
        r = np.random.default_rng(int(seed))
        part = labels[r.permutation(240) % 10] if kind == "random" else labels[r.permutation(40) % 10][artist]
        pd.DataFrame({"track_id": tid, "genre_top": genre, "artist_id": artist, "album_id": 0,
                      "split": part}).to_csv(splits / f"{s}.csv", index=False)
    return tid, emb.astype(np.float32), splits, tmp_path


@pytest.mark.parametrize("name, expected", [
    ("artist_0_cond_lam3_seed1", ("artist_0", "cond", 3.0, 1)),
    ("random_2_none_lam0_seed2", ("random_2", "none", 0.0, 2)),
    ("artist_1_uncond_lam0.3_seed0", ("artist_1", "uncond", 0.3, 0)),
    ("artist_0_lam0.1", ("artist_0", "uncond", 0.1, 0)),
    ("random_1_lam0_seed0", ("random_1", "none", 0.0, 0)),
])
def test_parse_run_name(name, expected):
    run = all_splits.parse_run_name(name)
    assert (run["split"], run["mode"], run["lam"], run["seed"]) == expected


@pytest.mark.parametrize("name", ["random_0_none_lam0_seed1_removed_fold0", "logmel_stats", "artist_7_none_lam0_seed0"])
def test_parse_run_name_rejects_other_files(name):
    assert all_splits.parse_run_name(name) is None


def test_all_splits_end_to_end(data):
    tid, emb, splits, tmp = data
    order = np.random.default_rng(1).permutation(len(tid))       # file order must not matter
    for s in all_splits.SPLITS:
        for seed in (0, 1):
            d = tmp / "cnn" / f"{s}_none_lam0_seed{seed}"
            d.mkdir(parents=True)
            np.savez(d / "emb.npz", track_id=tid[order], embedding=emb[order].astype(np.float16))
    skipped = tmp / "cnn" / "random_0_none_lam0_seed1_removed_fold0"
    skipped.mkdir()
    np.savez(skipped / "emb.npz", track_id=tid, embedding=emb)
    np.savez(tmp / "logmel_stats.npz", track_id=tid, mean=emb)

    summary = all_splits.main(["--runs", f"cnn={tmp / 'cnn'}", "--logmel-stats", str(tmp / "logmel_stats.npz"),
                               "--splits-dir", str(splits), "--out-dir", str(tmp / "out")])
    runs = pd.read_csv(tmp / "out" / "runs.csv")
    assert len(runs) == 12 + 6
    assert set(summary.split_type) == {"random", "artist"} and (summary.n_splits == 3).all()
    # same vectors in both sources (up to float16), so the same numbers
    a, b = (runs[(runs.model == m) & (runs.seed == 0)].set_index("split") for m in ("cnn", "logmel"))
    np.testing.assert_allclose(a["asm"], b["asm"], atol=1e-2)
    # vectors were built around artist centres
    assert (summary["asm_mean"] > 0.2).all()


def test_all_splits_needs_every_track(data):
    tid, emb, splits, tmp = data
    np.savez(tmp / "logmel_stats.npz", track_id=tid[1:], mean=emb[1:])
    with pytest.raises(ValueError, match="1 of 240 tracks"):
        all_splits.main(["--logmel-stats", str(tmp / "logmel_stats.npz"), "--splits-dir", str(splits),
                         "--out-dir", str(tmp / "out")])


def test_reference_agrees_with_all_splits_on_real_split_format(data):
    tid, emb, splits, tmp = data
    cache = tmp / "cache"
    cache.mkdir()
    for t, v in zip(tid, emb):
        np.save(cache / f"{t:06d}.npy", np.repeat(v[:, None], 4, axis=1))
    np.savez(tmp / "logmel_stats.npz", track_id=tid, mean=emb)
    all_splits.main(["--logmel-stats", str(tmp / "logmel_stats.npz"), "--splits-dir", str(splits),
                     "--out-dir", str(tmp / "out")])
    row = pd.read_csv(tmp / "out" / "runs.csv").set_index("split").loc["artist_1"]
    res = reference.main(["--cache-dir", str(cache), "--meta", str(splits / "artist_1.csv")])
    assert res["n_tracks"] == row["n_test"]
    assert res["asm"] == pytest.approx(row["asm"], abs=1e-6)
    assert res["gp@10"] == pytest.approx(row["gp@10"], abs=1e-6)


def test_reference_rejects_empty_partition(data):
    tid, emb, splits, tmp = data
    np.save(tmp / f"{tid[0]:06d}.npy", emb[0][:, None])
    only = pd.read_csv(splits / "artist_0.csv").head(1).assign(split="training")
    only.to_csv(tmp / "one.csv", index=False)
    with pytest.raises(SystemExit):
        reference.main(["--cache-dir", str(tmp), "--meta", str(tmp / "one.csv")])
