"""Artist-filtered similarity metrics (ECS-22).

Both metrics use cosine similarity between track embeddings.

GP@k (proposal Eq. 2) -- genre precision at k with artist filtering. For each
query track q, all tracks by q's artist (and q itself) are removed from the
candidate set; the remaining tracks are ranked by cosine similarity and

    GP@k(q) = |{j in top-k(q) : genre_j == genre_q}| / min(k, n_candidates(q))
    GP@k    = mean over queries with at least one candidate

With ``filter_artist=False`` only q itself is removed (the usual, artist-leaking
precision@k), so the gap between the two shows how much "same genre"
neighbours are really "same artist" neighbours.

ASM (proposal Eq. 3) -- artist similarity margin, averaged over artists:

    ASM(a) = mean_{i<j, a_i == a_j == a} cos(z_i, z_j)
           - mean_{a_i == a, a_j != a, g_i == g_j} cos(z_i, z_j)
    ASM    = mean of ASM(a) over artists with at least two tracks

i.e. how much closer an artist's tracks are to each other than to same-genre
tracks by other artists. ASM > 0 means the embedding clusters by artist beyond
what genre explains. Every artist counts once: averaging over pairs instead
would let a few prolific artists decide the number (in the artist_0 test
partition, 5 of 88 artists own 85% of the same-artist pairs).

``scripts/mert_cond_grl.py`` uses the same per-artist average, except that it
gives all tracks of an artist the genre of the artist's first track. The two
agree when every artist has one genre; 5-14 test artists per split have more.

Input file ``embeddings_<partition>.npz`` (see ``docs/data_contract.md``):

    track_id   int   (N,)
    embedding  float (N, D)
    genre      str or int (N,)   top-level genre
    artist_id  int   (N,)

CLI::

    python -m src.eval.similarity results/embeddings_test.npz --k 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REQUIRED_KEYS = ("track_id", "embedding", "genre", "artist_id")


def _l2_normalize(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"embeddings must be (N, D), got shape {emb.shape}")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero-norm embedding: cosine similarity undefined")
    return emb / norms


def _check_lengths(emb, *arrays) -> int:
    n = len(emb)
    for a in arrays:
        if len(a) != n:
            raise ValueError(f"length mismatch: {len(a)} labels for {n} embeddings")
    return n


def gp_at_k_per_query(emb: np.ndarray, genres, artists, k: int = 10,
                      filter_artist: bool = True, chunk_size: int = 1024) -> np.ndarray:
    """GP@k for every query track; NaN where the query has no candidates."""
    if k < 1:
        raise ValueError("k must be >= 1")
    genres, artists = np.asarray(genres), np.asarray(artists)
    n = _check_lengths(emb, genres, artists)
    x = _l2_normalize(emb)
    out = np.full(n, np.nan)
    kk = min(k, n - 1)
    if kk < 1:
        return out

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        rows = np.arange(stop - start)
        sim = x[start:stop] @ x.T                        # (c, n)
        sim[rows, start + rows] = -np.inf                # never retrieve itself
        if filter_artist:
            sim[artists[start:stop, None] == artists[None, :]] = -np.inf
        n_valid = np.isfinite(sim).sum(axis=1)

        top = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]   # top-kk, unordered
        valid = np.isfinite(np.take_along_axis(sim, top, axis=1))
        hits = (genres[top] == genres[start:stop, None]) & valid
        denom = np.minimum(n_valid, k)
        has = denom > 0
        out[start:stop][has] = hits.sum(axis=1)[has] / denom[has]
    return out


def genre_precision_at_k(emb: np.ndarray, genres, artists, k: int = 10,
                         filter_artist: bool = True, chunk_size: int = 1024) -> float:
    """Mean GP@k over queries that have at least one candidate (Eq. 2)."""
    per_q = gp_at_k_per_query(emb, genres, artists, k, filter_artist, chunk_size)
    if np.all(np.isnan(per_q)):
        raise ValueError("no query has any candidate track")
    return float(np.nanmean(per_q))


def standardize(emb: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """z-score every dimension with the training tracks' mean and std."""
    emb, train_mask = np.asarray(emb, dtype=np.float32), np.asarray(train_mask, dtype=bool)
    _check_lengths(emb, train_mask)
    if not train_mask.any():
        raise ValueError("no training tracks: check the partition labels")
    train = emb[train_mask]
    return (emb - train.mean(axis=0)) / (train.std(axis=0) + 1e-6)


def artist_similarity_margin(emb: np.ndarray, genres, artists) -> dict:
    """ASM (Eq. 3) plus its two terms, all averaged over artists."""
    genres, artists = np.asarray(genres), np.asarray(artists)
    _check_lengths(emb, genres, artists)
    x = _l2_normalize(emb)
    ids, counts = np.unique(artists, return_counts=True)
    if counts.max() < 2:
        raise ValueError("no same-artist pairs: every artist has a single track")

    same, cross = [], []
    for a in ids[counts >= 2]:
        own = np.flatnonzero(artists == a)
        sim = x[own] @ x.T
        other = (genres[own, None] == genres[None, :]) & (artists != a)[None, :]
        if not other.any():
            continue                        # nobody else in this artist's genre(s)
        same.append(sim[:, own][np.triu_indices(len(own), 1)].mean())
        cross.append(sim[other].mean())
    if not same:
        raise ValueError("no same-genre / different-artist pairs")
    sim_same, sim_cross = float(np.mean(same)), float(np.mean(cross))
    return {
        "asm": sim_same - sim_cross,
        "sim_same_artist": sim_same,
        "sim_same_genre_diff_artist": sim_cross,
        "n_artists_asm": len(same),
    }


def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        missing = [k for k in REQUIRED_KEYS if k not in f.files]
        if missing:
            raise KeyError(f"{path}: missing keys {missing}; need {list(REQUIRED_KEYS)}")
        data = {k: f[k] for k in REQUIRED_KEYS}
    _check_lengths(data["embedding"], data["track_id"], data["genre"], data["artist_id"])
    return data


def save_embeddings(path: str | Path, track_id, embedding, genre, artist_id) -> None:
    """Writes the npz in the contract format (genre stored as fixed-width str/int)."""
    genre = np.asarray(genre)
    if genre.dtype == object:
        genre = genre.astype(str)
    np.savez(path, track_id=np.asarray(track_id, dtype=np.int64),
             embedding=np.asarray(embedding, dtype=np.float32),
             genre=genre, artist_id=np.asarray(artist_id, dtype=np.int64))


def evaluate(data: dict[str, np.ndarray], k: int = 10) -> dict:
    emb, g, a = data["embedding"], data["genre"], data["artist_id"]
    res = {
        "n_tracks": int(len(emb)),
        "n_artists": int(len(np.unique(a))),
        f"gp@{k}": genre_precision_at_k(emb, g, a, k, filter_artist=True),
        f"gp@{k}_unfiltered": genre_precision_at_k(emb, g, a, k, filter_artist=False),
    }
    res.update(artist_similarity_margin(emb, g, a))
    return res


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="GP@k and ASM for an embeddings_<partition>.npz")
    ap.add_argument("npz", type=Path)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", type=Path, default=None, help="also write results as JSON")
    args = ap.parse_args(argv)
    res = {"file": str(args.npz), **evaluate(load_embeddings(args.npz), args.k)}
    print(json.dumps(res, indent=2))
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    main()
