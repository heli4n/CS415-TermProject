# Data contract (draft)

> Draft started in ECS-17, extended in ECS-67.

## Log-mel cache — `cache/logmel/{track_id:06d}.npy`

Produced by `scripts/cache_logmel.py`. All settings come from `src/data/audio_config.py`.

| | |
|---|---|
| audio | resampled to 22 050 Hz, mono |
| features | mel power spectrogram, n_fft 2048, hop 512, 128 mel bands, fmin 0, fmax 11 025 Hz |
| scale | `librosa.power_to_db(ref=1.0, amin=1e-10, top_db=80)`: absolute dB, **not** normalised per track |
| array | `float16`, shape `(128, n_frames)`; a ~30 s clip gives ~1292 frames |
| size | ~0.33 MB per track, so ~2.6 GB for all 8000 FMA-small tracks |

Normalisation (mean/std) is done downstream using **train split statistics only**.
Only files that are readable and at least 29 s long are cached.

## Bad files — `cache/bad_files.csv`

Written by the same script, used by the data audit (ECS-14) to exclude tracks.

| column | meaning |
|---|---|
| `track_id` | int |
| `path` | mp3 path the script read |
| `reason` | `unreadable` (decode error / non-finite output) or `short` (< `MIN_DURATION_S`) |
| `duration_s` | decoded duration, empty if unreadable |
| `error` | exception message for `unreadable` |

## Tracks and splits — `clean_tracks.csv`, `splits/{random,artist}_{0,1,2}.csv`

Written by ECS-14 and ECS-15; one row per track, 7994 tracks. Columns: `track_id`,
`genre_top`, `artist_id`, `album_id`, `split`, with `split` in
`training` / `validation` / `test`. `scripts/check_splits.py` checks the split files.

## Embeddings of a run

Written by the notebooks and `scripts/mert_cond_grl.py` as `<run>/emb.npz` or `<run>.npz`.

| key | shape | meaning |
|---|---|---|
| `track_id` | `(N,)` int | **all** tracks, not only test |
| `embedding` | `(N, D)` float16 | output of `embed()`, not normalised |

`<run>` is `{split}_{mode}_lam{λ}_seed{k}`, e.g. `artist_0_cond_lam3_seed1`, with `mode` in
`none` / `uncond` / `cond`. `scripts/similarity_all_splits.py` reads these files, adds genre,
artist and partition from the split CSV and z-scores with the training tracks.

`python -m src.eval.similarity` and `scripts/plot_embeddings.py` take a file for a single
partition instead, `embeddings_<partition>.npz`, with `genre` and `artist_id` `(N,)` as extra
keys. They use the vectors as they are, so z-score them first.

## Model interface

The CNN and the MERT adapter in `notebooks/` have `embed(x) -> (B, D)`,
`head(z) -> (B, n_genres)` and `embed_dim`; see `src/models/interface.py`.
