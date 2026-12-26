"""Song in, genre probabilities out (ECS-65). Used by ``notebooks/CS415_G19_demo.ipynb``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.cache_logmel import compute_logmel, load_audio    # same features as in training
from src.data import audio_config as cfg
from src.models.cnn import predict_segments

CLIP_S = 30.0        # FMA clips are 30 s from the middle of the track


@dataclass
class Prediction:
    genres: list[str]
    probs: np.ndarray           # (n_genres,), mean over the segments
    audio: np.ndarray           # the clip the model heard, at cfg.SAMPLE_RATE
    logmel: np.ndarray          # (128, T) in dB
    start_s: float              # where the clip starts in the song

    @property
    def genre(self) -> str:
        return self.genres[int(self.probs.argmax())]

    def ranking(self) -> list[tuple[str, float]]:
        return [(self.genres[i], float(self.probs[i])) for i in np.argsort(-self.probs)]


def cut_clip(y: np.ndarray, start_s: float | None = None) -> tuple[np.ndarray, float]:
    """30 s from ``start_s``, or from the middle of the song. -> (clip, start in seconds)."""
    n, sr = int(CLIP_S * cfg.SAMPLE_RATE), cfg.SAMPLE_RATE
    latest = max(0, len(y) - n)
    start = latest // 2 if start_s is None else min(max(0, int(start_s * sr)), latest)
    return y[start:start + n], start / sr


def predict_song(ck: dict, path: str | Path, start_s: float | None = None) -> Prediction:
    y = load_audio(Path(path))
    if len(y) < cfg.SAMPLE_RATE:
        raise ValueError(f"{path}: shorter than one second")
    if not np.any(y):
        raise ValueError(f"{path}: the file is silent")
    clip, start = cut_clip(y, start_s)
    logmel = compute_logmel(clip)
    return Prediction(ck["genres"], predict_segments(ck, logmel).mean(0), clip, logmel, start)


def plot_prediction(pred: Prediction, title: str = ""):
    """Log-mel of the clip next to the genre probabilities. Returns the figure."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=[1.3, 1], constrained_layout=True)
    seconds = pred.logmel.shape[1] * cfg.HOP_LENGTH / cfg.SAMPLE_RATE
    left.imshow(pred.logmel, origin="lower", aspect="auto", cmap="magma",
                extent=[pred.start_s, pred.start_s + seconds, 0, cfg.N_MELS])
    left.set(xlabel="Time in the song (s)", ylabel="Mel band", title="What the model sees")

    ranking = pred.ranking()[::-1]
    values = [100 * p for _, p in ranking]
    bars = right.barh([g for g, _ in ranking], values, height=0.62,
                      color=["#b6d5f8"] * (len(values) - 1) + ["#257de0"])
    right.bar_label(bars, [f"{v:.0f}%" for v in values], padding=3, color="#191919")
    right.set_xlim(0, max(values) * 1.15)
    right.xaxis.set_visible(False)
    right.tick_params(axis="y", length=0)
    right.spines[["top", "right", "bottom"]].set_visible(False)
    right.set_title(f"Prediction: {pred.genre}")
    if title:
        fig.suptitle(title)
    return fig
