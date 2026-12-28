"""The CNN of ``notebooks/CS415_G19_CNN_final.ipynb``, for using its saved weights.

The layers must stay the same as in the notebook, otherwise ``model.pt`` does
not load; ``tests/test_demo.py`` compares the two.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

SEG = 128            # frames per segment, ~3 s
CLIP_FRAMES = 1290   # frames per track in training, ~30 s -> 10 segments


class CNN(nn.Module):
    def __init__(self, n_genres=8, embed_dim=128, ch=(32, 64, 128, 256), p=0.3):
        super().__init__()
        layers, c_in = [], 1
        for c in ch:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Dropout(p), nn.Linear(2 * ch[-1], embed_dim), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(embed_dim, n_genres)
        self.embed_dim = embed_dim

    def embed(self, x):                      # (B, 1, 128, SEG) -> (B, embed_dim)
        h = self.features(x)
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        return self.proj(h)

    def head(self, z):
        return self.fc(self.drop(z))

    def forward(self, x):
        return self.head(self.embed(x))


def load_checkpoint(path: str | Path) -> dict:
    """``model.pt`` -> {"model", "mu", "sd", "genres"}, model in eval mode on the CPU."""
    # The file also holds two numpy arrays. Allowing just those types keeps
    # torch.load from running arbitrary code hidden in a downloaded file.
    rebuild = np.empty(0).__reduce__()[0]
    allowed = [np.ndarray, np.dtype, type(np.dtype(np.float32)),
               (rebuild, "numpy.core.multiarray._reconstruct"), (rebuild, "numpy._core.multiarray._reconstruct")]
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    model = CNN(n_genres=len(ck["genres"]))
    model.load_state_dict(ck["state_dict"])
    return {"model": model.eval(), "mu": np.asarray(ck["mu"], np.float32),
            "sd": np.asarray(ck["sd"], np.float32), "genres": [str(g) for g in ck["genres"]]}


@torch.no_grad()
def predict_segments(ck: dict, logmel: np.ndarray) -> np.ndarray:
    """(128, T) log-mel in dB -> (n_segments, n_genres) probabilities.

    Same steps as ``predict_all`` in the notebook; the track prediction is the
    mean over the segments.
    """
    x = np.asarray(logmel, dtype=np.float16)             # the training cache is float16
    if x.shape[1] < CLIP_FRAMES:
        x = np.pad(x, ((0, 0), (0, CLIP_FRAMES - x.shape[1])), mode="wrap")
    n_seg = CLIP_FRAMES // SEG
    x = x[:, :n_seg * SEG].astype(np.float32)
    x = (x - ck["mu"][:, None]) / ck["sd"][:, None]
    x = torch.from_numpy(x).reshape(len(x), n_seg, SEG).permute(1, 0, 2)[:, None]
    return ck["model"](x).softmax(1).numpy()
