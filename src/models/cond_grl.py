"""Genre-conditional artist adversary, shared by the CNN and the MERT adapter.

Same GRL and MLP as ``ArtistHead``; the only difference is that the artist softmax is
restricted to the training artists of the track's own genre. The reversed gradient then
carries artist information beyond genre instead of attacking genre itself.

Usage::

    enc   = ArtistLabelEncoder(artist_ids[train])
    allow = genre_artist_mask(genre[train], enc.encode(artist_ids[train]), n_genres, len(enc))
    adv   = ConditionalArtistHead(embed_dim, allow)
    adv.lambd = ramp_lambda(step, steps_per_epoch, ramp_epochs=10, max_lambda=3.0)
    loss  = ce(genre_logits, y) + ce(adv(z, y), enc.encode(batch_artist_ids))

Select the checkpoint only among epochs >= ramp_epochs. Otherwise early stopping can return
a model that was trained before the adversary reached its full strength.
"""

from __future__ import annotations

import torch

from src.models.grl import ArtistHead, ganin_lambda


def genre_artist_mask(genre, artist_idx, n_genres: int, n_artists: int) -> torch.Tensor:
    """Bool (n_genres, n_artists): artist has a training track in that genre."""
    genre = torch.as_tensor(genre, dtype=torch.long)
    artist_idx = torch.as_tensor(artist_idx, dtype=torch.long)
    if (artist_idx < 0).any():
        raise ValueError("build the mask from training tracks only")
    mask = torch.zeros(n_genres, n_artists, dtype=torch.bool)
    mask[genre, artist_idx] = True
    return mask


class ConditionalArtistHead(ArtistHead):
    def __init__(self, embed_dim: int, allowed: torch.Tensor, **kwargs):
        super().__init__(embed_dim, n_artists=allowed.shape[1], **kwargs)
        self.register_buffer("allowed", allowed.bool())

    def forward(self, z: torch.Tensor, genre: torch.Tensor) -> torch.Tensor:
        logits = super().forward(z).float()  # float32: -1e9 overflows in fp16 autocast
        return logits.masked_fill(~self.allowed[genre], -1e9)


def ramp_lambda(step: int, steps_per_epoch: int, ramp_epochs: int, max_lambda: float) -> float:
    """Ganin schedule compressed into the first ``ramp_epochs`` epochs, then constant."""
    return ganin_lambda(step / (ramp_epochs * steps_per_epoch), max_lambda)
