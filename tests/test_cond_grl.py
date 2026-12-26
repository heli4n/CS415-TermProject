import pytest
import torch
import torch.nn.functional as F

from src.models.cond_grl import ConditionalArtistHead, genre_artist_mask, ramp_lambda
from src.models.grl import ArtistHead

GENRE = torch.tensor([0, 0, 0, 1, 1])
ARTIST = torch.tensor([0, 1, 1, 2, 1])  # artist 1 appears in both genres


def test_mask():
    assert genre_artist_mask(GENRE, ARTIST, 2, 3).tolist() == [[True, True, False], [False, True, True]]


def test_mask_rejects_unseen_artists():
    with pytest.raises(ValueError):
        genre_artist_mask([0], [-100], 2, 3)


def test_no_probability_outside_own_genre():
    head = ConditionalArtistHead(4, genre_artist_mask(GENRE, ARTIST, 2, 3)).eval()
    p = head(torch.randn(5, 4), GENRE).softmax(1)
    assert p[:3, 2].max() < 1e-6 and p[3:, 0].max() < 1e-6


def test_full_mask_equals_unconditional_head():
    cond = ConditionalArtistHead(4, torch.ones(2, 3, dtype=torch.bool), lambd=0.5).eval()
    plain = ArtistHead(4, 3, lambd=0.5).eval()
    plain.load_state_dict({k: v for k, v in cond.state_dict().items() if k != "allowed"})
    z = torch.randn(5, 4)
    assert torch.allclose(cond(z, GENRE), plain(z))


def test_gradient_is_reversed_and_scaled():
    head = ConditionalArtistHead(4, genre_artist_mask(GENRE, ARTIST, 2, 3)).eval()
    x, g = torch.randn(5, 4), []
    for lam in (-1.0, 2.0):  # lambd=-1 is the ordinary gradient
        head.lambd = lam
        z = x.clone().requires_grad_()
        F.cross_entropy(head(z, GENRE), ARTIST).backward()
        g.append(z.grad)
    assert torch.allclose(g[1], -2 * g[0], atol=1e-6)


def test_single_artist_genre_gives_no_gradient():
    head = ConditionalArtistHead(4, torch.tensor([[True, False, False]])).eval()
    z = torch.randn(2, 4, requires_grad=True)
    F.cross_entropy(head(z, torch.zeros(2, dtype=torch.long)), torch.zeros(2, dtype=torch.long)).backward()
    assert z.grad.abs().max() < 1e-6


def test_ramp_reaches_full_strength():
    assert ramp_lambda(0, 25, 10, 3.0) == 0
    assert ramp_lambda(250, 25, 10, 3.0) == pytest.approx(3.0, abs=1e-3)
    assert ramp_lambda(999, 25, 10, 3.0) == ramp_lambda(250, 25, 10, 3.0)
