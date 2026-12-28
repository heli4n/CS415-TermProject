"""Tests for the demo (ECS-65): src/models/cnn.py and src/demo.py."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import demo  # noqa: E402
from src.data import audio_config as cfg  # noqa: E402
from src.models import cnn  # noqa: E402

GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop", "Instrumental", "International", "Pop", "Rock"]
SR = cfg.SAMPLE_RATE


@pytest.fixture(scope="module")
def training_code(tmp_path_factory):
    """``cnn_core.py`` exactly as the training notebook writes it."""
    d = tmp_path_factory.mktemp("notebook")
    nb = json.loads((REPO_ROOT / "notebooks" / "CS415_G19_CNN_final.ipynb").read_text())
    for cell in nb["cells"]:
        first, _, body = "".join(cell["source"]).partition("\n")
        if first in ("%%writefile /content/common.py", "%%writefile /content/cnn_core.py"):
            (d / Path(first.split()[1]).name).write_text(body)
    sys.path.insert(0, str(d))
    try:
        import cnn_core
        yield cnn_core
    finally:
        sys.path.remove(str(d))
        for name in ("cnn_core", "common"):
            sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def model_file(training_code, tmp_path_factory):
    """An untrained model saved the way the training notebook does it."""
    torch.manual_seed(0)
    model = training_code.CNN(8)
    path = tmp_path_factory.mktemp("model") / "model.pt"
    mu, sd = np.linspace(-40, -20, 128, dtype=np.float32), np.linspace(10, 15, 128, dtype=np.float32)
    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "genres": GENRES}, path)
    return path


def tone(seconds, freq=440.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t) + 0.01 * np.random.default_rng(0).normal(size=len(t))).astype(np.float32)


@pytest.mark.parametrize("frames", [1292, 1290, 700])
def test_same_probabilities_as_the_training_notebook(training_code, model_file, frames):
    ck = cnn.load_checkpoint(model_file)
    model = training_code.CNN(8)
    model.load_state_dict(ck["model"].state_dict())
    logmel = (np.random.default_rng(1).normal(-30, 12, (128, frames))).astype(np.float16)
    # the notebook's own steps: wrap-pad or cut to T, then predict_all
    T = cnn.CLIP_FRAMES
    a = np.pad(logmel, ((0, 0), (0, T - frames)), mode="wrap") if frames < T else logmel
    X = torch.from_numpy(a[:, :T])[None]
    expected, _ = training_code.predict_all(model, X, torch.from_numpy(ck["mu"]), torch.from_numpy(ck["sd"]))
    got = cnn.predict_segments(ck, logmel)
    assert got.shape == (10, 8)
    np.testing.assert_allclose(got.mean(0), expected[0], atol=1e-5)


def test_checkpoint_with_other_objects_is_refused(tmp_path):
    torch.save({"state_dict": {}, "genres": GENRES, "extra": Path("x")}, tmp_path / "bad.pt")
    with pytest.raises(Exception, match="[Ww]eights"):
        cnn.load_checkpoint(tmp_path / "bad.pt")


def test_cut_clip():
    y = np.arange(100 * SR, dtype=np.float32)
    clip, start = demo.cut_clip(y)
    assert len(clip) == 30 * SR and start == pytest.approx(35.0)          # middle of the song
    assert demo.cut_clip(y, 10)[1] == pytest.approx(10.0)
    assert demo.cut_clip(y, 95)[1] == pytest.approx(70.0)                 # never runs past the end
    clip, start = demo.cut_clip(y[:12 * SR])
    assert len(clip) == 12 * SR and start == 0


@pytest.mark.parametrize("seconds", [5, 45])
def test_predict_song(model_file, tmp_path, seconds):
    import soundfile as sf
    path = tmp_path / "song.wav"
    stereo = np.stack([tone(seconds), tone(seconds, 220.0)], axis=1)
    sf.write(path, np.repeat(stereo, 2, axis=0), 2 * SR)                  # stereo, other sample rate
    pred = demo.predict_song(cnn.load_checkpoint(model_file), path)
    assert pred.probs.sum() == pytest.approx(1, abs=1e-5)
    assert pred.genre == pred.ranking()[0][0] == GENRES[int(pred.probs.argmax())]
    assert len(pred.audio) == pytest.approx(min(seconds, 30) * SR, abs=2)
    fig = demo.plot_prediction(pred, "song")
    assert f"Prediction: {pred.genre}" in fig.axes[1].get_title()


def test_silent_and_tiny_files_are_refused(model_file, tmp_path):
    import soundfile as sf
    ck = cnn.load_checkpoint(model_file)
    for name, y, msg in (("silent", np.zeros(5 * SR), "silent"), ("tiny", tone(0.2), "shorter")):
        sf.write(tmp_path / f"{name}.wav", y, SR)
        with pytest.raises(ValueError, match=msg):
            demo.predict_song(ck, tmp_path / f"{name}.wav")
