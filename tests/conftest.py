from __future__ import annotations

import shutil
from fractions import Fraction

import numpy as np
import pytest

from purecut import demo
from purecut.core.media import probe
from purecut.core.proc import ffmpeg_base, run


def pytest_addoption(parser):
    parser.addoption("--run-models", action="store_true", help="also run tests that need downloaded AI models")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-models"):
        skip = pytest.mark.skip(reason="needs --run-models")
        for item in items:
            if "models" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def media(tmp_path_factory):
    """Shared source clips. Tests must copy or only read them."""
    d = tmp_path_factory.mktemp("media")
    spec = demo.DemoSpec()
    demo.make_video(d / "clip.mp4", spec)
    return d / "clip.mp4", spec


@pytest.fixture
def clip(media, tmp_path):
    src, spec = media
    path = tmp_path / "movie.mp4"
    shutil.copy(src, path)
    return path, spec


def decode(path, gray=False):
    """Every coded frame exactly once, without any frame-rate conversion."""
    v = probe(path).video
    raw = run(ffmpeg_base() + ["-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24", "pipe:1"], binary=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape((-1, v.height, v.width) if gray else (-1, v.height, v.width, 3)))


def barcodes(path):
    return [demo.read_barcode(f) for f in decode(path, gray=True)]


def pcm(path, track=0, sr=48000):
    raw = run(ffmpeg_base() + ["-i", str(path), "-map", f"0:a:{track}", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"], binary=True).stdout
    return np.frombuffer(raw, np.float32)


def tone(x, freq, a, b, sr=48000):
    """Amplitude of one frequency in x[a:b] seconds."""
    seg = x[round(a * sr) : round(b * sr)]
    t = np.arange(len(seg)) / sr
    return 2 * abs(np.mean(seg * np.exp(-2j * np.pi * freq * t))) if len(seg) else 0.0


NTSC = Fraction(24000, 1001)
