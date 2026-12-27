"""Synthetic demonstration media with exact ground truth. Shapes, tones and neutral text only.

Every frame carries its own number as a barcode, so tests can prove which source frames ended
up in an output. A textured disc on a known path stands in for "content to blur".
"""

from __future__ import annotations

import json
import math
import wave
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from .core.proc import Pipe, ffmpeg_base, run

BITS = 16
CELL = 12  # barcode cell size in pixels


@dataclass
class DemoSpec:
    width: int = 640
    height: int = 360
    fps: Fraction = Fraction(24)
    seconds: float = 12.0
    shots: tuple[float, ...] = (4.0, 8.0)  # cut times
    channels: int = 2
    sample_rate: int = 48000
    target: tuple[float, float] = (1.0, 7.0)  # when the disc is visible
    words: tuple[tuple[float, float], ...] = field(default_factory=lambda: tuple((0.5 + k, 0.9 + k) for k in range(11)))

    @property
    def frames(self) -> int:
        return round(self.seconds * self.fps)


def target_box(spec: DemoSpec, t: float) -> tuple[float, float, float, float] | None:
    """Exact normalised box of the moving disc at time t."""
    a, b = spec.target
    if not a <= t < b:
        return None
    u = (t - a) / (b - a)
    r = 0.09 * spec.height
    cx = spec.width * (0.2 + 0.6 * u)
    cy = spec.height * (0.55 + 0.18 * math.sin(2 * math.pi * u * 1.5))
    return (cx - r) / spec.width, (cy - r) / spec.height, 2 * r / spec.width, 2 * r / spec.height


def draw_frame(spec: DemoSpec, n: int, base: dict[int, np.ndarray]) -> np.ndarray:
    t = n / float(spec.fps)
    shot = sum(t >= c for c in spec.shots)
    if shot not in base:
        rng = np.random.default_rng(100 + shot)
        small = rng.integers(60, 150, (spec.height // 20 + 1, spec.width // 20 + 1, 3), dtype=np.uint8)
        img = np.repeat(np.repeat(small, 20, 0), 20, 1)[: spec.height, : spec.width]
        tint = np.array([(1.0, 0.8, 0.7), (0.7, 1.0, 0.8), (0.75, 0.8, 1.0)][shot % 3])
        base[shot] = (img * tint).astype(np.uint8)
    f = base[shot].copy()
    box = target_box(spec, t)
    if box:
        x, y, w, h = box[0] * spec.width, box[1] * spec.height, box[2] * spec.width, box[3] * spec.height
        cx, cy, r = x + w / 2, y + h / 2, w / 2
        yy, xx = np.mgrid[0 : spec.height, 0 : spec.width].astype(np.float32)
        inside = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r
        check = ((np.floor((xx - x) / 6) + np.floor((yy - y) / 6)) % 2) > 0  # texture that moves with the disc
        f[inside & check] = (255, 0, 255)
        f[inside & ~check] = (250, 250, 40)
    for k in range(BITS):
        f[0:CELL, k * CELL : (k + 1) * CELL] = 235 if n >> k & 1 else 16
    return f


def read_barcode(frame: np.ndarray) -> int:
    """Frame number shown in a decoded RGB or gray frame of the original size."""
    g = frame.mean(axis=2) if frame.ndim == 3 else frame
    m = CELL // 4
    return sum((1 << k) for k in range(BITS) if g[m : CELL - m, k * CELL + m : (k + 1) * CELL - m].mean() > 125)


def make_audio(spec: DemoSpec) -> np.ndarray:
    """Quiet hum everywhere plus one louder tone burst per "word" (burst k has 500 + 50k Hz)."""
    n = round(spec.seconds * spec.sample_rate)
    t = np.arange(n) / spec.sample_rate
    rng = np.random.default_rng(7)
    x = 0.01 * rng.standard_normal(n) + 0.008 * np.sin(2 * np.pi * 110 * t)
    for k, (a, b) in enumerate(spec.words):
        i, j = round(a * spec.sample_rate), min(n, round(b * spec.sample_rate))
        if j > i:
            env = np.minimum(1, np.minimum(np.arange(j - i), np.arange(j - i)[::-1]) / 240)
            x[i:j] += 0.25 * env * np.sin(2 * np.pi * (500 + 50 * k) * t[i:j])
    return np.repeat(x[:, None], spec.channels, axis=1).astype(np.float32)


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def make_video(path: Path, spec: DemoSpec | None = None, *, audio: Path | None = None, codec: list[str] | None = None,
               subtitles: list[Path] | None = None, acodec: list[str] | None = None) -> Path:  # fmt: skip
    spec = spec or DemoSpec()
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = path.with_suffix(".demo.wav")
    if audio is None:
        write_wav(wav, make_audio(spec), spec.sample_rate)
    cmd = [a for a in ffmpeg_base() if a != "-nostdin"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{spec.width}x{spec.height}", "-r", f"{spec.fps.numerator}/{spec.fps.denominator}", "-i", "pipe:0",
            "-i", str(audio or wav)]  # fmt: skip
    for s in subtitles or []:
        cmd += ["-i", str(s)]
    cmd += ["-map", "0:v", "-map", "1:a"]
    for k in range(len(subtitles or [])):
        cmd += ["-map", f"{k + 2}:0"]
    cmd += codec or ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-g", "48", "-pix_fmt", "yuv420p"]
    cmd += acodec or ["-c:a", "aac", "-b:a", "160k"]
    if subtitles:
        cmd += ["-c:s", "mov_text" if path.suffix == ".mp4" else "srt"]
    cmd += ["-shortest", str(path)] if audio else [str(path)]
    base: dict[int, np.ndarray] = {}
    with Pipe(cmd, stdin=True) as p:
        for n in range(spec.frames):
            if not p.write(draw_frame(spec, n, base).tobytes()):
                break
    wav.unlink(missing_ok=True)
    return path


def make_subtitles(path: Path, lines: list[tuple[float, float, str]]) -> Path:
    def ts(t: float) -> str:
        ms = round(t * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    path.write_text("\n".join(f"{k}\n{ts(a)} --> {ts(b)}\n{t}\n" for k, (a, b, t) in enumerate(lines, 1)), encoding="utf-8")
    return path


def make_demo(folder: Path) -> dict:
    """The demo project used by `purecut demo`: a video, subtitles, and signals that a detector or
    agent would normally produce. Nothing in it is sensitive; the labels are stand-ins."""
    folder.mkdir(parents=True, exist_ok=True)
    spec = DemoSpec(seconds=16.0, shots=(4.0, 8.0, 12.0), target=(1.0, 7.0))
    video = make_video(folder / "demo.mp4", spec)
    srt = make_subtitles(
        folder / "demo.en.srt",
        [(0.5, 2.0, "A shape crosses the screen."), (2.5, 4.0, "Get that damn disc!"), (8.5, 10.0, "She leaves for the station."), (13.0, 15.0, "The end.")],
    )
    keys = [{"t": t, "box": [round(v, 4) for v in target_box(spec, t)]} for t in (1.0, 3.0, 5.0, 6.9)]
    signals = {
        "version": "1.0",
        "source": {"provider": "demo", "note": "Simulated findings on synthetic shapes"},
        "reviewed": [],
        "story_cards": [{"start": 8.0, "end": 12.0, "text": "She leaves for the station.", "language": "en", "grounded_in": ["demo.en.srt#3"]}],
        "signals": [
            {"id": "disc", "label": "nudity", "start": 1.0, "end": 7.0, "score": 0.95, "modality": "manual", "regions": [{"keyframes": keys, "shape": "ellipse"}]},
            {"id": "word", "label": "profanity", "start": 3.5, "end": 3.9, "score": 0.97, "modality": "speech", "audio_track": 0,
             "evidence": {"certainty": "strong", "category": "curse", "masked": "d***"}},
            {"id": "shot3", "label": "explicit_sex", "start": 8.4, "end": 11.5, "score": 0.93, "modality": "manual", "note": "Stand-in for a scene to remove"},
        ],
    }  # fmt: skip
    path = folder / "demo.signals.json"
    path.write_text(json.dumps(signals, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"video": str(video), "subtitles": str(srt), "signals": str(path)}


def concat_vfr(a: Path, b: Path, out: Path) -> Path:
    """Two clips with different frame rates in one file, for variable-frame-rate tests."""
    listing = out.with_suffix(".txt")
    listing.write_text(f"file '{a.name}'\nfile '{b.name}'\n", encoding="utf-8")
    run(ffmpeg_base() + ["-f", "concat", "-safe", "0", "-i", listing.name, "-c", "copy", str(out.resolve())], cwd=a.parent)
    listing.unlink()
    return out
