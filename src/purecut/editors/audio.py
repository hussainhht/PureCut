"""Sample-accurate audio editing: cuts, mutes and beeps, streamed with constant memory.

Works on decoded samples instead of an ffmpeg filter graph, so hundreds of edits cost nothing
extra, positions are exact, and a removed word can be replaced by matching room tone instead
of a hole in the soundtrack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.media import AUDIO_CLOCK, AudioStream, MediaInfo
from ..core.proc import Pipe, Progress, ffmpeg_base, ffmpeg_names, no_progress
from ..core.resolve import AudioOp, RenderPlan
from ..core.timeline import CardItem

BLOCK = 8.0  # seconds
CONTEXT = 1.6  # seconds of sound studied on each side of a mute
LONG, SOFT = 1.0, 0.1  # seconds: a silence from this length on fades this long, so that it does not sound like a fault
EDGE = 0.006  # fade at cut points, to avoid clicks

CENTER = {"5.1": 2, "5.1(side)": 2, "5.0": 2, "5.0(side)": 2, "3.0": 2, "3.1": 2, "7.1": 2, "7.1(wide)": 2, "6.1": 2, "4.0": 2, "4.1": 2}


def room_tone(context: np.ndarray, sr: int, seed: int = 0) -> np.ndarray:
    """About eight seconds of loopable background texture that matches the quiet parts of `context`.

    The noise floor is a low percentile of the short-time spectrum, so speech is left out, and
    the phases are random, so nothing intelligible can survive. Built as one inverse FFT, the
    texture is periodic and loops without a seam.
    """
    n = 1 << math.ceil(math.log2(sr * 6))
    ch = context.shape[1]
    win = 2048
    out = np.zeros((n, ch), np.float32)
    if len(context) < win * 2:
        return out
    hann = np.hanning(win).astype(np.float32)
    starts = range(0, len(context) - win + 1, win // 2)
    rng = np.random.default_rng(seed)
    freqs = np.arange(n // 2 + 1) * (win / n)
    for c in range(ch):
        spec = np.abs(np.fft.rfft(np.stack([context[s : s + win, c] for s in starts]) * hann, axis=1))
        q = 0.2
        # For noise the magnitudes are Rayleigh distributed; undo the bias of taking a low percentile.
        floor = np.quantile(spec, q, axis=0) / math.sqrt(-math.log(1 - q))
        psd = floor**2 / float((hann**2).sum())
        mag = np.sqrt(np.interp(freqs, np.arange(len(psd)), psd) * n)
        phase = rng.uniform(0, 2 * np.pi, len(mag))
        mag[0] = 0.0
        out[:, c] = np.fft.irfft(mag * np.exp(1j * phase), n)
    return out


def speech_level(context: np.ndarray, sr: int) -> float:
    """RMS of the louder half of the surrounding sound."""
    if not len(context):
        return 0.0
    mono = context.mean(axis=1)
    k = max(1, len(mono) // (sr // 50))
    rms = np.sort([math.sqrt(float((p**2).mean()) + 1e-12) for p in np.array_split(mono, k)])
    return float(np.sqrt((rms[len(rms) // 2 :] ** 2).mean()))


class SourceAudio:
    """Forward-only random access: a decoder pipe with a sliding buffer."""

    def __init__(self, info: MediaInfo, stream: AudioStream):
        self.sr, self.ch = stream.sample_rate, stream.channels
        self.buf = np.zeros((0, self.ch), np.float32)
        self.pos = 0  # absolute sample index of buf[0]
        self.eof = False
        self.pipe = Pipe(
            ffmpeg_base()
            + ["-i", info.path, "-map", f"0:{stream.index}", "-vn", "-sn", "-dn",
               "-af", AUDIO_CLOCK,
               "-f", "f32le", "-c:a", "pcm_f32le", "-ar", str(self.sr), "-ac", str(self.ch), "pipe:1"],
            stdout=True,
        )  # fmt: skip

    def get(self, a: int, b: int) -> np.ndarray:
        """Samples [a, b), zero-padded outside the stream."""
        a0, b = max(0, a), max(a, b)
        while self.pos + len(self.buf) < b and not self.eof:
            want = max(b - self.pos - len(self.buf), self.sr * 2)
            raw = self.pipe.read_exact(want * self.ch * 4)
            got = np.frombuffer(raw[: len(raw) // (4 * self.ch) * 4 * self.ch], np.float32).reshape(-1, self.ch)
            self.eof = len(got) < want
            self.buf = np.concatenate([self.buf, got])
        if a0 < self.pos:
            raise RuntimeError("audio buffer went backwards")  # guarded by release()
        part = self.buf[a0 - self.pos : max(0, b - self.pos)]
        if a0 > a or len(part) < b - a0:
            full = np.zeros((b - a, self.ch), np.float32)
            full[a0 - a : a0 - a + len(part)] = part
            return full
        return part

    def available(self, a: int, count: int) -> int:
        """How many of the next samples exist before the stream ends."""
        self.get(a, a + count)
        return max(0, min(count, self.pos + len(self.buf) - a))

    def release(self, before: int) -> None:
        if before <= self.pos + self.sr:
            return
        cut = min(len(self.buf), before - self.pos)
        if cut:
            self.buf = self.buf[cut:].copy()
            self.pos += cut
        # A long cut may skip minutes before the next retained block. Drain
        # these samples in bounded reads rather than allocating the whole gap.
        while not self.eof and self.pos < before:
            n = min(before - self.pos, self.sr * 2)
            got = len(self.pipe.read_exact(n * self.ch * 4)) // (self.ch * 4)
            self.pos += got
            self.eof = got < n

    def close(self) -> None:
        self.pipe.kill()


@dataclass
class _Active:
    op: AudioOp
    a: int
    b: int
    fill: np.ndarray | None
    beep: float  # amplitude


class Editor:
    """Applies mute/beep operations to blocks of one track, in source time."""

    def __init__(self, src: SourceAudio, stream: AudioStream, ops: list[AudioOp], beep: dict, fade: float):
        self.src, self.stream, self.beep, self.fade = src, stream, beep, fade
        self.ops = [op for op in ops if op.applies_to(stream.ordinal)]
        self.state: dict[int, _Active] = {}

    def block(self, p: int, q: int) -> np.ndarray:
        sr = self.src.sr
        self.src.release(p - round((CONTEXT + 1) * sr))
        x = self.src.get(p, q).copy()
        for k, op in enumerate(self.ops):
            a, b = round(op.start * sr), round(op.end * sr)
            b, r = max(b, a + 1), max(1, round((max(self.fade, SOFT) if op.mode == "mute" and b - a >= LONG * sr else self.fade) * sr))
            if b + r <= p or a - r >= q:
                continue
            act = self.state.get(k) or self.state.setdefault(k, self._open(op, a, b, k))
            s, e = max(a - r, p), min(b + r, q)
            idx = np.arange(s, e)
            m = self._window(idx, a, b, r)[:, None]
            seg = x[s - p : e - p]
            fill = np.zeros_like(seg)
            if act.fill is not None:
                fill += act.fill[(idx - a) % len(act.fill)]
            weight = np.ones((1, self.src.ch), np.float32)
            center = CENTER.get(self.stream.layout)
            if op.channels == "center" and center is not None and center < self.src.ch:
                weight[:] = 0.0
                weight[0, center] = 1.0
                weight[0, :2] = 0.75  # dialogue bleeds into the front pair
            if act.beep:
                tone = (act.beep * np.sin(2 * np.pi * self.beep.get("frequency", 1000) * (idx - a) / sr)).astype(np.float32)
                if center is not None and center < self.src.ch:
                    fill[:, center] += tone
                else:
                    fill += tone[:, None]
            x[s - p : e - p] = seg * (1 - m * weight) + fill * m * weight
        for k in [k for k, v in self.state.items() if v.b + self.src.sr <= p]:
            del self.state[k]
        return x

    @staticmethod
    def _window(idx: np.ndarray, a: int, b: int, r: int) -> np.ndarray:
        """1 on every sample of [a, b), with raised-cosine edges of r samples outside it."""
        edge = np.minimum(idx - (a - r) + 1, b + r - idx) / (r + 1)
        return (0.5 - 0.5 * np.cos(np.pi * np.clip(edge, 0.0, 1.0))).astype(np.float32)

    def _open(self, op: AudioOp, a: int, b: int, seed: int) -> _Active:
        sr = self.src.sr
        c = round(CONTEXT * sr)
        before = self.src.get(max(0, a - c), a) if a > 0 else np.zeros((0, self.src.ch), np.float32)
        after = self.src.get(b, b + c) if b - a < 20 * sr else np.zeros((0, self.src.ch), np.float32)
        context = np.concatenate([before, after])
        fill = room_tone(context, sr, seed) if op.fill == "room_tone" else None
        amp = 0.0
        if op.mode == "beep":
            level = speech_level(context, sr) * 10 ** (self.beep.get("relative_db", -4.0) / 20) * math.sqrt(2)
            amp = float(np.clip(level, 0.03, 0.25))
        return _Active(op, a, b, fill, amp)


def encoder_args(stream: AudioStream, container: str) -> list[str]:
    """Same codec as the source when it can be written, otherwise AAC (or FLAC for lossless in mkv)."""
    enc = ffmpeg_names("encoders")
    table = {"aac": "aac", "ac3": "ac3", "eac3": "eac3", "mp3": "libmp3lame", "opus": "libopus", "vorbis": "libvorbis", "flac": "flac", "alac": "alac"}
    codec = table.get(stream.codec)
    lossless = stream.codec in ("truehd", "mlp", "flac", "alac") or stream.codec.startswith("pcm_")
    mp4 = container in (".mp4", ".m4v", ".mov")
    if lossless and not mp4:
        return ["-c:a", "flac"]
    if codec is None or codec not in enc or (mp4 and codec in ("libvorbis", "flac", "libopus")) or stream.channels > 6 and codec in ("ac3", "eac3"):
        codec = "aac"
    if codec == "alac":
        return ["-c:a", "alac"]
    floor = {1: 96_000, 2: 192_000}.get(stream.channels, 80_000 * stream.channels)
    top = {"ac3": 640_000, "libmp3lame": 320_000, "libopus": 510_000}.get(codec, 768_000)
    rate = min(top, max(floor, stream.bit_rate or 0))
    return ["-c:a", codec, "-b:a", str(rate)]


def render_track(
    info: MediaInfo,
    stream: AudioStream,
    plan: RenderPlan,
    out: Path,
    *,
    codec: list[str],
    beep: dict,
    fade: float,
    progress: Progress = no_progress,
) -> None:
    """Write one edited audio track. It matches the timeline to the sample, plus any sound after the last picture."""
    src = SourceAudio(info, stream)
    edit = Editor(src, stream, plan.audio, beep, fade)
    sr, step = src.sr, round(BLOCK * src.sr)
    layout = ["-channel_layout", stream.layout] if stream.layout and "(" not in stream.layout else []
    enc = Pipe(
        ffmpeg_base() + ["-f", "f32le", "-ar", str(sr), "-ac", str(src.ch), *layout, "-i", "pipe:0", *codec, str(out)],
        stdin=True,
    )
    total = max(1e-6, plan.timeline.duration)
    ramp = max(1, round(EDGE * sr))
    try:
        for item, t0 in zip(plan.timeline.items, plan.timeline.starts):
            want = round((t0 + item.duration) * sr) - round(t0 * sr)
            if isinstance(item, CardItem):
                a = round(item.audio[0] * sr) if item.audio else 0
                n = min(want, round((item.audio[1] - item.audio[0]) * sr)) if item.audio else 0
            else:
                a, n = round(item.start * sr), want
            done = 0
            while done < want:
                k = min(step, want - done)
                if done < n:
                    k = min(k, n - done)
                    x = edit.block(a + done, a + done + k)
                    if t0 > 0 or done > 0:
                        _fade(x, done, n, ramp, head=t0 > 0)
                    if item is not plan.timeline.items[-1]:
                        _fade(x, done, n, ramp, tail=True)
                    src.release(a + done + k - round((CONTEXT + 1) * sr))
                else:
                    x = np.zeros((k, src.ch), np.float32)
                if not enc.write(np.clip(x, -1.0, 1.0).tobytes()):
                    enc.finish()
                    raise RuntimeError("audio encoder stopped early")
                done += k
                progress("audio", min(1.0, (t0 + done / sr) / total), f"track {stream.ordinal}")
        pos, stop = round(plan.timeline.source_end * sr), round((plan.timeline.source_end + plan.timeline.tail) * sr)
        while plan.timeline.tail and pos < stop:
            k = src.available(pos, min(step, stop - pos))
            if not k:
                break
            if not enc.write(np.clip(edit.block(pos, pos + k), -1.0, 1.0).tobytes()):
                break  # finish() reports the reason
            pos += k
        enc.finish()
    except BaseException:
        enc.kill()
        raise
    finally:
        src.close()


def _fade(x: np.ndarray, done: int, n: int, ramp: int, head: bool = False, tail: bool = False) -> None:
    idx = np.arange(done, done + len(x))
    g = np.ones(len(x), np.float32)
    if head:
        g = np.minimum(g, (idx + 1) / ramp)
    if tail:
        g = np.minimum(g, (n - idx) / ramp)
    if g.min() < 1.0:
        x *= np.clip(g, 0.0, 1.0).astype(np.float32)[:, None]
