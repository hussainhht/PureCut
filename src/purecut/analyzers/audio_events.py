"""Prototype: passages of nonverbal voice-like sound that a person may want to listen to.

It measures rhythm, pitch and harmonics only. It does not know what a sound is or means: exertion, crying,
laughter, pain, singing, animals and intimacy can all look alike. The output is a list for review in its own
format. It is deliberately not a signals file, so the planner cannot turn it into an edit.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from ..core.errors import PureCutError
from ..core.media import AUDIO_CLOCK, AudioStream, MediaInfo
from ..core.proc import ffmpeg_base, run

SR = 16000
WIN, HOP = 640, 160  # 40 ms analysis window, 10 ms step
F0 = (90.0, 600.0)  # Hz; lower voices are missed
VOICED = 0.55  # normalized autocorrelation peak
ABOVE_FLOOR, MIN_DB = 12.0, -55.0
BURST = (0.25, 2.5)  # seconds; syllables are shorter, held notes longer
GLIDE = 0.25  # semitones: pitch that moves less than this is a tone, not a voice
SMOOTH = 2.0  # semitones per step: faster jumps are not one vocal gesture
HELD = 0.5  # share of steps with no movement; more means held notes, as in music and machines
HARMONICS = 0.02  # power in harmonics 2..4 relative to the fundamental
GAP, MIN_BURSTS, MIN_SPAN = 2.5, 3, 2.0
CHUNK = 1000  # frames analyzed at once, ten seconds

LIMITS = (
    "Acoustic pattern only. It cannot tell intimacy from exertion, crying, laughter, pain, singing or animals.",
    "Sounds under music or speech, very quiet sounds, single sounds and low voices are likely missed.",
    "No candidates does not mean that the track has no such sound.",
)


def extract(info: MediaInfo, stream: AudioStream) -> np.ndarray:
    """The chosen track as 16 kHz mono on the film's clock."""
    mix = "pan=mono|c0=0.8*FC+0.1*FL+0.1*FR," if stream.channels >= 5 else ""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "track.pcm"
        run(ffmpeg_base() + ["-i", info.path, "-map", f"0:{stream.index}", "-vn", "-sn", "-dn",
                             "-af", f"{AUDIO_CLOCK},{mix}aresample={SR}", "-ac", "1", "-f", "s16le", str(out)])  # fmt: skip
        return np.fromfile(out, dtype="<i2")


def features(pcm: np.ndarray) -> dict[str, np.ndarray]:
    """Per frame: level in dBFS, periodicity, pitch in Hz and the share of harmonics."""
    n = max(0, (len(pcm) - WIN) // HOP + 1)
    out = {k: np.zeros(n, np.float32) for k in ("db", "period", "f0", "harm")}
    lo, hi = int(SR / F0[1]), int(SR / F0[0])
    hann = np.hanning(WIN)
    size = 2 * WIN
    win_ac = np.fft.irfft(np.abs(np.fft.rfft(hann, size)) ** 2)[: hi + 2]
    for s in range(0, n, CHUNK):
        m = min(CHUNK, n - s)
        part = np.asarray(pcm[s * HOP : (s + m - 1) * HOP + WIN], np.float64) / 32768.0
        x = np.lib.stride_tricks.sliding_window_view(part, WIN)[::HOP]
        x = x - x.mean(axis=1, keepdims=True)
        out["db"][s : s + m] = 10 * np.log10((x**2).mean(axis=1) + 1e-12)
        power = np.abs(np.fft.rfft(x * hann, size)) ** 2
        ac = np.fft.irfft(power)[:, : hi + 2]
        norm = ac / (ac[:, :1] + 1e-12) / (win_ac / win_ac[0])
        # The first peak that is nearly as high as the best one, so a multiple of the period is not taken for it.
        inner = norm[:, lo : hi + 1]
        peaks = (inner >= norm[:, lo - 1 : hi]) & (inner >= norm[:, lo + 1 : hi + 2])
        inner = np.where(peaks, inner, 0.0)
        lag = lo + np.argmax(inner >= 0.9 * inner.max(axis=1, keepdims=True), axis=1)
        rows = np.arange(m)
        period = np.where(inner.max(axis=1) > 0, norm[rows, lag], 0.0)
        a, b, c = norm[rows, lag - 1], norm[rows, lag], norm[rows, lag + 1]
        curve = a - 2 * b + c
        shift = np.where(np.abs(curve) > 1e-9, 0.5 * (a - c) / np.where(curve == 0, 1, curve), 0.0)
        f0 = SR / (lag + np.clip(shift, -0.5, 0.5))
        bins = np.rint(np.outer(f0, np.arange(1, 5)) * size / SR).astype(int)
        h = sum(power[rows[:, None], np.clip(bins + d, 0, power.shape[1] - 1)] for d in (-2, -1, 0, 1, 2))
        out["period"][s : s + m] = period
        out["f0"][s : s + m] = f0
        out["harm"][s : s + m] = h[:, 1:].sum(axis=1) / (h[:, 0] + 1e-12)
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def _bursts(f: dict[str, np.ndarray]) -> tuple[list[dict], float]:
    """Voiced runs that pass the acoustic checks, and the estimated noise floor of the track."""
    if not len(f["db"]):
        return [], -120.0
    floor = float(np.percentile(f["db"], 10))
    voiced = (f["period"] >= VOICED) & (f["db"] >= max(MIN_DB, floor + ABOVE_FLOOR))
    for a, b in _runs(~voiced):  # bridge dropouts of up to 50 ms
        if a and b < len(voiced) and b - a <= 5:
            voiced[a:b] = True
    out = []
    for a, b in _runs(voiced):
        seconds = (b - a) * HOP / SR
        if not BURST[0] <= seconds <= BURST[1]:
            continue
        semis = 12 * np.log2(f["f0"][a:b] / 100.0)
        steps = np.abs(np.diff(semis))
        spread = float(np.percentile(semis, 90) - np.percentile(semis, 10))
        harm = float(np.median(f["harm"][a:b]))
        jumps = float(np.percentile(steps, 95)) > SMOOTH
        if spread < GLIDE or jumps or float((steps < 0.02).mean()) > HELD or harm < HARMONICS:
            continue
        out.append(
            {
                "start": a * HOP / SR,
                "end": ((b - 1) * HOP + WIN) / SR,
                "db": float(np.median(f["db"][a:b])),
                "f0": float(np.median(f["f0"][a:b])),
                "spread": spread,
            }
        )
    return out, floor


def _covered(a: float, b: float, ranges: list[tuple[float, float]]) -> float:
    """Share of [a, b] that lies inside any of the ranges."""
    total, at = 0.0, a
    for s, e in sorted(ranges):
        s, e = max(s, at), min(e, b)
        if e > s:
            total, at = total + e - s, e
    return total / (b - a) if b > a else 0.0


def find(pcm: np.ndarray, speech: list[tuple[float, float]] | None = None, context: list[dict] | None = None) -> dict:
    """Candidates in 16 kHz mono int16 sound.

    `speech`: time ranges with dialogue, None when unknown. `context`: {start, end, note} observations from
    elsewhere, for example from a person or a picture check; they are shown beside a candidate and change nothing.
    """
    f = features(pcm)
    bursts, floor = _bursts(f)
    kept = [x for x in bursts if speech is None or _covered(x["start"], x["end"], speech) <= 0.5]
    groups: list[list[dict]] = []
    for x in kept:
        if groups and x["start"] - groups[-1][-1]["end"] <= GAP:
            groups[-1].append(x)
        else:
            groups.append([x])
    out = []
    for g in groups:
        a, b = g[0]["start"], g[-1]["end"]
        if len(g) < MIN_BURSTS or b - a < MIN_SPAN:
            continue
        near = f["db"][max(0, int((a - 10) * SR / HOP)) : int((b + 10) * SR / HOP)]
        gaps = [y["start"] - x["end"] for x, y in zip(g, g[1:])]
        out.append(
            {
                "id": f"ac-{len(out) + 1:03d}",
                "kind": "repeated_nonverbal_voice_like_sound",
                "status": "unreviewed",
                "start": round(a, 2),
                "end": round(b, 2),
                "evidence": {
                    "bursts": len(g),
                    "median_burst_seconds": round(float(np.median([x["end"] - x["start"] for x in g])), 2),
                    "median_gap_seconds": round(float(np.median(gaps)), 2),
                    "median_pitch_hz": round(float(np.median([x["f0"] for x in g]))),
                    "median_pitch_movement_semitones": round(float(np.median([x["spread"] for x in g])), 1),
                    "level_dbfs": round(float(np.median([x["db"] for x in g])), 1),
                    "track_floor_dbfs": round(floor, 1),
                    "surrounding_level_dbfs": round(float(np.median(near)), 1),
                },
                "context": {
                    "dialogue_share": None if speech is None else round(_covered(a, b, speech), 2),
                    "observations": [c["note"] for c in context or [] if c["start"] < b and c["end"] > a],
                },
            }
        )
    return {
        "candidates": out,
        "bursts_accepted": len(kept),
        "bursts_set_aside_as_dialogue": len(bursts) - len(kept),
    }


def review(
    info: MediaInfo, track: int, speech: list[tuple[float, float]] | None = None, context: list[dict] | None = None
) -> dict:
    """The review document for one audio track, which the caller has to name."""
    stream = next((s for s in info.audio if s.ordinal == track), None)
    if stream is None:
        raise PureCutError(f"There is no audio track {track}; the file has {[s.ordinal for s in info.audio]}")
    return {
        "format": "purecut-audio-candidates-0",
        "review_only": True,
        "track": {
            "audio_track": stream.ordinal,
            "stream_index": stream.index,
            "language": stream.language,
            "title": stream.title,
            "codec": stream.codec,
            "channels": stream.channels,
            "layout": stream.layout,
            "default": stream.default,
            "analyzed": "mostly the centre channel" if stream.channels >= 5 else "all channels mixed to mono",
        },
        "other_tracks_not_analyzed": [s.ordinal for s in info.audio if s.ordinal != track],
        "dialogue_times_known": speech is not None,
        "limitations": list(LIMITS),
        **find(extract(info, stream), speech, context),
    }
