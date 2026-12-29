"""Speech to text with word times. Any recogniser that implements Transcriber can be used."""

from __future__ import annotations

import math
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np

from ..core.errors import MissingDependency
from ..core.media import AUDIO_CLOCK, AudioStream, MediaInfo
from ..core.models import require, usable
from ..core.proc import Progress, ffmpeg_base, no_progress, run
from ..core.workspace import Workspace
from .ctc import omni
from .onnx import cores

SR = 16000
WINDOW = (180.0, 300.0)  # a window ends at the quietest moment between these lengths
SPEECH_VERSION = 3


class Transcriber(Protocol):
    id: str

    def transcribe(self, pcm: np.ndarray, language: str | None = None, hint: str | None = None) -> dict:
        """{"language": "en", "segments": [{"start", "end", "text", "words": [{"w", "start", "end", "p"}]}]}, seconds from pcm[0]."""
        ...


class Whisper:
    """faster-whisper (CTranslate2) on CPU or CUDA."""

    def __init__(self, size: str = "small"):
        self.id = f"whisper-{size}"
        self.at_once = 2 if cores() >= 6 else 1  # two windows side by side use many cores better than one
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is not None:
                return self._model
            folder = require(self.id)
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise MissingDependency("faster-whisper is not installed", hint='pip install "purecut[speech]"') from None
            self._model = WhisperModel(str(folder), device="auto", compute_type="auto", cpu_threads=max(1, (cores() + self.at_once - 1) // self.at_once), num_workers=self.at_once)
            return self._model

    def transcribe(self, pcm: np.ndarray, language: str | None = None, hint: str | None = None) -> dict:
        segments, info = self._load().transcribe(
            pcm,
            language=language,
            beam_size=5,
            word_timestamps=True,
            # Each window stands alone: earlier mistakes must not steer later text.
            condition_on_previous_text=False,
            hotwords=hint,
            vad_filter=hint is None,
            # Permissive: a missed mutter is worse than a little wasted time.
            vad_parameters=dict(threshold=0.3, min_silence_duration_ms=700, speech_pad_ms=350),
            hallucination_silence_threshold=3.0,
        )
        out = []
        for s in segments:
            words = [{"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3), "p": round(w.probability, 3)} for w in s.words or []]
            out.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(), "words": words})
        got = {"language": info.language, "segments": out}
        if language and hint is None and out:
            # Told the wrong language, Whisper translates instead of writing down what was said.
            got["heard"] = self.detect(pcm)
        return got

    def detect(self, pcm: np.ndarray) -> list:
        """The language spoken in this clip, and how sure that is."""
        heard, p, _ = self._load().detect_language(pcm, vad_filter=True)
        return [heard, round(float(p), 3)]


class Ears:
    """Two recognisers: the language spoken in each stretch decides which one writes it down.

    Whisper small gets 48% of the words wrong in clear Hindi and drops whole sentences from a film. OmniASR gets 27%
    wrong, and is better in Arabic too (docs/RESEARCH.md). It cannot tell languages apart, so Whisper does that.
    """

    OMNI = ("hi", "ar")

    def __init__(self, whisper: Whisper, omni: Transcriber):
        self.whisper, self.omni = whisper, omni
        self.id = f"{whisper.id}+{omni.id}"
        self.at_once = whisper.at_once

    def transcribe(self, pcm: np.ndarray, language: str | None = None, hint: str | None = None) -> dict:
        needed = language is None or (language in self.OMNI and hint is None)  # Whisper checks the other languages itself
        heard = self.whisper.detect(pcm) if needed and len(pcm) else None
        lang = language or (heard[0] if heard else None)
        if lang not in self.OMNI:
            return {**self.whisper.transcribe(pcm, language, hint), "by": self.whisper.id}
        got = {**self.omni.transcribe(pcm, lang), "by": self.omni.id}
        return {**got, "heard": heard} if language and heard and got["segments"] else got


    def other(self, language: str) -> Transcriber | None:
        """For the final check: the model that did not write the transcript, where it knows the language well enough."""
        return {"en": self.omni, "ar": self.whisper}.get(language)  # Whisper small is no help in Hindi


def default_transcriber(size: str | None = None) -> Transcriber | None:
    """The best installed recogniser. With a size: that Whisper model and nothing else."""
    if size:
        require(f"whisper-{size}")
        return Whisper(size)
    whisper = next((Whisper(s) for s in ("small", "medium", "base", "tiny") if usable(f"whisper-{s}")), None)
    second = omni()
    return Ears(whisper, second) if whisper and second else whisper or second


def extract_pcm(info: MediaInfo, stream: AudioStream, ws: Workspace, *, center: bool = False) -> np.ndarray:
    """The track as 16 kHz mono on the film's clock, memory-mapped from disk."""
    kind = "center" if center else "speech"
    path = ws.path("audio", f"{kind}-{stream.ordinal}.pcm")
    if not path.is_file():
        tmp = path.with_name(f"{uuid.uuid4().hex[:8]}-{path.name}")
        # Film dialogue sits in the centre channel; music and effects are mostly elsewhere.
        mix = "pan=mono|c0=0.8*FC+0.1*FL+0.1*FR," if stream.channels >= 5 else ""
        if center:
            mix = "pan=mono|c0=FC,"
        run(ffmpeg_base() + ["-i", info.path, "-map", f"0:{stream.index}", "-vn", "-sn", "-dn",
                             "-af", f"{AUDIO_CLOCK},{mix}aresample={SR}", "-ac", "1",
                             "-f", "s16le", str(tmp)])  # fmt: skip
        tmp.replace(path)
    if path.stat().st_size < 2:
        return np.zeros(0, np.int16)
    return np.memmap(path, dtype="<i2", mode="r")


def to_float(pcm: np.ndarray, boost: bool = False) -> np.ndarray:
    x = np.asarray(pcm, dtype=np.float32) / 32768.0
    peak = float(np.abs(x).max()) if len(x) else 0.0
    return x * min(8.0, 0.8 / peak) if boost and peak > 1e-4 else x


def windows(pcm: np.ndarray, length: tuple[float, float] | None = None) -> list[tuple[int, int]]:
    lo, hi = (round(s * SR) for s in length or WINDOW)
    out, pos, n = [], 0, len(pcm)
    hop = SR // 20
    while n - pos > hi:
        part = np.asarray(pcm[pos + lo : pos + hi], dtype=np.float32)
        frames = part[: len(part) // hop * hop].reshape(-1, hop)
        level = np.sqrt((frames**2).mean(axis=1))
        level = np.convolve(level, np.ones(8) / 8, mode="same")  # a real pause, not a gap inside a word
        cut = pos + lo + (int(level.argmin()) * hop) + hop // 2
        out.append((pos, cut))
        pos = cut
    out.append((pos, n))
    return out


def transcribe_track(
    info: MediaInfo, stream: AudioStream, ws: Workspace, asr: Transcriber, language: str | None = None, progress: Progress = no_progress
) -> dict:
    """{"track", "language", "provider", "cues": [{"id", "start", "end", "text", "words"}]} in film time."""
    pcm = extract_pcm(info, stream, ws)
    parts = windows(pcm) if len(pcm) else []
    cues, languages, votes, by = [], {}, [], Counter()

    def listen(span: tuple[int, int]) -> dict:
        a, b = span
        return ws.cached("speech", [SPEECH_VERSION, stream.ordinal, a, b, asr.id, language], lambda: asr.transcribe(to_float(pcm[a:b]), language))

    pool = ThreadPoolExecutor(getattr(asr, "at_once", 1))
    try:
        for n, ((a, b), part) in enumerate(zip(parts, pool.map(listen, parts))):
            t0 = a / SR
            votes += [part["heard"]] if "heard" in part else []
            by[part.get("by", asr.id)] += len(part["segments"])
            for s in part["segments"]:
                languages[part["language"]] = languages.get(part["language"], 0.0) + s["end"] - s["start"]
                cues.append({
                    "id": f"a{stream.ordinal}-{len(cues) + 1}", "track": stream.ordinal, "language": part["language"],
                    "start": round(s["start"] + t0, 3), "end": round(s["end"] + t0, 3), "text": s["text"],
                    "words": [{**w, "start": round(w["start"] + t0, 3), "end": round(w["end"] + t0, 3)} for w in s["words"]],
                })  # fmt: skip
            progress("speech", (n + 1) / len(parts), f"track {stream.ordinal}, {b / SR / 60:.1f} min")
    finally:
        pool.shutdown(cancel_futures=True)  # after an error or an interruption: do not listen to the rest of the film first
    main = max(languages, key=languages.get, default="und")
    votes = Counter(heard for heard, p in votes if p >= 0.8)
    likely = max(votes, key=votes.get, default=main)
    other = {"sounds_like": likely} if likely != main and votes[likely] > votes[main] else {}
    return {"track": stream.ordinal, "language": main, "provider": max(by, key=by.get, default=asr.id), "cues": cues, **other}


def refine(pcm: np.ndarray, start: float, end: float, prev_end: float | None, next_start: float | None) -> tuple[float, float]:
    """Move word edges to the quietest nearby moment. Recogniser times are off by about 0.1 s."""

    def quietest(lo: float, hi: float, prefer: float) -> float:
        lo = max(0.0, lo)
        a, b = round(lo * SR), min(len(pcm), round(hi * SR))
        hop = SR // 100
        if b - a < 3 * hop:
            return prefer
        x = np.asarray(pcm[a : a + (b - a) // hop * hop], dtype=np.float32).reshape(-1, hop)
        db = 20 * np.log10(np.sqrt((x**2).mean(axis=1)) + 1.0)
        db = np.convolve(np.pad(db, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        t = lo + (np.arange(len(db)) + 0.5) * hop / SR
        # Distance costs a little, so a clear dip nearby beats a slightly deeper one far away.
        return float(t[int((db + 110.0 * np.abs(t - prefer)).argmin())])

    # Never across the neighbouring words: a quiet spot behind them is not the edge of this one.
    room0 = max(0.0, start - max(prev_end if prev_end is not None else -math.inf, start - 0.25))
    room1 = max(0.0, min(next_start if next_start is not None else math.inf, end + 0.25) - end)
    end = min(end, start + 1.2) if room1 > 0.3 else end  # an isolated word stretched over a pause
    s = quietest(start - room0, start + 0.05, start)
    e = quietest(end - 0.04, end + room1, end)
    return (s, e) if e - s >= 0.08 else (start, end)


def write_transcript(path: Path, transcripts: list[dict], mask) -> None:
    """Plain, masked transcript for agents and people."""

    def ts(t: float) -> str:
        return f"{int(t // 3600):02d}:{int(t // 60 % 60):02d}:{t % 60:05.2f}"

    lines = []
    for tr in transcripts:
        lines.append(f"# {tr.get('name') or 'audio track ' + str(tr.get('track'))} ({tr['language']}, {tr['provider']})")
        lines += [f"[{c['id']}] {ts(c['start'])} - {ts(c['end'])}  {mask(c['text'])}" for c in tr["cues"]]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
