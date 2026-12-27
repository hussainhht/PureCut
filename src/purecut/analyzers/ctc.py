"""Speech to text with the OmniASR CTC model, the same local file that finds exact word edges.

It writes down the sounds it hears, letter by letter. It cannot translate, and it does not make up
sentences for noise. Whisper does both when it knows a language badly.
"""

from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

from ..core.models import usable
from .align import _MULTI, _STEP, Aligner
from .onnx import cores

SR = 16000
PIECE = (14.0, 24.0)  # seconds; a piece ends at the quietest moment between these lengths
PAUSE = 0.7  # seconds of silence that start a new line
LINE = 8.0  # and no line is longer than this
ALPHABETS = {
    "hi": lambda c: "\u0900" <= c <= "\u0963" or "\u0970" < c <= "\u097f",
    "ar": lambda c: "\u0621" <= c <= "\u0652" or c in "\u0670\u0671\u067e\u0686\u06a4\u06a9\u06af\u06cc",
    "en": lambda c: "a" <= c.lower() <= "z" or c == "'",
}


class OmniAsr:
    id = "omniasr-300m"

    def __init__(self):
        self.at_once = 2 if cores() >= 6 else 1
        self._model: Aligner | None = None
        self._lock = threading.Lock()

    def _load(self) -> Aligner:
        with self._lock:
            self._model = self._model or Aligner(_MULTI)
            return self._model

    @lru_cache(maxsize=8)
    def _letters(self, language: str | None) -> tuple[np.ndarray, list[str]]:
        """Token numbers that may be written, and what they stand for. Number 0 is "nothing here"."""
        vocab = self._load()._vocab
        allowed = ALPHABETS.get(language or "", lambda c: True)
        names = {i: c for c, i in vocab.items() if i and (c == " " or (len(c) == 1 and allowed(c)))}
        return np.array([0, *names]), ["", *names.values()]

    def transcribe(self, pcm: np.ndarray, language: str | None = None, hint: str | None = None) -> dict:
        from .speech import windows

        words = []
        for a, b in windows(pcm, PIECE) if len(pcm) else []:
            words += [{**w, "start": round(w["start"] + a / SR, 3), "end": round(w["end"] + a / SR, 3)} for w in self._words(pcm[a:b], language)]
        lines: list[list[dict]] = []
        for w in words:
            if not lines or w["start"] - lines[-1][-1]["end"] > PAUSE or w["end"] - lines[-1][0]["start"] > LINE:
                lines.append([])
            lines[-1].append(w)
        return {"language": language or _script("".join(w["w"] for w in words)), "segments": [
            {"start": ws[0]["start"], "end": ws[-1]["end"], "text": " ".join(w["w"] for w in ws), "words": ws} for ws in lines
        ]}  # fmt: skip

    def _words(self, pcm: np.ndarray, language: str | None) -> list[dict]:
        if len(pcm) < 400 or float(np.abs(pcm).max()) < 1e-4:
            return []
        ids, letters = self._letters(language)
        logp = self._load().emissions(pcm, merge=False)[:, ids]
        best = logp.argmax(axis=1)
        spans: list[tuple[int, int, str, float]] = []  # first frame, last frame + 1, letter, probability
        for t, i in enumerate(best):
            if i and t and i == best[t - 1]:
                a, _, c, p = spans[-1]
                spans[-1] = (a, t + 1, c, max(p, float(np.exp(logp[t, i]))))
            elif i:
                spans.append((t, t + 1, letters[i], float(np.exp(logp[t, i]))))
        groups: list[list[tuple[int, int, str, float]]] = [[]]
        for s in spans:
            if s[2] == " ":
                groups.append([])
            else:
                groups[-1].append(s)
        groups = [g for g in groups if g]
        out = []
        for n, g in enumerate(groups):
            # Letters are spikes in the middle of their sound: a word reaches half way to its neighbours, but not far.
            left = groups[n - 1][-1][1] if n else -99
            right = groups[n + 1][0][0] if n + 1 < len(groups) else len(best) + 99
            start = max(0.0, g[0][0] * _STEP - 0.05, (left + g[0][0]) / 2 * _STEP)
            end = min(len(pcm) / SR, g[-1][1] * _STEP + 0.1, (g[-1][1] + right) / 2 * _STEP)
            out.append({"w": "".join(c for _, _, c, _ in g), "start": start, "end": end, "p": round(float(np.mean([p for *_, p in g])), 3)})
        return out


def _script(text: str) -> str:
    """The language, where the alphabet gives it away."""
    for lang in ("hi", "ar"):
        if 2 * sum(map(ALPHABETS[lang], text)) > len(text):
            return lang
    return "und"


def omni() -> OmniAsr | None:
    return OmniAsr() if usable(_MULTI) else None
