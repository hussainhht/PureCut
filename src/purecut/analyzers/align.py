"""Local CTC forced alignment of known words in short 16 kHz speech windows."""

from __future__ import annotations

import json
import unicodedata

import numpy as np

from ..core.models import model_dir, usable
from .onnx import threads

_EN = "align-wav2vec2"
_MULTI = "align-omniasr"
_ARABIC = {"ar", "arb", "arz", "apc", "afb", "acm", "ary", "ars", "acw", "aeb", "apd", "ayl"}
_VARIANTS = ("اأإآٱ", "يىی", "هة", "كک")
_FOLD = str.maketrans({letter: group[0] for group in _VARIANTS for letter in group})
_ANY = -1
_STEP = 0.020


def _models(language: str) -> tuple[str, ...]:
    lang = language.lower().replace("_", "-").split("-")[0]
    if lang in ("en", "eng"):
        return _MULTI, _EN
    return (_MULTI,) if lang in _ARABIC or lang in ("hi", "hin") else ()


def _normalize(word: str) -> str:
    """Keep English, Arabic and Hindi letters, fold spelling variants, and drop vowel marks."""
    word = unicodedata.normalize("NFKC", word).casefold().translate(_FOLD).replace("’", "'")
    if any("\u0900" <= c <= "\u097f" for c in word):  # Hindi: the model writes vowel signs as letters of their own
        return "".join(c for c in word if "\u0900" <= c <= "\u0963" or "\u0970" < c <= "\u097f")
    chars = []
    for c in word:
        if c == "ـ" or unicodedata.category(c).startswith("M"):
            continue
        if c.isalpha():
            if not ("a" <= c <= "z" or "ء" <= c <= "ي"):
                return ""
            chars.append(c)
        elif c == "'":
            chars.append(c)
    return "".join(chars).strip("'")


def _viterbi(logp: np.ndarray, tokens: list[int]) -> list[tuple[int, int, float]] | None:
    """Find half-open frame spans and peak probabilities along the best CTC path (blank 0)."""
    frames = len(logp)
    if not tokens or frames < len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:])):
        return None

    # State sequence blank, label, blank, ... . A skip over a blank is legal only
    # between distinct labels. Keep two score rows and a byte per backpointer.
    labels = np.zeros(2 * len(tokens) + 1, dtype=np.intp)
    labels[1::2] = tokens
    skip = np.zeros(len(labels), dtype=bool)
    skip[3::2] = labels[3::2] != labels[1:-2:2]
    emission = logp[:, labels]
    if _ANY in tokens:
        # An unknown word can absorb several letters and intervening blanks.
        # Charge for each frame so it cannot profit from swallowing its neighbours.
        emission[:, labels == _ANY] = logp.max(axis=1, keepdims=True) - 0.25
    prev = np.full(len(labels), -np.inf)
    prev[0] = 0
    back = np.empty((frames, len(labels)), dtype=np.uint8)
    choices = np.full((3, len(labels)), -np.inf)
    for t, row in enumerate(emission):
        choices[0] = prev
        choices[1, 1:] = prev[:-1]
        choices[2, 2:] = prev[:-2]
        choices[2, ~skip] = -np.inf
        back[t] = choices.argmax(axis=0)
        prev = choices.max(axis=0) + row

    state = len(labels) - 2 + int(prev[-1] > prev[-2])
    if not np.isfinite(prev[state]):
        return None
    spans = []
    end = frames
    for t in range(frames - 1, -1, -1):
        jump = int(back[t, state])
        if t == 0 or jump:
            if state % 2:
                score = 0.0 if labels[state] == _ANY else float(np.exp(emission[t:end, state].max()))
                spans.append((t, end, score))
            state -= jump
            end = t
    return spans[::-1]


def _edges(spans: list[tuple[int, int, float]], duration: float) -> list[tuple[float, float, float]]:
    """Split short gaps between adjacent letters, leaving long pauses unassigned."""
    result = []
    for i, (a, b, score) in enumerate(spans):
        start, end = a * _STEP, b * _STEP
        left = spans[i - 1][1] * _STEP if i else -1
        right = spans[i + 1][0] * _STEP if i + 1 < len(spans) else duration + 1
        # First letters lag SAPI starts by ~43 ms. Split at the midpoint of the
        # two spike times (half a frame before the midpoint of half-open spans).
        onset = max(0.0, start - 0.050, (left + start - _STEP) / 2)
        offset = min(duration, end + 0.100, (end + right - _STEP) / 2)
        result.append((onset, offset, score))
    return result


class Aligner:
    """One CPU session, loaded on first use and released with its owner."""

    id: str

    def __init__(self, model_id: str):
        self.id = model_id
        self._session = None
        directory = model_dir(model_id)
        if model_id == _EN:
            vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
            self._vocab = {c.lower(): v for c, v in vocab.items()}
            self._vocab[" "] = vocab["|"]
        elif model_id == _MULTI:
            lines = (directory / "tokens.txt").read_text(encoding="utf-8").splitlines()
            self._vocab = {c: int(v) for c, v in (line.rsplit(" ", 1) for line in lines)}
        else:
            raise ValueError(f"Unknown alignment model {model_id!r}")

    def emissions(self, pcm: np.ndarray, merge: bool = True) -> np.ndarray:
        """Both exports take standardized waveforms and emit one row every 320 samples. `merge` adds up spelling variants."""
        if self._session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = min(5, threads())
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._session = ort.InferenceSession(str(model_dir(self.id) / "model.onnx"), options, providers=["CPUExecutionProvider"])
        x = (pcm - pcm.mean()) / np.sqrt(pcm.var() + 1e-7)
        logits = self._session.run(None, {self._session.get_inputs()[0].name: x[None].astype(np.float32)})[0][0]
        logits -= logits.max(axis=1, keepdims=True)
        logits -= np.log(np.exp(logits).sum(axis=1, keepdims=True))
        if merge and self.id == _MULTI:
            for group in _VARIANTS:
                ids = [self._vocab[c] for c in group if c in self._vocab]
                logits[:, ids[0]] = np.minimum(0, np.logaddexp.reduce(logits[:, ids], axis=1))
        return logits

    def _encode(self, words: list[str]) -> tuple[list[int], list[tuple[int, int]]]:
        """Include acoustic word separators in the target, excluding them from word scores."""
        tokens, ranges = [], []
        for word in words:
            letters = _normalize(word)
            if tokens:
                tokens.append(self._vocab[" "])
            start = len(tokens)
            if letters and all(c in self._vocab for c in letters):
                tokens.extend(self._vocab[c] for c in letters)
            else:
                tokens.append(_ANY)
            ranges.append((start, len(tokens)))
        return tokens, ranges

    def align(self, pcm: np.ndarray, words: list[str], language: str) -> list[tuple[float, float, float]] | None:
        """Return window-relative seconds and mean letter peak probability (zero for unknowns)."""
        if self.id not in _models(language):
            return None
        if not words or pcm.ndim != 1 or len(pcm) < 400 or not np.isfinite(pcm).all() or pcm.std() < 1e-6:
            return None
        tokens, ranges = self._encode(words)
        known = len(words) - tokens.count(_ANY)
        if not known or len(tokens) > (len(pcm) - 400) // 320 + 1:
            return None
        path = _viterbi(self.emissions(pcm), tokens)
        if path is None:
            return None
        spans = []
        for a, b in ranges:
            # A missing letter can be forced onto a noise spike seconds away.
            # Never stretch a mute across a long pause inside a word.
            if any(path[i][0] - path[i - 1][1] > 30 for i in range(a + 1, b)):
                return None
            score = sum(p for _, _, p in path[a:b]) / (b - a)
            spans.append((path[a][0], path[b - 1][1], score))
        if sum(p for _, _, p in spans) < 0.25 * known:
            return None
        return _edges(spans, len(pcm) / 16000)


def default_aligner(language: str) -> Aligner | None:
    """Choose an installed local model without starting inference or downloading files."""
    return next((Aligner(m) for m in _models(language) if usable(m)), None)
