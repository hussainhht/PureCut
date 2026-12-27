"""Profanity in speech and subtitles, cross-checked against each other.

A subtitle that contains a word the recogniser did not hear is strong evidence that it was
said. The idea of listening again at that moment, louder and with a stronger model, follows
Bleeparr CLI (MIT, David Peele); the alignment steps and the code are PureCut's own.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Callable, Protocol

import numpy as np

from ..core.lexicon import Hit, Lexicon, is_arabic, normalise
from ..core.timeline import overlap
from .speech import SR, Transcriber, refine, to_float



class WordAligner(Protocol):
    def align(self, pcm: np.ndarray, words: list[str], language: str) -> list[tuple[float, float, float]] | None:
        """(start, end, confidence) of each known word in a short clip, or None when they do not fit the sound."""
        ...


Aligners = Callable[[str], "WordAligner | None"]  # by language
SURE = 0.3  # alignment confidence below this is no better than the recogniser's own times

# ISO 639-2 tags as found in files, to the codes recognisers use
ISO = {"eng": "en", "ara": "ar", "arb": "ar", "fre": "fr", "fra": "fr", "ger": "de", "deu": "de", "spa": "es", "ita": "it", "tur": "tr",
       "rus": "ru", "por": "pt", "jpn": "ja", "kor": "ko", "chi": "zh", "zho": "zh", "hin": "hi", "per": "fa", "fas": "fa", "urd": "ur"}  # fmt: skip

WORD_LISTS = {"en", "ar", "hi"}  # spoken languages with a built-in list


def lang2(code: str | None) -> str:
    code = (code or "und").lower().split("-")[0]
    return ISO.get(code, code)


def text_language(tag: str, text: str) -> str:
    """Tag if there is one, otherwise a guess from the script."""
    tag = lang2(tag)
    letters = [c for c in text[:4000] if c.isalpha()]
    arabic = bool(letters) and sum(map(is_arabic, letters)) > 0.5 * len(letters)
    if arabic:
        return tag if tag in ("ar", "fa", "ur") else "ar"
    return tag


def _evidence(hit: Hit, timing: str, **extra) -> dict:
    return {"masked": hit.masked, "category": hit.category, "certainty": hit.certainty, "language": hit.lang, "entry": hit.entry,
            "timing": timing, **{k: v for k, v in extra.items() if v is not None}}  # fmt: skip


def spoken(transcript: dict, lexicon: Lexicon, pcm: np.ndarray | None, aligners: Aligners | None = None) -> list[dict]:
    """Signals for every profane word or phrase in a transcript."""
    words = [{**w, "language": c.get("language", transcript["language"])} for c in transcript["cues"] for w in c["words"]]
    out = []
    for i, j, hit in lexicon.scan_words([w["w"] for w in words]):
        out.append(_word_signal(words, i, j, hit, transcript["track"], pcm, transcript["provider"], aligners=aligners))
    return out


def _edges(words: list[dict], i: int, j: int, pcm, aligners: Aligners | None) -> tuple[float, float, float | None, float | None] | None:
    """Start and end of words i..j, and where their neighbours end and start, from forced alignment."""
    model = aligners(lang2(words[i].get("language"))) if aligners else None
    if model is None or pcm is None or not len(pcm):
        return None
    a, b = i, j
    while a and i - a < 5 and words[i]["start"] - words[a - 1]["start"] < 2.5:
        a -= 1
    while b + 1 < len(words) and b - j < 5 and words[b + 1]["end"] - words[j]["end"] < 2.5:
        b += 1
    t0 = max(0.0, words[a]["start"] - 0.35, words[a - 1]["end"] if a else 0.0)
    t1 = min(words[b]["end"] + 0.35, words[b + 1]["start"] if b + 1 < len(words) else 1e9)
    got = model.align(to_float(pcm[round(t0 * SR) : round(t1 * SR)]), [w["w"] for w in words[a : b + 1]], lang2(words[i].get("language")))
    if got is None:
        return None
    mine = got[i - a : j - a + 1]
    start, end = mine[0][0] + t0, mine[-1][1] + t0
    if min(c for _, _, c in mine) < SURE or abs(start - words[i]["start"]) > 0.6 or not 0.05 <= end - start <= 1.6 * (j - i + 1):
        return None
    before = got[i - a - 1][1] + t0 if i > a else words[i - 1]["end"] if i else None
    after = got[j - a + 1][0] + t0 if j < b else words[j + 1]["start"] if j + 1 < len(words) else None
    return start, end, before, after


def _word_signal(
    words: list[dict], i: int, j: int, hit: Hit, track: int, pcm, provider: str, timing: str = "word", aligners: Aligners | None = None
) -> dict:
    exact = _edges(words, i, j, pcm, aligners)
    if exact:
        start, end, prev_end, next_start = exact
    else:
        start, end = words[i]["start"], max(words[j]["end"], words[i]["start"] + 0.05)
        prev_end = words[i - 1]["end"] if i else None
        next_start = words[j + 1]["start"] if j + 1 < len(words) else None
        if pcm is not None and len(pcm):
            start, end = refine(pcm, start, end, prev_end, next_start)
    p = min(w["p"] for w in words[i : j + 1])
    return {
        "id": f"p-{track}-{start:.2f}",
        "label": "profanity",
        "start": round(start, 3),
        "end": round(end, 3),
        "score": round(hit.score * (0.72 + 0.28 * min(1.0, p / 0.6)), 3),
        "modality": "speech",
        "provider": provider,
        "audio_track": track,
        "evidence": _evidence(hit, timing, prev_end=prev_end and round(prev_end, 3), next_start=next_start and round(next_start, 3),
                              p=round(p, 3), edges="forced" if exact else None),
    }  # fmt: skip


def written(sub: dict, lexicon: Lexicon) -> list[dict]:
    """Signals for profanity in one subtitle track: {"source", "language", "cues": [{"id", "start", "end", "text"}]}"""
    out = []
    for c in sub["cues"]:
        for n, hit in enumerate(lexicon.scan(c["text"])):
            out.append({
                "id": f"s-{sub['source']}-{c['id']}-{n}", "label": "profanity", "start": c["start"], "end": c["end"], "score": hit.score,
                "modality": "subtitle", "provider": "lexicon", "subtitle": {"source": sub["source"], "cue": c["id"]},
                "evidence": {**_evidence(hit, "cue"), "span": [hit.start, hit.end]},
            })  # fmt: skip
    return out


def cross_check(
    sub: dict, sub_signals: list[dict], transcript: dict, heard: list[dict], lexicon: Lexicon, pcm: np.ndarray, asr: Transcriber | None,
    stronger: Transcriber | None = None, aligners: Aligners | None = None,
) -> tuple[list[dict], list[dict]]:
    """(extra signals, notes): profanity the subtitles promise but the recogniser missed."""
    extra: list[dict] = []
    notes: list[dict] = []
    cues = {c["id"]: c for c in sub["cues"]}
    taken: set[str] = set()
    todo = []
    for s in sub_signals:  # the same word, heard around the time of the cue
        cue, ev = cues[s["subtitle"]["cue"]], s["evidence"]
        around = (cue["start"] - 1.0, cue["end"] + 1.0)
        match = next((h for h in heard if h["id"] not in taken and h["evidence"].get("entry") == ev["entry"] and overlap((h["start"], h["end"]), around) > 0), None)
        if match:
            taken.add(match["id"])
        else:
            todo.append((cue, ev))
    for cue, ev in todo:
        # Another word, but at the place in the sentence where this one belongs: the subtitle is worded differently.
        spot = _place(cue, ev, transcript)
        where = (max(spot["start"] - 0.4, cue["start"] - 0.4), min(spot["end"] + 0.4, cue["end"] + 0.4))
        match = next((h for h in heard if h["id"] not in taken and overlap((h["start"], h["end"]), where) > 0), None)
        if match:
            taken.add(match["id"])
            continue
        if text_language(sub["language"], cue["text"]) != lang2(transcript["language"]):
            notes.append({"kind": "subtitle_only", "start": cue["start"], "end": cue["end"],
                          "text": f"Subtitles in another language contain {ev['masked']}; none was heard. The subtitle is masked, the sound is unchanged"})  # fmt: skip
            continue
        found = (
            _listen_again(cue, ev, transcript["track"], lexicon, pcm, asr, stronger, aligners)
            or _fit(cue, ev, transcript, pcm, aligners)
            or spot
        )
        found["id"] = f"{found['id']}-x{len(extra)}"
        extra.append(found)
    return extra, notes


def _listen_again(cue: dict, ev: dict, track: int, lexicon: Lexicon, pcm, asr, stronger, aligners=None) -> dict | None:
    a, b = max(0.0, cue["start"] - 0.8), cue["end"] + 0.8
    clip = to_float(pcm[round(a * SR) : round(b * SR)], boost=True)
    if len(clip) < SR // 4:
        return None
    said = cue["text"][slice(*ev["span"])]
    for model in (asr, stronger):
        if model is None:
            continue
        got = model.transcribe(clip, None, said)
        words = [{**w, "start": w["start"] + a, "end": w["end"] + a, "language": got["language"]} for s in got["segments"] for w in s["words"]]
        for i, j, hit in lexicon.scan_words([w["w"] for w in words]):
            if hit.entry == ev["entry"] or hit.certainty == "strong":
                return _word_signal(words, i, j, hit, track, pcm, model.id, "second_pass", aligners)
    return None


def _fit(cue: dict, ev: dict, transcript: dict, pcm, aligners: Aligners | None) -> dict | None:
    """Fit the subtitle text to the sound itself. It works when the recogniser left the word out."""
    lang = lang2(transcript["language"])
    model = aligners(lang) if aligners else None
    if model is None:
        return None
    text, (x, y) = cue["text"], ev["span"]
    before, inside, after = text[:x].split(), text[x:y].split(), text[y:].split()
    t0 = max(0.0, cue["start"] - 0.6)
    got = model.align(to_float(pcm[round(t0 * SR) : round((cue["end"] + 0.6) * SR)], boost=True), [*before, *inside, *after], lang)
    if got is None or not inside:
        return None
    i, j = len(before), len(before) + len(inside) - 1
    sure = min(c for _, _, c in got[i : j + 1])
    start, end = got[i][0] + t0, got[j][1] + t0
    if sure < 0.4 or end - start < 0.05:
        return None
    return {
        "id": f"p-fitted-{start:.2f}", "label": "profanity", "start": round(start, 3), "end": round(end, 3), "score": round(min(0.9, 0.5 + 0.5 * sure), 3),
        "modality": "speech", "provider": "subtitle-alignment", "audio_track": transcript["track"],
        "evidence": {**{k: v for k, v in ev.items() if k != "span"}, "timing": "aligned", "edges": "forced", "p": round(sure, 3),
                     **({"prev_end": round(got[i - 1][1] + t0, 3)} if i else {}),
                     **({"next_start": round(got[j + 1][0] + t0, 3)} if j + 1 < len(got) else {})},
    }  # fmt: skip


def _place(cue: dict, ev: dict, transcript: dict) -> dict:
    """Place the word by lining the subtitle text up with what was heard around it."""
    text, (x, y) = cue["text"], ev["span"]
    before, inside = text[:x].split(), text[x:y].split() or ["?"]
    tokens = [*before, *inside, *text[y:].split()]
    i, j = len(before), len(before) + len(inside)
    words = [w for c in transcript["cues"] for w in c["words"] if cue["start"] - 1.0 < w["end"] and w["start"] < cue["end"] + 1.0]
    base = {
        "label": "profanity", "modality": "speech", "provider": "subtitle-alignment", "audio_track": transcript["track"],
    }  # fmt: skip
    heard = [normalise(w["w"].strip(".,!?…\"'-")) for w in words]
    wanted = [normalise(t.strip(".,!?…\"'-")) for t in tokens]
    left = right = None
    for block in SequenceMatcher(None, wanted, heard, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            if block.a + k < i:
                left = words[block.b + k]["end"], i - (block.a + k) - 1
            elif block.a + k >= j and right is None:
                right = words[block.b + k]["start"], block.a + k - j
    if left and right and left[1] == 0 and right[1] == 0 and 0.1 < right[0] - left[0] < 2.0 + 0.6 * len(inside):
        # Both neighbours were recognised: whatever was said between them is the word.
        start, end = left[0], right[0]
        return {**base, "id": f"p-aligned-{start:.2f}", "start": round(start, 3), "end": round(end, 3), "score": 0.8,
                "evidence": {**{k: v for k, v in ev.items() if k != "span"}, "timing": "aligned", "prev_end": start, "next_start": end}}  # fmt: skip
    # Otherwise go by the position in the text, with a generous margin.
    lo = left[0] if left else cue["start"]
    hi = right[0] if right else cue["end"]
    if hi - lo < 0.3:
        lo, hi = cue["start"], cue["end"]
    total = max(1, len(text))
    mid = cue["start"] + (cue["end"] - cue["start"]) * (x + y) / 2 / total
    half = max(0.35, 0.5 * (cue["end"] - cue["start"]) * (y - x) / total + 0.25)
    start, end = max(lo, mid - half), min(hi, mid + half)
    if end - start < 0.2:
        start, end = lo, hi
    return {**base, "id": f"p-estimated-{start:.2f}", "start": round(start, 3), "end": round(end, 3), "score": 0.55,
            "evidence": {**{k: v for k, v in ev.items() if k != "span"}, "timing": "estimated"}}  # fmt: skip
