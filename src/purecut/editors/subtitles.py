"""Subtitle editing: mask profanity and keep cues in sync with the edited timeline."""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pysubs2

from ..core.errors import PureCutError
from ..core.lexicon import Hit, Lexicon, is_arabic
from ..core.media import MediaInfo, SubtitleStream
from ..core.proc import ffmpeg_base, run
from ..core.resolve import CueRule
from ..core.timeline import Timeline, overlap

_HIDDEN = re.compile(r"\{[^}]*\}|<[^>]*>")
_BREAK = re.compile(r"\\[Nnh]")  # line breaks and the hard space
_DRAWING = re.compile(r"\\p(\d+)")
MIN_CUE = 0.25


@dataclass
class SubtitleFile:
    subs: pysubs2.SSAFile
    source: str  # "stream:0" or "file:movie.en.srt"
    language: str = "und"
    encoding: str = "utf-8"
    path: Path | None = None


@dataclass
class SubtitleResult:
    source: str
    cues: int = 0
    masked: int = 0
    removed: int = 0
    hits: list[Hit] = field(default_factory=list)


def read_text(path: Path) -> tuple[str, str]:
    """Decode a subtitle file. Legacy Arabic files are usually Windows-1256."""
    raw = path.read_bytes()
    for bom, enc in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if raw.startswith(bom):
            return raw.decode(enc, "replace"), enc
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    arabic = raw.decode("cp1256", "replace")
    letters = [c for c in arabic if c.isalpha()]
    if letters and sum(is_arabic(c) for c in letters) > 0.4 * len(letters):
        return arabic, "cp1256"
    return raw.decode("cp1252", "replace"), "cp1252"


def load_file(path: str | Path, language: str | None = None) -> SubtitleFile:
    path = Path(path)
    text, enc = read_text(path)
    try:
        subs = pysubs2.SSAFile.from_string(text)
    except Exception as e:  # pysubs2 raises several unrelated types on malformed input
        raise PureCutError(f"Cannot read subtitle file {path.name}: {e}") from e
    if language is None:
        tail = path.stem.lower().split(".")[1:]
        language = next((t for t in reversed(tail) if 2 <= len(t) <= 3 and t.isalpha()), "und")
    return SubtitleFile(subs, f"file:{path.name}", language, enc, path)


def extract(info: MediaInfo, stream: SubtitleStream, out_dir: Path) -> SubtitleFile:
    ext = ".ass" if stream.codec in ("ass", "ssa") else ".srt"
    target = out_dir / f"subtitle-{stream.ordinal}{ext}"
    if not target.is_file():
        tmp = target.with_name(f"{uuid.uuid4().hex[:8]}-{target.name}")
        # Subtitle packets are shifted to the shared clock by ffmpeg itself (container start = 0).
        run(ffmpeg_base() + ["-i", info.path, "-map", f"0:{stream.index}", str(tmp)])
        tmp.replace(target)
    f = load_file(target, stream.language)
    f.source = f"stream:{stream.ordinal}"
    return f


def visible(raw: str) -> tuple[str, list[int]]:
    """Text as the viewer reads it, with the raw index of every character. Vector drawings are left out."""
    out, idx, i = [], [], 0
    drawing = False
    while i < len(raw):
        m = _HIDDEN.match(raw, i)
        if m:
            scale = _DRAWING.findall(m.group())
            drawing = scale[-1] != "0" if scale else drawing
            i = m.end()
            continue
        if drawing:
            i += 1
            continue
        b = _BREAK.match(raw, i)
        if b:
            out.append(" ")  # a phrase may continue on the next line
            idx.append(i)
            i = b.end()
            continue
        out.append(raw[i])
        idx.append(i)
        i += 1
    return "".join(out), idx


def mask_text(raw: str, lexicon: Lexicon, replacement: str = "***", *, whole: bool = False, keep_unsure: bool = False) -> tuple[str, list[Hit]]:
    """Mask offensive words, keeping formatting tags and line breaks.

    whole: somebody found this cue offensive, so all of it goes when no known word is in it.
    keep_unsure: somebody checked the ambiguous words in this cue and they stay.
    """
    text, idx = visible(raw)
    hits = [h for h in lexicon.scan(text) if not (keep_unsure and h.certainty == "unsure")]
    if whole and not hits and text.strip():
        hits = [Hit(0, len(text), text, "review", "", "reviewed", "strong", 1.0)]
    out, pos = [], 0
    for h in hits:
        a, b = idx[h.start], idx[h.end - 1] + 1
        if a < pos:
            continue
        inner = raw[a:b]
        kept = "".join(m.group() for m in re.finditer(r"\{[^}]*\}|<[^>]*>|\\[Nn]", inner))
        out += [raw[pos:a], replacement, kept]
        pos = b
    out.append(raw[pos:])
    return "".join(out), hits


def scan(sub: SubtitleFile, lexicon: Lexicon) -> list[tuple[int, pysubs2.SSAEvent, list[Hit]]]:
    out = []
    for k, ev in enumerate(sub.subs):
        if ev.is_comment:
            continue
        hits = lexicon.scan(visible(ev.text)[0])
        if hits:
            out.append((k, ev, hits))
    return out


def cue_rules(rules: Iterable[CueRule], source: str, start: float, end: float) -> tuple[bool, bool]:
    """(hide the whole cue if need be, ambiguous words were allowed) for one cue in source time."""
    mine = [r for r in rules if r.source in (None, source) and overlap((r.start, r.end), (start, end)) >= 0.5 * min(end - start, r.end - r.start) > 0]
    return any(not r.keep for r in mine), any(r.keep for r in mine)


def edit(
    sub: SubtitleFile, timeline: Timeline, lexicon: Lexicon, replacement: str = "***", rules: Iterable[CueRule] = ()
) -> tuple[pysubs2.SSAFile, SubtitleResult]:
    rules = tuple(rules)
    result = SubtitleResult(sub.source)
    out = pysubs2.SSAFile()
    out.styles, out.info = sub.subs.styles.copy(), dict(sub.subs.info)
    out.fonts_opaque = getattr(sub.subs, "fonts_opaque", {})
    for ev in sub.subs:
        if ev.is_comment:
            continue
        result.cues += 1
        parts = [(a, b) for a, b in timeline.map_interval(ev.start / 1000, ev.end / 1000)]
        longest = max((b - a for a, b in parts), default=0.0)
        parts = [(a, b) for a, b in parts if b - a >= min(MIN_CUE, longest)]
        if not parts:
            result.removed += 1
            continue
        whole, keep_unsure = cue_rules(rules, sub.source, ev.start / 1000, ev.end / 1000)
        text, hits = mask_text(ev.text, lexicon, replacement, whole=whole, keep_unsure=keep_unsure)
        if hits:
            result.masked += 1
            result.hits += hits
        for a, b in parts:
            copy = ev.copy()
            copy.text, copy.start, copy.end = text, round(a * 1000), round(b * 1000)
            if ev.name and lexicon.scan(ev.name):  # speaker field
                copy.name = ""
            out.append(copy)
    out.sort()
    return out, result


def save(subs: pysubs2.SSAFile, path: Path) -> None:
    fmt = {".srt": "srt", ".ass": "ass", ".ssa": "ssa", ".vtt": "vtt"}[path.suffix.lower()]
    path.write_text(subs.to_string(fmt), encoding="utf-8")


CARD_FADE = 500  # milliseconds
CARD_LOOK = 2  # raise when cards look different, so that stored ones are made again


def card_ass(text: str, width: int, height: int, seconds: float, language: str = "en") -> str:
    """A quiet full-screen text card: a short line, the text in a serif face, soft fades. libass shapes Arabic and wraps the lines."""
    size = max(18, round(height * 0.048))
    margin = round(width * 0.16)  # about 50 letters per line, the width people read without moving the head
    clean = text.replace("{", "(").replace("}", ")").replace("\\", "/").replace("\n", "\\N")
    font = "Segoe UI" if is_arabic(text) else "Georgia"
    fade = min(CARD_FADE, round(seconds * 150))
    stamp = f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d}:{seconds % 60:05.2f}"
    rows = max(1, math.ceil(len(clean) * size * 0.46 / (width - 2 * margin)))
    top = round(height / 2 - rows * size * 0.62 - size * 1.5)  # the line sits above the text, wherever its first row is
    half, thick = round(width * 0.02), max(1, round(height / 540))
    return (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\n"
        f"PlayResX: {width}\nPlayResY: {height}\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, "
        "StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Card,{font},{size},&H00E4E4E4,&H00E4E4E4,&H00000000,&H00000000,0,0,0,0,100,100,{size * 0.01:.2f},0,1,0,0,5,{margin},{margin},{margin},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 0,0:00:00.00,{stamp},Card,,0,0,0,,{{\\fad({fade},{fade})}}{clean}\n"
        f"Dialogue: 0,0:00:00.00,{stamp},Card,,0,0,0,,{{\\an7\\pos({width // 2},{top})\\fad({fade},{fade})\\1c&H8A8A8A&\\p1}}"
        f"m {-half} 0 l {half} 0 {half} {thick} {-half} {thick}{{\\p0}}\n"
    )