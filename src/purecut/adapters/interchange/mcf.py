"""MovieContentFilter 1.1.0 annotations on the source release's timeline."""

import math
import re

from purecut.core.errors import UsageError

from ._common import edits

_HEADER = "WEBVTT MovieContentFilter 1.1.0"
_SCORE = {"low": 0.5, "medium": 0.75, "high": 1.0}
_CATEGORIES = {
    "profanity": "vulgarity profanity language blasphemy nameCalling swearing sexualDialogue",
    "nudity": "nudity bareButtocks exposedGenitalia fullNudity toplessness",
    "explicit_sex": "sex analSex coitus masturbation oralSex premaritalSex rape",
    "kissing": "kissing",
    "intimacy": "adultery objectification promiscuity prostitution intimacy",
    "combat": "choking kicking punching slapping warfare weapons combat",
    "gore": "massacre torture gore",
    "blood_mild": "blood mildBlood",
    "minor_injury": "minorInjury",
}
_LABELS = {category.lower(): label for label, names in _CATEGORIES.items() for category in names.split()}
# Use only official categories on output. Intimacy and violence have no exact equivalents.
_EXPORT = {
    "profanity": "vulgarity", "explicit_sex": "sex", "kissing": "kissing", "nudity": "nudity",
    "intimate_scene": "sex", "intimate_audio": "sex", "intimacy": "sex",
    "gore": "violence", "combat": "violence", "blood_mild": "violence", "minor_injury": "violence",
}


def _timestamp(ms: int) -> str:
    hours, rest = divmod(ms, 3600000)
    minutes, rest = divmod(rest, 60000)
    return f"{hours:02}:{minutes:02}:{rest // 1000:02}.{rest % 1000:03}"


def _seconds(value: str) -> float:
    if not re.fullmatch(r"[0-9]{2,}:[0-5][0-9]:[0-5][0-9]\.[0-9]{3}", value):
        raise UsageError(f"Invalid MCF timestamp {value!r}, expected HH:MM:SS.mmm")
    hours, minutes, seconds = value.split(":")
    result = float(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if not math.isfinite(result):
        raise UsageError("MCF timestamp out of range")
    return round(result, 3)


def export_mcf(edl: dict) -> tuple[str, list[str]]:
    """Export content annotations. The receiving player's policy chooses edits."""
    duration = math.ceil(edl["source"]["duration"] * 1000)
    blocks = [_HEADER, f"NOTE\nSTART 00:00:00.000\nEND {_timestamp(duration)}"]
    notes = ["MCF records findings, not edits. START and END use file bounds. Check release landmarks before retiming."]
    cues: dict[tuple[int, int], set[str]] = {}
    for d, kind, start, end in edits(edl, notes):
        label = d["category"]
        category = _EXPORT.get(label)
        if not category:
            notes.append(f"{d['id']}: no MCF category for {label}, omitted.")
            continue
        if kind.startswith("blur"):
            notes.append(f"{d['id']}: blur and region details lost.")
        channel = "audio" if kind == "mute_audio" else "both" if kind == "remove_segment" else "video"
        severity = "high" if d["confidence"] >= 0.875 else "medium" if d["confidence"] >= 0.625 else "low"
        if category == "violence":
            severity = {"gore": "high", "combat": "medium"}.get(label, "low")
        if category == "sex" and label != "explicit_sex":
            severity = "low"
        elif label == "explicit_sex" and severity == "low":
            severity = "medium"
        span = math.floor(round(start * 1000, 9)), math.ceil(round(end * 1000, 9))
        cues.setdefault(span, set()).add(f"{category}={severity}={channel}")
    for (start, end), contents in sorted(cues.items()):
        blocks.append("\n".join([f"{_timestamp(start)} --> {_timestamp(end)}", *sorted(contents)]))
    return "\n\n".join(blocks) + "\n\n", notes


def _label(category: str, severity: str, channel: str) -> str | None:
    name = category.lower()
    label = _LABELS.get(name)
    if name in ("violence", "murder", "stabbing", "crueltytoanimals"):
        label = "gore" if severity == "high" else "combat"
    elif name == "sex" and severity == "low":
        label = "intimacy"
    if channel == "audio" and label != "profanity":
        return "intimate_audio" if label in ("explicit_sex", "kissing", "intimacy") else None
    return label


def _content(line: str, start: float, end: float, notes: list[str]) -> dict | None:
    payload, separator, comment = line.partition(" # ")
    parts = payload.split("=")
    if len(parts) == 2:
        parts.append("both")
    if len(parts) != 3 or not re.fullmatch("[a-zA-Z]+", parts[0]) or (separator and (not comment or "-->" in comment)):
        raise UsageError(f"Invalid MCF annotation {line!r}")
    category, severity, channel = parts
    if severity not in _SCORE or channel not in ("audio", "video", "both"):
        raise UsageError(f"Invalid MCF severity or channel in {line!r}")
    label = _label(category, severity, channel)
    if not label:
        notes.append(f"At {start:g}s: unmapped MCF category {category} ({channel}, {severity}), omitted.")
        return None
    if label == "intimate_audio":
        notes.append(f"At {start:g}s: audio only. Check policy R2 for additional video filtering.")
    signal = {
        "start": start, "end": end, "label": label, "score": _SCORE[severity],
        "provider": "mcf", "modality": "manual",
        "evidence": {"category": category, "channel": channel, "severity": severity},
    }
    if comment:
        signal["note"] = comment
    return signal


def import_mcf(text: str, *, target: tuple[float, float] | None = None) -> dict:
    """Keep original times or align START and END to target release landmarks in seconds."""
    blocks = re.split(r"\n(?:[ \t]*\n)+", text.replace("\r\n", "\n").replace("\r", "\n").strip())
    if blocks.pop(0) != _HEADER:
        raise UsageError(f"Expected {_HEADER}")
    notes: list[str] = []
    source = {"provider": "mcf", "notes": notes}
    if blocks and blocks[0].startswith("NOTE\n") and not blocks[0].startswith("NOTE\nSTART "):
        source["metadata"] = blocks.pop(0).splitlines()[1:]
    reference = re.fullmatch(r"NOTE\nSTART (\S+)\nEND (\S+)", blocks.pop(0) if blocks else "")
    if not reference:
        raise UsageError("Expected MCF NOTE with START and END")
    first, last = map(_seconds, reference.groups())
    if first >= last:
        raise UsageError("MCF END must follow START")
    source.update(start=first, end=last)
    a, b = target if target is not None else (first, last)
    if not 0 <= a < b < math.inf:
        raise UsageError("Expected increasing, nonnegative target landmarks")
    scale = (b - a) / (last - first)
    if target is not None:
        source.update(target_start=a, target_end=b)
    signals = []
    for block in blocks:
        timing, *lines = block.splitlines()
        bounds = timing.split(" --> ")
        if len(bounds) != 2 or not lines:
            raise UsageError(f"Expected MCF timing and annotation, got {timing!r}")
        start, end = (round(a + (_seconds(t) - first) * scale, 6) for t in bounds)
        if not math.isfinite(end) or end <= start or start < 0:
            raise UsageError(f"Invalid MCF cue interval after alignment: {timing}")
        for line in lines:
            signal = _content(line, start, end, notes)
            if signal:
                signals.append(signal)
    return {"version": "1.0", "source": source, "signals": signals}
