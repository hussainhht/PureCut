"""Kodi EDL input and portable MPlayer/Kodi output."""

import math
import re
import warnings

from purecut.core.edl import new_edl, require_valid
from purecut.core.errors import UsageError
from purecut.core.media import MediaInfo
from purecut.core.policy import Policy
from purecut.core.timeline import merge, subtract

from ._common import edits


def export_kodi(edl: dict, *, blur: str = "cut") -> tuple[str, list[str]]:
    """Emit non-overlapping cuts and mutes, rounding outward to milliseconds."""
    if blur not in ("cut", "skip"):
        raise UsageError("blur must be 'cut' or 'skip'")
    cuts, mutes, notes = [], [], []
    for d, kind, start, end in edits(edl, notes):
        if kind.startswith("blur"):
            if blur == "skip":
                notes.append(f"{d['id']}: blur skipped. Video remains visible.")
                continue
            notes.append(f"{d['id']}: blur replaced by a cut to hide the video.")
        spans = mutes if kind == "mute_audio" else cuts
        spans.append((math.floor(round(start * 1000, 9)), math.ceil(round(end * 1000, 9))))
    rows = [(a, b, 0) for a, b in merge(cuts)]
    rows.extend((a, b, 1) for a, b in subtract(mutes, cuts))
    return "".join(f"{a / 1000:.3f} {b / 1000:.3f} {code}\n" for a, b, code in sorted(rows)), notes


def _seconds(token: str, fps: float | None) -> float:
    if re.fullmatch(r"#[0-9]+", token):
        if not fps or not math.isfinite(fps) or fps <= 0:
            raise ValueError("frame numbers require a positive fps")
        return float(token[1:]) / fps
    if re.fullmatch(r"\d+:[0-5]\d:[0-5]\d(?:\.\d+)?", token):
        hours, minutes, seconds = token.split(":")
        return float(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if re.fullmatch(r"\d+(?:\.\d*)?|\.\d+", token):
        return float(token)
    raise ValueError(f"invalid timestamp {token!r}")


def import_kodi(text: str, *, fps: float | None = None) -> list[dict]:
    """Return source-second cut/mute ranges. Frame timestamps need the source fps."""
    ranges = []
    for number, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        fields = re.split(r"(?<!\S)(?:#(?!\d)|//|;)", line, maxsplit=1)[0].split()
        if not fields:
            continue
        if len(fields) == 2 and fields[1] == "2":
            fields.insert(0, fields[0])
        if len(fields) != 3 or fields[2] not in ("0", "1", "2", "3"):
            raise UsageError(f"Kodi line {number}: expected START END ACTION (0, 1, 2 or 3)")
        try:
            start, end = (_seconds(t, fps) for t in fields[:2])
        except ValueError as exc:
            raise UsageError(f"Kodi line {number}: {exc}") from None
        code = fields[2]
        if not math.isfinite(start) or not math.isfinite(end) or (code != "2" and end <= start):
            raise UsageError(f"Kodi line {number}: expected finite timestamps with END after START")
        if code in ("2", "3"):
            name = "scene marker" if code == "2" else "commercial break"
            warnings.warn(f"Kodi line {number}: ignored {name}", stacklevel=2)
            continue
        ranges.append({"start": start, "end": end, "action": "cut" if code == "0" else "mute"})
    return ranges


def ranges_to_edl(ranges: list[dict], info: MediaInfo, policy: Policy) -> dict:
    """Treat imported cut/mute instructions as approved user edits."""
    edl = new_edl(info, policy)
    for index, span in enumerate(ranges, 1):
        if span.get("action") not in ("cut", "mute"):
            raise UsageError(f"Range {index}: expected cut or mute")
        action = {"type": "remove_segment"} if span["action"] == "cut" else {"type": "mute_audio", "mode": "mute"}
        edl["decisions"].append({
            "id": f"imported-{index}", "start": span["start"], "end": span["end"],
            "category": "imported", "status": "approved", "requires_review": False,
            "actions": [action], "confidence": 1.0, "reason": f"User-provided {span['action']}",
        })
    require_valid(edl, info, policy)
    return edl
