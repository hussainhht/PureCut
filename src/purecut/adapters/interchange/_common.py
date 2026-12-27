"""Shared projection of active edits onto source time."""

from collections.abc import Iterator

from purecut.core.edl import ACTIVE


def edits(edl: dict, notes: list[str]) -> Iterator[tuple[dict, str, float, float]]:
    """Yield each affected span and flag unsupported details once per action."""
    for d in edl["decisions"]:
        if d["status"] not in ACTIVE:
            continue
        for action in d["actions"]:
            kind = action["type"]
            if action.get("card") or d.get("story", {}).get("card"):
                notes.append(f"{d['id']}: story card omitted.")
            if kind == "mask_subtitle":
                notes.append(f"{d['id']}: subtitle mask omitted. Subtitles may expose filtered text.")
                continue
            if action.get("mode") == "beep":
                notes.append(f"{d['id']}: beep replaced by an audio mute request.")
            if action.get("audio_tracks", "all") != "all" or action.get("channels", "all") != "all":
                notes.append(f"{d['id']}: track and channel selection lost.")
            for start, end in action.get("ranges", [(d["start"], d["end"])]):
                yield d, kind, start, end
