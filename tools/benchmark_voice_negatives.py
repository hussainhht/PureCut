"""Run the nonverbal review prototype on local FLEURS read speech (CC BY 4.0)."""

import json
from pathlib import Path

import numpy as np

from purecut.analyzers.audio_events import SR, find
from purecut.core.proc import ffmpeg_base, run
from purecut.core.workspace import read_json


def measure(folder):
    clips = events = flagged = 0
    seconds = listed = 0.0
    for row in read_json(folder / "rows.json"):
        raw = run(ffmpeg_base() + ["-i", str(folder / row["f"]), "-ac", "1", "-ar", str(SR),
                                   "-f", "s16le", "pipe:1"], binary=True).stdout
        pcm = np.frombuffer(raw, "<i2")
        candidates = find(pcm)["candidates"]
        clips += 1
        seconds += len(pcm) / SR
        events += len(candidates)
        flagged += bool(candidates)
        listed += sum(c["end"] - c["start"] for c in candidates)
    return dict(language=folder.name, clips=clips, seconds=round(seconds, 2), candidates=events,
                flagged_clips=flagged, listed_seconds=round(listed, 2))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / ".tools/testmedia/fleurs"
    for language in ("en_us", "ar_eg", "hi_in"):
        print(json.dumps(measure(root / language)), flush=True)
