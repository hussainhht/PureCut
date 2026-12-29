"""List passages of one audio track for a person to listen to. Edits nothing.

python tools/audio_events.py FILM --list-tracks
python tools/audio_events.py FILM --track 0 --subtitles film.en.srt --out candidates.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from purecut.analyzers import audio_events
from purecut.core.errors import PureCutError
from purecut.core.media import probe
from purecut.editors.subtitles import load_file


def dialogue(path: str) -> list[tuple[float, float]]:
    """Cue times, without cues that only describe a sound, like [sighs] or (music)."""
    out = []
    for e in load_file(path).subs:
        text = e.plaintext.strip()
        described = text[:1] + text[-1:] in ("[]", "()") or "♪" in text
        if text and not e.is_comment and not described:
            out.append((e.start / 1000, e.end / 1000))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--list-tracks", action="store_true")
    p.add_argument("--track", type=int, help="audio track number, as in 0:a:N; required, never guessed")
    p.add_argument("--subtitles", help="dialogue of the same track and the same cut of the film")
    p.add_argument("--context", help='JSON list of {"start", "end", "note"} observations to show beside candidates')
    p.add_argument("--out", help="new file for the result; default: print it")
    a = p.parse_args(argv)
    try:
        info = probe(a.video)
        if a.list_tracks:
            for s in info.audio:
                print(f"{s.ordinal}: {s.language} {s.codec} {s.channels}ch {s.title}".rstrip())
            return 0
        if a.track is None:
            p.error("--track is required (see --list-tracks)")
        if a.out and Path(a.out).exists():
            raise PureCutError(f"Not overwriting an existing file: {a.out}")
        context = json.loads(Path(a.context).read_text(encoding="utf-8-sig")) if a.context else None
        result = audio_events.review(info, a.track, dialogue(a.subtitles) if a.subtitles else None, context)
        text = json.dumps(result, indent=2, ensure_ascii=False)
        if a.out:
            with open(a.out, "x", encoding="utf-8") as f:
                f.write(text + "\n")
            print(f"{len(result['candidates'])} candidate(s) for review written to {a.out}")
        else:
            print(text)
        return 0
    except PureCutError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
