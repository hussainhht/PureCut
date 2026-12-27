"""Output timeline: which source ranges (and story cards) make up the edited video.

Also the single source of truth for source-time <-> output-time mapping, used by audio,
subtitles, chapters and verification alike.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceItem:
    start: float  # source seconds, exactly on a frame
    end: float
    f0: int  # frames [f0, f1)
    f1: int

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class CardItem:
    duration: float
    text: str
    decision: str
    language: str = "en"
    audio: tuple[float, float] | None = None  # safe dialogue kept from the removed range
    at: float = 0.0  # source time it stands in for

    def as_dict(self) -> dict:
        return {"text": self.text, "duration": self.duration, "decision": self.decision, "language": self.language}


Item = SourceItem | CardItem


class Timeline:
    def __init__(self, items: list[Item], source_end: float | None = None, tail: float = 0.0):
        self.items = items
        self.source_end = source_end
        last = items[-1]
        # Sound and subtitles may run on after the last picture. They are kept when that picture is.
        self.tail = tail if isinstance(last, SourceItem) and source_end is not None and abs(last.end - source_end) < 1e-3 else 0.0
        self.starts: list[float] = []
        t = 0.0
        for item in items:
            self.starts.append(t)
            t += item.duration
        self.duration = t
        self._src = [(it.start, it.end + (self.tail if it is last else 0.0), out) for it, out in zip(items, self.starts) if isinstance(it, SourceItem)]
        self._src_starts = [s for s, _, _ in self._src]

    @property
    def is_identity(self) -> bool:
        """True when nothing is cut or inserted."""
        only = self.items[0]
        return (
            len(self.items) == 1
            and isinstance(only, SourceItem)
            and only.start < 1e-3
            and (self.source_end is None or abs(only.end - self.source_end) < 1e-3)
        )

    def to_output(self, t: float) -> float | None:
        """Output time of a source time, or None when it was removed."""
        k = bisect_right(self._src_starts, t) - 1
        if k < 0:
            return None
        s, e, out = self._src[k]
        return out + (t - s) if t < e else None

    def map_interval(self, start: float, end: float) -> list[tuple[float, float]]:
        """Output intervals of a source interval (it may be split, trimmed or gone)."""
        out: list[tuple[float, float]] = []
        for s, e, o in self._src:
            a, b = max(start, s), min(end, e)
            if b - a > 1e-6:
                x, y = o + a - s, o + b - s
                if out and abs(out[-1][1] - x) < 1e-6:
                    out[-1] = (out[-1][0], y)
                else:
                    out.append((x, y))
        return out

    def to_source(self, t: float) -> float | None:
        """Source time shown at an output time; None inside a story card."""
        k = max(0, bisect_right(self.starts, t + 1e-9) - 1)
        item = self.items[k]
        return item.start + (t - self.starts[k]) if isinstance(item, SourceItem) else None


# --- interval helpers shared by the planner, audio and verification ---

Interval = tuple[float, float]


def merge(intervals: list[Interval], gap: float = 0.0) -> list[Interval]:
    out: list[list[float]] = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def subtract(base: list[Interval], holes: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    holes = merge(holes)
    for s, e in merge(base):
        for hs, he in holes:
            if he <= s:
                continue
            if hs >= e:
                break
            if hs > s:
                out.append((s, hs))
            s = max(s, he)
        if s < e:
            out.append((s, e))
    return out


def overlap(a: Interval, b: Interval) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
