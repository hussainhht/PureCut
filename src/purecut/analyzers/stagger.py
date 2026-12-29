"""Opt-in extra pictures between the regular samples of the first pass, for events that begin and end between two of them.

`stagger` looks once more in the middle of every gap. `adaptive` uses what the first decode already measured, the change
from every frame to the next: it looks into shots that no sample fell into, and into gaps where the picture jumps twice,
as it does when something appears and is gone again.

The regular samples, their cache and everything derived from them stay as they are. The extra pictures are ordinary
pieces of scan.py with a different first frame, so they have cache files of their own and SCAN_VERSION covers them too.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.media import FrameTable, MediaInfo
from ..core.proc import Progress, no_progress
from ..core.workspace import Workspace, read_json
from .scan import Piece, _files, cut_up, scan
from .vision import FrameModel

MODES = ("off", "stagger", "adaptive")
JUMP = 3.0  # how far both jumps must stand out from the usual change in the same gap
LEAST = 0.3  # change (scan.change) that counts as usual even in a still picture: noise of the encoder
SHARE = 0.25  # `adaptive` looks into at most this share of the gaps because of jumps, the clearest first


def widen(
    info: MediaInfo, frames: FrameTable, ws: Workspace, seen: dict, models: Sequence[FrameModel], mode: str = "off", progress: Progress = no_progress
) -> dict:
    """The result of a regular `scan` with extra samples, marked `extra`. The same object when there is nothing to add."""
    if mode not in MODES:
        raise ValueError(f"Unknown sampling mode {mode!r}. Known: {', '.join(MODES)}")
    step, fps = seen["step"], float(frames.fps)
    if mode == "off" or not models or step < 2:
        return seen
    if mode == "stagger":
        first = step // 2
        pieces = cut_up(0, len(frames), first, step, fps) if first < len(frames) else []
    else:
        pieces = [Piece(i, i + 1, i) for i in moments(_changes(info, frames, ws, step), seen["shots"], frames, step)]
    if not pieces:
        return seen
    more = scan(info, frames, ws, models, fps / step, progress, pieces=pieces)["samples"]
    samples = sorted([*seen["samples"], *({**s, "extra": True} for s in more)], key=lambda s: s["i"])
    return {**seen, "samples": samples}


def moments(changes: np.ndarray, shots: Sequence, frames: FrameTable, step: int) -> list[int]:
    """Frames between the regular samples that `adaptive` looks at."""
    n = min(len(changes), len(frames))
    edges = [int(np.searchsorted(frames.times, a - 1e-3)) for a, _ in shots] + [n]
    unseen = {(a + b) // 2 for a, b in zip(edges, edges[1:]) if b > a and -(-a // step) * step >= b}
    ranked = []
    for i in range(0, n, step):
        c = np.asarray(changes[i + 1 : i + step + 1], dtype=float)  # the last one leads to the next sample
        if len(c) < 2:
            continue
        p, q = sorted(np.argsort(-c, kind="stable")[:2])
        clear = min(c[p], c[q]) / max(LEAST, float(np.median(c)))
        if clear >= JUMP:
            ranked.append((-clear, i + 1 + int(p + q) // 2))  # p: its first frame, q: the first one after it
    gaps = -(-n // step)
    return sorted(unseen | {i for _, i in sorted(ranked)[: int(SHARE * gaps)]})


def _changes(info: MediaInfo, frames: FrameTable, ws: Workspace, step: int) -> np.ndarray:
    """What the regular scan measured between neighbouring frames, from its own cache."""
    pieces = cut_up(0, len(frames), 0, step, float(frames.fps))
    return np.concatenate([read_json(_files(info, frames, ws, [], p, step)[0])["changes"] for p in pieces])
