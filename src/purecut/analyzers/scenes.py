"""Scenes: neighbouring shots that belong together because they show the same place and people.

A conversation or a love scene is cut as A-B-A-B. Judged one by one, the shots of such a scene give very
different scores; judged together they are one event with exact edges. Two shots are linked when any of their
pictures look alike. A scene ends where no link crosses the cut (Hanjalic et al., "Automated high-level movie
segmentation", 1999, with picture embeddings instead of colour blocks).
"""

from __future__ import annotations

import base64
from typing import Sequence

import numpy as np

from .vision import typical_look

LOOKS = 4  # pictures per shot that are compared
AHEAD = 8  # shots
WINDOW = 30.0  # seconds: the same place shown again after longer than this is another scene
ALIKE = 0.58
OWN = 400  # pictures after which a film's own average look outweighs the general one


def shot_of(shots: Sequence, times: Sequence[float]) -> np.ndarray:
    """Index of the shot that is on screen at each time."""
    edges = np.array([a for a, _ in shots])
    return np.maximum(0, np.searchsorted(edges, np.asarray(times, dtype=float) + 1e-6, side="right") - 1)


def looks(samples: Sequence[dict], shots: Sequence) -> list[np.ndarray | None]:
    """Up to four picture embeddings per shot, as differences from the average picture. None: nothing usable.

    Embeddings of any two film frames are alike (cosine 0.7 and more). What tells places apart is the rest.
    """
    rows = [(s["t"], np.frombuffer(base64.b64decode(s["clip"]), "<f2")) for s in samples if "clip" in s and not s.get("flat")]
    if not rows:
        return [None] * len(shots)
    e = np.stack([v for _, v in rows]).astype(np.float32)
    middle = (e.sum(axis=0) + OWN * typical_look()) / (len(e) + OWN)
    e -= middle
    e /= np.maximum(1e-6, np.linalg.norm(e, axis=1, keepdims=True))
    where = shot_of(shots, [t for t, _ in rows])
    out: list[np.ndarray | None] = []
    for k in range(len(shots)):
        i = np.flatnonzero(where == k)
        out.append(e[i[np.linspace(0, len(i) - 1, min(LOOKS, len(i))).astype(int)]] if len(i) else None)
    return out


def alike(a: np.ndarray | None, b: np.ndarray | None) -> float:
    return -1.0 if a is None or b is None else float((a @ b.T).max())


def scenes(shots: Sequence, prints: Sequence[np.ndarray | None], least: float = ALIKE) -> list[tuple[int, int]]:
    """(first shot, last shot) of every scene, in order, without gaps."""
    n, out, first, reach = len(shots), [], 0, 0
    for i in range(n):
        for j in range(i + 1, min(n, i + AHEAD + 1)):
            if shots[j][0] - shots[i][1] > WINDOW:
                break
            if j > reach and alike(prints[i], prints[j]) >= least:
                reach = j
        if reach <= i:
            out.append((first, i))
            first = reach = i + 1
    return out
