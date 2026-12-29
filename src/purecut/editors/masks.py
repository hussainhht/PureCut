"""Paints the blur mask for a moment in time.

Safety rules: the mask covers the whole region box (the outline is drawn around the box, not
inside it), feathering only ever extends outwards, and each frame uses the union of the box
just before, at and just after its time, so fast motion or rounding cannot expose an edge.
A picture is masked when any part of the time it is on screen belongs to the operation.
"""

from __future__ import annotations

from bisect import bisect_right
from operator import itemgetter
from typing import Iterable

import numpy as np

from ..core.media import EDGE
from ..core.resolve import BlurOp

_CORNER = 2 ** 0.25  # a 4th-power superellipse this much larger than the box contains its corners


def box_at(region: dict, t: float) -> tuple[float, float, float, float]:
    keys = region["keyframes"]
    if t <= keys[0]["t"]:
        return tuple(keys[0]["box"])
    if t >= keys[-1]["t"]:
        return tuple(keys[-1]["box"])
    lo, hi = 0, len(keys) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if keys[mid]["t"] <= t:
            lo = mid
        else:
            hi = mid
    a, b = keys[lo], keys[hi]
    f = (t - a["t"]) / max(1e-9, b["t"] - a["t"])
    return tuple(p + (q - p) * f for p, q in zip(a["box"], b["box"]))


def hull(boxes: Iterable[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    bs = list(boxes)
    x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
    x1, y1 = max(b[0] + b[2] for b in bs), max(b[1] + b[3] for b in bs)
    return x0, y0, x1 - x0, y1 - y0


def longest_side(op: BlurOp, width: int, height: int, start: float = -1e9, end: float = 1e9) -> float:
    """Pixels of the longest side that has to be hidden at any time between start and end."""
    if not op.regions:
        return float(max(width, height))
    live = [r for r in op.regions if r.get("start", -1e9) < end and r.get("end", 1e9) > start]
    boxes = [b for r in live for b in (box_at(r, start), box_at(r, end), *(k["box"] for k in r["keyframes"] if start <= k["t"] <= end))]
    return max((min(1.0, s) * full for b in boxes for s, full in ((b[2], width), (b[3], height))), default=0.0)


def mask_size(width: int, height: int) -> tuple[int, int]:
    div = 8 if width >= 1280 else 4 if width >= 480 else 2
    return max(16, width // div // 2 * 2), max(16, height // div // 2 * 2)


class MaskPainter:
    def __init__(self, ops: list[BlurOp], size: tuple[int, int], fps: float):
        self.ops, self.size, self.dt = ops, size, 1.0 / fps
        w, h = size
        self.x = ((np.arange(w, dtype=np.float32) + 0.5) / w)[None, :]
        self.y = ((np.arange(h, dtype=np.float32) + 0.5) / h)[:, None]
        self._full = np.full((h, w), 255, np.uint8)
        self._empty = np.zeros((h, w), np.uint8)

    def paint(self, t: float, until: float | None = None) -> np.ndarray:
        """Mask (uint8, 255 = fully blurred) for the picture on screen from source time t."""
        until = t + self.dt if until is None else until

        def shown(a: float, b: float) -> bool:
            slack = min(EDGE, (b - a) / 4)
            return a < until - slack and b > t + slack

        active = [op for op in self.ops if shown(op.start, op.end)]
        if not active:
            return self._empty
        if any(not op.regions for op in active):
            return self._full
        out = np.zeros((self.size[1], self.size[0]), np.float32)
        for op in active:
            for region in op.regions:
                if not shown(region.get("start", -1e9), region.get("end", 1e9)):
                    continue
                last = max(t, until - self.dt)  # later than t only when one mask serves several pictures
                # A reversal inside a long display interval can lie outside both endpoint boxes.
                keys = region["keyframes"]
                boxes = [box_at(region, x) for x in (t - self.dt, t, last, last + self.dt)]
                i = bisect_right(keys, t, key=itemgetter("t"))
                while i < len(keys) and keys[i]["t"] < until:
                    boxes.append(keys[i]["box"])
                    i += 1
                box = hull(boxes)
                self._draw(out, box, region.get("shape", "ellipse"), op.feather)
        return (out * 255.0 + 0.5).astype(np.uint8)

    def _draw(self, out: np.ndarray, box, shape: str, feather: float) -> None:
        # One mask pixel of slack: the mask is upscaled later and must still cover the box.
        a = box[2] / 2 + 1.0 / self.size[0]
        b = box[3] / 2 + 1.0 / self.size[1]
        dx = np.abs(self.x - (box[0] + box[2] / 2)) / a
        dy = np.abs(self.y - (box[1] + box[3] / 2)) / b
        if shape == "rect":
            d = np.maximum(dx, dy)
        else:
            d = np.sqrt(np.sqrt((dx / _CORNER) ** 4 + (dy / _CORNER) ** 4))
        soft = max(0.02, 2 * feather)
        np.maximum(out, np.clip((1.0 + soft - d) / soft, 0.0, 1.0), out=out)
