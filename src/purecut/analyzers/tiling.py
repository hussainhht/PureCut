"""Look for small figures in a candidate frame selected by the caller."""

from __future__ import annotations

import math
from typing import Callable, Sequence

from ..editors.tracking import iou as box_iou
from .vision import Box, Frame

# Grid, remapping and greedy NMS adapted from PureFrame pureframe/pipeline/detect/tiling.py (MIT, see THIRD_PARTY_NOTICES.md).

Detection = tuple[float, Box]


def tiles(width: int, height: int, grid: int = 2, overlap: float = 0.15) -> list[tuple[int, int, int, int]]:
    """Pixel (x, y, width, height) crops in row order."""
    if min(width, height, grid) < 1 or not 0 <= overlap < 1:
        raise ValueError("Frame dimensions and grid must be positive and overlap must be in [0, 1)")

    def axis(length: int) -> list[tuple[int, int]]:
        size = min(length, math.ceil(length / grid * (1 + overlap)))
        steps = min(grid - 1, length - size)
        if not steps:
            return [(0, length)]
        return [(round(i * (length - size) / steps), size) for i in range(steps + 1)]

    xs, ys = axis(width), axis(height)
    return [(x, y, w, h) for y, h in ys for x, w in xs]


def merge_boxes(boxes: Sequence[Box], scores: Sequence[float], iou: float = 0.5) -> list[int]:
    """Indices of non-overlapping xywh detections, best score first."""
    if len(boxes) != len(scores) or not 0 <= iou <= 1:
        raise ValueError("Supply one score per box and an IoU threshold in [0, 1]")
    kept: list[int] = []
    for i in sorted(range(len(boxes)), key=scores.__getitem__, reverse=True):
        if all(box_iou(boxes[i], boxes[j]) <= iou for j in kept):
            kept.append(i)
    return kept


def _fragment(part: Box, whole: Box) -> bool:
    """A thin sliver can lie inside the full box yet have very little IoU with it."""
    x, y, w, h = part
    a, b, u, v = whole
    dx = max(0, min(x + w, a + u) - max(x, a))
    dy = max(0, min(y + h, b + v) - max(y, b))
    return u * v > w * h and dx * dy >= 0.8 * w * h


def find_small(find: Callable[[Frame], list[Detection]], img: Frame, grid: int = 2, overlap: float = 0.15) -> list[Detection]:
    """Run a find_people-style detector on the frame and crops. Return (score, normalised xywh)."""
    height, width = img.shape[:2]
    crops = tiles(width, height, grid, overlap)
    complete = list(find(img))
    cut: list[Detection] = []
    for x, y, w, h in crops:
        if w == width and h == height:
            continue
        for score, (a, b, u, v) in find(img[y : y + h, x : x + w]):
            left, top = max(0, a) * w, max(0, b) * h
            right, bottom = min(1, a + u) * w, min(1, b + v) * h
            if left >= right or top >= bottom:
                continue
            box = ((x + left) / width, (y + top) / height, (right - left) / width, (bottom - top) / height)
            edge = (
                (x > 0 and left <= 1) or (x + w < width and right >= w - 1)
                or (y > 0 and top <= 1) or (y + h < height and bottom >= h - 1)
            )
            (cut if edge else complete).append((score, box))

    candidates = complete + [(s, b) for s, b in cut if not any(_fragment(b, other) for _, other in complete)]
    keep = merge_boxes([b for _, b in candidates], [s for s, _ in candidates])
    return [candidates[i] for i in keep]
