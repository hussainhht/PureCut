"""Follow a region through a shot so a blur stays on it.

Median optical flow with a forward-backward check, re-acquisition by template search, and a
second pass from the next known position. A blur that is too large is a flaw, a gap is a
failure: when the two passes disagree the box covers both answers, and while the target is
lost it covers the whole frame.
"""

from __future__ import annotations

import math
from typing import Iterable, Iterator

import cv2
import numpy as np

from ..adapters.ffmpeg.frames import fit, stream
from ..core.media import MediaInfo
from .masks import hull

TRACK_VERSION = 4
WIDTH = 480
PIECE = 20.0  # seconds of frames held in memory at once
FULL = (0.0, 0.0, 1.0, 1.0)
SAME_LOOK = 0.45  # correlation between two looks at the same target one frame apart
MARGIN = 0.35  # seconds
BLINK = 0.6  # seconds; a shorter gap between two sightings is bridged by covering both positions

Box = tuple[float, float, float, float]


def _clip(b: Box) -> Box:
    x0, y0 = max(-0.2, b[0]), max(-0.2, b[1])
    x1, y1 = min(1.2, b[0] + b[2]), min(1.2, b[1] + b[3])
    return x0, y0, max(0.01, x1 - x0), max(0.01, y1 - y0)


def iou(a: Box, b: Box) -> float:
    x = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = x * y
    return inter / max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)


class FlowTracker:
    """Tracks one box, frame to frame, in normalised coordinates. `seen` tells whether the last step found it."""

    LK = dict(winSize=(17, 17), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def __init__(self, frame: np.ndarray, box: Box):
        self.h, self.w = frame.shape
        self.prev, self.box = frame, _clip(box)
        self.template = self._patch(frame, self.box)
        self.look = self._look(frame, self.box)  # what the target looked like when last seen for sure
        self.seen = True

    def _pixels(self, box: Box) -> tuple[int, int, int, int]:
        x0, y0 = int(max(0, box[0] * self.w)), int(max(0, box[1] * self.h))
        x1, y1 = int(min(self.w, math.ceil((box[0] + box[2]) * self.w))), int(min(self.h, math.ceil((box[1] + box[3]) * self.h)))
        return x0, y0, x1, y1

    def _patch(self, frame: np.ndarray, box: Box) -> np.ndarray | None:
        x0, y0, x1, y1 = self._pixels(box)
        return frame[y0:y1, x0:x1].copy() if x1 - x0 >= 8 and y1 - y0 >= 8 else None

    def _look(self, frame: np.ndarray, box: Box) -> np.ndarray | None:
        """Small normalised picture of the middle of the box."""
        x, y, w, h = box
        x0, y0, x1, y1 = self._pixels((x + 0.15 * w, y + 0.15 * h, 0.7 * w, 0.7 * h))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        p = cv2.resize(frame[y0:y1, x0:x1], (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        p = cv2.GaussianBlur(p, (3, 3), 0)
        std = float(p.std())
        return (p - p.mean()) / std if std > 3 else np.zeros((24, 24), np.float32)

    def _alike(self, look: np.ndarray | None) -> float:
        if look is None or self.look is None:
            return 1.0  # too small or at the edge: nothing to compare
        if not look.any() and not self.look.any():
            return 1.0  # flat then, flat now
        return float((look * self.look).mean())

    def step(self, frame: np.ndarray) -> Box:
        moved = self._flow(frame)
        # Flow happily follows the background once the target is gone, so the content of the box
        # must still look like the last confirmed view of the target.
        if moved is not None and self._alike(self._look(frame, _clip(moved))) < SAME_LOOK:
            moved = None
        if moved is None:
            moved = self._search(frame)
        self.seen = moved is not None
        if moved is not None:
            self.box = _clip(moved)
            self.look = self._look(frame, self.box)
        self.prev = frame
        return self.box

    def _flow(self, frame: np.ndarray) -> Box | None:
        x0, y0, x1, y1 = self._pixels(self.box)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return None
        roi = self.prev[y0:y1, x0:x1]
        pts = cv2.goodFeaturesToTrack(roi, maxCorners=80, qualityLevel=0.02, minDistance=3)
        if pts is None or len(pts) < 6:
            return None
        pts = pts.reshape(-1, 1, 2).astype(np.float32) + np.array([[[x0, y0]]], np.float32)
        nxt, ok1, _ = cv2.calcOpticalFlowPyrLK(self.prev, frame, pts, None, **self.LK)
        if nxt is None:
            return None
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(frame, self.prev, nxt, None, **self.LK)
        if back is None:
            return None
        err = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (err < 1.0)
        if good.sum() < 5 or good.mean() < 0.35:
            return None
        a, b = pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]
        move = np.median(b - a, axis=0)
        # Points must agree with each other, otherwise they belong to different things.
        if np.median(np.linalg.norm((b - a) - move, axis=1)) > 3.0:
            return None
        scale = 1.0
        if len(a) >= 8:
            i, j = np.triu_indices(min(len(a), 30), 1)
            da, db = np.linalg.norm(a[i] - a[j], axis=1), np.linalg.norm(b[i] - b[j], axis=1)
            keep = da > 4
            if keep.sum() > 5:
                scale = float(np.clip(np.median(db[keep] / da[keep]), 0.94, 1.06))
        x, y, w, h = self.box
        cx, cy = x + w / 2 + move[0] / self.w, y + h / 2 + move[1] / self.h
        return cx - w * scale / 2, cy - h * scale / 2, w * scale, h * scale

    def _search(self, frame: np.ndarray) -> Box | None:
        t = self.template
        if t is None or float(t.std()) < 6:
            return None
        best, where = 0.0, None
        for s in (0.85, 1.0, 1.18):
            tw, th = int(t.shape[1] * s), int(t.shape[0] * s)
            if tw < 8 or th < 8 or tw >= self.w or th >= self.h:
                continue
            res = cv2.matchTemplate(frame, cv2.resize(t, (tw, th)), cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score > best:
                best, where = score, (loc[0] / self.w, loc[1] / self.h, tw / self.w, th / self.h)
        return where if best >= 0.72 else None


def _run(frames: Iterable[np.ndarray], box: Box, fps: float) -> tuple[list[Box], list[bool]]:
    """One pass from a known position. Frames where the target was not found are bridged or fully covered."""
    tr = None
    boxes, seen = [], []
    for f in frames:
        if tr is None:
            tr = FlowTracker(f, box)
        else:
            tr.step(f)
        boxes.append(tr.box)
        seen.append(tr.seen)
    lost = [False] * len(boxes)
    i, n = 0, len(boxes)
    while i < n:
        if seen[i]:
            i += 1
            continue
        j = i
        while j < n and not seen[j]:
            j += 1
        if j < n and (j - i) / fps <= BLINK:
            x, y, w, h = hull((boxes[i - 1], boxes[j]))
            boxes[i:j] = [_clip((x - 0.15 * w, y - 0.15 * h, 1.3 * w, 1.3 * h))] * (j - i)
        else:
            boxes[i:j], lost[i:j] = [FULL] * (j - i), [True] * (j - i)
        i = j
    return boxes, lost


def _between(frames: list[np.ndarray], a: Box, b: Box, fps: float) -> tuple[list[Box], list[bool]]:
    """Boxes between two known positions."""
    fwd, lost_f = _run(frames, a, fps)
    if len(frames) < 2:
        return fwd, lost_f
    bwd, lost_b = _run(frames[::-1], b, fps)
    bwd, lost_b = bwd[::-1], lost_b[::-1]
    out, lost = [], []
    n = len(frames) - 1
    for i, (p, q) in enumerate(zip(fwd, bwd)):
        u = i / n
        if lost_f[i] and not lost_b[i]:
            out.append(q), lost.append(False)
        elif lost_b[i] and not lost_f[i]:
            out.append(p), lost.append(False)
        elif lost_f[i]:
            out.append(FULL), lost.append(True)
        elif iou(p, q) >= 0.3:
            out.append(tuple(x * (1 - u) + y * u for x, y in zip(p, q))), lost.append(False)
        else:  # the passes disagree: cover both answers
            out.append(hull((p, q))), lost.append(True)
    return out, lost


def _smooth(boxes: list[Box], radius: int = 2) -> list[Box]:
    a = np.asarray(boxes, dtype=np.float64)
    if len(a) < 2 * radius + 1:
        return boxes
    padded = np.pad(a, ((radius, radius), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=0)
    cx = (win[:, 0] + win[:, 2] / 2).mean(axis=1)
    cy = (win[:, 1] + win[:, 3] / 2).mean(axis=1)
    w, h = win[:, 2].max(axis=1), win[:, 3].max(axis=1)
    # Never smaller than the tracked box itself.
    x0, y0 = np.minimum(cx - w / 2, a[:, 0]), np.minimum(cy - h / 2, a[:, 1])
    x1, y1 = np.maximum(cx + w / 2, a[:, 0] + a[:, 2]), np.maximum(cy + h / 2, a[:, 1] + a[:, 3])
    return [tuple(map(float, r)) for r in np.stack([x0, y0, x1 - x0, y1 - y0], axis=1)]


def simplify(keys: list[tuple[float, Box]], tol: float = 0.003) -> list[tuple[float, Box]]:
    """Drop keyframes that linear interpolation reproduces within tol of the frame size."""
    if len(keys) <= 2:
        return keys
    t = np.array([k[0] for k in keys])
    b = np.array([k[1] for k in keys])
    keep = {0, len(keys) - 1}
    stack = [(0, len(keys) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        f = ((t[i + 1 : j] - t[i]) / max(1e-9, t[j] - t[i]))[:, None]
        err = np.abs(b[i + 1 : j] - (b[i] + (b[j] - b[i]) * f)).max(axis=1)
        k = int(err.argmax())
        if err[k] > tol:
            m = i + 1 + k
            keep.add(m)
            stack += [(i, m), (m, j)]
    return [keys[i] for i in sorted(keep)]


def _ease(boxes: list[Box], lost: list[bool], first: int, last: int) -> None:
    """In the margin before and after the finding a target that is not there yet, or any more, is no loss.

    The nearest box is kept there and grows a little with every frame.
    """
    for i, j in [(i, i + 1) for i in range(first - 1, -1, -1)] + [(i, i - 1) for i in range(last + 1, len(boxes))]:
        if lost[i] and not lost[j]:
            x, y, w, h = boxes[j]
            boxes[i], lost[i] = _clip((x - 0.03 * w, y - 0.03 * h, 1.06 * w, 1.06 * h)), False


def track_region(info: MediaInfo, region: dict, start: float, end: float, shots: list[tuple[float, float]]) -> dict:
    """Dense, padded-for-safety region over [start, end) from sparse known positions."""
    core = [region.get("start", start), region.get("end", end)]
    # A finding reaches half a sampling step past its first and last sighting. That is margin as well.
    first, last = min(k["t"] for k in region["keyframes"]), max(k["t"] for k in region["keyframes"])
    core = [first if 0 < first - core[0] < MARGIN else core[0], last if 0 < core[1] - last < MARGIN else core[1]]
    fps = float(info.video.rate)
    rate = min(fps, 30.0)
    # A sliver of a neighbouring shot (rounding of the cut time) is not worth a full-frame blur.
    shots = [(a, b) for a, b in shots if min(end, b) - max(start, a) > 1.5 / fps] or [(start, end)]
    size = fit(info, WIDTH)
    seeds = sorted((float(k["t"]), _clip(tuple(k["box"]))) for k in region["keyframes"])
    spans = [(max(start, a), min(end, b)) for a, b in shots if min(end, b) - max(start, a) > 1e-3] or [(start, end)]
    out: list[tuple[float, Box]] = []
    lost_ranges: list[dict] = []
    for a, b in spans:
        inside = [(t, box) for t, box in seeds if a - 0.5 / fps <= t < b]
        if not inside:
            # A cut happened and nobody said where the target is in this shot: cover the frame.
            out += [(a, FULL), (b - 1e-3, FULL)]
            lost_ranges.append({"start": round(a, 3), "end": round(b, 3)})
            continue
        boxes, lost = _track_shot(info, inside, a, b, rate, size)
        _ease(boxes, lost, max(0, math.floor((core[0] - a) * rate)), min(len(boxes) - 1, math.ceil((core[1] - a) * rate)))
        boxes = _smooth(boxes)
        out += simplify([(a + i / rate, bx) for i, bx in enumerate(boxes)])
        run = None
        for i, gone in enumerate(lost + [False]):
            if gone and run is None:
                run = i
            elif not gone and run is not None:
                lost_ranges.append({"start": round(a + run / rate, 3), "end": round(a + i / rate, 3)})
                run = None
    keys = [{"t": round(t, 4), "box": [round(float(v), 5) for v in bx]} for t, bx in out]
    result = {**region, "keyframes": keys, "tracked": True, "start": round(start, 4), "end": round(end, 4)}
    if lost_ranges:
        result["lost"] = lost_ranges
    return result


def _track_shot(info, seeds, a: float, b: float, rate: float, size) -> tuple[list[Box], list[bool]]:
    # Times are rounded to 0.1 ms. A picture that would be shown for no longer than that is the first one of the next shot.
    total = max(1, math.ceil((b - a) * rate - 0.05))
    at = {min(total - 1, max(0, round((t - a) * rate))): box for t, box in seeds}
    order = sorted(at)
    boxes: list[Box | None] = [None] * total
    lost = [False] * total

    limit = max(2, int(PIECE * rate))

    def pictures(i0: int, i1: int, back: bool = False) -> Iterator[np.ndarray]:
        """Frames i0..i1 (inclusive), last one first when going back, a few seconds in memory at a time."""
        starts = range(i0, i1 + 1, limit)
        for s in reversed(starts) if back else starts:
            got = _load(info, a + s / rate, min(limit, i1 - s + 1), rate, size)
            yield from reversed(got) if back else got

    bs, ls = _run(pictures(0, order[0], back=True), at[order[0]], rate)
    _put(boxes, lost, 0, bs[::-1], ls[::-1])
    for i, j in zip(order, order[1:]):
        if j - i < 2 * limit:
            _put(boxes, lost, i, *_between(_load(info, a + i / rate, j - i + 1, rate, size), at[i], at[j], rate))
        else:  # two sightings very far apart: each is followed on its own
            mid = (i + j) // 2
            _put(boxes, lost, i, *_run(pictures(i, mid), at[i], rate))
            bs, ls = _run(pictures(mid, j, back=True), at[j], rate)
            _put(boxes, lost, mid, bs[::-1], ls[::-1])
    _put(boxes, lost, order[-1], *_run(pictures(order[-1], total - 1), at[order[-1]], rate))
    return [FULL if b is None else b for b in boxes], lost


def _put(boxes, lost, i0, bs, ls) -> None:
    for k, (b, gone) in enumerate(zip(bs, ls)):
        if i0 + k < len(boxes):
            boxes[i0 + k], lost[i0 + k] = b, gone


def _load(info, start: float, count: int, rate: float, size) -> list[np.ndarray]:
    frames = []
    for f in stream(info, size=size, start=max(0.0, start), duration=(count + 1) / rate, fps=rate, gray=True):
        frames.append(f)
        if len(frames) == count:
            break
    if not frames:
        frames = [np.zeros((size[1], size[0]), np.uint8)]
    while len(frames) < count:
        frames.append(frames[-1])
    return frames
