"""From model scores to visual signals: when something happens, how sure we are, and where.

Scores of zero-shot labels are capped below the policy's "act on your own" threshold unless the
evidence was checked in our own tests, so a guess of that kind is always flagged for review and
never edits the film by itself. See docs/RESEARCH.md for the measurements behind the numbers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..adapters.ffmpeg.frames import fit, stream
from ..core.media import FrameTable, MediaInfo
from ..core.proc import Progress, no_progress
from ..core.timeline import merge
from ..core.workspace import Workspace, stable_hash
from ..editors.masks import hull
from ..editors.tracking import iou
from .scan import WIDTH, is_flat
from .tiling import find_small
from .vision import Box, Suite, crop

DENSE = 6.0  # frames per second when a suspicious range is looked at closely
VISUAL_VERSION = 3
AT_ONCE = 2  # suspicious ranges looked at side by side


@dataclass(frozen=True)
class Rule:
    label: str
    enter: float  # raw score that opens a range
    stay: float  # raw score that keeps it open
    points: tuple[tuple[float, float], ...]  # raw score -> policy confidence, piecewise linear
    peak: bool = False  # judge a range by its strongest frame instead of its typical one


RULES = (
    # Vendor decision boundary is 0.5. One frame is enough: missing nudity is worse than a needless blur.
    Rule("nudity", 0.5, 0.35, ((0.35, 0.3), (0.5, 0.45), (0.7, 0.62), (1.0, 0.97)), peak=True),
    Rule("kissing", 0.42, 0.3, ((0.3, 0.35), (0.5, 0.5), (0.62, 0.72), (0.85, 0.88), (1.0, 0.92))),
    Rule("intimacy", 0.4, 0.28, ((0.28, 0.3), (0.45, 0.5), (1.0, 0.7))),
    Rule("gore", 0.5, 0.35, ((0.35, 0.3), (0.55, 0.5), (1.0, 0.72))),
)  # fmt: skip


def labelled(rows: list[dict], suite: Suite) -> list[dict]:
    """Stored model results plus label scores."""
    if not hasattr(suite.clip, "labels"):
        return rows
    with_clip = [r for r in rows if "clip" in r]
    done = {id(r): lab for r, lab in zip(with_clip, suite.clip.labels(with_clip))}
    return [{**{k: v for k, v in r.items() if k != "clip"}, **done.get(id(r), {})} for r in rows]


def raw_score(sample: dict, label: str) -> float:
    if sample.get("flat"):
        return 0.0
    if label == "nudity":
        whole = max(sample.get("nsfw", 0.0), sample.get("nsfw_lift", 0.0))
        if sample.get("writing", 0.0) >= 0.6 and whole < 0.85:  # credits, unless the model is very sure
            return sample.get("nsfw_person", 0.0)
        return max(sample.get(k, 0.0) for k in ("nsfw", "nsfw_lift", "nsfw_person"))
    return sample.get(label, 0.0)


def confidence(rule: Rule, values: Sequence[float]) -> float:
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    raw = float(v[0]) if rule.peak else float(v[: max(2, (len(v) + 1) // 2)].mean())
    if not rule.peak and len(v) < 2:
        raw *= 0.85  # one frame of a zero-shot label is weak evidence
    xs, ys = zip(*rule.points)
    return round(float(np.interp(raw, xs, ys)), 3)


def ranges(samples: list[dict], rule: Rule, shots: list, span: float) -> list[tuple[float, float, list[float]]]:
    """Runs of samples above the thresholds, not crossing shots, widened by half a sample period."""
    out: list[tuple[float, float, list[float]]] = []
    edges = np.array([s for s, _ in shots])
    run: list[tuple[float, float]] = []
    where = -1

    def close() -> None:
        if run and max(v for _, v in run) >= rule.enter:
            a, b = shots[where]
            out.append((max(a, run[0][0] - span), min(b, run[-1][0] + span), [v for _, v in run]))
        run.clear()

    for s in samples:
        k = int(np.searchsorted(edges, s["t"] + 1e-6, side="right") - 1)
        v = raw_score(s, rule.label)
        if k != where or v < rule.stay:
            close()
            where = k
        if v >= rule.stay:
            run.append((s["t"], v))
    close()
    return out


def visual_signals(
    info: MediaInfo, frames: FrameTable, ws: Workspace, scan: dict, suite: Suite, progress: Progress = no_progress
) -> dict:
    """Signals document for everything the local picture models found."""
    fps = float(frames.fps)
    span = scan["step"] / fps
    samples = labelled(scan["samples"], suite)
    found = [(rule, r) for rule in RULES for r in ranges(samples, rule, scan["shots"], span)]
    signals: list[dict] = []

    def look(item) -> list[dict]:
        rule, (a, b, _) = item
        params = [VISUAL_VERSION, rule.label, a, b, suite.names, DENSE]
        params += ["counted"] if frames.damaged else []
        return ws.cached("dense", stable_hash(params), lambda: _dense(info, suite, rule, a, b))

    with ThreadPoolExecutor(AT_ONCE) as pool:  # short clips: most of the time goes into starting and decoding them
        for n, ((rule, (a, b, values)), rows) in enumerate(zip(found, pool.map(look, found))):
            signals += _signals(rule, a, b, values, rows, suite)
            progress("visual", (n + 1) / len(found), f"{rule.label} at {a:.1f} s")
    signals += explicit_scenes(signals, samples, suite)
    return {"version": "1.0", "source": {"provider": "local-vision", "models": suite.names}, "signals": signals}


def _dense(info: MediaInfo, suite: Suite, rule: Rule, a: float, b: float) -> list[dict]:
    """Close look at a suspicious range: score, and boxes of the people concerned, per frame."""
    rate = min(DENSE, float(info.video.rate)) if b - a <= 60 else DENSE / 2
    rows = []
    for k, f in enumerate(stream(info, size=fit(info, WIDTH), start=a, duration=b - a, fps=rate)):
        flat = is_flat(f)
        model = suite.nsfw if rule.label == "nudity" else suite.clip
        sc = {} if flat or model is None else labelled(model.scores([f]), suite)[0]
        row = {"t": round(a + k / rate, 4), "v": raw_score(sc, rule.label), "boxes": []}
        if not flat and suite.people:
            row["boxes"] = _locate(f, suite, rule.label, row)
        rows.append(row)
    return rows


def _locate(f, suite: Suite, label: str, row: dict) -> list[list[float]]:
    people = [b for _, b in suite.people(f)]
    if label == "nudity":
        hits = _bare(f, suite, people, row)
        if not hits and row["v"] >= 0.5:  # the picture as a whole says yes, nobody in it does: look for smaller figures
            hits = _bare(f, suite, [b for _, b in find_small(suite.people, f) if b not in people], row)
        if suite.exposed:
            parts = [b for _, b in suite.exposed(f)]
            if parts:  # exact places are known: use them, plus any flagged person they do not touch
                row["v"] = max(row["v"], 0.7)
                hits = parts + [b for b in hits if all(iou(b, p) == 0 for p in parts)]
        return [list(map(float, b)) for b in _distinct(hits)]
    if label in ("kissing", "intimacy") and row["v"] >= 0.3 and people:
        pair = _closest_pair(_distinct(people))
        share = 0.55 if label == "kissing" else 1.0  # heads and shoulders for a kiss
        return [list(hull((x, y, w, h * share) for x, y, w, h in pair))]
    return []


def _bare(f, suite: Suite, people: Sequence[Box], row: dict) -> list[Box]:
    hits: list[Box] = []
    for b in people:
        v = raw_score(suite.nsfw.scores([crop(f, b)])[0], "nudity") if suite.nsfw else 0.0
        row["v"] = max(row["v"], v)
        if v >= 0.5:
            hits.append(b)
    return hits


def _distinct(boxes: Sequence[Box]) -> list[Box]:
    out: list[Box] = []
    for b in boxes:
        if all(iou(b, o) < 0.6 for o in out):
            out.append(tuple(b))
    return out


def _closest_pair(boxes: list[Box]) -> list[Box]:
    if len(boxes) < 2:
        return boxes
    best, pick = 1e9, boxes[:2]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            gap = max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2])  # negative: they overlap sideways
            d = gap + 0.5 * abs(a[1] - b[1]) - 0.3 * min(a[3], b[3])
            if d < best:
                best, pick = d, [a, b]
    return pick


def link(rows: list[dict], hold: float = 0.7) -> list[list[tuple[float, Box]]]:
    """Join boxes of successive frames into tracks. A detector blink shorter than hold is bridged."""
    tracks: list[list[tuple[float, Box]]] = []
    for r in rows:
        free = [t for t in tracks if r["t"] - t[-1][0] <= hold and t[-1][0] < r["t"]]
        for box in r["boxes"]:
            box = tuple(box)
            match = max(free, key=lambda t: iou(t[-1][1], box), default=None)
            if match and iou(match[-1][1], box) >= 0.25:
                match.append((r["t"], box))
                free.remove(match)
            else:
                tracks.append([(r["t"], box)])
    return tracks


def _signals(rule: Rule, a: float, b: float, coarse: list[float], rows: list[dict], suite: Suite) -> list[dict]:
    if not rows:
        rows = [{"t": a, "v": max(coarse), "boxes": []}]
    dt = rows[1]["t"] - rows[0]["t"] if len(rows) > 1 else b - a
    hot = [k for k, r in enumerate(rows) if r["v"] >= rule.stay or r["boxes"]]
    if hot:  # exact edges from the close look, one step wider on each side
        a, b = max(a, rows[hot[0]]["t"] - dt), min(b, rows[hot[-1]]["t"] + dt)
    score = confidence(rule, [*coarse, *(rows[k]["v"] for k in hot)])
    base = {
        "label": rule.label,
        "score": score,
        "modality": "visual",
        "provider": "local-vision",
        "evidence": {"raw_peak": round(max([*coarse, *(r["v"] for r in rows)]), 3), "frames": len(coarse) + len(hot)},
    }
    out: list[dict] = []
    located = []
    for t in link(rows):
        t0, t1 = max(a, t[0][0] - dt), min(b, t[-1][0] + dt)
        located.append((t0, t1))
        keys = [{"t": round(x, 4), "box": [round(float(v), 4) for v in box]} for x, box in t]
        out.append({**base, "start": round(t0, 4), "end": round(t1, 4), "regions": [{"keyframes": keys, "shape": "ellipse"}]})
    # Frames that score high while nobody is located: the planner hides the whole picture there.
    covered = merge(located, gap=dt)
    blind = [(rows[k]["t"] - dt / 2, rows[k]["t"] + dt / 2) for k in hot
             if rows[k]["v"] >= rule.enter and not any(s <= rows[k]["t"] <= e for s, e in covered)]  # fmt: skip
    for s, e in merge(blind, gap=2 * dt) or ([] if located else [(a, b)]):
        out.append({**base, "start": round(max(a, s), 4), "end": round(min(b, e), 4)})
    for n, s in enumerate(out):
        s["id"] = f"v-{rule.label}-{s['start']:.2f}-{n}"
    return out


def explicit_scenes(signals: list[dict], samples: list[dict], suite: Suite) -> list[dict]:
    """Long nudity that the scene model also reads as sex. Hidden at once, cut only after confirmation."""
    out = []
    spans = merge([(s["start"], s["end"]) for s in signals if s["label"] == "nudity" and s["score"] >= 0.6], gap=3.0)
    for a, b in spans:
        inside = [s for s in samples if a - 0.5 <= s["t"] <= b + 0.5 and not s.get("flat")]
        if len(inside) < 4 or not suite.clip:
            continue
        sex = float(np.mean([s.get("sex", 0) + 0.7 * s.get("intimacy", 0) for s in inside]))
        if sex >= 0.35:
            out.append({
                "id": f"v-explicit-{a:.2f}", "label": "explicit_sex", "start": round(a, 4), "end": round(b, 4),
                "score": round(min(0.79, 0.45 + 0.5 * sex), 3), "modality": "visual", "provider": "local-vision",
                "evidence": {"scene_share": round(sex, 3)},
                "note": "Local models cannot confirm this; an agent or person must before the scene is cut",
            })  # fmt: skip
    return out
