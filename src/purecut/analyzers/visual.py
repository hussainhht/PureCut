"""From model scores to visual signals: when something happens, how sure we are, and where.

Two passes. The first one has looked at the whole film twice a second (scan.py) and may suspect too much. Every
suspicious spot then gets one close look: more pictures, every person on their own, picture tiles for wounds, and a slow
model that can tell a bare chest from nudity. Only what is left after that becomes a signal. What the numbers of the
models mean is written down in one place, evidence.py. See docs/RESEARCH.md for the measurements behind it.
"""

from __future__ import annotations

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from typing import Callable, Sequence

import numpy as np

from ..adapters.ffmpeg.frames import fit, grab, stream
from ..core.media import FrameTable, MediaInfo
from ..core.proc import Progress, no_progress
from ..core.timeline import merge, overlap
from ..core.workspace import Workspace, stable_hash, write_json
from ..editors.masks import hull
from ..editors.tracking import iou
from . import evidence, scenes
from .evidence import RULES, Rule, confidence, raw_score
from .explicit import Shot, conflicts, sequences
from .onnx import together, workers
from .scan import WIDTH, is_flat
from .tiling import find_small, tiles
from .vision import Box, Suite, crop

__all__ = ["RULES", "Rule", "confidence", "confirmed", "explicit_scenes", "labelled", "link", "ranges", "raw_score", "suspicious", "visual_signals"]

DENSE = 5.0  # pictures per second in a close look
VISUAL_VERSION = 6
AT_ONCE = 6  # suspicious spots looked at side by side: one reads the film while others wait for a model
TOGETHER = 64  # pictures of a spot in memory at a time
WHO_VERSION = 1
LOCATED = 0.35  # a nude person found with this score is hidden by the rule for nudity
BODY = 0.6  # seconds in which a person does not change much: where they were seen whole counts for a picture that shows a part
CLOTHES_VERSION = 1
CLOTHES_STEP = 0.4  # seconds between two looks at somebody whose clothes may be see-through
NEXT = 3  # shots before and after such a finding that are searched even if they count as another scene
AROUND = 60.0  # seconds: how far from such a finding its scene is searched
CLOTHES_FINE = 0.1  # the same where they move too fast for that
AGAIN_THERE = 3.0  # seconds in which somebody who was hidden by others is still expected in the same place
CLOTHES_REACH = 0.3  # seconds such a finding goes beyond the first and last look: less than what the tracker takes for a loss
SHEER = 0.55  # the score of such a finding: enough to hide the person, never enough to be sure
AGAIN = 3  # pictures per shot in which a wound is compared with its look-alikes
CAREFUL = 4  # pictures per spot for the slow model, one more for every two seconds beyond the fourth


def labelled(rows: list[dict], suite: Suite) -> list[dict]:
    """Stored model results plus label scores."""
    for model, field in ((suite.clip, "clip"), (suite.concepts, "sig")):
        if not hasattr(model, "labels"):
            continue
        with_it = [r for r in rows if field in r]
        done = {id(r): lab for r, lab in zip(with_it, model.labels(with_it))}
        rows = [{**{k: v for k, v in r.items() if k != field}, **done.get(id(r), {})} for r in rows]
    return rows


# --- first pass: where to look closely ---


@dataclass(frozen=True)
class Spot:
    start: float
    end: float
    labels: frozenset[str]  # what it may be


def suspicious(samples: list[dict], shots: list, step: float) -> list[Spot]:
    """Parts of shots that deserve a close look: any hint of any label, and very short shots that were hardly sampled."""
    where = scenes.shot_of(shots, [s["t"] for s in samples])
    inside: dict[int, list[dict]] = {}
    for k, s in zip(where, samples):
        inside.setdefault(int(k), []).append(s)
    out: list[Spot] = []
    for k, (a, b) in enumerate(shots):
        rows = inside.get(k, [])
        spots: list[Spot] = []
        for r in rows:
            labels = frozenset([rule.label for rule in RULES if raw_score(r, rule.label) >= rule.look] + ["sex"] * (evidence.sexual(r) >= evidence.SEX_LOOK))
            if labels:
                spots.append(Spot(max(a, r["t"] - step), min(b, r["t"] + step), labels))
        regular = sum(not r.get("extra") for r in rows)  # extra samples (stagger.py) must not switch this off, and what they saw counts too
        if regular < 2 and b - a > 0.1 and any(s.end >= a - 1.0 for s in out[-1:]):
            own = frozenset().union(*(s.labels for s in spots))
            spots = [Spot(a, b, out[-1].labels | own)]  # a flash next to something suspicious: most blows last less than a second
        joined: list[Spot] = []
        for s in spots:
            last = joined[-1] if joined else None
            if last and s.start - last.end <= 1.0:
                joined[-1] = Spot(last.start, max(last.end, s.end), last.labels | s.labels)
            else:
                joined.append(s)
        out += [Spot(a, b, s.labels) if b - a <= 2.5 else s for s in joined]
    return out


# --- second pass ---


def visual_signals(
    info: MediaInfo, frames: FrameTable, ws: Workspace, scan: dict, suite: Suite, progress: Progress = no_progress
) -> dict:
    """Signals document for everything the local picture models found."""
    shots, step = scan["shots"], scan["step"] / float(frames.fps)
    samples = labelled(scan["samples"], suite)
    spots = suspicious(samples, shots, step)

    def look(spot: Spot) -> list[dict]:
        params = [VISUAL_VERSION, spot.start, spot.end, sorted(spot.labels), suite.names, DENSE, getattr(suite.concepts, "words", "")]
        params += ["counted"] if frames.damaged else []
        return ws.cached("close", stable_hash(params), lambda: _close(info, suite, spot))

    looked: list[list[dict]] = []
    with ThreadPoolExecutor(min(AT_ONCE, workers())) as pool:
        for n, rows in enumerate(pool.map(look, spots)):
            looked.append(rows)
            progress("visual", (n + 1) / len(spots), f"close look at {spots[n].start:.1f} s")
    groups = _scenes(scan)
    careful = _careful(info, ws, suite, spots, looked, samples, progress)
    _shirtless(samples, shots, groups, spots, looked, careful)
    write_json(ws.path("careful.json"), [r for looks in careful for r in looks])  # for the check of the finished film
    rows = _together(samples, shots, spots, looked, careful)
    harmless = _alike(info, ws, suite, rows, shots)
    _aftermath(rows, shots)
    signals = [s for rule in RULES for a, b, _ in ranges(rows, rule, shots, step) for s in _signals(rule, a, b, rows, shots)]
    signals += _dismissed(spots, looked, careful) + harmless
    signals += _sheer(info, ws, suite, scan, progress)
    judged = _judged(rows, shots)
    located = [(s["start"], s["end"]) for s in signals if s["label"] == "nudity" and s.get("regions") and s["score"] >= LOCATED]
    signals += sequences(judged, groups, located)
    signals += conflicts(judged, groups, signals)
    return {"version": "1.0", "source": {"provider": "local-vision", "models": suite.names}, "signals": signals}


def _close(info: MediaInfo, suite: Suite, spot: Spot) -> list[dict]:
    """Every score and every place, for each picture of a spot. Nothing is judged here, so rules can change without reading the film again."""
    a, b = spot.start, spot.end
    rate = min(DENSE, float(info.video.rate)) if b - a <= 60 else DENSE / 2
    rows: list[dict] = []
    pictures = stream(info, size=fit(info, WIDTH), start=a, duration=b - a, fps=rate)
    while part := list(islice(pictures, TOGETHER)):
        seen = []
        for f in part:
            k = len(rows)
            rows.append({"t": round(a + k / rate, 4), "dt": round(1 / rate, 4)})
            if is_flat(f):
                rows[-1]["flat"] = True
            else:
                seen.append(_Look(f, rows[-1], k % 2 == 0))
        _look(suite, spot.labels, seen)
    return rows


@dataclass
class _Look:
    """One picture of a close look, and what is known about it."""

    f: np.ndarray
    row: dict
    main: bool  # every other picture: only these get the expensive questions
    people: list[tuple[float, Box]] = field(default_factory=list)


def _look(suite: Suite, want: frozenset[str], seen: list[_Look]) -> None:
    """All models on some pictures. One model after the other, because each is fastest with many pictures at a time."""

    def ask(model, some: list[_Look]) -> None:
        for x, r in zip(some, labelled(model.scores([x.f for x in some]), suite)):
            x.row.update(r)

    if not seen:
        return
    if "nudity" in want and suite.nsfw:
        ask(suite.nsfw, seen)
    if want - {"nudity"} and suite.clip:
        ask(suite.clip, seen)
    if want & {"gore", "sex"} and suite.concepts and (some := [x for x in seen if x.main]):  # the slowest of the three
        ask(suite.concepts, some)
    if suite.people and want - {"gore"}:
        for x, found in zip(seen, together(lambda x: suite.people(x.f), seen)):
            x.people = found
    for x in seen:
        x.row["people"] = [list(map(float, p)) for p in _distinct([b for _, b in x.people])]
    if "nudity" in want:
        _bare(suite, seen)
    if "gore" in want and suite.clip:
        for x in seen:
            if x.main and raw_score(x.row, "gore") >= evidence.rule("gore").stay:
                x.row["wounds"] = _wounds(x.f, suite) or _blow(x.f, suite, x.row)


def _bare(suite: Suite, seen: list[_Look]) -> None:
    """People, or parts of them, that look naked on their own: [x, y, w, h, score] in `bare`."""
    hits: list[list[tuple[Box, float]]] = [[] for _ in seen]

    def score(asked: list[tuple[int, Box]]) -> None:
        found = suite.nsfw.scores([crop(seen[k].f, b) for k, b in asked]) if suite.nsfw and asked else []
        for (k, b), r in zip(asked, found):
            v, row = max(r.values()), seen[k].row
            row["nsfw_person"] = round(max(row.get("nsfw_person", 0.0), v), 4)
            if v >= 0.5:
                hits[k].append((b, v))

    def smaller(k: int) -> list[Box]:
        x = seen[k]
        boxes = [b for _, b in x.people]
        return [b for _, b in find_small(lambda img: x.people if img is x.f else suite.people(img), x.f) if b not in boxes]

    score([(k, b) for k, x in enumerate(seen) for _, b in x.people])
    # The picture as a whole says yes, nobody in it does: look for smaller figures.
    lost = [k for k, x in enumerate(seen) if suite.people and not hits[k] and raw_score(x.row, "nudity") >= 0.5]
    score([(k, b) for k, boxes in zip(lost, together(smaller, lost)) for b in boxes])
    exposed = together(lambda x: suite.exposed(x.f), seen) if suite.exposed else [[] for _ in seen]
    for x, hit, found in zip(seen, hits, exposed):
        if suite.exposed:
            x.row["exposed"] = round(max((s for s, _ in found), default=0.0), 3)
        if found:  # exact places are known: use them, plus any flagged person they do not touch
            hit = [(b, s) for s, b in found] + [(b, s) for b, s in hit if all(iou(b, p) == 0 for _, p in found)]
        x.row["bare"] = [[*map(float, b), round(float(next(s for y, s in hit if y == b)), 3)] for b in _distinct([b for b, _ in hit])]


def _wounds(f, suite: Suite) -> list[list[float]]:
    """The parts of the picture that look like a wound when seen on their own: [x, y, w, h, score]."""
    h, w = f.shape[:2]
    parts = [t for grid in (2, 4) for t in tiles(w, h, grid, 0.3)]
    rows = labelled(suite.clip.scores([f[y : y + th, x : x + tw] for x, y, tw, th in parts]), suite)
    return [[x / w, y / h, tw / w, th / h, r["gore"]] for (x, y, tw, th), r in zip(parts, rows) if r.get("gore", 0.0) >= 0.4]


def _blow(f, suite: Suite, row: dict) -> list[list[float]]:
    """Where a killing blow happens: the parts of the picture that still look like one on their own. Only for the rare pictures that show it."""
    if not suite.concepts or evidence.act(row) < evidence.rule("gore").stay:
        return []
    h, w = f.shape[:2]
    parts = tiles(w, h, 3, 0.5)
    rows = labelled(suite.concepts.scores([f[y : y + th, x : x + tw] for x, y, tw, th in parts]), suite)
    seen = [(p, r.get("c_behead", -99.0)) for p, r in zip(parts, rows)]
    best = max(v for _, v in seen)
    return [[x / w, y / h, tw / w, th / h, 1.0] for (x, y, tw, th), v in seen if v >= max(-4.0, best - 0.7)]


def _careful(info, ws: Workspace, suite: Suite, spots, looked, samples, progress: Progress) -> list[list[dict]]:
    """The slow model on the most suspicious pictures of every spot that may show nudity."""
    if not suite.levels:
        return [[] for _ in spots]
    jobs = []
    for spot, rows in zip(spots, looked):
        times: list[float] = []
        if spot.labels & {"nudity", "sex"}:
            near = [s for s in samples if spot.start <= s["t"] < spot.end and not s.get("flat")]
            ranked = sorted([*rows, *near], key=lambda r: -max(raw_score(r, "nudity"), evidence.sexual(r)))
            for r in ranked:
                if len(times) >= CAREFUL + max(0, int((spot.end - spot.start - 4) / 2)):
                    break
                if not r.get("flat") and all(abs(r["t"] - t) >= 0.35 for t in times):
                    times.append(r["t"])
        jobs.append(sorted(times))

    def judge(t: float) -> dict:
        f = grab(info, t, WIDTH)
        return {**suite.levels.scores([f])[0], "who": _who(f, suite)} if f is not None else {}

    def judged(t: float) -> dict:
        second = [suite.concepts.id, getattr(suite.concepts, "version", 1)] if suite.concepts else []
        params = [suite.levels.id, getattr(suite.levels, "version", 1), WHO_VERSION, second, round(t, 4)]
        return ws.cached("careful", params, lambda: judge(t))

    times = list(dict.fromkeys(t for job in jobs for t in job))
    seen: dict[float, dict] = {}
    with ThreadPoolExecutor(max(1, workers() * 3 // 4)) as pool:  # the model needs about 150 MB of memory for every picture it works on
        for t, found in zip(times, pool.map(judged, times)):
            seen[t] = {"t": t, **found, "who": labelled(found.get("who", []), suite)}
            progress("visual", len(seen) / len(times), f"careful look at {t:.1f} s")
    return [[dict(seen[t]) for t in job] for job in jobs]


def _alike(info, ws: Workspace, suite: Suite, rows: list[dict], shots: list) -> list[dict]:
    """Every shot with a wound is asked about once more: the clearest pictures, and the place of the wound alone, are compared with
    harmless things that look like one. The answer goes into the rows. Returns what was taken back, as weak findings that can be looked up."""
    if not hasattr(suite.concepts, "alike"):
        return []
    rule, where, found = evidence.rule("gore"), scenes.shot_of(shots, [r["t"] for r in rows]), {}
    for k, r in zip(where, rows):
        if raw_score(r, "gore") >= rule.stay:
            found.setdefault(int(k), []).append(r)
    jobs = {
        k: sorted(mine, key=lambda r: -raw_score(r, "gore"))[:AGAIN]
        for k, mine in found.items()
        if max(raw_score(r, "gore") for r in mine) >= rule.enter and max(evidence.act(r) for r in mine) < rule.stay  # a blow is not a wound yet
    }

    def lead(r: dict) -> list[float]:
        place = max(r.get("wounds") or [], key=lambda b: b[4], default=None)

        def ask() -> list[float]:
            f = grab(info, r["t"], 960)
            return [] if f is None else suite.concepts.alike([f, *([crop(f, tuple(place[:4]), 0.15)] if place else [])])

        return ws.cached("alike", [suite.concepts.id, suite.concepts.version, suite.concepts.words, suite.concepts.alike_words, round(r["t"], 4), place], ask)

    with ThreadPoolExecutor(min(AT_ONCE, workers())) as pool:
        answers = dict(zip([(k, n) for k, rs in jobs.items() for n in range(len(rs))], pool.map(lead, [r for rs in jobs.values() for r in rs])))
    out = []
    for k, rs in jobs.items():
        seen = [answers[k, n] for n in range(len(rs)) if answers[k, n]]
        best = max((float(np.median(part)) for part in ([a[0] for a in seen], [a[1] for a in seen if len(a) > 1]) if part), default=-99.0)
        if best < evidence.ALIKE:
            continue
        a, b = found[k][0]["t"], found[k][-1]["t"] + found[k][-1].get("dt", 0.2)
        out.append({"id": f"v-alike-{a:.2f}", "label": "gore", "start": round(a, 4), "end": round(b, 4), "score": 0.3, "modality": "visual", "provider": "local-vision",
                    "note": "Looked like a wound, but fits something harmless better", "evidence": {"lead": round(best, 2)}})  # fmt: skip
        for j, r in zip(where, rows):
            if j == k:
                r["alike"] = best
    return out


def _aftermath(rows: list[dict], shots: list) -> None:
    """Note in the pictures right after a killing blow that they still show what it left."""
    mine: dict[int, list[dict]] = {}
    for k, r in zip(scenes.shot_of(shots, [r["t"] for r in rows]), rows):
        mine.setdefault(int(k), []).append(r)
    for some in mine.values():
        for k in evidence.aftermath(some):
            some[k]["aftermath"] = True


@dataclass
class _Worn:
    """One person in one picture, and what they wear."""

    box: Box
    worn: list[dict]  # the part of them that was found, and the whole person
    prints: np.ndarray  # the same two, as vectors
    like: float = -1.0  # likeness to a clear finding in another shot
    look: np.ndarray | None = None  # what sets this person apart from everybody else, once enough people are known

    @property
    def clear(self) -> bool:
        return any(evidence.sheer(w) for w in self.worn)

    @property
    def best(self) -> dict:
        return max(self.worn, key=lambda w: (evidence.sheer(w), evidence.sheer_near(w), w["sheer"]))


def _sheer(info, ws: Workspace, suite: Suite, scan: dict, progress: Progress) -> list[dict]:
    """People in see-through clothes. The nudity models see a dressed person, so everybody in a shot that hints at it is asked about alone.

    One picture per hinted shot decides whether there is such a dress at all. If so, the whole scene is searched for the person
    who wears it: turned away or far off they score far lower, but nobody changes clothes between two shots.
    The finding is always uncertain: hidden, flagged and never cut.
    """
    if not hasattr(suite.concepts, "worn") or not suite.people:
        return []
    shots, hints = scan["shots"], {}
    known = [s for s in scan["samples"] if "sig" in s and not s.get("flat")]
    for k, s, worn in zip(scenes.shot_of(shots, [s["t"] for s in known]), known, suite.concepts.worn(known)):
        if worn["sheer"] >= evidence.SHEER_LOOK:
            hints[int(k)] = max(hints.get(int(k), (-99.0, 0.0)), (worn["sheer"], s["t"]))

    def look(t: float) -> list[_Worn]:
        def ask() -> dict:
            f = grab(info, t, 960)
            boxes = [b for _, b in find_small(suite.people, f) if b[2] * b[3] >= 0.012][:6] if f is not None else []
            whole = [_standing(suite, f, b) for b in boxes]
            both = list(dict.fromkeys([*boxes, *whole]))  # the cloth is clearer in a part, and others can stand in the box of the whole person
            seen = dict(zip(both, suite.concepts.scores([crop(f, b) for b in both]) if both else []))
            return {"boxes": [list(map(float, b)) for b in whole], "seen": [seen[b] for b in [*boxes, *whole]]}

        got = ws.cached("clothes", [CLOTHES_VERSION, suite.concepts.id, suite.concepts.version, suite.names, round(t, 4)], ask)
        n, worn, prints = len(got["boxes"]), suite.concepts.worn(got["seen"]), suite.concepts.prints(got["seen"])
        people = [_Worn(tuple(b), [worn[i], worn[n + i]], prints[[i, n + i]]) for i, b in enumerate(got["boxes"])]
        out: list[_Worn] = []
        for p in sorted(people, key=lambda p: (not p.clear, -p.best["sheer"])):  # found twice: the clearer one stands for both
            if all(iou(p.box, o.box) < 0.6 for o in out):
                out.append(p)
        return out

    def moments(k: int) -> list[float]:
        """The pictures of a shot that are looked at, the first and the last one included."""
        a, b = shots[k]
        edge = min(0.1, (b - a) / 4)
        times = [round(float(t), 4) for t in np.arange(a + edge, b - 0.05, CLOTHES_STEP)]
        return times + [round(b - edge, 4)] * (b - edge - times[-1] > 0.1)

    with ThreadPoolExecutor(min(AT_ONCE, workers())) as pool:
        found = []
        for n, ((k, (_, t)), people) in enumerate(zip(hints.items(), pool.map(look, [t for _, t in hints.values()])), 1):
            found += [k] if any(p.clear for p in people) else []
            progress("visual", n / len(hints), f"clothes at {t:.1f} s")
        if not found:
            return []
        seen: dict[int, dict[float, list[_Worn]]] = {k: {hints[k][1]: r for r in [look(hints[k][1])]} for k in found}

        def fill(jobs: list[tuple[int, float]], what: str) -> None:
            for n, ((k, t), people) in enumerate(zip(jobs, pool.map(look, [t for _, t in jobs])), 1):
                seen.setdefault(k, {})[t] = people
                progress("visual", n / len(jobs), f"{what} at {t:.1f} s")

        # The scene of a finding, and a few shots beyond: a scene that is cut in two by a close-up counts as two. What is found there goes on from there.
        group = {i: (first, last) for first, last in _scenes(scan) for i in range(first, last + 1)}
        done: set[int] = set()
        while found:
            near = {i for k in found for i in range(max(0, min(k - NEXT, group[k][0])), min(len(shots) - 1, max(k + NEXT, group[k][1])) + 1)
                    if abs(i - k) <= NEXT or max(shots[i][0] - shots[k][1], shots[k][0] - shots[i][1]) <= AROUND} - done  # fmt: skip
            fill([(k, t) for k in sorted(near) for t in sorted({*moments(k)[::2], moments(k)[-1]})], "the scene around it")
            done |= near
            found = [k for k in near if any(evidence.clearly_dressed([p.best for _, p in mine]) for mine in _tracks(seen[k], 5 * CLOTHES_STEP))]
        middle = _middle(suite.concepts.prints(known), [p for looks in seen.values() for ps in looks.values() for p in ps])
        _recognise(seen, middle, 5 * CLOTHES_STEP)
        some = [k for k in sorted(done) if any(p.clear or evidence.sheer_near(p.best) or p.like >= evidence.SAME_DRESS - 0.1 for ps in seen[k].values() for p in ps)]
        fill([(k, t) for k in some for t in moments(k) if t not in seen[k]], "clothes")
        _recognise(seen, middle, 3 * CLOTHES_STEP)
        return [s for part in pool.map(lambda k: _wearing(info, ws, suite, shots[k], seen[k]), some) for s in part]


def _tracks(looks: dict[float, list[_Worn]], hold: float) -> list[list[tuple[float, _Worn]]]:
    """Everybody in a shot, each followed through its pictures. By their looks as well as their place: people who pass each other
    would be mixed up by the place alone, and somebody else would be hidden from then on."""
    tracks: list[list[tuple[float, _Worn]]] = []
    for t in sorted(looks):
        pairs = []
        for n, track in enumerate(tracks):
            at, last = track[-1]
            if t - at <= hold:
                for m, p in enumerate(looks[t]):
                    if (near := iou(last.box, p.box)) >= 0.25:
                        pairs.append((near + (float(last.look @ p.look) if p.look is not None and last.look is not None else 0.0), n, m))
        taken: tuple[set, set] = (set(), set())
        for _, n, m in sorted(pairs, reverse=True):
            if n not in taken[0] and m not in taken[1]:
                taken[0].add(n), taken[1].add(m)
                tracks[n].append((t, looks[t][m]))
        tracks += [[(t, p)] for m, p in enumerate(looks[t]) if m not in taken[1]]
    return tracks


def _middle(film: np.ndarray, people: list[_Worn]) -> np.ndarray:
    """What all pictures have in common. Any two film pictures look alike; what tells people apart is the rest."""
    unit = lambda v: v / np.maximum(1e-6, np.linalg.norm(v, axis=1, keepdims=True))  # noqa: E731
    return (unit(film).mean(axis=0) + unit(np.concatenate([p.prints for p in people])).mean(axis=0)) / 2


def _recognise(seen: dict[int, dict[float, list[_Worn]]], middle: np.ndarray, hold: float) -> None:
    """Compare everybody with the clear findings in the other shots: within one shot even strangers share light and background."""

    def unit(v: np.ndarray) -> np.ndarray:
        d = v / np.maximum(1e-6, np.linalg.norm(v, axis=1, keepdims=True)) - middle
        return d / np.maximum(1e-6, np.linalg.norm(d, axis=1, keepdims=True))

    for p in (p for looks in seen.values() for ps in looks.values() for p in ps):
        p.look = unit(p.prints)[1]
    clear = []
    for k, looks in seen.items():
        sure = [mine for mine in _tracks(looks, hold) if evidence.clearly_dressed([p.best for _, p in mine])]
        clear += [(k, v) for mine in sure for _, p in mine for v, w in zip(unit(p.prints), p.worn) if evidence.sheer(w)]
    for k, looks in seen.items():
        others = np.array([v for at, v in clear if at != k])
        for p in (p for ps in looks.values() for p in ps):
            p.like = float((unit(p.prints) @ others.T).max()) if len(others) else -1.0


def _wearing(info, ws: Workspace, suite: Suite, shot: tuple[float, float], looks: dict[float, list[_Worn]]) -> list[dict]:
    """Everybody in one shot who wears see-through clothes, from the first to the last picture they are in."""
    a, b = shot
    times = sorted(looks)
    who = {(t, p.box): p for t in times for p in looks[t]}

    def there(t: float, box: Box, least: float) -> Box | None:
        def ask() -> list[float] | None:
            f = grab(info, t, 960)
            at = None if f is None else _around_them(suite, f, box, lambda o: iou(o, box) >= least)
            return at and list(map(float, at))

        at = ws.cached("clothes", [CLOTHES_VERSION, "follow", suite.names, round(t, 4), box, *([least] if least != 0.4 else [])], ask)
        return tuple(at) if at else None

    own = [t for t in _tracks(looks, 3 * CLOTHES_STEP) if evidence.dressed([(p.best, p.like) for _, p in t])]
    known: list[list[tuple[float, Box]]] = []
    for t in ([(at, p.box) for at, p in track] for track in own):  # somebody walked past: seen again in the same place a moment later, it is the same person
        before = next((k for k in known if 0 < t[0][0] - k[-1][0] <= AGAIN_THERE and iou(k[-1][1], t[0][1]) >= 0.4), None)
        if before:
            before += t
        else:
            known.append(t)
    # The surest first: what is found of the same person a second time belongs to them.
    rest = sorted(known, key=lambda t: (-sum(who[x].clear or who[x].like >= evidence.SAME_DRESS for x in t), -len(t)))

    def follow(some: list[float], t: float, box: Box, edge: float) -> tuple[list[tuple[float, Box]], float]:
        """The same person in the pictures before or after, where they were not found at first: looked for in that place only, until
        they are gone. Somebody quick is somewhere else after one step, so a miss is tried again in small ones.
        Returns where the finding ends as well: the edge of the shot if they never left."""
        more: list[tuple[float, Box]] = []
        for goal in some:
            met = max((b for track in rest for at, b in track if at == goal), key=lambda b: iou(b, box), default=None)
            if met and iou(met, box) >= 0.4 or (met := there(goal, box, 0.4)):  # they were recognised here themselves: better than any guess
                t, box = goal, met
                more.append((t, box))
                continue
            n = max(1, round(abs(goal - t) / CLOTHES_FINE))
            for between in [round(t + (goal - t) * m / n, 4) for m in range(1, n + 1)]:
                if not (at := there(between, box, 0.25)):
                    return more, between
                t, box = between, at
                more.append((t, box))
        return more, edge

    out = []
    # A few clear looks are enough for as long as this person can be followed: the cloth stays what it is when they turn away.
    while rest:
        track = rest.pop(0)
        mine = [who[x] for x in track]
        before, gone0 = follow([t for t in reversed(times) if t < track[0][0]], *track[0], a)
        after, gone1 = follow([t for t in times if t > track[-1][0]], *track[-1], b)
        track = [*before[::-1], *track, *after]
        at = dict(track)
        rest = [t for t in rest if 2 * sum(x in at and iou(at[x], box) >= 0.4 for x, box in t) < len(t)]
        mine += [who[x] for x in [*before, *after] if x in who]
        if not evidence.dressed([(p.best, p.like) for p in mine], sum(t in looks for t, _ in track)):
            continue
        track = _full_figure(track)
        start = a if gone0 == a else max(a, track[0][0] - CLOTHES_REACH)
        end = b if gone1 == b else min(b, track[-1][0] + CLOTHES_REACH)
        keys = [{"t": round(t, 4), "box": [round(float(v), 4) for v in box]} for t, box in track]
        out.append({"id": f"v-sheer-{track[0][0]:.2f}-{len(out)}", "label": "nudity", "score": SHEER, "modality": "visual", "provider": "local-vision",
                    "start": round(start, 4), "end": round(end, 4),
                    "regions": [{"keyframes": keys, "shape": "ellipse"}], "note": "Clothes that may be see-through",
                    "evidence": {"frames": len(track), "clear": sum(p.clear for p in mine), "like": round(float(np.median([p.like for p in mine])), 2), "certain": False}})  # fmt: skip
    return out


def _full_figure(track: list[tuple[float, Box]]) -> list[tuple[float, Box]]:
    """Head to foot in every picture: where only a part of the person was found, they are as large as just before and after."""
    out = []
    for t, (x, y, w, h) in track:
        near = np.array([b for at, b in track if 0 < abs(at - t) <= 2 * CLOTHES_STEP + 0.05])
        if len(near) and (w < 0.6 * np.median(near[:, 2]) or h < 0.85 * np.median(near[:, 3])):
            left, top, wide, tall = (float(v) for v in np.median(near, axis=0))
            if w < 0.6 * wide:
                x, w = min(x, left), max(x + w, left + wide) - min(x, left)
            y, h = min(y, top), max(y + h, top + tall) - min(y, top)
        out.append((t, (x, y, w, h)))
    return out


def _standing(suite: Suite, f, box: Box) -> Box:
    """The whole person. In enlarged parts of a picture somebody can be cut in two, so strips of full height around them are looked at again."""
    if box[3] >= 0.85:
        return box
    found = _around_them(suite, f, box, lambda o: _inside(box, o) >= 0.7 and o[2] <= 1.6 * box[2])
    return hull([box, found]) if found else box


def _around_them(suite: Suite, f, box: Box, fits: Callable[[Box], bool]) -> Box | None:
    """The best person in a strip of full height around a place where somebody is known to be."""
    x, _, w, _ = box
    find, width = suite.outline or suite.people, f.shape[1]
    for left, right in ((x - 0.8 * w, x + 1.8 * w), (x + w / 2 - 0.28, x + w / 2 + 0.28)):
        a, b = int(max(0.0, left) * width), int(min(1.0, right) * width)
        for _, (p, q, u, v) in find(f[:, a : max(b, a + 8)]):  # the best one comes first
            o = (a / width + p * (b - a) / width, q, u * (b - a) / width, v)
            if fits(o):
                return o
    return None


def _who(f, suite: Suite) -> list[dict]:
    """The larger people in a picture, each seen alone by the second model: it can tell a man without a shirt from a naked woman."""
    if not suite.concepts or not suite.people:
        return []
    boxes = sorted(_distinct([b for _, b in suite.people(f)]), key=lambda b: -b[2] * b[3])[:4]
    boxes = [b for b in boxes if b[2] * b[3] >= 0.02]
    return [{**row, "size": round(float(b[2] * b[3]), 3)} for b, row in zip(boxes, suite.concepts.scores([crop(f, b) for b in boxes]))] if boxes else []


def _shirtless(samples: list[dict], shots: list, groups: list[tuple[int, int]], spots: list[Spot], looked, careful) -> None:
    """Note in the careful looks where a whole scene shows men without a shirt and nobody naked."""
    where = scenes.shot_of(shots, [s.start for s in spots])
    times = [s["t"] for s in samples]
    for first, last in groups:
        mine = [i for i, k in enumerate(where) if first <= k <= last and careful[i]]
        pictures = [[*samples[bisect_left(times, spots[i].start) : bisect_left(times, spots[i].end)], *looked[i]] for i in mine]
        for i, sure in zip(mine, evidence.shirtless([(careful[i], p) for i, p in zip(mine, pictures)])):
            for r in careful[i]:
                r["shirtless"] = sure


def _together(samples: list[dict], shots: list, spots: list[Spot], looked, careful) -> list[dict]:
    """All pictures of the film in order. Inside a spot, every picture gets the verdict of the careful looks around it."""
    rows = [dict(s) for s in samples]
    times = np.array([s["t"] for s in samples])
    for spot, close, levels in zip(spots, looked, careful):
        i, j = np.searchsorted(times, (spot.start - 1e-3, spot.end - 1e-3))
        close = _filled(close)
        mine = [*rows[i:j], *close]
        fast = [raw_score(r, "nudity") for r in mine]
        # Where the fast model saw it clearly, it also knows when it was not there yet. Where it saw nothing at all, it is too dark for it.
        sees = max(fast, default=0.0) >= evidence.rule("nudity").enter
        for r, v in zip(mine, fast):
            verdict = evidence.naked(_around(levels, r["t"]))
            if verdict is not None and not (sees and v < 0.3 * max(fast)):
                r["naked"] = verdict
        rows += close
    return sorted(rows, key=lambda r: r["t"])


def _filled(close: list[dict]) -> list[dict]:
    """The second model saw every other picture of a close look. Its opinion counts for the one after it as well: without it the first model alone would decide."""
    out, last = [], {}
    for r in close:
        own = {k: v for k, v in r.items() if k.startswith("c_")}
        last = own or last
        out.append(dict(r) if own or r.get("flat") else {**r, **last})
    return out


def _around(levels: list[dict], t: float) -> list[dict]:
    """The careful looks just before and just after a moment."""
    k = sum(r["t"] <= t for r in levels)
    return levels[max(0, k - 1) : k + 1]


def _dismissed(spots, looked, careful) -> list[dict]:
    """What the fast model took for nudity and the careful one did not. Kept as a weak finding, so it can be looked up."""
    out = []
    for spot, rows, levels in zip(spots, looked, careful):
        fast = max((raw_score(r, "nudity") for r in rows), default=0.0)
        verdict = evidence.naked(levels)
        if verdict is not None and fast >= evidence.rule("nudity").enter and evidence.settle(fast, verdict) < evidence.rule("nudity").enter:
            # Keep the proposed positions for a reviewer who overturns this verdict.
            # They are not active regions and cannot enlarge another person's mask.
            tracks = link([{"t": r["t"], "boxes": [b[:4] for b in r.get("bare", [])]} for r in rows])
            seeds = [{"keyframes": [{"t": t, "box": list(box)} for t, box in track]} for track in tracks]
            out.append({"id": f"v-bare-{spot.start:.2f}", "label": "nudity", "start": round(spot.start, 4), "end": round(spot.end, 4), "score": 0.3, "modality": "visual",
                        "provider": "local-vision", "note": "Bare skin, but not nudity according to the careful model",
                        "evidence": {"fast": round(fast, 3), "careful": round(verdict, 3), "review_regions": seeds}})  # fmt: skip
    return out


def confirmed(
    info: MediaInfo, ws: Workspace, scan: dict, suite: Suite, progress: Progress = no_progress, known: Callable[[Spot], list[dict] | None] = lambda spot: None
) -> list[dict]:
    """The first pass alone, with the careful model's verdict where it suspects nudity. For the check of a finished film.

    `known`: the careful looks at a spot that shows the same pictures as the source, or None.
    """
    step = scan["step"] / float(ws.frames().fps)
    samples = labelled(scan["samples"], suite)
    spots = [s for s in suspicious(samples, scan["shots"], step) if s.labels & {"nudity", "sex"}]
    nothing: list[list[dict]] = [[] for _ in spots]
    old = [known(s) for s in spots]
    new = iter(_careful(info, ws, suite, [s for s, k in zip(spots, old) if k is None], nothing, samples, progress))
    careful = [next(new) if k is None else k for k in old]
    _shirtless(samples, scan["shots"], _scenes(scan), spots, nothing, careful)
    return _together(samples, scan["shots"], spots, nothing, careful)


def explicit_scenes(scan: dict, rows: list[dict]) -> list[dict]:
    """Explicit scenes, from pictures that were already judged."""
    return sequences(_judged(rows, scan["shots"]), _scenes(scan))


def _scenes(scan: dict) -> list[tuple[int, int]]:
    regular = [s for s in scan["samples"] if not s.get("extra")]  # extra samples (stagger.py) do not move the borders of scenes
    return scenes.scenes(scan["shots"], scenes.looks(regular, scan["shots"]))


def _judged(rows: list[dict], shots: list) -> list[Shot]:
    """How naked and how sexual every shot is, for the scenes."""
    where = scenes.shot_of(shots, [r["t"] for r in rows])
    out = []
    for k, (a, b) in enumerate(shots):
        mine = [rows[i] for i in np.flatnonzero(where == k)]
        out.append(Shot(a, b, evidence.typical([raw_score(r, "nudity") for r in mine]), evidence.typical([raw_score(r, "sex") for r in mine if "sex" in r or "c_sex" in r])))
    return out


# --- from scores to signals ---


def ranges(samples: list[dict], rule: Rule, shots: list, span: float) -> list[tuple[float, float, list[float]]]:
    """Runs of samples above the thresholds, not crossing shots, widened by the time to the neighbouring sample (at most span)."""
    out: list[tuple[float, float, list[float]]] = []
    edges = np.array([s for s, _ in shots])
    run: list[tuple[float, float]] = []
    where, before, start, gone = -1, -1e9, 0.0, 1e9  # gone: the first sample without it after the last one with it

    def close(after: float) -> None:
        if run and max(v for _, v in run) >= rule.enter:
            a, b = shots[where]
            out.append((max(a, start), min(b, run[-1][0] + min(span, max(0.0, after - run[-1][0]))), [v for _, v in run]))
        run.clear()

    for s in samples:
        k = int(np.searchsorted(edges, s["t"] + 1e-6, side="right") - 1)
        v = raw_score(s, rule.label)
        if k != where:
            close(gone)
            where, gone = k, 1e9
        elif v < rule.stay:
            gone = min(gone, s["t"])
        if run and s["t"] - run[-1][0] > rule.hold and gone < 1e9:
            close(gone)
        if v >= rule.stay:
            gone = 1e9
            if not run:
                start = s["t"] - min(span, s["t"] - before)
            run.append((s["t"], v))
        before = s["t"]
    close(gone)
    return out


def _whole(box: Box, t: float, people: list[tuple[float, list[Box]]]) -> Box:
    """The whole person a naked part belongs to. A detector that sees only the upper half in one picture saw all of them just before or after."""
    for _, boxes in sorted((abs(at - t), found) for at, found in people if abs(at - t) <= BODY):
        around = [p for p in boxes if _inside(box, p) >= 0.8 or iou(box, p) >= 0.6]
        if around:
            return hull([box, min(around, key=lambda p: p[2] * p[3])])
    return box


def _inside(a: Box, b: Box) -> float:
    """Share of a that lies in b."""
    return overlap((a[0], a[0] + a[2]), (b[0], b[0] + b[2])) * overlap((a[1], a[1] + a[3]), (b[1], b[1] + b[3])) / max(1e-9, a[2] * a[3])


def _places(rule: Rule, row: dict) -> list[Box]:
    """Where in one picture the finding is. Empty: not known."""
    if rule.label == "nudity":
        return [tuple(b[:4]) for b in row.get("bare", [])]
    if rule.label == "gore":
        return _joined([(tuple(b[:4]), b[4]) for b in row.get("wounds", [])])
    people = [tuple(p) for p in row.get("people", [])]
    if rule.label in ("kissing", "intimacy") and raw_score(row, rule.label) >= rule.stay and people:
        share = 0.55 if rule.label == "kissing" else 1.0  # heads and shoulders for a kiss
        return [hull((x, y, w, h * share) for x, y, w, h in _closest_pair(people))]
    return []


def _joined(hits: list[tuple[Box, float]]) -> list[Box]:
    """Overlapping tiles as one area each. The small ones are used where there are any: they are more exact."""
    if not hits:
        return []
    best = max(s for _, s in hits)
    keep = [b for b, s in hits if s >= 0.7 * best]
    small = [b for b in keep if b[2] < 0.5]
    keep = small or keep
    areas: list[Box] = []
    for b in keep:
        touching = [a for a in areas if overlap((a[0], a[0] + a[2]), (b[0], b[0] + b[2])) > 0 and overlap((a[1], a[1] + a[3]), (b[1], b[1] + b[3])) > 0]
        areas = [a for a in areas if a not in touching] + [hull([b, *touching])]
    return areas if sum(a[2] * a[3] for a in areas) <= 0.6 else []  # almost everything: hide the whole picture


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


def _signals(rule: Rule, a: float, b: float, rows: list[dict], shots: list) -> list[dict]:
    """One signal per person or place, plus one for the time in which something is there and nobody knows where."""
    mine = [{"t": r["t"], "v": raw_score(r, rule.label), "boxes": _places(rule, r), "dt": r.get("dt", 0.25), "seen": "dt" in r,
             "naked": r.get("naked"), "wounds": bool(r.get("wounds")), "after": r.get("aftermath", False)} for r in rows if a - 1e-3 <= r["t"] <= b]  # fmt: skip
    if not mine:
        return []
    if rule.label == "nudity":
        first, last = next(((x, y) for x, y in shots if x - 1e-3 <= mine[0]["t"] < y), (a, b))
        near = [r for r in rows if max(first - 1e-3, a - BODY) <= r["t"] < min(last, b + BODY)]
        people = [(r["t"], [tuple(p) for p in r["people"]]) for r in near if r.get("people")]
        exact = {r["t"] for r in near if r.get("exposed")}  # a detector for body parts gave these places: they are meant to be small
        for r in mine:
            if r["t"] not in exact:
                r["boxes"] = _distinct([_whole(box, r["t"], people) for box in r["boxes"]])
    wounds = [r for r in mine if r["wounds"]] if rule.label == "gore" else []
    if sum(not r["boxes"] for r in wounds) * 2 >= len(wounds) > 0:  # in most pictures it is everywhere: hide all of it, no switching back and forth
        for r in mine:
            r["boxes"] = []
    hot = [r for r in mine if r["v"] >= rule.stay or r["boxes"]]
    # Only a carried score extends time without diluting the blow. A real score
    # numerically equal to LEFT remains evidence, including for other providers.
    votes = [r["v"] for r in hot if not (rule.label == "gore" and r["after"] and r["v"] == evidence.LEFT)]
    score = confidence(rule, votes or [r["v"] for r in hot])
    peak = max(r["v"] for r in hot)
    base = {
        "label": rule.label, "score": score, "modality": "visual", "provider": "local-vision",
        "evidence": {"raw_peak": round(peak, 3), "frames": len(hot), "certain": evidence.certain(rule.label, peak, [r["naked"] for r in hot])},
    }  # fmt: skip
    dt = max(r["dt"] for r in mine)
    out, located = [], []
    step = dt * 2 if rule.label == "gore" else dt  # wounds are searched in every other picture
    for t in link([r for r in mine if r["seen"]], max(0.7, rule.hold)):
        t0, t1 = max(a, t[0][0] - step), min(b, t[-1][0] + step)
        located.append((t0, t1))
        keys = [{"t": round(x, 4), "box": [round(float(v), 4) for v in box]} for x, box in t]
        out.append({**base, "start": round(t0, 4), "end": round(t1, 4), "regions": [{"keyframes": keys, "shape": "ellipse"}]})
    # Pictures that score high while nobody is located: the planner hides the whole picture there.
    covered = merge(located, gap=step)
    # Once a wound was seen clearly, keep its weaker trailing frames too.
    threshold = rule.stay if rule.label == "gore" else rule.enter
    blind = [(r["t"] - r["dt"] / 2, r["t"] + r["dt"] / 2) for r in hot if a <= r["t"] < b and r["v"] >= threshold and not any(s <= r["t"] <= e for s, e in covered)]
    if rule.hold and (known := merge([*located, *blind])):  # in the pauses in between it is still there, and the place is not known
        blind += [(x, y) for (_, x), (y, _) in zip(known, known[1:])]
    for s, e in merge(blind, gap=2 * dt) or ([] if located else [(a, b)]):
        out.append({**base, "start": round(max(a, s), 4), "end": round(min(b, e), 4)})
    for n, s in enumerate(out):
        s["id"] = f"v-{rule.label}-{s['start']:.2f}-{n}"
    return [s for s in out if s["end"] > s["start"]]
