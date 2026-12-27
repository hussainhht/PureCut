"""Two edited copies of the same film: how their clocks fit together, and what one treats differently from the other.

The copies may come from different files of the film. Their scene changes then tell how far the files are apart: they are
known from the analysis, so nothing has to be read again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core import edl as edlmod
from ..core.workspace import read_json
from .detail import history, seam, to_output

SHOWN, AREA, HIDDEN, REMOVED = range(4)
PICTURE = ("Shown", "Area blurred", "Picture hidden", "Removed")
SOUND = ("Sound kept", "Sound muted")
SAME_FILM = 0.8  # part of the scene changes that have to be in both files
APART = 120.0  # seconds: a longer intro than this is not looked for
JITTER = 0.4  # shorter differences are the edges of the same edit


def offset(ours: list[float], theirs: list[float]) -> tuple[float, float] | None:
    """(seconds to add to our time to get theirs, part of the scene changes that agree). None: another film, or another speed."""
    a, b = np.unique(np.asarray(ours, dtype=float)), np.unique(np.asarray(theirs, dtype=float))
    if min(len(a), len(b)) < 8:
        return None
    apart = (b[None, :] - a[:, None]).ravel()
    apart = apart[np.abs(apart) <= APART]
    if not len(apart):
        return None
    votes, edges = np.histogram(apart, bins=np.arange(-APART - 0.05, APART + 0.1, 0.05))
    k = int((votes[:-1] + votes[1:]).argmax())
    best = float(np.median(apart[(apart >= edges[k]) & (apart <= edges[k + 2])]))
    here = a[(a + best >= b[0] - 0.1) & (a + best <= b[-1] + 0.1)]
    if len(here) < 8:
        return None
    i = np.clip(np.searchsorted(b, here + best), 1, len(b) - 1)
    near = np.minimum(np.abs(b[i] - here - best), np.abs(b[i - 1] - here - best))
    share = float((near <= 0.1).mean())
    return (round(best, 3), round(share, 3)) if share >= SAME_FILM else None


def others(folder: Path, render: str | None, folders: list[Path]) -> list[dict]:
    """Every other finished copy of the same film: earlier versions of this job, and copies made from another file of it."""
    out = []
    for other in dict.fromkeys([Path(folder), *map(Path, folders)]):
        try:
            versions = history(other)
            apart = _apart(Path(folder), other)
        except (OSError, KeyError, ValueError):
            continue
        for v in versions if apart else []:
            if (other == Path(folder) and v["id"] == render) or not Path(v["output"]).is_file():
                continue
            out.append({"folder": other, "render": v["id"], "name": Path(v["output"]).stem, "created": v["created"], "offset": apart[0], "agreement": apart[1]})
    return sorted(out, key=lambda c: c["created"], reverse=True)


def _apart(ours: Path, theirs: Path) -> tuple[float, float] | None:
    if ours.resolve() == theirs.resolve():
        return 0.0, 1.0
    if read_json(ours / "edl.json")["source"].get("fingerprint") == read_json(theirs / "edl.json")["source"].get("fingerprint"):
        return 0.0, 1.0
    files = [f / "shots.json" for f in (ours, theirs)]
    return offset(*map(_shots, files)) if all(f.is_file() for f in files) else None


def _shots(path: Path) -> list[float]:
    d = read_json(path)
    return [s if isinstance(s, (int, float)) else s[0] for s in (d.get("shots", []) if isinstance(d, dict) else d)]


def comparison(folder: Path, render: str | None, other: Path, other_render: str) -> dict:
    """The earlier copy on the clock of this job's original, and every place where the two copies differ."""
    apart = _apart(Path(folder), Path(other))
    version = next((v for v in history(other) if v["id"] == other_render), None)
    if apart is None or version is None:
        raise LookupError("This is not a copy of the same film")
    mine = next((v for v in history(folder) if v["id"] == render), None)
    if mine is None:
        raise LookupError(f"Unknown render: {render}")
    by = apart[0]
    before, now = read_json(Path(other) / version["edl"]), read_json(Path(folder) / mine["edl"])
    rows = [{**r, "src": [round(t - by, 5) for t in r["src"]]} if r["src"] else {**r, "at": round(r["at"] - by, 5)} for r in version["map"]]
    return {
        "render": version["id"], "name": Path(version["output"]).stem, "created": version["created"], "duration": version["duration"], "offset": by,
        "agreement": apart[1], "map": rows, "removed": [{"src": [round(a - by, 5), round(b - by, 5)], "out_at": seam(version["map"], [a, b]), "edits": []} for a, b in version["removed"]],
        "changes": changes(before, now, mine["map"], by),
    }  # fmt: skip


def changes(before: dict, now: dict, rows: list[dict], by: float = 0.0) -> list[dict]:
    """Every stretch of the original that the two edit lists treat differently. Neighbouring pieces with the same result are one change."""
    out = []
    was, is_ = _treatment(before, by), _treatment(now, 0.0)
    for kind, names in (("picture", PICTURE), ("sound", SOUND)):
        pieces = []
        for a, b, x, y in _side_by_side(was[kind], is_[kind]):
            if kind == "sound" and _level(is_["picture"] + was["picture"], (a + b) / 2) == REMOVED:
                continue  # it went, or goes, together with the picture
            last = pieces[-1] if pieces else None
            if x == y:
                continue
            if last and last["now"] == y and a - last["end"] <= 1.0:
                last["end"] = b
            else:
                last = {"start": a, "end": b, "now": y, "was": {}}
                pieces.append(last)
            last["was"][x] = last["was"].get(x, 0.0) + b - a
        for p in pieces:
            seconds = sum(p["was"].values())
            if seconds < JITTER:
                continue
            old = max(p["was"], key=p["was"].get)
            src = [round(p["start"], 3), round(p["end"], 3)]
            out.append({
                "src": src, "out": to_output(rows, *src), "part": kind, "before": names[old], "now": names[p["now"]], "stricter": p["now"] > old, "seconds": round(seconds, 2),
                "mix": [{"what": names[x], "seconds": round(s, 2)} for x, s in sorted(p["was"].items(), key=lambda w: -w[1])],
                "edits": [d["id"] for d in now["decisions"] if d["status"] in edlmod.ACTIVE and d["start"] < src[1] and d["end"] > src[0]],
            })  # fmt: skip
    out.sort(key=lambda c: c["src"])
    return [{"id": f"n{k:03d}", **c} for k, c in enumerate(out, 1)]


def _treatment(edl: dict, by: float) -> dict[str, list[tuple[float, float, int]]]:
    """(start, end, how strongly) for picture and sound, on our clock. They may overlap: the strongest counts."""
    picture, sound = [], []
    for d in edl["decisions"]:
        if d["status"] not in edlmod.ACTIVE:
            continue
        whole = (d["start"] - by, d["end"] - by)
        for a in d["actions"]:
            if a["type"] == "remove_segment":
                picture.append((*whole, REMOVED))
            elif a["type"] == "blur_full":
                picture.append((*whole, HIDDEN))
            elif a["type"] == "blur_region":
                picture += [(max(whole[0], r.get("start", d["start"]) - by), min(whole[1], r.get("end", d["end"]) - by), AREA) for r in a["regions"]]
            elif a["type"] == "mute_audio":
                sound += [(x - by, y - by, 1) for x, y in a.get("ranges") or [(d["start"], d["end"])]]
    return {"picture": picture, "sound": sound}


def _level(spans: list[tuple[float, float, int]], t: float) -> int:
    return max((v for a, b, v in spans if a <= t < b), default=0)


def _side_by_side(was: list, is_: list) -> list[tuple[float, float, int, int]]:
    """Both treatments between any two neighbouring edges. Slivers are left out, so that a slightly longer blur is no news."""
    edges = sorted({t for a, b, _ in [*was, *is_] for t in (a, b)})
    joined: list[list] = []
    for a, b in zip(edges, edges[1:]):
        x, y = _level(was, (a + b) / 2), _level(is_, (a + b) / 2)
        if joined and joined[-1][2:] == [x, y]:
            joined[-1][1] = b
        elif b - a > 1e-6:
            joined.append([a, b, x, y])
    return [tuple(j) for j in joined if j[1] - j[0] >= JITTER or j[2] == j[3]]
