"""One job as the review page needs it: both videos, the time map between them, and every edit on both clocks."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

from ..core import edl as edlmod
from ..core.jobs import record_render, renders
from ..core.resolve import build_plan
from ..core.policy import load_policy
from ..core.workspace import read_json
from ..report import describe

TRACKS = (  # id, name on the timeline, what it holds
    ("removal", "Scenes removed", "Explicit or unnecessary scenes that are not in the copy"),
    ("nudity", "Nudity", "Areas or pictures hidden because of nudity"),
    ("intimacy", "Kissing and intimacy", "Blurred intimate moments and their sound"),
    ("violence", "Graphic violence", "Wounds and gore that are hidden"),
    ("profanity", "Profanity", "Words that were muted or beeped"),
    ("subtitles", "Subtitles", "Subtitle lines that were masked"),
    ("cards", "Story cards", "Text shown in place of a removed scene"),
    ("uncertain", "Uncertain", "Not confirmed, not applied, or seen too weakly to act on"),
)
BY_RULE = {"R1": "removal", "R2": "intimacy", "R3": "nudity", "R4": "nudity", "R5": "violence", "R6": "profanity"}
MODELS = {
    "visual:local-vision": "Local picture models",
    "visual:local-violence": "Local violence models",
    "visual:local-scenes": "Scene analysis",
    "visual:verify": "Second look at the copy",
    "manual:unknown": "Entered by hand",
}


def job_id(folder: Path) -> str:
    return hashlib.sha256(os.path.normcase(str(Path(folder).resolve())).encode()).hexdigest()[:12]


def history(folder: Path) -> list[dict]:
    """The versions of a job. Work from before versions were recorded is added from its last render."""
    known = renders(folder)
    old = Path(folder) / "render.json"
    if known or not old.is_file() or not (Path(folder) / "edl.json").is_file():
        return known
    from ..pipeline import open_video

    record, edl = read_json(old), read_json(Path(folder) / "edl.json")
    if not Path(edl["source"]["path"]).is_file():
        return []
    info, ws = open_video(edl["source"]["path"], Path(folder).parent)
    if ws.dir.resolve() != Path(folder).resolve():
        return []
    plan = build_plan(edl, info, ws.frames(), load_policy())
    return [record_render(ws, edl, plan, record, version="earlier")]


def to_output(rows: list[dict], start: float, end: float) -> list[list[float]]:
    """Where a source range is in the copy. Empty: it was removed."""
    out: list[list[float]] = []
    for r in rows:
        if r["src"] is None:
            continue
        a, b = max(start, r["src"][0]), min(end, r["src"][1])
        if b - a > 1e-6:
            x, y = r["out"][0] + a - r["src"][0], r["out"][0] + b - r["src"][0]
            if out and abs(out[-1][1] - x) < 1e-4:
                out[-1][1] = round(y, 5)
            else:
                out.append([round(x, 5), round(y, 5)])
    return out


def job_detail(folder: Path, render: str | None = None) -> dict:
    """Everything but the pictures. Without a render, the last one."""
    folder = Path(folder)
    versions = history(folder)
    chosen = next((v for v in versions if v["id"] == render), versions[-1] if versions else None)
    edl = read_json(folder / chosen["edl"]) if chosen else read_json(folder / "edl.json")
    length = edl["source"]["duration"]
    rows = chosen["map"] if chosen else [{"kind": "source", "out": [0.0, length], "src": [0.0, length]}]
    shots = read_json(folder / "shots.json") if (folder / "shots.json").is_file() else []
    edits = [_edit(d, rows) for d in edl["decisions"]]
    return {
        "id": job_id(folder),
        "title": Path(edl["source"]["path"]).stem,
        "source": {k: edl["source"].get(k) for k in ("duration", "fps", "width", "height", "fingerprint")} | {"name": Path(edl["source"]["path"]).name},
        "output": {"duration": chosen["duration"], "name": Path(chosen["output"]).name} if chosen else None,
        "render": chosen["id"] if chosen else None,
        "renders": [{"id": v["id"], "created": v["created"], "purecut": v["purecut"], "name": Path(v["output"]).name, "exists": Path(v["output"]).is_file(),
                     "duration": v["duration"]} for v in versions],
        "policy": edl["policy"],
        "map": rows,
        "removed": [{"src": r, "out_at": seam(rows, r), "edits": [e["id"] for e in edits if e["applied"] and e["track"] == "removal" and e["src"][0] < r[1] and e["src"][1] > r[0]],
                     "card": next((c["text"] for c in rows if c["kind"] == "card" and r[0] - 0.05 <= c["at"] <= r[1]), None)} for r in (chosen or {}).get("removed", [])],
        "tracks": [{"id": i, "name": n, "about": t} for i, n, t in TRACKS],
        "edits": edits,
        "candidates": _candidates(edl, rows),
        "shots": [round(s if isinstance(s, (int, float)) else s[0], 3) for s in (shots.get("shots", []) if isinstance(shots, dict) else shots)],
    }  # fmt: skip


def regions(folder: Path, render: str | None, edit: str) -> list[dict]:
    """The moving areas of one edit, for drawing them over the picture. Times are source times."""
    chosen = next((v for v in history(folder) if v["id"] == render), None)
    edl = read_json(Path(folder) / (chosen["edl"] if chosen else "edl.json"))
    d = next((d for d in edl["decisions"] if d["id"] == edit), None)
    out = []
    for a in d["actions"] if d else []:
        for r in a.get("regions", []):
            keys = r["keyframes"]
            step = max(1, len(keys) // 400)
            out.append({"shape": r.get("shape", "ellipse"), "start": r.get("start", d["start"]), "end": r.get("end", d["end"]),
                        "keyframes": [[k["t"], *k["box"]] for k in [*keys[::step], keys[-1]]]})  # fmt: skip
    return out


def frame_times(folder: Path, around: float, count: int = 120) -> list[float]:
    """Exact times of the pictures of the original near a moment, for stepping one picture at a time."""
    table = _frames(str(Path(folder).resolve()))
    count = max(2, min(600, count))
    first = max(0, min(len(table) - count, table.index_shown_at(around) - count // 2))
    return [round(table.time(i), 5) for i in range(first, min(len(table), first + count))]


@lru_cache(maxsize=4)
def _frames(folder: str):
    from ..pipeline import open_video

    return open_video(read_json(Path(folder) / "edl.json")["source"]["path"], Path(folder).parent)[1].frames()


def seam(rows: list[dict], removed: list[float]) -> float:
    """Output time where the removed range would be: the start of its card, or the cut itself."""
    for r in rows:
        if (r["src"] or [r.get("at", 0.0)])[0] >= removed[0] - 0.05:
            return r["out"][0]
    return rows[-1]["out"][1]


def _edit(d: dict, rows: list[dict]) -> dict:
    kinds = {a["type"] for a in d["actions"]}
    applied = d["status"] in edlmod.ACTIVE
    main = "removal" if "remove_segment" in kinds else BY_RULE.get(d["policy_rule"], "nudity")
    if d["policy_rule"] == "R1" and "remove_segment" not in kinds:
        main = "intimacy"  # hidden for now, not cut
    if kinds == {"mask_subtitle"}:
        main = "subtitles"
    tracks = [main] + (["subtitles"] if "mask_subtitle" in kinds and main != "subtitles" else [])
    if not applied or d["requires_review"]:
        tracks = [*tracks, "uncertain"] if applied else ["uncertain"]
    review = d.get("review", {})
    card = d.get("story", {}).get("card") if "remove_segment" in kinds else None
    return {
        "id": d["id"], "track": tracks[0], "tracks": tracks, "category": d["category"], "rule": d["policy_rule"], "title": d["reason"].split(": ")[0].split(" ", 1)[-1],
        "actions": [{"type": a["type"], **({"mode": a["mode"]} if "mode" in a else {})} for a in d["actions"]], "action": describe(d),
        "src": [d["start"], d["end"]], "out": to_output(rows, d["start"], d["end"]), "duration": round(d["end"] - d["start"], 3),
        "confidence": d["confidence"], "detectors": [MODELS.get(s, s.split(":", 1)[-1]) for s in d["evidence"].get("sources", [])] or [_ear(d)],
        "word": d["evidence"].get("masked"), "applied": applied, "status": d["status"], "requires_review": d["requires_review"],
        "why": _why(d), "open": review.get("reasons", []), "decided_by": review.get("resolved_by"), "note": review.get("note"),
        "card": card["text"] if card else None, "has_regions": any(a.get("regions") for a in d["actions"]),
    }  # fmt: skip


def _ear(d: dict) -> str:
    return "Subtitle text" if {a["type"] for a in d["actions"]} == {"mask_subtitle"} else "Speech recognition"


WHAT = {"nudity": "Nudity", "explicit_sex": "An explicit scene", "intimate_scene": "Kissing or intimacy", "gore": "Graphic violence", "profanity": "Profanity",
        "background_sensitive": "A sensitive object in the background"}  # fmt: skip


def _why(d: dict) -> str:
    what = d["evidence"].get("masked") or WHAT.get(d["category"], d["category"].replace("_", " "))
    sure = "clearly" if d["confidence"] >= 0.8 else "probably" if d["confidence"] >= 0.6 else "possibly"
    seen = "heard" if d["category"] == "profanity" and "mask_subtitle" not in {d["actions"][0]["type"]} else "seen"
    state = {"approved": "", "provisional": " It is hidden to be safe until someone decides.", "pending": " Nothing was changed yet: it waits for a decision.",
             "rejected": " It was judged harmless and left alone."}.get(d["status"], "")  # fmt: skip
    notes = d["evidence"].get("notes")
    return f"{what} was {sure} {seen} here (confidence {d['confidence']:.0%}).{state}" + (f" {notes[0]}" if notes else "")


def _candidates(edl: dict, rows: list[dict]) -> list[dict]:
    """What the detectors noticed and nobody acted on: the first places to look for something missed."""
    out = []
    for n, x in enumerate((x for x in edl["notes"] if x["kind"] == "below_threshold"), 1):
        out.append({"id": f"c{n:04d}", "label": x["label"], "src": [x["start"], x["end"]], "out": to_output(rows, x["start"], x["end"]), "score": x["score"], "why": x["text"]})
    return out
