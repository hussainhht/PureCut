"""What was done with a video so far: every render with its edit list and its exact time map.

A job is a working folder. Rendering again adds a version and never replaces the record of an
earlier one, so versions can be compared. A small list in the PureCut home folder remembers
where the working folders are.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .. import __version__
from .models import home
from .resolve import RenderPlan
from .timeline import CardItem, Timeline
from .workspace import Workspace, read_json, stable_hash, write_json

SKIP = {"node_modules", ".git", ".venv", "venv", "chunks", "cache", "scan", "audio", "__pycache__", "verify"}


def time_map(timeline: Timeline) -> list[dict]:
    """The output from beginning to end: which source range, or which story card, is on screen when.

    `out` ranges follow each other without a gap. `src` is None for a card; `at` is then the source
    time where the removed range begins.
    """
    rows = []
    for item, start in zip(timeline.items, timeline.starts):
        out = [round(start, 5), round(start + item.duration, 5)]
        if isinstance(item, CardItem):
            rows.append({"kind": "card", "out": out, "src": None, "at": round(item.at, 5), "decision": item.decision, "text": item.text, "language": item.language,
                         "dialogue": list(item.audio) if item.audio else None})  # fmt: skip
        else:
            rows.append({"kind": "source", "out": out, "src": [round(item.start, 5), round(item.end, 5)]})
    return rows


def record_render(ws: Workspace, edl: dict, plan: RenderPlan, render: dict, *, version: str = __version__) -> dict:
    """Add a version to the history of this job. The edit list is copied: edl.json moves on."""
    folder = ws.path("renders", "x").parent
    known = [r["id"] for r in renders(ws.dir)]
    k = 1 + max((int(i[1:]) for i in known), default=0)
    row = {
        "id": f"r{k:03d}",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purecut": version,
        "policy": edl["policy"],
        "output": render["output"],
        "output_fingerprint": render.get("output_fingerprint"),
        "edl_hash": stable_hash(edl, 64),
        "sidecars": render.get("sidecars", []),
        "duration": round(plan.timeline.duration, 5),
        "source_duration": round(plan.timeline.source_end or plan.timeline.duration, 5),
        "map": time_map(plan.timeline),
        "removed": [[round(a, 5), round(b, 5)] for a, b in plan.removed],
        "edl": f"renders/r{k:03d}.edl.json",
    }
    write_json(folder / f"r{k:03d}.edl.json", edl)
    write_json(folder / f"r{k:03d}.json", row)
    remember(ws.dir)
    return row


def renders(folder: Path) -> list[dict]:
    """Oldest first."""
    return [read_json(p) for p in sorted((Path(folder) / "renders").glob("r[0-9]*.json")) if not p.name.endswith(".edl.json")]


def remember(folder: Path) -> None:
    path = home() / "jobs.json"
    known = _remembered()
    if str(folder.resolve()) not in known:
        write_json(path, {"folders": [*known, str(folder.resolve())]})


def _remembered() -> list[str]:
    try:
        return [str(f) for f in read_json(home() / "jobs.json")["folders"]]
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return []


def discover(roots: Iterable[Path] = (), depth: int = 4) -> list[Path]:
    """Working folders with an edit list: the remembered ones, and those below the given folders."""
    found = {Path(f) for f in _remembered()}
    for root in roots:
        root = Path(root).resolve()
        for at, names, files in os.walk(root):
            if "edl.json" in files and Path(at).name != "renders":
                found.add(Path(at))
                names.clear()
                continue
            deep = len(Path(at).relative_to(root).parts) >= depth
            names[:] = [] if deep else [n for n in names if n not in SKIP]
    return sorted((f for f in found if (f / "edl.json").is_file()), key=lambda f: -(f / "edl.json").stat().st_mtime)
