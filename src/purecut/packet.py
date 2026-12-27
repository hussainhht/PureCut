"""Material for a reviewer who can look at pictures: an AI agent with vision, or a person.

Contact sheets show the suspicious moments closely and the rest of the film sparsely. The
reviewer answers with a signals document; the policy engine does the rest.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .adapters.ffmpeg.frames import fit, grab, write_jpeg
from .core.lexicon import get_lexicon
from .core.media import MediaInfo
from .core.policy import Policy
from .core.proc import Progress, no_progress
from .core.workspace import Workspace, read_json, write_json

CELL = 400
GRID = (4, 4)  # columns, rows


def clock(t: float) -> str:
    return f"{int(t // 3600)}:{int(t // 60 % 60):02d}:{t % 60:05.2f}"


def moments(edl: dict, shots: list, duration: float, every: float) -> list[dict]:
    """What to show: up to eight pictures per picture-based finding, then one per shot or interval."""
    out = []
    for d in edl["decisions"]:
        if d.get("policy_rule") == "R6":
            continue
        a, b = d["start"], d["end"]
        n = int(np.clip((b - a) / 0.75, 3, 8))
        out += [{"t": round(a + (b - a) * (k + 0.5) / n, 3), "for": d["id"], "why": d["category"]} for k in range(n)]
    times = np.array(sorted(m["t"] for m in out) or [-1e9])
    for a, b in shots:
        n = max(1, round((b - a) / every))
        for k in range(n):
            t = a + (b - a) * (k + 0.5) / n
            if b - a >= 0.4 and np.abs(times - t).min() > 0.4 * every:
                out.append({"t": round(t, 3), "for": "overview", "why": "overview"})
    return sorted((m for m in out if m["t"] < duration), key=lambda m: (m["for"] == "overview", m["t"]))


def build_packet(
    info: MediaInfo, ws: Workspace, policy: Policy, edl: dict, *, every: float = 10.0, only_findings: bool = False,
    progress: Progress = no_progress,
) -> Path:  # fmt: skip
    folder = ws.path("review", "x").parent
    for old in folder.glob("sheet-*.jpg"):
        old.unlink()
    shots = read_json(ws.path("shots.json"))
    todo = moments(edl, shots, info.duration, every)
    if only_findings:
        todo = [m for m in todo if m["for"] != "overview"]
    per = GRID[0] * GRID[1]
    sheets = []
    for n in range(0, len(todo), per):
        part = todo[n : n + per]
        if n and part[0]["for"] == "overview" and todo[n - 1]["for"] != "overview":
            pass  # findings and overview may share one sheet; the labels tell them apart
        name = f"sheet-{n // per + 1:03d}.jpg"
        _sheet(info, part, folder / name)
        sheets.append({"file": name, "cells": [{"cell": k + 1, **m, "time": clock(m["t"])} for k, m in enumerate(part)]})
        progress("packet", min(1.0, (n + per) / len(todo)), name)
    mask = get_lexicon(policy.languages).mask
    findings = [
        {"id": d["id"], "start": d["start"], "end": d["end"], "category": d["category"], "confidence": d["confidence"], "status": d["status"],
         "actions": [a["type"] for a in d["actions"]], "why": d.get("review", {}).get("reasons", []), **({"story": d["story"]} if "story" in d else {})}
        for d in edl["decisions"]
    ]  # fmt: skip
    write_json(folder / "packet.json", {"video": Path(info.path).name, "duration": info.duration, "sheets": sheets, "findings": findings})
    write_json(folder / "answer.template.json", {
        "version": "1.0", "source": {"provider": "agent", "reviewer": "name of the model or person"},
        "reviewed": [{"start": 0, "end": round(info.duration, 2)}], "story_cards": [], "profanity_terms": [], "signals": [],
    })  # fmt: skip
    (folder / "README.md").write_text(_guide(info, policy, len(sheets), mask), encoding="utf-8")
    return folder


def _sheet(info: MediaInfo, cells: list[dict], path: Path) -> None:
    w, h = fit(info, CELL)
    bar = 26
    cols = GRID[0]
    rows = (len(cells) + cols - 1) // cols
    img = np.full((rows * (h + bar), cols * w, 3), 24, np.uint8)
    for k, c in enumerate(cells):
        x, y = k % cols * w, k // cols * (h + bar)
        f = grab(info, c["t"], CELL)
        if f is not None:
            img[y + bar : y + bar + f.shape[0], x : x + f.shape[1]] = f
        label = f"{k + 1}  {clock(c['t'])}  {c['for']} {c['why'] if c['for'] != 'overview' else ''}"
        cv2.putText(img, label, (x + 5, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 230, 120), 1, cv2.LINE_AA)
    write_jpeg(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 82)


def save_frame(info: MediaInfo, t: float, path: Path, *, width: int = 1280, grid: bool = True) -> Path:
    """One large picture. The grid makes it easy to read off box coordinates as fractions."""
    f = grab(info, t, width)
    if f is None:
        raise ValueError(f"No picture at {t:.2f} s")
    img = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
    if grid:
        h, w = img.shape[:2]
        for k in range(1, 10):
            for p, q in (((k * w // 10, 0), (k * w // 10, h)), ((0, k * h // 10), (w, k * h // 10))):
                cv2.line(img, p, q, (90, 255, 255), 1)
            for text, at in ((f".{k}", (k * w // 10 + 3, 14)), (f".{k}", (3, k * h // 10 - 3))):
                cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 255, 255), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jpeg(path, img, 88)
    return path


def _guide(info: MediaInfo, policy: Policy, sheets: int, mask) -> str:
    rules = "\n".join(f"- {r['id']} {r['title']}: {', '.join(r['labels'])}" for r in policy.rules)
    example = {
        "label": "kissing", "start": 1201.5, "end": 1208.0, "score": 0.95, "modality": "agent", "note": "couple kissing in the doorway",
        "regions": [{"shape": "ellipse", "keyframes": [{"t": 1202.0, "box": [0.35, 0.2, 0.3, 0.45]}]}],
    }  # fmt: skip
    return f"""# Review packet for {Path(info.path).name}

{sheets} contact sheets (`sheet-*.jpg`), findings in `packet.json`, spoken text with masked profanity in `../transcript.txt`.
Each picture is labelled with its number, time and the finding it belongs to.

1. Look at every sheet. Confirm, correct or dismiss each finding, and add anything the detectors missed.
2. Copy `answer.template.json` to `answer.json` and fill it in:
   - `reviewed`: only the ranges you really looked at. A model finding inside a reviewed range that you do not repeat in
     `signals` is dismissed. Profanity findings cannot be dismissed.
   - `signals`: one entry per event. Times in seconds. `box` is x, y, width, height as fractions of the picture; one good
     keyframe per shot is enough, the tracker follows it. For exact boxes: `purecut frame VIDEO --at SECONDS`.
   - `story_cards`: only for removed scenes, one or two neutral sentences based on the transcript, naming the cue ids in
     `grounded_in`. If the transcript does not support a summary, leave it out. Never invent plot.
   - `profanity_terms`: words in the transcript that must be censored and are not masked yet (slang, other languages).
3. `purecut annotate VIDEO answer.json`, then `purecut plan VIDEO`.

Example signal:

```json
{json.dumps(example, ensure_ascii=False)}
```

Labels by rule:
{rules}
- never edited, use them to say "seen and fine": {', '.join(sorted(policy.preserved_labels))}

If you are not sure, say so with a score below 0.7 instead of leaving it out.
"""
