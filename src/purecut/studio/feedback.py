"""Review feedback store, coding-agent prompt generator, and regression exports."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..core.policy import DEFAULT as DEFAULT_POLICY, load_policy
from ..core.workspace import read_json, write_json
from . import detail

STATES = ("open", "resolved")
KINDS = ("edit", "missed")
VERDICTS = (
    "correct",
    "false_positive",
    "wrong_type",
    "insufficient_blur",
    "wrong_timing",
    "incomplete_mask",
    "unnecessary_cut",
    "needs_improvement",
    "missed",
)
CATEGORIES = (
    "explicit_sex",
    "nudity",
    "intimate_scene",
    "gore",
    "profanity",
    "background_sensitive",
    "subtitles",
    "story_card",
    "other",
)
EXPECTED = (
    "remove_scene",
    "remove_and_summarise",
    "blur_region",
    "enlarge_blur",
    "better_tracking",
    "mute",
    "beep",
    "mask_subtitle",
    "restore",
)

CLOSING = (
    "Investigate the underlying detection or editing failure and improve the general pipeline. "
    "Do not hardcode this video or these times. Add a regression test with generated or licensed material. "
    "Do not send pictures, sound or transcripts of this video to an online service without the owner's permission."
)

CATEGORY_RULE = {
    "explicit_sex": "R1",
    "intimate_scene": "R2",
    "nudity": "R3",
    "background_sensitive": "R4",
    "gore": "R5",
    "profanity": "R6",
    "subtitles": "R6",
    "story_card": "R7",
    "other": "R7",
}

EVAL_LABEL = {
    "explicit_sex": ("explicit_sex", "R1"),
    "intimate_scene": ("intimate_scene", "R2"),
    "nudity": ("nudity", "R3"),
    "background_sensitive": ("background_sensitive", "R4"),
    "gore": ("gore", "R5"),
    "profanity": ("profanity", "R6"),
    "subtitles": ("profanity", "R6"),
}

VERDICT_TEXT = {
    "correct": "Confirmed correct: PureCut handled this moment as expected.",
    "false_positive": "False positive: PureCut edited this moment, but there is no sensitive content to filter here.",
    "wrong_type": "Wrong content type: PureCut classified this moment under the wrong category or policy rule.",
    "insufficient_blur": "Insufficient blur: the blur or mask does not adequately hide the sensitive content.",
    "wrong_timing": "Wrong timing: the edit starts too late, ends too early, or covers the wrong time range.",
    "incomplete_mask": "Incomplete mask: the hidden region misses part of the target or loses it as it moves.",
    "unnecessary_cut": "Unnecessary cut: the scene was removed when it should have been kept or only masked.",
    "needs_improvement": "Needs improvement: an edit was made, but its quality or behaviour needs to be improved.",
    "missed": "Missed content: PureCut failed to detect or filter sensitive content in this range.",
}

EXPECTED_SENTENCES = {
    "remove_scene": "Remove this scene cleanly at the nearest shot boundaries.",
    "remove_and_summarise": "Remove this scene and replace it with a grounded story card summarising the lost plot information.",
    "blur_region": "Blur the sensitive region throughout the range and track it as it moves.",
    "enlarge_blur": "Enlarge the blurred area so that no sensitive detail remains visible.",
    "better_tracking": "Track the moving target accurately across the whole interval, hiding more rather than less if tracking is lost.",
    "mute": "Mute the audio over the offending moment with clean fades.",
    "beep": "Replace the offending word with a beep in the audio track.",
    "mask_subtitle": "Mask the offending text in all embedded and sidecar subtitles.",
    "restore": "Remove this edit so the original video, audio and subtitles remain untouched here.",
}

HIDE = {
    "insufficient_blur": "Hide the sensitive content so strongly that nobody can recognise it, on every frame of the range.",
    "incomplete_mask": "Cover the full sensitive area reliably across every frame of the range.",
}

MUTABLE_FIELDS = {"state", "kind", "render", "edit", "verdict", "category", "expected", "src", "region", "note"}
SERVER_FIELDS = {"id", "created", "updated", "out"}

_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}


class ValidationError(ValueError):
    """Raised when a client payload violates the feedback contract."""


def _folder_lock(folder: Path) -> threading.Lock:
    key = os.path.normcase(str(Path(folder).resolve()))
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
        return lock


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clock_ms(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm without 60-second rounding overflow."""
    ms = round(max(0.0, float(seconds)) * 1000)
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValidationError(f"{name} must be a finite number")
    return float(val)


def _check_enum(val: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(val, str) or val not in allowed:
        raise ValidationError(f"{name} must be one of: {', '.join(allowed)}")
    return val


def _check_src(val: Any) -> list[float]:
    if not isinstance(val, list) or len(val) != 2:
        raise ValidationError("src must be a [start, end] pair of numbers")
    a, b = _finite(val[0], "src[0]"), _finite(val[1], "src[1]")
    if a < 0 or b < a:
        raise ValidationError("src must satisfy 0 <= start <= end")
    return [round(a, 5), round(b, 5)]


def _check_region(val: Any) -> dict | None:
    if val is None:
        return None
    if not isinstance(val, dict):
        raise ValidationError("region must be an object or null")
    if "t" not in val or "box" not in val:
        raise ValidationError("region must include 't' and 'box'")
    t = _finite(val["t"], "region.t")
    if t < 0:
        raise ValidationError("region.t must be >= 0")
    box = val["box"]
    if not isinstance(box, list) or len(box) != 4:
        raise ValidationError("region.box must be [x, y, width, height]")
    x, y, w, h = (_finite(box[i], f"region.box[{i}]") for i in range(4))
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValidationError("region.box x and y must be between 0 and 1")
    if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValidationError("region.box width and height must be in (0, 1]")
    if x + w > 1.001 or y + h > 1.001:
        raise ValidationError("region.box must stay inside [0, 1] x [0, 1]")
    return {"t": round(t, 5), "box": [round(x, 5), round(y, 5), round(w, 5), round(h, 5)]}


def _check_expected(val: Any) -> list[str]:
    if not isinstance(val, list):
        raise ValidationError("expected must be a list of actions")
    out: list[str] = []
    for entry in val:
        item = _check_enum(entry, EXPECTED, "expected item")
        if item not in out:
            out.append(item)
    return out


def _check_opt_str(val: Any, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValidationError(f"{name} must be a string or null")
    return val


def _check_note(val: Any) -> str:
    if val is None:
        return ""
    if not isinstance(val, str):
        raise ValidationError("note must be a string")
    return val


def _feedback_path(folder: Path) -> Path:
    return Path(folder) / "feedback.json"


def _read_items_unlocked(folder: Path) -> list[dict]:
    """Read feedback items without rejecting old or unknown schemas."""
    path = _feedback_path(folder)
    if not path.is_file():
        return []
    try:
        raw = read_json(path)
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        return [x for x in raw["items"] if isinstance(x, dict)]
    return []


def _write_items_unlocked(folder: Path, items: list[dict]) -> None:
    write_json(_feedback_path(folder), {"version": "1.0", "items": items})


def list_items(folder: Path) -> list[dict]:
    with _folder_lock(folder):
        return _read_items_unlocked(folder)


def get_item(folder: Path, item_id: str) -> dict | None:
    with _folder_lock(folder):
        return next((it for it in _read_items_unlocked(folder) if it.get("id") == item_id), None)


def _next_id(items: list[dict]) -> str:
    highest = 0
    for it in items:
        m = re.fullmatch(r"f(\d+)", str(it.get("id", "")))
        if m:
            highest = max(highest, int(m.group(1)))
    return f"f{highest + 1:04d}"


def _map_for_render(folder: Path, render_id: str | None) -> tuple[str | None, list[dict]]:
    """Return (resolved_render_id, time_map) for computing `out` from `src`."""
    versions = detail.history(folder)
    chosen = next((v for v in versions if v["id"] == render_id), None) if render_id else (versions[-1] if versions else None)
    if chosen:
        return chosen["id"], chosen["map"]
    edl_path = Path(folder) / "edl.json"
    if edl_path.is_file():
        length = read_json(edl_path)["source"]["duration"]
        return render_id, [{"kind": "source", "out": [0.0, length], "src": [0.0, length]}]
    return render_id, []


def create_item(folder: Path, payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object")
    unknown = set(payload) - MUTABLE_FIELDS - SERVER_FIELDS
    if unknown:
        raise ValidationError(f"Unknown field(s): {', '.join(sorted(unknown))}")
    for req in ("kind", "verdict", "category", "src"):
        if req not in payload:
            raise ValidationError(f"Missing required field: {req}")

    kind = _check_enum(payload["kind"], KINDS, "kind")
    verdict = _check_enum(payload["verdict"], VERDICTS, "verdict")
    category = _check_enum(payload["category"], CATEGORIES, "category")
    state = _check_enum(payload.get("state", "open"), STATES, "state")
    expected = _check_expected(payload.get("expected", []))
    src = _check_src(payload["src"])
    region = _check_region(payload.get("region"))
    edit = _check_opt_str(payload.get("edit"), "edit")
    render_req = _check_opt_str(payload.get("render"), "render")
    note = _check_note(payload.get("note", ""))

    render_id, rows = _map_for_render(folder, render_req)
    out = detail.to_output(rows, src[0], src[1])
    now = _now()

    with _folder_lock(folder):
        items = _read_items_unlocked(folder)
        item = {
            "id": _next_id(items),
            "created": now,
            "updated": now,
            "state": state,
            "kind": kind,
            "render": render_id,
            "edit": edit,
            "verdict": verdict,
            "category": category,
            "expected": expected,
            "src": src,
            "out": out,
            "region": region,
            "note": note,
        }
        items.append(item)
        _write_items_unlocked(folder, items)
        return item


def update_item(folder: Path, item_id: str, payload: Any) -> dict | None:
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object")

    with _folder_lock(folder):
        items = _read_items_unlocked(folder)
        idx = next((i for i, it in enumerate(items) if it.get("id") == item_id), None)
        if idx is None:
            return None
        current = dict(items[idx])
        unknown = set(payload) - MUTABLE_FIELDS - SERVER_FIELDS - set(current)
        if unknown:
            raise ValidationError(f"Unknown field(s): {', '.join(sorted(unknown))}")

        validators = {
            "state": lambda v: _check_enum(v, STATES, "state"),
            "kind": lambda v: _check_enum(v, KINDS, "kind"),
            "verdict": lambda v: _check_enum(v, VERDICTS, "verdict"),
            "category": lambda v: _check_enum(v, CATEGORIES, "category"),
            "expected": _check_expected,
            "src": _check_src,
            "region": _check_region,
            "edit": lambda v: _check_opt_str(v, "edit"),
            "render": lambda v: _check_opt_str(v, "render"),
            "note": _check_note,
        }
        for key, fn in validators.items():
            if key in payload:
                current[key] = fn(payload[key])

        src = current.get("src")
        if isinstance(src, list) and len(src) == 2:
            render_id, rows = _map_for_render(folder, current.get("render"))
            if "render" in payload or current.get("render") is None:
                current["render"] = render_id
            current["out"] = detail.to_output(rows, float(src[0]), float(src[1]))
        current["updated"] = _now()
        items[idx] = current
        _write_items_unlocked(folder, items)
        return current


def delete_item(folder: Path, item_id: str) -> bool:
    with _folder_lock(folder):
        items = _read_items_unlocked(folder)
        kept = [it for it in items if it.get("id") != item_id]
        if len(kept) == len(items):
            return False
        _write_items_unlocked(folder, kept)
        return True


# --- policy meanings & prompt text ---


@lru_cache(maxsize=1)
def _policy_rules() -> dict[str, tuple[str, str]]:
    """Rule id -> (title, one-sentence meaning) loaded from src/purecut/policies."""
    policy = load_policy()
    titles = {r["id"]: r["title"] for r in policy.rules}
    sp = policy.data.get("story_preservation")
    if isinstance(sp, dict) and sp.get("id"):
        titles[sp["id"]] = sp.get("title", "Story preservation")

    meanings: dict[str, str] = {}
    md_path = DEFAULT_POLICY.with_name("POLICY.md")
    if md_path.is_file():
        for line in md_path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\|\s*\*\*(R\d+)\*\*\s*\|[^|]*\|\s*(.+?)\s*\|", line)
            if m:
                rid, what = m.group(1), m.group(2).strip()
                if what and not what.endswith("."):
                    what += "."
                meanings[rid] = what

    out: dict[str, tuple[str, str]] = {}
    for rid, title in titles.items():
        meaning = meanings.get(rid) or f"Follow policy rule {rid} ({title})."
        out[rid] = (title, meaning)
    return out


def _rule_info(rule_id: str) -> tuple[str, str, str]:
    rules = _policy_rules()
    title, meaning = rules.get(rule_id, ("Content policy", "Follow the PureCut content policy."))
    return rule_id, title, meaning


def _format_copy_times(item: dict, job: dict) -> str:
    src = item.get("src") or [0.0, 0.0]
    rows = job.get("map") or []
    out = detail.to_output(rows, float(src[0]), float(src[1]))
    if out:
        return ", ".join(f"{clock_ms(a)} - {clock_ms(b)}" for a, b in out)
    if not job.get("output"):
        return "not in the copy (no render yet)"
    for rem in job.get("removed") or []:
        if rem["src"][0] < float(src[1]) + 1e-4 and rem["src"][1] > float(src[0]) - 1e-4:
            seam = clock_ms(rem["out_at"])
            return f"removed from the copy (seam at {seam})"
    return "not in the copy"


def _expected_text(item: dict, rule_id: str) -> str:
    exp, verdict = item.get("expected") or [], item.get("verdict")
    if exp:
        wished = " ".join(EXPECTED_SENTENCES.get(e, f"Apply expected action '{e}'.") for e in exp)
        # "Blur too weak" with only the sound ticked: the picture still has to be hidden better.
        fault = HIDE.get(verdict) if set(exp) <= {"mute", "beep", "mask_subtitle"} else None
        return f"{fault} {wished}" if fault else wished
    if verdict == "false_positive":
        return EXPECTED_SENTENCES["restore"]
    if verdict == "unnecessary_cut":
        return "Keep this scene in the copy and only mask sensitive content if needed."
    if verdict == "wrong_timing":
        return "Adjust the edit boundaries so the edit starts and ends accurately on the sensitive content."
    if verdict in HIDE:
        return HIDE[verdict]
    _, _, meaning = _rule_info(rule_id)
    return meaning


def _nearby_candidates(job: dict, src: list[float], window: float = 5.0) -> list[dict]:
    a, b = float(src[0]) - window, float(src[1]) + window
    return [c for c in job.get("candidates") or [] if c["src"][1] >= a and c["src"][0] <= b]


def _reproduce_commands(source_name: str, items: list[dict]) -> list[str]:
    quoted = f'"{source_name}"'
    cmds = [f"purecut inspect {quoted}"]
    seen_times: set[str] = set()
    need_transcript = False
    for it in items:
        if it.get("category") in ("profanity", "subtitles"):
            need_transcript = True
        reg = it.get("region")
        t = float(reg["t"]) if isinstance(reg, dict) and "t" in reg else (float(it["src"][0]) + float(it["src"][1])) / 2.0
        stamp = f"{t:.2f}"
        if stamp not in seen_times and len(seen_times) < 5:
            seen_times.add(stamp)
            cmds.append(f"purecut frame {quoted} --at {stamp}")
    if need_transcript:
        cmds.append(f"purecut transcript {quoted}")
    cmds += [
        f"purecut analyze {quoted}",
        f"purecut plan {quoted}",
        f'purecut render {quoted} --output "{Path(source_name).stem} - corrected.mp4"  # a new file: never replace the reviewed copy',
        f"purecut verify {quoted}",
    ]
    return cmds


def _format_problem(item: dict, job: dict, number: int | None = None) -> str:
    src = item.get("src") or [0.0, 0.0]
    src_a, src_b = float(src[0]), float(src[1])
    edits_by_id = {e["id"]: e for e in job.get("edits") or []}
    candidates_by_id = {c["id"]: c for c in job.get("candidates") or []}
    ref_id = item.get("edit")
    edit = edits_by_id.get(ref_id) if ref_id else None
    candidate = candidates_by_id.get(ref_id) if (ref_id and not edit) else None
    overlapping = [e for e in job.get("edits") or [] if e["src"][0] < src_b and e["src"][1] > src_a]

    cat = item.get("category", "other")
    verdict = item.get("verdict", "needs_improvement")
    cat_rule = CATEGORY_RULE.get(cat, "R7")
    primary_rule = cat_rule if (verdict == "wrong_type" or not edit) else edit.get("rule", cat_rule)
    rid, rtitle, rmeaning = _rule_info(primary_rule)

    prefix = f"{number}. " if number is not None else ""
    header = f"{prefix}[{item.get('id', '?')}] {verdict.replace('_', ' ').capitalize()} ({cat}, {item.get('kind', 'edit')})"
    lines = [header]
    lines.append(f"- Render: {item.get('render') or job.get('render') or 'none'}")
    if candidate:
        lines.append(f"- Edit ID: {ref_id} (below-threshold candidate, not acted on)")
    else:
        lines.append(f"- Edit ID: {ref_id or 'none (no edit at this moment)'}")
    lines.append(f"- Source time: {clock_ms(src_a)} - {clock_ms(src_b)} ({src_a:.3f}s - {src_b:.3f}s)")
    lines.append(f"- Copy time: {_format_copy_times(item, job)}")
    lines.append(f"- Reported issue: {VERDICT_TEXT.get(verdict, verdict)}")
    lines.append(f"- Expected behaviour: {_expected_text(item, primary_rule)}")
    lines.append(f"- Policy rule: {rid} - {rtitle}. {rmeaning}")
    if verdict == "wrong_type" and edit and edit.get("rule") and edit["rule"] != primary_rule:
        erid, etitle, emeaning = _rule_info(edit["rule"])
        lines.append(f"- Policy rule PureCut applied: {erid} - {etitle}. {emeaning}")

    if edit:
        detectors = ", ".join(edit.get("detectors") or []) or "unknown"
        word = f", masked word {edit['word']}" if edit.get("word") else ""
        applied = "applied" if edit.get("applied") else "not applied"
        lines.append(
            f"- What PureCut did: {edit['action']} ({applied}, status={edit['status']}, "
            f"confidence={edit['confidence']:.0%}, detectors={detectors}{word})."
        )
        if edit.get("why"):
            lines.append(f"  Detail: {edit['why']}")
        if edit.get("open"):
            lines.append(f"  Review flags: {'; '.join(edit['open'])}")
    elif candidate:
        lines.append(
            f"- What PureCut did: nothing was done; PureCut only recorded a weak candidate "
            f"{candidate['id']} (label={candidate['label']}, score={candidate['score']:.2f}: {candidate['why']})."
        )
    elif overlapping:
        summary = "; ".join(f"{e['id']} ({e['category']}, {e['action']}, status={e['status']}, confidence={e['confidence']:.0%})" for e in overlapping[:4])
        lines.append(f"- What PureCut did: no linked edit, but overlapping edit(s) exist: {summary}.")
    else:
        lines.append("- What PureCut did: no edit was produced for this interval.")

    near = [c for c in _nearby_candidates(job, [src_a, src_b]) if not candidate or c["id"] != candidate["id"]]
    if near:
        cand_parts = [
            f"{c['id']} ({c['label']}, {clock_ms(c['src'][0])}-{clock_ms(c['src'][1])}, score={c['score']:.2f}: {c['why']})"
            for c in near
        ]
        lines.append(f"- Nearby weak findings (within 5 s): {'; '.join(cand_parts)}")
    else:
        lines.append("- Nearby weak findings (within 5 s): none.")

    reg = item.get("region")
    if isinstance(reg, dict) and isinstance(reg.get("box"), list) and len(reg["box"]) == 4:
        x, y, w, h = reg["box"]
        lines.append(
            f"- Marked region (fractions on original at {clock_ms(reg['t'])} / {reg['t']:.3f}s): "
            f"x={x:.4f}, y={y:.4f}, w={w:.4f}, h={h:.4f}."
        )

    note = (item.get("note") or "").strip()
    if note:
        quoted_note = "\n".join(f"  > {ln}" for ln in note.splitlines())
        lines.append(f"- Reviewer note:\n{quoted_note}")

    return "\n".join(lines)


def _intro(job: dict, count: int | None = None) -> str:
    src = job["source"]
    fp = (src.get("fingerprint") or "unknown")[:10]
    render = job.get("render") or "none"
    policy = job.get("policy") or {}
    pol_str = f"{policy.get('id', 'purecut-default')} v{policy.get('version', '1.0.0')}"
    heading = (
        f"Please fix {count} PureCut review issue(s) found in \"{src['name']}\" (fingerprint {fp}, render {render})."
        if count is not None
        else f"Please fix a PureCut review issue found in \"{src['name']}\" (fingerprint {fp}, render {render})."
    )
    return (
        f"{heading}\n"
        f"Source video: {src['name']} | fingerprint prefix: {fp} | duration: {clock_ms(src['duration'])} | "
        f"{src.get('width')}x{src.get('height')} @ {src.get('fps')} fps | policy: {pol_str}"
    )


def item_prompt(item: dict, job: dict) -> str:
    """Self-contained prompt for a single feedback item."""
    if item.get("verdict") == "correct":
        src = job["source"]
        fp = (src.get("fingerprint") or "unknown")[:10]
        return (
            f"Feedback item {item.get('id')} for \"{src['name']}\" (fingerprint {fp}, render {item.get('render') or job.get('render') or 'none'}) "
            f"is marked 'correct' and is not a problem to fix. Confirmed items are listed in feedback.json and feedback.md exports.\n"
        )
    cmds = "\n".join(f"  {c}" for c in _reproduce_commands(job["source"]["name"], [item]))
    return (
        f"{_intro(job)}\n\n"
        f"{_format_problem(item, job)}\n\n"
        f"How to reproduce:\n{cmds}\n\n"
        f"{CLOSING}\n"
    )


def all_prompt(items: list[dict], job: dict, *, state: str | None = None) -> str:
    """Self-contained prompt for all problem items matching `state`, excluding 'correct'."""
    if state is not None and state not in (*STATES, "all"):
        raise ValidationError("state must be 'open', 'resolved', or 'all'")
    selected = [
        it
        for it in items
        if it.get("verdict") != "correct" and (state in (None, "all") or it.get("state", "open") == state)
    ]
    if not selected:
        scope = f"state={state}" if state else "any state"
        return f"{_intro(job, 0)}\n\nNo problem feedback items found ({scope}). Items marked 'correct' are only included in exports.\n"
    blocks = [_format_problem(it, job, idx) for idx, it in enumerate(selected, 1)]
    cmds = "\n".join(f"  {c}" for c in _reproduce_commands(job["source"]["name"], selected))
    return (
        f"{_intro(job, len(selected))}\n\n"
        + "\n\n".join(blocks)
        + f"\n\nHow to reproduce:\n{cmds}\n\n"
        + f"{CLOSING}\n"
    )


# --- exports ---


def export_json(folder: Path, job: dict) -> dict:
    """Versioned export with regression cases and a `truth` block readable by `purecut.evaluate.evaluate`."""
    items = list_items(folder)
    src = job["source"]
    fp = src.get("fingerprint") or ""
    duration = float(src["duration"])
    cases: list[dict] = []
    labels: list[dict] = []

    candidate_ids = {c["id"] for c in job.get("candidates") or []}

    for it in items:
        cat = it.get("category", "other")
        verdict = it.get("verdict", "needs_improvement")
        expected = it.get("expected") or []
        rule = CATEGORY_RULE.get(cat, "R7")
        s_raw = it.get("src") or [0.0, 0.0]
        a, b = float(s_raw[0]), float(s_raw[1])
        cases.append({
            "id": it.get("id"),
            "source_fingerprint": fp,
            "render": it.get("render"),
            "edit": it.get("edit"),
            "src": [a, b],
            "out": it.get("out", []),
            "label": cat,
            "rule": rule,
            "verdict": verdict,
            "expected": expected,
            "state": it.get("state", "open"),
            "region": it.get("region"),
            "note": it.get("note", ""),
        })
        # Ground-truth positive intervals for `purecut evaluate`: false positives, restores, and confirmed-ignored candidates are negatives.
        ignored_candidate = verdict == "correct" and it.get("edit") in candidate_ids
        if verdict not in ("false_positive", "unnecessary_cut") and not ignored_candidate and "restore" not in expected and cat in EVAL_LABEL:
            end = min(b, duration)
            if 0.0 <= a < end:
                ev_label, ev_rule = EVAL_LABEL[cat]
                labels.append({
                    "label": ev_label,
                    "policy_rule": ev_rule,
                    "start": round(a, 5),
                    "end": round(end, 5),
                    "feedback_id": it.get("id"),
                    "verdict": verdict,
                })

    return {
        "version": "1.0",
        "exported": _now(),
        "job": {"id": job["id"], "title": job["title"], "render": job.get("render"), "policy": job.get("policy")},
        "source": {"name": src["name"], "fingerprint": fp, "duration": duration},
        "items": items,
        "cases": cases,
        "truth": {
            "version": "1.0",
            "duration": duration,
            "source_fingerprint": fp,
            "unlabelled": [],
            "labels": labels,
        },
    }


def export_markdown(folder: Path, job: dict) -> str:
    """Human-readable Markdown export including both problems and confirmed-correct items."""
    items = list_items(folder)
    problems = [it for it in items if it.get("verdict") != "correct"]
    confirmed = [it for it in items if it.get("verdict") == "correct"]
    src = job["source"]
    fp = (src.get("fingerprint") or "unknown")[:10]

    lines = [
        f"# PureCut Review Feedback — {src['name']}",
        "",
        f"- **Job ID:** `{job['id']}`",
        f"- **Source:** `{src['name']}` (fingerprint `{fp}`, duration `{clock_ms(src['duration'])}`)",
        f"- **Render:** `{job.get('render') or 'none'}`",
        f"- **Summary:** {len(problems)} problem(s) ({sum(1 for i in problems if i.get('state', 'open') == 'open')} open), {len(confirmed)} confirmed correct",
        "",
        "## Problems",
        "",
    ]
    if problems:
        for idx, it in enumerate(problems, 1):
            lines.append(f"### {idx}. {it.get('id')} — {it.get('verdict')} ({it.get('state', 'open')})")
            lines.append("")
            lines.append(_format_problem(it, job))
            lines.append("")
    else:
        lines.append("_No problems recorded._")
        lines.append("")

    lines += ["## Confirmed Correct", ""]
    if confirmed:
        for it in confirmed:
            s = it.get("src") or [0.0, 0.0]
            note = f" — {it['note']}" if it.get("note") else ""
            lines.append(
                f"- **{it.get('id')}** (edit `{it.get('edit') or 'none'}`, {it.get('category')}): "
                f"`{clock_ms(float(s[0]))} - {clock_ms(float(s[1]))}`{note}"
            )
    else:
        lines.append("_No confirmed-correct items recorded._")

    lines += ["", "---", "", CLOSING, ""]
    return "\n".join(lines)
