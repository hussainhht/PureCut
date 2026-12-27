"""Edit Decision List: build, load, validate, review. The only contract between analysis and editing."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from .. import __version__
from .errors import InvalidEDL, UsageError
from .media import MediaInfo
from .policy import Policy
from .schema import schema_errors
from .timeline import merge, subtract
from .workspace import read_json, write_json

ACTIVE = ("approved", "provisional")  # statuses that are rendered


def new_edl(info: MediaInfo, policy: Policy) -> dict:
    v = info.video
    return {
        "version": "1.0",
        "policy_version": policy.version,
        "policy": policy.ref(),
        "source": {
            "path": info.path,
            "fingerprint": info.fingerprint,
            "size": info.size,
            "duration": round(info.duration, 6),
            **({"fps": v.fps, "width": v.width, "height": v.height} if v else {}),
        },
        "generator": {"tool": "purecut", "version": __version__, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
        "coverage": {},
        "outputs": {
            "audio_tracks": [a.ordinal for a in info.audio],
            "subtitle_tracks": [s.ordinal for s in info.subtitles if s.text_based],
            "sidecars": list(info.sidecars),
            "dropped": [],
        },
        "decisions": [],
        "notes": [],
    }


def load_edl(path: str | Path) -> dict:
    try:
        doc = read_json(path)
    except FileNotFoundError:
        raise InvalidEDL(f"File not found: {path}") from None
    except ValueError as e:
        raise InvalidEDL(f"{Path(path).name} is not valid JSON: {e}") from None
    errors = schema_errors("edl", doc)
    if errors:
        raise InvalidEDL(f"{Path(path).name} does not match the EDL schema: {errors[0]}", errors=errors)
    return doc


def save_edl(path: str | Path, edl: dict) -> None:
    write_json(Path(path), edl)


def mandatory(d: dict, policy: Policy | None) -> bool:
    """Whether the policy forbids dropping this decision, whatever its own `locked` flag says."""
    if d.get("locked"):
        return True
    if policy is None or d.get("evidence", {}).get("certainty") == "unsure":
        return False
    rule = next((r for r in policy.rules if r["id"] == d.get("policy_rule") or (not d.get("policy_rule") and d["category"] in r["labels"])), None)
    return bool(rule and rule.get("mandatory") and d["confidence"] >= rule["thresholds"]["apply"])


def check(edl: dict, info: MediaInfo | None = None, policy: Policy | None = None) -> tuple[list[str], list[str]]:
    """(errors, warnings). Errors block rendering."""
    errors = schema_errors("edl", edl)
    if errors:
        return errors, []
    warnings: list[str] = []
    duration = edl["source"]["duration"]
    ids: set[str] = set()
    for d in edl["decisions"]:
        name = d["id"]
        if name in ids:
            errors.append(f"{name}: duplicate id")
        ids.add(name)
        if d["end"] <= d["start"]:
            errors.append(f"{name}: end ({d['end']}) must be after start ({d['start']})")
        if d["start"] >= duration + 0.5:
            errors.append(f"{name}: starts after the end of the video ({duration:.2f} s)")
        elif d["end"] > duration + 1.0:
            warnings.append(f"{name}: runs past the end of the video and will be trimmed")
        types = [a["type"] for a in d["actions"]]
        if "remove_segment" in types and len(set(types)) > 1:
            errors.append(f"{name}: remove_segment cannot be combined with other actions")
        if mandatory(d, policy):
            if d["status"] in ("rejected", "pending"):
                errors.append(f"{name}: mandatory under the content policy, it cannot be {d['status']}")
            if not {"mute_audio", "mask_subtitle", "remove_segment"} & set(types):
                errors.append(f"{name}: mandatory profanity filtering needs mute_audio or mask_subtitle")
            for a in d["actions"]:
                if a["type"] == "mute_audio" and "ranges" in a and subtract([(d["start"], d["end"])], [tuple(r) for r in a["ranges"]]):
                    errors.append(f"{name}: the muted ranges do not cover the whole word; change start and end instead")
        card = d.get("story", {}).get("card") or next((a.get("card") for a in d["actions"] if a.get("card")), None)
        keep = card.get("keep_dialogue") if card else None
        if keep and not d["start"] - 0.05 <= keep["start"] < keep["end"] <= d["end"] + 0.05:
            errors.append(f"{name}: the dialogue kept under the story card must lie inside the removed range")
        if d["status"] == "approved" and d["requires_review"] and not d.get("review", {}).get("reasons"):
            warnings.append(f"{name}: requires_review is set without a reason")
        for a in d["actions"]:
            if a["type"] == "blur_region":
                spans = [(r.get("start", d["start"]), r.get("end", d["end"])) for r in a["regions"]]
                bare = [x for x in subtract([(d["start"], d["end"])], merge(spans)) if x[1] - x[0] > 0.05]
                if bare and d["status"] in ACTIVE and "blur_full" not in types:
                    warnings.append(f"{name}: no blur region covers {bare[0][0]:.2f}-{bare[0][1]:.2f} s")
                for r in a["regions"]:
                    if not any(k["box"][0] < 1 and k["box"][1] < 1 and k["box"][0] + k["box"][2] > 0 and k["box"][1] + k["box"][3] > 0 for k in r["keyframes"]):
                        errors.append(f"{name}: a blur region is never inside the picture")
            for r in a.get("regions", []):
                times = [k["t"] for k in r["keyframes"]]
                if times != sorted(times):
                    errors.append(f"{name}: region keyframes are not in time order")
                if any(k["box"][2] <= 0 or k["box"][3] <= 0 for k in r["keyframes"]):
                    errors.append(f"{name}: region boxes need a positive width and height")
            if a.get("ranges") == []:
                errors.append(f"{name}: ranges is empty, so nothing would be silenced; remove it to silence the whole decision")
            for s, e in a.get("ranges", []):
                if e <= s:
                    errors.append(f"{name}: audio range {s}-{e} is empty")
    if info:
        if info.fingerprint != edl["source"]["fingerprint"]:
            errors.append("The EDL was made for a different file (fingerprint mismatch). Run `purecut plan` on this file.")
        tracks = {a.ordinal for a in info.audio}
        for d in edl["decisions"]:
            for a in d["actions"]:
                want = a.get("audio_tracks", "all")
                if want != "all" and not set(want) <= tracks:
                    errors.append(f"{d['id']}: audio track {sorted(set(want) - tracks)} does not exist")
        missing = set(edl.get("outputs", {}).get("audio_tracks", [])) - tracks
        if missing:
            errors.append(f"outputs.audio_tracks: {sorted(missing)} do not exist")
    if policy and edl["policy"]["sha256"] != policy.sha256:
        warnings.append(f"The EDL was planned under policy {edl['policy']['id']} {edl['policy']['version']}, not the current one")
    return errors, warnings


def require_valid(edl: dict, info: MediaInfo | None = None, policy: Policy | None = None) -> list[str]:
    errors, warnings = check(edl, info, policy)
    if errors:
        raise InvalidEDL(f"The edit decision list has {len(errors)} problem(s): {errors[0]}", errors=errors)
    return warnings


def unresolved(edl: dict) -> list[dict]:
    return [d for d in edl["decisions"] if d["requires_review"] and d["status"] != "rejected"]


def find(edl: dict, decision_id: str) -> dict:
    for d in edl["decisions"]:
        if d["id"] == decision_id:
            return d
    raise UsageError(f"No decision {decision_id!r}", hint="List them with: purecut review <edl.json>")


def approve(edl: dict, decision_id: str, by: str, note: str = "") -> dict:
    d = find(edl, decision_id)
    d["status"], d["requires_review"] = "approved", False
    _resolved(d, by, note)
    return d


def reject(edl: dict, decision_id: str, by: str, note: str) -> dict:
    d = find(edl, decision_id)
    if d.get("locked"):
        raise UsageError(
            f"{decision_id} is mandatory profanity filtering and cannot be rejected",
            hint="Adjust its timing instead: purecut review <edl> --set-range ID START END",
        )
    if not note.strip():
        raise UsageError("Rejecting a finding needs --note with the reason, so the report can show it")
    d["status"], d["requires_review"] = "rejected", False
    _resolved(d, by, note)
    return d


def set_range(edl: dict, decision_id: str, start: float, end: float, by: str) -> dict:
    d = find(edl, decision_id)
    if end <= start:
        raise UsageError("END must be after START")
    old = d["start"], d["end"]
    d["start"], d["end"] = round(start, 4), round(end, 4)
    for a in d["actions"]:
        a.pop("ranges", None)
        for r in a.get("regions", []):  # keep the regions through the new range
            if r.get("start", old[0]) <= old[0] + 1e-3:
                r.pop("start", None)
            if r.get("end", old[1]) >= old[1] - 1e-3:
                r.pop("end", None)
            r["keyframes"] = [k for k in r["keyframes"] if start <= k["t"] <= end] or r["keyframes"][:1]
    _resolved(d, by, f"range set to {start:.3f}-{end:.3f}")
    return d


def _resolved(d: dict, by: str, note: str) -> None:
    review = d.setdefault("review", {})
    review["resolved_by"] = by
    if note:
        review["note"] = note
