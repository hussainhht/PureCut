"""The human-readable account of a job: what was checked, what was changed, what is still open."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .core import edl as edlmod
from .core.policy import Policy

ACTIONS = {"remove_segment": "removed", "blur_region": "area blurred", "blur_full": "picture blurred", "mute_audio": "sound muted",
           "mask_subtitle": "subtitle masked"}  # fmt: skip


def clock(t: float) -> str:
    return f"{int(t // 3600)}:{int(t // 60 % 60):02d}:{t % 60:04.1f}"


def describe(d: dict) -> str:
    words = []
    for a in d["actions"]:
        text = ACTIONS[a["type"]]
        if a["type"] == "mute_audio" and a["mode"] == "beep":
            text = "sound beeped"
        if a["type"] == "remove_segment" and d.get("story", {}).get("card"):
            text += " with a story card"
        words.append(text)
    return ", ".join(words)


def summary(edl: dict) -> dict:
    ds = edl["decisions"]
    live = [d for d in ds if d["status"] in edlmod.ACTIVE]
    return {
        "decisions": len(ds),
        "by_status": dict(Counter(d["status"] for d in ds)),
        "by_category": dict(Counter(d["category"] for d in live)),
        "needs_review": len(edlmod.unresolved(edl)),
        "removed_seconds": round(sum(d["end"] - d["start"] for d in live if d["actions"][0]["type"] == "remove_segment"), 2),
    }


def markdown(edl: dict, policy: Policy, verification: dict | None = None, render: dict | None = None) -> str:
    s = summary(edl)
    out = [f"# PureCut report: {Path(edl['source']['path']).name}", "", f"Policy {edl['policy']['id']} {edl['policy']['version']}.", ""]
    if render:
        out += [f"Output: `{render['output']}` ({render['video']} video)", ""]
    out += ["## What was checked", "", "| Part | Status | Detail |", "|---|---|---|"]
    out += [f"| {k.replace('_', ' ')} | {v['status'].replace('_', ' ')} | {v.get('detail', '')} |" for k, v in edl["coverage"].items()]
    dropped = edl.get("outputs", {}).get("dropped", [])
    if dropped:
        out += ["", "Left out of the output because they could not be checked:", ""] + [f"- {d['stream']} ({d['language']}): {d['reason']}" for d in dropped]
    out += ["", "## What was changed", ""]
    live = [d for d in edl["decisions"] if d["status"] in edlmod.ACTIVE]
    words = [d for d in live if d["policy_rule"] == "R6" and any(a["type"] == "mute_audio" for a in d["actions"])]
    scenes = [d for d in live if d["policy_rule"] != "R6"]
    masked = [d for d in live if d["policy_rule"] == "R6" and d not in words]
    out.append(f"{len(scenes)} scene edit(s), {len(words)} spoken word(s) or phrase(s) censored, {len(masked)} subtitle line(s) masked; {s['removed_seconds']:.1f} s removed.")
    if scenes:
        out += ["", "| Time | Rule | What | Edit | Confidence |", "|---|---|---|---|---|"]
        out += [f"| {clock(d['start'])} - {clock(d['end'])} | {d['policy_rule']} | {d['category'].replace('_', ' ')} | {describe(d)} | {d['confidence']:.2f} |" for d in scenes]
    if words:
        out += ["", "<details><summary>Censored words</summary>", ""]
        out += [f"- {clock(d['start'])} {d['evidence'].get('masked', '')} ({describe(d)})" for d in words] + ["", "</details>"]
    todo = edlmod.unresolved(edl)
    out += ["", "## Still uncertain", ""]
    if todo:
        for d in todo:
            state = "edited to be safe" if d["status"] == "provisional" else "NOT edited" if d["status"] == "pending" else d["status"]
            out.append(f"- {d['id']} {clock(d['start'])} {d['category'].replace('_', ' ')} ({state}): {'; '.join(d.get('review', {}).get('reasons', []))}")
    else:
        out.append("No open decisions.")
    notes = [n for n in edl["notes"] if n["kind"] not in ("below_threshold",)]
    weak = sum(n["kind"] == "below_threshold" for n in edl["notes"])
    if weak:
        out.append(f"- {weak} weak signal(s) stayed under the review threshold and were not edited (listed in edl.json)")
    out += [f"- {clock(n['start']) + ' ' if 'start' in n else ''}{n['text']}" for n in notes]
    if verification:
        if verification.get("output_fingerprint"):
            out += ["", f"Output fingerprint `{verification['output_fingerprint']}`, EDL digest `{verification['edl_hash']}`."]
        out += ["", f"## Second check: {verification['result'].replace('_', ' ')}", "", "| Check | Result | Detail |", "|---|---|---|"]
        out += [f"| {c['check'].replace('_', ' ')} | {c['status'].replace('_', ' ')} | {c['detail']} |" for c in verification["checks"]]
        for c in verification["checks"]:
            out += [f"- {c['check']}: {p}" for p in c.get("problems", [])[:12]]
    out += ["", policy.data["claims"]["statement"], ""]
    return "\n".join(out)
