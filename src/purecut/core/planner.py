"""Policy engine: observations (signals) in, edit decisions out.

This is the only place where the content policy becomes edits, so every detector, agent and
person gets the same behaviour. Nothing uncertain is dropped silently: it becomes a flagged
decision or a note.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

from .edl import new_edl
from .errors import UsageError
from .media import MediaInfo
from .policy import Policy
from .schema import schema_errors
from .timeline import merge, overlap, subtract

# (seed region, start, end) -> dense region that is safe to blur over the whole range. The seed's own
# start and end are where the target was seen; the rest of the range is only a safety margin.
Tracker = Callable[[dict, float, float], dict]

VISUAL = {"visual", "agent", "manual"}


@dataclass
class Context:
    """What the planner may know about the video besides the signals."""

    shots: list[tuple[float, float]] = field(default_factory=list)
    cues: list[dict] = field(default_factory=list)  # dialogue: {id, start, end, text, words?, track}
    coverage: dict = field(default_factory=dict)
    dropped: list[dict] = field(default_factory=list)
    audio_tracks: list[int] | None = None
    subtitle_tracks: list[int] | None = None
    sidecars: list[str] | None = None
    mask: Callable[[str], str] = lambda t: t  # hides profanity in text copied into the EDL


def normalise_signals(docs: Sequence[dict]) -> tuple[list[dict], list[tuple[float, float]], list[dict]]:
    """Validated signals, reviewed ranges and story cards from any number of signal documents."""
    signals, reviewed, cards = [], [], []
    for k, doc in enumerate(docs):
        errors = schema_errors("signals", doc)
        if errors:
            raise UsageError(f"Signals document {k + 1} is invalid: {errors[0]}", errors=errors)
        default = (doc.get("source") or {}).get("provider", "unknown")
        for n, s in enumerate(doc["signals"]):
            s = {"modality": "manual", "provider": default, **s}
            s.setdefault("id", f"s{k}.{n}")
            if s["end"] <= s["start"]:
                raise UsageError(f"Signal {s['id']}: end must be after start")
            signals.append(s)
        reviewed += [(r["start"], r["end"]) for r in doc.get("reviewed", [])]
        cards += doc.get("story_cards", [])
    return signals, merge(reviewed), cards


def build_edl(
    info: MediaInfo,
    policy: Policy,
    signal_docs: Sequence[dict],
    ctx: Context | None = None,
    tracker: Tracker | None = None,
) -> dict:
    ctx = ctx or Context()
    if ctx.audio_tracks is None:
        ctx = replace(ctx, audio_tracks=[a.ordinal for a in info.audio])
    edl = new_edl(info, policy)
    signals, reviewed, cards = normalise_signals(signal_docs)
    terms = sorted({t for doc in signal_docs for t in doc.get("profanity_terms", [])})
    if terms:
        edl["outputs"]["profanity_terms"] = terms
    decisions: list[dict] = []

    preserved = policy.preserved_labels
    for s in signals:
        if s["label"] in preserved and s["label"] != "safe":
            edl["notes"].append(
                {"kind": "preserved", "start": s["start"], "end": s["end"], "label": s["label"],
                 "text": "Kept on purpose: ordinary action and minor injuries are not censored"}
            )  # fmt: skip
    for rule in policy.rules:
        group = [s for s in signals if s["label"] in rule["labels"]]
        if rule["id"] == "R6":
            decisions += _profanity(group, rule, policy, edl["notes"])
        else:
            group = _after_review(group, reviewed)
            if "without_story" in rule:
                cut, group = _needless(group, rule, ctx, {s["start"]: s for s in signals if s["label"] == "combat"}, reviewed)
                decisions += cut
            # A contextual suspicion must never inherit a neighbouring removal's
            # confidence, nor bridge two confirmed removals across safe dialogue.
            contextual = [s for s in group if rule["id"] == "R1" and s.get("evidence", {}).get("context_only")]
            direct = [s for s in group if s not in contextual] if contextual else group
            clusters = [part for c in _cluster(direct, ctx.shots) for part in _without_faint(c, rule, ctx.shots)] + _cluster(contextual, gap=0.001)
            for cluster in clusters:
                d = _visual_decision(cluster, rule, policy, ctx, reviewed, cards, info.duration, edl["notes"], tracker)
                if d:
                    decisions.append(d)

    decisions.sort(key=lambda d: (d["start"], d["end"]))
    for n, d in enumerate(decisions, 1):
        d["id"] = f"d{n:04d}"
    edl["decisions"] = decisions
    edl["coverage"] = dict(ctx.coverage)
    for name in ("audio_tracks", "subtitle_tracks", "sidecars"):
        if getattr(ctx, name) is not None:
            edl["outputs"][name] = getattr(ctx, name)
    edl["outputs"]["dropped"] = list(ctx.dropped)
    _story_budget(edl, policy, info.duration)
    return edl


# --- visual and scene rules (R1-R5) ---


BLINK = 2.0  # a detector that loses something for up to this long within one shot most likely blinked
WHOLE = 0.9  # a region this large in both directions hides the picture as a whole
PAUSE = 1.0  # seconds: shorter pauses in a conversation belong to it


def _cluster(group: list[dict], shots: Sequence[tuple[float, float]] = (), gap: float = 0.75) -> list[list[dict]]:
    out: list[list[dict]] = []
    end = -1e9
    for s in sorted(group, key=lambda s: s["start"]):
        if out and (s["start"] <= end + gap or (_model_only(s) and _model_only(out[-1][-1]) and _same_shot(end, s["start"], shots))):
            out[-1].append(s)
        else:
            out.append([s])
            end = -1e9
        end = max(end, s["end"])
    return out


def _same_shot(a: float, b: float, shots: Sequence[tuple[float, float]]) -> bool:
    return b - a <= BLINK and any(x - 0.02 <= a and b <= y + 0.02 for x, y in shots)


def _blinks(cluster: list[dict], shots: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Gaps between two sightings by a detector in one shot. What was there before and after was there in between."""
    seen = merge([(s["start"], s["end"]) for s in cluster if _model_only(s)])
    # A gap that touches a cut has a sighting on one side only: the other one is in the next shot.
    return [(a, b) for (_, a), (b, _) in zip(seen, seen[1:]) if b - a <= BLINK and any(x + 0.02 < a and b < y - 0.02 for x, y in shots)]


def _without_faint(cluster: list[dict], rule: dict, shots: Sequence[tuple[float, float]]) -> list[list[dict]]:
    """A finding too weak to act on says nothing about the shot beside it: it only counts together with a real one in its own shot.

    The first part is what is acted on. What is taken out follows on its own, so it leaves the usual note.
    """
    def weak(s: dict) -> bool:
        return _model_only(s) and not s.get("regions") and s["score"] < rule["thresholds"]["review"]

    real = [(s["start"], s["end"]) for s in cluster if not weak(s)]
    if not real or not shots:
        return [cluster]
    lit = [x for x in shots if any(overlap(x, r) > 0.02 for r in real)]
    apart = [s for s in cluster if weak(s) and not any(overlap((s["start"], s["end"]), x) > 0.02 for x in lit)]
    return [[s for s in cluster if s not in apart], *([s] for s in apart)] if apart else [cluster]


def _faint(cluster: list[dict], rule: dict, shots: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Where only a finding too weak to act on says that there is something, next to somebody who was located in the same shot.

    Such a finding would hide nothing on its own, so it is no reason to hide the whole picture: it means the person beside it.
    """
    weak = [(s["start"], s["end"]) for s in cluster if _model_only(s) and not s.get("regions") and s["score"] < rule["thresholds"]["review"]]
    known = [(s["start"], s["end"]) for s in cluster if s.get("regions") or not _model_only(s) or s["score"] >= rule["thresholds"]["review"]]
    return [(a, b) for a, b in subtract(merge(weak), merge(known)) if _same_shot(a, b, shots)]


def _reach(own: tuple[float, float], span: tuple[float, float], blinks: list[tuple[float, float]]) -> tuple[float, float]:
    """span, extended over the gaps that begin or end where the sighting own does."""
    a, b = span
    for g0, g1 in blinks:
        if own[0] < g0 <= own[1] + 0.02:
            b = max(b, g1)
        if own[0] - 0.02 <= g1 < own[1]:
            a = min(a, g0)
    return a, b


def _model_only(s: dict) -> bool:
    return s["modality"] in ("visual", "audio")


def _looked_at(s: dict, reviewed: list[tuple[float, float]]) -> bool:
    """The whole finding was reviewed. A part that nobody saw keeps the finding open."""
    return sum(overlap((s["start"], s["end"]), r) for r in reviewed) >= (s["end"] - s["start"]) - 0.02


def _after_review(group: list[dict], reviewed: list[tuple[float, float]]) -> list[dict]:
    """Where an agent or person looked and gave their own finding, it replaces the model's rough one."""
    own = [(s["start"], s["end"]) for s in group if not _model_only(s)]
    return [s for s in group if not (_model_only(s) and _looked_at(s, reviewed) and any(overlap((s["start"], s["end"]), o) > 0 for o in own))]


def _confidence(cluster: list[dict]) -> float:
    """Best single score, plus a little when independent kinds of evidence agree."""
    best = max(s["score"] for s in cluster)
    kinds = {(s["modality"], s.get("provider")) for s in cluster if s["score"] >= 0.4}
    return round(min(0.99, best + 0.04 * (len(kinds) - 1)) if len(kinds) > 1 else best, 4)


def _visual_decision(
    cluster: list[dict],
    rule: dict,
    policy: Policy,
    ctx: Context,
    reviewed: list[tuple[float, float]],
    cards: list[dict],
    duration: float,
    notes: list[dict],
    tracker: Tracker | None,
) -> dict | None:
    confidence = _confidence(cluster)
    start, end = min(s["start"] for s in cluster), max(s["end"] for s in cluster)
    label = max(cluster, key=lambda s: s["score"])["label"]
    if confidence < rule["thresholds"]["review"]:
        notes.append(
            {"kind": "below_threshold", "start": round(start, 3), "end": round(end, 3), "label": label,
             "score": confidence, "text": f"Weak {label} signal under the review threshold of {rule['id']}; not edited"}
        )  # fmt: skip
        return None

    reasons: list[str] = []
    certain = confidence >= rule["thresholds"]["apply"]
    template = rule["actions"]
    status = "approved"
    if not certain:
        mode = rule["on_uncertain"]["mode"]
        status = "pending" if mode == "flag_only" else "provisional"
        if mode == "apply_provisional":
            template = rule["on_uncertain"]["actions"]
        reasons.append(f"confidence {confidence:.2f} is below the {rule['thresholds']['apply']:.2f} needed to act on its own")

    s, e = _pad((start, end), rule, ctx.shots, duration)
    removing = any(a["type"] == "remove_segment" for a in template)
    if removing:
        s, e = _snap(s, e, ctx.shots, next(a for a in template if a["type"] == "remove_segment"))

    decision: dict = {
        "id": "",
        "start": round(s, 4),
        "end": round(min(e, duration), 4),
        "category": label if rule["id"] != "R2" else "intimate_scene",
        "policy_rule": rule["id"],
        "actions": [],
        "confidence": confidence,
        "requires_review": False,
        "status": status,
        "locked": bool(rule.get("mandatory")),
        "reason": f"{rule['id']} {rule['title']}: {label}",
        "signals": [x["id"] for x in cluster],
        "evidence": {
            "sources": sorted({f"{x['modality']}:{x.get('provider', '?')}" for x in cluster}),
            **({"notes": [x["note"] for x in cluster if x.get("note")][:5]} if any(x.get("note") for x in cluster) else {}),
        },
    }
    for a in template:
        if a.get("when") == "picture_hidden":
            continue  # follows from the other actions
        decision["actions"] += _actions(a, cluster, rule, policy, ctx, s, e, tracker, reasons)
    for a in template:
        if a.get("when") == "picture_hidden":
            decision["actions"] += _silence_hidden(decision, a, cluster, ctx, reasons)
    if not decision["actions"] and all(x["modality"] == "audio" or x["label"] == "intimate_audio" for x in cluster):
        notes.append({"kind": "dialogue_kept", "start": decision["start"], "end": decision["end"], "label": label,
                      "text": "Intimate sound overlaps continuous dialogue; nothing was muted. Listen and set a range if needed"})  # fmt: skip
        return None
    if not decision["actions"]:
        # The policy only allows a localised blur here (R4) and nothing says where it goes.
        decision["actions"] = [{"type": "blur_full"}]
        decision["status"] = "pending"
        reasons.append("no region was located; give a region or approve a full-frame blur")

    if removing:
        _story(decision, rule, ctx, cards, reasons)
    decision["requires_review"] = bool(reasons)

    # An agent or person who looked at this range and did not confirm it has the last word on
    # purely model-made findings. Mandatory rules are not affected.
    if all(_model_only(x) and _looked_at(x, reviewed) for x in cluster) and not rule.get("mandatory"):
        decision["status"], decision["requires_review"] = "rejected", False
        decision["review"] = {"reasons": reasons, "resolved_by": "agent_review", "note": "Range reviewed, finding not confirmed"}
    elif reasons:
        decision["review"] = {"reasons": reasons}
    return decision


def _needless(group: list[dict], rule: dict, ctx: Context, action: dict, reviewed: list[tuple[float, float]]) -> tuple[list[dict], list[dict]]:
    """Shots that show the content clearly while nobody says anything: (decisions that remove them, signals that are left).

    The test for "matters to the story" is speech, because it is the only one that can be checked without guessing.
    A reviewer who knows better says so with `relevance`. Whatever is not clear is blurred by the ordinary actions.
    """
    want, shots = rule["without_story"], ctx.shots
    heard = any(ctx.coverage.get(k, {}).get("status") == "done" for k in ("speech", "subtitles"))
    chosen: list[list] = []  # [start, end, signals]
    for a, b in shots:
        inside = [s for s in group if overlap((s["start"], s["end"]), (a, b)) > 0.02]
        if not inside or any(_model_only(s) and _looked_at(s, reviewed) for s in inside):
            continue
        said = {s.get("relevance") for s in inside} - {None}
        seen = sum(e - s for s, e in merge([(max(a, s["start"]), min(b, s["end"])) for s in inside]))
        clear = _confidence(inside) >= want["min_confidence"] and seen >= want.get("min_share", 0.6) * (b - a)
        silent = heard and _silence(ctx.cues, a, b) >= want.get("min_silence", 0.0) and not any(overlap((s["start"], s["end"]), (a, b)) > 0 for s in action.values())
        if "story" in said or not ("none" in said or (clear and silent and all(s.get("evidence", {}).get("certain", True) for s in inside))):
            continue
        last = chosen[-1] if chosen else None
        if last and a - last[1] <= want.get("bridge", 0.0) and not _spoken_in(ctx.cues, last[1], a):
            last[1], last[2] = b, last[2] + inside
        else:
            chosen.append([a, b, inside])
    chosen = [c for c in chosen if c[1] - c[0] <= want.get("max_seconds", 1e9) or any(s.get("relevance") == "none" for s in c[2])]
    out = []
    for a, b, inside in chosen:
        label = inside[0]["label"]
        out.append({
            "id": "", "start": round(a, 4), "end": round(b, 4), "category": label, "policy_rule": rule["id"], "actions": [{"type": "remove_segment"}],
            "confidence": _confidence(inside), "requires_review": False, "status": "approved", "locked": False,
            "reason": f"{rule['id']} {rule['title']}: {label} without dialogue or story", "signals": sorted({x["id"] for x in inside}),
            "evidence": {"sources": sorted({f"{x['modality']}:{x.get('provider', '?')}" for x in inside}),
                         "notes": ["The whole shot shows it and nobody speaks, so the shot is removed instead of blurred"]},
            "story": {"dialogue": [], "impact": "none"},
        })  # fmt: skip
    left = []
    for s in group:
        for x, y in subtract([(s["start"], s["end"])], [(a, b) for a, b, _ in chosen]):
            if y - x > 0.05 or not chosen:
                left.append({**s, "start": x, "end": y})
    return out, left


def _silence(cues: list[dict], a: float, b: float) -> float:
    """How long nobody speaks around a shot, from the last word before it to the first one after it. 0 if somebody speaks in it.

    A short silence is a pause in a conversation: the shot belongs to it, and without it the conversation would jump.
    """
    if _spoken_in(cues, a, b):
        return 0.0
    middle, words = (a + b) / 2, _speech(cues, a - 60.0, b + 60.0)
    return min([s for s, _ in words if s >= middle], default=1e9) - max([e for _, e in words if e <= middle], default=-1e9)


def _spoken_in(cues: list[dict], a: float, b: float) -> bool:
    return sum(overlap(w, (a, b)) for w in _speech(cues, a, b)) > 0.15


def _pad(span: tuple[float, float], rule: dict, shots: list[tuple[float, float]], duration: float) -> tuple[float, float]:
    """Safety margin in time. It stops at a hard cut: beyond it is another picture."""
    pad = rule.get("padding", {})
    s, e = max(0.0, span[0] - pad.get("before", 0.0)), min(duration, span[1] + pad.get("after", 0.0))
    for a, b in shots:
        if a - 0.02 <= span[0] < b - 0.02:
            s = max(s, min(a, span[0]))
        if a + 0.02 < span[1] <= b + 0.02:
            e = min(e, max(b, span[1]))
    return s, e


def _snap(s: float, e: float, shots: list[tuple[float, float]], action: dict) -> tuple[float, float]:
    """Move cut points out to the shot boundaries when they are close enough."""
    if action.get("snap", "shot") == "none" or not shots:
        return s, e
    limit = action.get("max_snap", 6.0)
    for a, b in shots:
        if a <= s < b and s - a <= limit:
            s = a
            break
    for a, b in shots:
        if a < e <= b and b - e <= limit:
            e = b
            break
    return s, e


def _actions(a, cluster, rule, policy, ctx, s, e, tracker, reasons) -> list[dict]:
    kind = a["type"]
    blur = policy.defaults["blur"]
    look = {"style": blur["style"], "strength": blur["strength"], **({"colour": a["colour"]} if "colour" in a else {})}
    if kind == "blur_full":
        return [{"type": kind, **look}]
    seen = [sig for sig in cluster if sig["modality"] != "audio" and sig["label"] != "intimate_audio"]
    if kind == "blur_region" and seen:
        cluster = seen
        regions = []
        located: list[tuple[float, float]] = []  # where a visible region was given
        blinks = _blinks(cluster, ctx.shots)
        edges = [(x["start"], x["end"]) for x in cluster if _model_only(x) and not x.get("regions") and x["end"] - x["start"] <= 0.3]
        edges += _faint(cluster, rule, ctx.shots)
        for sig in cluster:
            for region in sig.get("regions", []):
                if not _on_screen(region):
                    continue
                seed = {**region, "shape": region.get("shape") or a.get("shape") or blur["shape"]}
                own = max(sig["start"], region.get("start", 0.0)), min(sig["end"], region.get("end", 1e9))
                if own[1] <= own[0]:
                    continue
                located.append(own)
                a0, a1 = _reach(own, _pad(own, rule, ctx.shots, e), blinks)
                if not seed.get("tracked") and tracker:
                    # Track through a short unlocated tail AND its safety margin.
                    # Never borrow a position from the far side of a shot boundary.
                    for lo, hi in edges:
                        if abs(hi - own[0]) < 0.001 and _same_shot(lo, own[0] + 0.05, ctx.shots):
                            a0 = min(a0, _pad((lo, hi), rule, ctx.shots, e)[0])
                        if abs(lo - own[1]) < 0.001 and _same_shot(own[1] - 0.05, hi, ctx.shots):
                            a1 = max(a1, _pad((lo, hi), rule, ctx.shots, e)[1])
                    seed = tracker({**seed, "start": round(own[0], 4), "end": round(own[1], 4)}, a0, a1)
                    # A dense track can already cover a brief detector gap at the edge
                    # of this shot. Lost tracks still carry their full-frame fallback.
                    if seed.get("tracked") and not seed.get("lost") and "start" in seed and "end" in seed:
                        located.extend((lo, hi) for lo, hi in edges if seed["start"] <= lo and hi <= seed["end"])
                seed = pad_region(seed, a.get("padding", blur["padding"]))
                if seed.get("lost"):
                    reasons.append("tracking was lost for part of the range; the blur was widened there")
                regions.append(seed)
        seen_at = merge([(sig["start"], sig["end"]) for sig in cluster])
        for u0, u1 in subtract(seen_at, located) if regions else []:
            # Something was seen here but nobody said where: hide the whole frame, or ask when the rule forbids that.
            if u1 - u0 <= 0.02:
                continue
            if a.get("fallback", "blur_full") == "flag":
                reasons.append(f"nothing was located between {u0:.2f} s and {u1:.2f} s, so that part is not blurred")
                continue
            alone = [g for g in blinks if not any(own[0] < g[0] <= own[1] + 0.02 or own[0] - 0.02 <= g[1] < own[1] for own in located)]
            f0, f1 = _reach((u0, u1), _pad((u0, u1), rule, ctx.shots, e), alone)
            full = {"start": round(f0, 4), "end": round(f1, 4), "shape": "rect", "tracked": True}
            regions.append({**full, "keyframes": [{"t": full["start"], "box": [0, 0, 1, 1]}]})
        if regions:
            return [{"type": kind, "regions": regions, **look, "feather": blur["feather"]}]
        if a.get("fallback", "blur_full") == "flag":
            return []
        return [{"type": "blur_full", **look, "note": "no region was located"}]
    if kind == "mute_audio":
        if policy.rule("R1") is rule or not a.get("keep_safe_dialogue"):
            return [{"type": kind, "mode": "mute", "audio_tracks": "all"}]
        return _mute_around_speech(cluster, ctx, [(s, e)], (s, e), reasons)
    return [{"type": kind}] if kind != "blur_region" else []  # sound alone never blurs the picture


def _silence_hidden(decision: dict, action: dict, cluster: list[dict], ctx: Context, reasons: list[str]) -> list[dict]:
    """Where the whole picture is hidden the sound would still tell what happens. Words stay: without a transcript nothing is muted."""
    if not any(ctx.coverage.get(k, {}).get("status") == "done" for k in ("speech", "subtitles")):
        return []
    s, e, hidden = decision["start"], decision["end"], []
    for a in decision["actions"]:
        if a["type"] == "blur_full":
            hidden.append((s, e))
        for r in a.get("regions", []):
            seen = [min(overlap((x, x + w), (0.0, 1.0)), overlap((y, y + h), (0.0, 1.0))) for x, y, w, h in (k["box"] for k in r["keyframes"])]
            if min(seen) >= WHOLE:
                hidden.append((max(s, r.get("start", s)), min(e, r.get("end", e))))
    spans = [x for x in merge(hidden, gap=0.05) if x[1] - x[0] >= PAUSE]  # a blow in the middle of a fight does not make it stutter
    return _mute_around_speech(cluster, ctx, spans, (s, e), reasons) if spans else []


def _on_screen(region: dict) -> bool:
    """Whether any part of the region is ever inside the picture."""
    for k in region["keyframes"]:
        x, y, w, h = k["box"]
        if overlap((x, x + w), (0.0, 1.0)) * overlap((y, y + h), (0.0, 1.0)) > 1e-5:
            return True
    return False


def _mute_around_speech(cluster: list[dict], ctx: Context, spans: list[tuple[float, float]], within: tuple[float, float], reasons: list[str]) -> list[dict]:
    """Silence the spans of a decision (R2: intimate sound, R5: where nothing is left to see), keep unrelated speech audible.

    Each audio track is judged by its own transcript. Without one there is no way to tell sound
    and speech apart, so the track is muted completely. When people talk through a scene that only
    looks intimate, the short pauses between their lines stay: muting each makes the background stutter.
    """
    own = {c.get("track") for c in ctx.cues}
    heard = {x["audio_track"] for x in cluster if x["label"] == "intimate_audio" and x.get("audio_track") is not None}
    only_sound = all(x["label"] == "intimate_audio" for x in cluster)
    talking = all(x["label"] == "intimacy" for x in cluster)
    plans: dict[tuple, list[int]] = {}
    for t in ctx.audio_tracks or []:
        if only_sound and heard and t not in heard:
            continue
        # Subtitle cues belong to no track. They stand in where the track itself was not transcribed.
        cues = [c for c in ctx.cues if c.get("track") == (t if t in own else None)]
        quiet = []
        for s, e in spans:
            speech = [(w0 - 0.12, w1 + 0.15) for w0, w1 in _speech(cues, s, e)]
            quiet += [(a, b) for a, b in subtract([(s, e)], speech) if b - a > (PAUSE if talking and a > s and b < e else 0.25)] if speech else [(s, e)]
        if not quiet and any(x["label"] == "intimate_audio" and x.get("audio_track") in (None, t) for x in cluster):
            reasons.append(f"intimate sound overlaps continuous dialogue on audio track {t}; nothing was muted there")
        if quiet:
            plans.setdefault(tuple((round(x, 3), round(y, 3)) for x, y in quiet), []).append(t)
    out = []
    for ranges, tracks in plans.items():
        every = len(tracks) == len(ctx.audio_tracks or [])
        whole = len(ranges) == 1 and ranges[0] == (round(within[0], 3), round(within[1], 3))
        out.append({"type": "mute_audio", "mode": "mute", "audio_tracks": "all" if every else tracks,
                    **({} if whole else {"ranges": [list(r) for r in ranges]})})  # fmt: skip
    return out


def _speech(cues: list[dict], s: float, e: float) -> list[tuple[float, float]]:
    spans = []
    for c in cues:
        if overlap((c["start"], c["end"]), (s, e)) <= 0:
            continue
        words = c.get("words")
        spans += [(w["start"], w["end"]) for w in words] if words else [(c["start"], c["end"])]
    return merge(spans, gap=0.35)


def pad_region(region: dict, pad: float) -> dict:
    """Grow every box by a fraction of its size on each side."""
    keys = []
    for k in region["keyframes"]:
        x, y, w, h = k["box"]
        x0, y0, x1, y1 = (min(1.25, max(-0.25, v)) for v in (x - w * pad, y - h * pad, x + w * (1 + pad), y + h * (1 + pad)))
        keys.append({"t": round(k["t"], 4), "box": [round(v, 5) for v in (x0, y0, max(0.001, x1 - x0), max(0.001, y1 - y0))]})
    return {**region, "keyframes": keys}


def reading_time(text: str, rule: dict) -> float:
    """How long a card stays: 15 characters or 2.6 words a second, whichever takes longer, plus the fades and a moment to look up.

    Netflix allows 17 characters a second for children, the BBC 160 to 180 words a minute.
    """
    seconds = 1.8 + max(len(text) / 15.0, len(text.split()) / 2.6)
    return round(min(rule.get("max_seconds", 16.0), max(rule.get("card_seconds", 3.5), seconds)), 1)


def _story(decision: dict, rule: dict, ctx: Context, cards: list[dict], reasons: list[str]) -> None:
    """R1 + R7: what the viewer loses with the cut, and whether a story card is needed."""
    span = (decision["start"], decision["end"])
    lost = [c for c in ctx.cues if overlap((c["start"], c["end"]), span) > 0.2 and c.get("text", "").strip()]
    story: dict = {
        "dialogue": [
            {"cue": c.get("id"), "start": round(c["start"], 2), "end": round(c["end"], 2), "text": ctx.mask(c["text"])[:240]} for c in lost[:40]
        ]
    }
    known = ctx.coverage.get("speech", {}).get("status") == "done" or ctx.coverage.get("subtitles", {}).get("status") == "done"
    card = next((c for c in cards if overlap((c["start"], c["end"]), span) > 0), None)
    if card and "none" in card:
        story["impact"], story["note"] = "none", card["none"]
    elif card:
        story["card"] = {k: card[k] for k in ("text", "language", "grounded_in", "keep_dialogue") if k in card}
        story["card"]["text"] = ctx.mask(card["text"])
        story["card"]["seconds"] = reading_time(story["card"]["text"], rule.get("story", {}))
        story["impact"] = "possible"
        unsupported = not card.get("grounded_in") and not card.get("keep_dialogue")
        if unsupported:
            reasons.append("the story card names no supporting dialogue (grounded_in); confirm that it is accurate")
        if len(card["text"].split()) > rule.get("story", {}).get("max_words", 45):
            reasons.append("the story card is longer than the policy allows")
    elif lost:
        story["impact"] = "possible"
        reasons.append(f"{len(lost)} line(s) of dialogue are removed; add a story card if the plot needs them, or approve without one")
    else:
        story["impact"] = "none" if known else "unknown"
        if not known:
            reasons.append("dialogue was not analysed, so lost story information cannot be ruled out")
    decision["story"] = story


# --- language (R6) ---


def _profanity(group: list[dict], rule: dict, policy: Policy, notes: list[dict]) -> list[dict]:
    """One decision per spoken word or phrase, and one per subtitle cue not covered by speech."""
    out: list[dict] = []
    pad, fade = rule.get("padding", {}), policy.defaults["mute"]["fade"]
    spoken = sorted((s for s in group if s["modality"] != "subtitle"), key=lambda s: s["start"])
    written = [s for s in group if s["modality"] == "subtitle"]
    for s in spoken:
        ev = s.get("evidence", {})
        if s["score"] < rule["thresholds"]["review"]:
            notes.append(
                {"kind": "below_threshold", "start": s["start"], "end": s["end"], "label": "profanity", "score": s["score"],
                 "text": f"Barely recognised {ev.get('masked', 'word')}; not censored. Listen to this moment"}
            )  # fmt: skip
            continue
        sure = s["score"] >= rule["thresholds"]["apply"]
        reasons = []
        if ev.get("timing") == "estimated":
            reasons.append("position estimated from the subtitle; speech recognition did not hear the word, check the timing")
        elif not sure:
            why = "ambiguous word" if ev.get("certainty") == "unsure" else f"low recognition confidence {s['score']:.2f}"
            reasons.append(f"{why}: censored to be safe, confirm it")
        start, end = max(0.0, s["start"] - pad.get("before", 0.06)), s["end"] + pad.get("after", 0.08)
        # Padding may use the silence next to the word but only a sliver of its neighbours. Recognisers
        # place words some 60 ms early, so without exact edges the end needs more room than the start.
        early, late = (0.02, 0.02) if ev.get("edges") == "forced" else (0.0, 0.07)
        if ev.get("prev_end") is not None:
            start = max(start, min(s["start"], ev["prev_end"] - early))
        if ev.get("next_start") is not None:
            end = min(end, max(s["end"], ev["next_start"] + late))
        mode = rule["language"]["default_mode"]
        chosen = _censor_mode(s, ev) if mode == "auto" else mode
        track = s.get("audio_track")
        out.append(
            {
                "id": "",
                "start": round(start, 4),
                "end": round(end, 4),
                "category": "profanity",
                "policy_rule": rule["id"],
                "actions": [
                    {"type": "mute_audio", "mode": chosen, "audio_tracks": "all" if track is None else [track], "fade": fade},
                    {"type": "mask_subtitle"},
                ],
                "confidence": round(s["score"], 4),
                "requires_review": bool(reasons),
                "status": "provisional" if reasons else "approved",
                "locked": sure and ev.get("certainty") != "unsure",
                "reason": f"{rule['id']} {rule['title']}: {ev.get('category', 'profanity')}",
                "signals": [s["id"]],
                "evidence": {k: v for k, v in ev.items() if k in ("masked", "category", "certainty", "language", "timing")},
                **({"review": {"reasons": reasons}} if reasons else {}),
            }
        )
    for s in written:
        ev = s.get("evidence", {})
        unsure = s["score"] < rule["thresholds"]["apply"]
        out.append(
            {
                "id": "",
                "start": round(s["start"], 4),
                "end": round(s["end"], 4),
                "category": "profanity",
                "policy_rule": rule["id"],
                "actions": [{"type": "mask_subtitle", "source": s.get("subtitle", {})}],
                "confidence": round(s["score"], 4),
                "requires_review": unsure,
                "status": "provisional" if unsure else "approved",
                "locked": not unsure,
                "reason": f"{rule['id']} {rule['title']}: subtitle text",
                "signals": [s["id"]],
                "evidence": {k: v for k, v in ev.items() if k in ("masked", "category", "certainty", "language")},
                **({"review": {"reasons": ["ambiguous word: masked to be safe, confirm it"]}} if unsure else {}),
            }
        )
    return out


def _censor_mode(s: dict, ev: dict) -> str:
    """Beep or mute, decided per word.

    A gap in the middle of running speech sounds like a dropout, so it gets a beep. A word next
    to a pause can be muted without anyone noticing, which protects the mood of quiet scenes.
    """
    before = s["start"] - ev["prev_end"] if ev.get("prev_end") is not None else 9.0
    after = ev["next_start"] - s["end"] if ev.get("next_start") is not None else 9.0
    return "beep" if before < 0.2 and after < 0.2 and s["end"] - s["start"] >= 0.18 else "mute"


def _story_budget(edl: dict, policy: Policy, duration: float) -> None:
    removed = merge([(d["start"], d["end"]) for d in edl["decisions"] if d["status"] == "approved" and d["actions"][0]["type"] == "remove_segment"])
    total = sum(e - s for s, e in removed)
    limit = policy.data["story_preservation"].get("max_removed_fraction", 1.0)
    if total > limit * duration:
        edl["notes"].append(
            {"kind": "story_budget", "text": f"Cuts remove {total:.0f} s ({total / duration:.0%}), above the {limit:.0%} the policy "
             "considers compatible with story preservation. Review the cuts before rendering."}
        )  # fmt: skip
        for d in edl["decisions"]:
            if d["actions"][0]["type"] == "remove_segment" and d["status"] == "approved":
                d["requires_review"] = True
                d.setdefault("review", {}).setdefault("reasons", []).append("total length of cuts is above the policy budget")
