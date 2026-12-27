"""Turn a validated EDL into a conflict-free render plan, whatever backend executes it."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .edl import ACTIVE
from .errors import InvalidEDL
from .lexicon import Lexicon, get_lexicon
from .media import FrameTable, MediaInfo
from .policy import Policy
from .timeline import CardItem, Item, SourceItem, Timeline, merge, overlap, subtract


@dataclass(frozen=True)
class BlurOp:
    start: float
    end: float
    regions: tuple[dict, ...]  # empty: whole frame
    style: str
    strength: float
    feather: float
    decision: str
    colour: float = 1.0  # how much of the colour stays: blood is known by its red however soft the picture is


@dataclass(frozen=True)
class AudioOp:
    start: float
    end: float
    mode: str  # mute | beep
    fill: str
    channels: str
    tracks: tuple[int, ...] | None  # None: every track
    decision: str

    def applies_to(self, track: int) -> bool:
        return self.tracks is None or track in self.tracks


@dataclass(frozen=True)
class CueRule:
    """A decision about one subtitle cue, for what the word list alone would get wrong."""

    source: str | None  # "stream:0", "file:movie.en.srt"; None: any subtitle
    start: float
    end: float
    keep: bool  # True: an ambiguous word was reviewed and stays. False: hide the cue even if no known word is in it
    decision: str


@dataclass
class RenderPlan:
    timeline: Timeline
    blurs: list[BlurOp]
    audio: list[AudioOp]
    removed: list[tuple[float, float]]
    audio_tracks: list[int]
    subtitle_tracks: list[int]
    sidecars: list[str]
    terms: tuple[str, ...] = ()  # words to censor on top of the built-in lexicon
    cues: tuple[CueRule, ...] = ()
    conflicts: list[dict] = field(default_factory=list)

    @property
    def video_untouched(self) -> bool:
        return self.timeline.is_identity and not self.blurs

    def audio_untouched(self, track: int) -> bool:
        return self.timeline.is_identity and not any(op.applies_to(track) for op in self.audio)


def build_plan(edl: dict, info: MediaInfo, frames: FrameTable | None, policy: Policy) -> RenderPlan:
    conflicts: list[dict] = []
    active = [d for d in edl["decisions"] if d["status"] in ACTIVE]
    end_of_video = frames.end if frames else info.duration
    end_of_sound = max(end_of_video, info.duration)
    defaults = policy.defaults
    outputs = edl.get("outputs", {})
    terms = tuple(outputs.get("profanity_terms", []))
    lexicon = get_lexicon(policy.languages, terms)

    removals = []
    for d in active:
        for a in d["actions"]:
            if a["type"] == "remove_segment":
                removals.append((max(0.0, d["start"]), min(end_of_video, d["end"]), d, a))
    removals.sort(key=lambda r: r[0])

    # Snap cuts to frames, then join removals that touch or would leave a useless flash between them.
    cuts: list[list] = []  # [f0, f1, [decision ids], card]
    for s, e, d, a in removals:
        if not frames:
            continue
        f0, f1 = frames.span(s, e)
        card = a.get("card") or d.get("story", {}).get("card")
        if cuts:
            prev = cuts[-1]
            gap = frames.time(f0) - frames.time(prev[1])
            if f0 <= prev[1] or gap < defaults["min_keep"]:
                kind = "overlapping_cuts" if f0 <= prev[1] else "short_leftover"
                both = "; only the first story card is shown" if prev[3] and card else ""
                conflicts.append({"kind": kind, "decisions": prev[2] + [d["id"]], "resolution": "merged into one cut" + both})
                prev[1], prev[2] = max(prev[1], f1), prev[2] + [d["id"]]
                prev[3] = prev[3] or card
                continue
        cuts.append([f0, f1, [d["id"]], card])

    items: list[Item] = []
    removed: list[tuple[float, float]] = []
    if frames:
        n, pos = len(frames), 0
        for f0, f1, ids, card in cuts:
            if f0 > pos:
                items.append(SourceItem(0.0 if pos == 0 else frames.time(pos), frames.time(f0), pos, f0))
            removed.append((frames.time(f0) if f0 else 0.0, frames.time(f1)))
            if card:
                items.append(_card(card, ids[0], frames.time(f0), float(frames.fps), lexicon))
            pos = f1
        if pos < n:
            items.append(SourceItem(0.0 if pos == 0 else frames.time(pos), frames.end, pos, n))
    else:
        items = [SourceItem(0.0, info.duration, 0, 0)]
        if removals:
            raise InvalidEDL("Cutting needs a video stream", hint="Audio-only files support mute_audio decisions")
    if not any(isinstance(i, SourceItem) for i in items):
        raise InvalidEDL("The decisions remove the whole video; nothing would be left to render")

    blurs, audio = [], []
    replayed = [i.audio for i in items if isinstance(i, CardItem) and i.audio]
    for d in active:
        s, e = max(0.0, d["start"]), min(end_of_sound, d["end"])
        inside = sum(overlap((s, e), r) for r in removed)
        cut = any(a["type"] == "remove_segment" for a in d["actions"])
        gone = not cut and removed and inside >= (e - s) - 1e-3
        if gone and not any(overlap((s, e), r) > 0 for r in replayed):
            conflicts.append({"kind": "inside_cut", "decisions": [d["id"]], "resolution": "absorbed by the cut"})
            continue
        for a in d["actions"]:
            if gone and a["type"] != "mute_audio":
                continue  # only the sound of this range is heard again, under a story card
            if a["type"] in ("blur_region", "blur_full"):
                blurs.append(
                    BlurOp(
                        s, e,
                        tuple(a["regions"]) if a["type"] == "blur_region" else (),
                        a.get("style", defaults["blur"]["style"]),
                        a.get("strength", defaults["blur"]["strength"]),
                        a.get("feather", defaults["blur"]["feather"]),
                        d["id"],
                        a.get("colour", 1.0),
                    )
                )  # fmt: skip
            elif a["type"] == "mute_audio":
                want = a.get("audio_tracks", "all")
                for rs, re in merge([tuple(r) for r in a.get("ranges", [[s, e]])]):
                    audio.append(
                        AudioOp(
                            max(0.0, rs), re, a["mode"],
                            a.get("fill", defaults["mute"]["fill"]),
                            a.get("channels", defaults["mute"]["channels"]),
                            None if want == "all" else tuple(want),
                            d["id"],
                        )
                    )  # fmt: skip
    plan = RenderPlan(
        timeline=Timeline(items, end_of_video, end_of_sound - end_of_video),
        blurs=sorted(blurs, key=lambda b: b.start),
        audio=_resolve_audio(audio, [a.ordinal for a in info.audio], conflicts),
        removed=removed,
        audio_tracks=list(outputs.get("audio_tracks", [a.ordinal for a in info.audio])),
        subtitle_tracks=list(outputs.get("subtitle_tracks", [])),
        sidecars=list(outputs.get("sidecars", [])),
        terms=terms,
        cues=_cue_rules(edl),
        conflicts=conflicts,
    )
    return plan


def _cue_rules(edl: dict) -> tuple[CueRule, ...]:
    """What reviewers and analyzers decided about single subtitle cues."""
    out = []
    for d in edl["decisions"]:
        if d["status"] == "pending":
            continue
        for a in d["actions"]:
            if a["type"] == "mask_subtitle" and "source" in a:
                out.append(CueRule((a["source"] or {}).get("source"), d["start"], d["end"], d["status"] == "rejected", d["id"]))
    return tuple(out)


def _card(card: dict, decision: str, at: float, fps: float, lexicon: Lexicon) -> CardItem:
    keep = card.get("keep_dialogue")
    span = (float(keep["start"]), float(keep["end"])) if keep else None
    seconds = max(float(card.get("seconds", 5.0)), (span[1] - span[0]) if span else 0.0)
    return CardItem(round(seconds * fps) / fps, lexicon.mask(card["text"])[0], decision, card.get("language", "en"), span, at)


def _resolve_audio(ops: list[AudioOp], tracks: list[int], conflicts: list[dict]) -> list[AudioOp]:
    """Per track, silence wins over a beep, and overlapping operations never stack.

    An operation on all channels goes before one on the centre channel only, whatever its mode:
    the other channels would otherwise keep the original sound.
    """
    out: list[AudioOp] = []
    dropped: set[str] = set()
    for t in tracks:
        group = [replace(op, tracks=(t,)) for op in ops if op.applies_to(t)]
        silent: list[tuple[float, float]] = []
        for mode, channels in (("mute", "all"), ("beep", "all"), ("mute", "center"), ("beep", "center")):
            for op in _union([op for op in group if (op.mode, op.channels) == (mode, channels)]):
                rest = subtract([(op.start, op.end)], silent)
                if mode == "beep" and rest != [(op.start, op.end)]:
                    dropped.add(op.decision)
                out += [replace(op, start=s, end=e) for s, e in rest if e - s > 1e-4]
            silent = merge([(op.start, op.end) for op in out if op.tracks == (t,)])
    for d in sorted(dropped):
        conflicts.append({"kind": "beep_overlap", "decisions": [d], "resolution": "kept the silence, no beep on top of it"})
    return sorted(out, key=lambda op: (op.start, op.tracks))


def _union(ops: list[AudioOp]) -> list[AudioOp]:
    out: list[AudioOp] = []
    for op in sorted(ops, key=lambda o: o.start):
        if out and op.start <= out[-1].end + 0.02:
            p = out[-1]
            out[-1] = AudioOp(p.start, max(p.end, op.end), p.mode, p.fill, p.channels, p.tracks, p.decision)
        else:
            out.append(op)
    return out
