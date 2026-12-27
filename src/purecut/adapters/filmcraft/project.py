"""Translate a resolved PureCut timeline to editable FilmCraft clips, effects and markers."""

from __future__ import annotations

import math
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...core.errors import PureCutError, UsageError
from ...core.lexicon import get_lexicon, is_arabic
from ...core.media import AudioStream, MediaInfo, VideoStream
from ...core.proc import Progress, ffmpeg_base, no_progress, run
from ...core.resolve import BlurOp, RenderPlan
from ...core.timeline import CardItem, SourceItem, Timeline, merge
from ...editors import subtitles
from ...editors.masks import box_at, hull
from .client import FilmCraft

TICKS = 254016000000


@dataclass
class ProjectResult:
    path: Path
    export: Path | None
    notes: list[str]
    version: str


@dataclass(frozen=True)
class _Track:
    """One dialogue track and its own beep track in the review sequence."""

    stream: AudioStream
    item: int
    index: int

    @property
    def name(self) -> str:
        return f"A{self.index + 1}"

    @property
    def beeps(self) -> str:
        return f"A{self.index + 2}"


def _ticks(seconds: float) -> int:
    return round(seconds * TICKS)


def _import(fc: FilmCraft, path: Path) -> int:
    result = fc.tool("media_import", {"paths": [str(path)]})
    if not result.get("items"):
        raise PureCutError(f"FilmCraft could not import {path.name}: {result.get('errors', result)}")
    return result["items"][0]


def _asset(folder: Path, name: str) -> Path:
    """Keep existing projects' linked media intact, even when replacing a project."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, prefix=Path(name).stem + "-", suffix=Path(name).suffix, delete=False) as f:
        return Path(f.name)


def _card(fc: FilmCraft, card: CardItem, v: VideoStream, start: int, notes: list[str]) -> None:
    arabic = card.language.startswith("ar") or is_arabic(card.text)
    text = fc.cmd(
        "graphics.newText", newClip=True, track=1, time=start, seconds=card.duration, text=card.text,
        font="Segoe UI" if arabic else "Arial", size=round(v.height * 0.06),
        position=[0.1 * v.width, 0.42 * v.height], box=[0.8 * v.width, 0.55 * v.height],
    )
    fc.cmd("graphics.set", clip=text["clip"], props={"align": "center"})
    if fc.cmd("graphics.list", clip=text["clip"])["layers"][0]["overflow"]:
        notes.append(f"{card.decision}: text overflows the card. Reduce the font size in FilmCraft.")
    if arabic:
        notes.append(f"{card.decision}: Arabic text retained. Check font availability and right-to-left shaping in FilmCraft.")


def _markers(fc: FilmCraft, edl: dict, timeline: Timeline) -> None:
    """Pin removed decisions to their edit point, including decisions inside a merged cut."""
    for d in edl["decisions"]:
        at = timeline.to_output(d["start"])
        if at is None:
            at = timeline.duration
            for item, offset in zip(timeline.items, timeline.starts):
                if (isinstance(item, CardItem) and item.decision == d["id"]) or (isinstance(item, SourceItem) and item.start >= d["start"]):
                    at = offset
                    break
        rule = d.get("policy_rule") or d.get("rule") or d.get("category", "")
        name = f"[{d['status']}] {d['id']} {rule}"
        comment = f"{d['reason']}\nConfidence {d['confidence']} | Source {d['start']:.3f}–{d['end']:.3f} s"
        fc.cmd("markers.add", target="program", time=_ticks(at), name=name, comment=comment, author="PureCut")


def _effect(fc: FilmCraft, clip: int, v: VideoStream, op: BlurOp) -> int:
    if op.style == "solid":
        name, params = "tint", {"white": "#000000"}
    elif op.style == "pixelate":
        blocks = max(1, round(32 / op.strength))
        name, params = "mosaic", {"horizontal": blocks, "vertical": max(1, round(blocks * v.height / v.width))}
    else:
        name, params = "gaussian_blur", {"blurriness": max(16, v.width / 20 * op.strength), "repeat_edge": True}
    index = fc.cmd("effects.apply", clips=[clip], effect=name)["applied"][0]["index"]
    for key, value in params.items():
        fc.cmd("effects.setParam", clip=clip, effect=index, param=key, value=value)
    return index


def _path(region: dict, t: float, v: VideoStream, feather: float) -> list[list[float]]:
    """Enclose the box and a frame of motion on each side, with feather outside the box."""
    dt = 1 / float(v.rate)
    x, y, w, h = hull(box_at(region, t + k * dt) for k in (-1, 0, 1))
    cx, cy = (x + w / 2) * v.width, (y + h / 2) * v.height
    a, b = w * v.width / 2 + feather + 2, h * v.height / 2 + feather + 2
    if region.get("shape") == "rect":
        return [[cx - a, cy - b], [cx + a, cy - b], [cx + a, cy + b], [cx - a, cy + b]]
    # A circumscribed ellipse (including the polygon approximation's chord error).
    scale = math.sqrt(2) / math.cos(math.pi / 24)
    return [[cx + a * scale * math.cos(i * math.pi / 12), cy + b * scale * math.sin(i * math.pi / 12)] for i in range(24)]


def _mask(fc: FilmCraft, clip: dict, index: int, v: VideoStream, op: BlurOp, region: dict) -> None:
    start, end = clip["sourceIn"] / TICKS, clip["sourceOut"] / TICKS
    _, _, w, h = box_at(region, start)
    feather = op.feather * min(w * v.width, h * v.height)
    target = {"clip": clip["clip"], "effect": index}
    result = fc.cmd("masks.add", **target, shape="polygon", path=_path(region, start, v, feather))
    if not isinstance(result, dict) or result.get("mask") != 0:
        raise PureCutError("No mask was created")
    fc.cmd("masks.set", **target, mask=0, feather=feather, name=op.decision)
    if len(region["keyframes"]) > 1:
        times = [start, *(k["t"] for k in region["keyframes"] if start < k["t"] < end), end]
        for t in times:
            # Explicit keyframes avoid the extra path at the playhead made by toggleAnimation.
            at = clip["start"] + _ticks(t) - clip["sourceIn"]
            path = _path(region, t, v, feather)
            result = fc.cmd("effects.setParam", **target, param="path", mask=0, value=path, time=at, keyframe=True)
            if not isinstance(result, dict) or not result.get("keyframes"):
                raise PureCutError("FilmCraft did not animate the mask")


def _blur(fc: FilmCraft, plan: RenderPlan, v: VideoStream, notes: list[str]) -> None:
    """Split only V1 at validity boundaries, leaving the dialogue continuous."""
    if not plan.blurs:
        return
    ranges = []
    boundaries = set()
    fps = float(v.rate)
    for op in plan.blurs:
        for region in op.regions or ({},):
            a = max(op.start, region.get("start", op.start))
            b = min(op.end, region.get("end", op.end))
            # Source frames with timestamps in [a,b).
            a, b = (math.ceil(t * fps - 1e-5) / fps for t in (a, b))
            if a >= b:
                continue
            ranges.append((_ticks(a), _ticks(b), op, region))
            for t in (a, b):
                at = plan.timeline.to_output(t)
                if at is not None:
                    boundaries.add(round(at * fps))
    edges = {round(t * fps) for t in [*plan.timeline.starts, plan.timeline.duration]}
    for frame in sorted(boundaries - edges):
        fc.cmd("timeline.razor", track="V1", time=_ticks(frame / fps))
    clips = fc.tool("sequence_inspect")["video"][0]["items"]
    for clip in clips:
        for a, b, op, region in ranges:
            if clip["sourceOut"] <= a or clip["sourceIn"] >= b:
                continue
            index = _effect(fc, clip["clip"], v, op)
            if clip["sourceIn"] < a or clip["sourceOut"] > b:
                notes.append(f"{op.decision}: FilmCraft could not isolate the exact range. Hid the whole overlapping clip.")
                continue
            if region:
                try:
                    _mask(fc, clip, index, v, op, region)
                except PureCutError as e:
                    # A mask may already be partially animated. Add an independent unmasked effect.
                    _effect(fc, clip["clip"], v, op)
                    notes.append(f"{op.decision}: mask failed at {clip['start'] / TICKS:.3f} s. Hid the whole frame instead ({e}).")


def _beep(path: Path, seconds: float, rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        second = (6000 * np.sin(2 * np.pi * 1000 * np.arange(rate) / rate)).astype("<i2").tobytes()
        for _ in range(math.ceil(seconds)):
            wav.writeframes(second)


def _audio(fc: FilmCraft, plan: RenderPlan, track: _Track, rate: int, media: Path, notes: list[str]) -> None:
    spans, beeps = [], []
    for op in plan.audio:
        if not op.applies_to(track.stream.ordinal):
            continue
        parts = plan.timeline.map_interval(op.start, op.end)
        for item, at in zip(plan.timeline.items, plan.timeline.starts):
            if isinstance(item, CardItem) and item.audio:
                a, b = item.audio
                x, y = max(a, op.start), min(b, op.end)
                if x < y:
                    parts.append((at + x - a, at + y - a))
        spans.extend(parts)
        if op.mode == "beep":
            beeps.extend(parts)
        if op.channels == "center" or op.fill == "room_tone":
            notes.append(f"{op.decision}: FilmCraft mutes all channels without room tone.")
    if not spans:
        return
    cuts = [(_ticks(a), _ticks(b)) for a, b in merge(spans)]
    for t in sorted({t for pair in cuts for t in pair}):
        if 0 < t < _ticks(plan.timeline.duration):
            fc.cmd("timeline.razor", track=track.name, time=t)
    clips = fc.tool("sequence_inspect")["audio"][track.index]["items"]
    muted = [c["clip"] for c in clips if any(c["start"] < b and c["end"] > a for a, b in cuts)]
    if muted:
        fc.cmd("clip.audioGain", clips=muted, mode="set", db=-96)
    if beeps:
        path = _asset(media, "beep.wav")
        _beep(path, max(b - a for a, b in beeps), rate)
        tone = _import(fc, path)
        for a, b in beeps:
            fc.cmd("timeline.place", item=tone, track=track.beeps, time=_ticks(a), duration=_ticks(b - a), video=False)


def _captions(fc: FilmCraft, info: MediaInfo, plan: RenderPlan, media: Path, notes: list[str]) -> None:
    """Import retimed, censored text into caption tracks for review."""
    if not plan.subtitle_tracks and not plan.sidecars:
        return
    lexicon = get_lexicon(terms=plan.terms)
    with tempfile.TemporaryDirectory() as tmp:
        for source in [*plan.subtitle_tracks, *plan.sidecars]:
            try:
                if isinstance(source, int):
                    sub = subtitles.extract(info, info.subtitles[source], Path(tmp))
                else:
                    sub = subtitles.load_file(source)
                edited, _ = subtitles.edit(sub, plan.timeline, lexicon)
                if edited:
                    path = _asset(media, "captions.srt")
                    subtitles.save(edited, path)
                    fc.cmd("captions.import", path=str(path), name=sub.source, language=sub.language)
                else:
                    notes.append(f"Subtitle {source} has no cues left after editing.")
            except (PureCutError, OSError) as e:
                notes.append(f"Subtitle {source} omitted: {e}")
    notes.append("Caption tracks use plain SRT for review. The FilmCraft video export does not include subtitles.")


def _tracks(fc: FilmCraft, info: MediaInfo, plan: RenderPlan, source: int, media: Path, notes: list[str]) -> list[_Track]:
    tracks = []
    if len(plan.audio_tracks) > 1:
        notes.append("FilmCraft exports one mix. Alternate audio and its matching beep tracks are muted for review.")
    for i, ordinal in enumerate(plan.audio_tracks):
        audio = info.audio[ordinal]
        sound = source
        if len(info.audio) > 1 or audio.codec == "eac3":
            # Isolate the selected stream and avoid FilmCraft's E-AC-3 decoder limitation.
            path = _asset(media, f"dialogue-{ordinal}.wav")
            run(ffmpeg_base() + [
                "-i", info.path, "-map", f"0:{audio.index}", "-af", "aresample=async=1:first_pts=0", "-ac", "2", str(path),
            ])
            sound = _import(fc, path)
            notes.append(f"Audio track {ordinal} decoded to a separate stereo WAV for FilmCraft.")
        elif audio.channels > 2:
            notes.append(f"Audio track {ordinal} uses the FilmCraft stereo mix.")
        tracks.append(_Track(audio, sound, 2 * i))
    return tracks


def _place(fc: FilmCraft, info: MediaInfo, plan: RenderPlan, media: Path, notes: list[str], progress: Progress) -> None:
    v = info.video
    fps = float(v.rate)
    source = _import(fc, Path(info.path).resolve())
    tracks = _tracks(fc, info, plan, source, media, notes)
    rate = tracks[0].stream.sample_rate if tracks else (info.audio[0].sample_rate if info.audio else 48000)
    fc.cmd(
        "file.newSequence", name=Path(info.path).stem, width=v.width, height=v.height, fps=fps, sampleRate=rate,
        video=2, audio=max(1, 2 * len(tracks)),
    )
    if v.ten_bit or v.hdr or v.dolby_vision:
        notes.append("FilmCraft uses a Rec. 709 review sequence. Do not rely on HDR metadata or source bit depth in the H.264 export.")
    if v.rotation or v.sar not in ("1:1", "0:1", ""):
        notes.append("Check orientation and mask alignment. The source has a rotation tag or non-square pixels.")
    for item, offset in zip(plan.timeline.items, plan.timeline.starts):
        progress("filmcraft", offset / plan.timeline.duration, "Placing clips")
        at = _ticks(round(offset * fps) / fps)
        if isinstance(item, CardItem):
            _card(fc, item, v, at, notes)
            if not item.audio:
                continue
            a, b = item.audio
            start, duration = _ticks(a), _ticks(b - a)
        else:
            start = _ticks(round(item.start * fps) / fps)
            duration = _ticks(round(item.duration * fps) / fps)
            linked = bool(tracks and tracks[0].item == source)
            placed = fc.cmd(
                "timeline.place", item=source, time=at, sourceIn=start, duration=duration, track="V1", audioTrack="A1", audio=linked,
            )
            if abs(item.duration * fps - (item.f1 - item.f0)) > 0.01:
                notes.append("FilmCraft uses a constant frame rate. Check timing on variable-rate or offset video.")
            if linked and len(placed["clips"]) == 2:
                continue
        for track in tracks:
            fc.cmd("timeline.place", item=track.item, track=track.name, time=at, sourceIn=start, duration=duration, video=False)
    _blur(fc, plan, v, notes)
    for track in tracks:
        _audio(fc, plan, track, rate, media, notes)
        label = f"{track.stream.ordinal} ({track.stream.language})"
        fc.cmd("timeline.setTrack", track=track.name, name="Audio " + label, muted=track.index != 0)
        fc.cmd("timeline.setTrack", track=track.beeps, name="Beeps " + label, muted=track.index != 0)
    _captions(fc, info, plan, media, notes)


def build_project(
    info: MediaInfo, plan: RenderPlan, edl: dict, out: Path, *,
    export: Path | None = None, overwrite: bool = False, progress: Progress = no_progress,
) -> ProjectResult:
    """Save a review project linked to the untouched source, optionally rendering H.264."""
    out = Path(out).resolve()
    export = Path(export).resolve() if export else None
    if not info.video:
        raise UsageError("FilmCraft projects need a video stream")
    if out.suffix.lower() != ".fcproj":
        raise UsageError("Choose a .fcproj file for the FilmCraft project")
    if export and export.suffix.lower() != ".mp4":
        raise UsageError("Choose an .mp4 file for FilmCraft H.264 export")
    protected = [Path(s).resolve() for s in [info.path, *info.sidecars, *plan.sidecars]]
    for path in (out, export):
        if path is None:
            continue
        if any(path == p or (path.exists() and p.exists() and path.samefile(p)) for p in protected):
            raise UsageError("FilmCraft output would overwrite a source file")
        if path.exists() and not overwrite:
            raise UsageError(f"{path.name} already exists", hint="Choose a new name or enable overwrite.")
        path.parent.mkdir(parents=True, exist_ok=True)

    with FilmCraft() as fc:
        notes = [f"FilmCraft {fc.version} via filmcraft-cli {fc.mode}"]
        _place(fc, info, plan, out.with_name(out.stem + "_media"), notes, progress)
        _markers(fc, edl, plan.timeline)
        fc.cmd("file.saveAs", path=str(out))
        if not out.is_file() or not out.stat().st_size:
            raise PureCutError(f"FilmCraft did not save {out.name}")
        progress("filmcraft", 1.0, out.name)
        if export:
            progress("export", 0.0, export.name)
            fc.cmd(
                "file.exportMedia", path=str(export), format="h264", bitrateMode="crf", crf=18, wait=True,
                timeout=max(120, plan.timeline.duration * 60),
            )
            if not export.is_file() or not export.stat().st_size:
                raise PureCutError(f"FilmCraft did not export {export.name}")
            progress("export", 1.0, export.name)
    return ProjectResult(out, export, list(dict.fromkeys(notes)), fc.version)
