"""FFmpeg backend.

The picture is rendered in chunks that are cached by content, so an interrupted job resumes
and a changed decision only re-renders the chunks it touches. When no picture edit is needed
the original video stream is copied bit for bit. Everything is written under private names and
checked first; the finished files appear only when the whole job succeeded.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import numpy as np

from ...core.errors import MissingDependency, ProcessFailed, PureCutError, UsageError
from ...core.lexicon import get_lexicon
from ...core.media import FrameTable, MediaInfo, probe
from ...core.policy import Policy
from ...core.proc import Pipe, Progress, ffmpeg_base, ffmpeg_names, no_progress, run, tool
from ...core.resolve import BlurOp, RenderPlan
from ...core.timeline import CardItem, SourceItem, merge
from ...core.workspace import Workspace, free_space, stable_hash
from ...editors import audio as audio_edit
from ...editors import subtitles as subs_edit
from ...editors.masks import MaskPainter, longest_side, mask_size
from .hdr import read_static, x265_params

RENDER_VERSION = 6
BLUR_LOOK = 3  # raised when a blur looks different, so that only blurred pieces are made again
CELLS = 10  # this many patches along the longest side of what is hidden. People recognise a scene in 32 x 32 coloured pixels
MAX_CHUNK = 60.0  # seconds
MP4 = (".mp4", ".m4v", ".mov")
CONTAINERS = (*MP4, ".mkv")


@dataclass
class Options:
    encoder: str = "auto"
    crf: int | None = None
    preset: str = "medium"
    smart_copy: bool = False
    jobs: int = 1
    blur_style: str | None = None


@dataclass(frozen=True)
class Chunk:
    kind: str  # encode | blur | copy | card
    f0: int = 0
    f1: int = 0
    card: CardItem | None = None


@dataclass
class RenderResult:
    output: Path
    sidecars: list[Path]
    subtitles: list[subs_edit.SubtitleResult]
    chunks: dict
    video_mode: str  # copied | encoded | mixed
    audio_mode: dict
    notes: list[str]


# --- encoder choice ---


def _video_codec(info: MediaInfo, opt: Options) -> tuple[list[str], str]:
    v = info.video
    enc = ffmpeg_names("encoders")
    name = opt.encoder
    if name == "auto":
        name = "libx265" if (v.ten_bit or v.hdr) else "libx264"
        if name == "libx265" and name not in enc:
            name = "libx264"
    if name not in enc:
        raise MissingDependency(f"This FFmpeg build has no {name} encoder", hint="Install a full build, or choose --encoder")
    pix = v.pix_fmt.replace("yuvj", "yuv")
    if name in ("libx264", "libx265"):
        if name == "libx265" and not v.ten_bit:
            pix = "yuv420p"
        args = ["-c:v", name, "-preset", opt.preset, "-crf", str(opt.crf if opt.crf is not None else 17 if name == "libx264" else 18)]
        if name == "libx265":
            params = ["log-level=error"]
            if v.color.get("trc") == "smpte2084":
                params += ["hdr10-opt=1", "repeat-headers=1", x265_params(read_static(info))]
            args += ["-x265-params", ":".join(p for p in params if p), "-tag:v", "hvc1"]
    elif name.endswith("_amf"):
        q = str(opt.crf if opt.crf is not None else 19)
        args, pix = ["-c:v", name, "-quality", "quality", "-rc", "cqp", "-qp_i", q, "-qp_p", q, "-qp_b", q], "yuv420p"
    elif name.endswith("_nvenc"):
        args, pix = ["-c:v", name, "-preset", "p5", "-rc", "vbr", "-cq", str(opt.crf if opt.crf is not None else 19), "-b:v", "0"], "yuv420p"
    elif name.endswith("_qsv"):
        args, pix = ["-c:v", name, "-global_quality", str(opt.crf if opt.crf is not None else 19)], "nv12"
    else:
        args, pix = ["-c:v", name], "yuv420p"
    if not pix.startswith(("yuv420p", "yuv422p", "yuv444p", "nv12")):
        pix = "yuv420p"
    for flag, key in (("-color_primaries", "primaries"), ("-color_trc", "trc"), ("-colorspace", "space"), ("-color_range", "range")):
        if v.color.get(key):
            args += [flag, v.color[key]]
    return args, pix


def _timescale(fps: Fraction, cfr: bool) -> int:
    if not cfr:
        return 90000
    n = fps.numerator
    return n if n >= 10000 else n * math.ceil(10000 / n)


# --- chunk planning ---


def plan_chunks(plan: RenderPlan, frames: FrameTable, info: MediaInfo, opt: Options) -> list[Chunk]:
    fps = float(frames.fps)
    spans = [frames.span(a, b) for a, b in merge([(op.start, op.end) for op in plan.blurs], gap=1.0)]
    limit = max(1, round(MAX_CHUNK * fps))
    out: list[Chunk] = []
    for item in plan.timeline.items:
        if isinstance(item, CardItem):
            out.append(Chunk("card", card=item))
            continue
        pos = item.f0
        for a, b in spans:
            a, b = max(a, item.f0), min(b, item.f1)
            if b <= a or b <= pos:
                continue
            a = max(a, pos)
            if a > pos:
                out += _plain(pos, a, frames, opt)
            out += [Chunk("blur", s, min(b, s + limit)) for s in range(a, b, limit)]
            pos = b
        if pos < item.f1:
            out += _plain(pos, item.f1, frames, opt)
    return _absorb(out, limit)


def can_mix(info: MediaInfo, codec: list[str], pix: str) -> bool:
    """Copied and encoded video can share one track only if a decoder sees no difference between them."""
    v = info.video
    same = {"libx264": "h264", "libx265": "hevc"}.get(codec[1]) == v.codec and pix == v.pix_fmt
    return same and not v.rotation and v.field_order in ("progressive", "unknown") and v.sar in ("1:1", "0:1", "")


def _plain(f0: int, f1: int, frames: FrameTable, opt: Options) -> list[Chunk]:
    limit = max(1, round(MAX_CHUNK * float(frames.fps)))
    encode = lambda a, b: [Chunk("encode", s, min(b, s + limit)) for s in range(a, b, limit)]  # noqa: E731
    if not opt.smart_copy or frames.damaged:  # copying would copy the damage
        return encode(f0, f1)
    keys = [f0 + int(i) for i in np.flatnonzero(frames.clean[f0:f1])]
    if not keys:
        return encode(f0, f1)
    a = keys[0]
    b = f1 if f1 == len(frames) or frames.clean[f1] else keys[-1]
    if (b - a) / float(frames.fps) < 4.0:  # not worth two extra seams
        return encode(f0, f1)
    return encode(f0, a) + [Chunk("copy", a, b)] + encode(b, f1)


def _absorb(chunks: list[Chunk], limit: int) -> list[Chunk]:
    """Join a very short plain chunk to a following blur chunk: fewer keyframes, same picture."""
    out: list[Chunk] = []
    for c in chunks:
        p = out[-1] if out else None
        if p and p.kind == "encode" and c.kind == "blur" and p.f1 == c.f0 and p.f1 - p.f0 <= 12 and c.f1 - p.f0 <= limit:
            out[-1] = Chunk("blur", p.f0, c.f1)
        elif p and p.kind == "blur" and c.kind == "encode" and p.f1 == c.f0 and c.f1 - c.f0 <= 12 and c.f1 - p.f0 <= limit:
            out[-1] = Chunk("blur", p.f0, c.f1)
        else:
            out.append(c)
    return out


# --- chunk rendering ---


class VideoRenderer:
    def __init__(self, info: MediaInfo, frames: FrameTable, plan: RenderPlan, ws: Workspace, opt: Options):
        self.info, self.frames, self.plan, self.ws, self.opt = info, frames, plan, ws, opt
        self.codec, self.pix = _video_codec(info, opt)
        self.cfr = frames.cfr
        self.scale = _timescale(frames.fps, self.cfr)
        self.dir = ws.path("chunks", "x").parent

    def _ops(self, c: Chunk) -> list[BlurOp]:
        a, b = self.frames.time(c.f0), self.frames.time(c.f1)
        return [op for op in self.plan.blurs if op.start < b + 0.1 and op.end > a - 0.1]

    def _key(self, c: Chunk) -> str:
        ops = [BLUR_LOOK, *((o.start, o.end, o.regions, o.style, o.strength, o.feather, o.colour) for o in self._ops(c))] if c.kind == "blur" else []
        codec = [] if c.kind == "copy" else [self.codec, self.pix, self.opt.blur_style if c.kind == "blur" else None]
        return stable_hash([RENDER_VERSION, self.info.fingerprint, c.kind, c.f0, c.f1, c.card and [c.card, subs_edit.CARD_LOOK], ops, codec, self.scale, *([self.frames.begin(c.f0).take(c.f1 - c.f0)] if self.frames.damaged and not c.card else [])], 20)

    def duration(self, c: Chunk) -> float:
        return c.card.duration if c.card else self.frames.time(c.f1) - self.frames.time(c.f0)

    def count(self, c: Chunk) -> int:
        return round(c.card.duration * float(self.frames.fps)) if c.card else c.f1 - c.f0

    def _tail(self, target: Path) -> list[str]:
        return [*self.codec, "-pix_fmt", self.pix, "-fps_mode", "passthrough", "-an", "-sn", "-dn", "-map_metadata", "-1",
                "-map_chapters", "-1", "-video_track_timescale", str(self.scale), "-f", "mp4", str(target)]  # fmt: skip

    def render(self, c: Chunk) -> Path:
        target = self.dir / f"{self._key(c)}.mp4"
        if target.is_file():
            try:
                self._check(c, target)
                return target
            except (PureCutError, ProcessFailed):
                target.unlink()  # damaged on disk: make it again
        tmp = target.with_name(f"{target.stem}-{uuid.uuid4().hex[:8]}.part")
        try:
            getattr(self, f"_{c.kind}")(c, tmp)
            self._check(c, tmp)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(target)
        return target

    def _check(self, c: Chunk, path: Path) -> None:
        times, want = packet_times(path), self.count(c)
        if len(times) != want:
            raise PureCutError(f"Chunk {c.kind} {c.f0}-{c.f1} has {len(times)} frames, expected {want}", chunk=c.kind)
        if c.kind == "copy":  # the right number of the wrong frames would leave a gap in the times
            gap = np.abs((times - times[0]) - (self.frames.times[c.f0 : c.f1] - self.frames.time(c.f0)))
            if gap.max() > 0.25 / float(self.frames.fps):
                raise PureCutError(f"Frames {c.f0}-{c.f1} cannot be copied without their neighbours", chunk=c.kind)

    def _encode(self, c: Chunk, tmp: Path) -> None:
        begin = self.frames.begin(c.f0)
        run(ffmpeg_base() + [*begin.seek, "-i", self.info.path, "-map", f"0:{self.info.video.index}",
                             "-vf", begin.take(c.f1 - c.f0), *self._tail(tmp)])  # fmt: skip

    def _copy(self, c: Chunk, tmp: Path) -> None:
        seek = ["-ss", f"{self.frames.time(c.f0) + 0.25 / float(self.frames.fps):.6f}"] if c.f0 else []
        run(ffmpeg_base() + [*seek, "-i", self.info.path, "-map", f"0:{self.info.video.index}", "-c", "copy",
                             "-frames:v", str(c.f1 - c.f0), "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
                             "-avoid_negative_ts", "make_zero", "-video_track_timescale", str(self.scale), "-f", "mp4", str(tmp)])  # fmt: skip

    def _card(self, c: Chunk, tmp: Path) -> None:
        v, card = self.info.video, c.card
        ass = self.dir / f"{tmp.stem}.ass"
        ass.write_text(subs_edit.card_ass(card.text, v.width, v.height, card.duration, card.language), encoding="utf-8")
        sar = v.sar.replace(":", "/") if v.sar not in ("0:1", "") else "1/1"
        rate = self.frames.fps
        src = f"color=c=black:s={v.width}x{v.height}:r={rate.numerator}/{rate.denominator}:d={card.duration + 1:.3f}"
        # A relative file name avoids drive letters and colons inside the filter string.
        run(ffmpeg_base() + ["-f", "lavfi", "-i", src, "-vf", f"subtitles={ass.name},setsar={sar},format={self.pix}",
                             "-frames:v", str(self.count(c)), *self._tail(tmp.resolve())], cwd=self.dir)  # fmt: skip
        ass.unlink(missing_ok=True)

    def _blur(self, c: Chunk, tmp: Path) -> None:
        v, ops, n = self.info.video, self._ops(c), c.f1 - c.f0
        begin = self.frames.begin(c.f0)
        w, h, fps = v.width, v.height, self.frames.fps
        mw, mh = mask_size(w, h)
        styles = {op.style for op in ops}
        style = self.opt.blur_style or next(s for s in ("solid", "pixelate", "blur") if s in styles or s == "blur")
        # Detail finer than a cell is averaged away, it cannot be sharpened back. A cell grows with what it hides:
        # patches that make a small wound unreadable leave the shape of a body that fills the picture.
        a, b = self.frames.time(c.f0), self.frames.time(c.f1)
        cell = max([8.0, *(max(w / 32, longest_side(op, w, h, a, b) / CELLS) * op.strength for op in ops)])
        colour = min((op.colour for op in ops), default=1.0)
        fade = f",hue=s={colour:.3f}" if colour < 1.0 else ""
        bw, bh = max(2, round(w / cell / 2) * 2), max(2, round(h / cell / 2) * 2)
        if style == "solid":
            hide = "lutyuv=y=minval:u=(maxval+minval)/2:v=(maxval+minval)/2"
        elif style == "pixelate":
            hide = f"scale={bw}:{bh}:flags=area{fade},scale={w}:{h}:flags=neighbor"
        else:
            # gblur can corrupt very narrow planes (including subsampled chroma).
            # Average into cells first, then smooth on a wider grid at the same physical radius.
            factor = max(4, math.ceil(32 / bw))
            hide = (f"scale={bw}:{bh}:flags=area,scale={bw*factor}:{bh*factor}:flags=bilinear,"
                    f"gblur=sigma={1.1*factor:.2f}:steps=3{fade},scale={w}:{h}:flags=bilinear")
        base = "yuv444" if "444" in self.pix else "yuv422" if "422" in self.pix else "yuv420"
        fmt = {"yuv420": "yuv420p10", "yuv422": "yuv422p10", "yuv444": "yuv444p10"}[base] if v.ten_bit else base
        graph = (
            f"[0:v]{begin.take(n)},format={self.pix},split[a][b];"
            f"[b]{hide},format=yuva{base[3:]}p[hid];"
            # Masks lead by 0.4 frame so that rounding never pairs a frame with the mask before it.
            f"[1:v]settb=AVTB,setpts=PTS-0.4/(FR*TB),scale={w}:{h}:flags=bilinear,format=gray[m];"
            f"[hid][m]alphamerge[top];[a][top]overlay=format={fmt},trim=end_frame={n},format={self.pix}[o]"
        )  # the final trim drops frames overlay would add if a mask outlives the picture
        cmd = ffmpeg_base() + [*begin.seek, "-i", self.info.path, "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{mw}x{mh}",
                               "-r", f"{fps.numerator}/{fps.denominator}", "-i", "pipe:0", "-filter_complex", graph, "-map", "[o]",
                               *self._tail(tmp)]  # fmt: skip
        painter = MaskPainter(ops, (mw, mh), float(fps))
        with Pipe([a for a in cmd if a != "-nostdin"], stdin=True) as pipe:
            for a, b in self._mask_times(c):
                if not pipe.write(painter.paint(a, b).tobytes()):
                    break  # ffmpeg has all the frames it needs; finish() reports real failures

    def _mask_times(self, c: Chunk) -> list[tuple[float, float]]:
        """For each mask frame, the time during which the pictures it is laid over are on screen."""
        times = [self.frames.time(i) for i in range(c.f0, c.f1 + 1)]
        if self.cfr:
            return list(zip(times, times[1:]))
        # Masks run at a constant rate, pictures do not. A picture gets the last mask that is not
        # later than itself (they lead by 0.4 frame), so each mask serves the pictures in its slot.
        fps, slots = float(self.frames.fps), {}
        for a, b in zip(times, times[1:]):
            for slack in (-0.05, 0.05):
                k = math.floor((a - times[0]) * fps + 0.4 + slack)
                x, y = slots.get(k, (a, b))
                slots[k] = min(a, x), max(b, y)
        out = []
        for k in range(max(slots) + 2):
            out.append(slots.get(k, out[-1] if out else (times[0], times[1])))
        return out


def packet_times(path: Path) -> np.ndarray:
    """Presentation times of the video packets in a finished file, in order."""
    res = run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", path])
    rows = (x.strip().rstrip(",") for x in res.stdout.splitlines())
    return np.sort(np.array([float(x) if x not in ("", "N/A") else np.nan for x in rows if x]))


# --- the whole job ---


def sidecar_output(info: MediaInfo, sidecar: str | Path, out: Path) -> Path:
    """movie.en.srt next to film.mp4 becomes film.en.srt."""
    name, stem = Path(sidecar).name, Path(info.path).stem
    return out.with_name(out.stem + (name[len(stem) :] if name.lower().startswith(stem.lower()) else "." + name))


def _guard(target: Path, sources: Iterable[str | Path]) -> None:
    for s in map(Path, sources):
        if target.resolve() == s.resolve() or (target.exists() and s.exists() and target.samefile(s)):
            raise UsageError(f"The output would overwrite the original file {s.name}", hint="Choose another name with -o")


def render(
    info: MediaInfo,
    frames: FrameTable | None,
    plan: RenderPlan,
    policy: Policy,
    ws: Workspace,
    out: Path,
    opt: Options | None = None,
    progress: Progress = no_progress,
) -> RenderResult:
    opt = opt or Options()
    out = Path(out).resolve()
    if out.suffix.lower() not in CONTAINERS:
        raise UsageError(f"Unsupported output type {out.suffix or '(none)'}", hint="Use .mp4, .mkv or .mov")
    originals = [info.path, *info.sidecars, *plan.sidecars]
    sidecars = {s: sidecar_output(info, s, out) for s in plan.sidecars}
    for target in (out, *sidecars.values()):
        _guard(target, originals)
    need = info.size * (2.2 if plan.video_untouched else 3)
    if free_space(out.parent) < need:
        raise PureCutError(
            f"Not enough disk space: about {need / 1e9:.1f} GB is needed next to the output",
            hint="Free some space, or use --workdir and -o on another drive.",
        )
    stage = Path(tempfile.mkdtemp(prefix="render-", dir=ws.path("tmp", "x").parent))  # private to this job
    try:
        return _render(info, frames, plan, policy, ws, out, opt, progress, stage, sidecars)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _render(
    info: MediaInfo, frames: FrameTable | None, plan: RenderPlan, policy: Policy, ws: Workspace, out: Path, opt: Options,
    progress: Progress, stage: Path, sidecars: dict[str, Path],
) -> RenderResult:  # fmt: skip
    notes: list[str] = []
    ext = out.suffix.lower()
    inputs: list[str] = []
    maps: list[str] = []
    codecs: list[str] = []
    n_in = 0
    source_in: int | None = None
    counts: dict[str, int] = {}
    video_mode = "none"

    def source() -> int:
        """Index of the original file as an input, added on first use."""
        nonlocal n_in, source_in
        if source_in is None:
            inputs.extend(["-i", info.path])
            source_in, n_in = n_in, n_in + 1
        return source_in

    if info.video:
        if plan.video_untouched:
            maps += ["-map", f"{source()}:{info.video.index}"]
            video_mode = "copied"
        else:
            r = VideoRenderer(info, frames, plan, ws, opt)
            if opt.smart_copy and not can_mix(info, r.codec, r.pix):
                notes.append("This video cannot be copied in parts, so all of it was encoded")
                r.opt = opt = replace(opt, smart_copy=False)
            listing, counts = _render_chunks(r, plan, opt, progress, notes, stage)
            video_mode = "mixed" if counts.get("copy") else "encoded"
            first = plan.timeline.items[0]
            if frames.time(0) > 1e-4 and isinstance(first, SourceItem) and first.f0 == 0:  # the picture starts late, and still does
                inputs += ["-itsoffset", f"{frames.time(0):.6f}"]
            inputs += ["-f", "concat", "-safe", "0", "-i", str(listing)]
            maps += ["-map", f"{n_in}:v:0"]
            n_in += 1
            codecs += ["-video_track_timescale", str(r.scale)] if ext in MP4 else []
        codecs += ["-c:v", "copy"]
        if info.video.codec == "hevc" and video_mode == "copied" and ext in MP4:
            codecs += ["-tag:v", "hvc1"]

    lang = policy.rule("R6")["language"]
    fade = policy.defaults["mute"]["fade"]
    audio_mode: dict[int, str] = {}
    meta: list[str] = []
    a_out = 0
    for stream in info.audio:
        if stream.ordinal not in plan.audio_tracks:
            audio_mode[stream.ordinal] = "dropped"
            continue
        if plan.audio_untouched(stream.ordinal):
            maps += ["-map", f"{source()}:{stream.index}"]
            codecs += [f"-c:a:{a_out}", "copy"]
            audio_mode[stream.ordinal] = "copied"
        else:
            path = _audio(info, stream, plan, ws, ext, lang["beep"], fade, progress)
            inputs += ["-i", str(path)]
            maps += ["-map", f"{n_in}:a:0"]
            codecs += [f"-c:a:{a_out}", "copy"]
            n_in += 1
            audio_mode[stream.ordinal] = "edited"
        meta += [f"-metadata:s:a:{a_out}", f"language={stream.language}"]
        if stream.title:
            meta += [f"-metadata:s:a:{a_out}", f"title={stream.title}"]
        meta += [f"-disposition:a:{a_out}", "default" if stream.default or (a_out == 0 and not any(a.default for a in info.audio)) else "0"]
        a_out += 1

    lexicon = get_lexicon(policy.languages, plan.terms)
    mask = next((a.get("replacement", "***") for a in policy.rule("R6")["actions"] if a["type"] == "mask_subtitle"), "***")
    sub_results: list[subs_edit.SubtitleResult] = []
    s_out = 0
    tmp = ws.path("tmp", "x").parent  # extracted subtitles are cached here
    for stream in info.subtitles:
        if stream.ordinal not in plan.subtitle_tracks:
            continue
        edited, res = subs_edit.edit(subs_edit.extract(info, stream, tmp), plan.timeline, lexicon, mask, plan.cues)
        sub_results.append(res)
        path = stage / f"edited-{stream.ordinal}{'.ass' if stream.codec in ('ass', 'ssa') else '.srt'}"
        if not len(edited):
            notes.append(f"Subtitle track {stream.ordinal} is empty after editing and was left out")
            continue
        subs_edit.save(edited, path)
        inputs += ["-i", str(path)]
        maps += ["-map", f"{n_in}:0"]
        codecs += [f"-c:s:{s_out}", "mov_text" if ext in MP4 else "ass" if path.suffix == ".ass" else "srt"]
        meta += [f"-metadata:s:s:{s_out}", f"language={stream.language}"]
        if stream.title:
            meta += [f"-metadata:s:s:{s_out}", f"title={stream.title}"]
        flags = "+".join(f for f, on in (("default", stream.default), ("forced", stream.forced)) if on) or "0"
        meta += [f"-disposition:s:{s_out}", flags]
        n_in += 1
        s_out += 1

    ready: list[tuple[Path, Path]] = []  # (staged, final)
    for s, target in sidecars.items():
        src = Path(s)
        if not src.is_file():
            notes.append(f"Subtitle file {src.name} is missing and was skipped")
            continue
        edited, res = subs_edit.edit(subs_edit.load_file(src), plan.timeline, lexicon, mask, plan.cues)
        staged = stage / f"sidecar-{len(ready)}{target.suffix}"
        subs_edit.save(edited, staged)
        ready.append((staged, target))
        sub_results.append(res)

    chapters = _chapters(info, plan, stage)
    inputs += ["-f", "ffmetadata", "-i", str(chapters)]
    progress("mux", 0.0, out.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f".purecut-{uuid.uuid4().hex}{ext}")
    cmd = ffmpeg_base() + [*inputs, *maps, *codecs, *meta, "-map_metadata", "-1", "-map_chapters", str(n_in)]
    if ext in MP4:
        cmd += ["-movflags", "+faststart"]
    cmd += ["-max_interleave_delta", "0", "-metadata", "comment=Edited with PureCut", str(part)]
    try:
        run(cmd)
        _check_output(part, info, plan, frames, video_mode, a_out)
        for staged, target in ready:
            shutil.copyfile(staged, target)
        part.replace(out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    progress("mux", 1.0, out.name)
    return RenderResult(out, [t for _, t in ready], sub_results, counts, video_mode, audio_mode, notes)


def _check_output(path: Path, info: MediaInfo, plan: RenderPlan, frames: FrameTable | None, video_mode: str, tracks: int) -> None:
    """The finished file must hold every frame and track before it gets its final name."""
    got = probe(path)
    if len(got.audio) != tracks:
        raise PureCutError(f"The output has {len(got.audio)} audio track(s), {tracks} expected")
    if not info.video:
        return
    fps = float(frames.fps)
    want = sum(round(i.duration * fps) if isinstance(i, CardItem) else i.f1 - i.f0 for i in plan.timeline.items)
    have = len(packet_times(path))
    if have < want or (have != want and video_mode != "copied"):
        raise PureCutError(f"The output has {have} pictures, {want} expected", hint="Run it again; if it repeats, delete the working files with: purecut clean")


def _render_chunks(r: VideoRenderer, plan: RenderPlan, opt: Options, progress: Progress, notes: list[str], stage: Path) -> tuple[Path, dict]:
    chunks = plan_chunks(plan, r.frames, r.info, opt)
    total = max(1, sum(r.count(c) for c in chunks))
    done = 0
    paths: list[Path] = []

    def one(c: Chunk) -> tuple[Chunk, Path]:
        try:
            return c, r.render(c)
        except (PureCutError, ProcessFailed):
            if c.kind != "copy":
                raise
            # Open GOPs and odd streams cannot always be cut losslessly: encode that part instead.
            return Chunk("encode", c.f0, c.f1), r.render(Chunk("encode", c.f0, c.f1))

    final: list[Chunk] = []
    with ThreadPoolExecutor(max_workers=max(1, opt.jobs)) as pool:
        for c, path in pool.map(one, chunks):
            final.append(c)
            paths.append(path)
            done += r.count(c)
            progress("video", done / total, f"{len(paths)}/{len(chunks)} chunks")
    kinds: dict[str, int] = {}
    for c in final:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
        kinds[f"{c.kind}_frames"] = kinds.get(f"{c.kind}_frames", 0) + r.count(c)
    failed = sum(1 for a, b in zip(chunks, final) if a.kind != b.kind)
    if failed:
        notes.append(f"{failed} segment(s) could not be copied losslessly and were encoded")
    # Explicit durations keep audio and video aligned however each chunk rounds its last frame.
    lines = ["ffconcat version 1.0"]
    for c, p in zip(final, paths):
        lines += ["file '" + p.resolve().as_posix().replace("'", "'\\''") + "'", f"duration {r.duration(c):.9f}"]
    listing = stage / "chunks.txt"
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return listing, kinds


def _audio(info, stream, plan, ws: Workspace, ext: str, beep: dict, fade: float, progress: Progress) -> Path:
    codec = audio_edit.encoder_args(stream, ext)
    ops = [(o.start, o.end, o.mode, o.fill, o.channels) for o in plan.audio if o.applies_to(stream.ordinal)]
    items = [(i.start, i.end) if isinstance(i, SourceItem) else (i.duration, i.audio) for i in plan.timeline.items]
    key = stable_hash([RENDER_VERSION, info.fingerprint, stream.ordinal, ops, items, codec, beep, fade, audio_edit.SOFT], 20)
    suffix = ".mka" if codec[1] in ("flac", "libvorbis", "libopus", "libmp3lame") else ".m4a"
    target = ws.path("audio", f"{key}{suffix}")
    if not target.is_file():
        tmp = target.with_name(f"{uuid.uuid4().hex[:8]}-{target.name}")
        audio_edit.render_track(info, stream, plan, tmp, codec=codec, beep=beep, fade=fade, progress=progress)
        tmp.replace(target)
    return target


def _chapters(info: MediaInfo, plan: RenderPlan, tmp: Path) -> Path:
    esc = lambda s: "".join("\\" + c if c in "=;#\\\n" else c for c in s)  # noqa: E731
    lines = [";FFMETADATA1"]
    for ch in info.chapters:
        spans = plan.timeline.map_interval(ch["start"], ch["end"])
        if spans and spans[-1][1] - spans[0][0] > 0.5:
            lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(spans[0][0] * 1000)}", f"END={round(spans[-1][1] * 1000)}", f"title={esc(ch['title'])}"]
    path = tmp / "chapters.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def output_info(path: Path) -> MediaInfo:
    return probe(path)
