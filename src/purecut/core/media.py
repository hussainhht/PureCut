"""Media inspection: streams, exact frame times, fingerprints.

Every time in PureCut is "seconds since the container start" (pts - format.start_time), so
video, audio and subtitles share one clock whatever offsets the file carries.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from statistics import median_low

import numpy as np

from .errors import InvalidMedia
from .proc import run, tool

TEXT_SUBS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
SIDECAR_EXT = (".srt", ".ass", ".ssa", ".vtt")
AIM = 0.2  # seconds behind a keyframe to aim for: FFmpeg looks 0.13 s before the target in some containers
EDGE = 0.001  # seconds; container clocks and stored times are not more precise than this
# Decoded sound on the shared clock: pads a late start and fills gaps, never stretches, so sample n is at time n / rate.
AUDIO_CLOCK = "aresample=async=1:min_hard_comp=0.01:first_pts=0"


@dataclass
class VideoStream:
    index: int
    codec: str
    width: int  # display orientation (rotation applied), like the frames ffmpeg filters see
    height: int
    fps: str  # exact fraction, e.g. "24000/1001"
    pix_fmt: str
    profile: str = ""
    level: int = 0
    rotation: int = 0
    sar: str = "1:1"
    field_order: str = "progressive"
    bit_rate: int | None = None
    color: dict = field(default_factory=dict)
    hdr: bool = False
    dolby_vision: bool = False

    @property
    def rate(self) -> Fraction:
        return Fraction(self.fps)

    @property
    def ten_bit(self) -> bool:
        return "10" in self.pix_fmt or "12" in self.pix_fmt


@dataclass
class AudioStream:
    index: int
    ordinal: int  # n in 0:a:n
    codec: str
    channels: int
    layout: str
    sample_rate: int
    bit_rate: int | None = None
    language: str = "und"
    title: str = ""
    default: bool = False


@dataclass
class SubtitleStream:
    index: int
    ordinal: int
    codec: str
    language: str = "und"
    title: str = ""
    default: bool = False
    forced: bool = False
    text_based: bool = True


@dataclass
class MediaInfo:
    path: str
    size: int
    mtime_ns: int
    fingerprint: str
    container: str
    duration: float
    start_time: float
    video: VideoStream | None
    audio: list[AudioStream]
    subtitles: list[SubtitleStream]
    attachments: int
    chapters: list[dict]
    sidecars: list[str]
    warnings: list[str]

    timing = None  # the FrameTable, once known, of a file whose time stamps are damaged

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MediaInfo":
        d = dict(d)
        d["video"] = VideoStream(**d["video"]) if d["video"] else None
        d["audio"] = [AudioStream(**a) for a in d["audio"]]
        d["subtitles"] = [SubtitleStream(**s) for s in d["subtitles"]]
        return cls(**d)


def fingerprint(path: str | Path) -> str:
    """Content identity: the whole file up to 256 MiB, 1 MiB from each of 128 places in larger ones."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    block, places = 1 << 20, 128
    with open(path, "rb") as fh:
        if size <= 256 * block:
            while data := fh.read(8 * block):
                h.update(data)
        else:
            for k in range(places):
                fh.seek((size - block) * k // (places - 1))
                h.update(fh.read(block))
    return h.hexdigest()[:32]


def _frac(value: str | None) -> Fraction:
    try:
        f = Fraction(value or "0")
        return f if f > 0 else Fraction(0)
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def probe(path: str | Path) -> MediaInfo:
    path = Path(path).expanduser()
    if not path.is_file():
        raise InvalidMedia(f"File not found: {path}")
    res = run(
        [tool("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json", path],
        check=False,
    )
    try:
        data = json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        data = {}
    if res.returncode != 0 or not data.get("streams"):
        raise InvalidMedia(
            f"Not a readable media file: {path.name}",
            hint="Check that the file is complete and plays in another player.",
            ffprobe=res.stderr.strip()[-400:],
        )
    fmt = data.get("format", {})
    warnings: list[str] = []
    video = None
    audio: list[AudioStream] = []
    subs: list[SubtitleStream] = []
    attachments = 0
    for s in data["streams"]:
        kind, tags, disp = s.get("codec_type"), s.get("tags", {}) or {}, s.get("disposition", {}) or {}
        lang = tags.get("language", "und")
        if kind == "video":
            if disp.get("attached_pic") or s.get("codec_name") in ("png", "bmp") and disp.get("still_image"):
                continue
            if video:
                warnings.append(f"Extra video stream #{s['index']} is not analysed and will not be in the output")
                continue
            video = _video(s, warnings)
        elif kind == "audio":
            audio.append(
                AudioStream(
                    index=s["index"],
                    ordinal=len(audio),
                    codec=s.get("codec_name", "unknown"),
                    channels=int(s.get("channels", 2) or 2),
                    layout=s.get("channel_layout", "") or "",
                    sample_rate=int(s.get("sample_rate", 48000) or 48000),
                    bit_rate=_int(s.get("bit_rate")) or _int(tags.get("BPS")),
                    language=lang,
                    title=tags.get("title", ""),
                    default=bool(disp.get("default")),
                )
            )
        elif kind == "subtitle":
            codec = s.get("codec_name", "unknown")
            subs.append(
                SubtitleStream(
                    index=s["index"],
                    ordinal=len(subs),
                    codec=codec,
                    language=lang,
                    title=tags.get("title", ""),
                    default=bool(disp.get("default")),
                    forced=bool(disp.get("forced")),
                    text_based=codec in TEXT_SUBS,
                )
            )
        elif kind == "attachment":
            attachments += 1
    if not video and not audio:
        raise InvalidMedia(f"No video or audio stream in {path.name}")
    start = float(fmt.get("start_time") or 0.0)
    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0:
        raise InvalidMedia(f"{path.name} has no measurable duration", hint="Remux it first: ffmpeg -i in -c copy out.mkv")
    st = path.stat()
    chapters = [
        {
            "start": float(c["start_time"]) - start,
            "end": float(c["end_time"]) - start,
            "title": (c.get("tags") or {}).get("title", ""),
        }
        for c in data.get("chapters", [])
    ]
    return MediaInfo(
        path=str(path.resolve()),
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        fingerprint=fingerprint(path),
        container=fmt.get("format_name", ""),
        duration=duration,
        start_time=start,
        video=video,
        audio=audio,
        subtitles=subs,
        attachments=attachments,
        chapters=chapters,
        sidecars=[str(p) for p in find_sidecars(path)],
        warnings=warnings,
    )


def _video(s: dict, warnings: list[str]) -> VideoStream:
    rotation, dovi = 0, False
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(round(float(sd["rotation"]))) % 360
        if "DOVI" in sd.get("side_data_type", ""):
            dovi = True
    w, h = int(s["width"]), int(s["height"])
    if rotation in (90, 270):
        w, h = h, w
    r, avg = _frac(s.get("r_frame_rate")), _frac(s.get("avg_frame_rate"))
    rate = r if r and (not avg or abs(float(r - avg)) / float(r) < 0.01) else (avg or r)
    if not rate:
        rate = Fraction(25)
        warnings.append("Frame rate is unknown; 25 fps assumed")
    color = {
        k: s[src]
        for k, src in (
            ("primaries", "color_primaries"),
            ("trc", "color_transfer"),
            ("space", "color_space"),
            ("range", "color_range"),
        )
        if s.get(src) and s[src] not in ("unknown", "reserved")
    }
    order = s.get("field_order", "progressive") or "progressive"
    if order not in ("progressive", "unknown"):
        warnings.append(f"Interlaced video ({order}): re-encoded parts are written as progressive frames")
    if dovi:
        warnings.append("Dolby Vision metadata is lost in re-encoded video; the HDR10/HLG base layer is kept")
    return VideoStream(
        index=s["index"],
        codec=s.get("codec_name", "unknown"),
        width=w,
        height=h,
        fps=f"{rate.numerator}/{rate.denominator}",
        pix_fmt=s.get("pix_fmt", "yuv420p") or "yuv420p",
        profile=str(s.get("profile", "")),
        level=int(s.get("level", 0) or 0),
        rotation=rotation,
        sar=s.get("sample_aspect_ratio", "1:1") or "1:1",
        field_order=order,
        bit_rate=_int(s.get("bit_rate")),
        color=color,
        hdr=color.get("trc") in ("smpte2084", "arib-std-b67"),
        dolby_vision=dovi,
    )


def find_sidecars(path: Path) -> list[Path]:
    """Subtitle files next to the video: movie.srt, movie.en.srt, movie.ar.forced.ass …"""
    stem = path.stem.lower()
    out = []
    try:
        siblings = sorted(path.parent.iterdir())
    except OSError:
        return []
    for p in siblings:
        name = p.name.lower()
        if p.suffix.lower() in SIDECAR_EXT and name.startswith(stem):
            rest = name[len(stem) : -len(p.suffix)]
            if (rest == "" or rest.startswith(".")) and ".purecut" not in rest:  # not the ones PureCut wrote for its own output
                out.append(p)
    return out


@dataclass(frozen=True)
class Start:
    """What makes FFmpeg deliver a certain frame first."""

    seek: list[str]  # options before -i
    skip: int = 0  # frames to throw away after that
    even: Fraction | None = None  # time stamps are useless: number the frames at this rate
    times: np.ndarray | None = None  # and these are the true times from the first frame on

    def take(self, n: int | None = None, shift: float = 0.0, exact: bool = True) -> str:
        """Filter for n frames from there on, with the first one at time `shift`. Not `exact`: only their order matters."""
        if self.even is None:
            return f"trim=end_frame={n},setpts=PTS-STARTPTS"
        rate, last = f"({self.even.numerator}/{self.even.denominator})", "" if n is None else f":end_frame={self.skip + n}"
        count = "N"
        if exact and n is not None:  # pictures that are really missing leave a gap
            t = self.times[:n]
            behind = np.diff((t - t[0]) * float(self.even)) - 1
            count = "(N" + "".join(f"+{behind[k]:.5f}*gte(N,{k + 1})" for k in np.flatnonzero(np.abs(behind) > 0.02)) + ")"
        return f"trim=start_frame={self.skip}{last},setpts='{count}/{rate}/TB+{shift:.6f}/TB'"


class FrameTable:
    """Exact presentation time and keyframe flag of every video frame, read from packets.

    Files joined from streaming segments often give several frames the same time and skip others. FFmpeg then
    distrusts all that follow and shifts them, by an amount that depends on where reading began. For such a file
    `labels` holds the times as stored, `times` the repaired ones, and frames are found by counting from a keyframe.
    """

    def __init__(self, times: np.ndarray, keys: np.ndarray, fps: Fraction, end: float, clean: np.ndarray | None = None,
                 labels: np.ndarray | None = None):  # fmt: skip
        self.labels = labels
        self.times = times
        self.keys = keys
        self.fps = fps
        self.end = end  # presentation end of the last frame
        # Keyframes where the stream can be split: no frame before one is stored after it, or the reverse.
        self.clean = clean if clean is not None else np.zeros(len(times), dtype=bool)

    def __len__(self) -> int:
        return len(self.times)

    @property
    def cfr(self) -> bool:
        if len(self.times) < 3:
            return True
        d = np.diff(self.times)
        return bool(np.max(np.abs(d - float(1 / self.fps))) < 0.0021)

    def span(self, start: float, end: float) -> tuple[int, int]:
        """Frames [f0, f1) that are on screen at any moment of [start, end). At least one frame."""
        # A frame that shares less than a millisecond with the range is a rounding artefact of the range.
        f0 = max(0, int(np.searchsorted(self.times, start + EDGE, side="right")) - 1)
        return f0, max(f0 + 1, int(np.searchsorted(self.times, end - EDGE, side="left")))

    def index_shown_at(self, t: float) -> int:
        """The frame on screen at time t."""
        return int(max(0, np.searchsorted(self.times, t + 1e-6, side="right") - 1))

    def time(self, i: int) -> float:
        return float(self.times[i]) if i < len(self.times) else self.end

    def seek_point(self, i: int) -> float:
        """Where to start reading so that frame i comes first.

        Between the frame and the one before it, but nearer to it: some files count time in whole
        frames, and a point half way would then be rounded to either one.
        """
        return max(0.0, 0.25 * self.time(i - 1) + 0.75 * self.time(i)) if i > 0 else 0.0

    @property
    def damaged(self) -> bool:
        return self.labels is not None

    def anchor(self, i: int) -> int:
        """The last keyframe up to frame i that can be found by its time stamp and starts a self-contained part. 0: the beginning."""
        keys = np.flatnonzero(self.keys[: i + 1])
        for k in keys[::-1]:
            later = np.flatnonzero(self.keys[k + 1 :])
            if self.clean[k] and (not len(later) or self.labels[k + 1 + later[0]] - self.labels[k] > 2 * AIM):
                return int(k)
        return 0

    def begin(self, i: int) -> Start:
        """How to read from frame i on."""
        if not self.damaged:
            return Start(["-ss", f"{self.seek_point(i):.6f}"] if i else [])
        k = self.anchor(i)
        return Start(["-noaccurate_seek", "-ss", f"{self.labels[k] + AIM:.6f}"] if k else [], i - k, self.fps, self.times[i:])

    def save(self, path: Path) -> None:
        buf = io.BytesIO()
        np.savez_compressed(
            buf, times=self.times, keys=self.keys, clean=self.clean, fps=np.array([self.fps.numerator, self.fps.denominator]), end=self.end,
            **({"labels": self.labels} if self.damaged else {}),
        )  # fmt: skip
        path.write_bytes(buf.getvalue())

    @classmethod
    def load(cls, path: Path) -> "FrameTable":
        with np.load(io.BytesIO(path.read_bytes())) as z:
            return cls(z["times"], z["keys"], Fraction(int(z["fps"][0]), int(z["fps"][1])), float(z["end"]), z["clean"], z["labels"] if "labels" in z else None)


def read_frame_table(info: MediaInfo) -> FrameTable:
    v = info.video
    if v is None:
        raise InvalidMedia("The file has no video stream")
    res = run(
        [tool("ffprobe"), "-v", "error", "-select_streams", str(v.index), "-show_entries",
         "packet=pts_time,duration_time,flags", "-of", "csv=p=0", info.path]
    )  # fmt: skip
    times, keys, last_dur = [], [], 0.0
    missing = 0
    for row in csv.reader(io.StringIO(res.stdout)):
        if len(row) < 3 or "D" in row[2]:  # D = discarded by an edit list
            continue
        try:
            times.append(float(row[0]) - info.start_time)
        except ValueError:
            missing += 1
            times.append(np.nan)
        keys.append("K" in row[2])
        try:
            last_dur = float(row[1])
        except ValueError:
            pass
    if not times:
        raise InvalidMedia("The video stream has no frames")
    t, k = np.asarray(times), np.asarray(keys, dtype=bool)
    frame = float(1 / v.rate)
    if missing:  # AVI, raw streams, files with a negative start: use the times the decoder will use
        t, k = _decoded_times(info, frame)
        return FrameTable(t, k, v.rate, float(t[-1]) + (last_dur or frame))
    before = np.maximum.accumulate(np.concatenate([[-np.inf], t[:-1]]))
    after = np.minimum.accumulate(t[::-1])[::-1]
    clean = k & (before < t) & (after >= t)
    order = np.argsort(t, kind="stable")
    t, k, clean = t[order], k[order], clean[order]
    if len(t) > 1 and np.diff(t).min() < 1e-5:  # two frames at one time never happens in a sound file
        table = FrameTable(_repaired(t, frame), k, v.rate, 0.0, clean, t)
        table.end = float(table.times[-1]) + frame
        if not _anchors_hold(info, table):
            table.clean[:] = False  # count from the beginning: slow, but right
        return table
    return FrameTable(t, k, v.rate, float(t[-1]) + (last_dur or frame), clean)


def _repaired(t: np.ndarray, frame: float) -> np.ndarray:
    """Strictly rising times as close as possible to the damaged ones."""
    n = np.arange(len(t))
    slip = (t - t[0]) / frame - n  # how many frames each label is ahead of an even count
    if np.abs(slip - np.round(slip)).max() < 0.1:
        # Constant rate: the slip that never falls and agrees with most labels (pool adjacent violators, by median).
        # A step up is a frame that is really missing.
        pools: list[tuple[int, list[int]]] = []
        for x in np.round(slip).astype(int).tolist():
            pools.append((x, [x]))
            while len(pools) > 1 and pools[-2][0] > pools[-1][0]:
                both = pools[-2][1] + pools.pop()[1]
                pools[-1] = (median_low(both), both)
        floor = -int(t[0] / frame)  # no picture before zero: an edit from 0:00 on would miss it
        return t[0] + (n + np.repeat([max(x, floor) for x, _ in pools], [len(p) for _, p in pools])) * frame
    out, i = t.copy(), 0
    while i < len(t):  # variable rate: share the time up to the next frame
        j = i + 1
        while j < len(t) and t[j] - t[i] < 1e-5:
            j += 1
        room = (t[j] if j < len(t) else t[i] + (j - i) * frame) - t[i]
        out[i:j] = t[i] + np.arange(j - i) * room / (j - i)
        i = j
    return out


def _anchors_hold(info: MediaInfo, table: FrameTable) -> bool:
    """Whether FFmpeg really starts at the keyframes it is sent to, tried in a few places."""
    for i in np.linspace(0, len(table) - 1, 6).astype(int)[1:]:
        k = table.anchor(int(i))
        if not k:
            continue
        got = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-v", "error", "-copyts", *table.begin(k).seek, "-i", info.path, "-map", f"0:{info.video.index}",
                   "-c", "copy", "-frames:v", "1", "-f", "framecrc", "-"], check=False)  # fmt: skip
        rows = [r for r in got.stdout.splitlines() if r and not r.startswith("#")]
        base = next((Fraction(r.split(":")[1].strip()) for r in got.stdout.splitlines() if r.startswith("#tb")), None)
        if not rows or base is None or abs(float(int(rows[0].split(",")[2]) * base) - info.start_time - table.labels[k]) > 0.002:
            return False
    return True


def _decoded_times(info: MediaInfo, frame: float) -> tuple[np.ndarray, np.ndarray]:
    """Frame times from a full decode, for streams whose packets do not all carry one."""
    res = run(
        [tool("ffprobe"), "-v", "error", "-select_streams", str(info.video.index), "-show_entries",
         "frame=best_effort_timestamp_time,key_frame", "-of", "json", info.path]
    )  # fmt: skip
    rows = json.loads(res.stdout or "{}").get("frames", [])
    if not rows:
        raise InvalidMedia("The video stream has no frames")
    t = np.array([float(r.get("best_effort_timestamp_time", "nan")) - info.start_time for r in rows])
    if np.isnan(t).all():  # raw streams: frames are evenly spaced
        t = np.arange(len(rows)) * frame
    elif np.isnan(t).any():
        raise InvalidMedia(
            f"{int(np.isnan(t).sum())} pictures carry no time stamp, so edits could land in the wrong place",
            hint="Make a repaired copy first: ffmpeg -fflags +genpts -i input -c:v libx264 -crf 14 -c:a copy repaired.mkv",
        )
    order = np.argsort(t, kind="stable")
    return t[order], np.array([r.get("key_frame") == 1 for r in rows])[order]
