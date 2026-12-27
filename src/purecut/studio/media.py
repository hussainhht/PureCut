"""Media streaming (HTTP byte ranges), browser-safe preview copies, and audio waveforms."""

from __future__ import annotations

import math
import mimetypes
import os
import queue
import threading
import uuid
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.media import AUDIO_CLOCK, FrameTable, MediaInfo, probe, read_frame_table
from ..core.proc import Pipe, ffmpeg_base
from ..core.workspace import Workspace, read_json, write_json

CHUNK_SIZE = 256 * 1024  # 256 KiB max per read for multi-GB streaming
WAVEFORM_RATE = 20
WAVEFORM_SR = 8000  # divisible by 20 -> 400 samples (800 bytes) per bucket

PLAYABLE_CONTAINERS = {".mp4", ".m4v", ".mov", ".webm"}
PLAYABLE_H264_PIX = {"yuv420p", "yuvj420p"}
PLAYABLE_VIDEO_OTHER = {"vp8", "vp9", "av1"}
PLAYABLE_AUDIO = {"aac", "mp3", "opus", "vorbis", "flac"}

MEDIA_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}


# --- cached probing ---

_PROBE_LOCK = threading.Lock()
_PROBE_CACHE: dict[tuple[str, int, int], MediaInfo] = {}
_NEED_CACHE: dict[tuple[str, int, int, str], tuple[bool, str]] = {}


def _stat_key(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return os.path.normcase(str(path.resolve())), st.st_size, st.st_mtime_ns


def cached_probe(path: Path) -> MediaInfo:
    key = _stat_key(path)
    with _PROBE_LOCK:
        hit = _PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    info = probe(path)
    with _PROBE_LOCK:
        _PROBE_CACHE[key] = info
    return info


def _load_frames(info: MediaInfo, folder: Path | None) -> FrameTable:
    """Reuse the job's cached FrameTable when available so damaged-timing checks are instant."""
    if folder is not None:
        ws = Workspace(info, folder.parent)
        ws.dir = Path(folder)
        return ws.frames()
    return read_frame_table(info)


# --- HTTP range streaming ---


def media_mime(path: Path) -> str:
    return MEDIA_MIME.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def file_etag(st: os.stat_result) -> str:
    return f'"{st.st_size:x}-{st.st_mtime_ns:x}"'


def parse_range(header: str, size: int) -> tuple[int, int] | str | None:
    """Parse a single HTTP byte range. Returns (start, end), 'invalid' (416), or None (ignore -> 200)."""
    value = header.strip()
    if not value.lower().startswith("bytes="):
        return None
    spec = value[6:].strip()
    if "," in spec:
        return None  # serve full resource for multi-range requests
    if "-" not in spec:
        return "invalid"
    if size <= 0:
        return "invalid"
    start_s, end_s = spec.split("-", 1)
    start_s, end_s = start_s.strip(), end_s.strip()
    try:
        if start_s == "" and end_s == "":
            return "invalid"
        if start_s == "":
            suffix = int(end_s)
            if suffix <= 0:
                return "invalid"
            return max(0, size - suffix), size - 1
        start = int(start_s)
        if start < 0 or start >= size:
            return "invalid"
        if end_s == "":
            return start, size - 1
        end = int(end_s)
        if end < start:
            return "invalid"
        return start, min(end, size - 1)
    except ValueError:
        return "invalid"


def serve_media(handler: BaseHTTPRequestHandler, path: Path, *, head_only: bool = False, extra_headers: dict[str, str] | None = None) -> None:
    """Stream a video file with full HTTP/1.1 byte-range, ETag, If-Range and HEAD support."""
    try:
        st = path.stat()
    except OSError:
        body = b'{"error": "Media file not found"}'
        handler.send_response(404)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or {}).items():
            handler.send_header(k, v)
        handler.end_headers()
        if not head_only:
            handler.wfile.write(body)
        return

    size = st.st_size
    etag = file_etag(st)
    last_mod = formatdate(st.st_mtime, usegmt=True)
    ctype = media_mime(path)

    range_hdr = handler.headers.get("Range")
    if_range = handler.headers.get("If-Range")
    if range_hdr and if_range:
        ir = if_range.strip()
        # RFC 9110: strong ETag match or exact Last-Modified date match required to honor Range.
        matched = (ir == etag and not ir.startswith("W/")) or ir == last_mod
        if not matched:
            range_hdr = None

    if not range_hdr:
        inm = handler.headers.get("If-None-Match")
        if inm and inm.strip() == etag:
            handler.send_response(304)
            handler.send_header("ETag", etag)
            handler.send_header("Last-Modified", last_mod)
            handler.send_header("Cache-Control", "no-cache")
            for k, v in (extra_headers or {}).items():
                handler.send_header(k, v)
            handler.end_headers()
            return

    byte_range = parse_range(range_hdr, size) if range_hdr else None
    if byte_range == "invalid":
        handler.send_response(416)
        handler.send_header("Content-Range", f"bytes */{size}")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Length", "0")
        for k, v in (extra_headers or {}).items():
            handler.send_header(k, v)
        handler.end_headers()
        return

    if byte_range is not None:
        start, end = byte_range
        length = end - start + 1
        handler.send_response(206)
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    else:
        start, length = 0, size
        handler.send_response(200)

    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(length))
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("ETag", etag)
    handler.send_header("Last-Modified", last_mod)
    handler.send_header("Cache-Control", "no-cache")
    for k, v in (extra_headers or {}).items():
        handler.send_header(k, v)
    handler.end_headers()

    if head_only or length == 0:
        return

    try:
        with open(path, "rb") as fh:
            if start:
                fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(CHUNK_SIZE, remaining))
                if not chunk:
                    break
                handler.wfile.write(chunk)
                remaining -= len(chunk)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        # Browser closed the stream (seek/pause/navigation): finish quietly without traceback.
        return


# --- preview copies ---


def _timescale(fps, cfr: bool) -> int:
    if not cfr:
        return 90000
    n = fps.numerator
    return n if n >= 10000 else n * math.ceil(10000 / n)


def preview_needed(video_path: Path, *, folder: Path | None = None, is_source: bool = False) -> tuple[bool, str]:
    """True when Chromium cannot reliably play the file or damaged timestamps would drift."""
    if not video_path.is_file():
        return False, "Video file is missing"
    skey = (*_stat_key(video_path), str(folder) if (is_source and folder) else "")
    with _PROBE_LOCK:
        hit = _NEED_CACHE.get(skey)
    if hit is not None:
        return hit

    res = _compute_preview_needed(video_path, folder=folder, is_source=is_source)
    with _PROBE_LOCK:
        _NEED_CACHE[skey] = res
    return res


def _compute_preview_needed(video_path: Path, *, folder: Path | None, is_source: bool) -> tuple[bool, str]:
    ext = video_path.suffix.lower()
    if ext not in PLAYABLE_CONTAINERS:
        return True, f"Container {ext or '(none)'} is not playable in Chromium"
    info = cached_probe(video_path)
    v = info.video
    if v is not None:
        v_ok = (v.codec == "h264" and v.pix_fmt in PLAYABLE_H264_PIX and not v.ten_bit) or (v.codec in PLAYABLE_VIDEO_OTHER)
        if not v_ok:
            return True, f"Video format {v.codec} ({v.pix_fmt}) is not playable in Chromium"
    if info.audio:
        a = info.audio[0]
        if a.codec not in PLAYABLE_AUDIO:
            return True, f"Audio codec {a.codec} is not playable in Chromium"
    if v is not None:
        frames = _load_frames(info, folder if is_source else None)
        if frames.damaged:
            return True, "Timestamps are damaged and would drift from the time map in a browser"
    return False, "Directly playable in Chromium"


def preview_path(folder: Path, which: str, render_id: str | None) -> Path:
    name = "source" if which == "source" else (render_id or "output")
    return Path(folder) / "preview" / f"{name}.mp4"


def _parse_progress_us(line: str) -> int | None:
    if line.startswith("out_time_us="):
        val = line.split("=", 1)[1].strip()
    elif line.startswith("out_time_ms="):
        val = line.split("=", 1)[1].strip()
    else:
        return None
    if not val or val == "N/A":
        return None
    try:
        return int(val)
    except ValueError:
        return None


def build_preview(
    video_path: Path,
    target: Path,
    *,
    folder: Path | None = None,
    is_source: bool = False,
    on_progress: Callable[[float], None] | None = None,
    on_pipe: Callable[[Pipe | None], None] | None = None,
) -> Path:
    """Encode a browser-safe, clock-accurate preview copy atomically."""
    info = cached_probe(video_path)
    v = info.video
    if v is None:
        raise ValueError("Cannot build preview for a file without a video stream")
    frames = _load_frames(info, folder if is_source else None)
    scale = _timescale(frames.fps, frames.cfr)

    vf_parts: list[str] = []
    if frames.damaged:
        begin = frames.begin(0)
        # Rescaling to 1/scale before setpts avoids 1 ms rounding error on MKV inputs.
        vf_parts.append(f"settb=1/{scale}")
        vf_parts.append(begin.take(len(frames), shift=frames.time(0)))

    if v.height > 720:
        h = 720
        w = max(2, round(v.width * 720 / v.height / 2) * 2)
        vf_parts.append(f"scale={w}:{h}")
    elif v.width % 2 or v.height % 2:
        vf_parts.append(f"scale={max(2, v.width // 2 * 2)}:{max(2, v.height // 2 * 2)}")

    target.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:8]
    tmp = target.with_name(f".{target.stem}.{token}.tmp.mp4")
    filter_script: Path | None = None

    try:
        cmd = ffmpeg_base() + ["-i", str(video_path), "-map", f"0:{v.index}"]
        if info.audio:
            cmd += ["-map", f"0:{info.audio[0].index}"]
        if vf_parts:
            vf_str = ",".join(vf_parts)
            if len(vf_str) > 3000:
                filter_script = target.with_name(f".{target.stem}.{token}.vf")
                filter_script.write_text(vf_str, encoding="utf-8")
                cmd += ["-filter_script:v", str(filter_script)]
            else:
                cmd += ["-vf", vf_str]
        cmd += [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-g", "12",
            "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
            "-video_track_timescale", str(scale),
        ]
        if info.audio:
            cmd += ["-af", AUDIO_CLOCK, "-c:a", "aac", "-ac", "2", "-b:a", "160k"]
        else:
            cmd += ["-an"]
        cmd += [
            "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
            "-movflags", "+faststart", "-progress", "pipe:1", "-nostats",
            "-f", "mp4", str(tmp),
        ]

        duration = max(info.duration, 0.001)
        with Pipe(cmd, stdout=True, bufsize=4096) as pipe:
            if on_pipe:
                on_pipe(pipe)
            try:
                assert pipe.proc.stdout is not None
                for raw in pipe.proc.stdout:
                    line = raw.decode("utf-8", "replace").strip()
                    us = _parse_progress_us(line)
                    if us is not None and on_progress:
                        on_progress(min(0.99, max(0.0, us / 1_000_000.0 / duration)))
                pipe.finish(check=True)
            finally:
                if on_pipe:
                    on_pipe(None)

        os.replace(tmp, target)
        if on_progress:
            on_progress(1.0)
        return target
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        if filter_script is not None:
            filter_script.unlink(missing_ok=True)


class PreviewManager:
    """Builds preview copies one at a time in a background daemon thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[tuple[str, str], dict[str, Any]] = {}
        self._queue: queue.Queue[tuple[tuple[str, str], Path, Path, Path, bool] | None] = queue.Queue()
        self._stop = threading.Event()
        self._active_pipe: Pipe | None = None
        self._worker = threading.Thread(target=self._run, name="purecut-preview", daemon=True)
        self._worker.start()

    def _key(self, folder: Path, which: str, render_id: str | None) -> tuple[str, str]:
        name = "source" if which == "source" else (render_id or "output")
        return os.path.normcase(str(Path(folder).resolve())), name

    def status(self, folder: Path, video_path: Path | None, which: str, render_id: str | None) -> dict[str, Any]:
        if video_path is None or not video_path.is_file():
            return {"state": "none", "progress": 0.0, "needed": False, "why": "Video file is not available"}
        needed, why = preview_needed(video_path, folder=folder, is_source=(which == "source"))
        target = preview_path(folder, which, render_id)
        key = self._key(folder, which, render_id)
        with self._lock:
            entry = dict(self._jobs[key]) if key in self._jobs else None
        if entry and entry["state"] == "working":
            return {"state": "working", "progress": round(entry["progress"], 4), "needed": needed, "why": why}
        if target.is_file() and target.stat().st_size > 0 and target.stat().st_mtime >= video_path.stat().st_mtime:
            return {"state": "ready", "progress": 1.0, "needed": needed, "why": why}
        if entry and entry["state"] == "failed":
            return {"state": "failed", "progress": 0.0, "needed": needed, "why": entry.get("error") or why}
        return {"state": "none", "progress": 0.0, "needed": needed, "why": why}

    def start(self, folder: Path, video_path: Path, which: str, render_id: str | None) -> dict[str, Any]:
        needed, why = preview_needed(video_path, folder=folder, is_source=(which == "source"))
        target = preview_path(folder, which, render_id)
        key = self._key(folder, which, render_id)
        with self._lock:
            if target.is_file() and target.stat().st_size > 0 and target.stat().st_mtime >= video_path.stat().st_mtime:
                self._jobs[key] = {"state": "ready", "progress": 1.0, "error": ""}
                return {"state": "ready", "progress": 1.0, "needed": needed, "why": why}
            cur = self._jobs.get(key)
            if cur and cur["state"] == "working":
                return {"state": "working", "progress": round(cur["progress"], 4), "needed": needed, "why": why}
            self._jobs[key] = {"state": "working", "progress": 0.0, "error": ""}
            self._queue.put((key, Path(folder), Path(video_path), target, which == "source"))
            return {"state": "working", "progress": 0.0, "needed": needed, "why": why}

    def _run(self) -> None:
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                return
            key, folder, video_path, target, is_source = item
            if self._stop.is_set():
                return

            def set_prog(frac: float) -> None:
                with self._lock:
                    if key in self._jobs:
                        self._jobs[key]["progress"] = frac

            def set_pipe(p: Pipe | None) -> None:
                with self._lock:
                    self._active_pipe = p

            try:
                build_preview(video_path, target, folder=folder, is_source=is_source, on_progress=set_prog, on_pipe=set_pipe)
                with self._lock:
                    self._jobs[key] = {"state": "ready", "progress": 1.0, "error": ""}
            except BaseException as exc:
                with self._lock:
                    self._jobs[key] = {"state": "failed", "progress": 0.0, "error": str(exc)}

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            pipe = self._active_pipe
        if pipe is not None:
            pipe.kill()
        self._queue.put(None)
        self._worker.join(timeout=3.0)


# --- waveforms ---


def waveform_path(folder: Path, which: str, track: int, render_id: str | None) -> Path:
    tag = render_id or "none"
    return Path(folder) / "waveform" / f"{which}-{tag}-t{track}.json"


def compute_waveform(video_path: Path, track: int = 0, *, on_pipe: Callable[[Pipe | None], None] | None = None) -> dict[str, Any]:
    """Stream decoded mono audio at 8 kHz in constant memory and compute 20 peaks/sec normalised to 99.5th pct."""
    if track < 0:
        raise ValueError("track must be >= 0")
    info = cached_probe(video_path)
    if not info.audio:
        if track == 0:
            return {"rate": WAVEFORM_RATE, "peaks": []}
        raise LookupError(f"Audio track {track} does not exist")
    if track >= len(info.audio):
        raise LookupError(f"Audio track {track} does not exist")

    stream = info.audio[track]
    samples_per_bucket = WAVEFORM_SR // WAVEFORM_RATE  # 400
    bucket_bytes = samples_per_bucket * 2  # s16le -> 800 bytes
    read_bytes = bucket_bytes * 200  # 160 KB (10 s) at a time

    cmd = ffmpeg_base() + [
        "-i", str(video_path),
        "-map", f"0:{stream.index}",
        "-vn", "-sn", "-dn",
        "-af", f"{AUDIO_CLOCK},aresample={WAVEFORM_SR}",
        "-ac", "1",
        "-f", "s16le",
        "pipe:1",
    ]

    raw_peaks: list[int] = []
    tail = b""
    with Pipe(cmd, stdout=True, bufsize=read_bytes) as pipe:
        if on_pipe:
            on_pipe(pipe)
        try:
            assert pipe.proc.stdout is not None
            while True:
                data = pipe.proc.stdout.read(read_bytes)
                if not data:
                    break
                buf = tail + data if tail else data
                usable = (len(buf) // bucket_bytes) * bucket_bytes
                if usable:
                    arr = np.frombuffer(buf[:usable], dtype="<i2").reshape(-1, samples_per_bucket)
                    raw_peaks.extend(np.abs(arr.astype(np.int32)).max(axis=1).tolist())
                tail = buf[usable:]
            if len(tail) >= 2:
                even = (len(tail) // 2) * 2
                arr = np.frombuffer(tail[:even], dtype="<i2")
                raw_peaks.append(int(np.abs(arr.astype(np.int32)).max()))
            pipe.finish(check=True)
        finally:
            if on_pipe:
                on_pipe(None)

    if not raw_peaks:
        return {"rate": WAVEFORM_RATE, "peaks": []}
    vals = np.asarray(raw_peaks, dtype=np.float64)
    ref = float(np.percentile(vals, 99.5))
    if ref <= 0.0:
        ref = float(vals.max())
    if ref <= 0.0:
        peaks = [0] * len(raw_peaks)
    else:
        peaks = np.clip(np.round(vals / ref * 255.0), 0, 255).astype(int).tolist()
    return {"rate": WAVEFORM_RATE, "peaks": peaks}


class WaveformManager:
    """Computes and caches waveforms in background daemon threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, dict[str, Any]] = {}
        self._pipes: set[Pipe] = set()
        self._stop = threading.Event()

    def get_or_start(self, folder: Path, video_path: Path, which: str, track: int, render_id: str | None) -> tuple[int, dict[str, Any]]:
        path = waveform_path(folder, which, track, render_id)
        st = video_path.stat()
        cached = self._read_cache(path, st)
        if cached is not None:
            return 200, cached

        key = os.path.normcase(str(path.resolve()))
        with self._lock:
            cur = self._state.get(key)
            if cur and cur["state"] == "working":
                return 202, {"state": "working"}
            if cur and cur["state"] == "failed":
                err = cur["error"]
                status = cur.get("status", 500)
                del self._state[key]
                return status, {"error": err}
            self._state[key] = {"state": "working"}

        t = threading.Thread(target=self._worker, args=(key, path, video_path, track, st), name="purecut-waveform", daemon=True)
        t.start()
        return 202, {"state": "working"}

    def _read_cache(self, path: Path, st: os.stat_result) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            doc = read_json(path)
        except Exception:
            return None
        if doc.get("size") == st.st_size and doc.get("mtime_ns") == st.st_mtime_ns and isinstance(doc.get("peaks"), list):
            return {"rate": int(doc.get("rate", WAVEFORM_RATE)), "peaks": doc["peaks"]}
        return None

    def _worker(self, key: str, path: Path, video_path: Path, track: int, st: os.stat_result) -> None:
        active: list[Pipe] = []

        def track_pipe(p: Pipe | None) -> None:
            with self._lock:
                if p is not None:
                    active.append(p)
                    self._pipes.add(p)
                else:
                    for old in active:
                        self._pipes.discard(old)
                    active.clear()

        try:
            data = compute_waveform(video_path, track, on_pipe=track_pipe)
            if self._stop.is_set():
                return
            write_json(path, {**data, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
            with self._lock:
                self._state.pop(key, None)
        except LookupError as exc:
            with self._lock:
                self._state[key] = {"state": "failed", "status": 404, "error": str(exc)}
        except BaseException as exc:
            with self._lock:
                self._state[key] = {"state": "failed", "status": 500, "error": str(exc)}

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            pipes = list(self._pipes)
        for p in pipes:
            p.kill()
