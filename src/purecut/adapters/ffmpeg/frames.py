"""Decoding helpers: stream frames or fetch single ones through ffmpeg pipes."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ...core.errors import PureCutError
from ...core.media import MediaInfo
from ...core.proc import Pipe, ffmpeg_base


def read_picture(path: Path) -> np.ndarray:
    """RGB picture. OpenCV itself cannot open paths outside the system's code page on Windows."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise PureCutError(f"Could not read the picture {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_jpeg(path: Path, bgr: np.ndarray, quality: int) -> None:
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise PureCutError(f"Could not write the picture {path}")
    data.tofile(path)


def fit(info: MediaInfo, width: int) -> tuple[int, int]:
    """Even frame size with the video's shape, never larger than the source."""
    v = info.video
    w = min(width, v.width) // 2 * 2
    return w, max(2, round(w * v.height / v.width / 2) * 2)


def stream(
    info: MediaInfo,
    *,
    size: tuple[int, int],
    start: float = 0.0,
    duration: float | None = None,
    fps: Fraction | float | None = None,
    gray: bool = False,
) -> Iterator[np.ndarray]:
    """Frames of [start, start+duration) at a constant rate; frame n shows time start + n/fps."""
    w, h = size
    rate = Fraction(fps).limit_denominator(100000) if fps else info.video.rate
    pix, ch = ("gray", 1) if gray else ("rgb24", 3)
    cmd, head = ffmpeg_base(), ""
    if info.timing is not None:  # damaged time stamps: count frames instead
        table = info.timing
        f0 = table.index_shown_at(max(0.0, start))
        begin = table.begin(f0)
        cmd += begin.seek
        head = begin.take(None if duration is None else math.ceil(duration * float(table.fps)) + 2, table.time(f0) - start) + ","
    else:
        if start > 0:
            cmd += ["-ss", f"{start:.6f}"]
        if duration is not None:
            cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-i", info.path, "-map", f"0:{info.video.index}", "-an", "-sn", "-dn",
            "-vf", f"{head}fps={rate.numerator}/{rate.denominator}:start_time=0,scale={w}:{h}:flags=area,format={pix}",
            "-f", "rawvideo", "pipe:1"]  # fmt: skip
    n = w * h * ch
    pipe = Pipe(cmd, stdout=True, bufsize=max(n, 1 << 20))
    try:
        while True:
            buf = pipe.read_exact(n)
            if len(buf) < n:
                break
            a = np.frombuffer(buf, np.uint8)
            yield a.reshape(h, w) if gray else a.reshape(h, w, 3)
        pipe.finish()
    finally:
        pipe.kill()


def grab(info: MediaInfo, t: float, width: int = 640) -> np.ndarray | None:
    """The RGB frame shown at time t."""
    size = fit(info, width)
    for lead in (0.0, 0.5, 2.0):  # near the end of a file the exact seek can come back empty
        s = max(0.0, t - lead)
        last = None
        for frame in stream(info, size=size, start=s, duration=lead + 0.2):
            last = frame
            if lead == 0.0:
                break
        if last is not None:
            return last
    return None
