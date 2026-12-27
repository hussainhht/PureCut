"""One decode of the whole film: shot boundaries from every frame, model scores from a sample.

The film is processed in segments whose results are cached separately, so an interrupted run
continues where it stopped and memory use does not grow with the length of the film.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..adapters.ffmpeg.frames import fit, read_picture
from ..core.errors import PureCutError
from ..core.media import FrameTable, MediaInfo
from ..core.proc import Pipe, Progress, ffmpeg_base, no_progress
from ..core.workspace import Workspace, read_json, stable_hash, write_json
from .vision import FrameModel

SEGMENT = 240.0  # seconds per resumable piece
SMALL = (64, 36)
WIDTH = 640
SCAN_VERSION = 3
STILL = 2.5  # largest change (of 255) in any block for two samples to count as the same picture


def scan(
    info: MediaInfo,
    frames: FrameTable,
    ws: Workspace,
    models: Sequence[FrameModel],
    rate: float = 2.0,
    progress: Progress = no_progress,
) -> dict:
    """{"shots": [[start, end], …], "samples": [{"i", "t", "flat", scores…}, …], "step": frames}"""
    fps = float(frames.fps)
    step = max(1, round(fps / rate))
    per = max(step, round(SEGMENT * fps / step) * step)
    changes: list[float] = []
    samples: list[dict] = []
    for f0 in range(0, len(frames), per):
        f1 = min(len(frames), f0 + per)
        key = stable_hash([SCAN_VERSION, info.fingerprint, f0, f1, step, [(m.id, getattr(m, "version", 1)) for m in models], *(["counted"] if frames.damaged else [])], 20)
        path = ws.path("scan", f"{key}.json")
        if path.is_file():
            part = read_json(path)
        else:
            part = _segment(info, frames, ws, models, f0, f1, step)
            write_json(path, part)
        changes += part["changes"]
        samples += part["samples"]
        progress("scan", f1 / len(frames), f"{frames.time(f1 - 1) / 60:.1f} min")
    return {"shots": find_shots(np.asarray(changes), frames), "samples": samples, "step": step}


def _segment(info, frames: FrameTable, ws: Workspace, models, f0: int, f1: int, step: int) -> dict:
    folder = Path(tempfile.mkdtemp(prefix="samples-", dir=ws.path("tmp", "x").parent))
    lead = 1 if f0 else 0  # one frame earlier, to see a cut exactly on the segment edge
    first = f0 - lead
    w, h = SMALL
    cmd = ffmpeg_base()
    begin = frames.begin(first)
    cmd += begin.seek
    n = f1 - first
    big_w, big_h = fit(info, WIDTH)
    graph = (
        f"[0:{info.video.index}]{begin.take(n, exact=False)},split[a][b];"
        f"[a]scale={w}:{h}:flags=area,format=yuv444p[lo];"
        f"[b]select='gte(n,{lead})*not(mod(n-{lead},{step}))',scale={big_w}:{big_h}:flags=area,format=yuvj420p[hi]"
    )
    cmd += ["-i", info.path, "-filter_complex", graph,
            "-map", "[lo]", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1",
            "-map", "[hi]", "-fps_mode", "passthrough", "-q:v", "3", "-start_number", "0", str(folder / "%06d.jpg")]  # fmt: skip
    size = w * h * 3
    prev, changes = None, [] if lead else [0.0]
    looks: list[np.ndarray] = []  # small version of every sampled frame
    with Pipe(cmd, stdout=True) as pipe:
        for k in range(n):
            buf = pipe.read_exact(size)
            if len(buf) < size:
                break
            cur = np.frombuffer(buf, np.uint8).astype(np.int16).reshape(3, h, w)
            if prev is not None:
                changes.append(round(change(prev, cur), 3))
            prev = cur
            if k >= lead and (k - lead) % step == 0:
                looks.append(_blocks(cur))
    if len(changes) < f1 - f0:
        missing = f1 - f0 - len(changes)
        if missing > max(3, 0.02 * (f1 - f0)):
            raise PureCutError(f"Only {len(changes)} of {f1 - f0} frames could be decoded near {frames.time(f0):.0f} s",
                               hint="The file may be damaged there. Try: ffmpeg -i in -c copy repaired.mkv")  # fmt: skip
        changes += [0.0] * missing
    files = sorted(folder.glob("*.jpg"))
    samples = [{"i": f0 + k * step, "t": round(frames.time(f0 + k * step), 4)} for k in range(len(files))]
    same = _still(looks[: len(files)])
    fresh = [k for k in range(len(files)) if same.get(k, k) == k]
    for a in range(0, len(fresh), 16):
        part = fresh[a : a + 16]
        batch = [read_picture(files[k]) for k in part]
        for k, img in zip(part, batch):
            samples[k]["flat"] = is_flat(img)
        for m in models:
            for k, sc in zip(part, m.scores(batch)):
                samples[k].update(sc)
    for k, source in same.items():
        samples[k] = {**samples[source], **samples[k], "same": source != k}
    shutil.rmtree(folder, ignore_errors=True)
    return {"changes": changes, "samples": samples}


def _blocks(yuv: np.ndarray) -> np.ndarray:
    """Mean colour of an 8x4 grid of blocks: a small local change moves at least one of them."""
    c, h, w = yuv.shape
    return yuv.reshape(c, 4, h // 4, 8, w // 8).mean(axis=(2, 4))


def _still(looks: list[np.ndarray]) -> dict[int, int]:
    """For each sample, the earlier sample whose picture it repeats (or itself)."""
    out, ref = {}, 0
    for k, look in enumerate(looks):
        if k == 0 or np.abs(look - looks[ref]).max() > STILL:
            ref = k
        out[k] = ref
    return out


def is_flat(img: np.ndarray) -> bool:
    """Black, white or single-colour picture: nothing to recognise, and models misread it."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(g, (3, 97))
    return bool(hi - lo < 12)


def change(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(a - b).mean(axis=(1, 2))
    return float(d[0] + 0.8 * (d[1] + d[2]))


def find_shots(c: np.ndarray, frames: FrameTable, ratio: float = 3.2, floor: float = 7.0, min_len: float = 0.3) -> list[list[float]]:
    """Cuts are frames that differ from the one before far more than their neighbours do."""
    n = len(c)
    if n == 0:
        return []
    w = 3
    p = np.pad(c, w, mode="reflect") if n > w else np.pad(c, w)
    around = np.stack([p[w + k : w + k + n] for k in (-3, -2, -1, 1, 2, 3)])
    level = np.sort(around, axis=0)[:4].mean(axis=0)  # ignores the two largest: another cut or a flash nearby
    hit = np.flatnonzero((c >= floor) & (c >= ratio * np.maximum(level, 0.8)))
    cuts, gap = [0], max(2, round(min_len * float(frames.fps)))
    for i in hit:
        if i - cuts[-1] >= gap and n - i >= 2:
            cuts.append(int(i))
        elif cuts[-1] and c[i] > c[cuts[-1]] and i - (cuts[-2] if len(cuts) > 1 else 0) >= gap:
            cuts[-1] = int(i)  # keep the stronger of two hits that are too close together
    edges = [frames.time(i) for i in cuts] + [frames.end]
    return [[round(a, 4), round(b, 4)] for a, b in zip(edges, edges[1:])]
