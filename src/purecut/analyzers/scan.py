"""One decode of the whole film: shot boundaries from every frame, model scores from a sample.

The film is processed in segments whose results are cached separately, so an interrupted run
continues where it stopped and memory use does not grow with the length of the film.
"""

from __future__ import annotations

import base64
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from ..adapters.ffmpeg.frames import fit, read_picture
from ..core.errors import PureCutError
from ..core.media import FrameTable, MediaInfo
from ..core.proc import Pipe, Progress, ffmpeg_base, no_progress
from ..core.workspace import Workspace, read_json, stable_hash, write_json
from .vision import FrameModel

SEGMENT = 240.0  # seconds per resumable piece
BATCH = 128  # pictures in memory at a time
SMALL = (64, 36)
WIDTH = 640
SCAN_VERSION = 4
SAME = 6  # largest change (of 255) in any of 16x9 areas for a picture in the finished film to count as the one in the source
STILL = 2.5  # largest change (of 255) in any block for two samples to count as the same picture


@dataclass(frozen=True)
class Piece:
    """Frames [f0, f1), looked at in every `step`th frame from `first` on."""

    f0: int
    f1: int
    first: int


class Miniature:
    """The picture in 16x9 colours. Costs nothing, and tells later whether another file still shows the same picture."""

    id, version = "miniature", 1

    def scores(self, frames: Sequence[np.ndarray]) -> list[dict]:
        return [{"mini": base64.b64encode(miniature(f).tobytes()).decode()} for f in frames]


def miniature(f: np.ndarray) -> np.ndarray:
    return cv2.resize(f, (16, 9), interpolation=cv2.INTER_AREA)


def stepping(frames: FrameTable, rate: float) -> int:
    return max(1, round(float(frames.fps) / rate))


def cut_up(f0: int, f1: int, first: int, step: int, fps: float) -> list[Piece]:
    """[f0, f1) in resumable pieces. `first` is the first frame at or after f0 that is looked at."""
    per = max(step, round(SEGMENT * fps / step) * step)
    edges = [f0, *range(first + per, f1, per), f1]
    return [Piece(a, b, first if a == f0 else a) for a, b in zip(edges, edges[1:]) if b > a]


Known = Callable[[int, np.ndarray], "dict[str, dict] | None"]


def scan(
    info: MediaInfo,
    frames: FrameTable,
    ws: Workspace,
    models: Sequence[FrameModel],
    rate: float = 2.0,
    progress: Progress = no_progress,
    *,
    pieces: Sequence[Piece] | None = None,
    known: Known | None = None,
) -> dict:
    """{"shots": [[start, end], …], "samples": [{"i", "t", "flat", scores…}, …], "step": frames}

    `pieces`: which frames to look at, when it is not simply every nth. `known(frame, picture)`: the results per model for a
    picture that was already looked at in another file, or None.
    """
    step = stepping(frames, rate)
    changes: list[float] = []
    samples: list[dict] = []
    for piece in cut_up(0, len(frames), 0, step, float(frames.fps)) if pieces is None else pieces:
        f1 = piece.f1
        base, files = _files(info, frames, ws, [*models, Miniature()], piece, step)
        # One file per model: a new detector is run on its own, the others keep what they found.
        missing = [m for m in [*models, Miniature()] if not files[m.id].is_file()]
        if missing or not base.is_file():
            part, found = _segment(info, frames, ws, missing, piece, step, known)
            for m in missing:
                write_json(files[m.id], found[m.id])
            write_json(base, part)
        else:
            part = read_json(base)
        changes += part["changes"]
        rows = part["samples"]
        for m in models:
            results = read_json(files[m.id])
            for row in rows:
                row.update(results[str(row.get("like", row["i"]))])
        samples += rows
        progress("scan", f1 / len(frames), f"{frames.time(f1 - 1) / 60:.1f} min")
    return {"shots": find_shots(np.asarray(changes), frames), "samples": samples, "step": step}


def _files(info: MediaInfo, frames: FrameTable, ws: Workspace, models, piece: Piece, step: int) -> tuple[Path, dict[str, Path]]:
    shifted = [piece.first - piece.f0] if piece.first != piece.f0 else []
    key = stable_hash([SCAN_VERSION, info.fingerprint, piece.f0, piece.f1, step, *shifted, *(["counted"] if frames.damaged else [])], 20)
    return ws.path("scan", f"{key}.json"), {m.id: ws.path("scan", f"{key}-{m.id}-{getattr(m, 'version', 1)}.json") for m in models}


def remembered(info: MediaInfo, frames: FrameTable, ws: Workspace, models: Sequence[FrameModel], rate: float) -> dict[int, dict[str, dict]] | None:
    """What an earlier `scan` stored for every frame it looked at, per model. None if any part of it is missing."""
    step, out = stepping(frames, rate), {}
    for piece in cut_up(0, len(frames), 0, step, float(frames.fps)):
        base, files = _files(info, frames, ws, [*models, Miniature()], piece, step)
        if not base.is_file() or not all(f.is_file() for f in files.values()):
            return None
        results = {m: read_json(f) for m, f in files.items()}
        for row in read_json(base)["samples"]:
            out[row["i"]] = {m: r[str(row.get("like", row["i"]))] for m, r in results.items()}
    return out


def same_picture(stored: dict, picture: np.ndarray) -> bool:
    """Whether a picture is the stored one, apart from what encoding it again does. A blur keeps the colours: it is not noticed here."""
    old = np.frombuffer(base64.b64decode(stored["mini"]), np.uint8).reshape(9, 16, 3).astype(np.int16)
    return bool(np.abs(old - miniature(picture)).max() <= SAME)


def _segment(info, frames: FrameTable, ws: Workspace, models, piece: Piece, step: int, known: Known | None) -> tuple[dict, dict[str, dict]]:
    """Changes and samples of one piece, and per model its result for every sampled frame that is not a repetition."""
    f0, f1, first_look = piece.f0, piece.f1, piece.first
    folder = Path(tempfile.mkdtemp(prefix="samples-", dir=ws.path("tmp", "x").parent))
    lead = 1 if f0 else 0  # one frame earlier, to see a cut exactly on the segment edge
    first = f0 - lead
    w, h = SMALL
    cmd = ffmpeg_base()
    begin = frames.begin(first)
    cmd += begin.seek
    n = f1 - first
    skip = first_look - first  # frames before the first one that is looked at
    big_w, big_h = fit(info, WIDTH)
    graph = (
        f"[0:{info.video.index}]{begin.take(n, exact=False)},split[a][b];"
        f"[a]scale={w}:{h}:flags=area,format=yuv444p[lo];"
        f"[b]select='gte(n,{skip})*not(mod(n-{skip},{step}))',scale={big_w}:{big_h}:flags=area,format=yuvj420p[hi]"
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
            if k >= skip and (k - skip) % step == 0:
                looks.append(_blocks(cur))
    if len(changes) < f1 - f0:
        missing = f1 - f0 - len(changes)
        if missing > max(3, 0.02 * (f1 - f0)):
            raise PureCutError(f"Only {len(changes)} of {f1 - f0} frames could be decoded near {frames.time(f0):.0f} s",
                               hint="The file may be damaged there. Try: ffmpeg -i in -c copy repaired.mkv")  # fmt: skip
        changes += [0.0] * missing
    files = sorted(folder.glob("*.jpg"))
    samples = [{"i": first_look + k * step, "t": round(frames.time(first_look + k * step), 4)} for k in range(len(files))]
    same = _still(looks[: len(files)])
    fresh = [k for k in range(len(files)) if same.get(k, k) == k]
    found: dict[str, dict] = {m.id: {} for m in models}
    with ThreadPoolExecutor(max(1, len(models))) as side_by_side:  # no model waits for the last picture of another one
        for a in range(0, len(fresh), BATCH):
            part = fresh[a : a + BATCH]
            batch = [read_picture(files[k]) for k in part]
            for k, img in zip(part, batch):
                samples[k]["flat"] = is_flat(img)
            if known:
                for k, results in [(k, known(samples[k]["i"], img)) for k, img in zip(part, batch)]:
                    for m in models if results else ():
                        found[m.id][str(samples[k]["i"])] = results[m.id]
                new = [(k, img) for k, img in zip(part, batch) if str(samples[k]["i"]) not in found[models[0].id]] if models else []
                part, batch = [k for k, _ in new], [img for _, img in new]
            for m, scores in zip(models, side_by_side.map(lambda m: m.scores(batch), models)):
                for k, sc in zip(part, scores):
                    found[m.id][str(samples[k]["i"])] = sc
    for k, source in same.items():
        samples[k]["flat"] = samples[source]["flat"]
        if source != k:
            samples[k]["like"] = samples[source]["i"]  # the frame whose picture it repeats
    shutil.rmtree(folder, ignore_errors=True)
    return {"changes": changes, "samples": samples}, found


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
