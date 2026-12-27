"""Per-video working folder: cached stage results, atomic writes, resume support.

A stage result is reused only when its key (media fingerprint + stage parameters + code
version) matches, so changed media or settings never pick up stale analysis.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable

from .media import FrameTable, MediaInfo, read_frame_table

CACHE_VERSION = 1


def stable_hash(obj: Any, length: int = 16) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:length]


def write_atomic(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")  # two processes may write the same file
    if isinstance(data, str):
        data = data.encode("utf-8")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    write_atomic(Path(path), json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class Workspace:
    def __init__(self, info: MediaInfo, root: str | Path | None = None):
        self.info = info
        src = Path(info.path)
        base = Path(root) if root else src.parent / ".purecut"
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in src.stem)[:48] or "video"
        self.dir = base / f"{safe}-{info.fingerprint[:10]}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, *parts: str) -> Path:
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def key(self, stage: str, params: Any) -> str:
        return stable_hash([CACHE_VERSION, self.info.fingerprint, stage, params])

    def cached(self, stage: str, params: Any, compute: Callable[[], Any], *, refresh: bool = False) -> Any:
        """JSON stage result, computed at most once per key."""
        path = self.path("cache", f"{stage}-{self.key(stage, params)}.json")
        if path.is_file() and not refresh:
            try:
                return read_json(path)
            except json.JSONDecodeError:
                path.unlink()
        value = compute()
        write_json(path, value)
        return value

    def _frames_path(self) -> Path:
        return self.path("cache", f"frames-{self.key('frames', 5)}.npz")

    def knows_frames(self) -> bool:
        return self._frames_path().is_file()

    def frames(self) -> FrameTable:
        path = self._frames_path()
        if path.is_file():
            try:
                return self._known(FrameTable.load(path))
            except Exception:  # truncated by a crash: rebuild
                path.unlink()
        table = read_frame_table(self.info)
        table.save(path)
        return self._known(table)

    def _known(self, table: FrameTable) -> FrameTable:
        self.info.timing = table if table.damaged else None
        return table

    def clean(self, *names: str) -> int:
        """Delete regenerable folders. Decisions and reports are kept."""
        freed = 0
        for name in names or ("chunks", "scan", "audio", "tmp"):
            d = self.dir / name
            if d.is_dir():
                freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                shutil.rmtree(d, ignore_errors=True)
        return freed


def free_space(path: Path) -> int:
    return shutil.disk_usage(path if path.exists() else path.parent).free
