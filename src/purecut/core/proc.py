"""Finding and running external tools (ffmpeg, ffprobe). Standard library only."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .errors import MissingDependency, ProcessFailed

_ENV = {"ffmpeg": "PURECUT_FFMPEG", "ffprobe": "PURECUT_FFPROBE"}


def find_tool(name: str) -> str | None:
    override = os.environ.get(_ENV.get(name, ""), "") if name in _ENV else ""
    if override:
        return override if Path(override).is_file() else None
    return _on_path(name, os.environ.get("PATH", ""))


@lru_cache(maxsize=32)
def _on_path(name: str, path: str) -> str | None:
    """Searching a long PATH takes many milliseconds on Windows, and this is asked for every clip."""
    return shutil.which(name, path=path)


def tool(name: str) -> str:
    path = find_tool(name)
    if not path:
        raise MissingDependency(
            f"{name} was not found",
            hint=(
                "Install FFmpeg 6 or newer and put it on PATH (Windows: `winget install Gyan.FFmpeg`, "
                "macOS: `brew install ffmpeg`, Debian/Ubuntu: `sudo apt install ffmpeg`), "
                f"or set {_ENV.get(name, 'PATH')} to the executable."
            ),
            tool=name,
        )
    return path


def _flags() -> dict:
    # Long encodes run below normal priority so the machine stays usable.
    if sys.platform == "win32":
        return {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW}
    return {}


def run(cmd: Sequence[str], *, cwd: str | Path | None = None, binary: bool = False, check: bool = True):
    """Run to completion and return CompletedProcess. Raises ProcessFailed with the stderr tail."""
    res = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **_flags(),
    )
    if check and res.returncode != 0:
        raise _failed(cmd, res.returncode, res.stderr.decode("utf-8", "replace"))
    if not binary:
        res.stdout = res.stdout.decode("utf-8", "replace")
        res.stderr = res.stderr.decode("utf-8", "replace")
    return res


def _failed(cmd: Sequence[str], code: int, stderr: str) -> ProcessFailed:
    tail = "\n".join(stderr.strip().splitlines()[-12:])
    return ProcessFailed(
        f"{Path(str(cmd[0])).stem} exited with status {code}: {tail or 'no output'}",
        command=[str(c) for c in cmd],
        returncode=code,
    )


class Pipe:
    """A child process with a drained stderr, so neither side can deadlock on a full pipe."""

    def __init__(self, cmd: Sequence[str], *, stdin: bool = False, stdout: bool = False, cwd=None, bufsize=1 << 20):
        self.cmd = [str(c) for c in cmd]
        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
            stdout=subprocess.PIPE if stdout else subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=bufsize,
            **_flags(),
        )
        self._err: deque[str] = deque(maxlen=60)
        self._t = threading.Thread(target=self._drain, daemon=True)
        self._t.start()

    def _drain(self) -> None:
        for raw in self.proc.stderr:  # type: ignore[union-attr]
            self._err.append(raw.decode("utf-8", "replace").rstrip())

    def write(self, data: bytes) -> bool:
        """False when the child has closed its input (it has all it needs, or it died)."""
        try:
            self.proc.stdin.write(data)  # type: ignore[union-attr]
            return True
        except (BrokenPipeError, OSError):
            return False

    def read_exact(self, n: int) -> bytes:
        return self.proc.stdout.read(n)  # type: ignore[union-attr]

    def finish(self, check: bool = True) -> int:
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
        code = self.proc.wait()
        self._t.join(timeout=5)
        if check and code != 0:
            raise _failed(self.cmd, code, "\n".join(self._err))
        return code

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.finish(check=False)

    def __enter__(self) -> "Pipe":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.kill()
        elif self.proc.returncode is None:
            self.finish()


def ffmpeg_base(*, overwrite: bool = True) -> list[str]:
    return [tool("ffmpeg"), "-hide_banner", "-nostdin", "-v", "error", "-y" if overwrite else "-n"]


def ffmpeg_version() -> str | None:
    path = find_tool("ffmpeg")
    if not path:
        return None
    line = run([path, "-hide_banner", "-version"]).stdout.splitlines()[0]
    parts = line.split()
    return parts[2] if len(parts) > 2 else line


_caps: dict[str, set[str]] = {}


def ffmpeg_names(kind: str) -> set[str]:
    """Names listed by `ffmpeg -filters` / `-encoders`, cached per process."""
    if kind not in _caps:
        names = set()
        for line in run([tool("ffmpeg"), "-hide_banner", f"-{kind}"]).stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and not line.startswith("---"):
                names.add(parts[1])
        _caps[kind] = names
    return _caps[kind]


Progress = Callable[[str, float, str], None]  # (stage, fraction 0..1, message)


def no_progress(stage: str, fraction: float, message: str = "") -> None:
    return None


def chunks(seq: Iterable, n: int):
    batch: list = []
    for item in seq:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch
