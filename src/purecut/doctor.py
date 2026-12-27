"""Finds out what is installed, what is missing, and how to fix it."""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import shutil
import sys
from pathlib import Path

from .core import models
from .core.proc import ffmpeg_names, ffmpeg_version, find_tool
from .core.workspace import free_space


def _check(name: str, ok: bool, detail: str, fix: str = "", required: bool = False) -> dict:
    return {"name": name, "ok": bool(ok), "required": required, "detail": detail, "fix": fix}


def _package(name: str, dist: str, extra: str | None, purpose: str) -> dict:
    ok = importlib.util.find_spec(name) is not None
    version = md.version(dist) if ok else "not installed"
    return _check(f"python: {dist}", ok, f"{version} ({purpose})", f'pip install "purecut[{extra}]"' if extra else "pip install purecut", required=extra is None)


def examine(video: str | None = None) -> dict:
    checks = [_check("python", sys.version_info >= (3, 11), sys.version.split()[0], "Install Python 3.11 or newer", True)]
    how = "Windows: winget install Gyan.FFmpeg, macOS: brew install ffmpeg, Linux: sudo apt install ffmpeg"
    ff, fp = find_tool("ffmpeg"), find_tool("ffprobe")
    version = ffmpeg_version() if ff else None
    major = int("".join(c for c in (version or "0").lstrip("n").split(".")[0] if c.isdigit()) or 0)
    nightly = bool(version) and not (version or "").lstrip("n")[:1].isdigit()
    checks.append(_check("ffmpeg", ff and (major >= 6 or nightly), version or "not found", how, True))
    checks.append(_check("ffprobe", fp, "found" if fp else "not found", how, True))
    if ff:
        encoders, filters = ffmpeg_names("encoders"), ffmpeg_names("filters")
        for e, why, need in (("libx264", "writes H.264", True), ("libx265", "writes HEVC and HDR", False), ("aac", "writes audio", True)):
            checks.append(_check(f"ffmpeg: {e}", e in encoders, why, "Use a full FFmpeg build", need))
        for f, why, need in (("overlay", "blur", True), ("alphamerge", "blur", True), ("gblur", "blur", True), ("subtitles", "story cards", False)):
            checks.append(_check(f"ffmpeg: {f}", f in filters, why, "Use a full FFmpeg build (with libass for subtitles)", need))
    checks += [
        _package("cv2", "opencv-python-headless", None, "tracking"),
        _package("pysubs2", "pysubs2", None, "subtitles"),
        _package("jsonschema", "jsonschema", None, "validation"),
        _package("onnxruntime", "onnxruntime", "vision", "picture models"),
        _package("tokenizers", "tokenizers", "vision", "scene model"),
        _package("faster_whisper", "faster-whisper", "speech", "speech recognition"),
    ]
    for m in models.MODELS.values():
        if m.default:
            here = models.installed(m.id)
            checks.append(_check(f"model: {m.id}", here, m.purpose, f"purecut models install {m.id}  ({m.size / 1e6:.0f} MB, {m.license})"))
    from .adapters.filmcraft.client import find_filmcraft

    fc = find_filmcraft()
    checks.append(_check("filmcraft", fc, str(fc) if fc else "optional editor for manual finishing",
                         "https://github.com/storytold/filmcraft (0.21 or newer), then set PURECUT_FILMCRAFT to filmcraft-cli"))  # fmt: skip
    for agent in ("claude", "codex", "gemini", "opencode"):
        if shutil.which(agent):
            checks.append(_check(f"agent: {agent}", True, "found on PATH"))
    if video:
        checks += _media(video)
    return {"ready": all(c["ok"] for c in checks if c["required"]), "checks": checks}


def _media(video: str) -> list[dict]:
    from .core.media import probe

    info = probe(video)
    need = info.size * 3
    free = free_space(Path(info.path).parent)
    out = [
        _check("video", info.video is not None, f"{info.duration / 60:.1f} min, {len(info.audio)} audio, {len(info.subtitles)} subtitle track(s)", required=True),
        _check("disk space", free > need, f"{free / 1e9:.1f} GB free, about {need / 1e9:.1f} GB needed", "Free some space or use --workdir on another drive", True),
    ]  # fmt: skip
    return out + [_check("note", True, w) for w in info.warnings]
