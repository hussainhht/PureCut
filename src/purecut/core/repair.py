"""Keep the last verified output while trying a bounded correction."""

from contextlib import contextmanager
from pathlib import Path
from shutil import copy2
from tempfile import mkdtemp

from .errors import UsageError
from .media import fingerprint
from .workspace import read_json, write_atomic


def improves(best: dict, candidate: dict) -> bool:
    """Require fewer findings and no worse evidence in any check."""
    if len(candidate.get("new_findings", [])) >= len(best.get("new_findings", [])):
        return False
    old = {c["check"]: c for c in best["checks"]}
    new = {c["check"]: c for c in candidate["checks"]}
    if old.keys() != new.keys():
        return False
    for name, before in old.items():
        after = new[name]
        status = after["status"]
        if status == "fail" and name != "second_listening":
            return False
        if status != before["status"] and status != "pass":
            if not (before["status"] == "fail" and status == "uncertain"):
                return False
        if len(after.get("problems", [])) > len(before.get("problems", [])):
            return False
    return True


@contextmanager
def checkpoint(ws, best):
    """FFmpeg replaces video atomically. Sidecars are written in place, so copy them.

    Keep the backup directory if restoration itself fails. New render history is
    published only after acceptance. No user-selected backup paths are removed.
    """
    if best is None:
        yield lambda: None
        return
    video = Path(best["output"])
    record = read_json(ws.path("render.json"))
    if video.resolve() != Path(record["output"]).resolve() or fingerprint(video) != best["output_fingerprint"]:
        raise UsageError("Output changed during correction")
    paths = [ws.path(name) for name in ("edl.json", "render.json", "report.md", "verify.json", "signals/verify.json", "signals/story.json")]
    metadata = {p: p.read_bytes() if p.exists() else None for p in paths}
    backup = Path(mkdtemp(prefix=".purecut-repair-", dir=video.parent))
    saved = backup / video.name
    sides = [Path(p) for p in record.get("sidecars", [])]
    accepted = False

    def keep():
        nonlocal accepted
        accepted = True

    try:
        try:
            saved.hardlink_to(video)
        except OSError:
            copy2(video, saved)
        for side in sides:
            copy2(side, backup / side.name)
    except BaseException:
        for path in backup.iterdir():
            path.unlink()
        backup.rmdir()
        raise
    try:
        yield keep
    finally:
        if not accepted:
            if not video.exists() or not saved.samefile(video):
                saved.replace(video)
            for side in sides:
                (backup / side.name).replace(side)
            for path, data in metadata.items():
                if data is None:
                    path.unlink(missing_ok=True)
                else:
                    write_atomic(path, data)
        for path in (saved, *(backup / p.name for p in sides)):
            path.unlink(missing_ok=True)
        backup.rmdir()
