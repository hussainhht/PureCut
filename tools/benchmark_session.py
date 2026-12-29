"""Run cold and warm measurements in a new temporary folder on generated media only."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from purecut import demo, pipeline
from purecut.analyzers import speech, visual
from purecut.analyzers.vision import Suite, default_suite
from purecut.core.policy import load_policy
from purecut.core.workspace import read_json
from purecut.verify import _Verifier, verify


def peak_bytes():
    if os.name == "nt":
        return int(subprocess.check_output(["powershell.exe", "-NoProfile", "-Command",
                                            f"(Get-Process -Id {os.getpid()}).PeakWorkingSet64"]))
    return None


def measure(root: Path, sample: dict, models: bool, name: str) -> dict:
    policy = load_policy()
    timings = {}

    def timed(key, fn, *args, **kwargs):
        start = time.perf_counter()
        value = fn(*args, **kwargs)
        timings[key] = round(timings.get(key, 0) + time.perf_counter() - start, 4)
        return value

    def instrument(owner, attr, key):
        original = getattr(owner, attr)
        stack.enter_context(patch.object(owner, attr, lambda *a, **kw: timed(key, original, *a, **kw)))

    cpu, wall = time.process_time(), time.perf_counter()
    info, ws = timed("open", pipeline.open_video, sample["video"], root / "work")
    suite = default_suite() if models else Suite()
    asr = speech.default_transcriber() if models else None
    options = pipeline.AnalyzeOptions(vision=models, speech=models, language="en")
    with ExitStack() as stack:
        instrument(pipeline, "scan", "scan_including_decode")
        instrument(visual, "visual_signals", "detail")
        instrument(visual, "_scenes", "grouping")
        instrument(speech, "transcribe_track", "transcription")
        instrument(pipeline, "language_signals", "language")
        instrument(pipeline, "track_region", "track_worker_sum")
        instrument(_Verifier, "blurs", "blur_check")
        analysis = timed("analysis", pipeline.analyze, info, ws, policy, options, suite=suite, asr=asr)
        if "transcription" in timings:
            timings["source_transcription"] = timings.pop("transcription")
        edl = timed("plan_including_tracking", pipeline.plan, info, ws, policy, [read_json(sample["signals"])])
        result, plan = timed("render", pipeline.render_edl, info, ws, policy, edl, root / "render.mp4")
        report = timed("verify", verify, info, ws, policy, edl, result.output, suite=suite, asr=asr)
    return {
        "run": name, "wall_s": round(time.perf_counter() - wall, 4), "python_cpu_s": round(time.process_time() - cpu, 4),
        "python_peak_bytes": peak_bytes(), "seconds": timings, "workspace_bytes": sum(f.stat().st_size for f in ws.dir.rglob("*") if f.is_file()),
        "output_bytes": result.output.stat().st_size, "vision": analysis["coverage"]["visual"]["status"],
        "speech": analysis["coverage"]["speech"]["status"], "blurs": len(plan.blurs), "cuts": len(plan.removed),
        "audio": len(plan.audio), "checks": {c["check"]: c["status"] for c in report["checks"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="use installed models in addition to synthetic signals")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sample = demo.make_demo(root)
        for name in ("cold", "warm"):
            print(json.dumps(measure(root, sample, args.models, name)), flush=True)


if __name__ == "__main__":
    main()

