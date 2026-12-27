"""FilmCraft protocol checks and end-to-end tests against the optional local editor."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import NTSC, barcodes, decode, pcm, tone

from purecut import demo
from purecut.adapters.filmcraft import client
from purecut.adapters.filmcraft.client import FilmCraft, find_filmcraft, version
from purecut.adapters.filmcraft.project import TICKS, build_project
from purecut.core.errors import MissingDependency, PureCutError, UsageError
from purecut.core.media import probe, read_frame_table
from purecut.core.policy import load_policy
from purecut.core.proc import ffmpeg_base, run
from purecut.core.resolve import build_plan

pytestmark = pytest.mark.filmcraft


@pytest.fixture
def filmcraft(monkeypatch):
    local = Path(__file__).resolve().parents[1] / ".tools" / "filmcraft"
    exe = find_filmcraft() or shutil.which("filmcraft-cli", path=str(local))
    if not exe:
        pytest.skip("filmcraft-cli is not installed")
    monkeypatch.setenv("PURECUT_FILMCRAFT", exe)


def test_missing_binary(monkeypatch, tmp_path):
    monkeypatch.setenv("PURECUT_FILMCRAFT", str(tmp_path / "absent"))
    assert find_filmcraft() is None
    with pytest.raises(MissingDependency) as error, FilmCraft():
        pytest.fail("Started a missing binary")
    assert "PURECUT_FILMCRAFT" in error.value.hint


@pytest.fixture
def server(tmp_path, monkeypatch):
    script = tmp_path / "server.py"
    script.write_text(
        r'''
import json, sys, time
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    out = {"jsonrpc": "2.0", "id": msg["id"]}
    method = msg["method"]
    if method == "initialize":
        out["result"] = {"serverInfo": {"version": "test"}}
    elif method == "die":
        print("decoder crashed", file=sys.stderr)
        sys.exit(2)
    elif method == "hang":
        time.sleep(30)
    elif method == "invalid":
        print("bad json", flush=True)
        continue
    elif method == "error":
        out["error"] = {"code": -1, "message": "bad parameter"}
    elif msg["params"]["name"] == "ui_inspect":
        out["result"] = {"content": [{"text": "live UI"}]}
    else:
        print("x" * 100000, file=sys.stderr)
        print(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress"}))
        out["result"] = {"isError": True, "content": [{"text": "clip missing"}]}
    print(json.dumps(out), flush=True)
''', encoding="utf-8")
    processes = []
    popen = subprocess.Popen

    def launch(args, **kwargs):
        p = popen([sys.executable, str(script), *args[1:]], **kwargs)
        processes.append(p)
        return p

    monkeypatch.setenv("PURECUT_FILMCRAFT", sys.executable)
    monkeypatch.setattr(client.subprocess, "Popen", launch)
    yield
    assert len(processes) == 2 and all(p.poll() is not None for p in processes)


def test_protocol_errors(server):
    with FilmCraft() as fc:
        assert fc.mode == "mcp --headless"
        with pytest.raises(PureCutError, match="bad parameter"):
            fc.request("error", {})
        with pytest.raises(PureCutError, match="clip missing"):
            fc.cmd("timeline.razor")
        with pytest.raises(PureCutError, match="bad json"):
            fc.request("invalid", {})


def test_dead_process(server):
    with FilmCraft() as fc, pytest.raises(PureCutError, match="decoder crashed"):
        fc.request("die", {})


def test_timeout(server):
    with FilmCraft() as fc, pytest.raises(PureCutError, match="timed out"):
        fc.request("hang", {}, timeout=0.2)


def decision(name, start, end, action, status="approved"):
    return dict(id=name, start=start, end=end, status=status, actions=[action], policy_rule="R6", reason="Review " + name, confidence=0.91)


def test_export_and_reopen(filmcraft, tmp_path):
    spec = demo.DemoSpec(seconds=5, target=(1, 4))
    src = demo.make_video(tmp_path / "movie.mp4", spec)
    digest = hashlib.sha256(src.read_bytes()).digest()
    info = probe(src)
    keys = [{"t": n / 24, "box": demo.target_box(spec, n / 24)} for n in range(24, 96, 3)]
    region = {"shape": "ellipse", "start": 1, "end": 4, "keyframes": keys}
    edl = {"decisions": [
        decision("cut", 2, 2.5, {"type": "remove_segment"}),
        decision("disc", 0, 5, {"type": "blur_region", "regions": [region]}, "provisional"),
        decision("word", 1.5, 1.9, {"type": "mute_audio", "mode": "mute"}),
        decision("beep", 3.5, 3.9, {"type": "mute_audio", "mode": "beep"}),
        decision("check", 0.25, 1, {"type": "remove_segment"}, "pending"),
        decision("ignore", 2.2, 4, {"type": "blur_full"}, "rejected"),
    ]}
    plan = build_plan(edl, info, read_frame_table(info), load_policy())
    project, export = tmp_path / "review.fcproj", tmp_path / "render.mp4"
    times = []

    def progress(stage, fraction, message):
        if stage == "export":
            times.append(time.monotonic())

    result = build_project(info, plan, edl, project, export=export, progress=progress)
    print(result.notes)
    assert result.version == version()
    assert (result.path, result.export) == (project, export)
    assert hashlib.sha256(src.read_bytes()).digest() == digest
    with pytest.raises(UsageError, match="already exists"):
        build_project(info, plan, edl, project)
    with FilmCraft() as fc:
        fc.cmd("file.open", path=str(project))
        seq = fc.tool("sequence_inspect")
        markers = seq["markers"]
        assert len(markers) == len(edl["decisions"])
        for d in edl["decisions"]:
            marker = next(m for m in markers if m["name"] == f"[{d['status']}] {d['id']} R6")
            assert d["reason"] in marker["comment"] and "0.91" in marker["comment"]
        assert next(m["start"] for m in markers if "beep" in m["name"]) == 3 * TICKS
        assert [(c["start"], c["end"]) for c in seq["video"][0]["items"] if any(e["masks"] for e in c["effects"])] == [
            (TICKS, 2 * TICKS), (2 * TICKS, 7 * TICKS // 2)
        ]
    order = [n for n in range(spec.frames) if not 48 <= n < 60]
    print(f"{len(order)} frames in {times[1] - times[0]:.2f} s ({len(order) / (times[1] - times[0]):.1f} fps)")
    assert barcodes(export) == order
    original = decode(src)
    for frame, n in zip(decode(export), order, strict=True):
        assert demo.read_barcode(frame) == n
        box = demo.target_box(spec, n / 24)
        if box:
            x, y, w, h = box
            cx, cy = round((x + w / 2) * spec.width), round((y + h / 2) * spec.height)
            inner = np.s_[cy - 18:cy + 18, cx - 18:cx + 18, 1]
            assert frame[inner].std() < 0.25 * original[n][inner].std(), n
            far = np.s_[:, :160] if cx > spec.width / 2 else np.s_[:, -160:]
            assert np.abs(frame[far].astype(float) - original[n][far]).mean() < 6, n
    samples = pcm(export)
    assert tone(samples, 500, 0.55, 0.85) > 0.12
    assert tone(samples, 550, 1.55, 1.85) < 0.003
    assert tone(samples, 600, 2.05, 2.35) > 0.12
    assert tone(samples, 650, 3.05, 3.35) < 0.003
    assert tone(samples, 1000, 3.05, 3.35) > 0.08
    assert tone(samples, 700, 4.05, 4.35) > 0.12


def test_card_and_mask_failure(filmcraft, tmp_path, monkeypatch):
    spec = demo.DemoSpec(width=384, height=216, seconds=3.003, fps=NTSC, target=(0, 3))
    src = demo.make_video(tmp_path / "source.mp4", spec)
    sidecar = demo.make_subtitles(tmp_path / "source.en.srt", [(2.1, 2.8, "Next line.")])
    info = probe(src)
    text = "وصلت إلى المحطة"
    card = {"text": text, "language": "ar", "seconds": 0.5, "keep_dialogue": {"start": 1.5, "end": 1.9}}
    region = {"shape": "rect", "keyframes": [{"t": 0, "box": demo.target_box(spec, 0)}]}
    edl = {
        "outputs": {"sidecars": [str(sidecar)]},
        "decisions": [
            decision("card", 1, 2, {"type": "remove_segment", "card": card}),
            decision("fail", 0.25, 0.75, {"type": "blur_region", "regions": [region]}),
            decision("full", 2.25, 2.75, {"type": "blur_full"}),
        ],
    }
    plan = build_plan(edl, info, read_frame_table(info), load_policy())
    project, export = tmp_path / "card.fcproj", tmp_path / "card.mp4"
    original = FilmCraft.cmd

    def fail_mask(self, command, **params):
        if command == "masks.set":
            raise PureCutError("simulated mask error")
        return original(self, command, **params)

    monkeypatch.setattr(FilmCraft, "cmd", fail_mask)
    result = build_project(info, plan, edl, project, export=export)
    assert any("simulated mask error" in note for note in result.notes)
    with FilmCraft() as fc:
        fc.cmd("file.open", path=str(project))
        seq = fc.tool("sequence_inspect")
        graphic = seq["video"][1]["items"][0]
        assert fc.cmd("graphics.list", clip=graphic["clip"])["layers"][0]["text"] == text
        assert "Next line." in str(fc.cmd("captions.list", track="C1"))
    frames = decode(export, gray=True)
    assert len(frames) == 60
    for n, frame in enumerate(frames):
        if 24 <= n < 36:
            assert frame.mean() < 10 and frame.max() > 160, n
        elif 6 <= n < 18 or 42 <= n < 54:
            # A blurred barcode retains broad light/dark bands but loses its sharp cell edges.
            assert np.abs(np.diff(frame[:12, :192].astype(float))).max() < 40, n
        else:
            assert demo.read_barcode(frame) == (n if n < 24 else n + 12)
    assert tone(pcm(export), 550, 1.05, 1.35) > 0.12


def test_alternate_audio(filmcraft, tmp_path):
    source = demo.make_video(tmp_path / "clip.mp4", demo.DemoSpec(width=320, height=180, seconds=2))
    movie = tmp_path / "dual.mp4"
    run(ffmpeg_base() + ["-i", str(source), "-map", "0:v", "-map", "0:a", "-map", "0:a",
                         "-c", "copy", "-c:a:0", "eac3", str(movie)])
    info = probe(movie)
    action = {"type": "mute_audio", "mode": "mute", "audio_tracks": [0]}
    edl = {"decisions": [decision("word", 0.5, 0.9, action)]}
    plan = build_plan(edl, info, read_frame_table(info), load_policy())
    project, export = tmp_path / "audio.fcproj", tmp_path / "audio.mp4"
    with pytest.raises(UsageError, match="overwrite a source"):
        build_project(info, plan, edl, project, export=movie, overwrite=True)
    result = build_project(info, plan, edl, project, export=export)
    assert any("stereo WAV" in note for note in result.notes)
    with FilmCraft() as fc:
        fc.cmd("file.open", path=str(project))
        primary, _, alternate, _ = fc.tool("sequence_inspect")["audio"]
        assert not primary["muted"] and alternate["muted"]
        assert [c["gainDb"] for c in primary["items"]] == [0, -96, 0]
        assert [c["gainDb"] for c in alternate["items"]] == [0]
    samples = pcm(export)
    assert tone(samples, 500, 0.55, 0.85) < 0.003
    assert tone(samples, 550, 1.55, 1.85) > 0.12
