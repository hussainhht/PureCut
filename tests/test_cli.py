"""CLI contracts, including stdout as a machine-readable interface."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_language import Scripted, word

from purecut import cli, demo, doctor, pipeline
from purecut.analyzers import speech, vision
from purecut.core.workspace import read_json, write_json


OFFLINE = ("--no-vision", "--no-speech")


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setenv("PURECUT_HOME", str(tmp_path / "models"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setattr(speech, "default_transcriber", lambda size=None: None)
    monkeypatch.setattr(vision, "default_suite", lambda thorough=False: vision.Suite())
    monkeypatch.setattr(pipeline, "default_suite", lambda thorough=False: vision.Suite())
    monkeypatch.setattr(pipeline, "default_aligner", lambda lang: None)


def document(stdout, code):
    # json.loads rejects extra documents, text banners and progress messages.
    doc = json.loads(stdout)
    assert doc["exit_code"] == code and doc["ok"] is (code in (0, 3))
    return doc


@pytest.fixture
def call(capsys, tmp_path):
    def invoke(*args, code=0):
        if "--workdir" not in args:
            args = (*args, "--workdir", tmp_path / "work area")
        actual = cli.main([*map(str, args), "--json"])
        captured = capsys.readouterr()
        assert actual == code, (captured.out, captured.err)
        return document(captured.out, code)

    return invoke


@pytest.fixture(scope="module")
def small_cli_clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("cli") / "clip.mp4"
    return demo.make_video(path, demo.DemoSpec(width=320, height=180, seconds=4, shots=()))


@pytest.fixture
def movie(small_cli_clip, tmp_path):
    folder = tmp_path / "فيلم صغير"
    folder.mkdir()
    return shutil.copy(small_cli_clip, folder / "two words.mp4")


def test_analyze_with_arabic_default_workspace(movie, capsys):
    code = cli.main(["analyze", str(movie), *OFFLINE, "--json"])
    assert code == 0
    assert Path(document(capsys.readouterr().out, code)["workdir"]).is_relative_to(movie.parent)


def test_frame_with_arabic_output_name(movie, call):
    out = movie.with_name("صورة واحدة.jpg")
    result = call("frame", movie, "--at", 1, "-o", out)
    assert Path(result["file"]) == out and out.is_file()


def sha(path):
    return hashlib.sha256(path.read_bytes()).digest()


def test_demo_to_review_render_verify_and_interchange(call, tmp_path, monkeypatch):
    # Keep the real demo timeline and signals, but use the small frame size.
    make = demo.make_video

    def small_video(path, spec):
        spec.width, spec.height = 320, 180
        return make(path, spec)

    monkeypatch.setattr(demo, "make_video", small_video)
    files = call("demo", tmp_path / "عرض تجريبي")
    video = Path(files["video"])
    original = sha(video)
    inspected = call("inspect", video)
    assert Path(inspected["media"]["path"]) == video
    result = call("analyze", video, *OFFLINE)
    assert result["findings"] == {"visual": 0, "language": 1}
    assert result["coverage"]["speech"]["status"] == result["coverage"]["visual"]["status"] == "not_run"
    masked = Path(call("transcript", video)["file"]).read_text(encoding="utf-8")
    assert "damn" not in masked and "Get that *** disc!" in masked
    assert any("damn" in c["text"] for c in call("transcript", video, "--raw")["cues"])

    planned = call("plan", video, "--signals", files["signals"], code=3)
    path = Path(planned["edl"])
    assert planned["summary"]["needs_review"] > 0
    decisions = read_json(path)["decisions"]
    assert {d["category"] for d in decisions} == {"nudity", "profanity", "explicit_sex"}
    todo = call("review", video, code=3)["open"]
    assert any(d["category"] == "explicit_sex" for d in todo)
    assert set(call("review", video, "--approve", "all")["changed"]) == {d["id"] for d in todo}
    mute = next(d for d in decisions if d["actions"][0]["type"] == "mute_audio")
    call("review", video, "--set-range", mute["id"], "00:03.40", "4.0")
    updated = next(d for d in read_json(path)["decisions"] if d["id"] == mute["id"])
    assert (updated["start"], updated["end"]) == (3.4, 4)
    refused = call("review", video, "--reject", mute["id"], "--note", "test", code=2)
    assert "mandatory" in refused["error"]["message"]

    packet = call("packet", video, "--findings-only")
    folder = Path(packet["folder"])
    data = read_json(folder / "packet.json")
    assert data["video"] == video.name and len(data["findings"]) == len(decisions)
    assert packet["sheets"] == [s["file"] for s in data["sheets"]] and packet["sheets"]
    assert all((folder / s).read_bytes().startswith(b"\xff\xd8") for s in packet["sheets"])
    still = Path(call("frame", video, "--at", 2)["file"])
    assert still.read_bytes().startswith(b"\xff\xd8")
    answer = read_json(folder / "answer.template.json")
    answer["signals"] = [{"label": "gore", "start": 13, "end": 14, "score": 0.55}]
    write_json(folder / "answer.json", answer)
    stored = call("annotate", video, folder / "answer.json")
    assert read_json(stored["stored"])["signals"][0]["modality"] == "agent"

    out = tmp_path / "نسخة للعائلة.mp4"
    assert "overwrite" in call("render", video, "-o", video, "--overwrite", code=2)["error"]["message"]
    rendered = call("render", video, "-o", out, "--preset", "veryfast", "--jobs", 1)
    assert Path(rendered["output"]) == out and out.is_file()
    before = sha(out)
    assert "exists" in call("render", video, "-o", out, code=2)["error"]["message"]
    assert sha(out) == before
    report = call("verify", video, *OFFLINE, code=3)  # finished, but nobody listened or looked again
    assert report["result"] == "not_run" and Path(report["output"]) == out
    assert report["statement"] in Path(report["report"]).read_text(encoding="utf-8")

    kodi = Path(call("export", video, "--format", "kodi")["file"])
    mcf = Path(call("export", video, "--format", "mcf")["file"])
    assert kodi.suffix == ".edl" and mcf.suffix == ".mcf"
    imported = call("import", video, kodi, "--edl", tmp_path / "imported.json")
    assert imported["summary"]["removed_seconds"] >= 4
    imported = call("import", video, mcf)
    assert imported["signals"] > 0 and read_json(imported["stored"])["source"]["provider"] == "mcf"
    saved = path.read_bytes()
    assert call("clean", video)["freed_bytes"] > 0
    assert path.read_bytes() == saved and Path(report["report"]).is_file()

    # Isolate one-shot editing from the interchange and review files just created.
    edited = call("edit", video, "--yes", *OFFLINE, "--workdir", tmp_path / "new", "-o", tmp_path / "auto.mp4", code=3)
    assert Path(edited["output"]).is_file() and edited["verify"]["result"] == "not_run"
    assert sha(video) == original


def test_pending_requires_explicit_permission_and_rejection_requires_reason(movie, tmp_path, call):
    call("analyze", movie, *OFFLINE)
    answer = tmp_path / "review.json"
    write_json(answer, {"version": "1.0", "signals": [{"label": "gore", "start": 1, "end": 2, "score": 0.6}]})
    call("annotate", movie, answer)
    plan = call("plan", movie, code=3)
    (d,) = call("review", movie, code=3)["open"]
    assert d["status"] == "pending"
    out = tmp_path / "pending.mp4"
    error = call("render", movie, "-o", out, code=2)["error"]
    assert "--allow-pending" in error["hint"] and not out.exists()
    allowed = call("render", movie, "-o", out, "--allow-pending", code=3)
    assert allowed["needs_review"] == [d["id"]] and allowed["video"] == "copied" and out.is_file()
    error = call("review", movie, "--reject", d["id"], code=2)["error"]
    assert "--note" in error["message"]
    assert call("review", movie, "--reject", d["id"], "--note", "Only shapes")["open"] == []
    (rejected,) = read_json(plan["edl"])["decisions"]
    assert rejected["status"] == "rejected" and rejected["review"]["note"] == "Only shapes"


def test_json_error_codes(movie, tmp_path, call, monkeypatch):
    movie.with_suffix(".srt").write_text("unreadable subtitle")
    assert call("analyze", movie, *OFFLINE, code=1)["error"]["error"] == "error"
    assert call("analyze", movie, *OFFLINE, "--audio-tracks", "oops", code=2)["error"]["error"] == "usage"
    monkeypatch.setattr(doctor, "find_tool", lambda name: None)
    assert call("doctor", code=4)["ready"] is False
    assert call("inspect", tmp_path / "absent.mp4", code=5)["error"]["error"] == "invalid_media"
    bad = tmp_path / "invalid.json"
    write_json(bad, {"version": "1.0"})
    assert call("render", movie, "--edl", bad, code=6)["error"]["error"] == "invalid_edl"


def test_verify_failed_exit_code(movie, call):
    demo.make_subtitles(movie.with_suffix(".en.srt"), [(1, 2, "damn")])
    call("analyze", movie, *OFFLINE)
    call("plan", movie)
    result = call("verify", movie, "-o", movie, *OFFLINE, code=7)
    assert result["result"] == "fail"
    assert [c["check"] for c in result["checks"] if c["status"] == "fail"] == ["subtitles"]


def test_informational_commands(call, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert call("policy")["policy"]["claims"]["guarantee_clean"] is False
    assert call("models", "list")["models"]
    assert call("skills", "list")["registry"]["skills"]
    assert "language" in call("route", "كتم الشتائم فقط")["goals"]


def process(*args):
    return subprocess.run([sys.executable, "-m", "purecut", *map(str, args), "--json"],
                          capture_output=True, encoding="utf-8", timeout=30)


def test_module_entrypoint_success_and_error(movie):
    result = process("inspect", movie)
    assert result.returncode == 0, result.stderr
    assert Path(document(result.stdout, 0)["media"]["path"]) == movie
    result = process("inspect", movie.with_name("ملف مفقود.mp4"))
    assert result.returncode == 5
    assert document(result.stdout, 5)["error"]["error"] == "invalid_media"


def test_parser_usage_error_is_json():
    result = process("frame", "video.mp4")  # missing --at
    assert result.returncode == 2
    assert "--at" in document(result.stdout, 2)["error"]["message"]


def test_missing_import_is_json(movie, tmp_path, call):
    assert call("import", movie, tmp_path / "missing.edl", code=2)["error"]["error"] == "usage"


def test_edit_second_round_prints_only_one_document(movie, tmp_path, call, monkeypatch):
    # Analysis misses a tone. Only verification hears it and triggers a second render.
    passes = iter([Scripted(), Scripted(word("damn", 1.5, 1.9)), Scripted()])
    monkeypatch.setattr(cli, "_detectors", lambda args: (vision.Suite(), next(passes)))
    out = tmp_path / "retry.mp4"
    done = call("edit", movie, "--yes", "--no-vision", "-o", out, code=3)
    assert done["verify"]["result"] == "not_run"
    assert next(c for c in done["verify"]["checks"] if c["check"] == "mutes")["status"] == "pass"


def test_open_decisions_are_named_even_when_every_check_passes(movie, tmp_path, call, capsys, monkeypatch):
    from purecut import verify

    call("analyze", movie, *OFFLINE)
    call("plan", movie)
    answer = {"output": "x.mp4", "source": str(movie), "result": "pass", "checks": [{"check": "blurs", "status": "pass", "detail": "ok"}], "statement": "Can miss content.",
              "unresolved": ["d0007"]}  # fmt: skip
    monkeypatch.setattr(verify, "verify", lambda *a, **k: answer)
    assert call("verify", movie, "-o", movie, *OFFLINE, code=3)["result"] == "pass"
    cli.main(["verify", str(movie), "-o", str(movie), *OFFLINE, "--workdir", str(tmp_path / "work area")])
    assert "1 decision(s) still need review: d0007." in capsys.readouterr().out
    answer["unresolved"] = []
    call("verify", movie, "-o", movie, *OFFLINE, code=0)


def test_only_long_commands_step_back_and_only_as_a_program(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(cli, "_long_work", lambda: asked.append(sys.argv[1]))
    for command in ("models", "verify"):
        monkeypatch.setattr(sys, "argv", ["purecut", command, *([str(tmp_path / "none.mp4")] if command == "verify" else [])])
        cli.main()
    assert asked == ["verify"]
    cli.main(["verify", str(tmp_path / "none.mp4")])  # called from another program: its priority is its own business
    assert asked == ["verify"]



def test_repair_reverts_new_failure_with_no_new_findings(movie, tmp_path, call, monkeypatch):
    from purecut.core.media import fingerprint
    from purecut.verify import _Verifier

    passes = iter([Scripted(), Scripted(word("damn", 1.5, 1.9)), Scripted()])
    monkeypatch.setattr(cli, "_detectors", lambda args: (vision.Suite(), next(passes)))
    original = _Verifier.blurs
    checked = []

    def regress(self):
        checked.append(self.out.fingerprint)
        if len(checked) == 2:
            return {"check": "blurs", "status": "fail", "problems": ["test regression"], "detail": "test"}
        return original(self)

    monkeypatch.setattr(_Verifier, "blurs", regress)
    out = tmp_path / "retry.mp4"
    result = call("edit", movie, "--yes", "--no-vision", "-o", out, code=7)["verify"]
    assert len(checked) == 2 and checked[0] != checked[1]
    assert result["repair"]["stop"] == "reverted_no_improvement"
    assert result["repair"]["selected_pass"] == 0
    assert result["output_fingerprint"] == fingerprint(out) == checked[0]
    ws = next((tmp_path / "work area").iterdir())
    assert read_json(ws / "verify.json") == result
    assert read_json(ws / "renders/r001.json")["edl_hash"] == result["edl_hash"]
    assert not (ws / "renders/r002.json").exists()
