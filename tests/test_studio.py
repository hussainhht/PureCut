"""Tests for PureCut Review Studio server, streaming, previews, waveforms and feedback."""

from __future__ import annotations

import http.client
import json
import shutil
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from conftest import barcodes

from purecut import demo, pipeline
from purecut.core import jobs as jobsmod
from purecut.core.media import probe, read_frame_table
from purecut.core.policy import load_policy
from purecut.core.proc import ffmpeg_base, run
from purecut.core.workspace import read_json, write_json
from purecut.evaluate import evaluate, from_edl
from purecut.studio import compare, detail, feedback, media, server

DEMO_ROOT = Path(__file__).resolve().parent.parent / ".tools" / "studio-demo"
DEMO_JOB = DEMO_ROOT / ".purecut" / "studio_demo-05eea4e981"
POLICY = load_policy()


def _copy_demo_job(tmp_path: Path) -> tuple[Path, Path, str]:
    """Copy the harmless generated demo job's metadata (referencing existing demo videos read-only)."""
    dst_root = tmp_path / "demo_copy"
    job_dir = dst_root / ".purecut" / "studio_demo-05eea4e981"
    shutil.copytree(DEMO_JOB, job_dir)
    # Remove any preview/waveform/feedback from copy to start clean.
    for sub in ("preview", "waveform"):
        shutil.rmtree(job_dir / sub, ignore_errors=True)
    (job_dir / "feedback.json").unlink(missing_ok=True)
    return dst_root, job_dir, detail.job_id(job_dir)


class LiveServer:
    """Context manager running StudioServer on an ephemeral 127.0.0.1 port."""

    def __init__(self, workdirs: list[Path], job: str | None = None) -> None:
        self.srv = server.make_server(workdirs, job, port=0)
        self.port = self.srv.port
        self._thread = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def __enter__(self) -> "LiveServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.srv.shutdown()
        self._thread.join(timeout=5)
        self.srv.close_all()

    def request(self, method: str, path: str, *, body: bytes | dict | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            hdrs = {"Host": f"127.0.0.1:{self.port}"}
            payload: bytes | None = None
            if isinstance(body, dict):
                payload = json.dumps(body).encode("utf-8")
                hdrs["Content-Type"] = "application/json"
            elif isinstance(body, bytes):
                payload = body
            if headers:
                hdrs.update(headers)
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
        finally:
            conn.close()


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PURECUT_HOME", str(tmp_path / "purecut_home"))
    return tmp_path / "purecut_home"


@pytest.fixture
def studio(tmp_path, isolated_home):
    root, job_dir, jid = _copy_demo_job(tmp_path)
    with LiveServer([root]) as srv:
        yield srv, job_dir, jid


def test_media_ranges_if_range_parallel_and_disconnect(studio):
    srv, _, jid = studio
    src_path = DEMO_ROOT / "studio demo.mp4"
    raw = src_path.read_bytes()
    size = len(raw)

    # HEAD
    st, hdr, body = srv.request("HEAD", f"/media/{jid}/source")
    assert st == 200 and body == b""
    assert hdr["accept-ranges"] == "bytes"
    assert int(hdr["content-length"]) == size
    etag = hdr["etag"]

    # Closed range
    st, hdr, body = srv.request("GET", f"/media/{jid}/source", headers={"Range": "bytes=100-1123"})
    assert st == 206 and body == raw[100:1124]
    assert hdr["content-range"] == f"bytes 100-1123/{size}"

    # Open-ended range
    st, hdr, body = srv.request("GET", f"/media/{jid}/source", headers={"Range": f"bytes={size - 512}-"})
    assert st == 206 and body == raw[size - 512 :]
    assert hdr["content-range"] == f"bytes {size - 512}-{size - 1}/{size}"

    # Suffix range
    st, hdr, body = srv.request("GET", f"/media/{jid}/source", headers={"Range": "bytes=-256"})
    assert st == 206 and body == raw[-256:]

    # Unsatisfiable -> 416
    st, hdr, _ = srv.request("GET", f"/media/{jid}/source", headers={"Range": f"bytes={size + 10}-"})
    assert st == 416 and hdr["content-range"] == f"bytes */{size}"

    # If-Range matching ETag -> 206; mismatched -> 200 full
    st, _, body = srv.request("GET", f"/media/{jid}/source", headers={"Range": "bytes=0-99", "If-Range": etag})
    assert st == 206 and body == raw[:100]
    st, hdr, body = srv.request("GET", f"/media/{jid}/source", headers={"Range": "bytes=0-99", "If-Range": '"stale"'})
    assert st == 200 and len(body) == size

    # Parallel range requests across source and output (two <video> elements)
    out_raw = (DEMO_ROOT / "studio demo.purecut.mp4").read_bytes()

    def fetch(i: int) -> bool:
        which = "source" if i % 2 == 0 else "output"
        ref = raw if which == "source" else out_raw
        a = (i * 4096) % (len(ref) - 2048)
        b = a + 2047
        code, _, chunk = srv.request("GET", f"/media/{jid}/{which}", headers={"Range": f"bytes={a}-{b}"})
        return code == 206 and chunk == ref[a : b + 1]

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(fetch, range(16)))

    # Client drops connection mid-stream: server stays healthy
    with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as sock:
        sock.sendall(f"GET /media/{jid}/source HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n\r\n".encode())
        sock.recv(512)
    st, _, _ = srv.request("GET", "/api/jobs")
    assert st == 200


def test_security_host_origin_content_type_and_body_limit(studio):
    srv, _, jid = studio

    # DNS rebinding Host check
    st, hdr, _ = srv.request("GET", "/api/jobs", headers={"Host": f"evil.example:{srv.port}"})
    assert st == 403
    assert "access-control-allow-origin" not in hdr

    # localhost Host is allowed, security headers and no-store present
    st, hdr, _ = srv.request("GET", "/api/jobs", headers={"Host": f"localhost:{srv.port}"})
    assert st == 200
    assert hdr["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in hdr["content-security-policy"]
    assert hdr["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in hdr

    item = {"kind": "missed", "verdict": "missed", "category": "nudity", "src": [1.0, 2.0]}

    # Bad Origin on POST -> 403
    st, _, _ = srv.request("POST", f"/api/jobs/{jid}/feedback", body=item, headers={"Origin": "http://evil.example"})
    assert st == 403

    # Wrong Content-Type on POST -> 415
    st, _, _ = srv.request("POST", f"/api/jobs/{jid}/feedback", body=b"{}", headers={"Content-Type": "text/plain"})
    assert st == 415

    # Body > 1 MB -> 413
    big = b"{" + b" " * (server.MAX_BODY_BYTES + 10) + b"}"
    st, _, _ = srv.request("POST", f"/api/jobs/{jid}/feedback", body=big, headers={"Content-Type": "application/json"})
    assert st == 413

    # Same-origin localhost POST works, bad Origin on DELETE -> 403
    st, _, data = srv.request(
        "POST",
        f"/api/jobs/{jid}/feedback",
        body=item,
        headers={"Host": f"localhost:{srv.port}", "Origin": f"http://localhost:{srv.port}"},
    )
    assert st == 201
    fid = json.loads(data)["id"]
    st, _, _ = srv.request("DELETE", f"/api/jobs/{jid}/feedback/{fid}", headers={"Origin": "http://evil.example"})
    assert st == 403


def test_a_refused_request_with_a_body_always_gets_its_answer(studio):
    """The body is never read then. Closing the connection on it would lose the answer, keeping it open would mix it up with the next request."""
    srv, _, jid = studio
    text = {"Content-Type": "text/plain"}
    for _ in range(40):
        assert srv.request("POST", f"/api/jobs/{jid}/feedback", body=b"x" * 40_000, headers=text)[0] == 415
    st, headers, _ = srv.request("POST", "/api/jobs/unknown/feedback", body=b"x" * 40_000, headers=text)
    assert st == 404 and headers["connection"] == "close"


def test_asset_traversal_and_caching(studio):
    srv, _, _ = studio
    for bad in ("/assets/../API.md", "/assets/%2e%2e/API.md", "/assets/..%5cAPI.md", "/assets/fonts/../../server.py"):
        st, _, _ = srv.request("GET", bad)
        assert st == 403, bad

    # Valid asset from web/
    st, hdr, body = srv.request("GET", "/assets/timemap.js")
    assert st == 200 and len(body) > 0
    assert hdr["content-type"].startswith("text/javascript")
    assert hdr["cache-control"] == "no-cache" and "etag" in hdr

    st, _, body = srv.request("GET", "/assets/timemap.js", headers={"If-None-Match": hdr["etag"]})
    assert st == 304 and body == b""


def test_feedback_persistence_validation_concurrency_and_legacy(studio):
    srv, job_dir, jid = studio

    # Pre-seed an old unknown item to verify backward-compatible reads
    legacy = {"id": "f0001", "state": "open", "kind": "legacy_kind", "verdict": "old_verdict", "src": [1.0, 2.0], "extra_v0": 42}
    write_json(job_dir / "feedback.json", {"version": "0.9", "items": [legacy]})

    st, _, data = srv.request("GET", f"/api/jobs/{jid}/feedback")
    assert st == 200 and json.loads(data)["items"][0]["extra_v0"] == 42

    # Validation errors -> 400
    bad_payloads = [
        {"kind": "bad", "verdict": "missed", "category": "nudity", "src": [1, 2]},
        {"kind": "missed", "verdict": "bogus", "category": "nudity", "src": [1, 2]},
        {"kind": "missed", "verdict": "missed", "category": "bogus", "src": [1, 2]},
        {"kind": "missed", "verdict": "missed", "category": "nudity", "src": [5, 2]},
        {"kind": "missed", "verdict": "missed", "category": "nudity", "src": [-1, 2]},
        {"kind": "missed", "verdict": "missed", "category": "nudity", "src": [1, 2], "expected": ["nope"]},
        {"kind": "missed", "verdict": "missed", "category": "nudity", "src": [1, 2], "region": {"t": 1.5, "box": [0.9, 0.1, 0.3, 0.2]}},
    ]
    for bad in bad_payloads:
        st, _, err = srv.request("POST", f"/api/jobs/{jid}/feedback", body=bad)
        assert st == 400 and "error" in json.loads(err), bad

    # Create item in mapped range (after 26-34 cut + 5s card => -3s shift)
    st, _, data = srv.request(
        "POST",
        f"/api/jobs/{jid}/feedback",
        body={
            "kind": "edit",
            "edit": "d0005",
            "verdict": "insufficient_blur",
            "category": "nudity",
            "expected": ["enlarge_blur", "better_tracking"],
            "src": [41.7, 46.8],
            "region": {"t": 43.0, "box": [0.2, 0.25, 0.3, 0.4]},
            "note": "Edge leaks at 43s",
        },
    )
    assert st == 201
    created = json.loads(data)
    assert created["id"] == "f0002"
    assert created["out"] == [[38.7, 43.8]]

    # PATCH updates state and recomputes out (into removed 26-34 range -> out == [])
    st, _, data = srv.request("PATCH", f"/api/jobs/{jid}/feedback/f0002", body={"state": "resolved", "src": [27.0, 30.0]})
    assert st == 200
    patched = json.loads(data)
    assert patched["state"] == "resolved" and patched["out"] == []

    # Concurrent POSTs survive without lost writes
    def post_one(k: int) -> int:
        code, _, _ = srv.request(
            "POST",
            f"/api/jobs/{jid}/feedback",
            body={"kind": "missed", "verdict": "missed", "category": "gore", "src": [10.0 + k, 11.0 + k]},
        )
        return code

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(post_one, range(8))) == [201] * 8

    items = json.loads(srv.request("GET", f"/api/jobs/{jid}/feedback")[2])["items"]
    assert len(items) == 10  # 1 legacy + 1 created + 8 concurrent
    assert len({it["id"] for it in items}) == 10

    # DELETE
    st, _, body = srv.request("DELETE", f"/api/jobs/{jid}/feedback/f0002")
    assert st == 204 and body == b""
    st, _, _ = srv.request("DELETE", f"/api/jobs/{jid}/feedback/f0002")
    assert st == 404


def test_prompts_and_exports_evaluate_compatible(studio):
    srv, job_dir, jid = studio

    # 1) Edit item near candidate c0001 (at 18-19s) with region & note
    r1 = json.loads(
        srv.request(
            "POST",
            f"/api/jobs/{jid}/feedback",
            body={
                "kind": "edit",
                "edit": "d0003",
                "verdict": "incomplete_mask",
                "category": "nudity",
                "expected": ["enlarge_blur", "better_tracking"],
                "src": [10.2, 15.8],
                "region": {"t": 14.0, "box": [0.3, 0.2, 0.25, 0.35]},
                "note": "Tracker slips on the last second.",
            },
        )[2]
    )
    # 2) Removed scene item -> "removed from the copy"
    srv.request(
        "POST",
        f"/api/jobs/{jid}/feedback",
        body={
            "kind": "edit",
            "edit": "d0004",
            "verdict": "unnecessary_cut",
            "category": "explicit_sex",
            "expected": ["restore"],
            "src": [26.0, 34.0],
            "note": "Scene was harmless.",
        },
    )
    # 3) Confirmed-correct item -> excluded from prompts, kept in exports
    r3 = json.loads(
        srv.request(
            "POST",
            f"/api/jobs/{jid}/feedback",
            body={
                "kind": "edit",
                "edit": "d0008",
                "verdict": "correct",
                "category": "intimate_scene",
                "src": [60.75, 66.25],
                "note": "Looks good.",
            },
        )[2]
    )

    # Single-item prompt
    st, hdr, raw = srv.request("GET", f"/api/jobs/{jid}/feedback/{r1['id']}/prompt")
    assert st == 200 and hdr["content-type"].startswith("text/plain")
    text = raw.decode("utf-8")
    for expected_piece in (
        "studio demo.mp4",
        "05eea4e981",
        "r001",
        "d0003",
        "00:00:10.200",
        "00:00:15.800",
        "R3",
        "Nudity",
        "blurs the person and follows them",
        "area blurred",
        "93%",
        "Local picture models",
        "c0001",  # within 5 s of 15.8 s (18.0-19.0)
        "x=0.3000, y=0.2000, w=0.2500, h=0.3500",
        "> Tracker slips on the last second.",
        "purecut frame",
        feedback.CLOSING,
    ):
        assert expected_piece in text, expected_piece

    # All-open prompt: numbered problems, excludes 'correct'
    st, _, raw = srv.request("GET", f"/api/jobs/{jid}/prompt?state=open")
    assert st == 200
    all_text = raw.decode("utf-8")
    assert "1. [f0001]" in all_text and "2. [f0002]" in all_text
    assert "removed from the copy" in all_text
    assert r3["id"] not in all_text and "d0008" not in all_text
    assert feedback.CLOSING in all_text

    # feedback.json export includes 'correct' and feeds cleanly into purecut.evaluate.evaluate
    st, hdr, raw = srv.request("GET", f"/api/jobs/{jid}/feedback.json")
    assert st == 200 and "attachment" in hdr["content-disposition"]
    doc = json.loads(raw)
    assert doc["version"] == "1.0" and len(doc["cases"]) == 3
    assert any(c["verdict"] == "correct" for c in doc["cases"])
    edl = read_json(job_dir / "edl.json")
    report = evaluate(from_edl(edl), doc["truth"])
    assert report["overall"]["labelled"] == 2  # d0003 (incomplete_mask) + d0008 (correct); d0004 (unnecessary_cut/restore) is negative

    # feedback.md export includes both problems and confirmed-correct section
    st, hdr, raw = srv.request("GET", f"/api/jobs/{jid}/feedback.md")
    assert st == 200 and "text/markdown" in hdr["content-type"]
    md = raw.decode("utf-8")
    assert "## Confirmed Correct" in md and r3["id"] in md


def test_candidate_feedback_and_prompt(studio):
    srv, _, jid = studio
    # Candidate c0001 (gore, 18.0-19.0, score 0.41) marked as missed
    st, _, data = srv.request(
        "POST",
        f"/api/jobs/{jid}/feedback",
        body={
            "kind": "edit",
            "edit": "c0001",
            "verdict": "missed",
            "category": "gore",
            "expected": ["blur_region"],
            "src": [18.0, 19.0],
            "note": "Should have blurred this wound.",
        },
    )
    assert st == 201
    fid = json.loads(data)["id"]
    st, _, raw = srv.request("GET", f"/api/jobs/{jid}/feedback/{fid}/prompt")
    assert st == 200
    text = raw.decode("utf-8")
    assert "c0001" in text and "gore" in text and "0.41" in text
    assert "nothing was done" in text.lower()
    assert "Weak gore signal under the review threshold of R5; not edited" in text

    # Candidate marked 'correct' (leaving it alone was right) must NOT become a positive truth label
    st, _, _ = srv.request("PATCH", f"/api/jobs/{jid}/feedback/{fid}", body={"verdict": "correct", "expected": []})
    assert st == 200
    doc = json.loads(srv.request("GET", f"/api/jobs/{jid}/feedback.json")[2])
    assert doc["truth"]["labels"] == []


def test_frames_endpoint_and_validation(studio):
    srv, _, jid = studio
    st, _, raw = srv.request("GET", f"/api/jobs/{jid}/frames?t=12.5&count=24")
    assert st == 200
    times = json.loads(raw)["times"]
    assert len(times) == 24
    assert times == sorted(times) and times[0] <= 12.5 <= times[-1]

    for bad_q in ("", "t=-0.5", "t=nan", "t=inf", "t=abc", "t=1&count=1", "t=1&count=601", "t=1&count=12.5", "t=1&count=abc"):
        st, _, err = srv.request("GET", f"/api/jobs/{jid}/frames?{bad_q}")
        assert st == 400 and "error" in json.loads(err), bad_q


def test_preview_clock_sound_and_damaged(tmp_path, isolated_home):
    """Preview frame n must match source frame n within +-2 ms and carry the same barcode, for sound and damaged files."""
    spec = demo.DemoSpec(width=640, height=360, seconds=4.0, shots=(2.0,), target=(1.0, 3.0), words=((1.0, 1.5),))
    sound_path = tmp_path / "sound.mp4"
    demo.make_video(sound_path, spec)

    damaged_path = tmp_path / "damaged.mkv"
    damaged_mp4 = tmp_path / "damaged.mp4"
    damage = "setts=pts='if(between(mod(N,60),30,34),PTS-3*DURATION,PTS)'"
    run(ffmpeg_base() + ["-i", str(sound_path), "-map", "0:v", "-map", "0:a:0", "-c", "copy", "-bsf:v", damage, str(damaged_path)])
    run(ffmpeg_base() + ["-i", str(sound_path), "-map", "0:v", "-map", "0:a:0", "-c", "copy", "-bsf:v", damage, str(damaged_mp4)])

    # Check preview_needed: sound MP4 not needed; MKV container needed; damaged MP4 needed for timing
    need_sound, _ = media.preview_needed(sound_path)
    need_damaged, why_damaged = media.preview_needed(damaged_path)
    need_damaged_mp4, why_damaged_mp4 = media.preview_needed(damaged_mp4)
    assert need_sound is False
    assert need_damaged is True and why_damaged
    assert need_damaged_mp4 is True and "damaged" in why_damaged_mp4.lower()

    # Create a minimal job for each clip so we also exercise the HTTP preview API
    for label, vpath in (("sound", sound_path), ("damaged", damaged_path)):
        info, ws = pipeline.open_video(vpath, tmp_path / f"ws_{label}")
        src_frames = ws.frames()
        if label == "damaged":
            assert src_frames.damaged
        edl = {
            "version": "1.0",
            "policy": POLICY.ref(),
            "source": {"path": str(vpath), "fingerprint": info.fingerprint, "duration": info.duration, "fps": info.video.fps, "width": info.video.width, "height": info.video.height},
            "decisions": [],
            "notes": [],
            "coverage": {},
        }
        write_json(ws.dir / "edl.json", edl)
        jid = detail.job_id(ws.dir)

        with LiveServer([tmp_path / f"ws_{label}"]) as srv:
            st, _, raw = srv.request("GET", f"/api/jobs/{jid}/preview")
            assert st == 200
            ps = json.loads(raw)["source"]
            assert ps["state"] == "none" and ps["needed"] is (label == "damaged")

            st, _, _ = srv.request("POST", f"/api/jobs/{jid}/preview", body={"which": "source"})
            assert st == 202

            deadline = time.monotonic() + 20.0
            state = "working"
            while time.monotonic() < deadline:
                state = json.loads(srv.request("GET", f"/api/jobs/{jid}/preview")[2])["source"]["state"]
                if state in ("ready", "failed"):
                    break
                time.sleep(0.1)
            assert state == "ready"

            # Preview is served via /media/...?preview=1
            st, hdr, _ = srv.request("HEAD", f"/media/{jid}/source?preview=1")
            assert st == 200 and int(hdr["content-length"]) > 0

        prev_path = ws.dir / "preview" / "source.mp4"
        prev_info = probe(prev_path)
        prev_frames = read_frame_table(prev_info)
        assert prev_info.video.codec == "h264" and prev_info.video.pix_fmt == "yuv420p" and prev_info.video.height == 360
        assert prev_info.audio and prev_info.audio[0].codec == "aac" and prev_info.audio[0].channels == 2
        assert not prev_frames.damaged
        assert len(prev_frames) == len(src_frames) == 96
        assert float(np.abs(prev_frames.times - src_frames.times).max()) <= 0.002
        assert barcodes(prev_path) == list(range(96))


def test_waveform_background_and_stored_name(studio):
    srv, job_dir, jid = studio
    st, _, raw = srv.request("GET", f"/api/jobs/{jid}/waveform?which=source&track=0&render=r001")
    assert st in (200, 202)
    deadline = time.monotonic() + 10.0
    while st == 202 and time.monotonic() < deadline:
        time.sleep(0.05)
        st, _, raw = srv.request("GET", f"/api/jobs/{jid}/waveform?which=source&track=0&render=r001")
    assert st == 200
    wf = json.loads(raw)
    assert wf["rate"] == 20
    assert 2000 <= len(wf["peaks"]) <= 2500  # 120 s * 20 Hz
    assert min(wf["peaks"]) >= 0 and max(wf["peaks"]) <= 255
    stored = list((job_dir / "waveform").glob("*.json"))
    assert len(stored) == 1
    name = stored[0].name
    assert "source" in name and "r001" in name and "0" in name


def test_discovery_two_renders_missing_videos_and_large_edl_speed(tmp_path, isolated_home):
    root = tmp_path / "jobs"

    # Job 1: two renders (r001, r002)
    _, j1_dir, j1_id = _copy_demo_job(root / "j1")
    r1 = read_json(j1_dir / "renders" / "r001.json")
    r2 = {**r1, "id": "r002", "edl": "renders/r002.edl.json", "created": "2026-12-27T10:00:00+00:00"}
    write_json(j1_dir / "renders" / "r002.json", r2)
    shutil.copy(j1_dir / "renders" / "r001.edl.json", j1_dir / "renders" / "r002.edl.json")

    # Job 2: videos missing, still listed with source_exists=False, output_exists=False
    j2_dir = root / "j2" / ".purecut" / "missing-1234567890"
    j2_edl = read_json(j1_dir / "edl.json")
    j2_edl["source"]["path"] = str(tmp_path / "does_not_exist.mp4")
    write_json(j2_dir / "edl.json", j2_edl)
    j2_id = detail.job_id(j2_dir)

    # Job 3: 130 edits and >1.7 MB edl.json -> GET /api/jobs/JOB must answer in < 0.5 s
    j3_dir = root / "j3" / ".purecut" / "large-abcdef1234"
    base_edl = read_json(j1_dir / "edl.json")
    template = next(d for d in base_edl["decisions"] if any(a.get("regions") for a in d["actions"]))
    keys = [{"t": round(k * 0.04, 3), "box": [0.2, 0.2, 0.3, 0.3]} for k in range(260)]
    big_decisions = []
    for i in range(1, 131):
        d = json.loads(json.dumps(template))
        d["id"] = f"d{i:04d}"
        d["start"], d["end"] = float(i * 10), float(i * 10 + 4)
        d["actions"][0]["regions"][0]["keyframes"] = keys
        big_decisions.append(d)
    base_edl["decisions"] = big_decisions
    write_json(j3_dir / "edl.json", base_edl)
    assert (j3_dir / "edl.json").stat().st_size > 1_700_000
    j3_id = detail.job_id(j3_dir)

    with LiveServer([root]) as srv:
        st, _, raw = srv.request("GET", "/api/jobs")
        assert st == 200
        listing = json.loads(raw)
        by_id = {j["id"]: j for j in listing["jobs"]}
        assert {j1_id, j2_id, j3_id} <= set(by_id)
        assert by_id[j1_id]["renders"] == 2 and by_id[j1_id]["source_exists"] and by_id[j1_id]["output_exists"]
        assert by_id[j2_id]["source_exists"] is False and by_id[j2_id]["output_exists"] is False

        # Switching renders + regions + unknown IDs -> 404
        assert json.loads(srv.request("GET", f"/api/jobs/{j1_id}?render=r001")[2])["render"] == "r001"
        assert json.loads(srv.request("GET", f"/api/jobs/{j1_id}?render=r002")[2])["render"] == "r002"
        st_reg, _, raw_reg = srv.request("GET", f"/api/jobs/{j1_id}/regions/d0003?render=r001")
        assert st_reg == 200 and len(json.loads(raw_reg)["regions"]) >= 1
        assert srv.request("GET", f"/api/jobs/{j1_id}?render=r999")[0] == 404
        assert srv.request("GET", f"/api/jobs/{j1_id}/regions/d9999")[0] == 404
        assert srv.request("GET", "/api/jobs/unknownjob00")[0] == 404

        # Large EDL timing (< 0.5 s)
        t0 = time.process_time()
        st, _, raw = srv.request("GET", f"/api/jobs/{j3_id}")
        dt_cold = time.process_time() - t0
        assert st == 200 and len(json.loads(raw)["edits"]) == 130
        assert dt_cold < 0.5

        t1 = time.process_time()
        st, _, _ = srv.request("GET", f"/api/jobs/{j3_id}")
        dt_warm = time.process_time() - t1
        assert st == 200 and dt_warm < 0.05


def test_port_fallback(tmp_path, isolated_home):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        taken = blocker.getsockname()[1]
        srv = server.make_server([tmp_path], port=taken)
        try:
            assert srv.port > taken
        finally:
            srv.close_all()


def _edit(k, start, end, *actions, status="approved"):
    return {"id": f"d{k:04d}", "start": start, "end": end, "status": status, "actions": list(actions)}


CUT, FULL, MUTE = {"type": "remove_segment"}, {"type": "blur_full"}, {"type": "mute_audio", "mode": "mute"}
AREA = {"type": "blur_region", "regions": [{"keyframes": [{"t": 0, "box": [0, 0, 1, 1]}]}]}


def test_changes_say_what_the_new_copy_does_differently():
    before = {"decisions": [_edit(1, 10, 20, AREA), _edit(2, 24, 31, FULL, MUTE), _edit(3, 50, 54, AREA), _edit(4, 70, 75, FULL), _edit(5, 80, 84, AREA)]}
    now = {"decisions": [_edit(1, 10, 32, CUT), _edit(2, 50.2, 54.1, AREA), _edit(3, 70, 75, FULL, status="rejected"), _edit(4, 80, 84, FULL), _edit(5, 90, 91, {**MUTE, "ranges": [[90.1, 90.7]]})]}
    rows = [{"kind": "source", "out": [0, 10], "src": [0, 10]}, {"kind": "source", "out": [10, 78], "src": [32, 100]}]
    found = compare.changes(before, now, rows)
    assert [(c["src"], c["before"], c["now"], c["stricter"]) for c in found] == [
        ([10, 32], "Area blurred", "Removed", True),  # one change, although the earlier copy did three things here
        ([70, 75], "Picture hidden", "Shown", False),
        ([80, 84], "Area blurred", "Picture hidden", True),
        ([90.1, 90.7], "Sound kept", "Sound muted", True),
    ]
    assert found[0]["mix"] == [{"what": "Area blurred", "seconds": 10}, {"what": "Picture hidden", "seconds": 7}, {"what": "Shown", "seconds": 5}]
    assert found[0]["out"] == [] and found[1]["out"] == [[48, 53]] and found[0]["edits"] == ["d0001"]


def test_two_files_of_one_film_are_aligned_by_their_scene_changes():
    film = [k * 3.7 + (k % 5) * 0.31 for k in range(200)]
    assert compare.offset(film, [t + 4.32 for t in film if t > 20]) == (4.32, 1.0)
    assert compare.offset(film, [t * 25 / 23.976 for t in film]) is None  # another speed cannot be shown side by side
    assert compare.offset(film, [k * 2.9 + (k % 7) * 0.4 for k in range(230)]) is None  # another film


def test_an_earlier_copy_from_another_file_is_offered_and_put_on_our_clock(tmp_path, isolated_home):
    _, ours, our_id = _copy_demo_job(tmp_path / "a")
    _, theirs, their_id = _copy_demo_job(tmp_path / "b")
    film = [k * 3.7 + (k % 5) * 0.31 for k in range(60)]
    write_json(ours / "shots.json", film)
    write_json(theirs / "shots.json", [t + 2.0 for t in film])
    for path in (theirs / "edl.json", theirs / "renders" / "r001.edl.json"):
        edl = read_json(path)
        edl["source"]["fingerprint"] = "another file"
        write_json(path, edl)
    with LiveServer([tmp_path]) as srv:
        copies = json.loads(srv.request("GET", f"/api/jobs/{our_id}/copies")[2])["copies"]
        assert [(c["job"], c["render"], c["offset"]) for c in copies] == [(their_id, "r001", 2.0)]
        assert not any("folder" in c for c in copies)  # the page never sees a path
        st, _, raw = srv.request("GET", f"/api/jobs/{our_id}/compare?with={their_id}&version=r001")
        body = json.loads(raw)
        own = json.loads(srv.request("GET", f"/api/jobs/{our_id}")[2])["map"]
        assert st == 200 and body["map"][0]["src"][0] == own[0]["src"][0] - 2.0 and body["map"][0]["out"] == own[0]["out"]
        theirs_ = json.loads(srv.request("GET", f"/api/jobs/{their_id}")[2])["removed"]
        assert [r["out_at"] for r in body["removed"]] == [r["out_at"] for r in theirs_] and theirs_
        assert body["changes"]  # the same edits, two seconds apart
        assert srv.request("GET", f"/api/jobs/{our_id}/compare?with={their_id}&version=r009")[0] == 404
        assert srv.request("GET", f"/api/jobs/{our_id}/compare?with=nothing&version=r001")[0] == 404
