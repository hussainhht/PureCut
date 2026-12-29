"""Negative controls independent of the local vision and speech models."""

from types import SimpleNamespace

import numpy as np
import pytest

from purecut.cli import _verification_edl
from purecut.core.errors import UsageError
from purecut.core.media import fingerprint, probe
from purecut.core.proc import ffmpeg_base, run
from purecut.core.repair import checkpoint, improves
from purecut.core.resolve import AudioOp, BlurOp
from purecut.core.timeline import SourceItem, Timeline
from purecut.core.workspace import Workspace, write_json
from purecut.editors.masks import MaskPainter
from purecut.verify import _Verifier


def test_turn_between_mask_endpoints():
    region = {"shape": "rect", "keyframes": [
        {"t": t, "box": [x, 0.3, 0.1, 0.1]} for t, x in [(0, 0.1), (0.12, 0.7), (0.22, 0.1)]
    ]}
    op = BlurOp(0, 1, (region,), "blur", 1, 0.03, "test")
    mask = MaskPainter([op], (100, 100), 25).paint(0, 0.3)
    assert np.all(mask[30:40, 70:80] == 255)
    assert not mask[80:, :].any()


def test_reused_name_does_not_bind_unrelated_output(tmp_path):
    target = tmp_path / "out.mp4"
    target.write_bytes(b"first")
    row = {"id": "r001", "output": str(target), "output_fingerprint": fingerprint(target)}
    write_json(tmp_path / "renders/r001.json", row)
    write_json(tmp_path / "renders/r001.edl.json", {})
    target.write_bytes(b"other")
    with pytest.raises(UsageError, match="Output changed"):
        _verification_edl(SimpleNamespace(), SimpleNamespace(dir=tmp_path), target)


@pytest.mark.parametrize("commit", [True, False])
def test_retry_restores_media_and_decisions(tmp_path, commit):
    ws = Workspace(SimpleNamespace(path="test.mp4", fingerprint="abc"), tmp_path)
    video, side = tmp_path / "out.mp4", tmp_path / "out.srt"
    paths = [video, side, ws.path("edl.json"), ws.path("verify.json"), ws.path("report.md")]
    for p in paths:
        p.write_bytes(b"first")
    best = {"output": str(video), "output_fingerprint": fingerprint(video)}
    write_json(ws.path("render.json"), {**best, "sidecars": [str(side)]})
    with checkpoint(ws, best) as keep:
        candidate = tmp_path / "trial.mp4"
        candidate.write_bytes(b"trial")
        candidate.replace(video)
        for p in paths[1:]:
            p.write_bytes(b"trial")
        if commit:
            keep()
    assert all(p.read_bytes() == (b"trial" if commit else b"first") for p in paths)
    assert not list(tmp_path.glob(".purecut-repair-*"))


def test_fewer_findings_cannot_trade_away_another_check():
    best = {"checks": [{"check": "blurs", "status": "pass"}], "new_findings": [{}]}
    assert improves(best, {"checks": best["checks"]})
    for status in ("fail", "uncertain", "not_run", "not_applicable"):
        assert not improves(best, {"checks": [{"check": "blurs", "status": status}]})
    assert not improves(best, {"checks": []})


@pytest.mark.parametrize("leak", [True, False])
def test_center_isolated_from_persistent_stereo_bed(tmp_path, leak):
    def sound(name, active):
        path = tmp_path / name
        center = "0.2*sin(2*PI*321*t)" if active else "0"
        run(ffmpeg_base() + ["-f", "lavfi", "-i", f"aevalsrc=sin(2*PI*700*t)|sin(2*PI*700*t)|{center}|0|0|0:c=5.1:d=1",
                             "-c:a", "pcm_s16le", str(path)])
        return probe(path)

    x = object.__new__(_Verifier)
    x.info, x.out = sound("a.wav", True), sound("b.wav", leak)
    x.ws, x.out_ws = Workspace(x.info, tmp_path), Workspace(x.out, tmp_path)
    x.pcm, x.blocks = {}, []
    x.out_frames = SimpleNamespace(time=lambda i: 0)
    x.plan = SimpleNamespace(timeline=Timeline([SourceItem(0, 1, 0, 10)], 1), audio_tracks=[0],
                             audio=[AudioOp(0.1, 0.8, "mute", "silence", "center", None, "d")])
    assert x.sounds()["status"] == ("fail" if leak else "pass")
    assert x._similar(0, 0, 0.1, 0.8, 0.1) > 0.35



def test_background_audit_can_find_small_marker(monkeypatch):
    from purecut import verify
    from purecut.analyzers.vision import Suite

    x = object.__new__(_Verifier)
    x.blocks, x.new = [], []
    x.out = SimpleNamespace()
    x.progress = lambda *args: None
    x.out_frames = SimpleNamespace(time=lambda i: i, end=10, index_shown_at=int)
    x.plan = SimpleNamespace(timeline=SimpleNamespace(to_source=float))
    image = np.zeros((100, 100, 3), np.uint8)
    image[:10, :10] = 255
    monkeypatch.setattr(verify, "fit", lambda *args: (100, 100))
    monkeypatch.setattr(verify, "_frames", lambda a, b, indices, *args, **kw: {i: image for i in indices})
    model = SimpleNamespace(id="area", scores=lambda pics: [
        {"medium": 0.0, "high": float(np.mean(p > 0) > 0.02)} for p in pics])
    suite = Suite(levels=model)
    assert x.audit(suite, 1)["status"] == "pass"
    report = x.audit(suite, 1, tiles=True)
    assert report["status"] == "uncertain" and len(report["problems"]) == 1
    assert report["observations"][0]["box"] == [0, 0, 0.6, 0.6]
    assert len(report["observations"]) == 4 and not x.new



def test_boundary_error_excludes_splits_merges_and_nonoverlap():
    from purecut.evaluate import evaluate

    def events(*spans):
        return [{"label": "nudity", "start": a, "end": b} for a, b in spans]

    truth = {"duration": 15, "labels": events((1, 2), (3, 5), (6, 7), (8, 9), (10, 11))}
    found = events((1.1, 2.2), (3, 4), (4.5, 5), (6, 9), (11, 12))
    row = evaluate(found, truth)["overall"]
    assert row["boundary_pairs"] == 1
    assert row["start_mae_seconds"] == pytest.approx(0.1)
    assert row["end_mae_seconds"] == pytest.approx(0.2)
    assert evaluate([], truth)["overall"]["start_mae_seconds"] is None
