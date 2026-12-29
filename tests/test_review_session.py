"""Negative controls for timing, independent review and grouped decoding."""

from types import SimpleNamespace

import numpy as np
import pytest

from purecut.analyzers.explicit import ASK, Shot, sequences
from purecut.core.resolve import AudioOp
from purecut.core.timeline import CardItem, SourceItem, Timeline
from purecut.verify import SR, _Verifier


def test_later_shot_can_raise_review_floor_but_never_authorize_cut():
    for a, b in [(0.1, 0.5), (0.5, 0.1), (0.1, 0.1)]:
        signals = sequences([Shot(0, 0.3, a, 0.9), Shot(0.3, 0.6, b, 0.9)], [(0, 1)])
        assert len(signals) == 1
        assert signals[0]["score"] == (ASK if max(a, b) == 0.5 else 0.125)


def sound_check(start, end, *, card=False, center=False):
    items = [SourceItem(0, 1, 0, 10), SourceItem(2, 3, 20, 30)]
    if card:
        items.insert(1, CardItem(1, "summary", "c", audio=(1, 2)))
    x = object.__new__(_Verifier)
    x.plan = SimpleNamespace(timeline=Timeline(items, 3), removed=[(1, 2)], audio_tracks=[0],
                             audio=[AudioOp(start, end, "mute", "silence", "center" if center else "all", None, "d")])
    x.out = SimpleNamespace(audio=[0])
    x.blocks = []
    x.out_frames = SimpleNamespace(time=lambda i: 0)
    source = np.random.default_rng(18).normal(size=3 * SR) * 1000
    x.pcm = {("source", 0): source, ("output", 0): source if card else np.r_[source[:SR], source[2 * SR:]]}
    return x.sounds()


@pytest.mark.parametrize("start,end,card", [(0.6, 2.4, False), (1.2, 1.8, True), (0.1, 0.16, False)])
def test_original_sound_cannot_pass_in_short_split_or_replayed_mute(start, end, card):
    assert sound_check(start, end, card=card)["status"] == "fail"


def test_center_only_cannot_pass_unchecked():
    assert sound_check(0.2, 0.6, center=True)["status"] == "uncertain"



def test_grouped_decode_and_independent_review(tmp_path):
    from purecut import demo, pipeline
    from purecut.analyzers.vision import Suite
    from purecut.verify import _frame, _frames
    from test_render import CUT, POLICY, go, make_edl

    spec = demo.DemoSpec(width=320, height=180, seconds=5, shots=(), target=(2, 4))
    path = demo.make_video(tmp_path / "test.mp4", spec)
    cut = (1, 2, CUT)
    result, _ = go(path, cut)
    info, ws = pipeline.open_video(path)
    out, ow = pipeline.open_video(result.output)
    frames = ws.frames()
    indices = [0, 8, 9, 23, len(frames) - 1]
    got = _frames(info, frames, indices, (320, 180))
    for f in indices:
        assert np.array_equal(got[f], _frame(info, frames, f, (320, 180)))

    class Levels:
        id = "scripted"

        def scores(self, pictures):
            assert all(p.ndim == 3 and p.shape[-1] == 3 for p in pictures)
            return [{"medium": 0.3, "high": 0.5} for p in pictures]

    edl = make_edl(info, cut)
    plan = pipeline.resolve(info, ws, POLICY, edl)
    v = _Verifier(info, ws, POLICY, edl, plan, out, ow, lambda *args: None)
    assert v.audit(Suite(), 4)["status"] == "not_run"
    audit = v.audit(Suite(levels=Levels()), 4)
    assert len(audit["observations"]) == 4 and audit["status"] == "uncertain"
    assert not v.new
    incomplete = SimpleNamespace(id="partial", scores=lambda pictures: [{}])
    assert v.audit(Suite(levels=incomplete), 2)["status"] == "uncertain"
    first, *_, last = audit["observations"]
    assert first["source"] == pytest.approx(first["output"], abs=0.01)
    assert last["source"] == pytest.approx(last["output"] + 1, abs=0.01)


def test_repair_stops_on_plateau_regression_or_three_corrections():
    from purecut.cli import _repair_reason

    def check(n, failed=False):
        report = {"checks": [{"check": "blurs", "status": "fail" if failed else "uncertain", "problems": ["x"] * n}],
                  "new_findings": [{}] * n}
        return _repair_reason(report, history)

    history = []
    assert [check(n) for n in (5, 4, 3, 2)] == [None, None, None, "repair_limit"]
    history = []
    assert check(2) is None and check(2) == "no_improvement"
    history = []
    assert check(2) is None and check(1, True) == "technical_failure"
    history = []
    assert check(0) == "no_new_findings"


def test_verify_uses_latest_matching_snapshot_unless_overridden(tmp_path):
    from purecut.cli import _verification_edl
    from purecut.core.policy import load_policy
    from purecut.core.workspace import write_json

    ws = SimpleNamespace(dir=tmp_path, path=lambda name: tmp_path / name)

    edl = {"version": "1.0", "policy_version": "1.2.0", "policy": load_policy().ref(), "coverage": {},
           "source": {"path": "test", "duration": 5, "fingerprint": "abc"}, "decisions": []}
    write_json(ws.path("edl.json"), {**edl, "notes": [{"id": "draft"}]})
    for k, name in enumerate(("a", "a", "b"), 1):
        write_json(tmp_path / "renders" / f"r{k:03}.json", {"output": str(tmp_path / name), "id": f"r{k:03}"})
        write_json(tmp_path / "renders" / f"r{k:03}.edl.json", {**edl, "notes": [{"id": k}]})
    assert _verification_edl(SimpleNamespace(), ws, tmp_path / "a")["notes"] == [{"id": 2}]
    assert _verification_edl(SimpleNamespace(edl=ws.path("edl.json")), ws, tmp_path / "a")["notes"] == [{"id": "draft"}]
