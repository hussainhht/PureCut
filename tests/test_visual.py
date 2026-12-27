"""Detection logic with stand-in models that look for the synthetic disc. This tests the plumbing,
timing and localisation, not how well any AI model recognises real content."""

import threading
import time

import numpy as np
import pytest

from purecut import demo
from purecut.analyzers.scan import scan
from purecut.analyzers.vision import Suite
from purecut.analyzers.evidence import RULES, confidence, raw_score
from purecut.analyzers.visual import link, ranges, suspicious, visual_signals
from purecut.core.media import probe
from purecut.core.planner import Context, build_edl
from purecut.core.policy import load_policy
from purecut.core.workspace import Workspace
from purecut.editors.tracking import track_region


def pink(f):
    return (f[..., 0] > 190) & (f[..., 1] < 110) & (f[..., 2] > 190)


class DiscNsfw:
    id = "disc"

    def scores(self, frames):
        return [{"nsfw": 0.97 if pink(f).sum() > 40 else 0.04} for f in frames]


def find_disc(f):
    ys, xs = np.nonzero(pink(f))
    if len(xs) < 40:
        return []
    h, w = f.shape[:2]
    return [(0.9, (xs.min() / w, ys.min() / h, (np.ptp(xs) + 1) / w, (np.ptp(ys) + 1) / h))]


def analyse(path, suite):
    info = probe(path)
    ws = Workspace(info)
    frames = ws.frames()
    sc = scan(info, frames, ws, suite.frame_models, rate=2)
    return info, sc, visual_signals(info, frames, ws, sc, suite)


def test_timing_and_regions_match_ground_truth(clip):
    path, spec = clip
    info, sc, doc = analyse(path, Suite(nsfw=DiscNsfw(), people=find_disc))
    a, b = min(s["start"] for s in doc["signals"]), max(s["end"] for s in doc["signals"])
    assert abs(a - 1.0) < 0.35 and abs(b - 7.0) < 0.35 and a <= 1.0 and b >= 6.95
    policy = load_policy()
    edl = build_edl(info, policy, [doc], Context(shots=sc["shots"]), lambda r, s, e: track_region(info, r, s, e, sc["shots"]))
    (d,) = edl["decisions"]
    assert d["category"] == "nudity" and d["status"] == "approved" and [x["type"] for x in d["actions"]] == ["blur_region"]
    from purecut.editors.masks import box_at

    for t in np.arange(1.0, 6.99, 0.125):
        want = demo.target_box(spec, t)
        boxes = [box_at(r, t) for r in d["actions"][0]["regions"] if r.get("start", 0) - 0.02 <= t <= r.get("end", 99) + 0.02]
        assert any(b[0] <= want[0] and b[1] <= want[1] and b[0] + b[2] >= want[0] + want[2] and b[1] + b[3] >= want[1] + want[3] for b in boxes), t
        assert max(b[2] * b[3] for b in boxes) < 0.2


def test_without_location_the_whole_frame_is_hidden(clip):
    path, _ = clip
    info, sc, doc = analyse(path, Suite(nsfw=DiscNsfw()))
    assert doc["signals"] and all("regions" not in s for s in doc["signals"])
    d = build_edl(info, load_policy(), [doc])["decisions"][0]
    assert d["actions"][0]["type"] == "blur_full"


def test_clean_film_has_no_findings(tmp_path):
    path = demo.make_video(tmp_path / "clean.mp4", demo.DemoSpec(seconds=6, target=(90, 91)))
    assert analyse(path, Suite(nsfw=DiscNsfw(), people=find_disc))[2]["signals"] == []


def rule(label):
    return next(r for r in RULES if r.label == label)


def test_a_weak_or_single_zero_shot_hit_does_not_act_alone():
    policy = load_policy()
    r2, r5 = (policy.rule(r)["thresholds"]["apply"] for r in ("R2", "R5"))
    assert confidence(rule("intimacy"), [1.0] * 20) < r2
    assert confidence(rule("kissing"), [0.7, 0.75, 0.68, 0.7]) >= r2 > confidence(rule("kissing"), [0.61, 0.47, 0.37])
    assert confidence(rule("gore"), [0.8, 0.8, 0.3]) >= r5 > confidence(rule("gore"), [0.62, 0.6])


def test_suspicious_spots_follow_the_hint_and_catch_flashes_next_to_it():
    samples = [{"t": t / 2, "gore": 0.45 if t == 9 else 0.05} for t in range(24)]
    spots = suspicious(samples, [[0, 5.1], [5.1, 5.4], [5.4, 12]], 0.5)
    assert [(s.start, s.end) for s in spots] == [(4.0, 5.0), (5.1, 5.4)] and spots[1].labels == {"gore"}
    assert suspicious([{**s, "gore": 0.1} for s in samples], [[0, 12]], 0.5) == []


def test_ranges_ignore_flat_frames_and_stop_at_cuts():
    samples = [{"t": t / 2, "nsfw": 0.9, "flat": t < 4} for t in range(20)]
    got = ranges(samples, rule("nudity"), [[0, 5], [5, 10]], 0.5)
    assert [(a, b) for a, b, _ in got] == [(1.5, 5), (5, 10)]


def test_a_wound_survives_a_brief_score_drop_but_stops_at_a_cut():
    from purecut.analyzers.evidence import rule
    from purecut.analyzers.visual import _signals

    rows = [{"t": i / 5, "dt": 0.2, "gore": v} for i, v in enumerate([0.81, 0.71, 0.31, 0.38, 0.39, 0.39])]
    shots = [(0, 1), (1, 2)]
    (span,) = ranges(rows, rule("gore"), shots, 0.5)
    assert span[:2] == (0, 1)
    got = _signals(rule("gore"), *span[:2], rows, shots)
    assert max(s["end"] for s in got) >= 0.9


def test_dismissed_skin_keeps_the_location_for_review_only():
    from purecut.analyzers.visual import Spot, _dismissed

    rows = [{"t": 1.1, "nsfw": 0.8, "bare": [[0.2, 0.4, 0.3, 0.5, 0.8]]}]
    (signal,) = _dismissed([Spot(1, 2, frozenset({"nudity"}))], [rows], [[{"medium": 0, "high": 0}]])
    assert "regions" not in signal and signal["score"] < load_policy().rule("R3")["thresholds"]["review"]
    assert signal["evidence"]["review_regions"] == [{"keyframes": [{"t": 1.1, "box": [0.2, 0.4, 0.3, 0.5]}]}]


def test_link_bridges_a_blink_and_separates_people():
    rows = [{"t": k / 6, "boxes": [[0.1, 0.1, 0.2, 0.5]] * (k != 3) + [[0.7, 0.1, 0.2, 0.5]]} for k in range(8)]
    tracks = link(rows)
    assert sorted(len(t) for t in tracks) == [7, 8]


class Levels:
    def __init__(self, high):
        self.high, self.id = high, f"levels-{high}"

    def scores(self, frames):
        return [{"low": 0.1, "medium": 0.0, "high": self.high} for _ in frames]


def test_the_careful_model_settles_what_the_fast_one_suspects(clip):
    path, _ = clip
    nude = [s for s in analyse(path, Suite(nsfw=DiscNsfw(), people=find_disc, levels=Levels(0.95)))[2]["signals"] if s["score"] > 0.5]
    assert nude and all(s["evidence"]["certain"] and s["regions"] for s in nude)
    chest = analyse(path, Suite(nsfw=DiscNsfw(), people=find_disc, levels=Levels(0.01)))[2]["signals"]
    assert chest and all(s["score"] == 0.3 for s in chest)  # not edited, but it can be looked up
    assert build_edl(probe(path), load_policy(), [{"version": "1.0", "signals": chest}])["decisions"] == []


def test_wounds_are_located_by_looking_at_parts_of_the_picture():
    from purecut.analyzers.visual import _joined

    small, corner, whole = (0.3, 0.3, 0.3, 0.3), (0.5, 0.4, 0.3, 0.3), (0.0, 0.0, 0.65, 0.65)
    (area,) = _joined([(whole, 0.8), (small, 0.9), (corner, 0.85)])
    assert np.allclose(area, (0.3, 0.3, 0.5, 0.4))  # the two small ones together, not the large one
    assert _joined([((x, y, 0.65, 0.65), 0.9) for x in (0, 0.35) for y in (0, 0.35)]) == []  # everywhere: hide everything


class Net:
    """Doubles its input and notes how many calls ran at the same time."""

    def __init__(self, *providers):
        self.providers, self.now, self.most, self.lock = list(providers), 0, 0, threading.Lock()

    def get_providers(self):
        return self.providers

    def run(self, _, x):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        time.sleep(0.01)
        with self.lock:
            self.now -= 1
        return [x["input"] * 2]


def test_pictures_are_scored_side_by_side_in_order(monkeypatch):
    from purecut.analyzers import onnx

    def scored(*providers):
        net = Net(*providers)
        monkeypatch.setattr(onnx, "session", lambda model, file="model.onnx", single=False: net)
        assert onnx.each("m", range(20), lambda k: {"input": k}) == [2 * k for k in range(20)]
        return net.most

    monkeypatch.setenv("PURECUT_THREADS", "4")
    assert 1 < scored("CPUExecutionProvider") <= 4
    assert scored("DmlExecutionProvider", "CPUExecutionProvider") == 1  # not made for calls from several threads
    monkeypatch.setattr(onnx, "shared", True)  # next to the speech model
    assert scored("CPUExecutionProvider") <= 2


def test_the_picture_models_get_the_whole_computer_back_when_listening_is_done(monkeypatch):
    from purecut import pipeline
    from purecut.analyzers import onnx

    monkeypatch.setattr(pipeline.os, "cpu_count", lambda: 16)
    go = threading.Event()
    task = pipeline._Task(lambda: go.wait(5), True)
    assert onnx.shared
    go.set()
    assert task.result() and not onnx.shared


def test_credits_are_not_nudity_unless_a_person_is():
    from purecut.analyzers.evidence import raw_score

    assert raw_score({"nsfw": 0.58, "writing": 0.72}, "nudity") == 0.0
    assert raw_score({"nsfw": 0.58, "writing": 0.35}, "nudity") == 0.58  # a caption over a scene
    assert raw_score({"nsfw": 0.93, "writing": 0.95}, "nudity") == 0.93
    assert raw_score({"nsfw": 0.58, "nsfw_person": 0.7, "writing": 0.95}, "nudity") == 0.7


SEEN = {"c_behead": -7.5, "c_gore": -7.0, "c_carcass": -8.0, "c_blood": -7.0, "c_neutral": -5.0, "c_armed": -7.0, "c_fight": -7.0}


@pytest.mark.parametrize("what,scores,hidden", [
    ("both models see a wound", {"gore": 0.7, "c_gore": -3.2, "c_neutral": -5.5}, True),
    ("the second model is certain on its own terms", {"gore": 0.8, "c_gore": -1.5, "c_neutral": -1.2}, True),
    ("a title sequence that only CLIP takes for gore", {"gore": 0.7, "c_gore": -6.3, "c_neutral": -5.8}, False),
    ("a picture that no description fits, wounds a little better than the others", {"gore": 0.7, "c_gore": -5.6, "c_neutral": -6.6, "c_blood": -7.0}, False),
    ("a coloured screen that only SigLIP takes for gore", {"gore": 0.2, "c_gore": -5.0, "c_neutral": -7.3}, False),
    ("red without a wound", {"gore": 0.1, "c_blood": -3.0}, False),
])  # fmt: skip
def test_gore_needs_two_models_that_agree(what, scores, hidden):
    assert (raw_score({**SEEN, **scores}, "gore") >= next(r.enter for r in RULES if r.label == "gore")) == hidden, what


def test_a_killing_blow_is_located_only_when_there_is_one(monkeypatch):
    from types import SimpleNamespace

    from purecut.analyzers import visual

    asked = []

    class Concepts:
        def scores(self, parts):  # raw values, one row per tile; only the last tile shows the blow
            asked.append(len(parts))
            return [{"c_behead": -1.0 if k == len(parts) - 1 else -7.0} for k in range(len(parts))]

    monkeypatch.setattr(visual, "labelled", lambda rows, suite: rows)
    suite = SimpleNamespace(concepts=Concepts())
    picture = np.zeros((360, 640, 3), np.uint8)
    blow = {**SEEN, "gore": 0.05, "combat": 0.8, "c_behead": -0.4, "c_armed": -1.7}
    assert visual._blow(picture, suite, {**SEEN, "combat": 0.9}) == [] and not asked  # an ordinary fight costs nothing
    ((x, y, w, h, _),) = visual._blow(picture, suite, blow)
    assert x + w > 0.98 and y + h > 0.98 and w * h < 0.3


def test_a_picture_the_second_model_did_not_see_gets_its_opinion_from_the_one_before():
    from purecut.analyzers.visual import _filled

    calm = {**SEEN, "gore": 0.1}
    rows = _filled([{"t": 0.0, **calm}, {"t": 0.2, "gore": 0.8}, {"t": 0.4, "flat": True}, {"t": 0.6, **calm, "c_gore": -1.0}, {"t": 0.8, "gore": 0.8}])
    assert [raw_score(r, "gore") > 0.5 for r in rows] == [False, False, False, False, True]


def _gory(t, tiles):
    return {**SEEN, "t": t, "dt": 0.2, "gore": 0.9, "c_gore": -3.0, "wounds": [[*b, 0.9] for b in tiles]}


class RedLamp:
    """The second model: in the first shot it sees a lamp, in the others a wound."""

    id, version, words, alike_words = "red-lamp", 1, "", ""

    def __init__(self):
        self.asked = 0

    def alike(self, pictures):
        self.asked += len(pictures)
        return [3.0 if f[0, 0, 0] else -2.0 for f in pictures]


def test_what_only_looks_like_a_wound_is_taken_back_but_never_a_wound_or_a_blow(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from purecut.analyzers import visual

    shots = [[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]]
    monkeypatch.setattr(visual, "grab", lambda info, t, width: np.full((90, 160, 3), 255 if t < 2 else 0, np.uint8))
    ws, model = SimpleNamespace(cached=lambda name, params, work: work()), RedLamp()
    blow = {"combat": 0.9, "c_behead": 0.5, "c_armed": -0.5}
    rows = [{**_gory(t, [(0.2, 0.2, 0.3, 0.3)]), **(blow if t > 4 else {})} for t in (0.2, 0.4, 0.6, 0.8, 2.2, 2.4, 4.2, 4.4)]
    (back,) = visual._alike(None, ws, SimpleNamespace(concepts=model), rows, shots)
    assert model.asked == 2 * (3 + 2)  # three pictures of a shot at most, each as a whole and the place alone; the blow is not asked about
    assert (back["start"], back["end"]) == (0.2, 1.0) and back["score"] < load_policy().rule("R5")["thresholds"]["review"]  # still there to look up
    assert [raw_score(r, "gore") >= 0.5 for r in rows] == [False] * 4 + [True] * 4
    assert visual._alike(None, ws, SimpleNamespace(concepts=None), rows, shots) == []


def test_the_shipped_lookalikes_belong_to_their_descriptions():
    from purecut.analyzers import concepts

    assert concepts.lookalikes().shape == (sum(map(len, concepts.LOOKALIKES.values())), 768)


def test_a_shot_full_of_gore_is_hidden_in_one_way():
    from purecut.analyzers.evidence import rule
    from purecut.analyzers.visual import _signals

    here, everywhere = [(0.3, 0.3, 0.3, 0.3)], [(x, y, 0.65, 0.65) for x in (0, 0.35) for y in (0, 0.35)]
    mostly_local = [_gory(k * 0.4, everywhere if k == 2 else here) for k in range(6)]
    signals = _signals(rule("gore"), 0.0, 2.2, mostly_local, [(0.0, 2.2)])
    assert signals and all("regions" in s for s in signals)
    mostly_all = [_gory(k * 0.4, here if k == 2 else everywhere) for k in range(6)]
    (whole,) = _signals(rule("gore"), 0.0, 2.2, mostly_all, [(0.0, 2.2)])
    assert "regions" not in whole and whole["start"] <= 0.1 and whole["end"] >= 2.0


def test_a_pause_in_the_nudity_of_one_shot_is_hidden_too():
    from purecut.analyzers.evidence import rule
    from purecut.analyzers.visual import _signals, ranges

    shots, nudity = [(0.0, 10.0), (10.0, 14.0)], rule("nudity")
    seen = {1.0, 1.2, 1.4, 3.4, 3.6, 9.0, 9.2}  # a pause of 2 seconds, then one of 5.4
    rows = [{"t": round(k * 0.2, 1), "dt": 0.2, "nsfw": 0.9 if round(k * 0.2, 1) in seen else 0.05} for k in range(70)]
    found = ranges(rows, nudity, shots, 0.5)
    assert [(round(a, 1), round(b, 1)) for a, b, _ in found] == [(0.8, 3.8), (8.8, 9.4)]
    a, b, _ = found[0]
    hidden = [(s["start"], s["end"]) for s in _signals(nudity, a, b, rows, shots)]
    assert hidden[0][0] <= 1.0 and hidden[-1][1] >= 3.6 and all(y[0] <= x[1] + 0.01 for x, y in zip(hidden, hidden[1:]))
    # Located on both sides of the pause, at different places: the whole picture is hidden in between.
    for r in rows:
        if r["nsfw"] > 0.5:
            r["bare"] = [[0.1 if r["t"] < 2 else 0.7, 0.2, 0.2, 0.5, 0.9]]
    signals = sorted(_signals(nudity, a, b, rows, shots), key=lambda s: s["start"])
    assert ["regions" in s for s in signals] == [True, False, True]
    assert all(y["start"] <= x["end"] + 0.01 for x, y in zip(signals, signals[1:]))
