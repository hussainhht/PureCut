"""Detection logic with stand-in models that look for the synthetic disc. This tests the plumbing,
timing and localisation, not how well any AI model recognises real content."""

import numpy as np

from purecut import demo
from purecut.analyzers.scan import scan
from purecut.analyzers.vision import Suite
from purecut.analyzers.visual import RULES, confidence, explicit_scenes, link, ranges, visual_signals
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


def test_zero_shot_labels_never_act_alone_unless_validated():
    policy = load_policy()
    for label, pid in (("gore", "R5"), ("intimacy", "R2")):
        assert confidence(rule(label), [1.0] * 20) < policy.rule(pid)["thresholds"]["apply"]
    apply = policy.rule("R2")["thresholds"]["apply"]
    assert confidence(rule("kissing"), [0.7, 0.75, 0.68, 0.7]) >= apply > confidence(rule("kissing"), [0.61, 0.47, 0.37])


def test_ranges_ignore_flat_frames_and_stop_at_cuts():
    samples = [{"t": t / 2, "nsfw": 0.9, "flat": t < 4} for t in range(20)]
    got = ranges(samples, rule("nudity"), [[0, 5], [5, 10]], 0.5)
    assert [(a, b) for a, b, _ in got] == [(1.5, 5), (5, 10)]


def test_link_bridges_a_blink_and_separates_people():
    rows = [{"t": k / 6, "boxes": [[0.1, 0.1, 0.2, 0.5]] * (k != 3) + [[0.7, 0.1, 0.2, 0.5]]} for k in range(8)]
    tracks = link(rows)
    assert sorted(len(t) for t in tracks) == [7, 8]


def test_explicit_scene_needs_confirmation_before_a_cut():
    samples = [{"t": t / 2, "sex": 0.8, "intimacy": 0.1} for t in range(40)]
    nudity = [{"label": "nudity", "score": 0.95, "start": 2, "end": 15}]
    (s,) = explicit_scenes(nudity, samples, Suite(clip=object()))
    assert s["score"] < load_policy().rule("R1")["thresholds"]["apply"]


def test_pictures_are_scored_side_by_side_in_order(monkeypatch):
    import threading

    from purecut.analyzers import onnx

    class Session:
        def __init__(self, single, providers):
            self.single, self.providers, self.threads = single, providers, set()

        def get_providers(self):
            return self.providers

        def run(self, _, x):
            self.threads.add(threading.get_ident())
            return [x["input"] * 2]

    def with_providers(*providers):
        made = {s: Session(s, list(providers)) for s in (False, True)}
        monkeypatch.setattr(onnx, "session", lambda model, file="model.onnx", single=False: made[single])
        return made

    inputs = [{"input": k} for k in range(20)]
    made = with_providers("CPUExecutionProvider")
    assert onnx.each("m", inputs) == [2 * k for k in range(20)]
    assert not made[False].threads and threading.get_ident() not in made[True].threads
    assert onnx.each("m", inputs[:1]) == [0] and made[False].threads == {threading.get_ident()}
    made = with_providers("DmlExecutionProvider", "CPUExecutionProvider")  # not made for calls from several threads
    assert onnx.each("m", inputs) == [2 * k for k in range(20)]
    assert not made[True].threads and made[False].threads == {threading.get_ident()}


def test_credits_are_not_nudity_unless_a_person_is():
    from purecut.analyzers.visual import raw_score

    assert raw_score({"nsfw": 0.58, "writing": 0.72}, "nudity") == 0.0
    assert raw_score({"nsfw": 0.58, "writing": 0.35}, "nudity") == 0.58  # a caption over a scene
    assert raw_score({"nsfw": 0.93, "writing": 0.95}, "nudity") == 0.93
    assert raw_score({"nsfw": 0.58, "nsfw_person": 0.7, "writing": 0.95}, "nudity") == 0.7
