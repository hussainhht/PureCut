"""Region tracking and masks: the blur must contain the target in every frame."""

import numpy as np

from purecut import demo
from purecut.adapters.ffmpeg.frames import stream
from purecut.core.media import probe
from purecut.core.planner import pad_region
from purecut.core.resolve import BlurOp
from purecut.editors.masks import MaskPainter, box_at, mask_size
from purecut.editors.tracking import _run, iou, simplify, track_region


def seeds(spec, times):
    return {"keyframes": [{"t": t, "box": list(demo.target_box(spec, t))} for t in times], "shape": "ellipse"}


def contains(outer, inner, slack=0.0):
    return (outer[0] <= inner[0] + slack and outer[1] <= inner[1] + slack
            and outer[0] + outer[2] >= inner[0] + inner[2] - slack and outer[1] + outer[3] >= inner[1] + inner[3] - slack)  # fmt: skip


def test_tracker_follows_from_one_seed(media):
    path, spec = media
    r = track_region(probe(path), seeds(spec, [2.0]), 1.0, 3.9, [(0, 4), (4, 8), (8, 12)])
    assert r["tracked"] and not r.get("lost")
    pr = pad_region(r, 0.22)
    for n in range(24, 93):
        t = n / 24
        got, want = box_at(pr, t), demo.target_box(spec, t)
        assert contains(got, want, 0.002), (t, got, want)
        assert got[2] * got[3] < 6 * want[2] * want[3]  # localised, not half the screen


def test_target_in_unseen_shot_is_fully_covered(media):
    path, spec = media
    r = track_region(probe(path), seeds(spec, [2.0]), 1.0, 7.0, [(0, 4), (4, 8), (8, 12)])
    assert r["lost"] == [{"start": 4.0, "end": 7.0}]
    assert tuple(box_at(r, 5.0)) == (0, 0, 1, 1)


def test_lost_target_covers_the_whole_frame(tmp_path):
    spec = demo.DemoSpec(seconds=4, shots=(), target=(0.0, 1.5))  # the disc vanishes while "still sensitive"
    path = demo.make_video(tmp_path / "v.mp4", spec)
    r = track_region(probe(path), seeds(spec, [0.5]), 0.0, 3.5, [(0, 4)])
    assert r.get("lost") and r["lost"][0]["start"] > 1.2
    for t in (r["lost"][0]["start"], 2.0, 3.4):
        assert contains(box_at(r, t), (0, 0, 1, 1)), t
    assert box_at(r, 1.0)[2] < 0.5
    # The same loss outside the finding itself is only a margin: no full-frame flash there.
    r = track_region(probe(path), {**seeds(spec, [0.5]), "start": 0.3, "end": 1.4}, 0.0, 1.7, [(0, 4)])
    assert not r.get("lost") and box_at(r, 1.65)[2] < 0.5


def test_short_loss_between_two_sightings_is_bridged():
    rng = np.random.default_rng(1)
    back = np.full((180, 320), 90, np.uint8)
    look = rng.integers(0, 255, (40, 40), dtype=np.uint8)
    frames = []
    for n in range(40):
        f = back.copy()
        if not 15 <= n < 21:  # hidden for a quarter of a second
            f[60:100, 40 + 3 * n : 80 + 3 * n] = look
        frames.append(f)
    boxes, lost = _run(frames, (40 / 320, 60 / 180, 40 / 320, 40 / 180), 24)
    assert not any(lost)
    for n in range(15, 21):
        assert contains(boxes[n], ((40 + 3 * n) / 320, 60 / 180, 40 / 320, 40 / 180)) and boxes[n][2] < 0.5


def test_mask_contains_box_and_stays_local():
    region = {"keyframes": [{"t": 0, "box": [0.4, 0.4, 0.2, 0.3]}, {"t": 1, "box": [0.6, 0.3, 0.1, 0.2]}], "shape": "ellipse"}
    op = BlurOp(0, 1, (region,), "blur", 1.0, 0.12, "d1")
    size = mask_size(1920, 1080)
    p = MaskPainter([op], size, 24)
    w, h = size
    for t in (0.0, 0.5, 0.98):
        m = p.paint(t)
        x, y, bw, bh = box_at(region, t)
        inside = m[int(np.ceil(y * h)) : int((y + bh) * h), int(np.ceil(x * w)) : int((x + bw) * w)]
        assert inside.min() == 255, t
        assert (m > 0).mean() < 0.3
    assert p.paint(1.5).max() == 0
    assert MaskPainter([BlurOp(0, 1, (), "blur", 1, 0.1, "d")], size, 24).paint(0.5).min() == 255


def test_simplify_and_iou():
    keys = [(i / 24, (0.1 + i * 0.01, 0.2, 0.1, 0.1)) for i in range(30)]
    assert len(simplify(keys)) == 2
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1 and iou((0, 0, 0.1, 0.1), (0.5, 0.5, 0.1, 0.1)) == 0


def test_frame_stream_times(media):
    path, _ = media
    info = probe(path)
    got = [demo.read_barcode(f) for f in stream(info, size=(640, 360), start=2.0, duration=1.0, fps=4, gray=True)]
    assert len(got) == 4 and all(abs(n - (48 + 6 * k)) <= 3 for k, n in enumerate(got))


def test_a_cut_time_rounded_up_does_not_lose_the_target_in_the_next_shot(clip):
    """Seen in a real film: the track read the first picture of the next shot as well, and the last ones before the cut were hidden whole."""
    path, spec = clip
    seed = {"keyframes": [{"t": t, "box": list(demo.target_box(spec, t))} for t in (3.2, 3.6)], "shape": "ellipse"}
    region = track_region(probe(path), {**seed, "start": 3.0, "end": 4.0001}, 3.0, 4.0001, [(0.0, 4.0001), (4.0001, 8.0)])
    assert "lost" not in region and max(k["box"][2] * k["box"][3] for k in region["keyframes"]) < 0.2
