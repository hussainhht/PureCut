"""Files joined from streaming segments: several pictures carry the same time, others are skipped."""

import numpy as np
import pytest
from conftest import barcodes
from test_render import CUT, make_edl

from purecut import demo, pipeline
from purecut.adapters.ffmpeg.frames import stream
from purecut.core.media import _repaired, probe, read_frame_table
from purecut.core.policy import load_policy
from purecut.core.proc import ffmpeg_base, run
from purecut.verify import verify

POLICY = load_policy()
STEP = 1 / 24


@pytest.fixture(scope="module")
def broken(tmp_path_factory):
    """The same clip twice, with the labels of five pictures in every sixty three steps too low."""
    folder = tmp_path_factory.mktemp("broken")
    demo.make_video(folder / "clip.mp4", demo.DemoSpec())
    for ext in ("mp4", "mkv"):
        damage = "setts=pts='if(between(mod(N,60),30,34),PTS-3*DURATION,PTS)'"
        run(ffmpeg_base() + ["-i", str(folder / "clip.mp4"), "-map", "0:v", "-map", "0:a:0", "-c", "copy", "-bsf:v", damage, str(folder / f"broken.{ext}")])
    return folder


def test_a_sound_file_is_left_alone(broken):
    table = read_frame_table(probe(broken / "clip.mp4"))
    assert not table.damaged and table.begin(30).skip == 0 and table.begin(0).seek == []


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_times_are_repaired_and_every_frame_is_found(broken, tmp_path, ext):
    info, ws = pipeline.open_video(broken / f"broken.{ext}", tmp_path)
    table = ws.frames()
    assert table.damaged and np.diff(table.labels).min() == 0
    assert np.diff(table.times) == pytest.approx(STEP, abs=0.0011)
    assert len({table.anchor(i) for i in range(len(table))}) > 3  # keyframes are used, not only the beginning
    size = (info.video.width, info.video.height)
    for f in (0, 31, 47, 48, 95, 160, 200, 287):
        got = [demo.read_barcode(p) for p in stream(info, size=size, start=table.time(f), duration=0.2, fps=24, gray=True)]
        assert got[:4] == [min(f + k, 287) for k in range(len(got[:4]))], f


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_edits_are_exact_and_pass_the_check(broken, tmp_path, ext):
    info, ws = pipeline.open_video(broken / f"broken.{ext}", tmp_path / "w")
    edl = make_edl(info, (1.0, 2.0, CUT), (3.3, 4.7, [{"type": "blur_full"}]), (7.1, 8.2, [{"type": "blur_full"}]))
    result, plan = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / f"out.{ext}")
    first, second = plan.timeline.items
    got = barcodes(result.output)
    assert len(got) == first.f1 + 288 - second.f0 and second.f0 - first.f1 in (24, 25)  # half a frame may touch one more
    hidden = {f for a, b in ((3.3, 4.7), (7.1, 8.2)) for f in range(*ws.frames().span(a, b))}
    for shown, f in zip(got, [*range(first.f1), *range(second.f0, second.f1)]):
        assert shown == f or f in hidden
    out = read_frame_table(probe(result.output))
    assert not out.damaged and np.diff(out.times) == pytest.approx(STEP, abs=0.0021)
    report = verify(info, ws, POLICY, edl, result.output)
    checks = {c["check"]: c for c in report["checks"]}
    for name in ("original_unchanged", "playable", "cuts", "blurs", "untouched_parts"):
        assert checks[name]["status"] == "pass", checks[name]


def test_really_missing_pictures_leave_a_gap(broken, tmp_path):
    """Doubled labels and three lost pictures in one file: what follows the gap must not come early."""
    path = tmp_path / "gap.mkv"
    damage = "setts=pts='if(between(mod(N,60),30,34),PTS-3*DURATION,PTS)+3*DURATION*gte(N,192)':dts='DTS+3*DURATION*gte(N,192)'"
    run(ffmpeg_base() + ["-i", str(broken / "clip.mp4"), "-map", "0:v", "-map", "0:a:0", "-c", "copy", "-bsf:v", damage, str(path)])
    info, ws = pipeline.open_video(path)
    steps = np.round(np.diff(ws.frames().times) / STEP).astype(int)
    assert ws.frames().damaged and list(steps[steps > 1]) == [4] and int(steps.argmax()) == 191
    edl = make_edl(info, (6.5, 9.5, [{"type": "blur_full"}]))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mkv")
    out = read_frame_table(probe(result.output))
    late = out.times - ws.frames().times
    assert np.abs(late - late[0]).max() < 0.0021
    checks = {c["check"]: c for c in verify(info, ws, POLICY, edl, result.output)["checks"]}
    assert checks["playable"]["status"] == checks["blurs"]["status"] == checks["untouched_parts"]["status"] == "pass", checks


def test_the_first_picture_never_lies_before_zero(broken, tmp_path):
    """Most labels are one picture too low, the first ones are not: a blur from 0:00 must still hide picture 0."""
    path = tmp_path / "low.mkv"
    damage = "setts=pts='if(gte(N,5)*lt(mod(N,60),45),PTS-DURATION,PTS)'"
    run(ffmpeg_base() + ["-i", str(broken / "clip.mp4"), "-map", "0:v", "-map", "0:a:0", "-c", "copy", "-bsf:v", damage, str(path)])
    info, ws = pipeline.open_video(path)
    table = ws.frames()
    assert table.damaged and table.times[0] >= 0 and table.span(0.0, 1.0)[0] == 0
    edl = make_edl(info, (0.0, 1.0, [{"type": "blur_full"}]))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mkv")
    got = barcodes(result.output)
    assert len(got) == 288 and got[30:] == list(range(30, 288))
    size = (info.video.width, info.video.height)
    before, after = (next(iter(stream(m, size=size, start=0.0, duration=0.2, fps=24, gray=True))) for m in (info, probe(result.output)))
    assert np.abs(np.diff(after.astype(float))).mean() < 0.5 * np.abs(np.diff(before.astype(float))).mean()  # picture 0 is blurred too
    checks = {c["check"]: c for c in verify(info, ws, POLICY, edl, result.output)["checks"]}
    assert checks["playable"]["status"] == checks["blurs"]["status"] == checks["untouched_parts"]["status"] == "pass", checks


def test_repair():
    grid = np.arange(12) * STEP
    twice = grid.copy()
    twice[5] = twice[4]
    assert _repaired(twice, STEP) == pytest.approx(grid)
    assert _repaired(grid + (np.arange(12) > 6) * 2 * STEP, STEP) == pytest.approx(grid + (np.arange(12) > 6) * 2 * STEP)  # really missing pictures
    uneven = np.array([0.0, 0.03, 0.03, 0.08, 0.1])
    assert _repaired(uneven, STEP) == pytest.approx([0.0, 0.03, 0.055, 0.08, 0.1])
