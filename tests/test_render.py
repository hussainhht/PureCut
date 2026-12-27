"""Editing-engine tests: synthetic media, hand-written decisions, no AI models involved."""

import hashlib
import json

import cv2
import numpy as np
import pytest
from conftest import NTSC, barcodes, decode, pcm, tone

from purecut import demo
from purecut.adapters.ffmpeg.render import Options, render
from purecut.core import edl as edlmod
from purecut.core.errors import InvalidEDL, InvalidMedia, UsageError
from purecut.core.media import probe
from purecut.core.policy import load_policy
from purecut.core.proc import ffmpeg_base, run
from purecut.core.resolve import build_plan
from purecut.core.workspace import Workspace
from purecut.verify import SHAPE, SHAPE_LEFT, _detail_left

POLICY = load_policy()


def make_edl(info, *decisions):
    edl = edlmod.new_edl(info, POLICY)
    for n, (s, e, actions, *extra) in enumerate(decisions, 1):
        edl["decisions"].append(
            {"id": f"d{n}", "start": s, "end": e, "category": "test", "actions": actions, "confidence": 0.9,
             "requires_review": False, "status": "approved", "reason": "test", **(extra[0] if extra else {})}
        )  # fmt: skip
    return edl


def go(path, *decisions, out=None, **opt):
    info = probe(path)
    ws = Workspace(info)
    frames = ws.frames()
    edl = make_edl(info, *decisions)
    edlmod.require_valid(edl, info, POLICY)
    plan = build_plan(edl, info, frames, POLICY)
    res = render(info, frames, plan, POLICY, ws, out or path.with_name("out" + path.suffix), Options(preset="veryfast", crf=16, **opt))
    return res, plan


CUT = [{"type": "remove_segment"}]
MUTE = [{"type": "mute_audio", "mode": "mute"}]
BEEP = [{"type": "mute_audio", "mode": "beep"}]


def region(spec, a, b, step=1 / 24, pad=0.0):
    keys = []
    t = a
    while t < b:
        box = demo.target_box(spec, t)
        if box:
            x, y, w, h = box
            keys.append({"t": round(t, 4), "box": [x - w * pad, y - h * pad, w * (1 + 2 * pad), h * (1 + 2 * pad)]})
        t += step
    return {"keyframes": keys, "shape": "ellipse"}


def test_skipping_a_long_opening_does_not_buffer_the_cut(clip):
    from purecut.editors.audio import Editor, SourceAudio

    info = probe(clip[0])
    track = info.audio[0]
    src = SourceAudio(info, track)
    try:
        start = 9 * src.sr
        block = Editor(src, track, [], {}, 0.012).block(start, start + src.sr)
        assert len(src.buf) < 5 * src.sr
        assert len(src.get(start - 2 * src.sr, start)) == 2 * src.sr
        reference = SourceAudio(info, track)
        try:
            assert np.array_equal(block, reference.get(0, start + src.sr)[start:])
        finally:
            reference.close()
    finally:
        src.close()


def test_cut_is_frame_accurate_and_keeps_sync(clip):
    path, spec = clip
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    res, plan = go(path, (3.0, 5.5, CUT))
    assert barcodes(res.output) == list(range(0, 72)) + list(range(132, 288))
    x = pcm(res.output)
    assert abs(len(x) / 48000 - 9.5) < 0.03
    # Word 6 (6.5-6.9 s, 800 Hz) moves to 4.0-4.4 s; words 3 and 4 are gone.
    assert tone(x, 800, 4.05, 4.35) > 0.2
    assert tone(x, 800, 3.55, 3.95) < 0.01
    assert max(tone(x, 650, a / 10, a / 10 + 0.3) for a in range(0, 90)) < 0.02
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert plan.removed == [(3.0, 5.5)]


def test_audio_edit_copies_video_bit_for_bit(clip):
    path, _ = clip
    res, _ = go(path, (4.45, 4.95, MUTE), (6.45, 6.95, BEEP))
    assert res.video_mode == "copied" and res.audio_mode == {0: "edited"}
    from purecut.core.proc import run, tool

    md5 = lambda p: run([tool("ffmpeg"), "-v", "error", "-i", p, "-map", "0:v", "-c", "copy", "-f", "md5", "-"]).stdout  # noqa: E731
    assert md5(path) == md5(res.output)
    x = pcm(res.output)
    assert tone(x, 700, 4.5, 4.9) < 0.003  # word 4 silenced
    assert tone(x, 750, 5.5, 5.9) > 0.2  # word 5 untouched
    assert tone(x, 800, 6.5, 6.9) < 0.003  # word 6 replaced ...
    assert tone(x, 1000, 6.5, 6.9) > 0.02  # ... by a 1 kHz beep
    # Room tone: the muted gap is as loud as the hum around it, not digital silence.
    rms = lambda a, b: float(np.sqrt(np.mean(x[int(a * 48000) : int(b * 48000)] ** 2)))  # noqa: E731
    assert 0.4 < rms(4.5, 4.9) / rms(5.0, 5.4) < 2.0


def test_moving_blur_covers_the_target_and_nothing_else(clip):
    path, spec = clip
    res, _ = go(path, (1.0, 7.0, [{"type": "blur_region", "regions": [region(spec, 1.0, 7.0)], "feather": 0.1}]))
    assert res.video_mode == "encoded"
    src, out = decode(path), decode(res.output)
    assert len(src) == len(out) == spec.frames
    pink = lambda f: (f[..., 0] > 200) & (f[..., 1] < 90) & (f[..., 2] > 200)  # noqa: E731
    for n in range(0, spec.frames, 3):
        assert demo.read_barcode(out[n]) == n
        box = demo.target_box(spec, n / 24)
        far = np.ones(src[n].shape[:2], bool)
        if box:
            assert pink(src[n]).sum() > 500
            assert pink(out[n]).sum() == 0, f"target visible in frame {n}"
            x, y, w, h = (int(v) for v in (box[0] * 640, box[1] * 360, box[2] * 640, box[3] * 360))
            far[max(0, y - h) : y + 2 * h, max(0, x - w) : x + 2 * w] = False
        diff = np.abs(src[n].astype(int) - out[n].astype(int))[far]
        assert diff.mean() < 2.5, f"frame {n} changed outside the region"


def test_full_blur_and_exact_restore(clip):
    path, _ = clip
    res, _ = go(path, (2.0, 3.0, [{"type": "blur_full"}, *MUTE]))
    src, out = decode(path, gray=True), decode(res.output, gray=True)
    sharp = lambda f: float(np.abs(np.diff(f[40:].astype(int), axis=1)).mean())  # noqa: E731
    for n in (46, 74, 100):
        assert sharp(out[n]) > 0.8 * sharp(src[n])
    for n in (48, 60, 71):
        assert sharp(out[n]) < 0.35 * sharp(src[n])


def scenery(path, seconds=2):
    """Generated clouds in red: shapes of every size, each as strong as it is in photographs. The opposite of a flat test card."""
    rng = np.random.default_rng(7)
    far = np.hypot(np.fft.fftfreq(360)[:, None] * 360, np.fft.fftfreq(640)[None, :] * 640)
    clouds = np.fft.ifft2(np.exp(2j * np.pi * rng.random((360, 640))) / np.maximum(far, 1.0)).real
    grey = np.clip(110 + 45 * clouds / clouds.std(), 0, 255)
    cv2.imwrite(str(path.with_suffix(".png")), np.stack([0.4 * grey, 0.4 * grey, grey], axis=2).astype(np.uint8))
    run(ffmpeg_base() + ["-loop", "1", "-framerate", "24", "-i", path.with_suffix(".png"), "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", path])
    return path


@pytest.mark.parametrize("box", [None, [0.05, 0.1, 0.8, 0.85], [0.35, 0.2, 0.3, 0.5]])
def test_a_blur_leaves_no_shapes_however_large_the_hidden_area_is(tmp_path, box):
    """The size of the patches follows what is hidden: with a fixed one a small wound was unreadable, but a scene that fills the picture was not."""
    path = scenery(tmp_path / "scenery.mp4")
    action = {"type": "blur_region", "regions": [{"keyframes": [{"t": 0, "box": box}], "shape": "rect"}]} if box else {"type": "blur_full"}
    res, plan = go(path, (0, 2, [action]))
    before, after = decode(path, gray=True)[20], decode(res.output, gray=True)[20]
    area = box or (0, 0, 1, 1)
    assert _detail_left(before, after, area) < 0.1 and _detail_left(before, after, area, SHAPE) < 0.6 * SHAPE_LEFT
    # What earlier versions did, a cell of 1/32 of the picture, fails the check that now watches over it.
    small = cv2.GaussianBlur(cv2.resize(before, (32, 18), interpolation=cv2.INTER_AREA), (0, 0), 1.1)
    if not box or box[2] > 0.5:
        assert _detail_left(before, cv2.resize(small, (640, 360)), area, SHAPE) > SHAPE_LEFT


def test_the_colour_of_blood_goes_with_the_shape_and_other_blurs_keep_theirs(tmp_path):
    path = scenery(tmp_path / "scenery.mp4")
    colourful = lambda f: float((f.max(axis=2).astype(int) - f.min(axis=2)).mean())  # noqa: E731
    plain, _ = go(path, (0, 2, [{"type": "blur_full"}]), out=tmp_path / "plain.mp4")
    faded, _ = go(path, (0, 2, [{"type": "blur_full", "colour": 0.35}]), out=tmp_path / "faded.mp4")
    had, kept, left = (colourful(decode(p)[20]) for p in (path, plain.output, faded.output))
    assert kept > 0.6 * had and left < 0.55 * kept


def test_ntsc_mkv_with_everything_at_once(tmp_path):
    spec = demo.DemoSpec(fps=NTSC, seconds=10.0)
    srt = demo.make_subtitles(tmp_path / "s.srt", [(1.0, 2.0, "One <i>damn</i> line"), (4.0, 5.0, "Gone"), (7.0, 8.0, "After the cut")])
    path = demo.make_video(tmp_path / "movie.mkv", spec, subtitles=[srt])
    card = {"text": "A short summary.", "seconds": 2.0, "language": "en"}
    res, plan = go(
        path,
        (3.5, 6.0, [{"type": "remove_segment", "card": card}]),
        (1.0, 3.2, [{"type": "blur_region", "regions": [region(spec, 1.0, 3.2)]}]),
        (7.45, 7.95, MUTE),
    )
    got = barcodes(res.output)
    f0, f1 = plan.timeline.items[0].f1, plan.timeline.items[2].f0
    n_card = round(plan.timeline.items[1].duration * NTSC)
    assert got[:f0] == list(range(f0))
    assert got[f0 + n_card :] == list(range(f1, spec.frames))
    x = pcm(res.output)
    shift = plan.timeline.to_output(8.5) - 8.5
    assert tone(x, 900, 8.55 + shift, 8.85 + shift) > 0.2
    assert tone(x, 850, 7.55 + shift, 7.85 + shift) < 0.003
    from purecut.editors.subtitles import extract

    out = probe(res.output)
    subs = extract(out, out.subtitles[0], tmp_path).subs
    texts = [e.plaintext for e in subs]
    assert texts == ["One *** line", "After the cut"]
    from purecut.core.media import read_frame_table

    first = read_frame_table(out).time(0)  # muxers may shift all streams together; only the relative time matters
    assert abs(subs[1].start / 1000 - first - (7.0 + shift)) < 0.01
    assert out.audio[0].channels == 2


def test_variable_frame_rate(tmp_path):
    a = demo.make_video(tmp_path / "a.mkv", demo.DemoSpec(seconds=4, shots=()))
    b = demo.make_video(tmp_path / "b.mkv", demo.DemoSpec(seconds=4, shots=(), fps=NTSC * 5 / 4))
    path = demo.concat_vfr(a, b, tmp_path / "vfr.mkv")
    info = probe(path)
    from purecut.core.media import read_frame_table

    table = read_frame_table(info)
    assert not table.cfr
    res, plan = go(path, (1.0, 2.0, CUT), (5.0, 6.0, [{"type": "blur_full"}]))
    out = read_frame_table(probe(res.output))
    f0, f1 = table.span(1.0, 2.0)
    assert len(out) == len(table) - (f1 - f0)
    want = np.array([plan.timeline.to_output(t) for t in table.times if plan.timeline.to_output(t) is not None])
    delta = out.times - want
    assert np.abs(delta - delta[0]).max() < 0.0021 and abs(delta[0]) < 0.03  # millisecond container clock


def test_a_clock_of_one_tick_per_frame_does_not_shift_cuts(clip, tmp_path):
    """Some MP4 files count time in whole frames. A seek point half way between two frames is then rounded either way."""
    from purecut.core.proc import ffmpeg_base, run

    path = tmp_path / "coarse.mp4"
    run(ffmpeg_base() + ["-i", str(clip[0]), "-map", "0:v", "-map", "0:a:0", "-c", "copy", "-video_track_timescale", "24", str(path)])
    info = probe(path)
    from purecut.core.media import read_frame_table
    from purecut.verify import _difference, _frame

    table = read_frame_table(info)
    fine = read_frame_table(probe(clip[0]))
    for f in range(20, 50):
        assert _difference(_frame(info, table, f, (320, 180)), _frame(probe(clip[0]), fine, f, (320, 180))) < 0.5, f
    res, plan = go(path, (1.0, 2.0, CUT), (3.4, 4.05, CUT), (5.3, 6.1, CUT))
    want = [f for item in plan.timeline.items for f in range(item.f0, item.f1)]
    assert barcodes(res.output) == want


def test_resume_reuses_finished_chunks(clip, monkeypatch):
    path, spec = clip
    decisions = ((1.0, 2.0, [{"type": "blur_full"}]), (5.0, 6.0, [{"type": "blur_full"}]))
    from purecut.adapters.ffmpeg import render as mod

    real, calls = mod.VideoRenderer._check, []

    def crash(self, c, p):
        calls.append(c)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return real(self, c, p)

    monkeypatch.setattr(mod.VideoRenderer, "_check", crash)
    with pytest.raises(KeyboardInterrupt):
        go(path, *decisions)
    assert not (path.with_name("out.mp4")).exists() and not list(path.parent.glob(".*part*"))
    monkeypatch.setattr(mod.VideoRenderer, "_check", real)
    calls.clear()
    begin = mod.FrameTable.begin
    monkeypatch.setattr(mod.FrameTable, "begin", lambda self, f0: (calls.append(f0), begin(self, f0))[1])
    res, _ = go(path, *decisions)
    assert len(calls) <= res.chunks["encode"] + res.chunks["blur"] - 3  # finished pieces were not rendered again
    assert len(decode(res.output, gray=True)) == spec.frames


def test_smart_copy_keeps_untouched_video(clip):
    path, spec = clip
    res, _ = go(path, (1.0, 1.5, [{"type": "blur_full"}]), smart_copy=True)
    got = barcodes(res.output)
    assert len(got) == spec.frames and got[:24] == list(range(24)) and got[38:] == list(range(38, spec.frames))
    assert res.chunks["copy"] >= 1
    src, out = decode(path, gray=True), decode(res.output, gray=True)
    assert np.array_equal(src[200], out[200])  # really untouched, not re-encoded


def test_original_and_bad_targets_are_refused(clip, tmp_path):
    path, _ = clip
    with pytest.raises(UsageError, match="overwrite"):
        go(path, (1.0, 2.0, MUTE), out=path)
    with pytest.raises(UsageError, match="Unsupported"):
        go(path, (1.0, 2.0, MUTE), out=tmp_path / "x.avi")
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video" * 100)
    with pytest.raises(InvalidMedia):
        probe(bad)
    with pytest.raises(InvalidMedia):
        probe(tmp_path / "missing.mp4")
    with pytest.raises(InvalidEDL, match="whole video"):
        go(path, (0.0, 12.0, CUT))


def test_demo_media_is_reproducible(tmp_path):
    files = demo.make_demo(tmp_path)
    doc = json.loads(open(files["signals"], encoding="utf-8").read())
    from purecut.core.schema import schema_errors

    assert schema_errors("signals", doc) == []


def test_hdr10_survives_an_edit(tmp_path):
    from purecut.adapters.ffmpeg.hdr import read_static, x265_params
    from purecut.core.proc import ffmpeg_base, run

    path = tmp_path / "hdr.mp4"
    static = "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50):max-cll=1000,400"
    run(ffmpeg_base() + [
        "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=3,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc",
        "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", f"log-level=error:repeat-headers=1:hdr10-opt=1:{static}", "-tag:v", "hvc1", path])  # fmt: skip
    res, _ = go(path, (0.5, 1.0, CUT), (1.5, 2.0, [{"type": "blur_full"}]))
    out = probe(res.output)
    assert out.video.ten_bit and out.video.color["trc"] == "smpte2084" and out.video.color["primaries"] == "bt2020"
    assert x265_params(read_static(out)) == static
