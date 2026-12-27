"""Ways a finding could slip through the engine unnoticed. Each test is a defect that existed once.

The first set was found in an independent review of the renderer, the planner and the edit list.
"""

import shutil
from fractions import Fraction

import numpy as np
import pytest
from conftest import barcodes, decode, pcm, tone
from test_render import BEEP, CUT, MUTE, POLICY, go, make_edl

from purecut import demo
from purecut.adapters.ffmpeg import render as mod
from purecut.adapters.ffmpeg.render import Options, render
from purecut.core import edl as edlmod
from purecut.core.errors import InvalidEDL, InvalidMedia, PureCutError, UsageError
from purecut.core.lexicon import get_lexicon
from purecut.core.media import probe, read_frame_table
from purecut.core.planner import Context, build_edl
from purecut.core.proc import ffmpeg_base, run
from purecut.core.resolve import build_plan
from purecut.core.workspace import Workspace
from purecut.editors import subtitles as subs
from purecut.editors.masks import MaskPainter
from purecut.editors.tracking import track_region

SOLID = [{"type": "blur_full", "style": "solid"}]


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    path = tmp_path_factory.mktemp("small") / "clip.mp4"
    demo.make_video(path, demo.DemoSpec(width=320, height=180, seconds=4, shots=()))
    return path


@pytest.fixture
def video(small, tmp_path):
    return shutil.copy(small, tmp_path / "movie.mp4")


def ff(*args):
    run(ffmpeg_base() + [str(a) for a in args])


def sig(label="profanity", a=1.5, b=1.9, score=0.99, **kw):
    return {"label": label, "start": a, "end": b, "score": score, **kw}


def plan_for(info, *signals, ctx=None, tracker=None, **doc):
    edl = build_edl(info, POLICY, [{"version": "1.0", "signals": list(signals), **doc}], ctx, tracker)
    edlmod.require_valid(edl, info, POLICY)
    return edl, build_plan(edl, info, Workspace(info).frames(), POLICY)


def dark(path):
    """Indices of the pictures a solid mask covered."""
    return [n for n, f in enumerate(decode(path, gray=True)) if f[60:].mean() < 20]


# --- files ---


def test_temporary_names_never_touch_other_files(video):
    trap = video.with_name(".out.part.mp4")
    shutil.copy(video, trap)
    before = trap.read_bytes()
    go(trap, (1, 2, CUT), out=video.with_name("out.mp4"))
    assert trap.read_bytes() == before


def test_hard_links_and_subtitle_targets_are_protected(video):
    link = video.with_name("link.mp4")
    link.hardlink_to(video)
    with pytest.raises(UsageError, match="overwrite"):
        go(video, (1, 2, MUTE), out=link)
    demo.make_subtitles(video.with_name("movie.en.srt"), [(1, 2, "Hi")])
    demo.make_subtitles(video.with_name("movie.2.en.srt"), [(1, 2, "Hi")])
    with pytest.raises(UsageError, match="overwrite"):
        go(video, (1, 2, MUTE), out=video.with_name("movie.2.mkv"))  # its subtitles would be movie.2.en.srt


def test_nothing_is_published_when_a_part_fails(video):
    video.with_suffix(".srt").write_text("this is not a subtitle")
    out = video.with_name("out.mp4")
    with pytest.raises(PureCutError, match="subtitle"):
        go(video, (1, 2, CUT), out=out)
    assert not out.exists() and not list(video.parent.glob(".purecut-*"))


def test_damaged_cache_is_rebuilt(video):
    res, _ = go(video, (1, 2, SOLID))
    chunk = max((Workspace(probe(video)).dir / "chunks").glob("*.mp4"), key=lambda p: p.stat().st_size)
    chunk.write_bytes(chunk.read_bytes()[:64])
    res, _ = go(video, (1, 2, SOLID))
    assert len(barcodes(res.output)) == 96


def test_changed_style_is_not_served_from_the_cache(video):
    for style, hidden in (("blur", 0), ("solid", 24)):
        res, _ = go(video, (1, 2, [{"type": "blur_full"}]), blur_style=style)
        assert len(dark(res.output)) == hidden


def test_simultaneous_jobs_do_not_share_subtitles(small, tmp_path):
    srt = demo.make_subtitles(tmp_path / "s.srt", [(1, 2, "Widget")])
    path = tmp_path / "movie.mkv"
    ff("-i", small, "-i", srt, "-map", "0", "-map", "1", "-c", "copy", path)
    info = probe(path)
    ws = Workspace(info)
    edl = make_edl(info)
    edl["outputs"]["profanity_terms"] = ["Widget"]

    def other_job(stage, fraction, note):
        if stage == "mux" and fraction == 0:
            go(path, out=tmp_path / "second.mkv")

    res = render(info, ws.frames(), build_plan(edl, info, ws.frames(), POLICY), POLICY, ws, tmp_path / "first.mkv", progress=other_job)
    out = probe(res.output)
    assert [e.plaintext for e in subs.extract(out, out.subtitles[0], tmp_path).subs] == ["***"]


def test_one_changed_picture_changes_the_identity(tmp_path):
    raw = ["-c:v", "rawvideo", "-pix_fmt", "yuv420p", "-c:a", "copy", "-fflags", "+bitexact"]
    a, b, src = tmp_path / "a.mkv", tmp_path / "b.mkv", tmp_path / "s.mkv"
    demo.make_video(src, demo.DemoSpec(width=320, height=180, seconds=3, shots=()))
    ff("-i", src, *raw, a)
    ff("-i", src, "-vf", "drawbox=x=60:y=60:w=100:h=80:color=white:t=fill:enable='eq(n,14)'", *raw, b)
    a, b = probe(a), probe(b)
    assert a.size == b.size and a.fingerprint != b.fingerprint
    assert any("different file" in e for e in edlmod.check(make_edl(a), b, POLICY)[0])


# --- which pictures are edited ---


@pytest.mark.parametrize("start,end,gone", [(1.0, 1.5, range(24, 36)), (1.01, 1.05, (24, 25)), (1.02, 1.03, (24,))])
def test_every_picture_that_touches_the_range_is_edited(video, start, end, gone):
    res, _ = go(video, (start, end, CUT))
    assert barcodes(res.output) == [n for n in range(96) if n not in gone]
    res, _ = go(video, (start, end, SOLID))
    assert dark(res.output) == list(gone)


def test_a_long_held_picture_is_masked_when_the_range_begins_later(small, tmp_path):
    path = tmp_path / "vfr.mp4"
    ff("-i", small, "-vf", "select='not(between(n,25,35))'", "-fps_mode", "vfr", "-c:v", "libx264", "-bf", "0", "-c:a", "copy", path)
    times = read_frame_table(probe(path)).times
    assert times[24] == pytest.approx(1.0, abs=0.001) and times[25] == pytest.approx(1.5, abs=0.001)
    res, _ = go(path, (1.15, 1.30, SOLID))
    assert dark(res.output) == [24]
    res, _ = go(path, (1.5, 1.6, SOLID))
    assert dark(res.output) == [25, 26, 27]


def test_open_gops_are_not_split_by_copying(tmp_path):
    for open_gop in (0, 1):
        path = tmp_path / f"open{open_gop}.mp4"
        spec = demo.DemoSpec(width=320, height=180, seconds=12, shots=())
        demo.make_video(path, spec, codec=["-c:v", "libx264", "-x264-params", f"keyint=48:min-keyint=48:scenecut=0:bframes=3:open-gop={open_gop}"])
        res, _ = go(path, (6, 12, CUT), out=tmp_path / f"out{open_gop}.mp4", smart_copy=True)
        assert barcodes(res.output) == list(range(144))
        assert open_gop or res.chunks["copy_frames"] == 144  # with open GOPs only the parts that stand alone are copied


def test_rotated_video_is_never_half_copied(small, tmp_path):
    path = tmp_path / "phone.mp4"
    ff("-display_rotation", "90", "-i", small, "-an", "-c", "copy", path)
    res, _ = go(path, (1.5, 2, CUT), smart_copy=True)
    assert res.video_mode == "encoded" and probe(res.output).video.rotation == 0 and any("cannot be copied" in n for n in res.notes)


def test_missing_time_stamps_are_refused_or_read_from_the_decoder(small, tmp_path):
    path = tmp_path / "old.avi"
    ff("-i", small, "-c:v", "mpeg4", "-q:v", "3", "-bf", "0", "-c:a", "pcm_s16le", path)
    res, _ = go(path, (1.0, 2.0, CUT), out=tmp_path / "out.mkv")
    assert barcodes(res.output) == list(range(24)) + list(range(48, 96))
    bad = tmp_path / "negative.mkv"
    ff("-i", small, "-c", "copy", "-avoid_negative_ts", "disabled", "-output_ts_offset", "-0.25", bad)
    table = None
    try:
        table = read_frame_table(probe(bad))
    except InvalidMedia as e:
        assert "time stamp" in str(e)
    if table is not None:  # a newer FFmpeg may repair them itself
        assert np.isfinite(table.times).all()


def test_late_picture_after_a_leading_cut(small, tmp_path):
    path = tmp_path / "late.mp4"
    ff("-itsoffset", "0.5", "-i", small, "-i", small, "-map", "0:v", "-map", "1:a", "-c", "copy", path)
    res, plan = go(path, (0, 1.5, CUT))
    out = read_frame_table(probe(res.output))
    assert out.time(0) < 0.03 and abs(out.end - plan.timeline.duration) < 0.03 and barcodes(res.output)[0] == 24


# --- which sound is edited ---


def test_strong_profanity_cannot_be_dropped_by_leaving_out_a_field(video):
    info = probe(video)
    edl, _ = plan_for(info, sig())  # no certainty given
    d = edl["decisions"][0]
    with pytest.raises(UsageError, match="mandatory"):
        edlmod.reject(edl, d["id"], "me", "because")
    for change in ({"locked": False, "status": "rejected"}, {"actions": SOLID, "locked": False}):
        bad = {**edl, "decisions": [{**d, **change}]}
        assert edlmod.check(bad, info, POLICY)[0]
    for ranges in ([], [[1.5, 1.6]]):
        bad = {**edl, "decisions": [{**d, "actions": [{**d["actions"][0], "ranges": ranges}]}]}
        assert edlmod.check(bad, info, POLICY)[0]


def test_dialogue_replayed_under_a_card_is_still_censored(video):
    info = probe(video)
    card = {"start": 1.2, "end": 2.1, "text": "damn test", "keep_dialogue": {"start": 1.2, "end": 2.1}}
    _, plan = plan_for(info, sig(), sig("explicit_sex", 1.2, 2.1), story_cards=[card])
    item = plan.timeline.items[1]
    assert item.text == "*** test" and plan.audio
    res = render(info, Workspace(info).frames(), plan, POLICY, Workspace(info), video.with_name("o.mp4"), Options(preset="veryfast"))
    x = pcm(res.output)
    assert tone(pcm(video), 550, 1.55, 1.85) > 0.2 and max(tone(x, 550, a / 10, a / 10 + 0.3) for a in range(5, 60)) < 0.02


def test_sound_after_the_last_picture_is_kept_and_censored(small, tmp_path):
    path = tmp_path / "long.mkv"
    ff("-i", small, "-vf", "trim=end_frame=48", "-c:v", "libx264", "-c:a", "flac", path)
    info = probe(path)
    _, plan = plan_for(info, sig(a=2.5, b=2.9))
    res = render(info, Workspace(info).frames(), plan, POLICY, Workspace(info), tmp_path / "o.mkv", Options(preset="veryfast"))
    x = pcm(res.output)
    assert tone(x, 600, 2.55, 2.85) < 0.003 and tone(x, 650, 3.55, 3.85) > 0.2 and abs(len(x) / 48000 - 4) < 0.05


def test_mutes_are_complete_from_first_to_last_sample(small, tmp_path):
    path = tmp_path / "m.mkv"
    ff("-i", small, "-c:v", "copy", "-c:a", "pcm_s16le", path)
    res, plan = go(path, (1.5, 1.9, [{"type": "mute_audio", "mode": "mute", "fill": "silence"}]), (2.6, 2.62, MUTE))
    x = pcm(res.output)
    assert np.abs(x[72000:91200]).max() < 1e-4 and np.abs(x[71400:71900]).max() > 0.01
    assert [(o.start, o.end) for o in plan.audio] == [(1.5, 1.9), (2.6, 2.62)]  # a very short one is not dropped


def test_centre_mute_does_not_cancel_a_full_beep():
    from purecut.core.resolve import AudioOp, _resolve_audio

    ops = [AudioOp(0, 1, "mute", "silence", "center", None, "d1"), AudioOp(0.2, 0.8, "beep", "silence", "all", None, "d2")]
    got = [(o.mode, o.channels, o.start, o.end) for o in _resolve_audio(ops, [0], [])]
    assert got == [("mute", "center", 0, 0.2), ("beep", "all", 0.2, 0.8), ("mute", "center", 0.8, 1)]


def test_small_gaps_in_a_track_do_not_shift_the_mute(small, tmp_path):
    path = tmp_path / "gap.mkv"
    ff("-i", small, "-af", "asetnsamples=n=480,aselect='not(between(n,100,103))'", "-c:v", "copy", "-c:a", "pcm_s16le", path)
    res, _ = go(path, (1.54, 1.94, [{"type": "mute_audio", "mode": "mute", "fill": "silence"}]))
    x = pcm(res.output)
    assert tone(x, 550, 1.505, 1.53) > 0.2 and tone(x, 550, 1.56, 1.9) < 0.003


def test_speech_on_one_track_does_not_protect_another(small, tmp_path):
    path = tmp_path / "two.mkv"
    ff("-i", small, "-map", "0:v", "-map", "0:a", "-map", "0:a", "-c", "copy", path)
    ctx = Context(cues=[{"start": 0, "end": 4, "track": 0, "text": "hello"}])
    _, plan = plan_for(probe(path), sig("kissing", 1, 2, modality="manual"), sig("intimate_audio", 1.2, 1.8, modality="audio", audio_track=1), ctx=ctx)
    assert [(o.tracks, o.start < 1.2, o.end > 1.8) for o in plan.audio] == [((1,), True, True)]


# --- regions ---


def test_lost_target_is_hidden_until_it_is_found_again(tmp_path):
    path = tmp_path / "jump.mp4"
    draw = ("drawbox=x=32:y=72:w=32:h=36:c=white:t=fill:enable='lt(t,0.5)',drawbox=x=42:y=80:w=9:h=13:c=black:t=fill:enable='lt(t,0.5)',"
            "drawbox=x=256:y=72:w=32:h=36:c=white:t=fill:enable='gte(t,0.5)'")  # fmt: skip
    ff("-f", "lavfi", "-i", "color=black:size=320x180:rate=24:duration=3", "-vf", draw, "-c:v", "libx264", path)
    info = probe(path)
    region = {"keyframes": [{"t": 0, "box": [0.1, 0.4, 0.1, 0.2]}]}
    edl, plan = plan_for(info, sig("nudity", 0, 3, regions=[region]), tracker=lambda r, a, b: track_region(info, r, a, b, []))
    assert edl["decisions"][0]["requires_review"]
    painter = MaskPainter(plan.blurs, (160, 90), 24)
    for n in range(12, 72):
        assert painter.paint(n / 24).min() == 255, n


@pytest.mark.parametrize("label,masked,review", [("nudity", True, False), ("background_sensitive", False, True)])
def test_unlocated_time_is_hidden_or_flagged(video, label, masked, review):
    region = {"keyframes": [{"t": 0, "box": [0.1, 0.4, 0.1, 0.2]}], "tracked": True, "start": 0, "end": 0.5}
    edl, plan = plan_for(probe(video), sig(label, 0, 2, regions=[region]), sig(label, 1, 2))
    assert (MaskPainter(plan.blurs, (160, 90), 24).paint(1.5).min() == 255) == masked and edl["decisions"][0]["requires_review"] == review


def test_region_outside_the_picture_counts_as_unlocated(video):
    region = {"keyframes": [{"t": 0, "box": [1.2, 0.4, 0.1, 0.2]}], "tracked": True}
    _, plan = plan_for(probe(video), sig("nudity", 0, 2.5, regions=[region]))
    assert MaskPainter(plan.blurs, (160, 90), 24).paint(1.0).min() == 255
    edl = make_edl(probe(video), (0, 1, [{"type": "blur_region", "regions": [region]}]))
    assert any("never inside" in e for e in edlmod.check(edl)[0])


# --- review and subtitles ---


def test_weak_or_half_reviewed_findings_stay_visible(video):
    info = probe(video)
    edl, _ = plan_for(info, sig(score=0.29))
    assert not edl["decisions"] and edl["notes"][0]["label"] == "profanity"
    edl, _ = plan_for(info, sig("nudity", 0, 2.5, modality="visual"), reviewed=[{"start": 0, "end": 2.4}])
    assert edl["decisions"][0]["status"] == "approved"


def test_a_reviewed_cue_is_hidden_even_without_a_known_word(video):
    demo.make_subtitles(video.with_suffix(".en.srt"), [(1, 2, "Widget"), (2, 3, "Fine")])
    info = probe(video)
    _, plan = plan_for(info, sig(modality="subtitle", subtitle={"cue": "1", "source": "file:movie.en.srt"}))
    res = render(info, Workspace(info).frames(), plan, POLICY, Workspace(info), video.with_name("o.mp4"))
    assert [e.plaintext for e in subs.load_file(res.sidecars[0]).subs] == ["***", "Fine"]


def test_an_ambiguous_word_that_was_cleared_stays(video):
    lexicon = get_lexicon()
    text = next(t for t in ("What a pussy cat", "The cock crowed", "He is a dick", "That sucks", "Look at that ass") if any(h.certainty == "unsure" for h in lexicon.scan(t)))
    demo.make_subtitles(video.with_suffix(".en.srt"), [(1, 2, text)])
    info = probe(video)
    s = sig(a=1, b=2, score=0.5, modality="subtitle", subtitle={"cue": "1", "source": "file:movie.en.srt"}, evidence={"certainty": "unsure"})
    edl, _ = plan_for(info, s)
    assert edl["decisions"][0]["status"] == "provisional"
    edlmod.reject(edl, "d0001", "me", "It is about a bird")
    plan = build_plan(edl, info, Workspace(info).frames(), POLICY)
    out, _ = subs.edit(subs.load_file(info.sidecars[0]), plan.timeline, lexicon, rules=plan.cues)
    assert out[0].plaintext == text


@pytest.mark.parametrize("raw,want", [(r"{\p1}m 0 0 l 8 0 8 8{\p0} damn", r"{\p1}m 0 0 l 8 0 8 8{\p0} ***"), (r"Hello\hdamn", r"Hello\h***"),
                                      (r"{\p1}m 0 0 l 8 0 8 8", r"{\p1}m 0 0 l 8 0 8 8")])  # fmt: skip
def test_text_next_to_drawings_and_hard_spaces(raw, want):
    assert subs.mask_text(raw, get_lexicon())[0] == want


def test_edit_list_older_than_the_analysis_is_refused(video):
    from purecut.core.workspace import write_json
    from purecut.pipeline import resolve

    info = probe(video)
    ws = Workspace(info)
    write_json(ws.path("signals", "language.json"), {"version": "1.0", "signals": [{**sig(modality="speech", audio_track=0), "id": "x"}]})
    with pytest.raises(InvalidEDL, match="no active decision"):
        resolve(info, ws, POLICY, make_edl(info, (0.2, 0.3, MUTE)))
    edl, _ = plan_for(info, sig())
    assert resolve(info, ws, POLICY, edl).audio


def test_rates_are_exact_fractions(small):
    assert Fraction(probe(small).video.fps) == 24 and BEEP[0]["mode"] == "beep" and mod.RENDER_VERSION >= 5
