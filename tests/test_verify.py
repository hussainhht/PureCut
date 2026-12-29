"""Negative controls for verification. Each damaged file has one deliberate defect."""

import shutil

import pytest
from conftest import barcodes, pcm, tone
from test_language import Scripted, word
from test_render import CUT, MUTE, POLICY, go, make_edl, region
from test_visual import DiscNsfw

from purecut import demo, pipeline
from purecut.adapters.ffmpeg.frames import stream
from purecut.analyzers.vision import Suite
from purecut.core.media import probe
from purecut.core.proc import ffmpeg_base, run
from purecut.core.workspace import read_json, write_json
from purecut.editors.masks import MaskPainter
from purecut.editors.subtitles import load_file
from purecut.verify import verify


SPEC = demo.DemoSpec(width=320, height=180, seconds=6, shots=(), target=(2.5, 5.8))
BLUR = (2.5, 3, [{"type": "blur_region", "regions": [region(SPEC, 2.5, 3)]}])
SILENCE = (3.45, 3.95, MUTE)
REMOVE = (4.25, 5.25, CUT)
MASK = (3.4, 4, [{"type": "mask_subtitle", "source": {"source": "file:movie.en.srt", "cue": "1"}}])
EDITS = (BLUR, SILENCE, REMOVE, MASK)
ENGINE = ("original_unchanged", "playable", "cuts", "blurs", "mutes", "untouched_parts", "subtitles")


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    folder = tmp_path_factory.mktemp("verification")
    path = demo.make_video(folder / "movie.mp4", SPEC)
    demo.make_subtitles(path.with_suffix(".en.srt"), [(3.4, 4, "That damn disc!")])
    result, _ = go(path, *EDITS)
    return path, result


def check(path, output, **overrides):
    info, ws = pipeline.open_video(path)
    report = verify(info, ws, POLICY, make_edl(info, *EDITS), output, suite=None, asr=None)
    assert read_json(ws.path("verify.json")) == report
    by_name = {c["check"]: c for c in report["checks"]}
    expected = dict.fromkeys(ENGINE, "pass")
    expected.update(second_look="not_run", second_listening="not_run", **overrides)
    assert {k: c["status"] for k, c in by_name.items()} == expected, by_name
    assert report["result"] == ("fail" if overrides else "not_run")
    assert "can miss content" in report["statement"] and "never certifies" in report["statement"]
    return by_name


def test_engine_passes_real_render_but_skipped_models_do_not_pass(rendered):
    path, good = rendered
    assert barcodes(good.output) == list(range(102)) + list(range(126, SPEC.frames))
    assert tone(pcm(good.output), 650, 3.5, 3.9) < 0.003
    assert [e.plaintext for e in load_file(good.sidecars[0]).subs] == ["That *** disc!"]
    checks = check(path, good.output)
    assert checks["untouched_parts"]["max_sync_error_ms"] < 5
    assert not checks["untouched_parts"]["detail"].startswith("0 ")


@pytest.mark.parametrize("defect", ["missing", "misplaced"])
def test_uncovered_disc(rendered, tmp_path, defect):
    path, _ = rendered
    edits = [SILENCE, REMOVE, MASK]
    if defect == "misplaced":
        box = {"keyframes": [{"t": 2.5, "box": [0.75, 0.15, 0.15, 0.2]}]}
        edits.append((2.5, 3, [{"type": "blur_region", "regions": [box]}]))
    bad, _ = go(path, *edits, out=tmp_path / "bad.mp4")
    assert "detail" in check(path, bad.output, blurs="fail")["blurs"]["problems"][0]


def test_original_word_left_audible(rendered, tmp_path):
    path, _ = rendered
    bad, _ = go(path, BLUR, REMOVE, MASK, out=tmp_path / "bad.mp4")
    assert tone(pcm(bad.output), 650, 3.5, 3.9) > 0.2
    assert "audible" in check(path, bad.output, mutes="fail")["mutes"]["problems"][0]


def remux(good, folder, *args):
    output = folder / "bad.mp4"
    run(ffmpeg_base() + ["-i", str(good.output), *args, str(output)])
    shutil.copy(good.sidecars[0], output.with_suffix(".en.srt"))
    return output


def test_sound_delayed_eighty_ms(rendered, tmp_path):
    path, good = rendered
    bad = remux(good, tmp_path, "-c:v", "copy", "-af", "adelay=80:all=1,atrim=end=5", "-c:a", "aac")
    checks = check(path, bad, untouched_parts="fail")
    assert checks["untouched_parts"]["max_sync_error_ms"] == pytest.approx(80, abs=2)


@pytest.mark.parametrize("change,count", [("trim=end_frame=119", 119), ("tpad=stop=1:stop_mode=clone", 121)])
def test_wrong_picture_count(rendered, tmp_path, change, count):
    path, good = rendered
    bad = remux(good, tmp_path, "-vf", change, "-c:v", "libx264", "-crf", "15", "-c:a", "copy")
    assert f"{count} frames" in check(path, bad, playable="fail")["playable"]["problems"][0]


def test_cut_one_frame_too_long(rendered, tmp_path):
    path, _ = rendered
    bad, _ = go(path, BLUR, SILENCE, (4.25, 5.25 + 1 / 24, CUT), MASK, out=tmp_path / "bad.mp4")
    assert barcodes(bad.output)[102] == 127
    assert "119 frames" in check(path, bad.output, playable="fail")["playable"]["problems"][0]


def test_subtitle_word_still_present(rendered, tmp_path):
    path, good = rendered
    bad = shutil.copy(good.output, tmp_path / "bad.mp4")
    shutil.copy(path.with_suffix(".en.srt"), bad.with_suffix(".en.srt"))
    assert "profanity" in check(path, bad, subtitles="fail")["subtitles"]["problems"][0]


def test_changed_source_file(rendered, tmp_path):
    path, good = rendered
    copy = shutil.copy(path, tmp_path / path.name)
    info, ws = pipeline.open_video(copy)
    edl = make_edl(info, *EDITS)
    # Append an MP4 free box. The movie still decodes identically.
    with copy.open("ab") as f:
        f.write(b"\x00\x00\x00\x08free")
    report = verify(info, ws, POLICY, edl, good.output)
    assert report["result"] == "fail"
    assert {c["check"]: c["status"] for c in report["checks"] if c["check"] in ENGINE} == {
        **dict.fromkeys(ENGINE, "pass"), "original_unchanged": "fail"
    }


@pytest.mark.parametrize("listen", [False, True])
def test_second_pass_stores_findings_in_source_time_and_replans(rendered, tmp_path, listen):
    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    pipeline.analyze(info, ws, POLICY, pipeline.AnalyzeOptions(vision=False, speech=False))
    edl = make_edl(info, (0, 1, CUT))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "short.mp4")
    asr = Scripted(word("damn", 2.5, 2.9)) if listen else None
    report = verify(info, ws, POLICY, edl, result.output, suite=Suite(nsfw=DiscNsfw()), asr=asr)
    checks = {c["check"]: c["status"] for c in report["checks"]}
    assert checks["second_look"] == "uncertain"
    assert checks["second_listening"] == ("fail" if listen else "not_run")
    assert report["result"] == ("fail" if listen else "uncertain")
    stored = read_json(ws.path("signals", "verify.json"))
    assert stored["signals"] == report["new_findings"]
    findings = {s["label"]: s for s in stored["signals"]}
    assert set(findings) == ({"nudity", "profanity"} if listen else {"nudity"})
    assert 2 <= findings["nudity"]["start"] <= 2.5 and findings["nudity"]["end"] >= 5.5
    if listen:
        assert findings["profanity"]["start"] == pytest.approx(3.5, abs=0.06)
        assert findings["profanity"]["audio_track"] == 0
    new = pipeline.plan(info, ws, POLICY)
    plan = pipeline.resolve(info, ws, POLICY, new)
    assert any(op.start <= 2.5 and op.end >= 5.5 for op in plan.blurs)
    assert any(op.start <= 3.5 and op.end >= 3.9 for op in plan.audio) == listen


class SexDisc:
    """Stands in for the scene model: whatever shows the disc is a love scene."""

    id = "sex-disc"

    def scores(self, frames):
        return [{"sex": 0.95 if r["nsfw"] > 0.5 else 0.01} for r in DiscNsfw().scores(frames)]


def test_an_explicit_scene_left_in_the_copy_is_found_and_then_removed(rendered, tmp_path):
    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    pipeline.analyze(info, ws, POLICY, pipeline.AnalyzeOptions(vision=False, speech=False))
    write_json(ws.path("shots.json"), [[0, 2.5], [2.5, 6]])
    edl = make_edl(info, (0, 1, CUT))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "short.mp4")
    report = verify(info, ws, POLICY, edl, result.output, suite=Suite(nsfw=DiscNsfw(), clip=SexDisc()))
    look = next(c for c in report["checks"] if c["check"] == "second_look")
    assert look["status"] == "uncertain" and any(p.startswith("explicit_sex") for p in look["problems"])
    (scene,) = [s for s in report["new_findings"] if s["label"] == "explicit_sex"]
    assert scene["start"] <= 2.6 and scene["end"] >= 5.8  # in the time of the original
    cut = next(d for d in pipeline.plan(info, ws, POLICY)["decisions"] if d["category"] == "explicit_sex")
    assert cut["start"] <= 2.5 and cut["end"] >= 5.8


class Counting:
    """Looks for the disc and remembers how many pictures it was asked about."""

    id = "counting"

    def __init__(self):
        self.asked = 0

    def scores(self, frames):
        self.asked += len(frames)
        return DiscNsfw().scores(frames)


def test_pictures_without_any_change_are_not_scored_twice_but_everything_else_is(rendered, tmp_path):
    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    model = Counting()
    pipeline.analyze(info, ws, POLICY, pipeline.AnalyzeOptions(speech=False), suite=Suite(nsfw=model))
    edl = make_edl(info, (0.3, 1.05, CUT), (4.0, 4.6, [{"type": "blur_region", "regions": [region(SPEC, 4.0, 4.6)]}]))  # the cut moves every later picture
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mp4")

    def look(output, **how):
        model.asked = 0
        report = verify(info, ws, POLICY, edl, output, suite=Suite(nsfw=model), **how)
        return model.asked, next(c for c in report["checks"] if c["check"] == "second_look"), report

    few, second, report = look(result.output)
    # A warm verification cache must not override an explicit request for new scores.
    every, slow, _ = look(result.output, fresh=True)
    assert look(result.output, fresh=True)[0] == every
    assert few > 0 and every - few >= 6  # of 11 pictures; both look at the places beside a blur more closely
    # The disc is visible outside the blur in both, so both have to say so, at the same place.
    assert second["status"] == slow["status"] == "uncertain" and [p.split()[-1][:6] for p in second["problems"]] == [p.split()[-1][:6] for p in slow["problems"]]

    # A file whose pictures are not the expected ones gets no scores from the source.
    other = demo.make_video(tmp_path / "other.mp4", demo.DemoSpec(width=320, height=180, seconds=SPEC.seconds - 0.75, shots=(), target=(0.0, 5.0)))
    assert look(other)[0] > few


def test_what_a_close_look_found_harmless_is_not_reported_again(tmp_path):
    from types import SimpleNamespace

    from purecut.core.workspace import write_json
    from purecut.verify import _Verifier

    ws = SimpleNamespace(path=lambda *parts: tmp_path.joinpath(*parts))
    checker = SimpleNamespace(ws=ws)
    assert _Verifier._lookalikes(checker) == []
    (tmp_path / "signals").mkdir()
    write_json(tmp_path / "signals" / "visual.json", {"signals": [{"id": "v-alike-3.00", "start": 3.0, "end": 4.0}, {"id": "v-gore-9.00-0", "start": 9.0, "end": 9.5}]})
    assert _Verifier._lookalikes(checker) == [(2.4, 4.6)]


class Wounds:
    """Stands in for the second picture model: it knows a wound in everything that is not black, blurred or not."""

    id = "wounds"

    def __init__(self, lead):
        self.lead = lead

    def scores(self, frames):
        return [{"c_gore": -3.0 + self.lead, "c_neutral": -3.0, **dict.fromkeys(("c_carcass", "c_blood", "c_behead"), -9.0)} for _ in frames]


@pytest.mark.parametrize("lead, reported", [(1.0, True), (-1.0, False)])
def test_violence_that_is_recognised_through_the_blur_is_reported(rendered, tmp_path, lead, reported):
    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    edl = make_edl(info, (2, 4, [{"type": "blur_full"}], {"category": "gore"}), (4.5, 5.5, [{"type": "blur_full"}], {"category": "kissing"}))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mp4")
    report = verify(info, ws, POLICY, edl, result.output, suite=Suite(concepts=Wounds(lead)))
    look = next(c for c in report["checks"] if c["check"] == "second_look")
    assert [p for p in look.get("problems", []) if "through the blur" in p] == (["d1: violence can still be recognised through the blur at 0:00:02.00 (4 of 4 pictures)"] if reported else [])


def test_recognisable_intimacy_in_a_masked_picture_is_still_reported(rendered, tmp_path):
    class Residual:
        id = "residual"

        def scores(self, frames):
            return [{"sex": 0.8} for _ in frames]

    info, ws = pipeline.open_video(shutil.copy(rendered[0], tmp_path / "source.mp4"))
    # The original misclassification must not suppress the second look.
    edl = make_edl(info, (2, 4, [{"type": "blur_full"}], {"category": "gore"}))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mp4")
    report = verify(info, ws, POLICY, edl, result.output, suite=Suite(clip=Residual()))
    look = next(c for c in report["checks"] if c["check"] == "second_look")
    assert look["status"] == "uncertain"
    assert any("intimacy can still be recognised" in p for p in look["problems"])


def test_a_blur_that_leaves_the_shapes_is_reported(tmp_path):
    from test_render import scenery

    path = scenery(tmp_path / "scenery.mp4", 4)
    info, ws = pipeline.open_video(path)
    edl = make_edl(info, (1, 3, [{"type": "blur_full"}]))
    good, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "good.mp4")
    soft = tmp_path / "soft.mp4"  # one with 32 cells across, as earlier versions made it
    run(ffmpeg_base() + ["-i", path, "-vf", "split[a][b];[b]scale=32:18:flags=area,gblur=sigma=1.1,scale=640:360:flags=bilinear[c];[a][c]overlay=enable='between(t,0.99,2.98)'",
                         "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", soft])  # fmt: skip
    blurs = lambda out: next(c for c in verify(info, ws, POLICY, edl, out)["checks"] if c["check"] == "blurs")  # noqa: E731
    assert blurs(good.output)["status"] == "pass"
    assert blurs(soft)["status"] == "uncertain" and "too soft a blur" in blurs(soft)["problems"][0]


def test_a_blur_beside_a_cut_is_no_wrong_picture(rendered, tmp_path):
    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    edl = make_edl(info, (1, 2, CUT), (2, 3, [{"type": "blur_full"}]))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mp4")
    checks = {c["check"]: c["status"] for c in verify(info, ws, POLICY, edl, result.output)["checks"]}
    assert checks["cuts"] == checks["blurs"] == "pass"


class Skin:
    """Like the real model: a blurred disc still has the colour of a disc."""

    id = "skin"

    def scores(self, frames):
        return [{"nsfw": 0.9 if ((f[..., 0] > 160) & (f[..., 0].astype(int) - f[..., 1] > 40)).sum() > 40 else 0.04} for f in frames]


@pytest.mark.parametrize("fits", [True, False])
def test_only_what_no_blur_covers_counts(rendered, tmp_path, fits):
    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    seen = region(SPEC, 2.4, 5.9)
    if not fits:  # tracking went wrong: from 4 s on the blur sits beside the disc
        for k in seen["keyframes"]:
            k["box"] = [k["box"][0] + (0.0 if k["t"] < 4 else -0.3), *k["box"][1:]]
    edl = make_edl(info, (2.4, 5.9, [{"type": "blur_region", "regions": [seen]}]))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mp4")
    earlier = {"label": "gore", "start": 0.5, "end": 1.0, "score": 0.9, "modality": "visual", "provider": "verify"}
    write_json(ws.path("signals", "verify.json"), {"version": "1.0", "source": {"provider": "verify"}, "signals": [earlier]})
    for _ in range(2):  # the same finding is not stored twice
        report = verify(info, ws, POLICY, edl, result.output, suite=Suite(nsfw=Skin()))
    look = next(c for c in report["checks"] if c["check"] == "second_look")
    if fits:
        blurred = next(iter(stream(probe(result.output), size=(320, 180), start=4.5, duration=0.2, fps=8)))
        assert Skin().scores([blurred])[0]["nsfw"] == 0.9  # the model does react to the blurred disc
        assert look["status"] == "pass" and "new_findings" not in report, look
        return
    assert look["status"] == "uncertain" and "outside the blurred area" in look["problems"][0]
    stored = read_json(ws.path("signals", "verify.json"))["signals"]
    assert stored == [earlier, *report["new_findings"]] and len(stored) == 2  # what an earlier check found is kept
    assert 3.5 <= stored[1]["start"] <= 4.1 and stored[1]["end"] >= 5.7
    pipeline.analyze(info, ws, POLICY, pipeline.AnalyzeOptions(vision=False, speech=False))
    plan = pipeline.resolve(info, ws, POLICY, pipeline.plan(info, ws, POLICY))
    painter = MaskPainter(plan.blurs, (64, 36), 24)
    assert all(painter.paint(t).min() == 255 for t in (4.3, 5.0, 5.6))  # hidden completely now


def test_a_different_model_listens_too_and_its_doubt_is_not_a_failure(rendered, tmp_path):
    from purecut.analyzers.speech import Ears

    class First(Scripted):
        id, at_once = "first", 1

        def detect(self, pcm):
            return ["en", 0.99]

    class Second(Scripted):
        id = "second"

    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    pipeline.analyze(info, ws, POLICY, pipeline.AnalyzeOptions(vision=False, speech=False))
    edl = make_edl(info, (0, 1, CUT))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "short.mp4")
    ears = Ears(First(word("hello", 2.5, 2.9)), Second(word("damn", 2.5, 2.9)))
    report = verify(info, ws, POLICY, edl, result.output, suite=None, asr=ears)
    (check,) = [c for c in report["checks"] if c["check"] == "second_listening"]
    assert check["status"] == "uncertain" and "first, second" in check["detail"]
    assert len(check["problems"]) == 1 and "only the second model" in check["problems"][0]
    (new,) = report["new_findings"]
    assert new["start"] == pytest.approx(3.5, abs=0.06) and new["provider"] == "verify:second"
    ears = Ears(First(word("damn", 2.5, 2.9)), Second(word("damn", 2.5, 2.9)))  # both: certain, and reported once
    ears.id = "third+second"  # another name, so nothing comes from the cache
    report = verify(info, ws, POLICY, edl, result.output, suite=None, asr=ears)
    (check,) = [c for c in report["checks"] if c["check"] == "second_listening"]
    assert check["status"] == "fail" and len(check["problems"]) == 1


def test_pictures_at_the_wrong_time_are_reported(rendered, tmp_path):
    from purecut.core.proc import ffmpeg_base, run

    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    edl = make_edl(info, (0, 1, CUT))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "short.mp4")
    late = tmp_path / "late.mp4"  # the same pictures, drifting three percent away from the sound
    run(ffmpeg_base() + ["-i", str(result.output), "-map", "0", "-c:a", "copy", "-c:v", "libx264", "-preset", "ultrafast", "-vf", "setpts=PTS*1.03", "-fps_mode", "passthrough", str(late)])
    for output, status in [(result.output, "pass"), (late, "fail")]:
        (check,) = [c for c in verify(info, ws, POLICY, edl, output)["checks"] if c["check"] == "playable"]
        assert check["status"] == status, check
    assert any("away from their time" in p for p in check["problems"]), check


def test_a_blur_rounded_a_hair_past_a_cut_does_not_reach_into_the_next_shot(rendered, tmp_path):
    """Seen in a real film: the end of the edit was rounded up by less than 0.1 ms, and the first picture of the next shot was reported as not blurred."""
    path = shutil.copy(rendered[0], tmp_path / "source.mp4")
    info, ws = pipeline.open_video(path)
    edl = make_edl(info, (2, 4.00005, [{"type": "blur_full"}]), (3, 4, CUT))
    result, _ = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mp4")
    blurs = next(c for c in verify(info, ws, POLICY, edl, result.output)["checks"] if c["check"] == "blurs")
    assert blurs["status"] == "pass", blurs
