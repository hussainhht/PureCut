"""Analysis through verification on synthetic media, with no installed models."""

import shutil

import pytest
from conftest import pcm, tone
from test_language import Scripted, word
from test_render import POLICY
from test_visual import DiscNsfw

from purecut import demo, pipeline
from purecut.analyzers import speech
from purecut.analyzers.vision import Suite
from purecut.core.media import probe
from purecut.core.proc import ffmpeg_base, run
from purecut.core.workspace import read_json, write_json
from purecut.editors.subtitles import load_file
from purecut.verify import verify


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(pipeline, "default_aligner", lambda lang: None)


@pytest.fixture(scope="module")
def small_clip(tmp_path_factory):
    spec = demo.DemoSpec(width=320, height=180, seconds=4, shots=(), target=(1, 2.5))
    return demo.make_video(tmp_path_factory.mktemp("pipeline") / "small.mp4", spec)


@pytest.fixture
def video(small_clip, tmp_path):
    return shutil.copy(small_clip, tmp_path / "movie.mp4")


class CountingDisc(DiscNsfw):
    calls = 0

    def scores(self, frames):
        self.calls += 1
        return super().scores(frames)


def signals(ws, name):
    return read_json(ws.path("signals", name + ".json"))["signals"]


def test_analysis_files_coverage_and_reuse(video):
    info, ws = pipeline.open_video(video)
    detector, asr = CountingDisc(), Scripted(word("damn", 1.5, 1.9))
    suite = Suite(nsfw=detector)
    result = pipeline.analyze(info, ws, POLICY, suite=suite, asr=asr)
    assert read_json(ws.path("analysis.json")) == result
    assert read_json(ws.path("shots.json")) == [[0, 4]]
    assert {s["label"] for s in signals(ws, "visual")} == {"nudity"}
    assert [s["label"] for s in signals(ws, "language")] == ["profanity"]
    assert {k: v["status"] for k, v in result["coverage"].items()} == {
        "speech": "done", "visual": "done", "intimate_audio": "not_run", "subtitles": "not_applicable"
    }
    assert result["coverage"]["speech"]["providers"] == [asr.id]
    before = detector.calls
    assert before > 0 and len(asr.calls) == 1
    assert pipeline.analyze(info, ws, POLICY, suite=suite, asr=asr) == result
    assert detector.calls == before and len(asr.calls) == 1


def test_partial_coverage_names_missing_provider_and_unsupported_language(video):
    info, ws = pipeline.open_video(video)
    asr = Scripted(word("bonjour", 1.5, 1.9), lang="fr")
    suite = Suite(nsfw=DiscNsfw(), missing=("clip",))
    coverage = pipeline.analyze(info, ws, POLICY, suite=suite, asr=asr)["coverage"]
    for name, gap in [("visual", "clip"), ("speech", "fr")]:
        assert coverage[name]["status"] == "partial" and gap in coverage[name]["detail"]


def test_interrupted_analysis_resumes_at_first_unfinished_window(video, monkeypatch):
    monkeypatch.setattr(speech, "WINDOW", (1, 2))
    info, ws = pipeline.open_video(video)
    samples = speech.extract_pcm(info, info.audio[0], ws)
    windows = speech.windows(samples)
    assert len(windows) >= 3
    asr, model = Scripted(), CountingDisc()
    for i, (a, b) in enumerate(windows):
        asr.window(samples[a:b], word("damn" if i == 1 else "hello", 0.2, 0.4))

    def interrupt(stage, fraction, message):
        if stage == "speech":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        pipeline.analyze(info, ws, POLICY, suite=Suite(nsfw=model), asr=asr, progress=interrupt)
    # The next window may have started already; the rest of the film must not be listened to first.
    assert 1 <= len(asr.calls) <= 2 and not ws.path("analysis.json").exists()
    before = model.calls
    result = pipeline.analyze(info, ws, POLICY, suite=Suite(nsfw=model), asr=asr)
    assert model.calls == before > 0
    assert [n for n, _, _ in asr.calls] == [b - a for a, b in windows]
    cues = result["transcripts"][0]["cues"]
    assert [c["start"] for c in cues] == pytest.approx([a / speech.SR + 0.2 for a, _ in windows], abs=0.001)
    assert cues[1]["words"][0]["start"] == cues[1]["start"]
    (finding,) = signals(ws, "language")
    assert finding["start"] == pytest.approx(cues[1]["start"], abs=0.25)


def multi_track(source, folder, count):
    # Track 1 is the default and quieter, so selecting the wrong track is audible.
    path = folder / "tracks.mkv"
    maps = ["-map", "0:a:0"] * count
    run(ffmpeg_base() + ["-i", str(source), "-map", "0:v", *maps, "-c:v", "copy", "-c:a", "flac",
                         "-filter:a:1", "volume=0.6", "-disposition:a:0", "0", "-disposition:a:1", "default", str(path)])
    return pipeline.open_video(path)


def test_profanity_only_edits_the_track_it_was_heard_on(small_clip, tmp_path):
    info, ws = multi_track(small_clip, tmp_path, 2)
    asr = Scripted()
    for i, text in enumerate(("hello", "damn")):
        asr.window(speech.extract_pcm(info, info.audio[i], ws), word(text, 1.5, 1.9))
    analysis = pipeline.analyze(info, ws, POLICY, suite=Suite(), asr=asr)
    assert analysis["audio_tracks"] == [0, 1] and not analysis["dropped"]
    assert [s["audio_track"] for s in signals(ws, "language")] == [1]
    edl = pipeline.plan(info, ws, POLICY)
    result, plan = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "two.mkv")
    assert plan.audio_untouched(0) and not plan.audio_untouched(1)
    assert result.audio_mode == {0: "copied", 1: "edited"}
    assert tone(pcm(result.output, 0), 550, 1.55, 1.85) > 0.2
    assert tone(pcm(result.output, 1), 550, 1.55, 1.85) < 0.003
    assert tone(pcm(result.output, 1), 600, 2.55, 2.85) > 0.1


def test_more_than_three_tracks_keeps_only_screened_default(small_clip, tmp_path):
    info, ws = multi_track(small_clip, tmp_path, 4)
    asr = Scripted(word("hello", 1.5, 1.9))
    analysis = pipeline.analyze(info, ws, POLICY, suite=Suite(), asr=asr)
    assert analysis["audio_tracks"] == [1] and len(asr.calls) == 1
    assert {d["stream"] for d in analysis["dropped"]} == {"audio 0", "audio 2", "audio 3"}
    assert all("not screened" in d["reason"] for d in analysis["dropped"])
    edl = pipeline.plan(info, ws, POLICY)
    assert edl["outputs"]["dropped"] == analysis["dropped"]
    result, plan = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "one.mkv")
    assert plan.audio_tracks == [1] and len(probe(result.output).audio) == 1
    expected = tone(pcm(info.path, 1), 550, 1.55, 1.85)
    assert expected == pytest.approx(0.6 * tone(pcm(info.path, 0), 550, 1.55, 1.85), abs=0.001)
    assert tone(pcm(result.output), 550, 1.55, 1.85) == pytest.approx(expected, abs=0.001)


def test_disabled_detectors_still_check_both_subtitle_languages(video, tmp_path):
    demo.make_subtitles(video.with_suffix(".ar.srt"), [(1, 2, "آه، اللعنة!")])
    demo.make_subtitles(video.with_suffix(".en.srt"), [(1, 2, "That damn disc!")])
    info, ws = pipeline.open_video(video)
    result = pipeline.analyze(info, ws, POLICY, pipeline.AnalyzeOptions(vision=False, speech=False))
    assert result["coverage"]["subtitles"]["status"] == "done"
    assert all(result["coverage"][k]["status"] == "not_run" for k in ("visual", "speech"))
    assert not signals(ws, "visual")
    assert {s["evidence"]["language"] for s in signals(ws, "language")} == {"ar", "en"}
    assert {s["language"] for s in result["subtitles"]} == {"ar", "en"}
    edl = pipeline.plan(info, ws, POLICY)
    rendered, plan = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mp4")
    assert not plan.audio and len(plan.cues) == 2
    assert {load_file(p).subs[0].plaintext for p in rendered.sidecars} == {"آه، ***!", "That *** disc!"}


@pytest.mark.parametrize("heard_again", [True, False])
def test_subtitle_only_word_is_located_or_flagged(video, heard_again):
    demo.make_subtitles(video.with_suffix(".en.srt"), [(1.2, 2.2, "damn")])
    info, ws = pipeline.open_video(video)
    # The second window begins at 1.2 - 0.8 = 0.4 on the container clock.
    retry = [word("damn", 1.1, 1.5)] if heard_again else []
    asr = Scripted(word("hello", 0.5, 0.9), retry=retry)
    pipeline.analyze(info, ws, POLICY, suite=Suite(), asr=asr)
    assert [c[2] for c in asr.calls] == [None, "damn"]
    found = signals(ws, "language")
    assert {s["modality"] for s in found} == {"speech", "subtitle"}
    (s,) = [s for s in found if s["modality"] == "speech"]
    assert s["evidence"]["timing"] == ("second_pass" if heard_again else "estimated")
    edl = pipeline.plan(info, ws, POLICY)
    (d,) = [d for d in edl["decisions"] if s["id"] in d["signals"]]
    assert d["actions"][0]["type"] == "mute_audio" and d["start"] <= 1.5 < 1.9 <= d["end"]
    if heard_again:
        assert d["status"] == "approved" and d["locked"] and not d["requires_review"]
    else:
        assert d["status"] == "provisional" and d["requires_review"]
        assert "estimated" in d["review"]["reasons"][0]


def test_custom_terms_rescan_cached_transcript_and_subtitles(video, tmp_path):
    demo.make_subtitles(video.with_suffix(".en.srt"), [(1.4, 2, "A widget!")])
    info, ws = pipeline.open_video(video)
    asr = Scripted(word("widget", 1.5, 1.9))
    pipeline.analyze(info, ws, POLICY, suite=Suite(), asr=asr)
    assert not signals(ws, "language")
    doc = {"version": "1.0", "signals": [], "profanity_terms": ["widget"]}
    edl = pipeline.plan(info, ws, POLICY, extra=[doc], asr=asr)
    assert edl["outputs"]["profanity_terms"] == ["widget"] and len(asr.calls) == 1
    result, plan = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "out.mp4")
    assert plan.audio and plan.cues
    assert tone(pcm(result.output), 550, 1.55, 1.85) < 0.003
    assert load_file(result.sidecars[0]).subs[0].plaintext == "A ***!"


def test_agent_review_dismisses_model_and_adds_new_edit_but_keeps_speech(video):
    info, ws = pipeline.open_video(video)
    pipeline.analyze(info, ws, POLICY, suite=Suite(nsfw=DiscNsfw()), asr=Scripted(word("damn", 1.5, 1.9)))
    assert pipeline.resolve(info, ws, POLICY, pipeline.plan(info, ws, POLICY)).blurs
    write_json(ws.path("signals", "review-01.json"), {
        "version": "1.0", "reviewed": [{"start": 0, "end": 4}], "signals": []
    })
    cleared = pipeline.plan(info, ws, POLICY)
    assert cleared["coverage"]["agent_review"]["status"] == "done"
    (dismissed,) = [d for d in cleared["decisions"] if d["category"] == "nudity"]
    assert dismissed["status"] == "rejected" and dismissed["review"]["resolved_by"] == "agent_review"
    assert not pipeline.resolve(info, ws, POLICY, cleared).blurs
    write_json(ws.path("signals", "review-02.json"), {
        "version": "1.0", "signals": [{"label": "gore", "modality": "agent", "start": 3, "end": 3.5, "score": 0.95}]
    })
    updated = pipeline.plan(info, ws, POLICY)
    plan = pipeline.resolve(info, ws, POLICY, updated)
    (blur,) = plan.blurs
    assert blur.start <= 3 < 3.5 <= blur.end
    assert any(op.start <= 1.5 < 1.9 <= op.end for op in plan.audio)


def test_plan_render_and_verify_with_both_detectors(video, tmp_path):
    demo.make_subtitles(video.with_suffix(".en.srt"), [(1.4, 2, "That damn disc!")])
    info, ws = pipeline.open_video(video)
    suite = Suite(nsfw=DiscNsfw())
    pipeline.analyze(info, ws, POLICY, suite=suite, asr=Scripted(word("damn", 1.5, 1.9)))
    edl = pipeline.plan(info, ws, POLICY)
    result, plan = pipeline.render_edl(info, ws, POLICY, edl, tmp_path / "finished.mp4")
    assert plan.blurs and plan.audio and plan.cues
    assert tone(pcm(result.output), 550, 1.55, 1.85) < 0.003
    report = verify(info, ws, POLICY, edl, result.output, suite=suite, asr=Scripted(word("hello", 0.5, 0.9)))
    assert report["result"] == "pass", report["checks"]
    assert {c["check"] for c in report["checks"] if c["status"] == "pass"} >= {
        "second_look", "second_listening", "blurs", "mutes", "subtitles"
    }


def test_story_cards_follow_the_cut_and_a_reviewer_comes_first(video, monkeypatch):
    from purecut import story

    info, ws = pipeline.open_video(video)
    pipeline.analyze(info, ws, POLICY, suite=Suite(nsfw=DiscNsfw()), asr=Scripted(word("tomorrow", 1.5, 1.9)))
    write_json(ws.path("shots.json"), [[0, 1], [1, 3], [3, 4]])

    def scene(start, end, **more):
        write_json(ws.path("signals", "review-01.json"), {"version": "1.0", "signals": [
            {"label": "explicit_sex", "modality": "agent", "start": start, "end": end, "score": 0.95}], **more})
        return pipeline.plan(info, ws, POLICY)

    def cut(edl):
        return next(d for d in edl["decisions"] if d["category"] == "explicit_sex")

    edl = scene(1.2, 2.8)
    (lost,) = pipeline.lost_dialogue(ws, edl)
    assert (lost.start, lost.end) == (1, 3) and [x["text"] for x in lost.lines] == ["tomorrow"]
    monkeypatch.setattr(story, "available", lambda: (False, "models are missing"))
    assert pipeline.write_story(ws, POLICY, edl) == {"cards": [], "open": [{"start": 1, "end": 3, "reason": "models are missing"}]}

    card = {"start": 1, "end": 3, "text": "They agreed to meet again.", "language": "en", "grounded_in": [lost.lines[0]["id"]]}
    monkeypatch.setattr(story, "available", lambda: (True, ""))
    monkeypatch.setattr(story, "write_cards", lambda scenes, *a, **k: story.StoryResult([card], []))
    assert pipeline.write_story(ws, POLICY, edl)["cards"] == [card]
    with_card = pipeline.plan(info, ws, POLICY)
    assert cut(with_card)["story"]["card"]["text"] == card["text"]
    assert not any("dialogue" in r for r in cut(with_card)["review"]["reasons"])  # only the length of the cut is left to ask about
    assert pipeline.resolve(info, ws, POLICY, with_card).timeline.duration > 2  # the card is really on screen

    assert "card" not in cut(scene(0.2, 2.8))["story"]  # another range: the old card may tell something else
    own = {"start": 1, "end": 3, "none": "Only a greeting"}
    reviewed = scene(1.2, 2.8, story_cards=[own])
    assert cut(reviewed)["story"]["note"] == "Only a greeting" and pipeline.lost_dialogue(ws, reviewed) == []
