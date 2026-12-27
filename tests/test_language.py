"""Model-free checks of word timing on the container clock."""

import numpy as np
import pytest

from purecut.analyzers import language, speech
from purecut.analyzers.speech import SR
from purecut.core.lexicon import get_lexicon


def word(text, start, end, p=0.99):
    return {"w": text, "start": start, "end": end, "p": p}


class Scripted:
    """Return window-local words. Optional scripts match exact PCM windows, even on resume."""

    id = "scripted"

    def __init__(self, *words, lang="en", retry=()):
        self.words, self.lang, self.retry = words, lang, retry
        self.scripts = {}
        self.calls = []

    def window(self, samples, *words):
        self.scripts[speech.to_float(samples).tobytes()] = words

    def transcribe(self, pcm, language=None, hint=None):
        assert pcm.dtype == np.float32 and pcm.ndim == 1
        self.calls.append((len(pcm), language, hint))
        words = self.retry if hint else self.scripts[pcm.tobytes()] if self.scripts else self.words
        segments = []
        if words:
            assert 0 <= words[0]["start"] < words[-1]["end"] <= len(pcm) / SR
            segments.append({"start": words[0]["start"], "end": words[-1]["end"],
                             "text": " ".join(w["w"] for w in words), "words": list(words)})
        return {"language": language or self.lang, "segments": segments}


class Aligner:
    def __init__(self, times):
        self.times = times
        self.calls = []

    def align(self, pcm, words, language):
        assert pcm.dtype == np.float32
        self.calls.append((len(pcm), words, language))
        return self.times


def transcript(*words):
    return {"language": "eng", "track": 1, "provider": "script", "cues": [{"words": words}]}


def sub(text="That damn disc", lang="en"):
    return {"language": lang, "source": "stream:2", "cues": [{"id": "7", "start": 2, "end": 4, "text": text}]}


LEX = get_lexicon()


@pytest.fixture
def samples():
    return np.zeros(6 * SR, np.int16)


def test_spoken_phrase_across_cues_keeps_neighbours_and_lowest_probability():
    tr = transcript(word("Oh", 1, 1.2), word("what", 1.3, 1.5), word("the", 1.6, 1.7, 0.42))
    tr["cues"].append({"words": [word("hell", 1.8, 2), word("now", 2.2, 2.4)]})
    (s,) = language.spoken(tr, LEX, None)
    assert (s["start"], s["end"], s["audio_track"], s["provider"]) == (1.3, 2, 1, "script")
    ev = s["evidence"]
    assert (ev["prev_end"], ev["next_start"], ev["p"]) == (1.2, 2.2, 0.42)
    assert ev["timing"] == "word" and "hell" not in ev["masked"]


@pytest.mark.parametrize("confidence,forced", [(0.94, True), (0.1, False)])
def test_spoken_rejects_unreliable_alignment(samples, confidence, forced):
    tr = transcript(word("That", 2, 2.3), word("damn", 2.5, 2.8), word("disc", 3, 3.2))
    model = Aligner([(0.35, 0.62, 1), (0.75, 1.25, confidence), (1.4, 1.6, 1)])
    (s,) = language.spoken(tr, LEX, samples, lambda lang: model)
    assert model.calls == [(round(1.9 * SR), ["That", "damn", "disc"], "en")]
    if forced:
        assert s["evidence"]["edges"] == "forced"
        assert (s["start"], s["end"]) == (2.4, 2.9)
        assert (s["evidence"]["prev_end"], s["evidence"]["next_start"]) == (2.27, 3.05)
    else:
        assert "edges" not in s["evidence"]
        assert (s["start"], s["end"]) == pytest.approx((2.5, 2.8), abs=0.01)


@pytest.mark.parametrize("text,lang,term", [("That damn disc!", "en", "damn"), ("آه، اللعنة!", "ar", "اللعنة")])
def test_written_points_to_original_text(text, lang, term):
    (s,) = language.written(sub(text, lang), LEX)
    assert s["subtitle"] == {"source": "stream:2", "cue": "7"}
    assert (s["start"], s["end"], s["modality"]) == (2, 4, "subtitle")
    ev = s["evidence"]
    assert text[slice(*ev["span"])] == term
    assert ev["language"] == lang and ev["timing"] == "cue" and term not in ev["masked"]


def test_one_recognised_word_cannot_account_for_two_subtitle_hits(samples):
    doc = sub("damn, damn!")
    tr = transcript(word("damn", 2, 2.35))
    hits = language.written(doc, LEX)
    assert len({s["id"] for s in hits}) == 2
    extra, notes = language.cross_check(doc, hits, tr, language.spoken(tr, LEX, None), LEX, samples, None)
    assert not notes and len(extra) == 1
    assert extra[0]["evidence"]["timing"] == "estimated" and extra[0]["start"] > 2.35


def test_translated_subtitle_does_not_mute_unrelated_speech(samples):
    doc = sub("اللعنة", "ara")
    model = Scripted()
    extra, notes = language.cross_check(doc, language.written(doc, LEX), transcript(), [], LEX, samples, model)
    assert not extra and not model.calls
    assert [n["kind"] for n in notes] == ["subtitle_only"]
    assert "اللعنة" not in notes[0]["text"]


def test_unrelated_earlier_word_cannot_clear_a_subtitle_hit(samples):
    doc = sub("what the hell")
    tr = transcript(word("damn", 1.1, 1.3))
    model = Scripted(retry=[word("what", 1, 1.2), word("the", 1.25, 1.4), word("hell", 1.5, 1.8)])
    extra, _ = language.cross_check(doc, language.written(doc, LEX), tr, language.spoken(tr, LEX, None), LEX, samples, model)
    assert len(extra) == 1
    assert extra[0]["evidence"]["timing"] == "second_pass" and extra[0]["start"] >= 2


def test_listen_again_uses_stronger_model_and_restores_source_time(samples):
    first, stronger = Scripted(), Scripted(retry=[word("damn", 1.3, 1.7)])
    stronger.id = "stronger"
    extra, notes = language.cross_check(sub(), language.written(sub(), LEX), transcript(), [], LEX, samples, first, stronger)
    assert first.calls == stronger.calls == [(round(3.6 * SR), None, "damn")]
    (s,) = extra
    assert not notes and (s["provider"], s["audio_track"], s["evidence"]["timing"]) == ("stronger", 1, "second_pass")
    assert (s["start"], s["end"]) == pytest.approx((2.5, 2.9), abs=0.01)


@pytest.mark.parametrize("confidence", [0.9, 0.2])
def test_fit_subtitle_to_sound(samples, confidence):
    ev = language.written(sub(), LEX)[0]["evidence"]
    model = Aligner([(0.6, 0.9, 1), (1, 1.5, confidence), (1.65, 2, 1)])
    s = language._fit(sub()["cues"][0], ev, transcript(), samples, lambda lang: model)
    assert model.calls == [(round(3.2 * SR), ["That", "damn", "disc"], "en")]
    if confidence < 0.4:
        assert s is None
    else:
        assert (s["start"], s["end"], s["audio_track"]) == (2.4, 2.9, 1)
        ev = s["evidence"]
        assert (ev["prev_end"], ev["next_start"], ev["edges"], ev["timing"]) == (2.3, 3.05, "forced", "aligned")
        assert "span" not in ev


def test_place_between_neighbours_or_estimate_within_cue():
    cue, ev = sub()["cues"][0], language.written(sub(), LEX)[0]["evidence"]
    s = language._place(cue, ev, transcript(word("that,", 2, 2.4), word("Disc!", 2.9, 3.4)))
    assert (s["start"], s["end"], s["evidence"]["timing"]) == (2.4, 2.9, "aligned")
    guess = language._place(cue, ev, transcript())
    assert guess["evidence"]["timing"] == "estimated" and guess["score"] < s["score"]
    assert 2 <= guess["start"] < 3 < guess["end"] <= 4


def test_windows_cover_every_sample_once_and_split_at_pauses(monkeypatch):
    monkeypatch.setattr(speech, "WINDOW", (1, 2))
    x = np.full(4 * SR + 123, 8000, np.int16)
    for t in (1.5, 3):
        x[round((t - 0.27) * SR):round((t + 0.27) * SR)] = 0
    spans = speech.windows(x)
    assert len(spans) == 3 and spans[0][0] == 0 and spans[-1][1] == len(x)
    for ((a, b), (c, _)), t in zip(zip(spans, spans[1:]), (1.5, 3)):
        assert b == c and SR <= b - a <= 2 * SR
        assert b / SR == pytest.approx(t, abs=0.1)
    assert speech.windows(x[:SR]) == [(0, SR)]


def test_refine_moves_both_edges_to_nearby_silence(samples):
    samples[:] = 10000
    samples[round(0.88 * SR):round(0.94 * SR)] = 0
    samples[round(1.48 * SR):round(1.54 * SR)] = 0
    a, b = speech.refine(samples, 1, 1.4, 0.8, 1.6)
    assert 0.88 < a < 0.94 and 1.48 < b < 1.54


def test_refine_does_not_extend_a_mute_through_the_next_word(samples):
    samples[:] = 10000
    samples[round(1.48 * SR):round(1.54 * SR)] = 0
    a, b = speech.refine(samples, 1, 1.4, 0.98, 1.42)
    assert a >= 0.98 and b <= 1.42


def test_refine_never_places_first_word_before_track_start(samples):
    samples[0:SR] = 10000
    a, b = speech.refine(samples, 0.02, 0.4, None, None)
    assert 0 <= a < b <= 1


def test_wrong_language_setting_is_noticed(monkeypatch, samples):
    class Told(Scripted):
        def transcribe(self, pcm, language=None, hint=None):
            return {**super().transcribe(pcm, language, hint), "heard": ["hi", 0.98]}

    class NoCache:
        def cached(self, stage, params, compute):
            return compute()

    from purecut.core.media import AudioStream

    monkeypatch.setattr(speech, "extract_pcm", lambda *a: samples)
    track = AudioStream(1, 0, "aac", 2, "stereo", 48000)
    doc = speech.transcribe_track(None, track, NoCache(), Told(word("hello", 1, 1.4)), "en")
    assert (doc["language"], doc["sounds_like"]) == ("en", "hi")
    doc = speech.transcribe_track(None, track, NoCache(), Told(word("नमस्ते", 1, 1.4)), "hi")
    assert doc["language"] == "hi" and "sounds_like" not in doc
