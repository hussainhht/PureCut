"""The second speech recogniser: letters to words, and who listens to which language."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from purecut.analyzers import ctc, speech
from purecut.analyzers.ctc import OmniAsr
from purecut.core.models import installed

VOCAB = {"<s>": 0, "a": 1, "b": 2, "ह": 3, " ": 4, "ا": 5, "'": 6, "<unk>": 7}
SR = 16000


class Letters:
    """A model that hears the given letters, one frame of 20 ms each; '_' is silence."""

    _vocab = VOCAB

    def __init__(self, *said):
        self.said = list(said)
        self.lengths = []

    def emissions(self, pcm, merge=True):
        assert merge is False  # spelling variants stay apart in a transcript
        self.lengths.append(len(pcm))
        said = self.said.pop(0)
        probs = np.full((len(said), len(VOCAB)), 0.01)
        for t, c in enumerate(said):
            probs[t, VOCAB[c] if c != "_" else 0] = 0.8
        return np.log(probs)


def heard(*said, language=None, seconds=None):
    model = OmniAsr()
    model._model = Letters(*said)
    noise = np.random.default_rng(0).normal(0, 0.1, round((seconds or len(said[0]) * 0.02) * SR)).astype(np.float32)
    return model.transcribe(noise, language), model._model


def test_letters_become_words_with_times():
    got, _ = heard("__aa_b__ _____b_b___")
    (line,) = got["segments"]
    a, b = line["words"]
    assert line["text"] == "ab bb" and got["language"] == "und"  # held letters count once, repeated ones twice
    assert a["start"] == pytest.approx(0.0) and a["end"] == pytest.approx(0.2, abs=0.021)
    assert a["end"] <= b["start"] and b["start"] == pytest.approx(14 * 0.02 - 0.05) and b["p"] == pytest.approx(0.8, abs=0.001)


def test_only_letters_of_the_language_are_written():
    assert heard("_ह_a_ا_", language="hi")[0]["segments"][0]["text"] == "ह"
    assert heard("_ह_a_ا_", language="ar")[0]["segments"][0]["text"] == "ا"
    assert heard("_ह_a_'_b", language="en")[0]["segments"][0]["text"] == "a'b"
    free = heard("_ह_a_ا_")[0]
    assert free["segments"][0]["text"] == "हaا" and free["language"] == "und"
    assert heard("_ह_ह_a_")[0]["language"] == "hi"  # nobody said which language, but the letters do


def test_a_pause_starts_a_new_line():
    got, _ = heard("a" + "_" * 60 + " b")
    assert [s["text"] for s in got["segments"]] == ["a", "b"]


def test_long_sound_is_heard_in_pieces_on_one_clock():
    got, model = heard("a_________", "_____b____", seconds=30)
    assert len(model.lengths) == 2 and sum(model.lengths) == 30 * SR and max(model.lengths) <= ctc.PIECE[1] * SR
    assert got["segments"][1]["words"][0]["start"] == pytest.approx(model.lengths[0] / SR + 0.05, abs=0.001)


def test_silence_and_nothing():
    model = OmniAsr()
    model._model = Letters()
    assert model.transcribe(np.zeros(SR, np.float32))["segments"] == [] == model.transcribe(np.zeros(0, np.float32))["segments"]


class Fake:
    at_once = 1

    def __init__(self, name, spoken="en"):
        self.id, self.spoken, self.calls = name, spoken, []

    def detect(self, pcm):
        self.calls.append("detect")
        return [self.spoken, 0.99]

    def transcribe(self, pcm, language=None, hint=None):
        self.calls.append((language, hint))
        return {"language": language or self.spoken, "segments": [{"start": 0, "end": 1, "text": "x", "words": []}]}


@pytest.mark.parametrize("spoken,told,by,language", [
    ("en", None, "whisper", "en"), ("hi", None, "omni", "hi"), ("ar", None, "omni", "ar"), ("fr", None, "whisper", "fr"),
    ("hi", "hi", "omni", "hi"), ("hi", "en", "whisper", "en"), ("en", "ar", "omni", "ar"),
])  # fmt: skip
def test_the_spoken_language_decides_who_listens(spoken, told, by, language):
    ears = speech.Ears(Fake("whisper", spoken), Fake("omni"))
    got = ears.transcribe(np.ones(SR, np.float32), told)
    assert (got["by"], got["language"]) == (by, language)
    if by == "omni" and told:  # told the wrong language: that must not go unnoticed
        assert got["heard"] == [spoken, 0.99]


def test_a_second_look_at_a_word_does_not_detect_the_language_again():
    ears = speech.Ears(Fake("whisper"), Fake("omni"))
    assert ears.transcribe(np.ones(SR, np.float32), "hi", "word")["by"] == "omni" and ears.whisper.calls == []


def test_choice_of_recogniser_follows_what_is_installed(monkeypatch):
    have = {"whisper-small"}
    monkeypatch.setattr(speech, "usable", lambda m: m in have)
    monkeypatch.setattr(ctc, "usable", lambda m: m in have)
    monkeypatch.setattr(speech, "require", lambda m: m)
    assert speech.default_transcriber().id == "whisper-small"
    have.add("align-omniasr")
    assert speech.default_transcriber().id == "whisper-small+omniasr-300m"
    assert speech.default_transcriber("small").id == "whisper-small"  # asked for: nothing else
    have.remove("whisper-small")
    assert speech.default_transcriber().id == "omniasr-300m"
    have.clear()
    assert speech.default_transcriber() is None


@pytest.mark.models
@pytest.mark.parametrize("language", ["hi_in", "ar_eg", "en_us"])
def test_real_speech(language, request):
    """Real recordings with known text (FLEURS, CC-BY-4.0). Not in the repository, see docs/RESEARCH.md."""
    folder = request.config.rootpath / ".tools" / "testmedia" / "fleurs" / language
    if not installed("align-omniasr") or not (folder / "rows.json").is_file():
        pytest.skip("needs align-omniasr and FLEURS clips")
    from purecut.core.lexicon import normalise
    from purecut.core.proc import ffmpeg_base, run

    model, right, total = OmniAsr(), 0, 0
    for row in json.loads((folder / "rows.json").read_text(encoding="utf-8"))[:5]:
        raw = run(ffmpeg_base() + ["-i", str(folder / row["f"]), "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"], binary=True).stdout
        text = " ".join(s["text"] for s in model.transcribe(np.frombuffer(raw, np.float32), language[:2])["segments"])
        said, wanted = set(normalise(text).split()), re.sub(r"[^\w\s\u0900-\u097f]", " ", normalise(row["text"])).split()
        right += sum(w in said for w in wanted)
        total += len(wanted)
    assert right / total > 0.6
