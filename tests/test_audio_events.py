"""Synthetic sounds only: tones and noise. They check the acoustic rules, not accuracy on real films."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from purecut.analyzers import audio_events as ae
from purecut.core.errors import PureCutError
from purecut.core.media import probe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import audio_events as tool  # noqa: E402

SR = ae.SR


def voice(seconds, f0=260.0, glide=3.0, harmonics=(1.0, 0.5, 0.3, 0.15), level=0.2, vibrato=0.0):
    """A harmonic tone whose pitch rises and falls by `glide` semitones."""
    t = np.arange(round(seconds * SR)) / SR
    semis = glide * np.sin(np.pi * t / seconds) + vibrato * np.sin(2 * np.pi * 5.5 * t)
    phase = 2 * np.pi * np.cumsum(f0 * 2 ** (semis / 12)) / SR
    x = sum(a * np.sin((i + 1) * phase) for i, a in enumerate(harmonics))
    fade = np.minimum(1, np.minimum(t, seconds - t) / 0.03)
    return level * x * fade / sum(harmonics)


def noise(seconds, level=0.2, seed=1):
    return level * np.random.default_rng(seed).standard_normal(round(seconds * SR)) / 3


def quiet(seconds):
    return noise(seconds, 0.001, seed=7)


def series(sound, count=6, gap=0.6, gaps=None):
    parts = [quiet(3)]
    for i in range(count):
        parts += [sound(i), quiet(gaps[i % len(gaps)] if gaps else gap)]
    return np.concatenate(parts + [quiet(3)])


def pcm(x):
    return (np.clip(x, -1, 1) * 32767).astype("<i2")


POSITIVE = {
    "gliding bursts": lambda: series(lambda i: voice(0.6 + 0.05 * i)),
    "uneven rhythm": lambda: series(lambda i: voice(0.4 + 0.1 * (i % 3), f0=220 + 25 * i), gaps=[0.3, 1.4, 0.7]),
    "breathy": lambda: series(lambda i: voice(0.7) + noise(0.7, 0.02, seed=i)),
    "quiet": lambda: series(lambda i: voice(0.6, level=0.02)),
}

NEGATIVE = {
    "silence": lambda: np.zeros(20 * SR),
    "noise bursts": lambda: series(lambda i: noise(0.6, seed=i)),
    "steady hum": lambda: voice(20, f0=110, glide=0),
    "beeps": lambda: series(lambda i: voice(0.5, f0=440, glide=0, harmonics=(1,))),
    "harmonic alarm": lambda: series(lambda i: voice(0.5, f0=400, glide=0)),
    "whistle glides": lambda: series(lambda i: voice(0.6, harmonics=(1,))),
    "stepped melody": lambda: series(lambda i: np.concatenate([voice(0.25, f0, 0) for f0 in (262, 330, 392)])),
    "fast syllables": lambda: series(lambda i: voice(0.14, f0=160 + 15 * (i % 4)), count=30, gap=0.12),
    "drums": lambda: series(lambda i: noise(0.08, seed=i) * np.linspace(1, 0, round(0.08 * SR)), count=30, gap=0.4),
    "siren sweep": lambda: voice(20, f0=500, glide=4, vibrato=0),
    "one isolated cry": lambda: series(lambda i: voice(1.0), count=1),
}

# Sounds that are not what a reviewer looks for and that the rules still cannot tell apart.
CONFOUNDERS = {
    "sob-like": lambda: series(lambda i: voice(0.45, f0=330, glide=-3, vibrato=1.0)),
    "exertion grunts": lambda: series(lambda i: voice(0.3, f0=140, glide=2), gap=0.9),
    "sung phrases with vibrato": lambda: series(lambda i: voice(1.5, f0=300, glide=0.5, vibrato=0.6)),
    "animal calls": lambda: series(lambda i: voice(0.8, f0=520, glide=-5), gap=1.2),
}


@pytest.mark.parametrize("name", POSITIVE)
def test_positive(name):
    got = ae.find(pcm(POSITIVE[name]()))["candidates"]
    assert len(got) == 1
    assert got[0]["status"] == "unreviewed" and got[0]["start"] == pytest.approx(3, abs=0.15)


@pytest.mark.parametrize("name", NEGATIVE)
def test_negative(name):
    assert ae.find(pcm(NEGATIVE[name]()))["candidates"] == []


@pytest.mark.parametrize("name", CONFOUNDERS)
def test_known_confounders_are_listed_not_explained(name):
    got = ae.find(pcm(CONFOUNDERS[name]()))["candidates"]
    assert len(got) == 1 and got[0]["kind"] == "repeated_nonverbal_voice_like_sound"


def test_short_input_and_pitch():
    assert ae.find(np.zeros(100, np.int16))["candidates"] == []
    f = ae.features(pcm(voice(2, f0=200, glide=0)))
    assert np.median(f["f0"]) == pytest.approx(200, rel=0.01)


def test_dialogue_and_context():
    x = pcm(POSITIVE["gliding bursts"]())
    covered = ae.find(x, speech=[(0, 60)])
    assert covered["candidates"] == [] and covered["bursts_set_aside_as_dialogue"] == 6
    got = ae.find(x, speech=[], context=[{"start": 4, "end": 5, "note": "seen: a gym"}, {"start": 50, "end": 51, "note": "no"}])
    assert got["candidates"][0]["context"] == {"dialogue_share": 0.0, "observations": ["seen: a gym"]}
    assert ae.find(x)["candidates"][0]["context"]["dialogue_share"] is None


def test_output_is_not_a_signals_file_and_source_is_untouched(tmp_path, capsys):
    path = tmp_path / "sound.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, SR, 0, "NONE", ""))
        w.writeframes(pcm(POSITIVE["gliding bursts"]()).tobytes())
    before = path.read_bytes()
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:30,000\n[moaning]\n", encoding="utf-8")
    out = tmp_path / "candidates.json"
    assert tool.main([str(path), "--track", "0", "--subtitles", str(srt), "--out", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["review_only"] and "signals" not in doc and "score" not in doc["candidates"][0]
    assert doc["track"]["audio_track"] == 0 and len(doc["candidates"]) == 1
    assert path.read_bytes() == before
    assert tool.main([str(path), "--track", "0", "--out", str(out)]) == 1
    with pytest.raises(SystemExit):
        tool.main([str(path)])
    with pytest.raises(PureCutError):
        ae.review(probe(path), 3)
