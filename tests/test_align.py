import base64
import json
import subprocess
import sys

import numpy as np
import pytest

from purecut.analyzers.align import Aligner, _ANY, _edges, _normalize, _viterbi, default_aligner


def _logp(*path: int) -> np.ndarray:
    """Make the given frame labels overwhelmingly likely, with 0 denoting blank."""
    probs = np.full((len(path), 5), 0.01)
    probs[np.arange(len(path)), path] = 0.96
    return np.log(probs)


def test_path_with_blanks_and_adjacent_labels():
    spans = _viterbi(_logp(0, 1, 1, 2, 0, 0, 3, 0), [1, 2, 3])
    assert spans is not None
    np.testing.assert_allclose(spans, [(1, 3, 0.96), (3, 4, 0.96), (6, 7, 0.96)])


def test_repeated_letter_requires_a_blank():
    spans = _viterbi(_logp(1, 0, 1), [1, 1])
    assert spans is not None
    assert [(a, b) for a, b, _ in spans] == [(0, 1), (2, 3)]
    assert _viterbi(_logp(1, 1), [1, 1]) is None


def test_wildcard_absorbs_unknown_word_without_confidence():
    spans = _viterbi(_logp(1, 4, 2, 0, 3, 4, 1), [1, 4, _ANY, 4, 1])
    assert spans is not None
    assert spans[2] == (2, 5, 0.0)
    assert spans[-1][:2] == (6, 7)


def test_no_path():
    assert _viterbi(_logp(1), []) is None
    assert _viterbi(_logp(), [1]) is None
    assert _viterbi(_logp(1), [1, 2]) is None
    assert _viterbi(np.array([[0.0, -np.inf]]), [1]) is None


def test_script_and_punctuation():
    assert _normalize("‘Don’t!’") == "don't"
    assert _normalize("إِلَـى، الْمَدْرَسَةِ") == "اليالمدرسه"
    assert _normalize("1988") == _normalize("١٩٨٨") == _normalize("世界") == ""


def test_edges_split_short_blanks_and_bound_long_pauses():
    a, b, c = _edges([(0, 4, 1.0), (8, 12, 1.0), (70, 75, 0.5)], 1.5)
    assert a[0] == 0
    assert a[1] == b[0]
    assert b[1] < 0.5 < 1.2 < c[0]
    assert c[1] == 1.5


def test_no_download(monkeypatch, tmp_path):
    monkeypatch.setenv("PURECUT_HOME", str(tmp_path))
    assert default_aligner("en") is None
    assert default_aligner("ar") is None
    assert default_aligner("fr") is None
    assert not list(tmp_path.iterdir())


def test_word_scores_and_abstention():
    class FakeAligner(Aligner):
        def __init__(self):
            self.id = "align-wav2vec2"
            self._vocab = {"a": 1, "b": 2, " ": 4}

        def emissions(self, pcm: np.ndarray, merge: bool = True) -> np.ndarray:
            return _logp(1, 4, 3, 0, 3, 4, 2)

    aligner = FakeAligner()
    pcm = np.linspace(-1, 1, 3200, dtype=np.float32)
    result = aligner.align(pcm, ["A", "42", "B!"], "en-US")
    assert result is not None
    np.testing.assert_allclose([p for _, _, p in result], [0.96, 0, 0.96])
    assert aligner.align(pcm, ["ba"], "en") is None
    assert aligner.align(pcm, ["42"], "en") is None
    assert aligner.align(pcm, ["a"], "ar") is None
    assert aligner.align(pcm[:320], ["a"], "en") is None
    assert aligner.align(np.zeros_like(pcm), ["a"], "en") is None


@pytest.mark.models
@pytest.mark.skipif(sys.platform != "win32", reason="uses Windows SAPI speech and word events")
def test_sapi_starts():
    aligner = default_aligner("en")
    if aligner is None:
        pytest.skip("needs a local CTC aligner")
    script = """
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Speech
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $voice = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -eq 'en-US' } | Select-Object -First 1
    if (!$voice) { exit 0 }
    $s.SelectVoice($voice.VoiceInfo.Name)
    $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
    $ms = New-Object System.IO.MemoryStream
    $s.SetOutputToAudioStream($ms, $fmt)
    Register-ObjectEvent -InputObject $s -EventName SpeakProgress -SourceIdentifier words
    $s.Speak('Look at the clock and tell me what the hell happened.')
    $s.SetOutputToNull()
    $marks = @(Get-Event -SourceIdentifier words | ForEach-Object {
        [pscustomobject]@{ w=$_.SourceEventArgs.Text; t=$_.SourceEventArgs.AudioPosition.TotalSeconds }
    })
    Unregister-Event -SourceIdentifier words
    [pscustomobject]@{ marks=$marks; data=[Convert]::ToBase64String($ms.ToArray()) } | ConvertTo-Json -Compress
    $s.Dispose()
    $ms.Dispose()
    """
    output = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", script], timeout=20)
    if not output:
        pytest.skip("no US English SAPI voice")
    sample = json.loads(output)
    marks = sorted(sample["marks"], key=lambda m: m["t"])
    pcm = np.frombuffer(base64.b64decode(sample["data"]), dtype="<i2").astype(np.float32) / 32768
    result = aligner.align(pcm, [m["w"] for m in marks], "en")
    assert result is not None and len(result) == len(marks) == 11
    assert all(0 <= a < b <= len(pcm) / 16000 and 0 <= p <= 1 for a, b, p in result)
    assert all(left[1] <= right[0] for left, right in zip(result, result[1:]))
    errors = [abs(a - m["t"]) for (a, _, _), m in zip(result, marks)]
    assert np.median(errors) < 0.040
    assert np.percentile(errors, 95) < 0.080
