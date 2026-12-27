"""Interchange tests use no media files or player binaries."""

import pytest

from purecut.adapters.interchange import export_kodi, export_mcf, import_kodi, import_mcf, ranges_to_edl
from purecut.core.edl import require_valid
from purecut.core.errors import UsageError
from purecut.core.media import AudioStream, MediaInfo, VideoStream
from purecut.core.policy import load_policy
from purecut.core.schema import schema_errors

POLICY = load_policy()
HEADER = "WEBVTT MovieContentFilter 1.1.0\n\nNOTE\nSTART 00:00:04.000\nEND 00:01:44.000\n\n"
CUE = "00:00:06.500 --> 00:00:10.000\n"


def info() -> MediaInfo:
    return MediaInfo(
        path="movie.mkv", size=1, mtime_ns=1, fingerprint="f" * 32, container="matroska", duration=600.0, start_time=0.0,
        video=VideoStream(0, "h264", 1920, 1080, "24/1", "yuv420p"),
        audio=[AudioStream(1, 0, "aac", 2, "stereo", 48000)], subtitles=[], attachments=0, chapters=[], sidecars=[], warnings=[],
    )


def test_kodi_round_trip() -> None:
    ranges = import_kodi("\ufeff## skip\n# comment\n\n#24 #48 0\n00:00:03.500 00:00:04 1 # word", fps=24)
    assert ranges == [{"start": 1, "end": 2, "action": "cut"}, {"start": 3.5, "end": 4, "action": "mute"}]
    edl = ranges_to_edl(ranges, info(), POLICY)
    assert not require_valid(edl, info(), POLICY)
    assert all(d["category"] == "imported" and not d["requires_review"] for d in edl["decisions"])
    text, notes = export_kodi(edl)
    assert not notes and import_kodi(text) == ranges


def test_kodi_cut_absorbs_mutes_and_splits_partial_overlaps() -> None:
    edl = ranges_to_edl(import_kodi("6 10 0\n1 14 1\n4 7 0\n5 6 1\n13 15 1"), info(), POLICY)
    assert export_kodi(edl) == ("1.000 4.000 1\n4.000 10.000 0\n10.000 15.000 1\n", [])


def test_kodi_loss_notes_and_active_status() -> None:
    edl = ranges_to_edl(import_kodi("1 4 1\n2 3 0\n5 6 0\n7 8 0\n9 10 0"), info(), POLICY)
    mute, blur, cut, pending, rejected = edl["decisions"]
    mute["actions"][0].update(mode="beep", ranges=[[1.1, 1.5], [3.1, 3.5]])
    mute["actions"].append({"type": "mask_subtitle"})
    blur.update(status="provisional", actions=[{"type": "blur_full"}])
    cut["story"] = {"card": {"text": "Later"}}
    pending["status"], rejected["status"] = "pending", "rejected"
    text, notes = export_kodi(edl)
    assert text == "1.100 1.500 1\n2.000 3.000 0\n3.100 3.500 1\n5.000 6.000 0\n"
    for detail in ("blur", "cut", "beep", "mask", "story card"):
        assert detail in " ".join(notes)
    assert export_kodi(edl, blur="skip")[0] == text.replace("2.000 3.000 0\n", "")
    with pytest.raises(UsageError):
        export_kodi(edl, blur="hide")


@pytest.mark.parametrize("row", ["a b 0", "1 2 4", "1 1", "1 1 0", "5 3 1", "#1 #2 1", "00:60:00 8 0", "-1 2 0", "1 inf 0"])
def test_kodi_errors(row: str) -> None:
    with pytest.raises(UsageError, match="line 3"):
        import_kodi("\n## comment\n" + row)


def test_kodi_markers() -> None:
    with pytest.warns(UserWarning) as caught:
        assert import_kodi("1 2\n2 3 3\n4 4 2") == []
    assert len(caught) == 3


def test_mcf_release() -> None:
    text = HEADER.replace("NOTE", "NOTE\nTITLE Film\nYEAR 1999\n\nNOTE") + CUE + "sex=high=both # comment"
    doc = import_mcf(text.replace("\n", "\r\n"))
    assert not schema_errors("signals", doc)
    assert doc["source"]["start"] == 4 and doc["source"]["end"] == 104
    signal, = doc["signals"]
    assert signal["start"] == 6.5 and signal["end"] == 10 and signal["note"] == "comment"
    aligned, = import_mcf(text, target=(1, 201))["signals"]
    assert (aligned["start"], aligned["end"]) == (6, 13)


def test_mcf_channels_and_unmapped() -> None:
    doc = import_mcf(HEADER + CUE + "sex=medium=audio\nviolence=high=audio\nlanguage=low\nmystery=high=video\nfullNudity=high=video")
    assert not schema_errors("signals", doc)
    assert [(s["label"], s["score"]) for s in doc["signals"]] == [("intimate_audio", 0.75), ("profanity", 0.5), ("nudity", 1)]
    assert all(s["modality"] == "manual" and s["provider"] == "mcf" for s in doc["signals"])
    assert doc["signals"][1]["evidence"]["channel"] == "both"
    notes = " ".join(doc["source"]["notes"])
    assert "violence" in notes and "mystery" in notes


@pytest.mark.parametrize(("name", "expected"), [
    ("sex=high", "explicit_sex"), ("sex=low", "intimacy"), ("kissing=medium", "kissing"),
    ("violence=high", "gore"), ("violence=medium", "combat"), ("blood=low", "blood_mild"),
    ("profanity=low=video", "profanity"), ("swearing=medium=audio", "profanity"),
])
def test_mcf_category(name: str, expected: str) -> None:
    assert import_mcf(HEADER + CUE + name)["signals"][0]["label"] == expected


def test_mcf_round_trip() -> None:
    edl = ranges_to_edl(import_kodi("12 15 1\n5 6 0\n20 23 0\n24 25 0"), info(), POLICY)
    mute, cut, blur, rejected = edl["decisions"]
    mute["category"] = "profanity"
    mute["actions"][0]["ranges"] = [[12.5, 13.5]]
    cut["category"] = "explicit_sex"
    blur.update(category="nudity", actions=[{"type": "blur_full"}])
    rejected.update(category="gore", status="rejected")
    text, notes = export_mcf(edl)
    assert "END 00:10:00.000" in text and "blur" in " ".join(notes)
    doc = import_mcf(text)
    assert not schema_errors("signals", doc)
    assert [(s["start"], s["label"], s["evidence"]["channel"]) for s in doc["signals"]] == [
        (5, "explicit_sex", "both"), (12.5, "profanity", "audio"), (20, "nudity", "video")
    ]


@pytest.mark.parametrize("text", [
    "", "WEBVTT\n", HEADER.replace("01:44", "00:03"), HEADER + CUE, HEADER + "bad\nsex=low",
    HEADER + CUE + "sex=extreme", HEADER + CUE + "sex=high=text", HEADER + CUE.replace("10.000", "05.000") + "sex=low",
])
def test_mcf_errors(text: str) -> None:
    with pytest.raises(UsageError):
        import_mcf(text)
