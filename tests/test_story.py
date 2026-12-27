"""Tests for narrative preservation (story cards): deterministic rules, retry, caching, lifecycle, and live models."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from purecut import story
from purecut.core import models
from purecut.core.lexicon import get_lexicon
from purecut.core.schema import schema_errors
from purecut.core.workspace import Workspace
from purecut.story import LlamaWriter, Scene, StoryResult, available, check_card, parse_output, write_cards


def _scene(lines: list[tuple[str, str, str]], before: list[tuple[str, str, str]] = (), start: float = 10.0, end: float = 25.0) -> Scene:
    return Scene(
        start=start,
        end=end,
        lines=tuple({"id": i, "start": start + n, "end": start + n + 1.5, "text": t, "language": lang} for n, (i, lang, t) in enumerate(lines)),
        before=tuple({"id": i, "start": start - 5 + n, "end": start - 4 + n, "text": t, "language": lang} for n, (i, lang, t) in enumerate(before)),
    )


def _workspace(tmp_path: Path) -> Workspace:
    fake_video = tmp_path / "sample.mp4"
    fake_video.write_bytes(b"0" * 64)
    return Workspace(SimpleNamespace(path=str(fake_video), fingerprint="abcd1234ef567890"), tmp_path / "ws")


class FakeWriter:
    id = "fake-writer"

    def __init__(self, responses: list[str | dict | Exception]):
        self.responses = list(responses)
        self.calls: list[tuple[Scene, tuple[str, ...]]] = []
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited += 1

    def generate(self, scene: Scene, feedback=()):
        self.calls.append((scene, tuple(feedback)))
        nxt = self.responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class FakeChecker:
    id = "fake-checker"

    def __init__(self, responses: list[list[str]] | None = None):
        self.responses = list(responses or [])
        self.calls: list[tuple[list[dict], str]] = []

    def check(self, facts, card_text, scene):
        self.calls.append((list(facts), card_text))
        return self.responses.pop(0) if self.responses else []


# --- deterministic check_card rules ---


def test_check_card_accepts_valid_english_and_none():
    lex = get_lexicon(("en",))
    sc = _scene([
        ("c1", "en", "The harbour gate is guarded tonight, so we move the crates through the old tunnel at dawn."),
        ("c2", "en", "Fine, I will tell Martin to bring the truck to the north road."),
    ])
    card = {
        "start": 10.0,
        "end": 25.0,
        "text": "They planned to move the crates through the old tunnel at dawn while Martin brought the truck.",
        "language": "en",
        "grounded_in": ["c1", "c2"],
    }
    assert check_card(card, sc, lex, 45) == []
    assert check_card({"start": 10.0, "end": 25.0, "none": "Only casual small talk about the weather."}, sc, lex, 45) == []


@pytest.mark.parametrize(
    ("card", "needle"),
    [
        ({"text": "Too short here.", "language": "en", "grounded_in": ["c1"]}, "too short"),
        ({"text": "They planned " + " ".join(["carefully"] * 50) + " to depart.", "language": "en", "grounded_in": ["c1"]}, "too long"),
        ({"text": "They planned to move the crates through the old tunnel at dawn.", "language": "en", "grounded_in": []}, "grounded_in"),
        (
            {"text": "They planned to move the crates through the old tunnel at dawn.", "language": "en", "grounded_in": ["b1"]},
            "outside the removed scene",
        ),
        ({"text": "They planned to move the crates through the old tunnel at dawn.", "language": "fr", "grounded_in": ["c1"]}, "English"),
        ({"text": "They planned to move الصناديق through the old tunnel at dawn.", "language": "en", "grounded_in": ["c1"]}, "non-English"),
        ({"text": 'They planned to "move the crates" through the old tunnel at dawn.', "language": "en", "grounded_in": ["c1"]}, "quotations"),
        ({"text": "Did they plan to move the crates through the old tunnel at dawn?", "language": "en", "grounded_in": ["c1"]}, "questions"),
        ({"text": "They planned to move the fucking crates through the old tunnel at dawn.", "language": "en", "grounded_in": ["c1"]}, "profanity"),
        ({"text": "They lay down in bed and kissed before planning to move the crates.", "language": "en", "grounded_in": ["c1"]}, "forbidden"),
        (
            {"text": "They undressed and revealed their naked body while discussing the tunnel plan.", "language": "en", "grounded_in": ["c1"]},
            "forbidden",
        ),
        ({"text": "On screen the camera showed them planning to move the crates at dawn.", "language": "en", "grounded_in": ["c1"]}, "forbidden"),
        (
            {"text": "In this scene they planned to move the crates through the old tunnel.", "language": "en", "grounded_in": ["c1"]},
            "meta-commentary",
        ),
        (
            {"text": "They probably planned to move the crates through the old tunnel at dawn.", "language": "en", "grounded_in": ["c1"]},
            "meta-commentary",
        ),
        (
            {"text": "We planned to move the crates through the old tunnel before dawn.", "language": "en", "grounded_in": ["c1"]},
            "first- or second-person",
        ),
        (
            {"text": "They move the crates through the old tunnel while Martin brings the truck.", "language": "en", "grounded_in": ["c1"]},
            "past tense",
        ),
        ({"text": "Viktor planned to move the crates through the old tunnel at dawn.", "language": "en", "grounded_in": ["c1"]}, "Viktor"),
        ({"text": "Both", "none": "Cannot have both"}, "both"),
        ({}, "either"),
        ({"none": "no"}, "too short"),
        ({"none": "الطقس بارد فقط"}, "English"),
        ({"none": "Just fucking small talk"}, "profanity"),
    ],
)
def test_check_card_refusals(card, needle):
    lex = get_lexicon(("en",))
    sc = _scene(
        [("c1", "en", "The harbour gate is guarded tonight, so we move the crates through the old tunnel at dawn.")],
        before=[("b1", "en", "Viktor stole the ledger yesterday.")],
    )
    reasons = check_card(card, sc, lex, 45)
    assert reasons and any(needle.lower() in r.lower() for r in reasons), f"Expected {needle!r} in {reasons}"


def test_check_card_matches_arabic_and_hindi_transliterated_names():
    lex = get_lexicon(("en", "ar", "hi"))
    ar_scene = _scene([
        ("a1", "ar", "لازم ننقل الصناديق إلى الميناء قبل الفجر ونبلغ طارق."),
        ("a2", "ar", "نادية استقالت من الشركة وأخذت الملفات."),
    ])
    ar_card = {
        "text": "They planned to warn Tariq before dawn while Nadia resigned and took the files.",
        "language": "en",
        "grounded_in": ["a1", "a2"],
    }
    assert check_card(ar_card, ar_scene, lex, 45) == []

    hi_scene = _scene([
        ("h1", "hi", "राहुल ने कागज़ात नहीं जलाए और सीमा ने चाबी छिपा दी।"),
    ])
    hi_card = {
        "text": "Rahul kept the papers safe while Seema hid the key away.",
        "language": "en",
        "grounded_in": ["h1"],
    }
    assert check_card(hi_card, hi_scene, lex, 45) == []

    invented = {**hi_card, "text": "Omar kept the papers safe while Seema hid the key away."}
    reasons = check_card(invented, hi_scene, lex, 45)
    assert any("Omar" in r for r in reasons)


# --- parsing broken output ---


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        '{"needs_card": "yes"}',
        "[]",
        '{"needs_card": true, "facts": [], "card": "They left at dawn.", "reason": ""}',
        '{"needs_card": true, "facts": [{"fact": "x", "line_ids": ["nope"]}], "card": "They left at dawn.", "reason": ""}',
        '{"needs_card": true, "facts": [{"fact": "x", "line_ids": ["c1"]}], "card": "", "reason": ""}',
        '{"needs_card": true, "facts": ["not a dict"], "card": "They left at dawn.", "reason": ""}',
    ],
)
def test_parse_output_rejects_broken_model_output(raw):
    parsed, reasons = parse_output(raw, {"c1"})
    assert parsed is None and reasons


def test_parse_output_strips_markdown_fences():
    raw = '```json\n{"needs_card": false, "facts": [], "card": "", "reason": "Small talk only."}\n```'
    parsed, reasons = parse_output(raw, {"c1"})
    assert not reasons and parsed and parsed["needs_card"] is False and parsed["reason"] == "Small talk only."


# --- write_cards: empty/short, retry, open, schema, caching ---


def test_empty_or_short_scene_needs_no_model(tmp_path):
    ws = _workspace(tmp_path)
    lex = get_lexicon(("en",))
    writer = FakeWriter([RuntimeError("writer must not be called")])
    checker = FakeChecker()
    scenes = [
        _scene([]),
        _scene([("c1", "en", "Uh, yeah, okay.")]),
    ]
    res = write_cards(scenes, ws, lex, writer=writer, checker=checker)
    assert isinstance(res, StoryResult)
    assert len(res.cards) == 2 and not res.open
    assert all(c["none"] == story.EMPTY_REASON for c in res.cards)
    assert not writer.calls and not checker.calls
    assert schema_errors("signals", {"version": "1.0", "signals": [], "story_cards": res.cards}) == []


def test_retry_then_accept_and_retry_then_open(tmp_path):
    ws = _workspace(tmp_path)
    lex = get_lexicon(("en",))
    sc1 = _scene([("c1", "en", "I hid the ledger behind the loose brick in the cellar before dawn.")], start=10.0, end=20.0)
    sc2 = _scene([("c1", "en", "Meet me at the harbour gate with the spare keys at midnight.")], start=30.0, end=40.0)
    sc3 = _scene([("c1", "en", "I gave the deed to Clara before the trial began yesterday.")], start=50.0, end=60.0)

    # sc1: broken JSON -> retry produces clean card (passes NLI)
    # sc2: forbidden term "kiss" -> retry still fails ("bed") -> open
    # sc3: passes deterministic -> fails NLI -> retry passes deterministic + NLI
    writer = FakeWriter([
        "broken{{{",
        json.dumps({
            "facts": [{"fact": "The ledger was hidden in the cellar.", "line_ids": ["c1"]}],
            "needs_card": True,
            "card": "One speaker revealed the ledger was hidden behind a brick in the cellar.",
            "reason": "Hidden ledger.",
        }),
        json.dumps({
            "facts": [{"fact": "They kissed at the harbour.", "line_ids": ["c1"]}],
            "needs_card": True,
            "card": "They kissed and agreed to meet at the harbour gate at midnight.",
            "reason": "Harbour meeting.",
        }),
        json.dumps({
            "facts": [{"fact": "They lay in bed.", "line_ids": ["c1"]}],
            "needs_card": True,
            "card": "They talked in bed about meeting at the harbour gate at midnight.",
            "reason": "Harbour meeting.",
        }),
        json.dumps({
            "facts": [{"fact": "Clara stole the deed.", "line_ids": ["c1"]}],
            "needs_card": True,
            "card": "Clara stole the deed from the office before the trial began.",
            "reason": "Deed.",
        }),
        json.dumps({
            "facts": [{"fact": "The deed was given to Clara before the trial.", "line_ids": ["c1"]}],
            "needs_card": True,
            "card": "One speaker revealed the deed was given to Clara before the trial.",
            "reason": "Deed.",
        }),
    ])
    checker = FakeChecker([
        [],  # sc1 passes NLI
        ["fact not supported by cited lines ['c1']"],  # sc3 fails NLI first time
        [],  # sc3 passes NLI on retry
    ])

    res = write_cards([sc1, sc2, sc3], ws, lex, writer=writer, checker=checker)
    assert len(res.cards) == 2
    assert res.cards[0]["start"] == 10.0 and res.cards[0]["grounded_in"] == ["c1"]
    assert res.cards[1]["start"] == 50.0 and "Clara" in res.cards[1]["text"]
    assert len(res.open) == 1 and res.open[0][0] == sc2 and "forbidden" in res.open[0][1]
    assert schema_errors("signals", {"version": "1.0", "signals": [], "story_cards": res.cards}) == []
    # Verify feedback was passed on retries
    assert any("valid JSON" in fb for _, fbs in writer.calls for fb in fbs)
    assert any("not supported" in fb for _, fbs in writer.calls for fb in fbs)


def test_caching_reuses_results_and_invalidates_on_change(tmp_path):
    ws = _workspace(tmp_path)
    lex = get_lexicon(("en",))
    sc = _scene([("c1", "en", "We leave for Prague on the midnight train without telling the guard.")])
    good = json.dumps({
        "facts": [{"fact": "They planned to leave for Prague on the midnight train.", "line_ids": ["c1"]}],
        "needs_card": True,
        "card": "They planned to leave for Prague on the midnight train without telling the guard.",
        "reason": "Escape plan.",
    })
    w1 = FakeWriter([good])
    c1 = FakeChecker([[]])
    r1 = write_cards([sc], ws, lex, writer=w1, checker=c1)
    assert len(r1.cards) == 1 and len(w1.calls) == 1 and len(c1.calls) == 1

    # Second run hits cache: neither writer nor checker is called or entered.
    w2 = FakeWriter([RuntimeError("cache miss!")])
    c2 = FakeChecker()
    r2 = write_cards([sc], ws, lex, writer=w2, checker=c2)
    assert r2.cards == r1.cards and not w2.calls and w2.entered == 0 and not c2.calls

    # Changed dialogue line misses cache.
    sc_changed = _scene([("c1", "en", "We leave for Prague on the morning train instead of midnight.")])
    w3 = FakeWriter([good])
    c3 = FakeChecker([[]])
    write_cards([sc_changed], ws, lex, writer=w3, checker=c3)
    assert len(w3.calls) == 1


def test_process_is_stopped_after_error(tmp_path, monkeypatch):
    """If an error happens mid-batch, LlamaWriter reliably terminates its child process."""
    dummy_gguf = tmp_path / "model.gguf"
    dummy_gguf.write_bytes(b"gguf")
    dummy_exe = tmp_path / "llama-server.exe"
    dummy_exe.write_bytes(b"exe")
    monkeypatch.setattr(models, "require", lambda mid: tmp_path)

    lw = LlamaWriter(model_id="story-qwen35-0.8b", exe=dummy_exe)
    # Spawn a real sleeping child process to prove close() terminates it on exception.
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    lw._proc = proc
    lw._port = 12345

    def start_stub():
        pass

    monkeypatch.setattr(lw, "_start_server", start_stub)
    monkeypatch.setattr(lw, "generate", lambda scene, feedback=(): (_ for _ in ()).throw(RuntimeError("boom")))

    sc = _scene([("c1", "en", "The shipment was moved to the north pier before midnight.")])
    with pytest.raises(RuntimeError, match="boom"):
        write_cards([sc], _workspace(tmp_path), get_lexicon(("en",)), writer=lw, checker=FakeChecker())

    deadline = time.monotonic() + 5.0
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.poll() is not None, "child process was not terminated after error"
    assert lw._proc is None


def test_available_without_models_and_auto_prefers_2b(tmp_path, monkeypatch):
    monkeypatch.setenv("PURECUT_HOME", str(tmp_path / "empty_home"))
    monkeypatch.delenv("PURECUT_LLAMA", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    ok, reason = available()
    assert not ok and "purecut models install" in reason

    monkeypatch.setattr(models, "usable", lambda mid: mid in ("story-qwen35-0.8b", "story-qwen35-2b"))
    assert story.pick_writer() == "story-qwen35-2b"
    monkeypatch.setattr(models, "usable", lambda mid: mid == "story-qwen35-0.8b")
    assert story.pick_writer() == "story-qwen35-0.8b"


# --- live model integration test (skipped unless --run-models and models installed) ---


@pytest.mark.models
def test_real_models_on_three_invented_scenes(tmp_path):
    ok, reason = available()
    if not ok:
        pytest.skip(f"story models not installed: {reason}")
    ws = _workspace(tmp_path)
    lex = get_lexicon(("en", "ar", "hi"))
    scenes = [
        _scene([
            ("e1", "en", "The harbour gate is guarded tonight, so we move the crates through the old tunnel at dawn."),
            ("e2", "en", "Fine, I will tell Martin to bring the truck to the north road."),
        ], start=10.0, end=25.0),
        _scene([
            ("s1", "en", "It is freezing in here tonight."),
            ("s2", "en", "Want me to close the window or turn up the heater?"),
            ("s3", "en", "Just close the window, thanks."),
        ], start=40.0, end=52.0),
        _scene([
            ("h1", "hi", "मैंने चाबी पुरानी किताबों के पीछे छिपा दी है।"),
            ("h2", "hi", "कल सुबह छह बजे स्टेशन पर मिलना और किसी को मत बताना।"),
        ], start=70.0, end=85.0),
    ]
    res = write_cards(scenes, ws, lex)
    assert schema_errors("signals", {"version": "1.0", "signals": [], "story_cards": res.cards}) == []
    assert len(res.cards) + len(res.open) == 3

    by_start = {c["start"]: c for c in res.cards}
    # Scene 1 (plan agreed): either a verified grounded English card or safely refused to open (never false 'none' with bad text).
    if 10.0 in by_start and "text" in by_start[10.0]:
        assert check_card(by_start[10.0], scenes[0], lex, 45) == []
    # Scene 2 (small talk only): must NOT emit a plot card.
    assert 40.0 not in by_start or "none" in by_start[40.0]
    # Scene 3 (Hindi): must pass every rule if a card was produced (or safely abstain/open).
    if 70.0 in by_start and "text" in by_start[70.0]:
        assert check_card(by_start[70.0], scenes[2], lex, 45) == []
