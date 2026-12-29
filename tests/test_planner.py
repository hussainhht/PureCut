"""Policy behaviour: what each kind of finding turns into. No media or models needed."""

import copy
import json

import pytest

from purecut.core import edl as edlmod
from purecut.core.errors import InvalidEDL, InvalidPolicy, UsageError
from purecut.core.media import AudioStream, FrameTable, MediaInfo, SubtitleStream, VideoStream
from purecut.core.planner import Context, build_edl
from purecut.core.policy import DEFAULT, load_policy
from purecut.core.resolve import build_plan
from purecut.core.timeline import CardItem, SourceItem, Timeline, merge, subtract

POLICY = load_policy()


def info(duration=600.0):
    return MediaInfo(
        path="C:/x/movie.mkv", size=1, mtime_ns=1, fingerprint="f" * 32, container="matroska", duration=duration, start_time=0.0,
        video=VideoStream(0, "h264", 1920, 1080, "24/1", "yuv420p"),
        audio=[AudioStream(1, 0, "aac", 2, "stereo", 48000), AudioStream(2, 1, "aac", 2, "stereo", 48000, language="ar")],
        subtitles=[SubtitleStream(3, 0, "subrip")], attachments=0, chapters=[], sidecars=[], warnings=[],
    )  # fmt: skip


def frames(duration=600.0):
    import numpy as np
    from fractions import Fraction

    n = round(duration * 24)
    return FrameTable(np.arange(n) / 24, np.arange(n) % 48 == 0, Fraction(24), n / 24)


def sig(label, start, end, score=0.95, modality="visual", **kw):
    return {"id": f"{label}-{start}", "label": label, "start": start, "end": end, "score": score, "modality": modality, "provider": "t", **kw}


def doc(*signals, **kw):
    return {"version": "1.0", "source": {"provider": "t"}, "signals": list(signals), **kw}


def plan(*signals, ctx=None, policy=POLICY, **kw):
    edl = build_edl(info(), policy, [doc(*signals, **kw)], ctx or Context(coverage={"speech": {"status": "done"}}))
    edlmod.require_valid(edl, info(), policy)
    return edl


def types(d):
    return [a["type"] for a in d["actions"]]


BOX = {"keyframes": [{"t": 10, "box": [0.4, 0.4, 0.2, 0.2]}], "tracked": True}


# --- rules ---


def test_r1_explicit_scene_is_removed_and_snapped_to_shots():
    ctx = Context(shots=[(0, 95), (95, 131), (131, 600)], coverage={"speech": {"status": "done"}})
    d = plan(sig("explicit_sex", 98, 128), ctx=ctx)["decisions"][0]
    assert types(d) == ["remove_segment"] and (d["start"], d["end"]) == (95, 131)
    assert d["status"] == "approved" and not d["requires_review"] and d["story"]["impact"] == "none"


def test_r1_lost_dialogue_is_reported_and_never_summarised_by_the_engine():
    ctx = Context(cues=[{"id": "c7", "start": 100, "end": 104, "text": "The money is in Cairo."}], coverage={"speech": {"status": "done"}})
    d = plan(sig("explicit_sex", 98, 128), ctx=ctx)["decisions"][0]
    assert d["requires_review"] and "card" not in d["story"]
    assert d["story"]["dialogue"][0]["text"] == "The money is in Cairo."
    card = {"start": 98, "end": 128, "text": "They agree to meet in Cairo.", "grounded_in": ["c7"]}
    d = plan(sig("explicit_sex", 98, 128), ctx=ctx, story_cards=[card])["decisions"][0]
    assert not d["requires_review"] and d["story"]["card"]["text"].startswith("They agree")
    card.pop("grounded_in")
    d = plan(sig("explicit_sex", 98, 128), ctx=ctx, story_cards=[card])["decisions"][0]
    assert d["requires_review"] and "grounded_in" in d["review"]["reasons"][0]


def test_r1_uncertain_is_hidden_but_not_cut():
    d = plan(sig("explicit_sex", 98, 128, 0.6))["decisions"][0]
    assert types(d) == ["blur_full", "mute_audio"] and d["status"] == "provisional" and d["requires_review"]


def test_injury_between_dismissed_skin_and_intimacy_never_keeps_the_sound_alone():
    from purecut.analyzers.explicit import Shot, conflicts

    spans = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 12)]
    shots = [Shot(a, b, 0.04, 0.01) for a, b in spans]
    found = [sig("nudity", 0, 2, 0.3), sig("gore", 2, 4), sig("gore", 4, 6), sig("explicit_sex", 8, 12)]
    extra = conflicts(shots, [(0, 4)], found)
    assert [(s["start"], s["end"]) for s in extra] == spans[:3]
    ctx = Context(shots=spans, cues=[{"start": 1, "end": 5, "text": "Test line."}], coverage={"speech": {"status": "done"}})
    edl = plan(*found, *extra, ctx=ctx)
    suspect, confirmed = [d for d in edl["decisions"] if d["policy_rule"] == "R1"]
    assert types(suspect) == ["blur_full", "mute_audio"] and suspect["status"] == "provisional"
    assert suspect["requires_review"] and suspect["actions"][1]["audio_tracks"] == "all"
    result = build_plan(edl, info(), frames(), POLICY)
    for track in result.audio_tracks:
        assert not subtract([(0, 6)], [(op.start, op.end) for op in result.audio if op.applies_to(track) and op.mode == "mute" and op.channels == "all"])
    assert result.removed == [(8, 12)] and types(confirmed) == ["remove_segment"]
    assert not conflicts(shots, [(0, 2), (3, 4)], found)
    assert not conflicts(shots, [(0, 4)], found[1:])
    assert not conflicts(shots, [(0, 4)], found[:-1])


def test_provisional_cutaway_cannot_extend_or_promote_a_confirmed_cut():
    weak = sig("explicit_sex", 1, 3, 0.5, evidence={"context_only": True})
    strong = sig("explicit_sex", 3, 5)
    a, b = plan(weak, strong, ctx=Context(shots=[(1, 3), (3, 5)]))["decisions"]
    assert (a["status"], a["end"], b["start"]) == ("provisional", 3, 3)
    assert types(b) == ["remove_segment"]


def test_an_edge_already_covered_by_a_dense_track_does_not_flash_full_frame():
    def track(region, a, b):
        return {**region, "tracked": True, "start": a, "end": b}

    signals = doc(sig("nudity", 9.9, 10), sig("nudity", 10, 11, regions=[{**BOX, "tracked": False}]))
    edl = build_edl(info(), POLICY, [signals], Context(shots=[(9.9, 11)]), track)
    regions = edl["decisions"][0]["actions"][0]["regions"]
    assert len(regions) == 1 and regions[0]["start"] == 9.9
    edl = build_edl(info(), POLICY, [signals], Context(shots=[(9, 10), (10, 11)]), track)
    assert len(edl["decisions"][0]["actions"][0]["regions"]) == 2
    tail = doc(sig("gore", 10, 11, regions=[{**BOX, "tracked": False}]), sig("gore", 11, 11.2))
    d = build_edl(info(), POLICY, [tail], Context(shots=[(9, 13)]), track)["decisions"][0]
    assert d["actions"][0]["regions"][0]["end"] == d["end"] == 11.6


def test_a_finding_too_weak_to_act_on_does_not_hide_the_picture_around_a_person():
    def track(region, a, b):
        return {**region, "tracked": True, "start": a, "end": b}

    def lost(region, a, b):
        return {**track(region, a, b), "lost": [{"start": a, "end": 10.0}]}

    person = sig("nudity", 10, 11, 0.6, regions=[{**BOX, "tracked": False}])

    def regions(first, tracker=track, shots=((9, 12),)):
        edl = build_edl(info(), POLICY, [doc(first, person)], Context(shots=list(shots)), tracker)
        return [r for d in edl["decisions"] for a in d["actions"] for r in a.get("regions", [])]

    def whole(rs):
        return [(r["start"], r["end"]) for r in rs if r["shape"] == "rect"]

    faint = sig("nudity", 9.2, 11, 0.3)
    (only,) = regions(faint)
    assert only["start"] <= 9.2 and not whole([only])  # the person is followed back to where the weak finding begins
    assert whole(regions(faint, lost))  # who cannot be followed is hidden with the whole picture
    assert whole(regions({**faint, "score": 0.5}))  # and so is a finding that counts on its own


def test_a_finding_too_weak_to_act_on_does_not_hide_the_shot_beside_a_real_one():
    real = sig("nudity", 10, 12, 0.6, regions=[BOX])
    signals = doc(sig("nudity", 8, 9.9, 0.3), real)

    def spans(shots):
        edl = build_edl(info(), POLICY, [signals], Context(shots=shots))
        return [(d["start"], d["end"]) for d in edl["decisions"]], [n["kind"] for n in edl["notes"]]

    assert spans([(8, 10), (10, 12)]) == ([(10, 12)], ["below_threshold"])
    ((start, _),), _ = spans([(8, 12)])
    assert start == 8  # in the same shot it may be the same person


def test_a_blur_never_reaches_back_across_a_cut():
    """Seen in a real film: the end of one shot was hidden whole, because the next one began with a person in it."""
    here, there = (sig("nudity", s, e, 0.6, regions=[{**BOX, "tracked": False}]) for s, e in ((8, 9), (10, 12)))
    asked = []

    def track(region, a, b):
        asked.append((a, b))
        return {**region, "tracked": True, "start": a, "end": b}

    build_edl(info(), POLICY, [doc(here, there)], Context(shots=[(7, 10), (10, 13)]), track)
    assert asked[1][0] == 10 and asked[0][1] < 9.5
    asked.clear()
    build_edl(info(), POLICY, [doc(here, there)], Context(shots=[(7, 13)]), track)
    assert asked[1][0] <= 9 and asked[0][1] >= 10  # in one shot it was there all the time


def test_r2_kiss_is_blurred_and_safe_dialogue_kept():
    words = [{"start": 21.0, "end": 21.5}, {"start": 21.6, "end": 22.5}]
    ctx = Context(cues=[{"id": "c1", "start": 21, "end": 22.5, "text": "We leave tomorrow", "words": words}])
    d = plan(sig("kissing", 20, 25, regions=[{**BOX, "keyframes": [{"t": 20, "box": [0.4, 0.4, 0.2, 0.2]}]}]), ctx=ctx)["decisions"][0]
    assert types(d) == ["blur_region", "mute_audio"]
    ranges = d["actions"][1]["ranges"]
    assert all(e <= 21.0 or s >= 22.5 for s, e in ranges) and ranges[0][0] < 20 and ranges[-1][1] > 25


@pytest.mark.parametrize("label,parts", [("intimacy", 3), ("kissing", 4)])
def test_r2_short_pauses_in_a_conversation_stay_unless_there_is_a_kiss(label, parts):
    words = [{"start": a, "end": a + 1.0} for a in (21.0, 22.8, 26.0)]  # pauses of 0.8 and 2.2 s
    ctx = Context(cues=[{"id": "c1", "start": 21, "end": 27, "text": "a b c", "words": words}])
    d = plan(sig(label, 20, 30), ctx=ctx)["decisions"][0]
    assert len(d["actions"][-1]["ranges"]) == parts


def test_r2_without_transcript_mutes_everything():
    d = plan(sig("kissing", 20, 25), ctx=Context())["decisions"][0]
    assert types(d) == ["blur_full", "mute_audio"] and "ranges" not in d["actions"][1]


def test_r2_intimate_sound_never_blurs_the_picture():
    d = plan(sig("intimate_audio", 20, 25, modality="audio"))["decisions"][0]
    assert types(d) == ["mute_audio"]
    d = plan(sig("intimate_audio", 18, 25, modality="audio"), sig("kissing", 20, 22, regions=[BOX]))["decisions"][0]
    assert types(d) == ["blur_region", "mute_audio"] and all(r.get("start", 20) >= 19.7 for r in d["actions"][0]["regions"])


def test_r2_uncertain_is_flagged_and_not_rendered():
    d = plan(sig("kissing", 20, 25, 0.6))["decisions"][0]
    assert d["status"] == "pending" and d["requires_review"]
    p = build_plan(plan(sig("kissing", 20, 25, 0.6)), info(), frames(), POLICY)
    assert not p.blurs and not p.audio


def test_r3_nudity_fails_closed():
    d = plan(sig("nudity", 10, 12, 0.4))["decisions"][0]  # low score: still blurred, flagged
    assert types(d) == ["blur_full"] and d["status"] == "provisional"
    d = plan(sig("nudity", 10, 12, regions=[BOX]))["decisions"][0]
    assert types(d) == ["blur_region"] and d["start"] < 10 and d["end"] > 12
    x, y, w, h = d["actions"][0]["regions"][0]["keyframes"][0]["box"]
    assert w > 0.2 * 1.4 and x < 0.4
    lost = {**BOX, "lost": [{"start": 10.5, "end": 11}]}
    assert plan(sig("nudity", 10, 12, regions=[lost]))["decisions"][0]["requires_review"]


def test_r4_background_without_region_never_blurs_silently():
    d = plan(sig("background_sensitive", 10, 12, 0.9))["decisions"][0]
    assert d["status"] == "pending" and d["requires_review"]
    assert types(plan(sig("background_sensitive", 10, 12, 0.9, regions=[BOX]))["decisions"][0]) == ["blur_region"]


def test_r5_gore_blurred_action_kept():
    edl = plan(sig("gore", 10, 12, 0.9, regions=[BOX]), sig("combat", 30, 60, 0.99), sig("blood_mild", 70, 71, 0.99))
    assert [d["policy_rule"] for d in edl["decisions"]] == ["R5"]
    assert {n["label"] for n in edl["notes"] if n["kind"] == "preserved"} == {"combat", "blood_mild"}


def test_r5_where_nothing_is_left_to_see_there_is_nothing_to_hear_but_words():
    ctx = lambda *cues, status="done": Context(cues=list(cues), coverage={"speech": {"status": status}}, shots=[(0, 10), (10, 14), (14, 60)])  # noqa: E731
    cue = {"id": "c1", "start": 11.0, "end": 12.0, "text": "Behind you!", "track": 0}
    (d,) = plan(sig("gore", 10, 14, 0.9), ctx=ctx())["decisions"]
    assert types(d) == ["blur_full", "mute_audio"] and d["actions"][0]["colour"] < 1 and "ranges" not in d["actions"][1]
    # The words stay, on the track that has them. The other track has none.
    (d,) = plan(sig("gore", 10, 14, 0.9), ctx=ctx(cue))["decisions"]
    ranges = {str(a["audio_tracks"]): a.get("ranges") for a in d["actions"][1:]}
    assert ranges["[0]"] == [[10, 10.88], [12.15, 14]] and set(ranges) == {"[0]", "[1]"}
    # Beside a blurred wound the scene goes on, so its sound does too. Nothing is muted unheard, and one blow does not make a fight stutter.
    for one, how in ((sig("gore", 10, 14, 0.9, regions=[BOX]), {}), (sig("gore", 10, 14, 0.9), {"status": "not_run"}), (sig("gore", 11, 11.2, 0.9), {})):
        (d,) = plan(one, ctx=ctx(**how))["decisions"]
        assert len(types(d)) == 1 and types(d)[0].startswith("blur"), (one, how)


# --- nudity that adds nothing, and story cards ---

SHOTS = [(0, 20), (20, 24), (24, 27), (27, 60)]


def nude(start, end, score=0.95, sure=True, **kw):
    return sig("nudity", start, end, score, evidence={"certain": sure}, regions=[{**BOX, "keyframes": [{"t": start, "box": [0.4, 0.4, 0.2, 0.2]}]}], **kw)


def said(start, end, text="We leave at dawn"):
    return {"id": f"c{start}", "start": start, "end": end, "text": text, "track": 0}


def heard(*cues, status="done"):
    return Context(shots=SHOTS, cues=list(cues), coverage={"speech": {"status": status}})


def test_silent_nude_shots_are_removed_whole():
    edl = plan(nude(20.2, 23.8), nude(24.1, 26.8), ctx=heard())
    (d,) = edl["decisions"]
    assert types(d) == ["remove_segment"] and (d["start"], d["end"]) == (20, 27) and d["status"] == "approved"


@pytest.mark.parametrize("change", ["dialogue", "pause in a conversation", "one model only", "unsure", "short part of the shot", "speech not checked", "fight", "story", "seen by a reviewer"])
def test_nudity_is_blurred_when_the_shot_may_matter(change):
    ctx, extra, kw = heard(), [], {}
    signal = nude(20.2, 23.8)
    if change == "dialogue":
        ctx = heard(said(21, 23))
    elif change == "pause in a conversation":
        ctx = heard(said(17, 19.5), said(24.3, 26))
    elif change == "one model only":
        signal = nude(20.2, 23.8, sure=False)
    elif change == "unsure":
        signal = nude(20.2, 23.8, score=0.8)
    elif change == "short part of the shot":
        signal = nude(20.2, 21.5)
    elif change == "speech not checked":
        ctx = heard(status="not_run")
    elif change == "fight":
        extra = [sig("combat", 21, 22)]
    elif change == "story":
        signal = nude(20.2, 23.8, relevance="story")
    else:
        signal, kw = nude(20.2, 23.8), {"reviewed": [{"start": 20, "end": 24}]}
    (d,) = plan(signal, *extra, ctx=ctx, **kw)["decisions"]
    assert types(d) == ["blur_region"]


def test_reviewer_can_have_a_nude_shot_removed_although_someone_speaks():
    (d,) = plan(nude(20.2, 23.8, sure=False, relevance="none"), ctx=heard(said(21, 23)))["decisions"]
    assert types(d) == ["remove_segment"] and (d["start"], d["end"]) == (20, 24)


def test_long_nude_stretch_is_not_cut_on_nudity_alone():
    ctx = Context(shots=[(0, 20), (20, 80)], coverage={"speech": {"status": "done"}})
    (d,) = plan(nude(20.2, 79), ctx=ctx)["decisions"]
    assert types(d) == ["blur_region"]


def test_part_of_a_finding_outside_the_removed_shot_stays_hidden():
    edl = plan(nude(19.5, 23.9), ctx=Context(shots=SHOTS, cues=[said(10, 19.4)], coverage={"speech": {"status": "done"}}))
    assert [(types(d), d["end"]) for d in edl["decisions"]] == [(["blur_region"], 20), (["remove_segment"], 24)]


def test_gore_is_hidden_for_now_when_uncertain_and_asked_about_without_a_place():
    (d,) = plan(sig("gore", 10, 12, 0.6, regions=[BOX]))["decisions"]
    assert d["status"] == "provisional" and types(d) == ["blur_region"]
    (d,) = plan(sig("gore", 10, 12, 0.6))["decisions"]
    assert d["status"] == "pending" and d["requires_review"]


def test_story_card_time_follows_the_text_and_none_needs_no_card():
    text = "During their conversation, they agreed to keep the discovery a secret and meet again the following morning."
    card = {"start": 20, "end": 27, "text": text, "language": "en", "grounded_in": ["c21"]}
    ctx = heard(said(21, 23), said(24.5, 26))
    (d,) = plan(sig("explicit_sex", 20, 27), ctx=ctx, story_cards=[card])["decisions"]
    assert d["story"]["card"]["seconds"] == pytest.approx(1.8 + len(text) / 15, abs=0.1) and not d["requires_review"]
    (d,) = plan(sig("explicit_sex", 20, 27), ctx=ctx, story_cards=[{"start": 20, "end": 27, "none": "Only greetings are lost"}])["decisions"]
    assert "card" not in d["story"] and not d["requires_review"] and d["status"] == "approved"


def speech(start, end, score=0.97, certainty="strong", track=0, **ev):
    return sig("profanity", start, end, score, "speech", audio_track=track, evidence={"certainty": certainty, "category": "curse", "masked": "f***", **ev})


def test_r6_word_is_censored_and_locked():
    d = plan(speech(10.0, 10.4))["decisions"][0]
    assert types(d) == ["mute_audio", "mask_subtitle"] and d["locked"] and d["status"] == "approved"
    assert 0 < 10.0 - d["start"] <= 0.1 and 0 < d["end"] - 10.4 <= 0.12
    assert d["actions"][0]["audio_tracks"] == [0]


def test_r6_uncertain_is_censored_and_flagged():
    d = plan(speech(10.0, 10.4, 0.5, "unsure"))["decisions"][0]
    assert d["status"] == "provisional" and d["requires_review"] and types(d)[0] == "mute_audio"


def test_r6_auto_mode_and_neighbours():
    fluent = plan(speech(10.0, 10.4, prev_end=9.98, next_start=10.42, edges="forced"))["decisions"][0]
    assert fluent["actions"][0]["mode"] == "beep"
    assert fluent["start"] == 9.96 and fluent["end"] == 10.44  # neighbours stay audible
    rough = plan(speech(10.0, 10.4, prev_end=9.98, next_start=10.42))["decisions"][0]
    assert rough["start"] == 9.98 and 10.44 < rough["end"] <= 10.49  # recognisers are early: keep the end safe
    assert plan(speech(10.0, 10.4, prev_end=9.0, next_start=10.42))["decisions"][0]["actions"][0]["mode"] == "mute"
    assert plan(speech(10.0, 10.4, prev_end=9.0), policy=load_policy(censor_mode="beep"))["decisions"][0]["actions"][0]["mode"] == "beep"


def test_r6_cannot_be_switched_off(tmp_path):
    with pytest.raises(InvalidPolicy):
        load_policy(censor_mode="keep")
    data = json.loads(DEFAULT.read_text(encoding="utf-8"))
    for change in (
        lambda d: d["rules"].pop(),
        lambda d: d["rules"][-1]["actions"].pop(0),
        lambda d: d["rules"][-1]["on_uncertain"].update(mode="flag_only"),
        lambda d: d["rules"][-1]["thresholds"].update(apply=0.99),
        lambda d: d["rules"][-1].update(mandatory=False),
    ):
        bad = copy.deepcopy(data)
        change(bad)
        path = tmp_path / "p.json"
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(InvalidPolicy):
            load_policy(path)
    edl = plan(speech(10.0, 10.4))
    with pytest.raises(UsageError, match="mandatory"):
        edlmod.reject(edl, "d0001", "me", "I like it")
    edl["decisions"][0]["status"] = "rejected"
    with pytest.raises(InvalidEDL):
        edlmod.require_valid(edl, info(), POLICY)


# --- review and uncertainty ---


def test_agent_review_clears_only_unconfirmed_model_findings():
    reviewed = [{"start": 0, "end": 600}]
    edl = plan(sig("nudity", 10, 12), speech(50, 50.4), sig("gore", 80, 82, modality="agent"), reviewed=reviewed)
    by = {d["category"]: d for d in edl["decisions"]}
    assert by["nudity"]["status"] == "rejected" and by["nudity"]["review"]["resolved_by"] == "agent_review"
    assert by["profanity"]["status"] == "approved" and by["gore"]["status"] == "approved"
    assert plan(sig("nudity", 10, 12), reviewed=[{"start": 0, "end": 11}])["decisions"][0]["status"] == "approved"


def test_agent_finding_replaces_the_models_rough_one():
    agent = sig("nudity", 12, 14, modality="agent", regions=[{**BOX, "keyframes": [{"t": 12, "box": [0.4, 0.4, 0.1, 0.1]}]}])
    d = plan(sig("nudity", 10, 20), agent, reviewed=[{"start": 5, "end": 25}])["decisions"]
    assert len(d) == 1 and types(d[0]) == ["blur_region"] and (d[0]["start"], d[0]["end"]) == (11.7, 14.3)


def test_unlocated_part_of_a_group_is_covered_by_a_full_blur():
    d = plan(sig("nudity", 10, 12, regions=[BOX]), sig("nudity", 12, 15))["decisions"][0]
    full = d["actions"][0]["regions"][1]
    assert full["keyframes"][0]["box"] == [0, 0, 1, 1] and full["start"] <= 12 and full["end"] >= 15


def test_weak_findings_leave_a_trace():
    edl = plan(sig("gore", 10, 12, 0.3))
    assert not edl["decisions"] and edl["notes"][0]["kind"] == "below_threshold"


def test_story_budget_flags_large_cuts():
    edl = plan(sig("explicit_sex", 100, 200))
    assert any(n["kind"] == "story_budget" for n in edl["notes"]) and edl["decisions"][0]["requires_review"]


def test_invalid_signals_are_refused():
    with pytest.raises(UsageError):
        plan(sig("dancing", 1, 2))
    with pytest.raises(UsageError):
        plan(sig("gore", 5, 5))
    with pytest.raises(UsageError):
        plan(sig("gore", 5, 6, 1.7))


# --- resolving overlaps ---


def decision(i, s, e, actions, status="approved"):
    return {"id": f"d{i}", "start": s, "end": e, "category": "t", "actions": actions, "confidence": 1, "requires_review": False,
            "status": status, "reason": "t"}  # fmt: skip


def resolve(*ds, duration=600.0):
    edl = edlmod.new_edl(info(duration), POLICY)
    edl["decisions"] = list(ds)
    edlmod.require_valid(edl, info(duration), POLICY)
    return build_plan(edl, info(duration), frames(duration), POLICY)


CUT, MUTE, BEEP = [{"type": "remove_segment"}], [{"type": "mute_audio", "mode": "mute"}], [{"type": "mute_audio", "mode": "beep"}]


def test_overlapping_decisions():
    p = resolve(
        decision(1, 10, 20, CUT),
        decision(2, 18, 25, CUT),
        decision(3, 12, 14, [{"type": "blur_full"}]),
        decision(4, 30, 35, MUTE),
        decision(5, 32, 33, BEEP),
        decision(6, 40, 41, CUT, "rejected"),
        decision(7, 50, 51, CUT, "pending"),
    )
    assert p.removed == [(10, 25)] and not p.blurs
    assert [(a.start, a.end, a.mode, a.tracks) for a in p.audio] == [(30, 35, "mute", (0,)), (30, 35, "mute", (1,))]
    assert {i for c in p.conflicts for i in c["decisions"]} >= {"d1", "d2", "d3", "d5"}


def test_sliver_between_cuts_is_absorbed():
    assert resolve(decision(1, 10, 20, CUT), decision(2, 20.3, 25, CUT)).removed == [(10, 25)]
    assert len(resolve(decision(1, 10, 20, CUT), decision(2, 22, 25, CUT)).removed) == 2


def test_timeline_mapping():
    tl = Timeline([SourceItem(0, 10, 0, 240), CardItem(4, "x", "d1", at=10), SourceItem(20, 30, 480, 720)], 30)
    assert tl.duration == 24 and tl.to_output(5) == 5 and tl.to_output(15) is None and tl.to_output(25) == 19
    assert tl.to_source(12) is None and tl.to_source(19) == 25
    assert tl.map_interval(8, 22) == [(8, 10), (14, 16)]
    assert not tl.is_identity
    assert merge([(3, 4), (1, 2), (1.5, 3)]) == [(1, 4)] and subtract([(0, 10)], [(2, 3), (9, 12)]) == [(0, 2), (3, 9)]


def test_edl_problems_are_all_listed():
    edl = plan(sig("nudity", 10, 12))
    edl["decisions"].append({**copy.deepcopy(edl["decisions"][0]), "start": 700, "end": 690})
    errors, _ = edlmod.check(edl, info(), POLICY)
    assert len(errors) >= 3
    other = info()
    other.fingerprint = "e" * 32
    assert any("different file" in e for e in edlmod.check(plan(sig("nudity", 10, 12)), other, POLICY)[0])


def test_a_detector_blink_within_a_shot_stays_hidden():
    box = [{"keyframes": [{"t": 2.0, "box": [0.4, 0.4, 0.2, 0.2]}]}]
    seen = [sig("nudity", 2.0, 2.5, 0.9, regions=box), sig("nudity", 3.9, 4.4, 0.9, regions=box), sig("nudity", 5.2, 5.6, 0.9, regions=box)]
    spans = []

    def tracker(region, a, b):
        spans.append((round(a, 2), round(b, 2)))
        return {**region, "tracked": True}

    edl = build_edl(info(), POLICY, [doc(*seen)], Context(shots=[(0.0, 5.0), (5.0, 12.0)]), tracker)
    first, second = edl["decisions"]  # the cut at 5.0 separates the third sighting: 0.8 s and another picture
    assert (first["start"], first["end"], second["start"]) == (1.7, 4.7, 5.0)
    assert spans[:2] == [(1.7, 3.9), (2.5, 4.7)]
