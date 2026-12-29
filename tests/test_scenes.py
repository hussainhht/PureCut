"""Shots into scenes, scenes into complete explicit sequences, and what the numbers of the models mean together."""

import base64

import numpy as np
import pytest

from purecut.analyzers import evidence, explicit, scenes
from purecut.analyzers.explicit import Shot, sequences
from purecut.core.policy import load_policy

CUT = load_policy().rule("R1")["thresholds"]["apply"]


def picture(place: int, seed: int) -> str:
    """An embedding as CLIP gives it: mostly the same for every picture, with a part of its own per place."""
    rng = np.random.default_rng(place)
    v = scenes.typical_look() + 0.4 * rng.normal(size=512) / 22 + 0.1 * np.random.default_rng(1000 + seed).normal(size=512) / 22
    return base64.b64encode(v.astype("<f2").tobytes()).decode()


def film(places: str, length: float = 3.0):
    shots = [[k * length, (k + 1) * length] for k in range(len(places))]
    samples = [{"t": k * length + d, "clip": picture(ord(p), 10 * k + n)} for k, p in enumerate(places) for n, d in enumerate((0.5, 1.5, 2.5))]
    return shots, samples


def test_shots_that_alternate_between_two_people_are_one_scene():
    shots, samples = film("aabcbcbcdde")
    assert scenes.scenes(shots, scenes.looks(samples, shots)) == [(0, 1), (2, 7), (8, 9), (10, 10)]


def test_the_same_place_much_later_is_another_scene():
    shots, samples = film("abcdefghijkla")
    assert len(scenes.scenes(shots, scenes.looks(samples, shots))) == 13


def shots(*values, length=3.0):
    return [Shot(k * length, (k + 1) * length, bare, act) for k, (bare, act) in enumerate(values)]


TALK, SEX, CUTAWAY, NUDE = (0.05, 0.05), (0.9, 0.8), (0.1, 0.1), (0.95, 0.15)


def test_a_sequence_goes_from_the_first_to_the_last_explicit_shot_with_the_cutaways():
    film_ = shots(TALK, TALK, SEX, CUTAWAY, SEX, CUTAWAY, SEX, (0.6, 0.35), TALK, TALK)
    (s,) = sequences(film_, [(0, 9)])
    assert (s["start"], s["end"]) == (6.0, 24.0) and s["score"] >= CUT and s["label"] == "explicit_sex"


def test_one_shot_alone_is_never_enough_for_a_cut_and_says_nothing_about_the_others():
    (s,) = sequences(shots(TALK, NUDE, SEX, NUDE, TALK), [(0, 4)])
    assert s["score"] < CUT and (s["start"], s["end"]) == (6.0, 9.0)


def test_a_shot_that_may_show_the_act_is_never_passed_over_in_silence():
    maybe = (0.25, 0.6)  # hardly any skin to see, but more likely than not the act
    (s,) = sequences(shots(TALK, maybe, TALK, TALK), [(0, 3)])
    assert load_policy().rule("R1")["thresholds"]["review"] <= s["score"] < CUT and (s["start"], s["end"]) == (3.0, 6.0)
    assert sequences(shots(TALK, (0.05, 0.5), TALK), [(0, 2)]) == []  # two people who talk in bed
    for a_kiss in ((0.06, 0.8), (0.06, 1.0)):  # dressed: the rule for kisses is enough
        assert all(s["score"] < load_policy().rule("R1")["thresholds"]["review"] for s in sequences(shots(TALK, a_kiss, TALK), [(0, 2)]))


def test_nudity_alone_is_no_explicit_scene_however_long():
    assert sequences(shots(*[NUDE] * 12), [(0, 11)]) == []


def test_context_needs_an_independent_clue_and_never_chains():
    wound = {"label": "gore", "score": 0.9, "start": 0, "end": 3}
    anchor = {"label": "explicit_sex", "score": 0.9, "start": 3, "end": 6}
    naked = {"label": "nudity", "score": 0.9, "start": 3, "end": 6}
    assert explicit.conflicts(shots(TALK, SEX), [(0, 1)], [wound, anchor, naked]) == []
    film_ = shots((0.1, 0.27), SEX)
    (doubt,) = explicit.conflicts(film_, [(0, 1)], [wound, anchor])
    assert (doubt["start"], doubt["end"]) == (0, 3)
    assert not explicit.conflicts(film_, [(0, 1)], [wound, doubt])
    assert not explicit.conflicts(shots((0.1, 0.27), *[TALK] * 5, SEX), [(0, 6)], [wound, dict(anchor, start=18, end=21)])


def test_an_act_without_nudity_is_hidden_and_asked_about_but_not_cut():
    (s,) = sequences(shots(*[(0.1, 0.95)] * 6), [(0, 5)])
    assert load_policy().rule("R1")["thresholds"]["review"] <= s["score"] < CUT


def test_nudity_right_beside_the_act_belongs_to_the_scene_but_not_a_long_conversation_before_it():
    (s,) = sequences(shots(TALK, NUDE, NUDE, SEX, SEX, SEX, NUDE, TALK), [(0, 7)])
    assert (s["start"], s["end"]) == (3.0, 21.0)
    (s,) = sequences(shots(*[NUDE] * 20, SEX, SEX, SEX), [(0, 22)])
    assert 27.0 <= s["start"] <= 33.0 and s["end"] == 69.0


def test_a_bath_is_no_act_and_a_couple_is():
    """Values as SigLIP 2 gives them: a naked person alone fits every sexual description to some degree."""

    def seen(sex, intimacy, *second):
        return {"sex": sex, "intimacy": intimacy, **dict(zip(("c_sex", "c_intimate", "c_nude", "c_undress", "c_shirtless", "c_neutral"), second))}

    couple = seen(0.77, 0.17, -1.0, -1.9, -3.5, -2.4, -4.4, -5.0)
    bath = seen(0.43, 0.01, -4.1, -7.2, 0.2, -6.5, -4.6, -3.3)
    pillow_talk = seen(0.09, 0.42, -4.0, -1.8, -7.8, -7.7, -7.4, -2.8)
    undressing = seen(0.50, 0.12, -5.0, -2.4, -5.9, -3.4, -8.1, -4.3)
    nothing_fits = seen(0.51, 0.08, -4.9, -5.2, -5.3, -5.3, -7.5, -5.7)
    assert evidence.raw_score(couple, "sex") > 0.9
    for other in (bath, pillow_talk, undressing, nothing_fits):
        assert evidence.raw_score(other, "sex") < explicit.CORE
    assert evidence.raw_score(pillow_talk, "sex") >= explicit.EDGE > evidence.raw_score(bath, "sex")  # next to a love scene it belongs to it
    assert evidence.sexual(couple) >= evidence.SEX_LOOK and evidence.sexual(undressing) >= evidence.SEX_LOOK  # worth a close look


def test_a_man_who_is_shaved_is_no_love_scene_but_a_couple_in_bed_is_asked_about():
    names = ("c_kiss", "c_intimate", "c_sex", "c_nude", "c_undress", "c_shirtless", "c_neutral")
    shaved = {"intimacy": 0.54, **dict(zip(names, (-10.0, -7.0, -3.6, -3.6, -6.0, 1.3, -6.1)))}
    in_bed = {"intimacy": 0.51, **dict(zip(names, (-9.3, -1.4, -3.4, -7.2, -8.4, -6.3, -2.6)))}
    rule = evidence.rule("intimacy")
    assert evidence.raw_score(shaved, "intimacy") < rule.look < rule.enter < evidence.raw_score(in_bed, "intimacy")
    assert evidence.raw_score({"intimacy": 0.54}, "intimacy") == 0.54  # without the second model nothing is taken back
    # Both models are only half sure of the couple: that is a question for the owner, never a change on its own.
    r2 = load_policy().rule("R2")
    assert r2["thresholds"]["review"] <= evidence.confidence(rule, [0.55] * 9) < r2["thresholds"]["apply"]


def test_a_conversation_between_two_love_scenes_stays():
    parts = sequences(shots(SEX, SEX, SEX, *[TALK] * 5, SEX, SEX, SEX), [(0, 10)])
    assert [(s["start"], s["end"]) for s in parts] == [(0.0, 9.0), (24.0, 33.0)]


def test_a_clear_scene_is_not_lost_because_of_a_weak_shot_far_behind_it():
    clear, weak = (0.95, 0.98), (0.05, 0.62)  # weak: not clear, but enough to belong to a scene
    (s,) = sequences(shots(TALK, clear, clear, *[TALK] * 5, weak, length=2.0), [(0, 8)])
    assert (s["start"], s["end"]) == (2.0, 6.0) and s["score"] >= CUT
    # Two clear shots with too much between them are two findings, not none.
    parts = sequences([Shot(0, 1, *SEX), Shot(1, 9, *TALK), Shot(9, 10, *SEX)], [(0, 2)])
    assert [(p["start"], p["end"]) for p in parts] == [(0, 1), (9, 10)]


def test_a_doubtful_scene_hides_only_the_shots_with_the_act():
    act = (0.6, 0.6)
    parts = sequences(shots(TALK, act, NUDE, TALK, act, act, TALK), [(0, 6)])
    assert [(p["start"], p["end"]) for p in parts] == [(3.0, 6.0), (12.0, 18.0)] and all(p["score"] < CUT for p in parts)


def test_a_weak_neighbour_of_a_doubtful_scene_keeps_the_blur_on_the_person():
    """Seen in a real film: a person in a thin dress next to one doubtful shot was hidden with the whole picture around them."""
    weak, act = (0.41, 0.39), (0.6, 0.6)
    film_ = shots(TALK, weak, act, TALK, act, TALK)
    ranges_ = lambda **kw: [(s["start"], s["end"]) for s in sequences(film_, [(0, 5)], **kw)]  # noqa: E731
    assert ranges_() == [(3.0, 9.0), (12.0, 15.0)]  # nobody was located: the whole picture stays hidden
    assert ranges_(hidden=[(3.5, 5.0)]) == [(6.0, 9.0), (12.0, 15.0)]
    assert ranges_(hidden=[(3.5, 9.0)]) == [(6.0, 9.0), (12.0, 15.0)]  # a shot that may show the act is hidden whole, whoever was located in it


def test_scenes_are_never_joined_across_a_scene_change():
    assert len(sequences(shots(SEX, SEX, SEX, SEX), [(0, 1), (2, 3)])) == 2


def test_bare_skin_needs_the_careful_model_and_missing_models_change_nothing():
    row = {"nsfw": 0.93}
    assert evidence.raw_score(row, "nudity") == 0.93
    assert evidence.raw_score({**row, "naked": 0.02}, "nudity") < evidence.rule("nudity").stay
    assert evidence.raw_score({**row, "naked": 0.9}, "nudity") >= 0.9
    assert evidence.raw_score({"nsfw": 0.2, "naked": 0.9}, "nudity") >= 0.9  # too dark for the fast one


def test_two_fast_models_or_one_very_sure_one_outvote_the_careful_model_but_only_to_hide():
    nudity, clothes = evidence.rule("nudity"), {"c_shirtless": -7.0, "c_neutral": -5.8}
    far_away = {"nsfw": 0.15, "naked": 0.0, "c_nude": -0.6, "c_shirtless": -4.6, "c_neutral": -4.9}
    in_the_bath = {"nsfw": 0.9, "naked": 0.05, "c_nude": -3.2, **clothes}
    evening_dress = {"nsfw": 0.8, "naked": 0.05, "c_nude": -4.4, **clothes}
    assert evidence.raw_score(far_away, "nudity") >= nudity.enter and evidence.raw_score(in_the_bath, "nudity") >= nudity.enter
    assert evidence.raw_score(evening_dress, "nudity") < nudity.stay
    assert not evidence.certain("nudity", evidence.raw_score(in_the_bath, "nudity"), [0.05])


def test_a_naked_dancer_among_men_without_shirts_is_hidden():
    """A crowd: the careful model sees nothing, and "naked" leads "without a shirt" by little, but fits exceptionally well."""
    nudity = evidence.rule("nudity")
    dancer = {"nsfw": 0.5, "nsfw_person": 0.95, "naked": 0.05, "c_nude": 1.3, "c_shirtless": 0.1, "c_neutral": -3.4}
    a_warrior = {**dancer, "c_nude": -2.1, "c_shirtless": -0.1}
    calm = {**dancer, "nsfw": 0.1, "nsfw_person": 0.1}
    assert nudity.enter < evidence.raw_score(dancer, "nudity") < 0.8  # never enough for a cut
    assert not evidence.certain("nudity", evidence.raw_score(dancer, "nudity"), [0.05])
    assert max(evidence.raw_score(a_warrior, "nudity"), evidence.raw_score(calm, "nudity")) < nudity.stay


def test_a_sword_is_no_wound_and_a_killing_blow_is():
    def seen(gore, combat, *second):
        return {"gore": gore, "combat": combat, **dict(zip(("c_behead", "c_gore", "c_carcass", "c_blood", "c_neutral", "c_armed", "c_fight"), second))}

    archers = seen(0.0, 0.68, -2.0, -5.0, -13.1, -4.6, -5.6, -2.4, -4.3)
    razor = seen(0.27, 0.15, -0.7, -2.4, -10.2, -3.6, -5.2, -4.2, -5.6)  # at a neck, but nobody fights
    blow = seen(0.04, 0.90, -0.5, -5.8, -12.9, -4.3, -6.3, -1.7, -1.9)
    wound = seen(0.88, 0.02, -3.3, -2.9, -6.1, -1.9, -5.0, -9.9, -6.1)
    gore = evidence.rule("gore")
    assert evidence.raw_score(archers, "gore") < gore.look and evidence.raw_score(razor, "gore") < gore.enter
    assert evidence.raw_score(blow, "gore") >= gore.enter and evidence.raw_score(wound, "gore") >= gore.enter
    assert evidence.raw_score({**blow, "combat": 0.1}, "gore") < gore.stay and evidence.raw_score({**wound, "gore": 0.1}, "gore") < gore.stay  # one model alone


MAN = {"c_shirtless": -1.0, "c_nude": -2.4, "c_man": -4.5, "c_woman": -7.0}
WOMAN = {"c_shirtless": -6.3, "c_nude": -3.0, "c_man": -8.0, "c_woman": -6.0}
UNCLEAR = {"c_shirtless": -6.0, "c_nude": -4.8, "c_man": -7.4, "c_woman": -6.7}  # half a shoulder in a close-up


def seen(*people, sex=-9.0):
    """One suspicious spot: what the careful model said (sure that it is nudity), who was in the picture, and the pictures."""
    return [{"medium": 0.9, "high": 0.05, "who": [p]} for p in people] or [{"medium": 0.9, "high": 0.05, "who": []}], [{"sex": 0.7, "c_sex": sex, "c_shirtless": -1.0}] * 3


def test_men_without_shirts_are_not_nudity_but_a_naked_woman_among_them_is():
    assert evidence.shirtless([seen(MAN, MAN), seen(UNCLEAR), seen(MAN), seen()]) == [1, 1, 1, 1]  # the whole scene, also where nobody can be told apart
    assert evidence.shirtless([seen(MAN), seen(UNCLEAR)]) == [0.5, 0.5]  # one vote: hidden, but not cut
    assert evidence.shirtless([seen(UNCLEAR), seen()]) == [0, 0]
    assert evidence.shirtless([seen(MAN, MAN, MAN, MAN), seen(WOMAN)]) == [1, 0]
    assert evidence.shirtless([seen(MAN, MAN, MAN), seen(WOMAN), seen(WOMAN)]) == [0.5, 0, 0]
    assert evidence.shirtless([seen(MAN, MAN, MAN), seen(MAN, sex=-0.5)])[1] == 0  # two men having sex are no men at a well


def test_the_verdict_on_shirtless_men_takes_the_nudity_away():
    (levels, _) = seen(MAN)
    fast = {"nsfw": 0.92}
    assert evidence.raw_score({**fast, "naked": evidence.naked(levels)}, "nudity") > 0.9
    levels[0]["shirtless"] = 0.5
    half = evidence.naked(levels)
    assert evidence.raw_score({**fast, "naked": half}, "nudity") >= evidence.rule("nudity").enter and not evidence.certain("nudity", 0.92, [half])
    levels[0]["shirtless"] = 1.0
    assert evidence.raw_score({**fast, "naked": evidence.naked(levels)}, "nudity") < evidence.rule("nudity").look
