"""How long a killing blow stays hidden when one shot shows more than one of them. Only made-up model numbers, no pictures."""

import numpy as np
import pytest

from purecut.analyzers import evidence, visual
from purecut.analyzers.evidence import RULES
from purecut.analyzers.visual import ranges

GORE = next(r for r in RULES if r.label == "gore")
OTHER = {"c_neutral": -5.0, "c_gore": -9.0, "c_carcass": -9.0, "c_blood": -9.0, "c_behead": -9.0, "c_armed": -9.0, "c_fight": -9.0}
BLOW = {**OTHER, "gore": 0.03, "combat": 0.9, "c_behead": 0.6, "c_armed": 0.3}
LEFT = {**OTHER, "gore": 0.1, "combat": 0.6, "c_behead": -1.7, "c_armed": -1.8, "c_fight": -1.8}
CALM = {**OTHER, "gore": 0.05, "c_neutral": -0.5}
STEP = 0.2


def film(*parts, end=10.0):
    """Five pictures a second. parts: (from, to, what is seen); everything else is harmless."""
    return [{"t": round(t, 2), "dt": STEP, **next((what for a, b, what in parts if a - 1e-6 <= t < b - 1e-6), CALM)} for t in np.arange(0.0, end, STEP)]


def hidden(rows, shots):
    visual._aftermath(rows, shots)
    return [(round(a, 2), round(b, 2)) for a, b, _ in ranges(rows, GORE, shots, STEP)]


def test_every_blow_of_a_shot_keeps_what_it_left_hidden():
    """Only the last blow of a shot did: what the first one had left was in full view, because there was a second one later."""
    first = [(1.0, 1.6, BLOW), (1.6, 2.6, LEFT)]
    alone = hidden(film(*first), [[0.0, 10.0]])
    both = hidden(film(*first, (6.0, 6.6, BLOW), (6.6, 7.6, LEFT)), [[0.0, 10.0]])
    assert len(alone) == 1 and alone[0][1] >= 2.6
    assert both == [alone[0], (alone[0][0] + 5.0, alone[0][1] + 5.0)]  # a later blow changes nothing about an earlier one


@pytest.mark.parametrize("second", [3.0, 6.0, 9.0])
def test_a_later_blow_never_uncovers_a_picture(second):
    parts = [(1.0, 1.6, BLOW), (1.6, second, LEFT)]
    before = set(evidence.aftermath(film(*parts)))
    assert before and before <= set(evidence.aftermath(film(*parts, (second, second + 0.4, BLOW))))


def test_the_time_limit_counts_from_the_blow_before_it():
    rows = film((1.0, 1.6, BLOW), (1.6, 6.0, LEFT), (6.0, 6.6, BLOW), (6.6, 10.0, LEFT))
    times = [rows[k]["t"] for k in evidence.aftermath(rows)]
    blows = (1.4, 6.4)
    assert all(any(0 < t - b <= evidence.AFTER + 1e-6 for b in blows) for t in times)
    assert any(t < 6 for t in times) and any(t > 6 for t in times)


def test_harmless_pictures_and_new_shots_still_end_it():
    # harmless in between: what looks similar afterwards is not taken up again before the next blow
    rows = film((1.0, 1.6, BLOW), (1.6, 2.0, LEFT), (2.2, 2.8, LEFT), (6.0, 6.6, BLOW))
    assert [rows[k]["t"] for k in evidence.aftermath(rows)] == [1.6, 1.8]
    ranges_ = hidden(film((1.0, 2.0, BLOW), (2.0, 5.0, LEFT), (6.0, 6.6, BLOW)), [[0.0, 2.0], [2.0, 10.0]])
    assert ranges_[0][1] <= 2.0  # never into the next shot
    assert evidence.aftermath(film((1.0, 5.0, LEFT))) == []  # no blow, nothing left by it


@pytest.mark.parametrize("combat", [0.35, 0.5, 0.9])
def test_what_is_left_never_makes_a_blow_of_one_picture_less_certain(combat):
    """Averaged with it, a short blow fell below the threshold for review, and nothing at all was hidden."""
    blow, scores = {**BLOW, "combat": combat}, []
    for left in (CALM, LEFT):
        rows = film((1.0, 1.2, blow), (1.2, 2.2, left), (6.0, 6.6, BLOW))
        visual._aftermath(rows, [[0.0, 10.0]])
        a, b, _ = ranges(rows, GORE, [[0.0, 10.0]], STEP)[0]
        scores.append(visual._signals(GORE, a, b, rows, [[0.0, 10.0]])[0]["score"])
    assert scores[0] == scores[1] > 0.45
