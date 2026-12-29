"""What the numbers of the picture models mean. Every threshold of the visual analysis is in this file.

The models disagree in useful ways: the fast nudity model reacts to all bare skin, CLIP confuses fur and dirt with
wounds, SigLIP 2 knows the difference between a sword and what it does. No single number is trusted: `raw_score` joins
them into one value per label between 0 and 1, where 0.5 means "more likely than not".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Rule:
    label: str
    enter: float  # value that opens a range
    stay: float  # value that keeps it open
    points: tuple[tuple[float, float], ...]  # value -> policy confidence, piecewise linear
    look: float = 0.3  # value in the first pass that is worth a close look
    peak: bool = False  # judge a range by its strongest picture instead of its typical one
    hold: float = 0.0  # seconds without it that are bridged inside one shot: nobody gets dressed that fast


RULES = (
    # One picture is enough: missing nudity is worse than a needless blur.
    Rule("nudity", 0.5, 0.35, ((0.35, 0.3), (0.5, 0.45), (0.7, 0.62), (1.0, 0.97)), look=0.25, peak=True, hold=3.0),
    Rule("kissing", 0.42, 0.3, ((0.3, 0.35), (0.5, 0.5), (0.62, 0.72), (0.85, 0.88), (1.0, 0.92))),
    Rule("intimacy", 0.4, 0.28, ((0.28, 0.3), (0.45, 0.5), (1.0, 0.7)), look=0.28),
    Rule("gore", 0.5, 0.35, ((0.35, 0.3), (0.5, 0.46), (0.65, 0.7), (1.0, 0.95)), look=0.3, peak=True, hold=0.6),
)  # fmt: skip
ALIKE = 0.5  # a harmless look-alike has to fit this much better than a wound to be believed, in the model's own units
SEX_LOOK = 0.3  # `sexual` in the first pass that is worth a close look; the act itself is judged per scene (explicit.py)


AFTER = 1.5  # seconds after a killing blow in which what it left behind stays hidden, unless the picture turns harmless before
LEFT = 0.4  # the score of such a picture: enough to keep a range open, not enough to open one


SHEER_LOOK = -5.5  # how well see-through clothes have to fit a whole picture before the people in it are asked about, one by one


def sheer(worn: dict) -> bool:
    """See-through clothes on one person: the description has to fit well, much better than any ordinary clothes, and a woman.

    Measured on one film of an hour: 7 shots it finds were missed by everything else, and nothing it finds lies outside the scenes
    with such a dress. White, silk and thin dresses fit the description a little, so a small lead means nothing.
    """
    return worn["sheer"] >= -1.5 and worn["sheer"] - worn["opaque"] >= 2.0 and worn["woman"] >= 1.5


SHEER_NEAR = -4.0  # how well see-through clothes have to fit next to a shot where they were seen for sure
SAME_DRESS = 0.7  # likeness of two people in different shots that makes them the same person in the same clothes


def sheer_near(worn: dict) -> bool:
    """The same question close to a shot where the answer was a clear yes. Never asked anywhere else: over a whole film it would find silk and white linen."""
    return worn["sheer"] >= SHEER_NEAR and worn["sheer"] - worn["opaque"] >= 1.5 and worn["woman"] >= 1.0


def clearly_dressed(worn: Sequence[dict], pictures: int = 0) -> bool:
    """See-through clothes on one person who was followed through a shot. With many pictures of them, one lucky one is no proof."""
    clear = sum(sheer(w) for w in worn)
    return clear > 0 and (clear >= 4 or 6 * clear >= max(pictures, len(worn)))


def dressed(track: Sequence[tuple[dict, float]], pictures: int = 0) -> bool:
    """Whether one person, followed through a shot, wears the see-through clothes that were seen in this scene.

    track: for every picture how well clothes fit, and the likeness to the clear findings in other shots. pictures: all of the
    pictures this person could be followed through, if they were only recognised in some. Either the cloth is
    clear on its own, or the person is recognised in half of the pictures and the cloth is in the picture, or the cloth looks
    see-through in half of them. In a real film the same dress scored -2 in one shot and +4 in the next, while the likeness was
    0.71 to 0.97 for the woman who wore it and mostly far below 0.7 for everybody else.
    """
    worn, n = [w for w, _ in track], max(pictures, len(track))
    if clearly_dressed(worn, pictures):
        return True
    known = sum(like >= SAME_DRESS and w["woman"] >= 1.5 for w, like in track)
    if 2 * known >= n and max(w["sheer"] for w in worn) >= SHEER_NEAR:
        return True
    thin = sum(sheer_near(w) for w in worn)
    return thin >= 2 and 2 * thin >= n


def rule(label: str) -> Rule:
    return next(r for r in RULES if r.label == label)


def raw_score(sample: dict, label: str) -> float:
    if sample.get("flat"):
        return 0.0
    if label == "nudity":
        return settle(_skin(sample), sample.get("naked"), sample)
    if label == "sex":
        return _sex(sample)
    if label == "gore":
        return _gore(sample)
    if label == "intimacy":
        return _intimacy(sample)
    return sample.get(label, 0.0)


def _skin(sample: dict) -> float:
    whole = max(sample.get("nsfw", 0.0), sample.get("nsfw_lift", 0.0))
    if sample.get("writing", 0.0) >= 0.6 and whole < 0.85:  # credits, unless the model is very sure
        return sample.get("nsfw_person", 0.0)
    exposed = sample.get("exposed", 0.0)
    return max(whole, sample.get("nsfw_person", 0.0), 0.5 + 0.5 * exposed if exposed else 0.0, _curve(_lead(sample, "c_nude", "c_shirtless", "c_neutral"), 1.0, 0.6))


def settle(fast: float, naked: float | None, sample: dict | None = None) -> float:
    """The fast model proposes, the careful one decides. Without the careful one the fast one stands.

    The careful model overlooks small figures and bodies seen from behind. So its no is not the last word when the fast
    model and SigLIP 2 agree, or when SigLIP 2 alone is very clear. `certain` stays false then: it is hidden, not cut.
    """
    if naked is None:
        return fast
    if naked >= 0.5:
        return max(naked, fast * naked)
    return max(min(fast, 0.2 + 1.2 * naked), _figure(sample or {}))


def _figure(sample: dict) -> float:
    """A naked figure by the votes of the two fast models."""
    if "c_nude" not in sample:
        return 0.0
    lead = _lead(sample, "c_nude", "c_shirtless", "c_neutral")
    whole = max(sample.get("nsfw", 0.0), sample.get("nsfw_lift", 0.0))
    both = np.sqrt(whole * _curve(lead, 2.2, 0.4) * _curve(sample["c_nude"], -4.5, 0.4))
    # Naked people among men without shirts: "naked" leads by less, but fits as well as it hardly ever does.
    crowd = np.sqrt(max(whole, sample.get("nsfw_person", 0.0)) * _curve(lead, 0.7, 0.25) * _curve(sample["c_nude"], 0.5, 0.4))
    return float(max(both, 0.8 * crowd, 0.8 * _curve(lead, 3.0, 0.3) * _curve(sample["c_nude"], -2.5, 0.4)))


def naked(levels: Sequence[dict]) -> float | None:
    """The careful model's verdict on a spot: how likely at least one of its pictures shows nudity."""
    seen = [(r["medium"] + r["high"]) * (1.0 - r.get("shirtless", 0.0)) for r in levels if "high" in r]
    return round(max(seen), 4) if seen else None


def shirtless(scene: Sequence[tuple[Sequence[dict], Sequence[dict]]]) -> list[float]:
    """How sure it is that the bare skin in every spot of a scene belongs to men without a shirt, 0 to 1.

    The nudity models do not know the difference, and one person half in the picture does not show it. So the people of
    the whole scene are asked, each on their own, and only those that fit a description well have a vote. A spot in which
    somebody is clearly naked, or in which the second model sees sex, keeps the verdict it has. scene: (careful looks,
    pictures) for every spot.
    """
    men, bare = [], []
    for levels, pictures in scene:
        people = [{**p, "level": r.get("medium", 0.0) + r.get("high", 0.0)} for r in levels for p in r.get("who", []) if "c_shirtless" in p]
        men.append(sum(p["c_shirtless"] >= -3.0 and _lead(p, "c_shirtless", "c_nude") >= 0.5 and _lead(p, "c_man", "c_woman") >= 1.0 for p in people))
        naked_ = sum(
            (_lead(p, "c_nude", "c_shirtless") >= 1.5 and _lead(p, "c_woman", "c_man") >= 0.7)
            or (p["c_nude"] >= -3.0 and _lead(p, "c_nude", "c_shirtless") >= 0.5 and p["level"] >= 0.3)  # a man's back alone is none
            for p in people
        )
        bare.append(naked_ + (typical([_sex(r) for r in pictures if "c_sex" in r]) >= 0.5))
    votes, against = sum(men), sum(bare)
    sure = 1.0 if votes >= 3 and votes >= 4 * against else 0.5 if votes > against else 0.0
    return [0.0 if against_ else sure for against_ in bare]


def sexual(sample: dict) -> float:
    """Anything that hints at sex, to decide where to look closely: either model is enough."""
    first = _first_sex(sample)
    if "c_sex" not in sample:
        return first
    second = _curve(_lead(sample, "c_sex", "c_shirtless", "c_neutral", "c_fight"), 0.0, 0.8) * _curve(sample["c_sex"], -5.0, 0.4)
    return min(1.0, 0.6 * first + 0.5 * second)


def _sex(sample: dict) -> float:
    """People having sex or touching each other for it. Both models have to see it.

    A naked person alone fits "a couple having sex" quite well, only never as well as "a naked woman". So the act has to
    fit better than plain nudity, undressing and bare chests, and it has to fit at all: in a picture that no description
    fits, one of them is still the best. Embracing in bed or a touched breast
    can belong to a love scene, but does not make one.
    """
    first = _first_sex(sample)
    if "c_sex" not in sample:
        return first
    act_ = max(
        most * _curve(_lead(sample, c, "c_nude", "c_undress", "c_shirtless", "c_neutral", "c_fight"), 0.0, 0.4) * _curve(sample.get(c, -99.0), -3.9, 0.35)
        for c, most in (("c_sex", 1.0), ("c_intimate", 0.45))
    )
    return min(1.3 * first, act_)  # the weaker of the two: two people talking in bed convince only one of them


def _intimacy(sample: dict) -> float:
    """Touching in bed, for CLIP. It takes a man who is washed or shaved for it as well; SigLIP 2 sees a bare chest and nothing else."""
    first = sample.get("intimacy", 0.0)
    if "c_shirtless" not in sample:
        return first
    return first * (1.0 - _curve(_lead(sample, "c_shirtless", "c_kiss", "c_intimate", "c_sex", "c_nude", "c_undress"), 2.5, 0.4))


def _first_sex(sample: dict) -> float:
    return min(1.0, 1.4 * (sample.get("sex", 0.0) + 0.7 * sample.get("intimacy", 0.0) + 0.5 * sample.get("kissing", 0.0)))


def _gore(sample: dict) -> float:
    """Both models have to see it. CLIP alone also takes title sequences and rust for wounds, SigLIP 2 alone brains on a screen or a red coat."""
    first = sample.get("gore", 0.0)
    if "c_gore" not in sample:
        return first
    harmless = ("c_neutral", "c_armed", "c_fight")
    # Better than the harmless descriptions counts only if it fits at all: with every description far off, the order is chance.
    wound = max(_curve(_lead(sample, c, *harmless), 0.3, 0.6) * _curve(sample[c], -4.2, 0.5) for c in ("c_gore", "c_carcass"))
    clear = _curve(sample["c_gore"], -2.2, 0.5)  # its own certainty, whatever else is in the picture
    blood = 0.8 * _curve(_lead(sample, "c_blood", *harmless), 1.5, 0.6)
    seen = float(np.sqrt(first * max(wound, clear, blood)))
    if sample.get("alike", -99.0) >= ALIKE:  # looked at again, it is a red lamp or an implant
        seen = min(seen, 0.3)
    return max(seen, act(sample), LEFT if sample.get("aftermath") else 0.0)


def aftermath(rows: Sequence[dict]) -> list[int]:
    """The pictures of one shot, in order, that show what a killing blow has left: from the last picture of the blow until
    something harmless fits as well as the violence, for AFTER seconds at most. The blow is over then, so nothing else reports it.
    Every blow of the shot counts, not only the last one."""
    out, blow = [], None  # blow: when the last one was seen, as long as what it left may still be in the picture
    for k, r in enumerate(rows):
        if act(r) >= rule("gore").enter:
            blow = r["t"]
            continue
        if blow is None:
            continue
        worst = max(r.get(c, -99.0) for c in ("c_behead", "c_gore", "c_carcass", "c_blood"))
        if r.get("flat") or r["t"] - blow > AFTER or worst < -3.5 or worst - r.get("c_neutral", -99.0) < 0.5:
            blow = None
            continue
        out.append(k)
    return out


def recognised(sample: dict) -> bool:
    """Whether a blurred picture still looks more like a wound than like anything harmless. CLIP sees nothing in it any more, SigLIP 2 does."""
    return not sample.get("flat") and _lead(sample, "c_gore", "c_neutral", "c_armed", "c_fight", "c_shirtless") >= 0.3


def act(sample: dict) -> float:
    """A killing blow. There is no wound to see yet, so CLIP only sees a fight; SigLIP 2 has to be sure that it is more than one.

    A razor or a hand at a neck fits "beheading" too. So a weapon or a fight has to be in the picture as well.
    """
    if "c_behead" not in sample:
        return 0.0
    sure = _curve(sample["c_behead"], -1.2, 0.4) * _curve(_lead(sample, "c_behead", "c_neutral", "c_armed", "c_fight"), 0.0, 0.3)
    weapon = _curve(max(sample.get("c_armed", -99.0), sample.get("c_fight", -99.0)), -2.8, 0.4)
    return float(np.sqrt(sample.get("combat", 0.0) * sure * weapon))


def _lead(sample: dict, concept: str, *others: str) -> float:
    """How much better the concept fits than the best harmless description, in the model's own units."""
    if concept not in sample:
        return -99.0
    return sample[concept] - max(sample.get(o, -99.0) for o in others)


def _curve(x: float, middle: float, width: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip((x - middle) / width, -30, 30))))


def typical(values: Sequence[float]) -> float:
    """The stronger half of the values: a shot counts as what it shows for a good part of the time."""
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    return float(v[: max(1, (len(v) + 1) // 2)].mean()) if len(v) else 0.0


def confidence(rule: Rule, values: Sequence[float]) -> float:
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    if rule.peak:
        raw = float(v[0]) if rule.label == "nudity" or len(v) < 2 else float(v[:2].mean())
    else:
        raw = float(v[: max(2, (len(v) + 1) // 2)].mean())
        if len(v) < 2:
            raw *= 0.85  # one picture of a zero-shot label is weak evidence
    xs, ys = zip(*rule.points)
    return round(float(np.interp(raw, xs, ys)), 3)


def certain(label: str, peak: float, naked_: Sequence[float | None]) -> bool:
    """Sure enough to take a shot out because of it: two different models have to agree."""
    if label != "nudity":
        return False
    seen = [n for n in naked_ if n is not None]
    return bool(seen) and max(seen) >= 0.8 and peak >= 0.8
