"""Complete explicit scenes: from the first shot that belongs to one to the last.

One shot is weak evidence, and a love scene is never one shot: close-ups, cutaways and the other person listening
score low although they belong to it. So the shots are judged together. An act has to be visible in at least one shot,
shots of the same scene that show it strengthen each other, and nudity close to it in the same scene belongs to it.
Everything between the first and the last of these shots goes as one piece, cut at shot changes. What comes before and
after in the same room, usually a conversation, stays. Nudity without an act is no explicit scene, however much there is:
it has a rule of its own, which keeps the dialogue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

CORE = 0.5  # a shot that shows the act this clearly starts a sequence
EDGE = 0.3  # a neighbour in the same scene with at least this much still belongs to it
NUDE = 0.6  # so does a shot with this much nudity ...
REACH = 30.0  # ... if it is not further than this from a shot with the act
GAP = 10.0  # seconds between two such shots of one scene that are part of the sequence
SHARE = 0.4  # at least this part of a sequence must belong to it on its own
TRUST = 0.6  # what one shot can prove, however clear it looks
SURE = 0.8  # below this it is a suspicion about single shots, not about a scene
DOUBT = 0.4  # a shot with this much is never passed over in silence: hide it and ask ...
SKIN = 0.2  # ... if there is any skin to see. One shot of two dressed people is a kiss, and that has a rule of its own
ASK = 0.5  # the score of such a shot: enough for a question, never for a cut
DRESSED = 0.7  # what can be proven at all when nobody is naked: hide it and ask
CONTEXT_SECONDS = 12.0
SHORT_SHOT = 6.0
ACT_HINT = 0.2  # weak on its own, useful when the same shot was labelled as violence


@dataclass(frozen=True)
class Shot:
    start: float
    end: float
    bare: float  # 0..1: naked bodies
    act: float  # 0..1: sex or foreplay, as the scene models see it

    @property
    def length(self) -> float:
        return self.end - self.start

    @property
    def explicit(self) -> float:
        """The act counts. Naked bodies make it certain, an embrace in a coat is only half of it."""
        return self.act * (0.5 + 0.5 * min(1.0, self.bare / 0.5))


def sequences(shots: Sequence[Shot], scenes: Sequence[tuple[int, int]], hidden: Sequence[tuple[float, float]] = ()) -> list[dict]:
    """Signals for the policy: whole explicit sequences with the probability that they are one.

    hidden: where a naked or barely covered person was located, whom the rule for nudity hides.
    """

    def settled(k: int) -> bool:
        """Too weak to be asked about on its own, and what there is to see is hidden already: a person who undresses is not an act."""
        return shots[k].explicit < DOUBT and any(min(shots[k].end, b) - max(shots[k].start, a) > 0.01 for a, b in hidden)

    out = []
    for first, last in scenes:
        core = [k for k in range(first, last + 1) if shots[k].explicit >= CORE]
        near = [k for k in range(first, last + 1) if shots[k].explicit >= EDGE or (shots[k].bare >= NUDE and any(_apart(shots, k, c) <= REACH for c in core))]
        while near:
            run = [near.pop(0)]
            while near and shots[near[0]].start - shots[run[-1]].end <= GAP:
                run.append(near.pop(0))
            for part in _dense(shots, run, core):
                whole = _sequence(shots, part, [k for k in part if k in core])
                if whole["score"] >= SURE:
                    out.append(whole)
                    continue
                # Not sure enough to take the scene out. Then only the shots with the act are hidden, and the conversation around them stays.
                doubtful = [k for k in part if shots[k].explicit >= EDGE and not settled(k)]
                for i, k in enumerate(doubtful):
                    if i and doubtful[i - 1] == k - 1:
                        out[-1]["end"] = round(shots[k].end, 4)
                        if shots[k].bare >= SKIN:
                            out[-1]["score"] = max(out[-1]["score"], ASK)
                    else:
                        out.append({**whole, "score": max(whole["score"], ASK if shots[k].bare >= SKIN else 0.0), "id": f"v-explicit-{shots[k].start:.2f}", "start": round(shots[k].start, 4), "end": round(shots[k].end, 4)})
        for k in range(first, last + 1):
            if shots[k].explicit >= DOUBT and shots[k].bare >= SKIN and not any(s["start"] < shots[k].end - 0.01 and shots[k].start < s["end"] - 0.01 for s in out):
                out.append({**_sequence(shots, [k], [k]), "score": ASK, "note": "One shot that may show it"})
    return out


def conflicts(shots: Sequence[Shot], scenes: Sequence[tuple[int, int]], signals: Sequence[dict]) -> list[dict]:
    """Flag possible cutaways misread as injuries. Use only independent, original sightings.

    A wound score alone says nothing about intimacy. Require a nearby act in the same
    scene and a second clue within two shots. A dismissed
    skin signal can support a conflict but cannot start one. Never propagate recursively.
    """
    out = []
    for first, last in scenes:
        local = [s for s in signals if s["start"] < shots[last].end and s["end"] > shots[first].start
                 and not s.get("evidence", {}).get("context_only")]
        anchors = [s for s in local if (s["label"] == "explicit_sex" and s["score"] >= ASK)
                   or (s["label"] == "intimacy" and s["score"] >= 0.6)]
        wounds = [s for s in local if s["label"] == "gore" and s["score"] >= DOUBT]
        if not anchors or not wounds:
            continue

        def touches(k, s):
            return min(shots[k].end, s["end"]) - max(shots[k].start, s["start"]) > 0.01

        def clue(k):
            if any(touches(k, s) for s in anchors):
                return False  # the anchor is not a second piece of evidence
            return shots[k].act >= ACT_HINT or any(s["label"] == "nudity" and s["score"] >= EDGE and touches(k, s) for s in local)

        suspects = set()
        for k in range(first, last + 1):
            if shots[k].length > SHORT_SHOT or not any(touches(k, s) for s in wounds):
                continue
            if not any(max(s["start"] - shots[k].end, shots[k].start - s["end"]) <= CONTEXT_SECONDS for s in anchors):
                continue
            # Two adjacent angles can both be misclassified. Include only short supporting
            # shots, never the intervening conversation or the rest of the scene.
            around = range(max(first, k - 2), min(last, k + 2) + 1)
            support = [i for i in around if shots[i].length <= SHORT_SHOT and _apart(shots, i, k) <= 3.0 and clue(i)]
            if support:
                suspects.add(k)
                suspects.update(i for i in support if abs(i - k) <= 1)
        for k in sorted(suspects):
            if any(s["label"] == "explicit_sex" and touches(k, s) for s in anchors):
                continue
            out.append({
                "id": f"v-context-{shots[k].start:.2f}", "label": "explicit_sex", "score": ASK,
                "start": round(shots[k].start, 4), "end": round(shots[k].end, 4),
                "provider": "local-scenes", "modality": "visual", "evidence": {"context_only": True},
                "note": "Possible intimate cutaway. The violence label conflicts with nearby sexual and body cues.",
            })
    return out


def _dense(shots: Sequence[Shot], run: list[int], core: list[int]) -> list[list[int]]:
    """The parts of a run that mostly consist of shots that belong to it. A clear shot is never lost, only what lies around it."""
    sure = [k for k in run if k in core]
    if len(sure) < 2:
        return [sure] if sure else []  # one shot speaks for itself only: naked people around it are hidden as such, and what they say stays
    if sum(shots[k].length for k in run) >= SHARE * (shots[run[-1]].end - shots[run[0]].start):
        return [run]
    if run[0] != sure[0] or run[-1] != sure[-1]:
        return _dense(shots, [k for k in run if sure[0] <= k <= sure[-1]], core)
    cut = max(range(1, len(run)), key=lambda i: shots[run[i]].start - shots[run[i - 1]].end)
    return [*_dense(shots, run[:cut], core), *_dense(shots, run[cut:], core)]


def _apart(shots: Sequence[Shot], k: int, c: int) -> float:
    return max(shots[k].start - shots[c].end, shots[c].start - shots[k].end, 0.0)


def _sequence(shots: Sequence[Shot], run: list[int], core: list[int]) -> dict:
    a, b = run[0], run[-1]
    total = shots[b].end - shots[a].start
    seen = sum(shots[k].length for k in run)
    doubt = 1.0
    for k in core:
        doubt *= 1.0 - TRUST * shots[k].explicit * min(1.0, shots[k].length / 1.5)
    peak = max(shots[k].explicit for k in core)
    most = 0.98 if any(shots[k].bare >= EDGE for k in run) else DRESSED
    return {
        "id": f"v-explicit-{shots[a].start:.2f}", "label": "explicit_sex", "start": round(shots[a].start, 4), "end": round(shots[b].end, 4),
        "score": round(min(most, 1.0 - doubt), 3), "modality": "visual", "provider": "local-scenes",
        "evidence": {"shots": b - a + 1, "explicit_shots": len(core), "peak": round(peak, 3), "share": round(seen / total, 3)},
        "note": f"{len(core)} of {b - a + 1} shots of one scene look explicit",
    }  # fmt: skip
