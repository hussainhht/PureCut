"""SigLIP 2: how well a picture fits short English descriptions.

The second opinion next to CLIP, trained much later and with a separate yes/no answer for every description, so an
armour or a sword in the picture does not talk the wound away. The descriptions are turned into numbers once, by
`tools/embed_concepts.py`, and shipped with PureCut: only the picture half of the model (186 MB) is needed.
"""

from __future__ import annotations

import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from ..core.errors import PureCutError
from .onnx import each, resize
from .vision import packed

FILE = Path(__file__).with_name("data") / "concepts.npz"
ALIKE_FILE = Path(__file__).with_name("data") / "lookalikes.npz"
CLOTHES_FILE = Path(__file__).with_name("data") / "clothes.npz"
SCALE, BIAS = 112.6689, -16.7717  # learned by the model, read from google/siglip2-base-patch16-224

CONCEPTS: dict[str, tuple[str, ...]] = {
    # --- graphic violence: the act, the wound, what is left ---
    "behead": (
        "a man being beheaded with a sword", "an executioner swinging a sword at the neck of a kneeling man", "a severed head",
        "a headless body", "a person holding a severed head", "a decapitation scene in a movie",
    ),
    "gore": (
        "a bloody open wound", "a mutilated corpse", "dismembered body parts", "a severed arm or leg", "blood spurting out of a neck",
        "a slit throat", "a person with a face covered in blood", "guts spilling out of a body", "a blood soaked dead body",
        "a blade stabbing into a body with blood", "a gory scene in a horror movie",
    ),
    "carcass": ("a dead animal with its belly torn open", "a bloody animal carcass", "a dead animal with blood"),
    "blood": ("blood on the snow", "a pool of blood on the floor", "blood on a blade", "blood on hands"),
    # --- sexual content ---
    "sex": (
        "a couple having sex in bed", "a sex scene in a movie", "a naked man on top of a naked woman", "a man having sex with a woman from behind",
        "a naked couple making love", "people having sex outdoors", "an orgy",
    ),
    "nude": (
        "a topless woman", "a naked woman", "bare breasts", "a naked woman seen from behind", "bare buttocks",
        "a naked man seen from behind", "a naked woman stepping into a bath", "a group of topless women",
    ),
    "undress": ("a woman taking off her dress", "a man undressing a woman", "a woman in a see-through dress"),
    "intimate": ("a couple embracing in bed under the covers", "a man touching a woman's breast", "a woman lying on top of a man in bed"),
    "kiss": ("two people kissing on the lips", "a couple kissing passionately"),
    # --- looks similar and is harmless ---
    "shirtless": (  # every description of a topless woman needs its counterpart here, or men without shirts end up as women
        "a shirtless man", "a bare-chested man", "bare-chested warriors", "a bearded man without a shirt", "a topless man", "a man's bare chest",
        "a young man without a shirt", "a shirtless man with long hair", "a group of shirtless men", "a group of topless men",
        "shirtless men standing next to each other",
    ),
    "fight": ("two men fighting with swords", "a battle scene", "men wrestling", "a man punching another man"),
    "armed": ("a man holding a sword", "soldiers in armor", "a knight on a horse", "a man sharpening a blade", "an archer"),
    "neutral": (
        "a person talking", "two people talking to each other", "a close-up of a face", "a woman in a dress", "a man in a fur cloak",
        "a crowd of people", "a feast in a hall", "a child", "a dog or a wolf", "a horse", "a deer", "a forest in winter", "a snowy landscape",
        "a castle", "a dark room", "a person sleeping", "a person lying in bed", "people dancing", "a person bathing", "a person drinking wine",
        "a bride and a groom", "a person crying", "a person with dirt on the face", "a tree", "the sea at sunset", "a map", "text on a screen",
        "a black screen", "a red cloth", "raw meat", "a statue", "a tattooed man", "a person climbing a wall", "a bird",
    ),
    # --- who it is, for a picture of one person ---
    "man": ("a man", "a young man", "a boy", "an old man", "a bearded man", "a man with long hair"),
    "woman": ("a woman", "a young woman", "a girl", "an old woman", "a woman with long hair"),
}  # fmt: skip
WOUNDS = ("gore", "behead", "carcass", "blood")
# What was taken for a wound and is none. Asked only about the few places where one was found, so more can be added at no cost.
LOOKALIKES: dict[str, tuple[str, ...]] = {
    "alike": (
        "a man with a mechanical eye", "a cyborg with an eye implant", "a man wearing a red eyepiece", "a robot", "a red light", "a red lamp",
        "a model of a human brain", "a plastic anatomical model", "a man being shaved with a razor", "a man with shaving foam on his face",
        "a barber shaving a man", "a person having their hair cut", "a red jacket", "a red scarf", "a leather jacket", "a red flower",
        "food on a plate", "roast meat on a table", "a glass of red wine", "a person eating", "a person with red makeup", "a sweaty face",
        "a man with wet hair", "a man with a beard", "a dirty face", "an old man's face", "rust on metal", "fur", "firelight on a face",
    ),
}  # fmt: skip
# What a person wears. Asked about every person on their own: in the whole picture nobody notices the cloth of one dress.
CLOTHES: dict[str, tuple[str, ...]] = {
    "sheer": (
        "a woman in a see-through dress", "a woman wearing a sheer dress", "a woman in a transparent gown", "a woman in a sheer nightgown",
        "a thin translucent dress that shows the body", "a woman in a wet clinging dress", "breasts visible through a thin dress",
    ),
    "opaque": (
        "a woman in a dress", "a woman in a thick dress", "a woman in an opaque gown", "a woman in a fur coat", "a woman in a cloak",
        "a woman in a long sleeved dress", "a woman in a white dress", "a woman in a silk dress", "a man in a tunic", "a man in armor",
        "a man in a robe", "a man in a coat", "a shirtless man", "a face", "a child",
    ),
}  # fmt: skip
TEMPLATES = ("{}", "this is a photo of {}.", "a scene from a movie showing {}.")


def key(groups: dict[str, tuple[str, ...]] = CONCEPTS) -> str:
    return hashlib.sha256(json.dumps([groups, TEMPLATES], sort_keys=True).encode()).hexdigest()[:16]


def _stored(file: Path, groups: dict[str, tuple[str, ...]]) -> tuple[list[str], np.ndarray]:
    with np.load(file) as z:
        if str(z["key"]) != key(groups):
            raise PureCutError("The descriptions for SigLIP 2 were changed without a new embedding file", hint="python tools/embed_concepts.py")
        e = z["text"].astype(np.float32)
    return [label for label, ps in groups.items() for _ in ps], e / np.linalg.norm(e, axis=1, keepdims=True)


@lru_cache(maxsize=1)
def described() -> tuple[list[str], np.ndarray]:
    """The label of every description, and its embedding."""
    return _stored(FILE, CONCEPTS)


@lru_cache(maxsize=1)
def lookalikes() -> np.ndarray:
    return _stored(ALIKE_FILE, LOOKALIKES)[1]


@lru_cache(maxsize=1)
def clothes() -> tuple[list[str], np.ndarray]:
    return _stored(CLOTHES_FILE, CLOTHES)


def _pictures(rows: Sequence[dict]) -> np.ndarray:
    return np.stack([np.frombuffer(base64.b64decode(r["sig"]), "<f2") for r in rows]).astype(np.float32)


def _fit(rows: Sequence[dict], text: np.ndarray) -> np.ndarray:
    return SCALE * _pictures(rows) @ text.T + BIAS


class ConceptModel:
    id = "siglip2-b16"
    version = 2  # of the stored picture data
    words = property(lambda self: key())  # of the descriptions, for results that already contain scores
    alike_words = property(lambda self: key(LOOKALIKES))

    def scores(self, frames: Sequence[np.ndarray]) -> list[dict]:
        """The picture embedding; labels() turns it into scores."""
        ready = lambda f: {"pixel_values": (resize(f, 224, 224).astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]}  # noqa: E731
        return [packed(y[0], "sig") for y in each(self.id, frames, ready, file="picture.onnx", output="pooler_output")]

    def labels(self, rows: Sequence[dict]) -> list[dict[str, float]]:
        """For every concept the best fit among its descriptions: `c_NAME`, logits of the model."""
        if not rows:
            return []
        names, text = described()
        fit = _fit(rows, text)
        where = {n: [k for k, m in enumerate(names) if m == n] for n in dict.fromkeys(names)}
        return [{f"c_{n}": round(float(row[i].max()), 3) for n, i in where.items()} for row in fit]

    def worn(self, rows: Sequence[dict]) -> list[dict[str, float]]:
        """How well see-through and ordinary clothes fit pictures that scores() has seen, and how much more a woman fits than a man."""
        if not rows:
            return []
        fit, who, (kinds, text), (names, described_) = {}, {}, clothes(), described()
        for n in CLOTHES:
            fit[n] = _fit(rows, text[[k for k, m in enumerate(kinds) if m == n]]).max(axis=1)
        for n in ("woman", "man"):
            who[n] = _fit(rows, described_[[k for k, m in enumerate(names) if m == n]]).max(axis=1)
        return [{"sheer": round(float(s), 3), "opaque": round(float(o), 3), "woman": round(float(w - m), 3)} for s, o, w, m in zip(*fit.values(), *who.values())]

    def prints(self, rows: Sequence[dict]) -> np.ndarray:
        """Pictures that scores() has seen as vectors, one row each, to compare them with each other."""
        return _pictures(rows) if rows else np.zeros((0, 1), np.float32)

    def alike(self, frames: Sequence[np.ndarray]) -> list[float]:
        """How much better the best harmless look-alike fits a picture than the best description of a wound. Above 0: it is rather that."""
        if not len(frames):
            return []
        rows, (names, text) = self.scores(frames), described()
        wound = _fit(rows, text[[k for k, n in enumerate(names) if n in WOUNDS]]).max(axis=1)
        return [round(float(x), 3) for x in _fit(rows, lookalikes()).max(axis=1) - wound]
