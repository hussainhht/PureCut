"""Local picture analysis: what is on screen, and where.

Three small models with permissive licences. They are screening tools, not judges: scores feed
the policy thresholds, and anything uncertain is flagged for an agent or a person to look at.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np

from ..core.models import require, usable
from .onnx import each, resize, session, softmax

Frame = np.ndarray  # RGB uint8
Box = tuple[float, float, float, float]  # x, y, w, h as fractions


class FrameModel(Protocol):
    """Contract for any picture model: a name for caching, and a small JSON result per frame.

    `scores` is the expensive part and is stored. An optional `labels` turns a stored result into
    label scores, so thresholds and prompts can change without reading the film again.
    """

    id: str

    def scores(self, frames: Sequence[Frame]) -> list[dict]: ...


def lift(f: Frame) -> Frame | None:
    """Contrast-stretched copy of a dark or washed-out picture, or None when it does not need one.

    Used for detection only. Limits follow PureFrame's preprocess.py (MIT, see THIRD_PARTY_NOTICES).
    """
    small = f[::4, ::4].astype(np.float32)
    gray = small.mean(axis=2)
    colourless = float((small.max(axis=2) - small.min(axis=2)).mean()) <= 12
    if not (gray.mean() < 70 or (colourless and gray.std() < 30)):
        return None
    lo, hi = np.percentile(small, (2, 98))
    if hi - lo < 8:
        return None
    return np.clip((f.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


class NsfwModel:
    """Marqo ViT-tiny: probability that a picture is not safe for work."""

    id = "nsfw-vit-tiny-384"
    version = 2

    def scores(self, frames: Sequence[Frame]) -> list[dict]:
        out: list[dict] = [{} for _ in frames]
        asked = [(row, "nsfw", f) for row, f in zip(out, frames)]
        asked += [(row, "nsfw_lift", b) for row, f in zip(out, frames) if (b := lift(f)) is not None]
        inputs = [{"input": resize(f, 384, 384).astype(np.float32).transpose(2, 0, 1)[None] / 127.5 - 1.0} for *_, f in asked]
        for (row, name, _), y in zip(asked, each(self.id, inputs)):  # the export has a fixed batch size of one
            row[name] = round(float(softmax(y)[0, 0]), 4)
        return out


# Contrastive prompts. A frame's score for a label is its share of the softmax over every prompt,
# so the neutral ones matter as much as the sensitive ones: they are what the frame is instead.
PROMPTS: dict[str, tuple[str, ...]] = {
    "kissing": ("two people kissing on the lips", "a couple kissing passionately", "a close-up of a kiss"),
    "intimacy": ("a couple making out in bed", "two lovers undressing each other", "a couple in bed under the sheets embracing"),
    "sex": ("a sex scene in a movie", "two naked people having sex"),
    "nudity": ("a naked person", "a topless woman", "a nude body"),
    "gore": (
        "a gory wound with exposed flesh", "a mutilated bloody corpse", "a severed limb with blood", "a face covered in blood",
        "blood spraying from a body",
    ),
    "combat": ("people fighting in an action scene", "a sword fight", "a gun fight", "an explosion"),
    "neutral": (
        "a person talking", "two people talking to each other", "a close-up of a face", "two people standing close together",
        "people hugging", "a person smiling", "a group of people", "a person walking outdoors", "a person sleeping in bed",
        "a landscape", "a city street", "a room interior", "a car", "an animal", "food on a table", "a dark empty scene",
        "text on a screen", "a black screen", "a cartoon character", "a person at the beach", "people dancing", "a baby",
        "a red object", "a sunset", "a robot or a cyborg", "a machine", "a person wearing a mask or a helmet",
        "a person with special effects makeup", "a science fiction scene", "a sick person lying in bed", "a hand touching a face",
        "a person holding a weapon", "a person eating or drinking", "film credits", "a wet street at night",
        "a doctor with a patient", "surgery in an operating room", "a painting or a statue in a museum", "athletes doing sports",
        "people in swimsuits by a pool",
    ),
}  # fmt: skip
WRITING = {"text on a screen", "film credits"}  # counted apart: the nudity model stumbles over white text on black
TEMPLATES = ("{}", "a movie still of {}", "a photo of {}")


class ClipModel:
    """CLIP ViT-B/32 zero-shot scores against the prompts above."""

    id = "clip-vit-b32"

    def __init__(self) -> None:
        self.names = ["writing" if p in WRITING else label for label, ps in PROMPTS.items() for p in ps]
        self._text: np.ndarray | None = None

    def _embed_text(self) -> np.ndarray:
        phrases = [p for ps in PROMPTS.values() for p in ps]
        texts = [t.format(p) for p in phrases for t in TEMPLATES]
        cache = require(self.id) / f"text-{hashlib.sha256(json.dumps(texts).encode()).hexdigest()[:12]}.npy"
        if cache.is_file():
            return np.load(cache)
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(require(self.id) / "tokenizer.json"))
        s = session(self.id, "text.onnx")
        rows = [s.run(None, {"input_ids": np.array([tok.encode(t).ids], np.int64)})[0][0] for t in texts]
        e = np.stack(rows)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        e = e.reshape(len(phrases), len(TEMPLATES), -1).mean(axis=1)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        np.save(cache, e)
        return e

    @staticmethod
    def _prepare(f: Frame) -> np.ndarray:
        # Squash to a square instead of cropping: a widescreen crop would hide the sides.
        x = resize(f, 224, 224).astype(np.float32) / 255.0
        mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        return ((x - np.array(mean, np.float32)) / np.array(std, np.float32)).transpose(2, 0, 1)

    def scores(self, frames: Sequence[Frame]) -> list[dict]:
        """The picture embedding itself; labels() turns it into scores."""
        out: list[dict] = []
        for i in range(0, len(frames), 8):
            batch = np.stack([self._prepare(f) for f in frames[i : i + 8]])
            v = session(self.id, "vision.onnx").run(None, {"pixel_values": batch})[0]
            v = v / np.linalg.norm(v, axis=1, keepdims=True)
            out += [{"clip": base64.b64encode(row.astype("<f2").tobytes()).decode()} for row in v]
        return out

    def labels(self, rows: Sequence[dict]) -> list[dict[str, float]]:
        if self._text is None:
            self._text = self._embed_text()
        if not rows:
            return []
        v = np.stack([np.frombuffer(base64.b64decode(r["clip"]), "<f2") for r in rows]).astype(np.float32)
        out = []
        for row in softmax(100.0 * v @ self._text.T):
            d: dict[str, float] = {}
            for label, value in zip(self.names, row):
                d[label] = d.get(label, 0.0) + float(value)
            out.append({k: round(x, 4) for k, x in d.items()})
        return out


def find_people(f: Frame, threshold: float = 0.4) -> list[tuple[float, Box]]:
    """Person boxes from D-FINE nano, best first."""
    x = resize(f, 640, 640).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    logits, boxes = session("dfine-nano").run(None, {"pixel_values": x})
    p = 1.0 / (1.0 + np.exp(-logits[0, :, 0]))
    out: list[tuple[float, Box]] = []
    for k in np.argsort(-p):
        if p[k] < threshold or len(out) == 8:
            break
        cx, cy, w, h = (float(v) for v in boxes[0, k])
        x0, y0, x1, y1 = max(0, cx - w / 2), max(0, cy - h / 2), min(1, cx + w / 2), min(1, cy + h / 2)
        if x1 - x0 > 0.02 and y1 - y0 > 0.02:
            out.append((float(p[k]), (x0, y0, x1 - x0, y1 - y0)))
    return out


def crop(f: Frame, box: Box, margin: float = 0.08) -> Frame:
    h, w = f.shape[:2]
    x0, y0 = int(max(0, (box[0] - margin * box[2]) * w)), int(max(0, (box[1] - margin * box[3]) * h))
    x1, y1 = int(min(w, (box[0] + box[2] * (1 + margin)) * w)), int(min(h, (box[1] + box[3] * (1 + margin)) * h))
    return f[y0 : max(y0 + 8, y1), x0 : max(x0 + 8, x1)]


# --- optional NudeNet: tight boxes on exposed body parts (AGPL-3.0, opt-in) ---

NUDENET_CLASSES = (
    "FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED", "BELLY_COVERED", "FEET_COVERED", "ARMPITS_COVERED",
    "ARMPITS_EXPOSED", "FACE_MALE", "BELLY_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_COVERED", "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)  # fmt: skip
NUDENET_SENSITIVE = {"BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "ANUS_EXPOSED", "MALE_GENITALIA_EXPOSED"}


def find_exposed(f: Frame, threshold: float = 0.3) -> list[tuple[float, Box]]:
    h, w = f.shape[:2]
    side = max(h, w)
    square = np.zeros((side, side, 3), np.uint8)
    square[:h, :w] = f
    x = resize(square, 320, 320).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    s = session("nudenet-320n", "320n.onnx")
    pred = s.run(None, {s.get_inputs()[0].name: x})[0][0].T
    best = pred[:, 4:].argmax(axis=1)
    score = pred[np.arange(len(pred)), 4 + best]
    out: list[tuple[float, Box]] = []
    for k in np.argsort(-score):
        if score[k] < threshold:
            break
        if NUDENET_CLASSES[best[k]] not in NUDENET_SENSITIVE:
            continue
        cx, cy, bw, bh = (float(v) * side / 320 for v in pred[k, :4])
        box = ((cx - bw / 2) / w, (cy - bh / 2) / h, bw / w, bh / h)
        if all(_iou(box, b) < 0.45 for _, b in out):
            out.append((float(score[k]), box))
    return out


def _iou(a: Box, b: Box) -> float:
    from ..editors.tracking import iou

    return iou(a, b)


class PersonNsfwModel:
    """Scores every person separately, so a small figure in a large picture is not averaged away."""

    id = "nsfw-per-person"

    def __init__(self) -> None:
        self.nsfw = NsfwModel()

    def scores(self, frames: Sequence[Frame]) -> list[dict[str, float]]:
        out = []
        for f in frames:
            crops = [crop(f, b) for _, b in find_people(f)]
            out.append({"nsfw_person": max((r["nsfw"] for r in self.nsfw.scores(crops)), default=0.0)})
        return out


@dataclass
class Suite:
    """The picture models in use. Tests and other providers can swap any part."""

    nsfw: FrameModel | None = None
    clip: FrameModel | None = None
    people: Callable[[Frame], list[tuple[float, Box]]] | None = None
    exposed: Callable[[Frame], list[tuple[float, Box]]] | None = None
    thorough: bool = False
    missing: tuple[str, ...] = ()

    @property
    def frame_models(self) -> list[FrameModel]:
        models = [m for m in (self.nsfw, self.clip) if m]
        return [*models, PersonNsfwModel()] if self.thorough and self.nsfw and self.people else models

    @property
    def names(self) -> list[str]:
        extra = [n for n, on in (("dfine-nano", self.people), ("nudenet-320n", self.exposed)) if on]
        return [m.id for m in (self.nsfw, self.clip) if m] + extra


def default_suite(thorough: bool = False) -> Suite:
    ids = ("nsfw-vit-tiny-384", "clip-vit-b32", "dfine-nano")
    return Suite(
        nsfw=NsfwModel() if usable(ids[0]) else None,
        clip=ClipModel() if usable(ids[1]) else None,
        people=find_people if usable(ids[2]) else None,
        exposed=find_exposed if usable("nudenet-320n") else None,
        thorough=thorough,
        missing=tuple(i for i in ids if not usable(i)),
    )
