"""Turn the descriptions of analyzers/concepts.py and the prompts of analyzers/vision.py into numbers. Only needed after changing them.

    purecut models install siglip2-b16-text clip-vit-b32-text
    python tools/embed_concepts.py
"""

import numpy as np
from tokenizers import Tokenizer

from purecut.analyzers import concepts, vision
from purecut.analyzers.onnx import session
from purecut.core.models import require


def unit(e: np.ndarray) -> np.ndarray:
    return e / np.linalg.norm(e, axis=-1, keepdims=True)


def embed(model: str, phrases: list[str], templates: tuple[str, ...], output: str | None, lower: bool) -> np.ndarray:
    """One vector per phrase: the average over the templates."""
    tok, net = Tokenizer.from_file(str(require(model) / "tokenizer.json")), session(model, "text-full.onnx")
    texts = [t.format(p) for p in phrases for t in templates]
    rows = [net.run([output] if output else None, {"input_ids": np.array([tok.encode(t.lower() if lower else t).ids], np.int64)})[0][0] for t in texts]
    return unit(unit(np.stack(rows)).reshape(len(phrases), len(templates), -1).mean(axis=1))


for file, key, groups, model, templates, output, lower in (
    (concepts.FILE, concepts.key(), concepts.CONCEPTS, "siglip2-b16-text", concepts.TEMPLATES, "pooler_output", True),
    (concepts.ALIKE_FILE, concepts.key(concepts.LOOKALIKES), concepts.LOOKALIKES, "siglip2-b16-text", concepts.TEMPLATES, "pooler_output", True),
    (concepts.CLOTHES_FILE, concepts.key(concepts.CLOTHES), concepts.CLOTHES, "siglip2-b16-text", concepts.TEMPLATES, "pooler_output", True),
    (vision.PROMPT_FILE, vision.prompt_key(), vision.PROMPTS, "clip-vit-b32-text", vision.TEMPLATES, None, False),
):
    phrases = [p for ps in groups.values() for p in ps]
    np.savez_compressed(file, key=key, text=embed(model, phrases, templates, output, lower).astype("<f2"))
    print(f"{len(phrases)} descriptions -> {file.name} ({file.stat().st_size / 1000:.0f} kB)")
