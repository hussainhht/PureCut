"""Shared ONNX Runtime plumbing for the local vision models."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..core.errors import MissingDependency
from ..core.models import require


@lru_cache(maxsize=8)
def session(model_id: str, file: str = "model.onnx", single: bool = False):
    """The loaded model. `single`: one thread per call, for many calls at the same time."""
    path: Path = require(model_id) / file
    try:
        import onnxruntime as ort
    except ImportError:
        raise MissingDependency("onnxruntime is not installed", hint='pip install "purecut[vision]"') from None
    ort.set_default_logger_severity(3)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1 if single else threads()
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")  # idle threads must not starve the speech model
    wanted = os.environ.get("PURECUT_ORT_PROVIDERS", "")
    available = ort.get_available_providers()
    providers = [p for p in wanted.split(",") if p in available] if wanted else [
        p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "DmlExecutionProvider") if p in available
    ]
    return ort.InferenceSession(str(path), opt, providers=[*providers, "CPUExecutionProvider"])


shared = False  # speech and picture models run at the same time: each takes half


def threads() -> int:
    """Threads for one picture model: all physical cores but one, or half of them next to the speech model."""
    return max(1, (cores() + 1) // 2) if shared else cores()


def cores() -> int:
    return max(1, int(os.environ.get("PURECUT_THREADS", 0)) or (os.cpu_count() or 2) // 2 - 1)


def each(model_id: str, inputs: list[dict]) -> list[np.ndarray]:
    """First output for every input. Small models gain little from many threads on one picture, so each picture gets one."""
    whole = session(model_id)
    if len(inputs) < 3 or whole.get_providers() != ["CPUExecutionProvider"]:  # graphics chips take one call at a time
        return [whole.run(None, x)[0] for x in inputs]
    alone = session(model_id, single=True)
    with ThreadPoolExecutor(threads()) as pool:
        return list(pool.map(lambda x: alone.run(None, x)[0], inputs))


def resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    shrink = img.shape[1] > w and img.shape[0] > h
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)
