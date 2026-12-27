"""Shared ONNX Runtime plumbing for the local vision models."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Condition, Lock
from typing import Callable, Iterable, TypeVar

import cv2
import numpy as np

from ..core.errors import MissingDependency
from ..core.models import require

A, B = TypeVar("A"), TypeVar("B")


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


shared = False  # the speech model runs at the same time: the picture models leave half of the computer to it


def threads() -> int:
    """Threads for one model that works alone: all physical cores but one, or half of them next to the speech model."""
    return max(1, (cores() + 1) // 2) if shared else cores()


def cores() -> int:
    return max(1, int(os.environ.get("PURECUT_THREADS", 0)) or (os.cpu_count() or 2) // 2 - 1)


def workers() -> int:
    """Pictures looked at side by side, one thread each. Two logical processors stay free for everything else."""
    n = max(1, int(os.environ.get("PURECUT_THREADS", 0)) or (os.cpu_count() or 2) - 2)
    return max(1, (n + 1) // 2) if shared else n


class _Gate:
    """Lets `workers()` tasks through at a time. The number changes when the speech model starts or ends."""

    def __init__(self) -> None:
        self.busy, self.change = 0, Condition()

    def __enter__(self) -> None:
        with self.change:
            while self.busy >= workers():
                self.change.wait(1.0)
            self.busy += 1

    def __exit__(self, *_) -> None:
        with self.change:
            self.busy -= 1
            self.change.notify_all()


_gate = _Gate()


@lru_cache(maxsize=1)
def _crew() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max(os.cpu_count() or 1, int(os.environ.get("PURECUT_THREADS", 0))), "pictures")


def together(work: Callable[[A], B], items: Iterable[A]) -> list[B]:
    """`work` for every item, side by side, results in order. The whole program shares one crew, so callers may run side by
    side too. `work` itself must not call this function: the crew would wait for itself."""
    items = list(items)
    if len(items) < 2:
        return [work(x) for x in items]

    def one(x: A) -> B:
        with _gate:
            return work(x)

    return list(_crew().map(one, items))


def each(model_id: str, items: Iterable[A], prepare: Callable[[A], dict] = lambda x: x, *, file: str = "model.onnx", output: str | None = None) -> list[np.ndarray]:
    """First (or named) output for every item. One picture per call and per thread: twice as fast as many threads on one
    picture, and with 8-bit models the pictures of one call would change each other's result."""
    net, wanted = session(model_id, file, single=True), [output] if output else None
    return together(lambda x: call(net, wanted, prepare(x))[0], items)


_graphics = Lock()


def call(net, wanted: list[str] | None, feed: dict) -> list[np.ndarray]:
    if net.get_providers() == ["CPUExecutionProvider"]:
        return net.run(wanted, feed)
    with _graphics:  # graphics chips take one call at a time
        return net.run(wanted, feed)


def resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    shrink = img.shape[1] > w and img.shape[0] > h
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)
