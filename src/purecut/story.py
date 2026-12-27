"""Narrative preservation: neutral English text cards for dialogue lost in removed scenes.

NLI gate (mDeBERTa-v3-base-mnli-xnli int8, ent>=0.35, con<=0.25, ent/(ent+con)>=0.85):
EN 14/15 TP 0/15 FP, AR 7/8 TP 0/8 FP, HI 4/8 TP 0/8 FP (overall 25/31 TP, 0/31 FP on 62 invented pairs).
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .analyzers.onnx import threads
from .core import models
from .core.errors import MissingDependency, ProcessFailed, PureCutError
from .core.lexicon import Lexicon
from .core.proc import Progress, _flags, no_progress, run
from .story_check import CHECKER_MODEL, NliChecker, check_card, meaningful_word_count

STORY_VERSION = 1
MIN_MEANINGFUL_WORDS = 3
EMPTY_REASON = "Nobody says anything in the removed scene"
DEFAULT_CTX = 2048
MAX_TOKENS = 220

# Better writer is picked automatically if installed; default writer stays <= 600 MB.
WRITER_MODELS = ("story-qwen35-2b", "story-qwen35-0.8b")

# Pinned llama.cpp b13729 server archives registered in core/models.py.
LLAMA_RUNNERS: dict[tuple[str, str], str] = {
    ("win32", "x86_64"): "llama-cpp-win-x64",
    ("darwin", "arm64"): "llama-cpp-macos-arm64",
    ("linux", "x86_64"): "llama-cpp-linux-x64",
}

_SYSTEM_PROMPT = (
    "You write a short, neutral, family-friendly English story card for dialogue spoken in a removed film scene, "
    "or decide that no card is needed.\n\n"
    "Step 1 - facts: From REMOVED LINES only, list 1 to 3 short literal plot facts written in English "
    "(plans, agreements, warnings, secrets, promises, hidden items, meetings, betrayals, identity reveals), "
    "each citing the exact supporting line_ids. Translate Arabic or Hindi accurately into English.\n"
    "Leave facts as [] if the removed lines are ONLY:\n"
    "- small talk (weather, temperature, food, drinks, greetings, tiredness, polite requests),\n"
    "- romantic, affectionate, flirting, or explicit talk (kissing, touching, undressing, lying down, bodies, beds),\n"
    "- unclear or meaningless speech.\n\n"
    "Step 2 - needs_card: true if facts is non-empty, false if facts is [].\n"
    "Step 3 - card: If needs_card is true, write ONE neutral third-person past-tense English sentence of 8 to 30 words "
    "using ONLY those facts. Never use 'I', 'we', 'you', or 'the character'. If needs_card is false, set card to \"\".\n"
    "Step 4 - reason: Brief English reason why a card is or is not needed.\n\n"
    "Hard rules:\n"
    "- Never mention or hint at sex, nudity, bodies, beds, kissing, undressing, or what the picture showed.\n"
    "- No quotations, no questions, no opinions, no 'in this scene', no profanity.\n"
    "- Never invent names: use a name only if it appears in REMOVED LINES, otherwise use 'he', 'she', or 'they'.\n"
    "- Earlier context lines were already seen by the viewer: use them only to resolve pronouns, NEVER report them as lost.\n"
    "- When in doubt, set facts to [] and needs_card to false."
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True)
class Scene:
    """One removed range and the dialogue spoken inside it."""

    start: float
    end: float
    lines: tuple[dict, ...]  # {"id","start","end","text","language"} in order
    before: tuple[dict, ...] = ()  # up to 4 lines just before the cut, context only
    kind: str = "explicit"


@dataclass(frozen=True)
class StoryResult:
    """Validated story_cards entries ready for a signals document, plus scenes that stayed open."""

    cards: list[dict]
    open: list[tuple[Scene, str]]


# --- availability and model selection ---


def _platform_runner_id() -> str | None:
    arch = platform.machine().lower()
    norm = "x86_64" if arch in ("amd64", "x86_64", "x64") else ("arm64" if arch in ("arm64", "aarch64") else arch)
    return LLAMA_RUNNERS.get((sys.platform, norm))


def find_llama() -> Path | None:
    """Locate llama-server (or llama-cli via PURECUT_LLAMA), preferring env override then installed model."""
    override = os.environ.get("PURECUT_LLAMA", "").strip()
    if override:
        p = Path(override)
        return p if p.is_file() else None
    rid = _platform_runner_id()
    if rid and models.usable(rid):
        exe = models.model_dir(rid) / models.get(rid).files[0].name
        if exe.is_file():
            return exe
    found = shutil.which("llama-server")
    return Path(found) if found else None


def pick_writer() -> str | None:
    """Best installed story writer model id, preferring Qwen3.5-2B when present."""
    for mid in WRITER_MODELS:
        if models.usable(mid):
            return mid
    return None


def available() -> tuple[bool, str]:
    """Whether local story-card generation can run, and a plain-language reason if not."""
    missing_ids: list[str] = []
    notes: list[str] = []
    if find_llama() is None:
        rid = _platform_runner_id()
        if rid:
            missing_ids.append(rid)
        else:
            notes.append("no prebuilt llama.cpp binary for this platform (set PURECUT_LLAMA to llama-server or llama-cli)")
    if pick_writer() is None:
        missing_ids.append(WRITER_MODELS[-1])
    if not models.usable(CHECKER_MODEL):
        missing_ids.append(CHECKER_MODEL)
    if not missing_ids and not notes:
        return True, ""
    parts = list(notes)
    if missing_ids:
        parts.append(f"install optional story models: purecut models install {' '.join(missing_ids)}")
    return False, "; ".join(parts)


# --- JSON schema, prompt, and output parsing ---


def _response_schema(line_ids: Sequence[str]) -> dict:
    return {
        "type": "object",
        "required": ["facts", "needs_card", "card", "reason"],
        "additionalProperties": False,
        "properties": {
            "facts": {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "required": ["fact", "line_ids"],
                    "additionalProperties": False,
                    "properties": {
                        "fact": {"type": "string"},
                        "line_ids": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 4,
                            "items": {"type": "string", "enum": list(line_ids)},
                        },
                    },
                },
            },
            "needs_card": {"type": "boolean"},
            "card": {"type": "string"},
            "reason": {"type": "string"},
        },
    }


def _scene_prompt(scene: Scene, feedback: Sequence[str] = ()) -> str:
    parts: list[str] = []
    if scene.before:
        parts.append("Earlier lines already shown to the viewer (context only, NEVER report as lost):")
        for ln in scene.before[-4:]:
            parts.append(f"  - {ln.get('text', '').strip()}")
        parts.append("")
    parts.append("REMOVED LINES:")
    for ln in scene.lines:
        lang = ln.get("language") or "und"
        parts.append(f"[{ln['id']}] ({lang}) {ln.get('text', '').strip()}")
    if feedback:
        parts.append("")
        parts.append("Your previous answer was refused for these reasons:")
        for r in feedback:
            parts.append(f"- {r}")
        parts.append("Fix every issue above, or set facts to [] and needs_card to false if no safe grounded card is possible.")
    return "\n".join(parts)


def parse_output(raw: str | dict, valid_ids: set[str]) -> tuple[dict | None, list[str]]:
    """Parse raw model output into a normalised dict, returning refusal reasons if malformed."""
    if isinstance(raw, str):
        cleaned = _FENCE_RE.sub("", raw.strip())
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            return None, [f"model output was not valid JSON ({e.msg})"]
    elif isinstance(raw, dict):
        data = raw
    else:
        return None, ["model output was not a JSON object"]

    if not isinstance(data, dict):
        return None, ["model output was not a JSON object"]

    needs = data.get("needs_card")
    if not isinstance(needs, bool):
        return None, ["model output missing boolean 'needs_card'"]

    reason = str(data.get("reason") or "").strip()
    if not needs:
        return {"needs_card": False, "facts": [], "card": "", "reason": reason or "No plot-relevant dialogue in the removed scene"}, []

    raw_facts = data.get("facts")
    if not isinstance(raw_facts, list) or not raw_facts:
        return None, ["needs_card is true but no supporting facts were listed"]

    facts: list[dict] = []
    for item in raw_facts[:3]:
        if not isinstance(item, dict):
            return None, ["malformed fact entry in model output"]
        fact = str(item.get("fact") or "").strip()
        ids = item.get("line_ids")
        if not fact or not isinstance(ids, list) or not ids:
            return None, ["every fact must include text and at least one line_id"]
        bad = [i for i in ids if not isinstance(i, str) or i not in valid_ids]
        if bad:
            return None, [f"fact cited unknown line id(s): {', '.join(map(str, bad))}"]
        facts.append({"fact": fact, "line_ids": list(dict.fromkeys(ids))})

    card_text = " ".join(str(data.get("card") or "").split())
    if not card_text:
        return None, ["needs_card is true but card text is empty"]

    return {"needs_card": True, "facts": facts, "card": card_text, "reason": reason}, []


# --- local llama.cpp runner (127.0.0.1 only, short-lived, reliably stopped) ---


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ensure_executable(path: Path) -> None:
    if sys.platform != "win32" and not os.access(path, os.X_OK):
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class LlamaWriter:
    """Short-lived local llama-server (or llama-cli) session for a batch of scenes."""

    def __init__(self, model_id: str | None = None, exe: Path | None = None, *, ctx: int = DEFAULT_CTX, timeout: float = 90.0):
        self.id = model_id or pick_writer() or ""
        if not self.id:
            raise MissingDependency("No local story writer model is installed", hint=f"purecut models install {WRITER_MODELS[-1]}")
        self.gguf = models.require(self.id) / "model.gguf"
        self.exe = exe or find_llama()
        if not self.exe:
            rid = _platform_runner_id()
            hint = f"purecut models install {rid}" if rid else "Set PURECUT_LLAMA to llama-server or llama-cli"
            raise MissingDependency("llama.cpp runner is not installed", hint=hint)
        _ensure_executable(self.exe)
        self.ctx = ctx
        self.timeout = timeout
        self.is_cli = "cli" in self.exe.stem.lower() and "server" not in self.exe.stem.lower()
        self._proc: subprocess.Popen | None = None
        self._err: deque[str] = deque(maxlen=60)
        self._drain_t: threading.Thread | None = None
        self._port: int | None = None

    def __enter__(self) -> "LlamaWriter":
        if not self.is_cli:
            self._start_server()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _start_server(self) -> None:
        port = _free_port()
        cmd = [
            str(self.exe), "-m", str(self.gguf),
            "--host", "127.0.0.1", "--port", str(port),
            "-c", str(self.ctx), "-np", "1", "-t", str(threads()),
            "--reasoning", "off", "--reasoning-budget", "0", "--no-warmup",
        ]
        self._err.clear()
        self._proc = subprocess.Popen(
            cmd, cwd=str(self.exe.parent), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, **_flags(),
        )
        self._drain_t = threading.Thread(target=self._drain, daemon=True)
        self._drain_t.start()
        self._port = port
        deadline = time.monotonic() + 45.0
        try:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    tail = "\n".join(list(self._err)[-12:])
                    raise ProcessFailed(f"llama-server exited with status {self._proc.returncode}: {tail or 'no output'}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as res:
                        if res.status == 200:
                            return
                except (urllib.error.URLError, OSError):
                    time.sleep(0.2)
            raise PureCutError("llama-server did not become ready in time")
        except BaseException:
            self.close()
            raise

    def _drain(self) -> None:
        if not self._proc or not self._proc.stderr:
            return
        for raw in self._proc.stderr:
            self._err.append(raw.decode("utf-8", "replace").rstrip())

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._port = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        if proc.stderr:
            try:
                proc.stderr.close()
            except OSError:
                pass
        if self._drain_t:
            self._drain_t.join(timeout=2.0)
            self._drain_t = None

    def generate(self, scene: Scene, feedback: Sequence[str] = ()) -> str:
        """Run one deterministic structured call for a single scene."""
        schema = _response_schema([ln["id"] for ln in scene.lines])
        prompt = _scene_prompt(scene, feedback)
        if self.is_cli:
            return self._run_cli(prompt, schema)
        if self._proc is None or self._port is None:
            raise PureCutError("LlamaWriter must be entered as a context manager before calling generate()")
        body = {
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "seed": 42,
            "max_tokens": MAX_TOKENS,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "story_card", "strict": True, "schema": schema},
            },
        }
        # Localhost only: dialogue must never leave this machine.
        url = f"http://127.0.0.1:{self._port}/v1/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as res:
            payload = json.loads(res.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]

    def _run_cli(self, prompt: str, schema: dict) -> str:
        cmd = [
            str(self.exe), "-m", str(self.gguf),
            "-c", str(self.ctx), "-t", str(threads()), "-n", str(MAX_TOKENS),
            "--temp", "0", "--seed", "42", "--reasoning", "off", "--reasoning-budget", "0",
            "--no-display-prompt", "--single-turn",
            "-sys", _SYSTEM_PROMPT, "-p", prompt,
            "--json-schema", json.dumps(schema, separators=(",", ":")),
        ]
        return run(cmd, cwd=self.exe.parent).stdout.strip()


# --- main pipeline ---


def _scene_key(scene: Scene, writer_id: str, checker_id: str, max_words: int) -> list:
    return [
        STORY_VERSION,
        writer_id,
        checker_id,
        max_words,
        round(scene.start, 4),
        round(scene.end, 4),
        scene.kind,
        list(scene.lines),
        list(scene.before),
    ]


def _make_item(scene: Scene, parsed: dict) -> dict:
    base = {"start": round(scene.start, 4), "end": round(scene.end, 4)}
    if not parsed["needs_card"]:
        return {**base, "none": parsed["reason"]}
    grounded = list(dict.fromkeys(i for f in parsed["facts"] for i in f["line_ids"]))
    return {**base, "text": parsed["card"], "language": "en", "grounded_in": grounded}


def _managed(obj: Any):
    return obj if hasattr(obj, "__enter__") and hasattr(obj, "__exit__") else nullcontext(obj)


def _eval_deterministic(raw: str | dict, scene: Scene, lexicon: Lexicon, max_words: int) -> tuple[dict | None, dict | None, list[str]]:
    """Parse model output and apply deterministic check_card rules."""
    valid_ids = {ln["id"] for ln in scene.lines if ln.get("id")}
    parsed, reasons = parse_output(raw, valid_ids)
    if parsed is None:
        return None, None, reasons
    item = _make_item(scene, parsed)
    reasons = check_card(item, scene, lexicon, max_words)
    if reasons:
        return None, None, reasons
    return parsed, item, []


def _cache_read(ws: Any, key: list) -> dict | None:
    if ws is None:
        return None
    if hasattr(ws, "path") and hasattr(ws, "key"):
        path = ws.path("cache", f"story-{ws.key('story', key)}.json")
        if not path.is_file():
            return None
        return ws.cached("story", key, lambda: None)
    return None


def _cache_store(ws: Any, key: list, record: dict) -> dict:
    if ws is None:
        return record
    return ws.cached("story", key, lambda: record)


def write_cards(
    scenes: Sequence[Scene],
    ws: Any,
    lexicon: Lexicon,
    *,
    max_words: int = 45,
    progress: Progress = no_progress,
    writer: Any = None,
    checker: Any = None,
) -> StoryResult:
    """Write and verify story_cards entries for removed scenes, caching each scene in ws."""
    total = len(scenes)
    if not total:
        return StoryResult([], [])

    writer_id = getattr(writer, "id", None) or pick_writer() or "none"
    checker_id = getattr(checker, "id", None) or CHECKER_MODEL

    # Slots hold either a finished record {"kind": "card"|"none"|"open", ...} or None if uncached.
    records: list[dict | None] = [None] * total
    todo: list[int] = []
    keys: dict[int, list] = {}

    for idx, scene in enumerate(scenes):
        if meaningful_word_count(scene.lines) < MIN_MEANINGFUL_WORDS:
            records[idx] = {"kind": "none", "item": {"start": round(scene.start, 4), "end": round(scene.end, 4), "none": EMPTY_REASON}}
            continue
        key = _scene_key(scene, writer_id, checker_id, max_words)
        keys[idx] = key
        cached = _cache_read(ws, key)
        if cached is not None:
            records[idx] = cached
        else:
            todo.append(idx)

    if todo:
        w = writer if writer is not None else LlamaWriter(writer_id if writer_id != "none" else None)
        c = checker if checker is not None else NliChecker()
        drafts: dict[int, tuple[dict, dict, int]] = {}  # idx -> (parsed, item, retries_used)

        # Pass 1: one short-lived llama-server for all uncached scenes + immediate deterministic retries.
        with _managed(w):
            for step, idx in enumerate(todo, 1):
                scene = scenes[idx]
                progress("story", step / (len(todo) * 2), f"scene {step} of {len(todo)}")
                parsed, item, reasons = _eval_deterministic(w.generate(scene), scene, lexicon, max_words)
                retries = 0
                if reasons:
                    retries = 1
                    parsed, item, reasons = _eval_deterministic(w.generate(scene, feedback=reasons), scene, lexicon, max_words)
                if reasons or parsed is None or item is None:
                    records[idx] = _cache_store(ws, keys[idx], {"kind": "open", "reason": "; ".join(reasons)})
                elif not parsed["needs_card"]:
                    records[idx] = _cache_store(ws, keys[idx], {"kind": "none", "item": item})
                else:
                    drafts[idx] = (parsed, item, retries)

        # Pass 2: run NLI checker after llama-server has exited so both models do not share RAM.
        nli_retry: list[tuple[int, list[str]]] = []
        for idx, (parsed, item, retries) in drafts.items():
            scene = scenes[idx]
            nli_reasons = c.check(parsed["facts"], item["text"], scene)
            if not nli_reasons:
                records[idx] = _cache_store(ws, keys[idx], {"kind": "card", "item": item})
            elif retries == 0:
                nli_retry.append((idx, nli_reasons))
            else:
                records[idx] = _cache_store(ws, keys[idx], {"kind": "open", "reason": "; ".join(nli_reasons)})

        # Pass 3: at most one retry for scenes that passed deterministic rules but failed NLI.
        if nli_retry:
            retry_drafts: dict[int, tuple[dict, dict]] = {}
            with _managed(w):
                for idx, fb in nli_retry:
                    scene = scenes[idx]
                    parsed, item, reasons = _eval_deterministic(w.generate(scene, feedback=fb), scene, lexicon, max_words)
                    if reasons or parsed is None or item is None:
                        records[idx] = _cache_store(ws, keys[idx], {"kind": "open", "reason": "; ".join(reasons)})
                    elif not parsed["needs_card"]:
                        records[idx] = _cache_store(ws, keys[idx], {"kind": "none", "item": item})
                    else:
                        retry_drafts[idx] = (parsed, item)
            for idx, (parsed, item) in retry_drafts.items():
                nli_reasons = c.check(parsed["facts"], item["text"], scenes[idx])
                if not nli_reasons:
                    records[idx] = _cache_store(ws, keys[idx], {"kind": "card", "item": item})
                else:
                    records[idx] = _cache_store(ws, keys[idx], {"kind": "open", "reason": "; ".join(nli_reasons)})

    progress("story", 1.0, f"{total} scene(s)")
    cards: list[dict] = []
    open_scenes: list[tuple[Scene, str]] = []
    for scene, rec in zip(scenes, records):
        assert rec is not None
        if rec["kind"] in ("card", "none"):
            cards.append(rec["item"])
        else:
            open_scenes.append((scene, rec["reason"]))
    return StoryResult(cards=cards, open=open_scenes)


__all__ = ["STORY_VERSION", "Scene", "StoryResult", "LlamaWriter", "NliChecker", "available", "check_card", "write_cards"]
