"""A private FilmCraft editing session over newline-delimited JSON-RPC."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ... import __version__
from ...core.errors import MissingDependency, PureCutError


def find_filmcraft() -> str | None:
    override = os.environ.get("PURECUT_FILMCRAFT")
    if override:
        return str(Path(override).resolve()) if Path(override).is_file() else None
    return shutil.which("filmcraft-cli")


def _executable() -> str:
    path = find_filmcraft()
    if not path:
        raise MissingDependency(
            "filmcraft-cli was not found",
            hint="Install FilmCraft and put filmcraft-cli on PATH or set PURECUT_FILMCRAFT to its executable.",
        )
    return path


def version() -> str:
    try:
        result = subprocess.run([_executable(), "--version"], capture_output=True, text=True, encoding="utf-8", timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise PureCutError(f"Cannot run filmcraft-cli: {e}") from e
    if result.returncode or not result.stdout.strip():
        raise PureCutError(f"FilmCraft version check failed: {result.stderr.strip()}")
    return result.stdout.strip().removeprefix("filmcraft-cli ")


class FilmCraft:
    """One command at a time. Closing stdin ends the session, including on exceptions."""

    def __init__(self, *, timeout: float = 30):
        self.timeout = timeout
        self.mode = ""
        self.version = ""
        self._id = 0
        self._process: subprocess.Popen | None = None

    def __enter__(self) -> FilmCraft:
        exe = _executable()
        failures = []
        for self.mode in ("mcp", "mcp --headless"):
            try:
                self._start(exe)
                return self
            except (PureCutError, OSError) as e:
                self.close()
                failures.append(f"{self.mode}: {e}")
            except BaseException:
                self.close()
                raise
        raise PureCutError("Could not start FilmCraft. " + " | ".join(failures))

    def _start(self, exe: str) -> None:
        self._process = subprocess.Popen(
            [exe, *self.mode.split()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        self._workers = ThreadPoolExecutor(max_workers=2)
        self._stderr = deque(maxlen=8)
        self._workers.submit(self._stderr.extend, self._process.stderr)
        hello = self.request("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "purecut", "version": __version__},
        })
        server = hello.get("serverInfo")
        if not isinstance(server, dict):
            raise PureCutError("Missing FilmCraft server information")
        self.version = server.get("version", "unknown")
        self._send({"method": "notifications/initialized"})
        if self.mode == "mcp":
            # Older builds only support plain mcp. Newer ones may connect to a user's open project.
            try:
                self.tool("ui_inspect")
            except PureCutError as e:
                if not any(s in str(e).lower() for s in ("live app", "headless", "unknown tool", "bridge mode")):
                    raise
            else:
                raise PureCutError("Connected to the live FilmCraft UI")

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        try:
            process.stdin.close()
            process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()
        finally:
            self._workers.shutdown()
            process.stdout.close()
            process.stderr.close()
            self._process = None

    def __exit__(self, *_exc) -> None:
        self.close()

    def _send(self, message: dict) -> None:
        self._process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self._process.stdin.flush()

    def _exchange(self, method: str, params: dict) -> dict:
        self._send({"id": self._id, "method": method, "params": params})
        for line in self._process.stdout:
            try:
                response = json.loads(line)
            except ValueError as e:
                raise PureCutError(f"Invalid FilmCraft JSON: {line.strip()[:300]}") from e
            if not isinstance(response, dict):
                raise PureCutError("Invalid FilmCraft response")
            if "method" in response and "id" not in response:
                continue  # progress notification
            if response.get("id") != self._id:
                raise PureCutError(f"Unexpected FilmCraft response id: {response.get('id')}")
            if "error" in response:
                error = response["error"]
                raise PureCutError(f"FilmCraft {method}: {error.get('message', error) if isinstance(error, dict) else error}")
            if not isinstance(response.get("result"), dict):
                raise PureCutError(f"Missing FilmCraft result for {method}")
            return response["result"]
        raise BrokenPipeError("closed stdout")

    def request(self, method: str, params: dict, *, timeout: float | None = None) -> dict:
        if self._process is None:
            raise PureCutError("FilmCraft session is closed")
        self._id += 1
        try:
            return self._workers.submit(self._exchange, method, params).result(timeout=timeout or self.timeout)
        except TimeoutError as e:
            self._process.kill()
            self.close()
            raise PureCutError(f"FilmCraft timed out during {method}") from e
        except OSError as e:
            self.close()
            tail = "".join(self._stderr).strip()
            raise PureCutError(f"FilmCraft exited during {method}: {tail or e}") from e

    def tool(self, name: str, arguments: dict | None = None, *, timeout: float | None = None):
        result = self.request("tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout)
        content = result.get("content")
        if not isinstance(content, list) or not all(isinstance(c, dict) and isinstance(c.get("text", ""), str) for c in content):
            raise PureCutError(f"Invalid FilmCraft response to {name}")
        text = "".join(c.get("text", "") for c in content)
        if result.get("isError"):
            raise PureCutError(f"FilmCraft {arguments.get('id', name) if arguments else name}: {text}")
        try:
            return json.loads(text)
        except ValueError:
            return text

    def cmd(self, command: str, *, timeout: float | None = None, **params):
        return self.tool("command_run", {"id": command, "params": params}, timeout=timeout)
