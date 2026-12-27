"""Local HTTP/1.1 server for PureCut Review Studio. Standard library only."""

from __future__ import annotations

import json
import math
import mimetypes
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..core import jobs as jobsmod
from ..core.errors import InvalidMedia
from ..core.workspace import read_json
from . import compare, detail, feedback, media

MAX_BODY_BYTES = 1_048_576  # 1 MiB
WEB_DIR = Path(__file__).resolve().parent / "web"

CSP = "default-src 'self'; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:"
BASE_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": CSP,
}

ASSET_MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
}

_DISCONNECT = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def _folder_sig(folder: Path) -> tuple:
    """Fast filesystem signature of a job folder's metadata files for cache invalidation."""
    items: list[tuple[str, tuple[int, int] | None]] = [
        ("edl.json", _stat_sig(folder / "edl.json")),
        ("render.json", _stat_sig(folder / "render.json")),
        ("shots.json", _stat_sig(folder / "shots.json")),
    ]
    renders_dir = folder / "renders"
    if renders_dir.is_dir():
        try:
            entries = sorted(e.name for e in os.scandir(renders_dir) if e.name.startswith("r") and e.name.endswith(".json"))
        except OSError:
            entries = []
        for name in entries:
            items.append((f"renders/{name}", _stat_sig(renders_dir / name)))
    return tuple(items)


def _safe_filename(name: str, fallback: str = "purecut") -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return clean[:64] or fallback


class JobCatalog:
    """Discovers PureCut working folders and caches parsed summaries, details and regions by file mtime."""

    def __init__(self, roots: list[Path], selected: str | None = None) -> None:
        self.roots = [Path(r).resolve() for r in roots] if roots else [Path.cwd().resolve()]
        self.selected_hint = selected
        self._lock = threading.Lock()
        self._folders: dict[str, Path] = {}
        self._detail_cache: dict[tuple[str, str | None], tuple[tuple, dict, bytes]] = {}
        self._summary_cache: dict[str, tuple[tuple, dict]] = {}
        self._regions_cache: dict[tuple[str, str | None, str], tuple[tuple, list[dict]]] = {}
        self._open_cache: dict[str, tuple[tuple[int, int] | None, int]] = {}
        self.refresh()

    def refresh(self) -> list[Path]:
        found = jobsmod.discover(self.roots)
        mapping = {detail.job_id(f): f for f in found}
        with self._lock:
            self._folders = mapping
        return found

    def folders(self) -> list[Path]:
        with self._lock:
            return list(self._folders.values())

    def folder_for(self, job_id: str) -> Path | None:
        with self._lock:
            hit = self._folders.get(job_id)
        if hit is not None and (hit / "edl.json").is_file():
            return hit
        self.refresh()
        with self._lock:
            hit = self._folders.get(job_id)
        return hit if (hit is not None and (hit / "edl.json").is_file()) else None

    def _open_feedback_count(self, folder: Path) -> int:
        key = os.path.normcase(str(folder.resolve()))
        sig = _stat_sig(folder / "feedback.json")
        with self._lock:
            cached = self._open_cache.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
        items = feedback.list_items(folder) if sig is not None else []
        count = sum(1 for it in items if it.get("state", "open") == "open")
        with self._lock:
            self._open_cache[key] = (sig, count)
        return count

    def _base_summary(self, folder: Path) -> dict[str, Any]:
        key = os.path.normcase(str(folder.resolve()))
        sig = _folder_sig(folder)
        with self._lock:
            cached = self._summary_cache.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]

        versions = detail.history(folder)
        latest = versions[-1] if versions else None
        edl_path = (folder / latest["edl"]) if latest else (folder / "edl.json")
        edl = read_json(edl_path)
        src_path = Path(edl["source"]["path"])
        out_path = Path(latest["output"]) if latest else None

        mtimes = [s[0] for _, s in sig if s is not None]
        updated_ns = max(mtimes) if mtimes else 0
        base = {
            "id": detail.job_id(folder),
            "title": src_path.stem,
            "duration": edl["source"]["duration"],
            "renders": len(versions),
            "edits": len(edl.get("decisions") or []),
            "source_path": str(src_path),
            "output_path": str(out_path) if out_path else None,
            "updated_ns": updated_ns,
        }
        with self._lock:
            self._summary_cache[key] = (sig, base)
        return base

    def list_jobs(self) -> dict[str, Any]:
        folders = self.refresh()
        rows: list[tuple[int, dict[str, Any]]] = []
        for folder in folders:
            try:
                base = self._base_summary(folder)
            except Exception:
                continue
            fb_sig = _stat_sig(folder / "feedback.json")
            updated_ns = max(base["updated_ns"], fb_sig[0] if fb_sig else 0)
            updated_iso = datetime.fromtimestamp(updated_ns / 1e9, tz=timezone.utc).isoformat(timespec="seconds") if updated_ns else ""
            item = {
                "id": base["id"],
                "title": base["title"],
                "duration": base["duration"],
                "renders": base["renders"],
                "updated": updated_iso,
                "source_exists": Path(base["source_path"]).is_file(),
                "output_exists": bool(base["output_path"] and Path(base["output_path"]).is_file()),
                "edits": base["edits"],
                "open": self._open_feedback_count(folder),
            }
            rows.append((updated_ns, item))
        rows.sort(key=lambda pair: -pair[0])
        jobs_list = [item for _, item in rows]
        selected = self._resolve_selected(jobs_list)
        return {"jobs": jobs_list, "selected": selected}

    def _resolve_selected(self, jobs_list: list[dict[str, Any]]) -> str | None:
        if not jobs_list:
            return None
        if not self.selected_hint:
            return jobs_list[0]["id"]
        hint = self.selected_hint.strip()
        by_id = {j["id"]: j["id"] for j in jobs_list}
        if hint in by_id:
            return hint
        try:
            pid = detail.job_id(Path(hint))
            if pid in by_id:
                return pid
        except OSError:
            pass
        low = hint.lower()
        for j in jobs_list:
            if j["title"].lower() == low:
                return j["id"]
        return jobs_list[0]["id"]

    def resolve_render(self, folder: Path, render_id: str | None) -> tuple[dict | None, list[dict]]:
        """Validate optional render_id. Raises LookupError if an explicit render_id does not exist."""
        versions = detail.history(folder)
        if not render_id:
            return (versions[-1] if versions else None), versions
        chosen = next((v for v in versions if v["id"] == render_id), None)
        if chosen is None:
            raise LookupError(f"Unknown render: {render_id}")
        return chosen, versions

    def job_detail(self, folder: Path, render_id: str | None = None) -> tuple[dict[str, Any], bytes]:
        chosen, _ = self.resolve_render(folder, render_id)
        resolved = chosen["id"] if chosen else None
        key = (os.path.normcase(str(folder.resolve())), resolved)
        sig = _folder_sig(folder)
        with self._lock:
            cached = self._detail_cache.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2]

        data = detail.job_detail(folder, resolved)
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        with self._lock:
            self._detail_cache[key] = (sig, data, raw)
        return data, raw

    def regions(self, folder: Path, render_id: str | None, edit_id: str) -> list[dict]:
        data, _ = self.job_detail(folder, render_id)
        if not any(e["id"] == edit_id for e in data["edits"]):
            raise LookupError(f"Unknown edit: {edit_id}")
        resolved = data["render"]
        key = (os.path.normcase(str(folder.resolve())), resolved, edit_id)
        sig = _folder_sig(folder)
        with self._lock:
            cached = self._regions_cache.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
        reg = detail.regions(folder, resolved, edit_id)
        with self._lock:
            self._regions_cache[key] = (sig, reg)
        return reg

    def media_paths(self, folder: Path, render_id: str | None = None) -> tuple[Path, Path | None, str | None]:
        """Return (source_path, output_path_or_none, resolved_render_id)."""
        chosen, _ = self.resolve_render(folder, render_id)
        edl = read_json(folder / chosen["edl"]) if chosen else read_json(folder / "edl.json")
        src = Path(edl["source"]["path"])
        out = Path(chosen["output"]) if chosen else None
        return src, out, (chosen["id"] if chosen else None)


class StudioApp:
    """Shared state for request handlers: job catalog, preview builder, and waveform cache."""

    def __init__(self, workdirs: list[Path], job: str | None = None, web_dir: Path | None = None) -> None:
        self.catalog = JobCatalog(workdirs, job)
        self.web_dir = Path(web_dir or WEB_DIR).resolve()
        self.previews = media.PreviewManager()
        self.waveforms = media.WaveformManager()

    def shutdown(self) -> None:
        self.previews.shutdown()
        self.waveforms.shutdown()


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let two servers share one port, and requests go to either

    def __init__(self, server_address: tuple[str, int], app: StudioApp) -> None:
        self.app = app
        super().__init__(server_address, StudioHandler)
        self.port = int(self.server_address[1])

    def handle_error(self, request, client_address) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, _DISCONNECT):
            return
        super().handle_error(request, client_address)

    def close_all(self) -> None:
        self.app.shutdown()
        self.server_close()


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: StudioServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    unread = False  # the body of this request is still waiting in the connection

    def finish(self) -> None:
        """A request that was answered before its body was read: take the rest and drop it. Closing at once would make Windows
        throw away the answer as well, and the page would see a broken connection in place of the reason."""
        super().finish()
        if not self.unread:
            return
        until = time.monotonic() + 2.0
        try:
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.5)
            while time.monotonic() < until and self.connection.recv(65536):
                pass
        except OSError:
            pass

    # --- security checks ---

    def _allowed_hosts(self) -> set[str]:
        p = self.server.port
        return {f"127.0.0.1:{p}", f"localhost:{p}"}

    def _allowed_origins(self) -> set[str]:
        p = self.server.port
        return {f"http://127.0.0.1:{p}", f"http://localhost:{p}"}

    def _check_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in self._allowed_hosts():
            self._send_json(403, {"error": "Forbidden host"}, close=True)
            return False
        return True

    def _check_mutation(self, *, require_json: bool) -> bool:
        origin = self.headers.get("Origin")
        if origin is not None and origin.strip().lower() not in self._allowed_origins():
            self._send_json(403, {"error": "Forbidden origin"}, close=True)
            return False
        raw_ct = self.headers.get("Content-Type")
        if require_json or (raw_ct is not None and raw_ct.strip() != ""):
            ctype = (raw_ct or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(415, {"error": "Content-Type must be application/json"}, close=True)
                return False
        return True

    def _read_json_body(self) -> Any | None:
        """Read and parse a JSON body up to MAX_BODY_BYTES. Returns None if an error response was sent."""
        if self.headers.get("Transfer-Encoding"):
            self._send_json(400, {"error": "Chunked transfer encoding is not supported"}, close=True)
            return None
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(400, {"error": "Missing Content-Length"}, close=True)
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length"}, close=True)
            return None
        if length < 0:
            self._send_json(400, {"error": "Invalid Content-Length"}, close=True)
            return None
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "Request body exceeds 1 MB limit"}, close=True)
            return None
        data = self.rfile.read(length) if length else b""
        self.unread = False
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc.msg if hasattr(exc, 'msg') else exc}"})
            return None

    # --- response helpers ---

    def _write_headers(self, headers: dict[str, str], *, close: bool = False) -> None:
        for k, v in BASE_HEADERS.items():
            self.send_header(k, v)
        for k, v in headers.items():
            self.send_header(k, v)
        if close or self.unread:  # what is left of the body must not be taken for the next request
            self.send_header("Connection", "close")
            self.close_connection = True

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        headers: dict[str, str] | None = None,
        head_only: bool = False,
        close: bool = False,
    ) -> None:
        extra = {"Content-Type": content_type, "Content-Length": str(len(body)), **(headers or {})}
        self.send_response(status)
        self._write_headers(extra, close=close)
        self.end_headers()
        if not head_only and body:
            try:
                self.wfile.write(body)
            except _DISCONNECT:
                return

    def _send_json(self, status: int, obj: Any, *, headers: dict[str, str] | None = None, head_only: bool = False, close: bool = False) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        extra = {"Cache-Control": "no-store", **(headers or {})}
        self._send_bytes(status, body, "application/json; charset=utf-8", headers=extra, head_only=head_only, close=close)

    def _send_empty(self, status: int, *, headers: dict[str, str] | None = None, close: bool = False) -> None:
        self.send_response(status)
        self._write_headers(headers or {}, close=close)
        self.end_headers()

    # --- static assets ---

    def _serve_asset(self, rel_path: str, *, head_only: bool = False) -> None:
        # Reject traversal attempts before and after decoding.
        low = rel_path.lower()
        if "\\" in rel_path or "\x00" in rel_path or "%2e" in low or "%2f" in low or "%5c" in low or "%00" in low:
            self._send_json(403, {"error": "Forbidden path"}, head_only=head_only)
            return
        decoded = urllib.parse.unquote(rel_path)
        if "\\" in decoded or "\x00" in decoded or ".." in Path(decoded).parts or decoded.startswith("/"):
            self._send_json(403, {"error": "Forbidden path"}, head_only=head_only)
            return

        web_root = self.server.app.web_dir
        try:
            target = (web_root / decoded).resolve()
        except OSError:
            self._send_json(403, {"error": "Forbidden path"}, head_only=head_only)
            return
        if not target.is_relative_to(web_root):
            self._send_json(403, {"error": "Forbidden path"}, head_only=head_only)
            return
        if not target.is_file():
            self._send_json(404, {"error": "Asset not found"}, head_only=head_only)
            return

        st = target.stat()
        etag = media.file_etag(st)
        inm = self.headers.get("If-None-Match")
        if inm and inm.strip() == etag:
            self._send_empty(304, headers={"ETag": etag, "Cache-Control": "no-cache"})
            return
        ctype = ASSET_MIME.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        data = target.read_bytes()
        self._send_bytes(200, data, ctype, headers={"ETag": etag, "Cache-Control": "no-cache"}, head_only=head_only)

    # --- HTTP verb entry points ---

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        self.unread = self.headers.get("Content-Length", "0").strip() != "0" or "Transfer-Encoding" in self.headers
        if not self._check_host():
            return
        head_only = method == "HEAD"
        parsed = urllib.parse.urlsplit(self.path)
        raw_path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

        def q1(name: str) -> str | None:
            vals = qs.get(name)
            return vals[0] if vals else None

        try:
            # Static page and assets
            if method in ("GET", "HEAD"):
                if raw_path == "/":
                    self._serve_asset("index.html", head_only=head_only)
                    return
                if raw_path.startswith("/assets/"):
                    self._serve_asset(raw_path[len("/assets/") :], head_only=head_only)
                    return
                if raw_path == "/favicon.ico":
                    self._serve_asset("favicon.ico", head_only=head_only)
                    return

            # Media streaming: /media/<job>/<source|output>
            if raw_path.startswith("/media/") and method in ("GET", "HEAD"):
                parts = [urllib.parse.unquote(p) for p in raw_path.strip("/").split("/")]
                if len(parts) == 3 and parts[2] in ("source", "output"):
                    self._handle_media(parts[1], parts[2], q1("render"), q1("preview"), head_only=head_only)
                    return
                self._send_json(404, {"error": "Not found"}, head_only=head_only)
                return

            # API routes
            if not raw_path.startswith("/api/"):
                self._send_json(404, {"error": "Not found"}, head_only=head_only)
                return

            parts = [urllib.parse.unquote(p) for p in raw_path.strip("/").split("/")]
            # GET /api/jobs
            if parts == ["api", "jobs"] and method in ("GET", "HEAD"):
                self._send_json(200, self.server.app.catalog.list_jobs(), head_only=head_only)
                return

            if len(parts) >= 3 and parts[0] == "api" and parts[1] == "jobs":
                job_id = parts[2]
                folder = self.server.app.catalog.folder_for(job_id)
                if folder is None:
                    self._send_json(404, {"error": f"Unknown job: {job_id}"}, head_only=head_only)
                    return
                self._dispatch_job(method, folder, parts[3:], q1, head_only=head_only)
                return

            self._send_json(404, {"error": "Not found"}, head_only=head_only)
        except LookupError as exc:
            self._send_json(404, {"error": str(exc)}, head_only=head_only)
        except feedback.ValidationError as exc:
            self._send_json(400, {"error": str(exc)}, head_only=head_only)
        except _DISCONNECT:
            return
        except Exception as exc:
            self._send_json(500, {"error": f"Internal server error: {exc}"}, head_only=head_only)

    def _dispatch_job(self, method: str, folder: Path, tail: list[str], q1, *, head_only: bool) -> None:
        cat = self.server.app.catalog
        render_q = q1("render") or None

        # GET /api/jobs/JOB
        if tail == [] and method in ("GET", "HEAD"):
            _, raw = cat.job_detail(folder, render_q)
            self._send_bytes(200, raw, "application/json; charset=utf-8", headers={"Cache-Control": "no-store"}, head_only=head_only)
            return

        # GET /api/jobs/JOB/copies?render=...: other finished copies of the same film
        if tail == ["copies"] and method in ("GET", "HEAD"):
            chosen, _ = cat.resolve_render(folder, render_q)
            found = compare.others(folder, chosen["id"], cat.folders()) if chosen else []
            self._send_json(200, {"copies": [{"job": detail.job_id(c.pop("folder")), **c} for c in found]}, head_only=head_only)
            return

        # GET /api/jobs/JOB/compare?render=...&with=JOB&version=r001
        if tail == ["compare"] and method in ("GET", "HEAD"):
            other = cat.folder_for(q1("with") or "")
            if other is None:
                raise LookupError("Unknown job to compare with")
            chosen, _ = cat.resolve_render(folder, render_q)
            body = compare.comparison(folder, chosen["id"] if chosen else None, other, q1("version") or "")
            self._send_json(200, {"job": q1("with"), **body}, head_only=head_only)
            return

        # GET /api/jobs/JOB/regions/EDIT
        if len(tail) == 2 and tail[0] == "regions" and method in ("GET", "HEAD"):
            regs = cat.regions(folder, render_q, tail[1])
            self._send_json(200, {"regions": regs}, head_only=head_only)
            return

        # GET /api/jobs/JOB/frames?t=12.5&count=120
        if tail == ["frames"] and method in ("GET", "HEAD"):
            self._handle_frames(folder, q1("t"), q1("count"), head_only=head_only)
            return

        # GET /api/jobs/JOB/waveform?which=source&track=0&render=...
        if tail == ["waveform"] and method in ("GET", "HEAD"):
            self._handle_waveform(folder, q1("which"), q1("track"), render_q, head_only=head_only)
            return

        # GET /api/jobs/JOB/preview?render=...
        if tail == ["preview"] and method in ("GET", "HEAD"):
            src, out, res_render = cat.media_paths(folder, render_q)
            previews = self.server.app.previews
            body = {
                "source": previews.status(folder, src, "source", res_render),
                "output": previews.status(folder, out, "output", res_render),
            }
            self._send_json(200, body, head_only=head_only)
            return

        # POST /api/jobs/JOB/preview
        if tail == ["preview"] and method == "POST":
            if not self._check_mutation(require_json=True):
                return
            payload = self._read_json_body()
            if payload is None:
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "Request body must be a JSON object"})
                return
            which = payload.get("which")
            if which not in ("source", "output"):
                self._send_json(400, {"error": "which must be 'source' or 'output'"})
                return
            req_render = payload.get("render")
            if req_render is not None and not isinstance(req_render, str):
                self._send_json(400, {"error": "render must be a string or null"})
                return
            src, out, res_render = cat.media_paths(folder, req_render or render_q)
            video_path = src if which == "source" else out
            if video_path is None or not video_path.is_file():
                self._send_json(404, {"error": f"{which.capitalize()} video file not found"})
                return
            status = self.server.app.previews.start(folder, video_path, which, res_render)
            self._send_json(202, status)
            return

        # GET /api/jobs/JOB/feedback
        if tail == ["feedback"] and method in ("GET", "HEAD"):
            self._send_json(200, {"items": feedback.list_items(folder)}, head_only=head_only)
            return

        # POST /api/jobs/JOB/feedback
        if tail == ["feedback"] and method == "POST":
            if not self._check_mutation(require_json=True):
                return
            payload = self._read_json_body()
            if payload is None:
                return
            item = feedback.create_item(folder, payload)
            self._send_json(201, item)
            return

        # PATCH /api/jobs/JOB/feedback/ID
        if len(tail) == 2 and tail[0] == "feedback" and method == "PATCH":
            if not self._check_mutation(require_json=True):
                return
            payload = self._read_json_body()
            if payload is None:
                return
            updated = feedback.update_item(folder, tail[1], payload)
            if updated is None:
                self._send_json(404, {"error": f"Unknown feedback item: {tail[1]}"})
                return
            self._send_json(200, updated)
            return

        # DELETE /api/jobs/JOB/feedback/ID
        if len(tail) == 2 and tail[0] == "feedback" and method == "DELETE":
            if not self._check_mutation(require_json=False):
                return
            if not feedback.delete_item(folder, tail[1]):
                self._send_json(404, {"error": f"Unknown feedback item: {tail[1]}"})
                return
            self._send_empty(204, headers={"Cache-Control": "no-store"})
            return

        # GET /api/jobs/JOB/feedback/ID/prompt
        if len(tail) == 3 and tail[0] == "feedback" and tail[2] == "prompt" and method in ("GET", "HEAD"):
            item = feedback.get_item(folder, tail[1])
            if item is None:
                self._send_json(404, {"error": f"Unknown feedback item: {tail[1]}"}, head_only=head_only)
                return
            try:
                job, _ = cat.job_detail(folder, render_q or item.get("render"))
            except LookupError:
                if render_q:
                    raise
                job, _ = cat.job_detail(folder, None)
            text = feedback.item_prompt(item, job).encode("utf-8")
            self._send_bytes(200, text, "text/plain; charset=utf-8", headers={"Cache-Control": "no-store"}, head_only=head_only)
            return

        # GET /api/jobs/JOB/prompt?state=open
        if tail == ["prompt"] and method in ("GET", "HEAD"):
            job, _ = cat.job_detail(folder, render_q)
            state_q = q1("state") or None
            text = feedback.all_prompt(feedback.list_items(folder), job, state=state_q).encode("utf-8")
            self._send_bytes(200, text, "text/plain; charset=utf-8", headers={"Cache-Control": "no-store"}, head_only=head_only)
            return

        # GET /api/jobs/JOB/feedback.json
        if tail == ["feedback.json"] and method in ("GET", "HEAD"):
            job, _ = cat.job_detail(folder, render_q)
            doc = feedback.export_json(folder, job)
            fname = f"{_safe_filename(job['title'])}-feedback.json"
            body = (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            self._send_bytes(
                200,
                body,
                "application/json; charset=utf-8",
                headers={"Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="{fname}"'},
                head_only=head_only,
            )
            return

        # GET /api/jobs/JOB/feedback.md
        if tail == ["feedback.md"] and method in ("GET", "HEAD"):
            job, _ = cat.job_detail(folder, render_q)
            md = feedback.export_markdown(folder, job).encode("utf-8")
            fname = f"{_safe_filename(job['title'])}-feedback.md"
            self._send_bytes(
                200,
                md,
                "text/markdown; charset=utf-8",
                headers={"Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="{fname}"'},
                head_only=head_only,
            )
            return

        self._send_json(404, {"error": "Not found"}, head_only=head_only)

    def _handle_frames(self, folder: Path, t_raw: str | None, count_raw: str | None, *, head_only: bool) -> None:
        if t_raw is None or t_raw.strip() == "":
            self._send_json(400, {"error": "Missing required query parameter: t"}, head_only=head_only)
            return
        try:
            t = float(t_raw)
        except ValueError:
            self._send_json(400, {"error": "t must be a finite number >= 0"}, head_only=head_only)
            return
        if not math.isfinite(t) or t < 0.0:
            self._send_json(400, {"error": "t must be a finite number >= 0"}, head_only=head_only)
            return

        if count_raw is None or count_raw.strip() == "":
            count = 120
        else:
            if not re.fullmatch(r"[+-]?\d+", count_raw.strip()):
                self._send_json(400, {"error": "count must be an integer between 2 and 600"}, head_only=head_only)
                return
            count = int(count_raw.strip())
            if not (2 <= count <= 600):
                self._send_json(400, {"error": "count must be an integer between 2 and 600"}, head_only=head_only)
                return

        try:
            times = detail.frame_times(folder, t, count)
        except (InvalidMedia, FileNotFoundError, OSError) as exc:
            self._send_json(404, {"error": str(exc)}, head_only=head_only)
            return
        self._send_json(200, {"times": times}, head_only=head_only)

    def _handle_waveform(self, folder: Path, which_raw: str | None, track_raw: str | None, render_q: str | None, *, head_only: bool) -> None:
        which = (which_raw or "source").strip()
        if which not in ("source", "output"):
            self._send_json(400, {"error": "which must be 'source' or 'output'"}, head_only=head_only)
            return
        if track_raw is None or track_raw.strip() == "":
            track = 0
        elif re.fullmatch(r"\d+", track_raw.strip()):
            track = int(track_raw.strip())
        else:
            self._send_json(400, {"error": "track must be a non-negative integer"}, head_only=head_only)
            return

        src, out, res_render = self.server.app.catalog.media_paths(folder, render_q)
        video_path = src if which == "source" else out
        if video_path is None or not video_path.is_file():
            self._send_json(404, {"error": f"{which.capitalize()} video file not found"}, head_only=head_only)
            return

        status, body = self.server.app.waveforms.get_or_start(folder, video_path, which, track, res_render)
        self._send_json(status, body, head_only=head_only)

    def _handle_media(self, job_id: str, which: str, render_q: str | None, preview_q: str | None, *, head_only: bool) -> None:
        cat = self.server.app.catalog
        folder = cat.folder_for(job_id)
        if folder is None:
            self._send_json(404, {"error": f"Unknown job: {job_id}"}, head_only=head_only)
            return
        src, out, res_render = cat.media_paths(folder, render_q or None)
        if preview_q and preview_q.strip().lower() in ("1", "true", "yes"):
            target = media.preview_path(folder, which, res_render)
            if not target.is_file():
                self._send_json(404, {"error": "Preview copy is not ready"}, head_only=head_only)
                return
        else:
            target = src if which == "source" else out
            if target is None or not target.is_file():
                self._send_json(404, {"error": f"{which.capitalize()} video file not found"}, head_only=head_only)
                return
        media.serve_media(self, target, head_only=head_only, extra_headers=BASE_HEADERS)


def make_server(workdirs: list[Path], job: str | None = None, port: int = 8765, *, web_dir: Path | None = None) -> StudioServer:
    """Create and bind a StudioServer on 127.0.0.1, advancing port if already taken."""
    app = StudioApp(workdirs, job, web_dir=web_dir)
    if port == 0:
        return StudioServer(("127.0.0.1", 0), app)
    last_err: OSError | None = None
    for candidate in range(port, port + 100):
        try:
            return StudioServer(("127.0.0.1", candidate), app)
        except OSError as exc:
            last_err = exc
    app.shutdown()
    raise OSError(f"No free port found starting at {port}: {last_err}") from last_err


def run(workdirs: list[Path], job: str | None, port: int = 8765, open_browser: bool = True) -> int:
    """Start the Review Studio HTTP server on 127.0.0.1 and stop cleanly on Ctrl-C."""
    server = make_server(workdirs, job, port=port)
    url = f"http://127.0.0.1:{server.port}/"
    if job:  # in the address, because the page otherwise opens the job it showed last
        url += "?" + urllib.parse.urlencode({"job": server.app.catalog.list_jobs()["selected"] or job})
    print(f"PureCut Review Studio: {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.close_all()
    return 0
