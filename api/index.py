"""Vercel serverless entry point for On-Call SOP Assistant (kiro audit fix edition).

Adapts the ThreadingHTTPServer-based app into a Vercel Python handler.
Service is initialised once per cold start at module level.
"""
from __future__ import annotations

import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Path setup — make code/ importable
# ---------------------------------------------------------------------------
_API_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _API_DIR.parent
_DATA_DIR = _PROJECT_DIR / "data"
_CODE_DIR = _PROJECT_DIR / "code"

# Vercel serverless filesystem is read-only except /tmp.
# Override CACHE_DIR so writes (sessions, embeddings cache) go to /tmp.
os.environ["CACHE_DIR"] = "/tmp/.cache"
os.environ["DATA_DIR"] = str(_DATA_DIR)

sys.path.insert(0, str(_CODE_DIR))

from oncall.http_server import (  # noqa: E402
    _json_bytes,
    _query_value,
    _redirect_page,
    render_chat_page,
    render_search_page,
)
from oncall.service import OnCallService  # noqa: E402

# ---------------------------------------------------------------------------
# Module-level init (runs once per cold start)
# ---------------------------------------------------------------------------
try:
    _service = OnCallService(data_dir=_DATA_DIR)
    _init_error: str | None = None
except Exception as _exc:
    _service = None  # type: ignore[assignment]
    _init_error = str(_exc)

# Load logo SVG
_LOGO_SVG: str | None = None
try:
    _logo_path = _PROJECT_DIR / "kimi-with-icon-light.svg"
    if _logo_path.exists():
        _LOGO_SVG = _logo_path.read_text(encoding="utf-8")
except Exception:
    pass

MAX_BODY_BYTES = 8 * 1024 * 1024


# ---------------------------------------------------------------------------
# Vercel handler — class name MUST be lowercase ``handler``
# ---------------------------------------------------------------------------
class handler(BaseHTTPRequestHandler):
    """Serverless HTTP handler compatible with Vercel Python runtime."""

    server_version = "OnCallAssistant/2.0"

    # -- GET -----------------------------------------------------------------

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/":
                self._send_html(_redirect_page("/v1"))
            elif path == "/health":
                if _init_error:
                    self._send_json({"status": "error", "init_error": _init_error}, status=500)
                else:
                    self._send_json({"status": "ok", **_service.status()})
            elif path == "/v1":
                self._send_html(render_search_page("v1"))
            elif path == "/v2":
                self._send_html(render_search_page("v2"))
            elif path == "/v3":
                self._send_html(render_chat_page())
            elif path == "/v1/search":
                q = _query_value(parsed.query)
                self._send_json({"query": q, "results": _service.keyword_search(q)})
            elif path == "/v2/search":
                q = _query_value(parsed.query)
                self._send_json({"query": q, "results": _service.semantic_search(q)})
            elif path == "/v3/sessions":
                sessions = [
                    {
                        "session_id": s.session_id,
                        "turns": len(s.turns),
                        "facts": s.facts,
                        "updated_at": s.updated_at,
                    }
                    for s in _service.memory.list_sessions()
                ]
                self._send_json({"sessions": sessions})
            elif path == "/logo.svg" and _LOGO_SVG:
                body = _LOGO_SVG.encode("utf-8")
                self.send_response(200)
                self.send_header("content-type", "image/svg+xml; charset=utf-8")
                self.send_header("content-length", str(len(body)))
                self.send_header("cache-control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(body)
            elif path.startswith("/doc/"):
                doc_id = path[5:].removesuffix(".html")
                doc = _service.documents.get(doc_id)
                if doc:
                    fpath = _service.data_dir / doc.filename
                    if fpath.exists():
                        raw_html = fpath.read_text(encoding="utf-8", errors="replace")
                        body = raw_html.encode("utf-8")
                        self.send_response(200)
                        self.send_header("content-type", "text/html; charset=utf-8")
                        self.send_header("content-length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                self._send_json({"error": "document not found"}, status=HTTPStatus.NOT_FOUND)
            else:
                self._send_json({"error": "not found", "path": path}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    # -- POST ----------------------------------------------------------------

    def do_POST(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/v1/documents":
                payload = self._read_json()
                doc_id = str(payload.get("id", "")).strip().lower()
                html = str(payload.get("html", ""))
                if not doc_id or not html:
                    self._send_json({"error": "id and html are required"}, status=400)
                    return
                doc = _service.add_document(doc_id, html)
                self._send_json({"id": doc.doc_id, "title": doc.title}, status=201)
            elif path == "/v3/chat":
                payload = self._read_json()
                message = str(payload.get("message", "")).strip()
                session_id = payload.get("session_id") or None
                if not message:
                    self._send_json({"error": "message is required"}, status=400)
                    return
                self._send_json(_service.chat(message, session_id=session_id))
            elif path == "/v3/reset":
                payload = self._read_json()
                session_id = payload.get("session_id")
                if session_id:
                    _service.reset_session(session_id)
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "not found", "path": path}, status=HTTPStatus.NOT_FOUND)
        except json.JSONDecodeError:
            self._send_json({"error": "invalid json"}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    # -- helpers -------------------------------------------------------------

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("content-length", "0") or "0")
        if length > MAX_BODY_BYTES:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = _json_bytes(payload)
        self.send_response(status)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.send_header("access-control-allow-origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = 200) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "text/html; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress default stderr logging in serverless
        pass
