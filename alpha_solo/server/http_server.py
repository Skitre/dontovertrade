"""Pure-stdlib `ThreadingHTTPServer` REST + SSE handler for AlphaTrader-Solo."""

from __future__ import annotations

import json
import queue
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from alpha_solo.server.cockpit_service import CockpitService

WEB_ROOT = (Path(__file__).resolve().parent.parent / "web").resolve()

MIME_TYPES: Dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


class AlphaSoloHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP/SSE server bound to a single `CockpitService` instance."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        service: CockpitService,
        sse_keepalive_sec: float = 10.0,
    ) -> None:
        self.service = service
        self.sse_keepalive_sec = max(0.5, float(sse_keepalive_sec))
        super().__init__(server_address, AlphaSoloRequestHandler)

    def shutdown(self) -> None:
        self.service.broadcaster.close_all()
        super().shutdown()

    def server_close(self) -> None:
        self.service.close()
        super().server_close()


class AlphaSoloRequestHandler(BaseHTTPRequestHandler):
    """Handles static cockpit assets, JSON REST endpoints, and `/api/events` SSE streams."""

    protocol_version = "HTTP/1.1"

    @property
    def cockpit(self) -> CockpitService:
        return self.server.service  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        # Keep stdout clean during interactive runs and unit tests
        return

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, content: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        if not raw.strip():
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("JSON 请求体必须为对象")
        return parsed

    # -------------------------------------------------------------------------
    # GET Routes
    # -------------------------------------------------------------------------

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path in {"/", "/index.html"}:
                index_file = WEB_ROOT / "index.html"
                if not index_file.is_file():
                    self._send_json({"ok": False, "error": "index.html not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(index_file.read_bytes(), MIME_TYPES[".html"])
                return

            if path.startswith("/static/"):
                rel_name = path[len("/static/") :]
                target = (WEB_ROOT / rel_name).resolve()
                if not str(target).startswith(str(WEB_ROOT)) or not target.is_file():
                    self._send_json({"ok": False, "error": f"Static asset {rel_name!r} not found"}, HTTPStatus.NOT_FOUND)
                    return
                mime = MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                self._send_bytes(target.read_bytes(), mime)
                return

            if path == "/api/state":
                self._send_json(self.cockpit.get_state())
                return

            if path == "/api/klines":
                sym = (qs.get("symbol") or ["BTCUSDT"])[0]
                interval = (qs.get("interval") or ["5m"])[0]
                limit = int((qs.get("limit") or ["100"])[0])
                self._send_json(self.cockpit.get_klines_bundle(symbol=sym, interval=interval, limit=limit))
                return

            if path == "/api/events":
                self._handle_sse_stream()
                return

            self._send_json({"ok": False, "error": f"Unknown endpoint {path}"}, HTTPStatus.NOT_FOUND)

        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def _handle_sse_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        sub_q = self.cockpit.broadcaster.subscribe()
        keepalive_sec = float(getattr(self.server, "sse_keepalive_sec", 10.0))
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                try:
                    frame = sub_q.get(timeout=keepalive_sec)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue

                if frame is None:
                    break

                ev_name = str(frame.get("event") or "MESSAGE")
                data_json = json.dumps(frame, ensure_ascii=False)
                chunk = f"event: {ev_name}\ndata: {data_json}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.cockpit.broadcaster.unsubscribe(sub_q)

    # -------------------------------------------------------------------------
    # POST Routes
    # -------------------------------------------------------------------------

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            if path == "/api/config":
                self._send_json(self.cockpit.update_config(body))
                return

            if path == "/api/owner-note":
                note = str(body.get("note") if "note" in body else body.get("owner_note", ""))
                self._send_json(self.cockpit.set_owner_note(note))
                return

            if path == "/api/trader/wake":
                wake_kind = str(body.get("wake_kind") or "MANUAL_WAKE")
                symbol = body.get("symbol")
                owner_note = body.get("owner_note")
                self._send_json(
                    self.cockpit.trigger_wakeup(
                        wake_kind=wake_kind,
                        symbol=str(symbol) if symbol else None,
                        owner_note=str(owner_note) if owner_note else None,
                    )
                )
                return

            if path == "/api/sim/step":
                bars = int(body.get("bars", 1))
                auto_wake = bool(body.get("auto_wake", False))
                bias_pct = float(body["bias_pct"]) if body.get("bias_pct") is not None else None
                self._send_json(
                    self.cockpit.step_simulation(bars=bars, auto_wake=auto_wake, bias_pct=bias_pct)
                )
                return

            if path == "/api/manual/trade":
                self._send_json(self.cockpit.execute_manual_trade(body))
                return

            if path == "/api/trades/debrief":
                self._send_json(self.cockpit.debrief_closed_trades(body))
                return

            if path == "/api/sim/reset":
                init_bal = float(body.get("initial_balance", 100000.0))
                self._send_json(self.cockpit.reset_simulation(initial_balance=init_bal))
                return

            if path == "/api/market/live":
                self._send_json(self.cockpit.switch_to_live_market())
                return

            self._send_json({"ok": False, "error": f"Unknown POST endpoint {path}"}, HTTPStatus.NOT_FOUND)

        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: Optional[str] = "data/alpha_solo.db",
    allow_network: bool = True,
    initial_balance: float = 100000.0,
    sse_keepalive_sec: float = 10.0,
) -> AlphaSoloHTTPServer:
    service = CockpitService(
        db_path=db_path,
        allow_network=allow_network,
        initial_balance=initial_balance,
    )
    return AlphaSoloHTTPServer((host, int(port)), service=service, sse_keepalive_sec=sse_keepalive_sec)
