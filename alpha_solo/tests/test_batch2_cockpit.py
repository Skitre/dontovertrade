"""End-to-end automated tests for Batch 2: Single-User Web Cockpit & HTTP/SSE Server."""

from __future__ import annotations

import http.client
import json
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from alpha_solo.market.feed import BinanceMarketFeed
from alpha_solo.server.http_server import create_http_server


class TestBatch2CockpitServer(unittest.TestCase):
    """Spins up the real ThreadingHTTPServer on 127.0.0.1:0 (offline deterministic mode) and exercises REST + SSE."""

    def setUp(self) -> None:
        self.server = create_http_server(
            host="127.0.0.1",
            port=0,
            db_path=":memory:",
            allow_network=False,
            initial_balance=100000.0,
            sse_keepalive_sec=0.6,
        )
        host, port = self.server.server_address[:2]
        self.host = str(host)
        self.port = int(port)
        self.base_url = f"http://{self.host}:{self.port}"
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=3.0)

    # -------------------------------------------------------------------------
    # HTTP Test Helpers
    # -------------------------------------------------------------------------

    def _get_raw(self, path: str) -> Tuple[int, str, bytes]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read()
        except urllib.error.HTTPError as err:
            with err:
                return err.code, err.headers.get("Content-Type", ""), err.read()

    def _get_json(self, path: str) -> Tuple[int, Dict[str, Any]]:
        status, _, raw = self._get_raw(path)
        return status, json.loads(raw.decode("utf-8"))

    def _post_json(self, path: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
        body = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            with err:
                return err.code, json.loads(err.read().decode("utf-8"))

    # -------------------------------------------------------------------------
    # 1. Static Assets & Initial State / Klines Tests
    # -------------------------------------------------------------------------

    def test_static_assets_and_initial_cockpit_views(self) -> None:
        st_idx, ct_idx, html_bytes = self._get_raw("/")
        self.assertEqual(st_idx, 200)
        self.assertIn("text/html", ct_idx)
        html_text = html_bytes.decode("utf-8")
        self.assertIn("DONTOVERTRADE", html_text)
        self.assertIn("kline-canvas", html_text)

        st_js, ct_js, js_bytes = self._get_raw("/static/app.js")
        self.assertEqual(st_js, 200)
        self.assertIn("application/javascript", ct_js)
        self.assertIn("EventSource", js_bytes.decode("utf-8"))

        st_css, ct_css, css_bytes = self._get_raw("/static/styles.css")
        self.assertEqual(st_css, 200)
        self.assertIn("text/css", ct_css)
        css_text = css_bytes.decode("utf-8")
        self.assertIn("#FAF9F5", css_text)
        self.assertIn("#D97757", css_text)

        # Verify path traversal is blocked
        st_trav, _, _ = self._get_raw("/static/../run.py")
        self.assertEqual(st_trav, 404)

        # Verify GET /api/state
        st_state, state = self._get_json("/api/state")
        self.assertEqual(st_state, 200)
        self.assertTrue(state["ok"])
        self.assertEqual(state["account"]["equity"], 100000.0)
        self.assertTrue(state["harness_enabled"])
        self.assertEqual(state["config"]["agent_mode"], "builtin")
        self.assertEqual(len(state["skills_catalog"]), 20)
        self.assertGreaterEqual(len(state["experiences"]), 2)
        self.assertIn("#1", state["experience_memory"])
        self.assertIn("#2", state["experience_memory"])
        self.assertIn("BTCUSDT", state["quotes"])

        # Verify GET /api/klines
        st_kl, kl = self._get_json("/api/klines?symbol=BTCUSDT&interval=5m&limit=60")
        self.assertEqual(st_kl, 200)
        self.assertTrue(kl["ok"])
        self.assertEqual(kl["symbol"], "BTCUSDT")
        self.assertEqual(len(kl["bars"]), 60)
        self.assertIn("ema9", kl["indicators"])
        self.assertIn("window_high", kl["structure"])
        self.assertIn("mark_price", kl["snapshot"])
        self.assertIsNone(kl["entry_price"])

    # -------------------------------------------------------------------------
    # 2. Owner Note + Wakeup + Sim Step + Config + Reset Flow
    # -------------------------------------------------------------------------

    def test_owner_note_wakeup_and_sim_step_auto_wake(self) -> None:
        # 1. Queue Owner Note
        st_note, note_res = self._post_json(
            "/api/owner-note",
            {"note": "优先核查 BTCUSDT 5m 趋势结构并遵守经验账本纪律"},
        )
        self.assertEqual(st_note, 200)
        self.assertEqual(note_res["owner_note"], "优先核查 BTCUSDT 5m 趋势结构并遵守经验账本纪律")

        # 2. Trigger AI Wakeup -> atomically consumes owner_note & runs Two-Stage unlock
        st_wake, wake_res = self._post_json("/api/trader/wake", {"wake_kind": "MANUAL_WAKE"})
        self.assertEqual(st_wake, 200)
        outcome = wake_res["outcome"]
        self.assertEqual(outcome["consumed_owner_note"], "优先核查 BTCUSDT 5m 趋势结构并遵守经验账本纪律")
        self.assertTrue(outcome["two_stage_triggered"])
        self.assertTrue(outcome["stage2_unlocked"])
        self.assertIsNone(wake_res["state"]["owner_note"])
        self.assertGreaterEqual(len(wake_res["state"]["decisions"]), 1)
        # Verify #1 experience citation was tracked
        exp_1 = next(e for e in wake_res["state"]["experiences"] if e["exp_id"] == 1)
        self.assertGreaterEqual(exp_1["citations_count"], 1)

        # 3. Step Simulation by 2 bars with auto_wake=True
        st_step, step_res = self._post_json("/api/sim/step", {"bars": 2, "auto_wake": True})
        self.assertEqual(st_step, 200)
        self.assertEqual(step_res["bars_stepped"], 2)
        self.assertIsNotNone(step_res["wake_outcome"])
        self.assertGreaterEqual(len(step_res["state"]["decisions"]), 2)

        # 4. Update Config (toggle harness, mask BYOK key, reject >3 whitelist)
        st_cfg, cfg_res = self._post_json(
            "/api/config",
            {
                "agent_mode": "byok",
                "harness_enabled": False,
                "leverage_max": 12,
                "margin_pct_max": 20.0,
                "symbol_whitelist": ["BTCUSDT", "ETHUSDT"],
                "byok": {
                    "base_url": "http://127.0.0.1:8000/v1",
                    "model": "Qwen/Qwen3-8B",
                    "api_key": "sk-secret1234567890",
                },
            },
        )
        self.assertEqual(st_cfg, 200)
        self.assertFalse(cfg_res["config"]["harness_enabled"])
        self.assertEqual(cfg_res["config"]["agent_mode"], "byok")
        self.assertEqual(cfg_res["config"]["byok"]["api_key_masked"], "sk-s****7890")
        self.assertEqual(cfg_res["config"]["risk_config"]["leverage_max"], 12)
        self.assertEqual(cfg_res["config"]["risk_config"]["symbol_whitelist"], ["BTCUSDT", "ETHUSDT"])

        # Reject >3 symbols in whitelist
        st_bad, bad_res = self._post_json(
            "/api/config",
            {"symbol_whitelist": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]},
        )
        self.assertEqual(st_bad, 400)
        self.assertFalse(bad_res["ok"])

        # Restore builtin + harness ON
        self._post_json("/api/config", {"agent_mode": "builtin", "harness_enabled": True})

    # -------------------------------------------------------------------------
    # 3. Manual Trade + Flash Jump Drift Gate + Close + Debrief + Reset
    # -------------------------------------------------------------------------

    def test_manual_trade_debrief_and_reset(self) -> None:
        # 1. Manual Open LONG on BTCUSDT
        st_open, open_res = self._post_json(
            "/api/manual/trade",
            {"action": "OPEN", "symbol": "BTCUSDT", "side": "LONG", "leverage": 5},
        )
        self.assertEqual(st_open, 200)
        positions = open_res["state"]["account"]["positions"]
        self.assertEqual(len(positions), 1)
        pid = positions[0]["position_id"]

        # Klines endpoint now exposes active Entry / SL / TP overlays & B marker
        _, kl = self._get_json("/api/klines?symbol=BTCUSDT&interval=5m&limit=50")
        self.assertIsNotNone(kl["entry_price"])
        self.assertIsNotNone(kl["stop_loss_price"])
        self.assertGreaterEqual(len(kl["take_profits"]), 1)
        self.assertTrue(any(m["side"] == "B" for m in kl["fill_markers"]))

        # 2. Step 2 bars so holding window has OHLCV path for CaseFileReplay
        self._post_json("/api/sim/step", {"bars": 2, "auto_wake": False, "bias_pct": 0.4})

        # 3. Flash price jump test
        st_jmp, jmp_res = self._post_json(
            "/api/manual/trade",
            {"symbol": "BTCUSDT", "inject_price_jump_pct": 1.2},
        )
        self.assertEqual(st_jmp, 200)
        self.assertGreater(jmp_res["jump"]["new_mark_price"], jmp_res["jump"]["old_mark_price"])

        # 4. Manual Close position
        st_close, close_res = self._post_json(
            "/api/manual/trade",
            {"action": "CLOSE", "position_id": pid},
        )
        self.assertEqual(st_close, 200)
        self.assertEqual(len(close_res["state"]["account"]["positions"]), 0)
        closed_list = close_res["state"]["closed_positions"]
        self.assertEqual(len(closed_list), 1)
        self.assertIn("replay", closed_list[0])
        self.assertEqual(len(closed_list[0]["replay"]["width_outcomes"]), 4)

        # 5. Post-trade Counterfactual Debrief -> settles into ExperienceLedger
        st_deb, deb_res = self._post_json("/api/trades/debrief", {"position_id": pid})
        self.assertEqual(st_deb, 200)
        self.assertIsNotNone(deb_res["replay_report"])
        self.assertEqual(deb_res["replay_report"]["position_id"], pid)
        self.assertIsNotNone(deb_res["settlement"])
        self.assertGreaterEqual(len(deb_res["experiences"]), 3)

        # 6. Reset simulation account back to $100,000
        st_rst, rst_res = self._post_json("/api/sim/reset", {})
        self.assertEqual(st_rst, 200)
        self.assertEqual(rst_res["state"]["account"]["equity"], 100000.0)
        self.assertEqual(len(rst_res["state"]["closed_positions"]), 0)

    # -------------------------------------------------------------------------
    # 4. Real-Time SSE Stream (/api/events) Verification
    # -------------------------------------------------------------------------

    def test_sse_event_stream_during_live_wakeup_and_drift_gate(self) -> None:
        connected_flag = threading.Event()
        wake_done_flag = threading.Event()
        received_events: List[Dict[str, Any]] = []
        saw_keepalive = threading.Event()

        def sse_reader() -> None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=8.0)
            try:
                conn.request("GET", "/api/events")
                resp = conn.getresponse()
                if resp.status != 200:
                    return
                while not wake_done_flag.is_set():
                    raw_line = resp.fp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line == ": connected":
                        connected_flag.set()
                    elif line == ": keepalive":
                        saw_keepalive.set()
                    elif line.startswith("data: "):
                        obj = json.loads(line[len("data: ") :])
                        received_events.append(obj)
                        if obj.get("event") == "WAKE_COMPLETE":
                            wake_done_flag.set()
            finally:
                conn.close()

        reader_t = threading.Thread(target=sse_reader, daemon=True)
        reader_t.start()

        self.assertTrue(connected_flag.wait(timeout=3.0), "SSE stream did not emit ': connected'")

        # Wait briefly so periodic keepalive (0.6s) is also exercised
        time.sleep(0.75)

        # Arm a flash drift test + trigger wakeup so SKILL_LOADED, GATE_BLOCKED (if opening), WAKE_START, WAKE_COMPLETE stream over SSE
        self._post_json(
            "/api/manual/trade",
            {"symbol": "BTCUSDT", "inject_price_jump_pct": -1.5, "arm_drift_gate": True},
        )
        st_wake, _ = self._post_json("/api/trader/wake", {"wake_kind": "MANUAL_WAKE"})
        self.assertEqual(st_wake, 200)

        self.assertTrue(wake_done_flag.wait(timeout=4.0), "Did not receive WAKE_COMPLETE over SSE")
        reader_t.join(timeout=2.0)

        self.assertTrue(saw_keepalive.is_set(), "Expected ': keepalive' comment on idle SSE stream")
        ev_names = [e.get("event") for e in received_events]
        self.assertIn("WAKE_START", ev_names)
        self.assertIn("SKILL_LOADED", ev_names)
        self.assertIn("MODEL_STEP", ev_names)
        self.assertIn("WAKE_COMPLETE", ev_names)

    # -------------------------------------------------------------------------
    # 5. Live Bar Refresh, Rollover & Sandbox -> Live Mode Switch
    # -------------------------------------------------------------------------

    def test_refresh_live_bar_and_market_live_endpoint(self) -> None:
        # Offline feed cleanly returns None on refresh_live_bar
        offline_feed = BinanceMarketFeed(allow_network=False)
        self.assertIsNone(offline_feed.refresh_live_bar("BTCUSDT", "5m"))

        # Mocked network feed updates forming bar in-place AND rolls over when open_time advances
        live_feed = BinanceMarketFeed(allow_network=True)
        live_feed.preload_klines(
            "BTCUSDT",
            "5m",
            [
                {
                    "symbol": "BTCUSDT",
                    "interval": "5m",
                    "open_time": 1000,
                    "open": 64000.0,
                    "high": 64100.0,
                    "low": 63950.0,
                    "close": 64020.0,
                    "volume": 12.0,
                    "close_time": 1299,
                }
            ],
        )

        # In-place forming candle update
        with mock.patch.object(
            live_feed,
            "_http_get",
            return_value=[[1000, "64000.0", "64250.0", "63950.0", "64210.5", "28.4", 1299]],
        ):
            tick1 = live_feed.refresh_live_bar("BTCUSDT", "5m")
            self.assertIsNotNone(tick1)
            self.assertEqual(tick1["mark_price"], 64210.5)
            self.assertIsNone(tick1["rolled_prev_bar"])
            self.assertEqual(len(live_feed._kline_cache[("BTCUSDT", "5m")]), 1)
            self.assertEqual(live_feed._kline_cache[("BTCUSDT", "5m")][-1]["high"], 64250.0)

        # Bar rollover when new open_time arrives
        with mock.patch.object(
            live_feed,
            "_http_get",
            return_value=[
                [1000, "64000.0", "64260.0", "63950.0", "64220.0", "31.0", 1299],
                [1300, "64220.0", "64300.0", "64200.0", "64288.0", "5.2", 1599],
            ],
        ):
            tick2 = live_feed.refresh_live_bar("BTCUSDT", "5m")
            self.assertIsNotNone(tick2)
            self.assertEqual(tick2["mark_price"], 64288.0)
            self.assertIsNotNone(tick2["rolled_prev_bar"])
            self.assertEqual(tick2["rolled_prev_bar"]["close"], 64220.0)
            self.assertEqual(len(live_feed._kline_cache[("BTCUSDT", "5m")]), 2)

        # Replay override blocks refresh_live_bar until exit_replay_override() is called
        live_feed.set_quote_override("BTCUSDT", 65000.0)
        self.assertIsNone(live_feed.refresh_live_bar("BTCUSDT", "5m"))
        live_feed.exit_replay_override("BTCUSDT")
        self.assertNotIn("BTCUSDT", live_feed._quote_overrides)

        # Verify POST /api/sim/step enters SANDBOX_REPLAY and POST /api/market/live clears overrides cleanly
        _, step_res = self._post_json("/api/sim/step", {"bars": 1, "auto_wake": False})
        self.assertEqual(step_res["state"]["market_mode"], "SANDBOX_REPLAY")
        self.assertIn("BTCUSDT", self.server.service.feed._quote_overrides)

        st_live, live_res = self._post_json("/api/market/live", {})
        self.assertEqual(st_live, 200)
        self.assertTrue(live_res["ok"])
        self.assertEqual(len(self.server.service.feed._quote_overrides), 0)


if __name__ == "__main__":
    unittest.main()
