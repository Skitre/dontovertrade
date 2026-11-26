"""`CockpitService` & `SSEBroadcaster`: Single-user state orchestrator and real-time event hub.

Wires together `BinanceMarketFeed`, `SimTradingLedger`, `TraderWakeupHarness`, `ExperienceLedger`,
`CaseFileReplay`, `BuiltinSkillTraderAgent`, and `ByokOpenAITraderAgent` using 100% Python stdlib.
"""

from __future__ import annotations

import copy
import json
import queue
import random
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from alpha_solo.agents.builtin_trader import BuiltinSkillTraderAgent
from alpha_solo.agents.byok_llm_trader import ByokOpenAITraderAgent
from alpha_solo.harness.experience_ledger import ExperienceLedger
from alpha_solo.harness.skills import list_skill_summaries
from alpha_solo.harness.trade_guard import PLAY_TYPES, TraderRiskConfig, floor_to_qty_step
from alpha_solo.harness.trader_harness import TraderWakeupHarness
from alpha_solo.market.feed import INTERVAL_MS, BinanceMarketFeed
from alpha_solo.market.indicators import compute_indicators, compute_kline_structure
from alpha_solo.sim.case_replay import CaseFileReplay
from alpha_solo.sim.ledger import SimTradingLedger


def _mask_api_key(raw_key: str) -> str:
    k = str(raw_key or "").strip()
    if not k or k.upper() == "EMPTY":
        return k or ""
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:4]}****{k[-4:]}"


class SSEBroadcaster:
    """Thread-safe Server-Sent Events pub/sub hub supporting clean disconnect and shutdown."""

    def __init__(self, max_queue_size: int = 256) -> None:
        self.max_queue_size = max(16, int(max_queue_size))
        self._lock = threading.Lock()
        self._subscribers: Set[queue.Queue[Optional[Dict[str, Any]]]] = set()
        self._closed = False

    def subscribe(self) -> queue.Queue[Optional[Dict[str, Any]]]:
        q: queue.Queue[Optional[Dict[str, Any]]] = queue.Queue(maxsize=self.max_queue_size)
        with self._lock:
            if self._closed:
                q.put_nowait(None)
                return q
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[Optional[Dict[str, Any]]]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def publish_frame(self, frame: Dict[str, Any]) -> None:
        payload = dict(frame)
        payload.setdefault("event", "MESSAGE")
        payload.setdefault("ts_ms", int(time.time() * 1000))
        with self._lock:
            targets = list(self._subscribers)
        for q in targets:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass

    def publish(self, event_type: str, data: Optional[Dict[str, Any]] = None) -> None:
        frame = {"event": str(event_type), "ts_ms": int(time.time() * 1000)}
        if data:
            frame.update(data)
        self.publish_frame(frame)

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            targets = list(self._subscribers)
            self._subscribers.clear()
        for q in targets:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(None)
                except Exception:
                    pass


class CockpitService:
    """Single-user cockpit service coordinating live/simulated market data, AI wakeups, and debriefs."""

    def __init__(
        self,
        db_path: Optional[str] = "data/alpha_solo.db",
        allow_network: bool = True,
        initial_balance: float = 100000.0,
        seed: int = 42,
    ) -> None:
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self.db_path = db_path
        self.initial_balance = float(initial_balance)
        self.seed = int(seed)
        self._rng = random.Random(self.seed ^ 0xA1FA)
        self._step_counter = 0

        self.broadcaster = SSEBroadcaster()
        self.feed = BinanceMarketFeed(allow_network=allow_network, seed=self.seed)
        self.ledger = SimTradingLedger(db_path=db_path, initial_balance=self.initial_balance)
        self.risk_config = TraderRiskConfig(
            min_stop_atr_mult=1.0,
            reentry_cooldown_sec=300,
            min_hold_before_manual_close_sec=180,
            min_market_entry_adx=18.0,
        )
        self.experience_ledger = ExperienceLedger()
        self._seed_initial_experiences()

        self.harness = TraderWakeupHarness(
            feed=self.feed,
            ledger=self.ledger,
            risk_config=self.risk_config,
            experience_ledger=self.experience_ledger,
            harness_enabled=True,
            max_model_calls=12,
            event_callback=self._on_harness_event,
        )

        self.agent_mode: str = "builtin"  # "builtin" | "byok"
        self.byok_settings: Dict[str, Any] = {
            "base_url": "http://127.0.0.1:18000/v1",
            "api_key": "EMPTY",
            "model": "AlphaTrader-Qwen3-8B-OPD",
            "temperature": 0.0,
        }
        self.builtin_agent = BuiltinSkillTraderAgent()
        self.byok_agent = self._create_byok_agent()

        self._wake_lock = threading.Lock()
        self._wake_in_progress = False
        self._armed_drift_gate: Optional[Tuple[str, float]] = None

        self._debriefed_position_ids: Set[int] = set()
        self._replay_cache: Dict[int, Dict[str, Any]] = {}

        self.market_mode: str = "LIVE" if allow_network else "SANDBOX_REPLAY"
        self.active_chart_symbol: str = "BTCUSDT"
        self.active_chart_interval: str = "5m"
        self._stop_event = threading.Event()
        self._live_tick_seq = 0
        self._last_5m_bucket: Optional[int] = None
        self.autopilot_enabled: bool = False
        self.autopilot_mode: str = "bar_close"  # "bar_close" | "fast_25s"
        self._last_autopilot_wake_ts: float = 0.0
        self._ticker_thread: Optional[threading.Thread] = None

        self._prime_whitelist_quotes()

        if allow_network:
            self._ticker_thread = threading.Thread(
                target=self._live_ticker_loop,
                name="AlphaSoloLiveTicker",
                daemon=True,
            )
            self._ticker_thread.start()

    def _seed_initial_experiences(self) -> None:
        """Pre-seed 2 realistic initial entries (#1, #2) so Experience Ledger & wakeup citations work out of the box."""
        e1 = self.experience_ledger.upsert_entry(
            pattern_key="RULE:TREND_EMA_ALIGNMENT",
            statement="5m EMA9/EMA21 同向排列且资金费率未过热（|funding|<=0.08%）时顺势建仓期望显著为正，浮盈达 +1R 须及时上移保护止损。",
            kind="RULE",
            direction="OPPORTUNITY",
            pinned=True,
        )
        e1.total_trades = 6
        e1.total_net_pnl = 1485.60

        e2 = self.experience_ledger.upsert_entry(
            pattern_key="RULE:CHOP_SQUEEZE_RESTRICTION",
            statement="ADX<12 且布林带极度收敛区间严禁无结构突破市价追单，须改用上下轨 TOUCH 盯盘预警守株待兔。",
            kind="RULE",
            direction="RESTRICTION",
            pinned=True,
        )
        e2.total_trades = 5
        e2.total_net_pnl = -642.30

    def _create_byok_agent(self) -> ByokOpenAITraderAgent:
        model_id = str(self.byok_settings.get("model") or "AlphaTrader-Qwen3-8B-OPD")
        extra_body: Dict[str, Any] = {}
        if any(tag in model_id.lower() for tag in ("qwen", "alphatrader")):
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        return ByokOpenAITraderAgent(
            base_url=str(self.byok_settings.get("base_url") or "http://127.0.0.1:18000/v1"),
            api_key=str(self.byok_settings.get("api_key") or "EMPTY"),
            model=model_id,
            temperature=float(self.byok_settings.get("temperature", 0.0)),
            max_tokens=512,
            timeout_sec=60.0,
            extra_body=extra_body,
        )

    def _prime_whitelist_quotes(self) -> None:
        """Ensure klines and authoritative mark_prices are initialized for all whitelisted symbols."""
        for sym in self.harness.risk_config.symbol_whitelist:
            bars = self.feed.get_klines(sym, "5m", limit=120)
            snap = self.feed.get_market_snapshot(sym)
            bar_ts = int(bars[-1]["close_time"]) if bars else int(snap.get("timestamp_ms") or time.time() * 1000)
            self.ledger.update_mark_price(sym, float(snap["mark_price"]), ts_ms=bar_ts)

    def _ensure_symbol_mark(self, symbol: str) -> float:
        sym = symbol.strip().upper()
        if sym in self.ledger.mark_prices:
            return float(self.ledger.mark_prices[sym])
        snap = self.feed.get_market_snapshot(sym)
        self.ledger.update_mark_price(sym, float(snap["mark_price"]), ts_ms=int(snap.get("timestamp_ms") or self.ledger.now_ms))
        return float(self.ledger.mark_prices[sym])

    def _on_harness_event(self, ev: Dict[str, Any]) -> None:
        # Optional one-shot mid-wakeup drift trigger armed from UI to demonstrate QuoteDriftGate live
        if ev.get("event") == "TOOL_RESULT" and self._armed_drift_gate is not None:
            batch_tools = ev.get("batch_tools") or ([ev.get("tool")] if ev.get("tool") else [])
            if "market_snapshot" in batch_tools:
                sym, pct = self._armed_drift_gate
                self._armed_drift_gate = None
                self._apply_price_jump_internal(sym, pct)
        self.broadcaster.publish_frame(ev)

    def get_owner_note(self) -> Optional[str]:
        with self.harness._note_lock:
            return self.harness._pending_owner_note

    def get_config_snapshot(self) -> Dict[str, Any]:
        raw_key = str(self.byok_settings.get("api_key") or "")
        byok_view = {
            "base_url": str(self.byok_settings.get("base_url") or "http://localhost:8000/v1"),
            "model": str(self.byok_settings.get("model") or "Qwen/Qwen3-8B"),
            "api_key_masked": _mask_api_key(raw_key),
            "has_api_key": bool(raw_key and raw_key.upper() != "EMPTY"),
        }
        rc = self.harness.risk_config
        anti_churn_on = bool(
            rc.min_stop_atr_mult > 0
            or rc.reentry_cooldown_sec > 0
            or rc.min_market_entry_adx > 0
        )
        return {
            "agent_mode": self.agent_mode,
            "byok": byok_view,
            "harness_enabled": bool(self.harness.harness_enabled),
            "anti_churn_enabled": anti_churn_on,
            "autopilot_enabled": bool(self.autopilot_enabled),
            "autopilot_mode": self.autopilot_mode,
            "last_autopilot_wake_ms": int(self._last_autopilot_wake_ts * 1000),
            "risk_config": rc.to_dict(),
            "offline": not bool(self.feed.allow_network),
            "market_mode": self.market_mode,
        }

    def _build_enriched_account(self) -> Dict[str, Any]:
        acct = self.ledger.account_snapshot()
        unrealized_pnl = round(
            sum(float(p.get("unrealized_pnl", 0.0)) for p in acct.get("positions", [])),
            2,
        )
        return_pct = round(
            (float(acct["equity"]) - self.ledger.initial_balance)
            / max(1e-9, self.ledger.initial_balance)
            * 100.0,
            2,
        )
        acct_enriched = dict(acct)
        acct_enriched["initial_balance"] = round(self.ledger.initial_balance, 2)
        acct_enriched["unrealized_pnl"] = unrealized_pnl
        acct_enriched["return_pct"] = return_pct
        acct_enriched["plans"] = copy.deepcopy(self.ledger.plans)
        return acct_enriched

    def _check_live_intrabar_triggers(self, sym: str, price: float, ts_ms: int) -> List[Dict[str, Any]]:
        """Check intrabar limit fills, SL/TP/Liquidation, and TOUCH/AT_TIME watches on a live price tick."""
        events: List[Dict[str, Any]] = []
        with self.ledger._lock:
            self.ledger.now_ms = int(ts_ms)
            # 1. Open limit orders strictly crossed by live price
            for oid in list(self.ledger.open_orders.keys()):
                od = self.ledger.open_orders[oid]
                if od["symbol"] != sym:
                    continue
                lim = float(od["limit_price"])
                crossed = (price < lim) if od["side"] == "LONG" else (price > lim)
                if crossed:
                    evs = self.ledger.step_bar(
                        {
                            "symbol": sym,
                            "open_time": ts_ms,
                            "close_time": ts_ms,
                            "open": price,
                            "high": price,
                            "low": price,
                            "close": price,
                            "volume": 0.0,
                        }
                    )
                    events.extend(evs)
                    return events

            # 2. Positions hitting SL / TP / Liquidation or TOUCH / AT_TIME watches
            needs_tick_eval = False
            for pos in self.ledger.positions.values():
                if pos["symbol"] != sym:
                    continue
                is_long = pos["side"] == "LONG"
                sl = float(pos["stop_loss_price"])
                if (is_long and price <= sl) or ((not is_long) and price >= sl):
                    needs_tick_eval = True
                    break
                for rung in pos.get("take_profits", []):
                    tp_px = float(rung["price"])
                    if (is_long and price >= tp_px) or ((not is_long) and price <= tp_px):
                        needs_tick_eval = True
                        break

            if not needs_tick_eval:
                for w in self.ledger.watches:
                    if w["status"] != "ARMED" or w["symbol"] != sym:
                        continue
                    kind = w["kind"]
                    lvl = w.get("level")
                    if (
                        (kind == "TOUCH_ABOVE" and lvl is not None and price >= float(lvl))
                        or (kind == "TOUCH_BELOW" and lvl is not None and price <= float(lvl))
                        or (kind == "AT_TIME" and w.get("at_ms") is not None and ts_ms >= int(w["at_ms"]))
                    ):
                        needs_tick_eval = True
                        break

            if needs_tick_eval:
                events.extend(
                    self.ledger.step_bar(
                        {
                            "symbol": sym,
                            "open_time": ts_ms,
                            "close_time": ts_ms,
                            "open": price,
                            "high": price,
                            "low": price,
                            "close": price,
                            "volume": 0.0,
                        }
                    )
                )
            else:
                self.ledger.update_mark_price(sym, price, ts_ms=ts_ms)
        return events

    def _poll_live_tick_once(self) -> Optional[Dict[str, Any]]:
        if self.market_mode != "LIVE" or not self.feed.allow_network:
            return None

        sym = self.active_chart_symbol
        iv = self.active_chart_interval
        tick = self.feed.refresh_live_bar(sym, iv)
        if tick is None:
            return None

        self._live_tick_seq += 1
        mark_px = float(tick["mark_price"])
        ts_ms = int(tick["timestamp_ms"])
        triggered: List[Dict[str, Any]] = []

        cur_5m_bucket = ts_ms // INTERVAL_MS["5m"]
        bar_closed_5m = bool(
            (self._last_5m_bucket is not None and cur_5m_bucket > self._last_5m_bucket)
            or (tick.get("rolled_prev_bar") is not None and iv == "5m")
        )
        self._last_5m_bucket = cur_5m_bucket

        if tick.get("rolled_prev_bar") is not None and iv == "5m":
            triggered.extend(self.ledger.step_bar(tick["rolled_prev_bar"]))

        triggered.extend(self._check_live_intrabar_triggers(sym, mark_px, ts_ms))

        # Every 3rd tick (~6s), also refresh mark prices of other held symbols so multi-pos PnL moves live
        if self._live_tick_seq % 3 == 0:
            held_others = {
                str(p["symbol"]).upper()
                for p in self.ledger.positions.values()
                if str(p["symbol"]).upper() != sym
            }
            for other_sym in held_others:
                o_tick = self.feed.refresh_live_bar(other_sym, "5m")
                if o_tick is not None:
                    triggered.extend(
                        self._check_live_intrabar_triggers(
                            other_sym, float(o_tick["mark_price"]), int(o_tick["timestamp_ms"])
                        )
                    )

        bars = self.feed.get_klines(sym, interval=iv, limit=80)
        ind = compute_indicators(bars)
        acct_enriched = self._build_enriched_account()

        frame = {
            "symbol": sym,
            "interval": iv,
            "market_mode": self.market_mode,
            "latest_bar": tick["latest_bar"],
            "prev_bar": tick.get("prev_bar"),
            "mark_price": mark_px,
            "indicators": {
                "rsi14": ind.get("rsi14"),
                "atr14": ind.get("atr14"),
                "ema9": ind.get("ema9"),
                "ema21": ind.get("ema21"),
            },
            "events": triggered,
            "bar_closed_5m": bar_closed_5m,
            "watch_fired": any(e.get("kind") == "WATCH_FIRED" for e in triggered),
            "account": acct_enriched,
            "timestamp_ms": ts_ms,
        }
        self.broadcaster.publish("LIVE_TICK", frame)
        if triggered:
            self.broadcaster.publish("STATE_UPDATED", {"reason": "LIVE_TRIGGER", "events": triggered})

        if self.autopilot_enabled and not self._wake_in_progress:
            if self.autopilot_mode == "bar_close":
                if frame["watch_fired"]:
                    self._spawn_async_autopilot_wake("EVENT_AUTO_WAKE")
                elif bar_closed_5m:
                    self._spawn_async_autopilot_wake("SCHEDULED")
            elif self.autopilot_mode == "fast_25s":
                if time.time() - self._last_autopilot_wake_ts >= 25.0:
                    self._spawn_async_autopilot_wake("AUTO_PILOT_WAKE")

        return frame

    def _spawn_async_autopilot_wake(self, wake_kind: str, bypass_cooldown: bool = False) -> bool:
        if not self.autopilot_enabled or self._wake_in_progress:
            return False
        now_s = time.time()
        if not bypass_cooldown and (now_s - self._last_autopilot_wake_ts < 4.0):
            return False
        self._last_autopilot_wake_ts = now_s

        def _worker() -> None:
            try:
                self.trigger_wakeup(wake_kind=wake_kind)
            except Exception:
                pass

        threading.Thread(target=_worker, name="AlphaSoloAutoPilotWake", daemon=True).start()
        return True

    def _live_ticker_loop(self) -> None:
        while not self._stop_event.wait(2.0):
            try:
                self._poll_live_tick_once()
            except Exception:
                pass

    def switch_to_live_market(self) -> Dict[str, Any]:
        """Exit sandbox replay overrides and resume real-time Binance market streaming."""
        self.feed.exit_replay_override()
        self._armed_drift_gate = None
        self.market_mode = "LIVE" if self.feed.allow_network else "SANDBOX_REPLAY"
        self._prime_whitelist_quotes()
        live_tick = self._poll_live_tick_once() if self.feed.allow_network else None
        self.broadcaster.publish("STATE_UPDATED", {"reason": "MARKET_MODE_LIVE", "market_mode": self.market_mode})
        return {
            "ok": True,
            "market_mode": self.market_mode,
            "live_tick": live_tick,
            "state": self.get_state(),
        }

    def _get_authoritative_snapshot(self, symbol: str) -> Dict[str, Any]:
        sym = symbol.strip().upper()
        snap = dict(self.feed.get_market_snapshot(sym))
        if sym in self.ledger.mark_prices:
            mark = round(float(self.ledger.mark_prices[sym]), 4)
            snap["mark_price"] = mark
            if sym not in self.feed._quote_overrides:
                snap["last_price"] = mark
        return snap

    def _enrich_closed_positions(self) -> List[Dict[str, Any]]:
        closed_raw = list(self.ledger.closed_positions)
        enriched: List[Dict[str, Any]] = []
        for cp in reversed(closed_raw):
            pid = int(cp["position_id"])
            item = copy.deepcopy(cp)
            sym = str(cp["symbol"]).upper()
            bars_5m = self.feed.get_klines(sym, "5m", limit=400)
            rep = CaseFileReplay.analyze(cp, bars_5m).to_dict()
            self._replay_cache[pid] = rep
            item["replay"] = rep
            item["debriefed"] = pid in self._debriefed_position_ids
            enriched.append(item)
        return enriched

    # -------------------------------------------------------------------------
    # REST Read Views
    # -------------------------------------------------------------------------

    def get_state(self) -> Dict[str, Any]:
        acct_enriched = self._build_enriched_account()
        cfg = self.get_config_snapshot()
        quotes: Dict[str, Dict[str, Any]] = {}
        for sym in self.harness.risk_config.symbol_whitelist:
            snap = self._get_authoritative_snapshot(sym)
            bars_5m = self.feed.get_klines(sym, "5m", limit=60)
            ind = compute_indicators(bars_5m)
            snap["rsi14"] = ind.get("rsi14")
            snap["atr14"] = ind.get("atr14")
            snap["ema9"] = ind.get("ema9")
            snap["ema21"] = ind.get("ema21")
            quotes[sym] = snap

        return {
            "ok": True,
            "market_mode": self.market_mode,
            "account": acct_enriched,
            "config": cfg,
            "agent_mode": cfg["agent_mode"],
            "byok": cfg["byok"],
            "harness_enabled": cfg["harness_enabled"],
            "risk_config": cfg["risk_config"],
            "owner_note": self.get_owner_note(),
            "wake_in_progress": self._wake_in_progress,
            "armed_drift_gate": (
                {"symbol": self._armed_drift_gate[0], "pct": self._armed_drift_gate[1]}
                if self._armed_drift_gate
                else None
            ),
            "quotes": quotes,
            "decisions": self.ledger.list_decisions(limit=30),
            "closed_positions": self._enrich_closed_positions(),
            "experiences": self.experience_ledger.snapshot(),
            "experience_memory": self.experience_ledger.render_memory(),
            "experience_review_count": self.experience_ledger.review_count,
            "skills_catalog": list_skill_summaries(),
        }

    def get_klines_bundle(
        self,
        symbol: str = "BTCUSDT",
        interval: str = "5m",
        limit: int = 100,
    ) -> Dict[str, Any]:
        sym = str(symbol or "BTCUSDT").strip().upper()
        iv = str(interval or "5m").strip()
        if iv not in INTERVAL_MS:
            iv = "5m"
        lim = max(10, min(int(limit or 100), 300))

        self.active_chart_symbol = sym
        self.active_chart_interval = iv
        if self.market_mode == "LIVE" and self.feed.allow_network:
            tick = self.feed.refresh_live_bar(sym, iv)
            if tick is not None:
                self.ledger.update_mark_price(sym, float(tick["mark_price"]), ts_ms=int(tick["timestamp_ms"]))

        bars = self.feed.get_klines(sym, interval=iv, limit=lim)
        indicators = compute_indicators(bars)
        structure = compute_kline_structure(bars, lookback=min(24, len(bars)))
        snapshot = self._get_authoritative_snapshot(sym)

        # Ensure last bar reflects live mark override cleanly if on 5m/chart view
        acct = self.ledger.account_snapshot()
        pos = next((p for p in acct.get("positions", []) if str(p["symbol"]).upper() == sym), None)
        sym_orders = [o for o in acct.get("open_orders", []) if str(o["symbol"]).upper() == sym]
        sym_watches = [w for w in acct.get("active_watches", []) if str(w["symbol"]).upper() == sym]
        markers = [copy.deepcopy(m) for m in self.ledger.fill_markers if str(m["symbol"]).upper() == sym]

        entry_price = float(pos["entry_price"]) if pos else None
        stop_loss_price = float(pos["stop_loss_price"]) if pos else None
        take_profits = copy.deepcopy(pos.get("take_profits") or []) if pos else []

        return {
            "ok": True,
            "symbol": sym,
            "interval": iv,
            "limit": lim,
            "bars": bars,
            "indicators": indicators,
            "structure": structure,
            "snapshot": snapshot,
            "fill_markers": markers,
            "entry_price": entry_price,
            "stop_loss_price": stop_loss_price,
            "take_profits": take_profits,
            "price_lines": {
                "position": (
                    {
                        "position_id": pos["position_id"],
                        "side": pos["side"],
                        "leverage": pos["leverage"],
                        "entry_price": entry_price,
                        "stop_loss_price": stop_loss_price,
                        "liq_price": pos.get("liq_price"),
                        "take_profits": take_profits,
                    }
                    if pos
                    else None
                ),
                "open_orders": sym_orders,
                "watches": sym_watches,
            },
        }

    # -------------------------------------------------------------------------
    # Configuration & Owner Note Mutations
    # -------------------------------------------------------------------------

    def update_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        cur_rc = self.harness.risk_config

        wl_raw = payload.get("symbol_whitelist", cur_rc.symbol_whitelist)
        if isinstance(wl_raw, str):
            wl_list = [s.strip().upper() for s in wl_raw.split(",") if s.strip()]
        elif isinstance(wl_raw, list):
            wl_list = [str(s).strip().upper() for s in wl_raw if str(s).strip()]
        else:
            raise ValueError("symbol_whitelist 必须为字符串数组或逗号分隔字符串")

        lev_max = int(payload.get("leverage_max", cur_rc.leverage_max))
        lev_min = int(payload.get("leverage_min", cur_rc.leverage_min))
        margin_pct_max = float(payload.get("margin_pct_max", cur_rc.margin_pct_max))
        drift_bps = float(payload.get("max_quote_drift_bps", cur_rc.max_quote_drift_bps))

        if "anti_churn_enabled" in payload:
            ac_on = bool(payload["anti_churn_enabled"])
            min_stop_atr = float(payload.get("min_stop_atr_mult", 1.0 if ac_on else 0.0))
            cooldown_sec = int(payload.get("reentry_cooldown_sec", 300 if ac_on else 0))
            min_hold_sec = int(payload.get("min_hold_before_manual_close_sec", 180 if ac_on else 0))
            min_adx = float(payload.get("min_market_entry_adx", 18.0 if ac_on else 0.0))
        else:
            min_stop_atr = float(payload.get("min_stop_atr_mult", cur_rc.min_stop_atr_mult))
            cooldown_sec = int(payload.get("reentry_cooldown_sec", cur_rc.reentry_cooldown_sec))
            min_hold_sec = int(payload.get("min_hold_before_manual_close_sec", cur_rc.min_hold_before_manual_close_sec))
            min_adx = float(payload.get("min_market_entry_adx", cur_rc.min_market_entry_adx))

        new_rc = TraderRiskConfig(
            symbol_whitelist=wl_list,
            leverage_min=lev_min,
            leverage_max=lev_max,
            margin_pct_max=margin_pct_max,
            allow_multi_position=bool(payload.get("allow_multi_position", cur_rc.allow_multi_position)),
            allow_hedge=bool(payload.get("allow_hedge", cur_rc.allow_hedge)),
            max_quote_drift_bps=drift_bps,
            min_notional=cur_rc.min_notional,
            qty_step=cur_rc.qty_step,
            min_stop_atr_mult=min_stop_atr,
            reentry_cooldown_sec=cooldown_sec,
            min_hold_before_manual_close_sec=min_hold_sec,
            min_market_entry_adx=min_adx,
        )

        if "agent_mode" in payload:
            mode = str(payload["agent_mode"]).strip().lower()
            if mode not in {"builtin", "byok"}:
                raise ValueError(f"agent_mode 仅支持 'builtin' 或 'byok'，当前为 {mode!r}")
            self.agent_mode = mode

        byok_in = dict(payload.get("byok") or {})
        for k in ("base_url", "api_key", "model", "temperature"):
            if k in payload and k not in byok_in:
                byok_in[k] = payload[k]

        if byok_in:
            if "base_url" in byok_in and str(byok_in["base_url"]).strip():
                self.byok_settings["base_url"] = str(byok_in["base_url"]).strip()
            if "model" in byok_in and str(byok_in["model"]).strip():
                self.byok_settings["model"] = str(byok_in["model"]).strip()
            if "temperature" in byok_in:
                self.byok_settings["temperature"] = float(byok_in["temperature"])
            if "api_key" in byok_in:
                raw_k = str(byok_in["api_key"]).strip()
                if raw_k and "****" not in raw_k:
                    self.byok_settings["api_key"] = raw_k
            self.byok_agent = self._create_byok_agent()

        if "harness_enabled" in payload:
            self.harness.harness_enabled = bool(payload["harness_enabled"])

        if "autopilot_mode" in payload:
            ap_mode = str(payload["autopilot_mode"]).strip()
            if ap_mode in {"bar_close", "fast_25s"}:
                self.autopilot_mode = ap_mode

        spawn_first_autopilot = False
        if "autopilot_enabled" in payload:
            was_on = self.autopilot_enabled
            self.autopilot_enabled = bool(payload["autopilot_enabled"])
            if self.autopilot_enabled and not was_on:
                self._last_autopilot_wake_ts = time.time()
                if self.autopilot_mode == "fast_25s" or not self.ledger.list_decisions(limit=1):
                    spawn_first_autopilot = True

        self.risk_config = new_rc
        self.harness.risk_config = new_rc
        self.harness.guard.config = new_rc
        self._prime_whitelist_quotes()

        self.broadcaster.publish("STATE_UPDATED", {"reason": "CONFIG_UPDATED"})
        if spawn_first_autopilot:
            self._spawn_async_autopilot_wake("AUTO_PILOT_WAKE", bypass_cooldown=True)
        return {
            "ok": True,
            "config": self.get_config_snapshot(),
            "state": self.get_state(),
        }

    def set_owner_note(self, note: str) -> Dict[str, Any]:
        self.harness.set_owner_note(note)
        self.broadcaster.publish("STATE_UPDATED", {"reason": "OWNER_NOTE_SET", "owner_note": self.get_owner_note()})
        return {
            "ok": True,
            "owner_note": self.get_owner_note(),
            "state": self.get_state(),
        }

    # -------------------------------------------------------------------------
    # Autonomous Wakeup & Simulation Stepping
    # -------------------------------------------------------------------------

    def trigger_wakeup(
        self,
        wake_kind: str = "MANUAL_WAKE",
        symbol: Optional[str] = None,
        owner_note: Optional[str] = None,
    ) -> Dict[str, Any]:
        scope = str(symbol).strip().upper() if symbol else "BOOK"
        with self._wake_lock:
            self._wake_in_progress = True
            try:
                agent = self.builtin_agent if self.agent_mode == "builtin" else self.byok_agent
                outcome = self.harness.run_wakeup(
                    agent=agent,
                    wake_kind=str(wake_kind or "MANUAL_WAKE"),
                    owner_note=owner_note,
                    symbol_scope=scope,
                    event_callback=self._on_harness_event,
                )
            finally:
                self._wake_in_progress = False
                self._armed_drift_gate = None
                self._last_autopilot_wake_ts = time.time()

        self.broadcaster.publish(
            "STATE_UPDATED",
            {"reason": "WAKE_COMPLETE", "round_no": outcome["round_no"], "equity": outcome["account_after"]["equity"]},
        )
        return {
            "ok": True,
            "outcome": outcome,
            "state": self.get_state(),
        }

    def _advance_symbol_one_5m_bar(self, sym: str, bias_pct: Optional[float] = None) -> Dict[str, Any]:
        bars_5m = self.feed.get_klines(sym, "5m", limit=120)
        cache_5m = self.feed._kline_cache.get((sym, "5m"))
        if not cache_5m:
            cache_5m = list(bars_5m)
            self.feed._kline_cache[(sym, "5m")] = cache_5m

        last_bar = cache_5m[-1]
        step_ms = INTERVAL_MS["5m"]
        t_open = int(last_bar["open_time"]) + step_ms
        t_close = t_open + step_ms - 1

        open_p = float(self.ledger.mark_prices.get(sym, last_bar["close"]))
        self._step_counter += 1
        if bias_pct is not None:
            ret = float(bias_pct) / 100.0
        else:
            wave = 0.0012 * (1.0 if (self._step_counter % 7) < 4 else -0.85)
            ret = wave + self._rng.gauss(0.0, 0.0038)
        close_p = max(0.01, open_p * (1.0 + ret))
        wick_up = abs(self._rng.gauss(0.0, 0.0028))
        wick_dn = abs(self._rng.gauss(0.0, 0.0028))
        high_p = max(open_p, close_p) * (1.0 + wick_up)
        low_p = min(open_p, close_p) * (1.0 - wick_dn)
        vol = round(135.0 * (1.0 + abs(ret) / 0.0035) * self._rng.uniform(0.8, 1.35), 3)

        new_bar = {
            "symbol": sym,
            "interval": "5m",
            "open_time": t_open,
            "close_time": t_close,
            "open": round(open_p, 4),
            "high": round(high_p, 4),
            "low": round(low_p, 4),
            "close": round(close_p, 4),
            "volume": vol,
        }
        cache_5m.append(new_bar)
        if len(cache_5m) > 720:
            del cache_5m[:-720]

        # Synchronize cached higher-timeframe series (15m / 1h / 4h) if already loaded
        for iv in ("15m", "1h", "4h"):
            iv_cache = self.feed._kline_cache.get((sym, iv))
            if not iv_cache:
                continue
            iv_ms = INTERVAL_MS[iv]
            bucket_open = (t_open // iv_ms) * iv_ms
            if int(iv_cache[-1]["open_time"]) == bucket_open:
                cur_b = iv_cache[-1]
                cur_b["high"] = round(max(float(cur_b["high"]), new_bar["high"]), 4)
                cur_b["low"] = round(min(float(cur_b["low"]), new_bar["low"]), 4)
                cur_b["close"] = new_bar["close"]
                cur_b["volume"] = round(float(cur_b["volume"]) + vol, 3)
            elif bucket_open > int(iv_cache[-1]["open_time"]):
                iv_cache.append(
                    {
                        "symbol": sym,
                        "interval": iv,
                        "open_time": bucket_open,
                        "close_time": bucket_open + iv_ms - 1,
                        "open": new_bar["open"],
                        "high": new_bar["high"],
                        "low": new_bar["low"],
                        "close": new_bar["close"],
                        "volume": vol,
                    }
                )

        p_1h = float(cache_5m[-13]["close"]) if len(cache_5m) >= 13 else float(cache_5m[0]["open"])
        p_4h = float(cache_5m[-49]["close"]) if len(cache_5m) >= 49 else float(cache_5m[0]["open"])
        p_24h = float(cache_5m[-289]["open"]) if len(cache_5m) >= 289 else float(cache_5m[0]["open"])
        self.feed.set_quote_override(sym, mark_price=new_bar["close"], last_price=new_bar["close"])
        self.feed._quote_overrides[sym].update(
            {
                "change_1h_pct": round((new_bar["close"] - p_1h) / max(1e-9, p_1h) * 100.0, 2),
                "change_4h_pct": round((new_bar["close"] - p_4h) / max(1e-9, p_4h) * 100.0, 2),
                "change_24h_pct": round((new_bar["close"] - p_24h) / max(1e-9, p_24h) * 100.0, 2),
                "timestamp_ms": t_close,
            }
        )
        return new_bar

    def step_simulation(
        self,
        bars: int = 1,
        auto_wake: bool = False,
        bias_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        self.market_mode = "SANDBOX_REPLAY"
        steps = max(1, min(int(bars or 1), 60))
        active_syms = list(
            dict.fromkeys(
                list(self.harness.risk_config.symbol_whitelist)
                + [str(p["symbol"]).upper() for p in self.ledger.positions.values()]
                + [str(o["symbol"]).upper() for o in self.ledger.open_orders.values()]
                + [str(w["symbol"]).upper() for w in self.ledger.watches if w["status"] == "ARMED"]
            )
        )

        all_events: List[Dict[str, Any]] = []
        last_bars: Dict[str, Dict[str, Any]] = {}

        for idx in range(1, steps + 1):
            tick_events: List[Dict[str, Any]] = []
            tick_bars: Dict[str, Dict[str, Any]] = {}
            for sym in active_syms:
                nb = self._advance_symbol_one_5m_bar(sym, bias_pct=bias_pct)
                tick_bars[sym] = nb
                last_bars[sym] = nb
                evs = self.ledger.step_bar(nb)
                tick_events.extend(evs)
            all_events.extend(tick_events)
            self.broadcaster.publish(
                "SIM_BAR_STEP",
                {
                    "step": idx,
                    "total_steps": steps,
                    "bars": tick_bars,
                    "events": tick_events,
                    "equity": self.ledger.account_snapshot()["equity"],
                },
            )

        wake_outcome: Optional[Dict[str, Any]] = None
        if auto_wake:
            w_kind = "EVENT_AUTO_WAKE" if all_events else "SIM_STEP_WAKE"
            wake_res = self.trigger_wakeup(wake_kind=w_kind)
            wake_outcome = wake_res["outcome"]
        else:
            self.broadcaster.publish(
                "STATE_UPDATED",
                {"reason": "SIM_STEP", "bars_stepped": steps, "events_count": len(all_events)},
            )

        return {
            "ok": True,
            "bars_stepped": steps,
            "latest_bars": last_bars,
            "events": all_events,
            "wake_outcome": wake_outcome,
            "state": self.get_state(),
        }

    # -------------------------------------------------------------------------
    # Manual Cockpit Actions & Flash Jump Injection
    # -------------------------------------------------------------------------

    def _apply_price_jump_internal(self, symbol: str, jump_pct: float) -> Dict[str, Any]:
        self.market_mode = "SANDBOX_REPLAY"
        sym = symbol.strip().upper()
        old_mark = self._ensure_symbol_mark(sym)
        new_mark = round(max(0.0001, old_mark * (1.0 + float(jump_pct) / 100.0)), 4)

        bars_5m = self.feed.get_klines(sym, "5m", limit=120)
        cache_5m = self.feed._kline_cache.get((sym, "5m"))
        if cache_5m:
            last_b = cache_5m[-1]
            last_b["close"] = new_mark
            last_b["high"] = round(max(float(last_b["high"]), new_mark), 4)
            last_b["low"] = round(min(float(last_b["low"]), new_mark), 4)
            ts_ms = int(last_b["close_time"])
        else:
            ts_ms = int(bars_5m[-1]["close_time"]) if bars_5m else int(time.time() * 1000)

        self.feed.set_quote_override(sym, mark_price=new_mark, last_price=new_mark)
        self.feed._quote_overrides[sym]["timestamp_ms"] = ts_ms
        self.ledger.update_mark_price(sym, new_mark, ts_ms=ts_ms)
        return {
            "symbol": sym,
            "old_mark_price": old_mark,
            "new_mark_price": new_mark,
            "jump_pct": float(jump_pct),
        }

    def execute_manual_trade(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        # 1. Flash Price Jump Injection (for QuoteDriftGate / interactive volatility testing)
        if payload.get("inject_price_jump_pct") is not None or str(payload.get("action", "")).upper() == "PRICE_JUMP":
            sym = str(payload.get("symbol") or self.harness.risk_config.symbol_whitelist[0]).strip().upper()
            pct = float(payload.get("inject_price_jump_pct", -1.5))
            jump_info = self._apply_price_jump_internal(sym, pct)
            if payload.get("arm_drift_gate") and not self._wake_in_progress:
                self._armed_drift_gate = (sym, pct)
                jump_info["armed_next_wake_drift_gate"] = True
            self.broadcaster.publish("STATE_UPDATED", {"reason": "PRICE_JUMP", **jump_info})
            return {
                "ok": True,
                "action": "PRICE_JUMP",
                "jump": jump_info,
                "state": self.get_state(),
            }

        action = str(payload.get("action") or ("CLOSE" if payload.get("position_id") is not None and not payload.get("side") else "OPEN")).strip().upper()

        # 2. Close Existing Position
        if action == "CLOSE":
            pid_raw = payload.get("position_id")
            if pid_raw is None and payload.get("symbol"):
                sym_q = str(payload["symbol"]).strip().upper()
                matched = next((p for p in self.ledger.positions.values() if p["symbol"] == sym_q), None)
                if matched:
                    pid_raw = matched["position_id"]
            if pid_raw is None:
                raise ValueError("平仓请求缺少有效的 position_id")
            pid = int(pid_raw)
            pos = self.ledger.positions.get(pid)
            if not pos:
                raise ValueError(f"持仓 #{pid} 不存在或已平仓")
            self._ensure_symbol_mark(pos["symbol"])
            if payload.get("quantity") is not None:
                qty = float(payload["quantity"])
            else:
                pct_close = float(payload.get("close_percent", 100.0))
                qty = round(float(pos["qty"]) * min(100.0, max(1.0, pct_close)) / 100.0, 6)
            reason = str(payload.get("reason") or "驾驶舱手动平仓")
            res = self.ledger.close_position(pid, qty, reason=reason, close_kind="MANUAL_CLOSE")
            self.broadcaster.publish("STATE_UPDATED", {"reason": "MANUAL_CLOSE", "position_id": pid})
            return {
                "ok": True,
                "action": "CLOSE",
                "trade": res,
                "state": self.get_state(),
            }

        # 3. Cancel Pending Limit Order
        if action == "CANCEL_ORDER":
            oid = int(payload["order_id"])
            res = self.ledger.cancel_order(oid, reason="驾驶舱手动撤单")
            self.broadcaster.publish("STATE_UPDATED", {"reason": "MANUAL_CANCEL_ORDER", "order_id": oid})
            return {
                "ok": True,
                "action": "CANCEL_ORDER",
                "trade": res,
                "state": self.get_state(),
            }

        # 4. Open Quick Market Position with Auto Protective SL & TP
        if action == "OPEN":
            sym = str(payload.get("symbol") or self.harness.risk_config.symbol_whitelist[0]).strip().upper()
            side = str(payload.get("side") or "LONG").strip().upper()
            if side not in {"LONG", "SHORT"}:
                raise ValueError("side 必须为 LONG 或 SHORT")
            mark = self._ensure_symbol_mark(sym)
            acct = self.ledger.account_snapshot()
            rc = self.harness.risk_config

            existing_same = next((p for p in acct.get("positions", []) if p["symbol"] == sym and p["side"] == side), None)
            lev = int(
                existing_same["leverage"]
                if existing_same
                else payload.get("leverage", min(5, rc.leverage_max))
            )
            lev = max(rc.leverage_min, min(lev, rc.leverage_max))

            if payload.get("quantity") is not None:
                qty = floor_to_qty_step(float(payload["quantity"]), rc.qty_step)
            else:
                equity = float(acct["equity"])
                avail = float(acct["available_margin"])
                margin_pct = float(payload.get("margin_pct", min(6.0, rc.margin_pct_max * 0.35)))
                margin_usd = float(payload.get("margin_usd", min(equity * (margin_pct / 100.0), avail * 0.5)))
                qty = floor_to_qty_step((margin_usd * lev) / max(1e-9, mark), rc.qty_step)

            if qty <= 0:
                raise ValueError("可用保证金不足或换算数量低于最小步长")

            sl_pct = max(0.3, min(float(payload.get("stop_loss_pct", 1.2)), 8.0))
            tp_pct = max(0.5, float(payload.get("take_profit_pct", sl_pct * 2.0)))

            if payload.get("stop_loss_price") is not None:
                sl_px = float(payload["stop_loss_price"])
            else:
                sl_px = round(mark * (1.0 - sl_pct / 100.0) if side == "LONG" else mark * (1.0 + sl_pct / 100.0), 4)

            if payload.get("take_profits") is not None:
                tps = list(payload["take_profits"])
            else:
                tp_px = round(mark * (1.0 + tp_pct / 100.0) if side == "LONG" else mark * (1.0 - tp_pct / 100.0), 4)
                tps = [{"price": tp_px, "percent": 100.0}]

            play_type = str(payload.get("play_type") or "OTHER").strip().upper()
            if play_type not in PLAY_TYPES:
                play_type = "OTHER"
            inv = str(payload.get("invalidation_condition") or f"手工快单保护止损位 {sl_px} 触发离场")

            err = self.harness.guard.validate_open(
                account=acct,
                symbol=sym,
                side=side,
                entries=[{"quantity": qty, "limit_price": None}],
                leverage=lev,
                stop_loss_price=sl_px,
                take_profits=tps,
                play_type=play_type,
                invalidation_condition=inv,
                mark_price=mark,
                signals_used="驾驶舱手动市价建仓",
                is_reverse=False,
            )
            if err is not None:
                raise ValueError(err)

            res = self.ledger.open_position(
                symbol=sym,
                side=side,
                entries=[{"quantity": qty, "limit_price": None}],
                leverage=lev,
                stop_loss_price=sl_px,
                take_profits=tps,
                play_type=play_type,
                signals_used="驾驶舱手动市价建仓",
                invalidation_condition=inv,
            )
            self.broadcaster.publish("STATE_UPDATED", {"reason": "MANUAL_OPEN", "symbol": sym, "side": side})
            return {
                "ok": True,
                "action": "OPEN",
                "trade": res,
                "state": self.get_state(),
            }

        raise ValueError(f"不支持的手动操作类型 action={action!r}")

    # -------------------------------------------------------------------------
    # Post-Trade Counterfactual Debrief & Experience Ledger Settlement
    # -------------------------------------------------------------------------

    def debrief_closed_trades(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = dict(payload or {})
        target_pid = int(req["position_id"]) if req.get("position_id") is not None else None

        closed_all = list(self.ledger.closed_positions)
        if target_pid is not None:
            targets = [cp for cp in closed_all if int(cp["position_id"]) == target_pid]
            if not targets:
                raise ValueError(f"已平仓记录中未找到 position_id={target_pid}")
        else:
            targets = [cp for cp in closed_all if int(cp["position_id"]) not in self._debriefed_position_ids]
            if not targets and closed_all:
                targets = [closed_all[-1]]

        reports: List[Dict[str, Any]] = []
        classifications: List[Dict[str, Any]] = []

        for cp in targets:
            pid = int(cp["position_id"])
            sym = str(cp["symbol"]).upper()
            bars_5m = self.feed.get_klines(sym, "5m", limit=480)
            rep = CaseFileReplay.analyze(cp, bars_5m).to_dict()
            self._replay_cache[pid] = rep
            reports.append(rep)

            if pid not in self._debriefed_position_ids:
                self._debriefed_position_ids.add(pid)
                play_type = str(cp.get("play_type") or "OTHER").upper()
                net_pnl = float(cp.get("realized_pnl", 0.0))

                if rep["was_washed_out"]:
                    classifications.append(
                        {
                            "pattern_key": f"EXEC:TIGHT_STOP_WASHOUT_{play_type}",
                            "kind": "EXECUTION_GAP",
                            "direction": "EXECUTION",
                            "statement": f"{play_type} 仓位初始止损过紧遭遇噪音扫损（1.5x/2.0x 反事实宽度可触及目标位），需结合 ATR 留足波动空间。",
                            "position_id": pid,
                            "closed_at_ms": cp.get("closed_at_ms"),
                            "net_pnl": net_pnl,
                            "violated": True,
                        }
                    )
                elif net_pnl > 0:
                    classifications.append(
                        {
                            "pattern_key": f"OPP:{play_type}_POSITIVE_EDGE",
                            "kind": "HYPOTHESIS",
                            "direction": "OPPORTUNITY",
                            "statement": f"{play_type} 剧本在多维结构确认后执行具备正收益期望，保持分档止盈与移动止损纪律。",
                            "position_id": pid,
                            "closed_at_ms": cp.get("closed_at_ms"),
                            "net_pnl": net_pnl,
                            "violated": False,
                        }
                    )
                else:
                    classifications.append(
                        {
                            "pattern_key": f"RESTR:{play_type}_FALSE_SIGNAL",
                            "kind": "HYPOTHESIS",
                            "direction": "RESTRICTION",
                            "statement": f"弱结构或震荡末端贸然执行 {play_type} 易触发保护止损，须核验量比与费率共振。",
                            "position_id": pid,
                            "closed_at_ms": cp.get("closed_at_ms"),
                            "net_pnl": net_pnl,
                            "violated": True,
                        }
                    )

        settlement: Optional[Dict[str, Any]] = None
        if classifications:
            self.experience_ledger.record_debrief_classifications(classifications)
            settlement = self.experience_ledger.settle_review()

        self.broadcaster.publish("STATE_UPDATED", {"reason": "TRADE_DEBRIEFED", "count": len(reports)})
        return {
            "ok": True,
            "reports": reports,
            "replay_report": reports[0] if reports else None,
            "settlement": settlement,
            "experiences": self.experience_ledger.snapshot(),
            "experience_memory": self.experience_ledger.render_memory(),
            "state": self.get_state(),
        }

    # -------------------------------------------------------------------------
    # Reset Account
    # -------------------------------------------------------------------------

    def reset_simulation(self, initial_balance: float = 100000.0) -> Dict[str, Any]:
        self.ledger.reset(initial_balance=float(initial_balance))
        self._debriefed_position_ids.clear()
        self._replay_cache.clear()
        self._armed_drift_gate = None
        self.harness.set_owner_note("")
        self._prime_whitelist_quotes()
        self.broadcaster.publish("STATE_UPDATED", {"reason": "SIM_RESET", "equity": self.ledger.initial_balance})
        return {
            "ok": True,
            "state": self.get_state(),
        }

    def close(self) -> None:
        self._stop_event.set()
        self.broadcaster.close_all()
        if self._ticker_thread is not None and self._ticker_thread.is_alive():
            self._ticker_thread.join(timeout=1.5)
        try:
            self.ledger._conn.close()
        except Exception:
            pass

