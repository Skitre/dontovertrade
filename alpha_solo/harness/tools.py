"""`TraderToolExecutor`: 11 Concurrent/Memoized Read Data Tools + 9 Serial SeenAccount-Protected Trade Tools."""

from __future__ import annotations

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Set, Tuple

from alpha_solo.harness.skills import list_skill_summaries
from alpha_solo.harness.trade_guard import TradeGuard
from alpha_solo.market.feed import BinanceMarketFeed
from alpha_solo.market.indicators import compute_indicators, compute_kline_structure
from alpha_solo.sim.ledger import SimTradingLedger

READ_DATA_TOOLS: Tuple[str, ...] = (
    "klines",
    "indicators",
    "kline_structure",
    "market_snapshot",
    "orderbook_depth",
    "funding_history",
    "derivatives_oi",
    "volatility_alert_stats",
    "cross_asset_snapshot",
    "news_archive",
    "trade_and_round_history",
)

SERIAL_TRADE_TOOLS: Tuple[str, ...] = (
    "get_account",
    "open_position",
    "close_position",
    "reverse_position",
    "set_stop_loss",
    "set_take_profit",
    "write_plan",
    "cancel_order",
    "set_watch",
)

ALL_TRADER_TOOLS: Tuple[str, ...] = READ_DATA_TOOLS + SERIAL_TRADE_TOOLS

# Mutation tools checked by SeenAccount optimistic concurrency gate
SEEN_ACCOUNT_MUTATION_TOOLS: frozenset[str] = frozenset(
    {
        "open_position",
        "close_position",
        "reverse_position",
        "set_stop_loss",
        "set_take_profit",
        "cancel_order",
    }
)


class TraderToolExecutor:
    """Executes all 20 trading tools with turn-local read memoization, parallel read batching,
    `AccountGate` serialization, and `SeenAccount` optimistic concurrency verification.
    """

    def __init__(
        self,
        feed: BinanceMarketFeed,
        ledger: SimTradingLedger,
        guard: Optional[TradeGuard] = None,
        max_read_workers: int = 6,
    ) -> None:
        self.feed = feed
        self.ledger = ledger
        self.guard = guard or TradeGuard()
        self.max_read_workers = max(1, int(max_read_workers))

        self._account_gate = threading.RLock()
        self._state_lock = threading.RLock()

        self.end_time: Optional[int] = None
        self.seen_ledger_version: int = self.ledger.version_counter
        self._read_memo: Dict[str, Dict[str, Any]] = {}
        self.memo_hits: int = 0
        self.concurrent_batches_executed: int = 0
        self.observed_reads_by_symbol: Dict[str, Set[str]] = {}
        self.observed_mark_prices: Dict[str, float] = {}

    def begin_round(self, end_time: Optional[int] = None) -> Dict[str, Any]:
        """Reset round-local caches, observed evidence sets, and synchronize `seen_ledger_version`."""
        with self._account_gate, self._state_lock:
            self.end_time = end_time
            self._read_memo.clear()
            self.memo_hits = 0
            self.observed_reads_by_symbol.clear()
            self.observed_mark_prices.clear()
            snap = self.ledger.account_snapshot()
            self.seen_ledger_version = int(snap["version"])
            # Seed observed mark prices ONLY for held positions' drift baseline (does NOT count as market_snapshot read!)
            for pos in snap.get("positions", []):
                sym = str(pos["symbol"]).upper()
                self.observed_mark_prices[sym] = float(pos["mark_price"])
            return snap

    def invalidate_quote_cache(self, symbol: str) -> None:
        sym = symbol.upper()
        with self._state_lock:
            stale_keys = [k for k in self._read_memo if f'"{sym}"' in k]
            for k in stale_keys:
                self._read_memo.pop(k, None)

    def _record_symbol_read(self, symbol: str, tool_name: str, mark_price: Optional[float] = None) -> None:
        sym = symbol.strip().upper()
        if not sym:
            return
        with self._state_lock:
            self.observed_reads_by_symbol.setdefault(sym, set()).add(tool_name)
            if mark_price is not None and mark_price > 0:
                self.observed_mark_prices[sym] = float(mark_price)

    @staticmethod
    def _memo_key(tool_name: str, args: Dict[str, Any]) -> str:
        norm: Dict[str, Any] = {}
        for k, v in sorted(args.items()):
            if k == "symbol" and isinstance(v, str):
                norm[k] = v.strip().upper()
            else:
                norm[k] = v
        return f"{tool_name}:{json.dumps(norm, sort_keys=True, ensure_ascii=False)}"

    def execute_batch(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute a batch of tool calls; run via `ThreadPoolExecutor` when all calls are read tools."""
        if not tool_calls:
            return []

        only_reads = all(tc.get("name") in READ_DATA_TOOLS for tc in tool_calls)
        if only_reads and len(tool_calls) > 1:
            with self._state_lock:
                self.concurrent_batches_executed += 1
            workers = min(self.max_read_workers, len(tool_calls))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(self.execute_one, str(tc["name"]), dict(tc.get("arguments") or {}))
                    for tc in tool_calls
                ]
                return [
                    {
                        "id": tc.get("id", f"call_{idx}"),
                        "name": tc["name"],
                        "result": fut.result(),
                        "concurrent": True,
                    }
                    for idx, (tc, fut) in enumerate(zip(tool_calls, futures), start=1)
                ]

        out: List[Dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls, start=1):
            res = self.execute_one(str(tc["name"]), dict(tc.get("arguments") or {}))
            out.append(
                {
                    "id": tc.get("id", f"call_{idx}"),
                    "name": tc["name"],
                    "result": res,
                    "concurrent": False,
                }
            )
        return out

    def execute_one(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name in READ_DATA_TOOLS:
            return self._execute_read_tool(tool_name, arguments)
        if tool_name in SERIAL_TRADE_TOOLS:
            return self._execute_trade_tool(tool_name, arguments)
        return {"ok": False, "error_code": "UNKNOWN_TOOL", "error": f"未知工具: {tool_name}"}

    # -------------------------------------------------------------------------
    # 11 Read Data Tools (Memoized & Thread-safe)
    # -------------------------------------------------------------------------

    def _execute_read_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        key = self._memo_key(tool_name, args)
        with self._state_lock:
            cached = self._read_memo.get(key)
            if cached is not None:
                self.memo_hits += 1
                sym = str(args.get("symbol", "")).strip().upper()
                if sym:
                    self.observed_reads_by_symbol.setdefault(sym, set()).add(tool_name)
                res_copy = copy.deepcopy(cached)
                res_copy["memoized"] = True
                return res_copy

        try:
            if tool_name == "klines":
                sym = str(args["symbol"]).strip().upper()
                interval = str(args.get("interval", "5m"))
                limit = max(5, min(int(args.get("limit", 30)), 120))
                bars = self.feed.get_klines(sym, interval=interval, limit=limit, end_time=self.end_time)
                self._record_symbol_read(sym, "klines")
                payload: Dict[str, Any] = {
                    "ok": True,
                    "symbol": sym,
                    "interval": interval,
                    "bar_count": len(bars),
                    "latest_bar": bars[-1] if bars else None,
                    "bars": bars[-min(limit, 24) :],
                }

            elif tool_name == "indicators":
                sym = str(args["symbol"]).strip().upper()
                interval = str(args.get("interval", "5m"))
                limit = max(35, min(int(args.get("limit", 80)), 200))
                bars = self.feed.get_klines(sym, interval=interval, limit=limit, end_time=self.end_time)
                metrics = compute_indicators(bars)
                self._record_symbol_read(sym, "indicators")
                payload = {
                    "ok": True,
                    "symbol": sym,
                    "interval": interval,
                    "metrics": metrics,
                }

            elif tool_name == "kline_structure":
                sym = str(args["symbol"]).strip().upper()
                interval = str(args.get("interval", "5m"))
                lookback = max(10, min(int(args.get("lookback", 24)), 96))
                bars = self.feed.get_klines(sym, interval=interval, limit=lookback + 12, end_time=self.end_time)
                structure = compute_kline_structure(bars, lookback=lookback)
                self._record_symbol_read(sym, "kline_structure")
                payload = {
                    "ok": True,
                    "symbol": sym,
                    "interval": interval,
                    "structure": structure,
                }

            elif tool_name == "market_snapshot":
                sym = str(args["symbol"]).strip().upper()
                snap = self.feed.get_market_snapshot(sym, end_time=self.end_time)
                with self._account_gate:
                    if sym in self.ledger.mark_prices and sym not in self.feed._quote_overrides:
                        authoritative_mark = round(float(self.ledger.mark_prices[sym]), 4)
                        snap["mark_price"] = authoritative_mark
                        snap["last_price"] = authoritative_mark
                    else:
                        self.ledger.update_mark_price(
                            sym,
                            float(snap["mark_price"]),
                            ts_ms=int(snap.get("timestamp_ms") or self.ledger.now_ms),
                        )
                    live_mark = float(self.ledger.mark_prices[sym])
                self._record_symbol_read(sym, "market_snapshot", mark_price=live_mark)
                payload = {"ok": True, "snapshot": snap}

            elif tool_name == "orderbook_depth":
                sym = str(args["symbol"]).strip().upper()
                limit = max(5, min(int(args.get("limit", 10)), 20))
                depth = self.feed.get_orderbook_depth(sym, limit=limit)
                self._record_symbol_read(sym, "orderbook_depth")
                payload = {"ok": True, "depth": depth}

            elif tool_name == "funding_history":
                sym = str(args["symbol"]).strip().upper()
                periods = max(2, min(int(args.get("periods", 6)), 14))
                fh = self.feed.get_funding_history(sym, periods=periods)
                self._record_symbol_read(sym, "funding_history")
                payload = {"ok": True, "funding": fh}

            elif tool_name == "derivatives_oi":
                sym = str(args["symbol"]).strip().upper()
                oi = self.feed.get_derivatives_oi(sym)
                self._record_symbol_read(sym, "derivatives_oi")
                payload = {"ok": True, "derivatives_oi": oi}

            elif tool_name == "volatility_alert_stats":
                sym = str(args["symbol"]).strip().upper()
                interval = str(args.get("interval", "5m"))
                bars = self.feed.get_klines(sym, interval=interval, limit=72, end_time=self.end_time)
                ind = compute_indicators(bars)
                bar_ranges_pct = [
                    (float(b["high"]) - float(b["low"])) / max(1e-9, float(b["low"])) * 100.0
                    for b in bars[-24:]
                ]
                max_bar_pct = round(max(bar_ranges_pct) if bar_ranges_pct else 0.0, 3)
                mean_bar_pct = round(
                    sum(bar_ranges_pct) / max(1, len(bar_ranges_pct)), 3
                )
                last_bar_pct = round(bar_ranges_pct[-1] if bar_ranges_pct else 0.0, 3)
                self._record_symbol_read(sym, "volatility_alert_stats")
                payload = {
                    "ok": True,
                    "symbol": sym,
                    "interval": interval,
                    "atr14": ind.get("atr14", 0.0),
                    "atr_pct": ind.get("atr_pct", 0.0),
                    "bb_width_pct": ind.get("bb_width_pct", 0.0),
                    "mean_bar_range_pct": mean_bar_pct,
                    "max_bar_range_pct": max_bar_pct,
                    "last_bar_range_pct": last_bar_pct,
                    "range_expansion_ratio": round(last_bar_pct / max(1e-9, mean_bar_pct), 2),
                }

            elif tool_name == "cross_asset_snapshot":
                syms = args.get("symbols") or list(self.guard.config.symbol_whitelist)
                snaps: List[Dict[str, Any]] = []
                for s in syms[:5]:
                    s_up = str(s).strip().upper()
                    sn = self.feed.get_market_snapshot(s_up, end_time=self.end_time)
                    with self._account_gate:
                        if s_up in self.ledger.mark_prices and s_up not in self.feed._quote_overrides:
                            sn["mark_price"] = round(float(self.ledger.mark_prices[s_up]), 4)
                    self._record_symbol_read(s_up, "cross_asset_snapshot")
                    snaps.append(sn)
                ranked = sorted(snaps, key=lambda x: float(x.get("change_24h_pct", 0.0)), reverse=True)
                disp = (
                    round(
                        float(ranked[0].get("change_24h_pct", 0.0))
                        - float(ranked[-1].get("change_24h_pct", 0.0)),
                        2,
                    )
                    if len(ranked) >= 2
                    else 0.0
                )
                payload = {
                    "ok": True,
                    "leader_symbol": ranked[0]["symbol"] if ranked else None,
                    "laggard_symbol": ranked[-1]["symbol"] if ranked else None,
                    "dispersion_24h_pct": disp,
                    "snapshots": snaps,
                }

            elif tool_name == "news_archive":
                sym_opt = str(args["symbol"]).strip().upper() if args.get("symbol") else None
                items = self.feed.search_news(symbol=sym_opt, end_time=self.end_time)
                if sym_opt:
                    self._record_symbol_read(sym_opt, "news_archive")
                payload = {"ok": True, "symbol": sym_opt, "news": items}

            elif tool_name == "trade_and_round_history":
                sym_opt = str(args["symbol"]).strip().upper() if args.get("symbol") else None
                limit = max(1, min(int(args.get("limit", 10)), 30))
                with self._account_gate:
                    closed = list(self.ledger.closed_positions)
                    decisions = self.ledger.list_decisions(limit=limit)
                if sym_opt:
                    closed = [c for c in closed if str(c.get("symbol")).upper() == sym_opt]
                    self._record_symbol_read(sym_opt, "trade_and_round_history")
                recent_closed = closed[-limit:]
                payload = {
                    "ok": True,
                    "symbol": sym_opt,
                    "closed_trades_count": len(closed),
                    "recent_closed_positions": recent_closed,
                    "recent_decisions": decisions[: min(limit, 5)],
                }

            else:
                return {"ok": False, "error": f"Unhandled read tool {tool_name}"}

        except Exception as exc:
            return {"ok": False, "error_code": "READ_TOOL_ERROR", "error": str(exc)}

        with self._state_lock:
            self._read_memo[key] = copy.deepcopy(payload)
        return payload

    # -------------------------------------------------------------------------
    # 9 Serial Trade Tools (`AccountGate` + `SeenAccount` + `TradeGuard`)
    # -------------------------------------------------------------------------

    def _ensure_mark_price(self, symbol: str) -> float:
        sym = symbol.strip().upper()
        if sym in self.ledger.mark_prices:
            return float(self.ledger.mark_prices[sym])
        snap = self.feed.get_market_snapshot(sym, end_time=self.end_time)
        self.ledger.update_mark_price(
            sym,
            float(snap["mark_price"]),
            ts_ms=int(snap.get("timestamp_ms") or self.ledger.now_ms),
        )
        return float(self.ledger.mark_prices[sym])

    def _get_anti_churn_context(self, symbol: str) -> Tuple[Optional[float], Optional[float], Optional[int]]:
        cfg = self.guard.config
        atr14: Optional[float] = None
        adx14: Optional[float] = None
        last_closed_ms: Optional[int] = None
        sym = symbol.strip().upper()
        if not sym:
            return atr14, adx14, last_closed_ms

        if cfg.reentry_cooldown_sec > 0:
            for cp in reversed(self.ledger.closed_positions):
                if str(cp.get("symbol", "")).upper() == sym and cp.get("closed_at_ms") is not None:
                    last_closed_ms = int(cp["closed_at_ms"])
                    break

        if cfg.min_stop_atr_mult > 0 or cfg.min_market_entry_adx > 0:
            try:
                bars = self.feed.get_klines(sym, interval="5m", limit=60, end_time=self.end_time)
                if bars:
                    ind = compute_indicators(bars)
                    if ind.get("atr14") is not None:
                        atr14 = float(ind["atr14"])
                    if ind.get("adx14_proxy") is not None:
                        adx14 = float(ind["adx14_proxy"])
            except Exception:
                pass
        return atr14, adx14, last_closed_ms

    def _execute_trade_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        with self._account_gate:
            # 1. `get_account` refreshes `seen_ledger_version` directly
            if tool_name == "get_account":
                snap = self.ledger.account_snapshot()
                self.seen_ledger_version = int(snap["version"])
                return {"ok": True, "account": snap}

            # 2. `SeenAccount` optimistic concurrency check on mutation tools
            if tool_name in SEEN_ACCOUNT_MUTATION_TOOLS:
                if self.ledger.version_counter != self.seen_ledger_version:
                    stale_v = self.seen_ledger_version
                    self.seen_ledger_version = self.ledger.version_counter
                    fresh_snap = self.ledger.account_snapshot()
                    return {
                        "ok": False,
                        "error_code": "SEEN_ACCOUNT_CONFLICT",
                        "blocked_by": "SeenAccount",
                        "seen_version": stale_v,
                        "current_version": self.seen_ledger_version,
                        "error": (
                            f"并发状态冲突（SeenAccount）：账户账本版本已由 v{stale_v} 变更为 "
                            f"v{self.seen_ledger_version}（期间发生外部成交、预设触发或人工操作）。"
                            f"本次写操作已拦截一次并附带最新账户快照，请核对最新持仓与可用保证金后重新提交。"
                        ),
                        "latest_account": fresh_snap,
                    }

            try:
                if tool_name == "open_position":
                    sym = str(args.get("symbol", "")).strip().upper()
                    mark = self._ensure_mark_price(sym) if sym in self.guard.config.symbol_whitelist else 0.0
                    acct = self.ledger.account_snapshot()
                    atr14, adx14, last_closed_ms = (
                        self._get_anti_churn_context(sym)
                        if sym in self.guard.config.symbol_whitelist
                        else (None, None, None)
                    )
                    err = self.guard.validate_open(
                        account=acct,
                        symbol=sym,
                        side=str(args.get("side", "")),
                        entries=list(args.get("entries") or []),
                        leverage=args.get("leverage", 1),
                        stop_loss_price=args.get("stop_loss_price", 0.0),
                        take_profits=args.get("take_profits"),
                        play_type=str(args.get("play_type", "OTHER")),
                        invalidation_condition=str(args.get("invalidation_condition", "")),
                        mark_price=mark,
                        signals_used=str(args.get("signals_used", "")),
                        is_reverse=False,
                        atr14=atr14,
                        adx14=adx14,
                        last_closed_at_ms=last_closed_ms,
                        now_ms=self.ledger.now_ms,
                    )
                    if err is not None:
                        return {"ok": False, "error_code": "TRADE_GUARD_REJECTED", "error": err}

                    res = self.ledger.open_position(
                        symbol=sym,
                        side=str(args["side"]).strip().upper(),
                        entries=list(args["entries"]),
                        leverage=int(args["leverage"]),
                        stop_loss_price=float(args["stop_loss_price"]),
                        take_profits=args.get("take_profits"),
                        play_type=str(args["play_type"]).strip().upper(),
                        signals_used=str(args.get("signals_used", "")),
                        invalidation_condition=str(args["invalidation_condition"]).strip(),
                    )
                    self.seen_ledger_version = self.ledger.version_counter
                    return {"ok": True, "result": res, "account": self.ledger.account_snapshot()}

                if tool_name == "close_position":
                    pid = int(args["position_id"])
                    pos = self.ledger.positions.get(pid)
                    if not pos:
                        return {
                            "ok": False,
                            "error_code": "POSITION_NOT_FOUND",
                            "error": f"持仓 position_id={pid} 不存在或已平仓。",
                        }
                    mark = self._ensure_mark_price(pos["symbol"])
                    hold_err = self.guard.validate_manual_close(pos, mark_price=mark, now_ms=self.ledger.now_ms)
                    if hold_err is not None:
                        return {"ok": False, "error_code": "TRADE_GUARD_REJECTED", "error": hold_err}
                    if args.get("quantity") is not None:
                        qty = float(args["quantity"])
                    else:
                        pct = float(args.get("close_percent", 100.0))
                        qty = round(float(pos["qty"]) * min(100.0, max(1.0, pct)) / 100.0, 6)
                    reason = str(args.get("reason") or "AI tactical close")
                    res = self.ledger.close_position(pid, qty, reason=reason, close_kind="AI_CLOSE")
                    self.seen_ledger_version = self.ledger.version_counter
                    return {"ok": True, "result": res, "account": self.ledger.account_snapshot()}

                if tool_name == "reverse_position":
                    pid = int(args["position_id"])
                    pos = self.ledger.positions.get(pid)
                    if not pos:
                        return {
                            "ok": False,
                            "error_code": "POSITION_NOT_FOUND",
                            "error": f"待反手持仓 position_id={pid} 不存在。",
                        }
                    sym = str(pos["symbol"]).upper()
                    old_side = str(pos["side"]).upper()
                    new_side = "SHORT" if old_side == "LONG" else "LONG"
                    mark = self._ensure_mark_price(sym)
                    hold_err = self.guard.validate_manual_close(pos, mark_price=mark, now_ms=self.ledger.now_ms)
                    if hold_err is not None:
                        return {"ok": False, "error_code": "TRADE_GUARD_REJECTED", "error": hold_err}
                    acct = self.ledger.account_snapshot()
                    atr14, adx14, _ = self._get_anti_churn_context(sym)

                    err = self.guard.validate_open(
                        account=acct,
                        symbol=sym,
                        side=new_side,
                        entries=list(args.get("entries") or []),
                        leverage=args.get("leverage", pos["leverage"]),
                        stop_loss_price=args.get("stop_loss_price", 0.0),
                        take_profits=args.get("take_profits"),
                        play_type=str(args.get("play_type", "REVERSAL")),
                        invalidation_condition=str(args.get("invalidation_condition", "")),
                        mark_price=mark,
                        signals_used=str(args.get("signals_used", "")),
                        is_reverse=True,
                        atr14=atr14,
                        adx14=adx14,
                        now_ms=self.ledger.now_ms,
                    )
                    if err is not None:
                        return {"ok": False, "error_code": "TRADE_GUARD_REJECTED", "error": err}

                    # Cancel any open limit orders on `sym` of `old_side` before reversing
                    for oid in [
                        o_id
                        for o_id, od in self.ledger.open_orders.items()
                        if od["symbol"] == sym and od["side"] == old_side
                    ]:
                        self.ledger.cancel_order(oid, reason="Auto-cancel opposite limit order on reverse")

                    close_res = self.ledger.close_position(
                        pid,
                        float(pos["qty"]),
                        reason=str(args.get("reason") or "AI conviction reverse"),
                        close_kind="AI_REVERSE_CLOSE",
                    )
                    open_res = self.ledger.open_position(
                        symbol=sym,
                        side=new_side,
                        entries=list(args["entries"]),
                        leverage=int(args.get("leverage", pos["leverage"])),
                        stop_loss_price=float(args["stop_loss_price"]),
                        take_profits=args.get("take_profits"),
                        play_type=str(args.get("play_type", "REVERSAL")).strip().upper(),
                        signals_used=str(args.get("signals_used", "")),
                        invalidation_condition=str(args["invalidation_condition"]).strip(),
                    )
                    self.seen_ledger_version = self.ledger.version_counter
                    return {
                        "ok": True,
                        "closed": close_res,
                        "opened": open_res,
                        "account": self.ledger.account_snapshot(),
                    }

                if tool_name == "set_stop_loss":
                    pid = int(args["position_id"])
                    pos = self.ledger.positions.get(pid)
                    if not pos:
                        return {
                            "ok": False,
                            "error_code": "POSITION_NOT_FOUND",
                            "error": f"持仓 position_id={pid} 不存在。",
                        }
                    mark = self._ensure_mark_price(pos["symbol"])
                    err = self.guard.validate_stop_move(pos, args.get("stop_loss_price", 0.0), mark)
                    if err is not None:
                        return {"ok": False, "error_code": "TRADE_GUARD_REJECTED", "error": err}
                    res = self.ledger.move_stop_loss(
                        pid,
                        float(args["stop_loss_price"]),
                        str(args.get("reason") or "AI tighten stop"),
                    )
                    self.seen_ledger_version = self.ledger.version_counter
                    return {"ok": True, "result": res, "account": self.ledger.account_snapshot()}

                if tool_name == "set_take_profit":
                    pid = int(args["position_id"])
                    pos = self.ledger.positions.get(pid)
                    if not pos:
                        return {
                            "ok": False,
                            "error_code": "POSITION_NOT_FOUND",
                            "error": f"持仓 position_id={pid} 不存在。",
                        }
                    mark = self._ensure_mark_price(pos["symbol"])
                    tps = list(args.get("take_profits") or [])
                    err = self.guard.validate_take_profits(pos, tps, mark)
                    if err is not None:
                        return {"ok": False, "error_code": "TRADE_GUARD_REJECTED", "error": err}
                    res = self.ledger.set_take_profit(
                        pid,
                        tps,
                        str(args.get("reason") or "AI update TP rungs"),
                    )
                    self.seen_ledger_version = self.ledger.version_counter
                    return {"ok": True, "result": res, "account": self.ledger.account_snapshot()}

                if tool_name == "write_plan":
                    pid = int(args["position_id"])
                    pt = str(args.get("play_type", "OTHER")).strip().upper()
                    inv = str(args.get("invalidation_condition", "")).strip()
                    if not inv:
                        return {"ok": False, "error_code": "TRADE_GUARD_REJECTED", "error": "invalidation_condition 不可为空。"}
                    res = self.ledger.write_plan(
                        pid,
                        play_type=pt,
                        signals_used=str(args.get("signals_used", "")),
                        invalidation_condition=inv,
                    )
                    self.seen_ledger_version = self.ledger.version_counter
                    return {"ok": True, "plan": res}

                if tool_name == "cancel_order":
                    oid = int(args["order_id"])
                    res = self.ledger.cancel_order(oid, reason=str(args.get("reason") or "AI cancel order"))
                    self.seen_ledger_version = self.ledger.version_counter
                    return {"ok": True, "result": res, "account": self.ledger.account_snapshot()}

                if tool_name == "set_watch":
                    sym = str(args.get("symbol", "")).strip().upper()
                    watches = list(args.get("watches") or [])
                    mark = self._ensure_mark_price(sym) if sym in self.guard.config.symbol_whitelist else 0.0
                    acct = self.ledger.account_snapshot()
                    err = self.guard.validate_watch(
                        symbol=sym,
                        watches=watches,
                        mark_price=mark,
                        now_ms=self.ledger.now_ms,
                        account=acct,
                    )
                    if err is not None:
                        return {"ok": False, "error_code": "TRADE_GUARD_REJECTED", "error": err}
                    created = self.ledger.set_watch(sym, watches, for_symbol=args.get("for_symbol"))
                    self.seen_ledger_version = self.ledger.version_counter
                    return {"ok": True, "watches": created}

                return {"ok": False, "error_code": "UNKNOWN_TRADE_TOOL", "error": f"未知交易工具 {tool_name}"}

            except Exception as exc:
                return {"ok": False, "error_code": "TRADE_TOOL_ERROR", "error": str(exc)}


# -----------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schemas (20 Tools + `load_skill`)
# -----------------------------------------------------------------------------

def build_tool_schemas() -> Dict[str, Dict[str, Any]]:
    skill_names = [s["name"] for s in list_skill_summaries()]
    return {
        "load_skill": {
            "name": "load_skill",
            "description": "加载指定交易战术技能（Skill），解锁该技能对应的只读数据工具与受控交易工具白名单。",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {
                        "type": "string",
                        "enum": skill_names,
                        "description": "20 个标准交易技能名称之一",
                    }
                },
                "required": ["skill_name"],
            },
        },
        "klines": {
            "name": "klines",
            "description": "获取指定标的与周期的历史 OHLCV K 线序列。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "interval": {"type": "string", "enum": ["5m", "15m", "1h", "4h", "1d"]},
                    "limit": {"type": "integer", "default": 30},
                },
                "required": ["symbol"],
            },
        },
        "indicators": {
            "name": "indicators",
            "description": "计算客观技术指标：EMA(9/21/55)、RSI(14)、MACD、ATR(14)、ADX、布林带与量比。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "interval": {"type": "string", "enum": ["5m", "15m", "1h", "4h", "1d"]},
                    "limit": {"type": "integer", "default": 80},
                },
                "required": ["symbol"],
            },
        },
        "kline_structure": {
            "name": "kline_structure",
            "description": "提取近期窗口高低点、振幅占比、枢轴支撑阻力（Pivot High/Low）与实体比例。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "interval": {"type": "string", "enum": ["5m", "15m", "1h", "4h", "1d"]},
                    "lookback": {"type": "integer", "default": 24},
                },
                "required": ["symbol"],
            },
        },
        "market_snapshot": {
            "name": "market_snapshot",
            "description": "读取标的实时标记价（mark_price）、买一卖一、多周期涨跌幅与当前资金费率。",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
        "orderbook_depth": {
            "name": "orderbook_depth",
            "description": "读取盘口买卖点差（bps）、深度挂单量与盘口失衡比率。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "limit": {"type": "integer", "default": 10},
                },
                "required": ["symbol"],
            },
        },
        "funding_history": {
            "name": "funding_history",
            "description": "读取永续合约近期资金费率历史与均值。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "periods": {"type": "integer", "default": 6},
                },
                "required": ["symbol"],
            },
        },
        "derivatives_oi": {
            "name": "derivatives_oi",
            "description": "读取 4h 持仓量变化百分比及账户/大户多空持仓比。",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
        "volatility_alert_stats": {
            "name": "volatility_alert_stats",
            "description": "读取近期 K 线振幅分布、ATR 占比、布林带宽度与波动扩张倍数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "interval": {"type": "string", "enum": ["5m", "15m", "1h", "4h"]},
                },
                "required": ["symbol"],
            },
        },
        "cross_asset_snapshot": {
            "name": "cross_asset_snapshot",
            "description": "横向对比白名单标的涨跌强弱与 24h 离散度。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "news_archive": {
            "name": "news_archive",
            "description": "检索截止当前时刻的市场与宏观新闻归档。",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
            },
        },
        "trade_and_round_history": {
            "name": "trade_and_round_history",
            "description": "查询近期已平仓交易记录与历史唤醒决策摘要。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "limit": {"type": "integer", "default": 10},
                },
            },
        },
        "get_account": {
            "name": "get_account",
            "description": "读取最新账户净值、可用保证金、在途仓位浮盈 R 倍数、挂单与预警，并刷新 SeenAccount 版本。",
            "parameters": {"type": "object", "properties": {}},
        },
        "open_position": {
            "name": "open_position",
            "description": "合规建仓（支持 1-5 档市价/限价入场，强制附带保护止损、分档止盈与失效条件剧本）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "side": {"type": "string", "enum": ["LONG", "SHORT"]},
                    "entries": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "quantity": {"type": "number"},
                                "limit_price": {"type": ["number", "null"]},
                            },
                            "required": ["quantity"],
                        },
                    },
                    "leverage": {"type": "integer"},
                    "stop_loss_price": {"type": "number"},
                    "take_profits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "price": {"type": "number"},
                                "percent": {"type": "number"},
                            },
                            "required": ["price", "percent"],
                        },
                    },
                    "play_type": {
                        "type": "string",
                        "enum": ["BREAKOUT", "PULLBACK", "REVERSAL", "TREND_FOLLOW", "RANGE", "NEWS", "FUNDING", "OTHER"],
                    },
                    "signals_used": {"type": "string"},
                    "invalidation_condition": {"type": "string"},
                },
                "required": [
                    "symbol",
                    "side",
                    "entries",
                    "leverage",
                    "stop_loss_price",
                    "play_type",
                    "invalidation_condition",
                ],
            },
        },
        "close_position": {
            "name": "close_position",
            "description": "市价全部或部分平掉指定在途仓位。",
            "parameters": {
                "type": "object",
                "properties": {
                    "position_id": {"type": "integer"},
                    "quantity": {"type": "number"},
                    "close_percent": {"type": "number", "default": 100.0},
                    "reason": {"type": "string"},
                },
                "required": ["position_id"],
            },
        },
        "reverse_position": {
            "name": "reverse_position",
            "description": "原子化平掉当前仓位并反手建立相反方向合规仓位。",
            "parameters": {
                "type": "object",
                "properties": {
                    "position_id": {"type": "integer"},
                    "entries": {"type": "array", "items": {"type": "object"}},
                    "leverage": {"type": "integer"},
                    "stop_loss_price": {"type": "number"},
                    "take_profits": {"type": "array", "items": {"type": "object"}},
                    "play_type": {"type": "string"},
                    "signals_used": {"type": "string"},
                    "invalidation_condition": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["position_id", "entries", "leverage", "stop_loss_price", "invalidation_condition"],
            },
        },
        "set_stop_loss": {
            "name": "set_stop_loss",
            "description": "单向收紧在途仓位保护止损价（LONG 只许上移，SHORT 只许下移）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "position_id": {"type": "integer"},
                    "stop_loss_price": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["position_id", "stop_loss_price"],
            },
        },
        "set_take_profit": {
            "name": "set_take_profit",
            "description": "设置在途仓位 1-3 档止盈目标价与百分比。",
            "parameters": {
                "type": "object",
                "properties": {
                    "position_id": {"type": "integer"},
                    "take_profits": {"type": "array", "items": {"type": "object"}},
                    "reason": {"type": "string"},
                },
                "required": ["position_id", "take_profits"],
            },
        },
        "write_plan": {
            "name": "write_plan",
            "description": "修订在途仓位的剧本类型、信号依据与失效条件记录。",
            "parameters": {
                "type": "object",
                "properties": {
                    "position_id": {"type": "integer"},
                    "play_type": {"type": "string"},
                    "signals_used": {"type": "string"},
                    "invalidation_condition": {"type": "string"},
                },
                "required": ["position_id", "play_type", "invalidation_condition"],
            },
        },
        "cancel_order": {
            "name": "cancel_order",
            "description": "撤销指定未成交限价挂单并释放冻结保证金。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id"],
            },
        },
        "set_watch": {
            "name": "set_watch",
            "description": "设置价格触达/K线收盘/定时唤醒 Watch 条件及可选减风险 Preset 自动动作。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "watches": {"type": "array", "items": {"type": "object"}},
                    "for_symbol": {"type": "string"},
                },
                "required": ["symbol", "watches"],
            },
        },
    }


TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = build_tool_schemas()


def get_openai_tool_specs(tool_names: List[str]) -> List[Dict[str, Any]]:
    return [
        {"type": "function", "function": copy.deepcopy(TOOL_SCHEMAS[name])}
        for name in tool_names
        if name in TOOL_SCHEMAS
    ]
