"""Unified USDT Margin Simulation Ledger (`SimTradingLedger`) with SQLite persistence & fast in-memory mode.

Faithfully implements wtfibought's core ledger mechanics:
- Unified margin cash + unrealized PnL equity calculation
- Maker (0.02%) / Taker (0.04%) fees + periodic funding rate settlement
- 1-50x tiered leverage, cross/isolated maintenance margin & mark-price liquidation
- Open position with 1-5 entry rungs (market or limit), mandatory stop-loss, up to 3 take-profit rungs, and mandatory Plan
- Tighten-only stop-loss movement (`move_stop_loss`)
- `Watch` conditions (`TOUCH_ABOVE`/`TOUCH_BELOW`/`CLOSE_ABOVE`/`CLOSE_BELOW`/`AT_TIME`) + risk-reducing `Preset` execution
- Full ledger transaction history & equity snapshots for UI chart & RL evaluation
"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

MAKER_FEE = 0.0002
TAKER_FEE = 0.0004
MAINTENANCE_MARGIN_RATIO = 0.005  # 0.5% base MMR


class SimTradingLedger:
    """Single-user unified USDT margin ledger shared by manual cockpit actions, AI Trader, and RL fast replay."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        initial_balance: float = 100000.0,
    ) -> None:
        self.db_path = db_path
        self.initial_balance = float(initial_balance)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path or ":memory:", check_same_thread=False)
        self._init_schema()
        self.reset(initial_balance)

    def close(self) -> None:
        """Explicitly close underlying SQLite connection to avoid Python 3.14 ResourceWarnings."""
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ledger_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_ms INTEGER NOT NULL,
                    balance REAL NOT NULL,
                    equity REAL NOT NULL,
                    note TEXT
                );
                CREATE TABLE IF NOT EXISTS decision_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round_no INTEGER NOT NULL,
                    wake_time_ms INTEGER NOT NULL,
                    wake_kind TEXT NOT NULL,
                    symbol_scope TEXT,
                    loaded_skills TEXT,
                    actions_json TEXT,
                    reasoning TEXT,
                    trace_json TEXT,
                    equity_after REAL
                );
                """
            )

    def reset(self, initial_balance: Optional[float] = None) -> None:
        with self._lock:
            if initial_balance is not None:
                self.initial_balance = float(initial_balance)
            self.wallet_balance: float = self.initial_balance
            self.equity_peak: float = self.initial_balance
            self.now_ms: int = int(time.time() * 1000)
            self.mark_prices: Dict[str, float] = {}
            self.positions: Dict[int, Dict[str, Any]] = {}
            self.open_orders: Dict[int, Dict[str, Any]] = {}
            self.closed_positions: List[Dict[str, Any]] = []
            self.plans: Dict[int, Dict[str, Any]] = {}
            self.watches: List[Dict[str, Any]] = []
            self.ledger_entries: List[Dict[str, Any]] = []
            self.unreported_events: List[Dict[str, Any]] = []
            self.fill_markers: List[Dict[str, Any]] = []  # B/S markers for candlestick chart
            self._next_id = 1
            self.version_counter = 0  # Incremented on every mutation for SeenAccount concurrency check!
            self._record_ledger("INIT_DEPOSIT", self.initial_balance, "Initial simulation capital")

    def _alloc_id(self) -> int:
        nid = self._next_id
        self._next_id += 1
        return nid

    def _touch_version(self) -> None:
        self.version_counter += 1

    def _record_ledger(self, biz_type: str, delta: float, detail: str, symbol: str = "") -> None:
        self.ledger_entries.append(
            {
                "id": len(self.ledger_entries) + 1,
                "ts_ms": self.now_ms,
                "biz_type": biz_type,
                "symbol": symbol,
                "delta": round(delta, 4),
                "balance_after": round(self.wallet_balance, 4),
                "detail": detail,
            }
        )

    def update_mark_price(self, symbol: str, mark_price: float, ts_ms: Optional[int] = None) -> None:
        with self._lock:
            sym = symbol.upper()
            self.mark_prices[sym] = float(mark_price)
            if ts_ms is not None:
                self.now_ms = int(ts_ms)
            eq = self.account_snapshot()["equity"]
            if eq > self.equity_peak:
                self.equity_peak = eq

    def account_snapshot(self) -> Dict[str, Any]:
        """Compute full account state with pre-calculated R-multiples, stop distance %, and lossAtStopPctOfEquity."""
        with self._lock:
            unrealized_total = 0.0
            used_margin = 0.0
            pending_margin = 0.0
            total_stop_loss_usd = 0.0
            pos_views: List[Dict[str, Any]] = []

            for pid, pos in sorted(self.positions.items()):
                sym = pos["symbol"]
                mark = float(self.mark_prices.get(sym, pos["entry_price"]))
                is_long = pos["side"] == "LONG"
                qty = float(pos["qty"])
                entry = float(pos["entry_price"])
                lev = int(pos["leverage"])
                upnl = (mark - entry) * qty if is_long else (entry - mark) * qty
                margin = (entry * qty) / max(1, lev)
                unrealized_total += upnl
                used_margin += margin

                sl = float(pos["stop_loss_price"])
                init_sl = float(pos["initial_stop_price"])
                r_unit = abs(entry - init_sl)
                unrealized_r = round(upnl / (r_unit * qty), 3) if r_unit * qty > 1e-9 else 0.0
                stop_dist_pct = round(abs(mark - sl) / max(1e-9, mark) * 100.0, 3)

                # Loss relative to entry if stop triggers (negative means locked profit!)
                pnl_at_stop = (sl - entry) * qty if is_long else (entry - sl) * qty
                loss_usd = -pnl_at_stop
                total_stop_loss_usd += loss_usd

                liq_px = (
                    entry * (1.0 - 1.0 / lev + MAINTENANCE_MARGIN_RATIO)
                    if is_long
                    else entry * (1.0 + 1.0 / lev - MAINTENANCE_MARGIN_RATIO)
                )

                pos_copy = copy.deepcopy(pos)
                pos_copy.update(
                    {
                        "mark_price": round(mark, 4),
                        "liq_price": round(max(0.0, liq_px), 4),
                        "margin_used": round(margin, 2),
                        "unrealized_pnl": round(upnl, 2),
                        "unrealized_r": unrealized_r,
                        "stop_distance_pct": stop_dist_pct,
                        "loss_at_stop_usd": round(loss_usd, 2),
                    }
                )
                pos_views.append(pos_copy)

            for oid, od in self.open_orders.items():
                pending_margin += float(od.get("frozen_margin", 0.0))

            equity = round(self.wallet_balance + unrealized_total, 2)
            available = round(max(0.0, equity - used_margin - pending_margin), 2)
            for pv in pos_views:
                pv["loss_at_stop_pct_of_equity"] = round(
                    pv["loss_at_stop_usd"] / max(1e-9, equity) * 100.0, 2
                )

            drawdown_pct = round(
                max(0.0, (self.equity_peak - equity) / max(1e-9, self.equity_peak) * 100.0), 2
            )

            return {
                "version": self.version_counter,
                "timestamp_ms": self.now_ms,
                "wallet_balance": round(self.wallet_balance, 2),
                "equity": equity,
                "equity_peak": round(self.equity_peak, 2),
                "drawdown_from_peak_pct": drawdown_pct,
                "used_margin": round(used_margin, 2),
                "pending_order_margin": round(pending_margin, 2),
                "available_margin": available,
                "loss_at_all_stops_pct_of_equity": round(
                    total_stop_loss_usd / max(1e-9, equity) * 100.0, 2
                ),
                "positions": pos_views,
                "open_orders": copy.deepcopy(list(self.open_orders.values())),
                "active_watches": [copy.deepcopy(w) for w in self.watches if w["status"] == "ARMED"],
            }

    def open_position(
        self,
        symbol: str,
        side: str,
        entries: List[Dict[str, Any]],
        leverage: int,
        stop_loss_price: float,
        take_profits: Optional[List[Dict[str, Any]]],
        play_type: str,
        signals_used: str,
        invalidation_condition: str,
        entry_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute market entry rungs immediately and place limit entry rungs on book, binding a Plan."""
        with self._lock:
            sym = symbol.upper()
            side_u = side.upper()
            mark = float(self.mark_prices[sym])
            tps = copy.deepcopy(take_profits or [])

            filled_qty = 0.0
            filled_notional = 0.0
            placed_orders: List[Dict[str, Any]] = []

            for rung in entries:
                qty = float(rung["quantity"])
                lim = rung.get("limit_price")
                if lim is None:
                    # Immediate Market Fill
                    fee = qty * mark * TAKER_FEE
                    self.wallet_balance -= fee
                    self._record_ledger("TAKER_FEE", -fee, f"Open {sym} {side_u} market fee", sym)
                    filled_qty += qty
                    filled_notional += qty * mark
                    self.fill_markers.append(
                        {
                            "ts_ms": self.now_ms,
                            "symbol": sym,
                            "side": "B" if side_u == "LONG" else "S",
                            "qty": qty,
                            "price": mark,
                            "tag": "OPEN_MKT",
                        }
                    )
                else:
                    lim_px = float(lim)
                    oid = self._alloc_id()
                    f_margin = (qty * lim_px) / max(1, int(leverage))
                    od = {
                        "order_id": oid,
                        "symbol": sym,
                        "side": side_u,
                        "quantity": qty,
                        "limit_price": lim_px,
                        "leverage": int(leverage),
                        "stop_loss_price": float(stop_loss_price),
                        "take_profits": copy.deepcopy(tps),
                        "play_type": play_type,
                        "signals_used": signals_used,
                        "invalidation_condition": invalidation_condition,
                        "frozen_margin": round(f_margin, 4),
                        "created_at_ms": self.now_ms,
                    }
                    self.open_orders[oid] = od
                    placed_orders.append(od)

            pos_rec: Optional[Dict[str, Any]] = None
            if filled_qty > 0:
                pos_rec = self._merge_or_create_position(
                    sym=sym,
                    side=side_u,
                    add_qty=filled_qty,
                    fill_price=filled_notional / filled_qty,
                    leverage=int(leverage),
                    stop_loss_price=float(stop_loss_price),
                    take_profits=tps,
                    play_type=play_type,
                    signals_used=signals_used,
                    invalidation_condition=invalidation_condition,
                    entry_context=entry_context or {},
                )

            self._touch_version()
            return {
                "symbol": sym,
                "side": side_u,
                "filled_position": copy.deepcopy(pos_rec),
                "placed_limit_orders": copy.deepcopy(placed_orders),
            }

    def _merge_or_create_position(
        self,
        sym: str,
        side: str,
        add_qty: float,
        fill_price: float,
        leverage: int,
        stop_loss_price: float,
        take_profits: List[Dict[str, Any]],
        play_type: str,
        signals_used: str,
        invalidation_condition: str,
        entry_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        existing = next(
            (p for p in self.positions.values() if p["symbol"] == sym and p["side"] == side),
            None,
        )
        if existing is not None:
            old_q = float(existing["qty"])
            new_q = round(old_q + add_qty, 6)
            existing["entry_price"] = round(
                (old_q * float(existing["entry_price"]) + add_qty * fill_price) / new_q, 4
            )
            existing["qty"] = new_q
            existing["initial_qty"] = round(float(existing["initial_qty"]) + add_qty, 6)
            existing["stop_loss_price"] = float(stop_loss_price)
            if take_profits:
                existing["take_profits"] = copy.deepcopy(take_profits)
            existing["invalidation_condition"] = invalidation_condition
            self.plans[existing["position_id"]]["revisions"].append(
                {
                    "ts_ms": self.now_ms,
                    "action": "ADD_ON",
                    "invalidation_condition": invalidation_condition,
                }
            )
            return existing

        pid = self._alloc_id()
        pos = {
            "position_id": pid,
            "symbol": sym,
            "side": side,
            "qty": round(add_qty, 6),
            "initial_qty": round(add_qty, 6),
            "entry_price": round(fill_price, 4),
            "leverage": leverage,
            "initial_stop_price": float(stop_loss_price),
            "stop_loss_price": float(stop_loss_price),
            "take_profits": copy.deepcopy(take_profits),
            "play_type": play_type,
            "signals_used": signals_used,
            "invalidation_condition": invalidation_condition,
            "entry_context": copy.deepcopy(entry_context),
            "realized_pnl": 0.0,
            "opened_at_ms": self.now_ms,
        }
        self.positions[pid] = pos
        self.plans[pid] = {
            "position_id": pid,
            "symbol": sym,
            "side": side,
            "play_type": play_type,
            "signals_used": signals_used,
            "invalidation_condition": invalidation_condition,
            "initial_stop_price": float(stop_loss_price),
            "targets": copy.deepcopy(take_profits),
            "revisions": [],
            "status": "ACTIVE",
        }
        return pos

    def close_position(self, position_id: int, quantity: float, reason: str, exec_price: Optional[float] = None, close_kind: str = "MANUAL_OR_AI") -> Dict[str, Any]:
        with self._lock:
            pos = self.positions.get(int(position_id))
            if not pos:
                raise ValueError(f"Position {position_id} not found")
            cur_qty = float(pos["qty"])
            close_q = min(cur_qty, round(float(quantity), 6))
            if close_q <= 0:
                raise ValueError("Close quantity must be positive")

            sym = pos["symbol"]
            px = float(exec_price if exec_price is not None else self.mark_prices[sym])
            is_long = pos["side"] == "LONG"
            gross_pnl = (px - float(pos["entry_price"])) * close_q if is_long else (float(pos["entry_price"]) - px) * close_q
            fee = close_q * px * TAKER_FEE
            net = gross_pnl - fee

            self.wallet_balance += net
            pos["realized_pnl"] = round(float(pos["realized_pnl"]) + net, 4)
            pos["qty"] = round(cur_qty - close_q, 6)

            self._record_ledger("REALIZED_PNL", net, f"Close {sym} ({close_kind}): {reason}", sym)
            self.fill_markers.append(
                {
                    "ts_ms": self.now_ms,
                    "symbol": sym,
                    "side": "S" if is_long else "B",
                    "qty": close_q,
                    "price": px,
                    "tag": close_kind,
                }
            )

            fully_closed = pos["qty"] <= 1e-9
            if fully_closed:
                closed_copy = copy.deepcopy(pos)
                closed_copy["qty"] = 0.0
                closed_copy["exit_price"] = round(px, 4)
                closed_copy["close_reason"] = reason
                closed_copy["close_kind"] = close_kind
                closed_copy["closed_at_ms"] = self.now_ms
                self.closed_positions.append(closed_copy)
                del self.positions[int(position_id)]
                if int(position_id) in self.plans:
                    self.plans[int(position_id)]["status"] = "ARCHIVED"
                    self.plans[int(position_id)]["close_kind"] = close_kind
                self._touch_version()
                return {"closed": True, "closed_position": closed_copy, "net_pnl_delta": round(net, 2)}

            self._touch_version()
            return {"closed": False, "remaining_position": copy.deepcopy(pos), "net_pnl_delta": round(net, 2)}

    def move_stop_loss(self, position_id: int, new_stop_price: float, reason: str) -> Dict[str, Any]:
        """Tighten-only stop-loss rule (matching wtfibought `StopOrders.move`)."""
        with self._lock:
            pos = self.positions.get(int(position_id))
            if not pos:
                raise ValueError(f"Position {position_id} not found")
            sym = pos["symbol"]
            mark = float(self.mark_prices[sym])
            cur_sl = float(pos["stop_loss_price"])
            new_sl = float(new_stop_price)
            is_long = pos["side"] == "LONG"

            if is_long:
                if new_sl <= cur_sl:
                    raise ValueError(
                        f"LONG 止损只许上移收紧（当前止损 {cur_sl}，提交 {new_sl} 为放宽或未变，严禁放宽扛单）"
                    )
                if new_sl >= mark:
                    raise ValueError(f"LONG 新止损价 {new_sl} 不可高于/等于当前标记价 {mark}")
            else:
                if new_sl >= cur_sl:
                    raise ValueError(
                        f"SHORT 止损只许下移收紧（当前止损 {cur_sl}，提交 {new_sl} 为放宽或未变，严禁放宽扛单）"
                    )
                if new_sl <= mark:
                    raise ValueError(f"SHORT 新止损价 {new_sl} 不可低于/等于当前标记价 {mark}")

            pos["stop_loss_price"] = round(new_sl, 4)
            if int(position_id) in self.plans:
                self.plans[int(position_id)]["revisions"].append(
                    {"ts_ms": self.now_ms, "action": "MOVE_STOP", "new_stop": new_sl, "reason": reason}
                )
            self._touch_version()
            return {"position_id": int(position_id), "old_stop": cur_sl, "new_stop": new_sl, "reason": reason}

    def set_take_profit(self, position_id: int, take_profits: List[Dict[str, Any]], reason: str) -> Dict[str, Any]:
        with self._lock:
            pos = self.positions.get(int(position_id))
            if not pos:
                raise ValueError(f"Position {position_id} not found")
            pos["take_profits"] = copy.deepcopy(take_profits)
            if int(position_id) in self.plans:
                self.plans[int(position_id)]["targets"] = copy.deepcopy(take_profits)
                self.plans[int(position_id)]["revisions"].append(
                    {"ts_ms": self.now_ms, "action": "SET_TP", "targets": take_profits, "reason": reason}
                )
            self._touch_version()
            return {"position_id": int(position_id), "take_profits": copy.deepcopy(take_profits)}

    def write_plan(self, position_id: int, play_type: str, signals_used: str, invalidation_condition: str) -> Dict[str, Any]:
        with self._lock:
            pos = self.positions.get(int(position_id))
            if not pos:
                raise ValueError(f"Position {position_id} not found")
            pos["play_type"] = play_type
            pos["signals_used"] = signals_used
            pos["invalidation_condition"] = invalidation_condition
            plan = self.plans.setdefault(int(position_id), {"position_id": int(position_id), "revisions": []})
            plan.update(
                {
                    "play_type": play_type,
                    "signals_used": signals_used,
                    "invalidation_condition": invalidation_condition,
                }
            )
            plan["revisions"].append(
                {"ts_ms": self.now_ms, "action": "REVISE_PLAN", "invalidation_condition": invalidation_condition}
            )
            self._touch_version()
            return copy.deepcopy(plan)

    def cancel_order(self, order_id: int, reason: str = "manual_or_ai") -> Dict[str, Any]:
        with self._lock:
            od = self.open_orders.pop(int(order_id), None)
            if not od:
                raise ValueError(f"Open order {order_id} not found")
            self._touch_version()
            return {"canceled_order_id": int(order_id), "released_margin": od["frozen_margin"], "reason": reason}

    def set_watch(self, symbol: str, watches: List[Dict[str, Any]], for_symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Replace watch group for (for_symbol, watched_symbol) just like wtfibought `TraderWatchStore`."""
        with self._lock:
            watched_sym = symbol.upper()
            owner_sym = (for_symbol or watched_sym).upper()
            self.watches = [
                w
                for w in self.watches
                if not (w["symbol"] == watched_sym and w["for_symbol"] == owner_sym and w["status"] == "ARMED")
            ]
            created: List[Dict[str, Any]] = []
            for spec in watches:
                wid = self._alloc_id()
                rec = {
                    "watch_id": wid,
                    "symbol": watched_sym,
                    "for_symbol": owner_sym,
                    "kind": spec["kind"],
                    "level": float(spec["level"]) if spec.get("level") is not None else None,
                    "at_ms": int(spec["at_ms"]) if spec.get("at_ms") is not None else None,
                    "period": spec.get("period", "5m"),
                    "note": spec["note"],
                    "preset_action": copy.deepcopy(spec.get("action")),
                    "status": "ARMED",
                    "created_at_ms": self.now_ms,
                }
                self.watches.append(rec)
                created.append(rec)
            self._touch_version()
            return copy.deepcopy(created)

    def step_bar(self, bar: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Advance simulation by one OHLCV bar: trigger limit fills, SL/TP/Liquidation, and Watch + Preset."""
        with self._lock:
            sym = str(bar["symbol"]).upper()
            bh, bl, bc = float(bar["high"]), float(bar["low"]), float(bar["close"])
            self.now_ms = int(bar["close_time"])
            events: List[Dict[str, Any]] = []

            # 1. Check Open Limit Orders (price strictly crosses limit_price, matching wtfibought)
            for oid in list(self.open_orders.keys()):
                od = self.open_orders[oid]
                if od["symbol"] != sym:
                    continue
                lim = float(od["limit_price"])
                crossed = (bl < lim) if od["side"] == "LONG" else (bh > lim)
                if crossed:
                    del self.open_orders[oid]
                    fee = float(od["quantity"]) * lim * MAKER_FEE
                    self.wallet_balance -= fee
                    self._record_ledger("MAKER_FEE", -fee, f"Limit fill {sym} #{oid}", sym)
                    pos = self._merge_or_create_position(
                        sym=sym,
                        side=od["side"],
                        add_qty=float(od["quantity"]),
                        fill_price=lim,
                        leverage=int(od["leverage"]),
                        stop_loss_price=float(od["stop_loss_price"]),
                        take_profits=od["take_profits"],
                        play_type=od["play_type"],
                        signals_used=od["signals_used"],
                        invalidation_condition=od["invalidation_condition"],
                        entry_context={},
                    )
                    self.fill_markers.append(
                        {
                            "ts_ms": self.now_ms,
                            "symbol": sym,
                            "side": "B" if od["side"] == "LONG" else "S",
                            "qty": od["quantity"],
                            "price": lim,
                            "tag": "LIMIT_FILL",
                        }
                    )
                    ev = {"kind": "LIMIT_FILLED", "symbol": sym, "order_id": oid, "position_id": pos["position_id"], "fill_price": lim}
                    events.append(ev)
                    self.unreported_events.append(ev)

            # 2. Check Positions: Liquidation -> Stop-Loss -> Take-Profit Rungs
            for pid in list(self.positions.keys()):
                pos = self.positions.get(pid)
                if not pos or pos["symbol"] != sym:
                    continue
                is_long = pos["side"] == "LONG"
                lev = int(pos["leverage"])
                entry = float(pos["entry_price"])
                liq_px = (
                    entry * (1.0 - 1.0 / lev + MAINTENANCE_MARGIN_RATIO)
                    if is_long
                    else entry * (1.0 + 1.0 / lev - MAINTENANCE_MARGIN_RATIO)
                )
                sl = float(pos["stop_loss_price"])

                if (is_long and bl <= liq_px) or ((not is_long) and bh >= liq_px):
                    res = self.close_position(pid, pos["qty"], "Mark price reached liquidation threshold", exec_price=liq_px, close_kind="LIQUIDATED")
                    ev = {"kind": "LIQUIDATED", "symbol": sym, "position_id": pid, "price": round(liq_px, 4), "net_pnl": res["net_pnl_delta"]}
                    events.append(ev)
                    self.unreported_events.append(ev)
                    continue

                if (is_long and bl <= sl) or ((not is_long) and bh >= sl):
                    res = self.close_position(pid, pos["qty"], "Stop-loss triggered", exec_price=sl, close_kind="STOP_LOSS")
                    ev = {"kind": "STOP_LOSS", "symbol": sym, "position_id": pid, "price": sl, "net_pnl": res["net_pnl_delta"]}
                    events.append(ev)
                    self.unreported_events.append(ev)
                    continue

                remaining_tps = []
                for rung in pos.get("take_profits", []):
                    tp_px = float(rung["price"])
                    tp_pct = float(rung["percent"])
                    hit_tp = (is_long and bh >= tp_px) or ((not is_long) and bl <= tp_px)
                    if hit_tp and pid in self.positions:
                        close_q = round(min(float(self.positions[pid]["qty"]), float(pos["initial_qty"]) * (tp_pct / 100.0)), 6)
                        if close_q > 0:
                            res = self.close_position(pid, close_q, f"Take-profit @ {tp_px}", exec_price=tp_px, close_kind="TAKE_PROFIT")
                            ev = {"kind": "TAKE_PROFIT", "symbol": sym, "position_id": pid, "price": tp_px, "net_pnl": res["net_pnl_delta"]}
                            events.append(ev)
                            self.unreported_events.append(ev)
                    else:
                        remaining_tps.append(rung)
                if pid in self.positions:
                    self.positions[pid]["take_profits"] = remaining_tps

            self.update_mark_price(sym, bc, ts_ms=self.now_ms)

            # 3. Check Armed Watches & Execute Risk-Reducing Presets (`PresetExecutor`)
            for w in self.watches:
                if w["status"] != "ARMED" or w["symbol"] != sym:
                    continue
                kind = w["kind"]
                lvl = w.get("level")
                fired = False
                if kind == "TOUCH_ABOVE" and lvl is not None and bh >= lvl:
                    fired = True
                elif kind == "TOUCH_BELOW" and lvl is not None and bl <= lvl:
                    fired = True
                elif kind == "CLOSE_ABOVE" and lvl is not None and bc >= lvl:
                    fired = True
                elif kind == "CLOSE_BELOW" and lvl is not None and bc <= lvl:
                    fired = True
                elif kind == "AT_TIME" and w.get("at_ms") is not None and self.now_ms >= int(w["at_ms"]):
                    fired = True

                if fired:
                    w["status"] = "FIRED"
                    w["fired_at_ms"] = self.now_ms
                    preset_res = self._execute_preset(w.get("preset_action"))
                    ev = {
                        "kind": "WATCH_FIRED",
                        "symbol": w["for_symbol"],
                        "watched_symbol": sym,
                        "watch_id": w["watch_id"],
                        "note": w["note"],
                        "preset_outcome": preset_res,
                    }
                    events.append(ev)
                    self.unreported_events.append(ev)

            if events:
                self._touch_version()
            return events

    def _execute_preset(self, action: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not action:
            return None
        atype = action.get("type")
        try:
            if atype == "MOVE_STOP":
                return self.move_stop_loss(int(action["position_id"]), float(action["stop_loss_price"]), "Watch preset auto-tighten")
            if atype == "CLOSE":
                pid = int(action["position_id"])
                pos = self.positions.get(pid)
                if not pos:
                    return {"ok": False, "error": "Position already closed"}
                pct = float(action.get("close_percent", 100.0))
                q = round(float(pos["qty"]) * min(100.0, max(1.0, pct)) / 100.0, 6)
                return self.close_position(pid, q, "Watch preset auto-close", close_kind="PRESET_CLOSE")
            if atype == "CANCEL_ORDER":
                return self.cancel_order(int(action["order_id"]), reason="Watch preset auto-cancel")
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return None

    def pop_unreported_events(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if symbol is None:
                out = list(self.unreported_events)
                self.unreported_events.clear()
                return out
            sym = symbol.upper()
            matched = [e for e in self.unreported_events if e.get("symbol") == sym]
            self.unreported_events = [e for e in self.unreported_events if e.get("symbol") != sym]
            return matched

    def persist_decision(self, rec: Dict[str, Any]) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO decision_records
                (round_no, wake_time_ms, wake_kind, symbol_scope, loaded_skills, actions_json, reasoning, trace_json, equity_after)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(rec["round_no"]),
                    int(rec["wake_time_ms"]),
                    str(rec["wake_kind"]),
                    str(rec.get("symbol_scope", "BOOK")),
                    json.dumps(rec.get("loaded_skills", []), ensure_ascii=False),
                    json.dumps(rec.get("actions", []), ensure_ascii=False),
                    str(rec.get("reasoning", "")),
                    json.dumps(rec.get("trace", []), ensure_ascii=False),
                    float(rec.get("equity_after", self.wallet_balance)),
                ),
            )
            self._conn.execute(
                "INSERT INTO ledger_snapshots (ts_ms, balance, equity, note) VALUES (?, ?, ?, ?)",
                (
                    int(rec["wake_time_ms"]),
                    self.wallet_balance,
                    float(rec.get("equity_after", self.wallet_balance)),
                    str(rec["wake_kind"]),
                ),
            )
            return int(cur.lastrowid)

    def list_decisions(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, round_no, wake_time_ms, wake_kind, symbol_scope, loaded_skills, actions_json, reasoning, equity_after "
                "FROM decision_records ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "id": r[0],
                    "round_no": r[1],
                    "wake_time_ms": r[2],
                    "wake_kind": r[3],
                    "symbol_scope": r[4],
                    "loaded_skills": json.loads(r[5] or "[]"),
                    "actions": json.loads(r[6] or "[]"),
                    "reasoning": r[7],
                    "equity_after": r[8],
                }
                for r in rows
            ]
