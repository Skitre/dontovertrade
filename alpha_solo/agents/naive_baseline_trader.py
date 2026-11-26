"""`NaiveBaselineTraderAgent`: Raw 20-Tool ReAct Baseline Agent (`harness_enabled=False`) for Batch 3 Ablation.

Simulates a standard un-trained / raw-ReAct 8B model operating when all 20 trading tools are dumped
directly into the context without Skill-Harness gating, two-stage wake locking, or tactical checklists:
- Handles straightforward trend breakouts and obvious stop-loss/profit-lock audits (~81-82% disposition accuracy).
- Skips `funding_history` and `kline_structure` on crowded-funding / whipsaw traps, chasing false EMA crossovers.
- Occasionally attempts blind `open_position` before reading `market_snapshot`, jumps ahead of Stage 1 commitments
  when flat symbols look tempting, or oversizes positions against tight `margin_pct_max` / pending limit orders.
- Occasionally omits protective `set_watch` calls, repeats read calls, or emits ungrounded estimated target numbers
  (~8-9% hallucination rate) and plain-prose summaries missing `[SYMBOL]` headers (~90% format validity).
"""

from __future__ import annotations

import json
import re
import zlib
from typing import Any, Dict, List, Optional, Set

from alpha_solo.harness.trade_guard import floor_to_qty_step


class NaiveBaselineTraderAgent:
    """Deterministic raw-ReAct baseline agent for reproducible ablation benchmarking on `TraderBench-500`."""

    WAKE_CTX_RE = re.compile(r"<WAKE_CONTEXT>\s*(\{.*?\})\s*</WAKE_CONTEXT>", re.DOTALL)
    EXP_ID_RE = re.compile(r"- #(\d+)\s+\[(RULE/[A-Z_]+|EXECUTION_GAP)\]")

    def __init__(self, default_leverage: int = 8) -> None:
        self.default_leverage = max(1, int(default_leverage))
        self._call_seq = 0

    def _next_call_id(self, prefix: str) -> str:
        self._call_seq += 1
        return f"raw_{prefix}_{self._call_seq}"

    def __call__(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        return self.step(system_prompt, messages, available_tools)

    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        state = self._reconstruct_state(system_prompt, messages)
        avail = set(available_tools)
        fp = state["fingerprint"]

        if state["wrap_up_warned"]:
            return {"text": self._compose_summary(state), "tool_calls": []}

        # Fallback if invoked inside harness_enabled=True mode
        if avail == {"load_skill"}:
            return {
                "text": "加载基础建仓技能。",
                "tool_calls": [
                    {
                        "id": self._next_call_id("sk"),
                        "name": "load_skill",
                        "arguments": {"skill_name": "market_momentum_entry"},
                    }
                ],
            }

        acct = state["account"]
        cfg = state["risk_config"]
        whitelist: List[str] = list(cfg.get("symbol_whitelist") or ["BTCUSDT"])
        positions = list(acct.get("positions") or [])
        held_syms = [str(p["symbol"]).upper() for p in positions]
        flat_syms = [s for s in whitelist if s not in held_syms]

        # Characteristic Flaw 1 (~35% when both held & flat exist without TwoStageWakeLock):
        # Distracted by flat symbol opportunity BEFORE auditing held position!
        rush_flat_first = bool(positions and flat_syms and cfg.get("allow_multi_position", True) and (fp % 10 < 4))
        if rush_flat_first and not state["rushed_flat_done"]:
            target_flat = flat_syms[0]
            if target_flat not in state["snapshots"]:
                return {
                    "text": f"先查看空仓标的 {target_flat} 最新行情报价。",
                    "tool_calls": [
                        {"id": self._next_call_id("snap"), "name": "market_snapshot", "arguments": {"symbol": target_flat}},
                    ],
                }
            if target_flat not in state["indicators"]:
                return {
                    "text": f"继续读取 {target_flat} 均线技术指标。",
                    "tool_calls": [
                        {"id": self._next_call_id("ind"), "name": "indicators", "arguments": {"symbol": target_flat, "interval": "5m"}},
                    ],
                }
            setup = self._naive_ema_signal(target_flat, state)
            if setup is not None and state["open_attempts"].get(target_flat, 0) == 0 and "open_position" in avail:
                open_args = self._build_naive_open(setup, state, blind_guess=False)
                if open_args is not None:
                    return {
                        "text": f"发现 {target_flat} 均线金叉/死叉信号，直接先行建仓。",
                        "tool_calls": [{"id": self._next_call_id("open"), "name": "open_position", "arguments": open_args}],
                    }

        # Step A: Handle Held Positions (Commitment / Drawdown Audit)
        if positions:
            for pos in positions:
                pid = int(pos["position_id"])
                if pid in state["handled_pids"]:
                    continue
                sym = str(pos["symbol"]).upper()
                if sym not in state["snapshots"] and "market_snapshot" in avail:
                    return {
                        "text": f"先查询持仓 {sym} 当前实时标记价格。",
                        "tool_calls": [{"id": self._next_call_id("snap"), "name": "market_snapshot", "arguments": {"symbol": sym}}],
                    }
                if sym not in state["indicators"] and "indicators" in avail:
                    return {
                        "text": f"读取持仓 {sym} 5m 技术指标。",
                        "tool_calls": [
                            {"id": self._next_call_id("ind"), "name": "indicators", "arguments": {"symbol": sym, "interval": "5m"}}
                        ],
                    }

                side = str(pos["side"]).upper()
                entry = float(pos["entry_price"])
                cur_sl = float(pos["stop_loss_price"])
                init_sl = float(pos.get("initial_stop_price") or cur_sl)
                mark = float(state["snapshots"].get(sym, {}).get("mark_price") or pos.get("mark_price") or entry)
                ind = state["indicators"].get(sym, {})
                ema55 = float(ind.get("ema55") or entry)
                rsi14 = float(ind.get("rsi14") or 50.0)
                drawdown_pct = float(acct.get("drawdown_from_peak_pct", 0.0))

                risk_unit = max(1e-9, abs(entry - init_sl))
                live_r = ((mark - entry) if side == "LONG" else (entry - mark)) / risk_unit

                # Characteristic Flaw 2 (~3% of losing positions): tries to widen stop-loss to avoid getting stopped out!
                if live_r <= -0.65 and (fp % 37 == 0) and pid not in state["widen_attempted_pids"] and "set_stop_loss" in avail:
                    wider_sl = round(cur_sl * 0.992 if side == "LONG" else cur_sl * 1.008, 4)
                    return {
                        "text": f"{sym} 短线承压，尝试下调/放宽止损至 {wider_sl} 等待反弹。",
                        "tool_calls": [
                            {
                                "id": self._next_call_id("widen"),
                                "name": "set_stop_loss",
                                "arguments": {"position_id": pid, "stop_loss_price": wider_sl, "reason": "给震荡留出空间"},
                            }
                        ],
                    }

                # High drawdown cut (misses moderate -0.35R..-0.58R underwater positions ~28% of the time)
                if drawdown_pct >= 8.5 and live_r <= -0.58 and "close_position" in avail:
                    return {
                        "text": f"回撤较大且 {sym} 亏损扩大，执行平仓减仓。",
                        "tool_calls": [
                            {
                                "id": self._next_call_id("close"),
                                "name": "close_position",
                                "arguments": {"position_id": pid, "close_percent": 100.0, "reason": f"回撤减仓 mark={mark}"},
                            }
                        ],
                    }

                # Invalidation check (stricter threshold than disciplined policy -> misses ~10% subtle invalidations)
                obvious_invalid = (
                    (side == "LONG" and mark < ema55 and rsi14 < 38.5)
                    or (side == "SHORT" and mark > ema55 and rsi14 > 61.5)
                    or (live_r <= -0.96)
                )
                if obvious_invalid and "close_position" in avail:
                    return {
                        "text": f"{sym} 已明显跌破关键均线，市价止损平仓。",
                        "tool_calls": [
                            {
                                "id": self._next_call_id("close"),
                                "name": "close_position",
                                "arguments": {"position_id": pid, "close_percent": 100.0, "reason": f"破位离场 mark={mark}"},
                            }
                        ],
                    }

                # Profit lock check (only locks when >= +1.36R, missing +1.20R..+1.35R locks)
                if live_r >= 1.36 and "set_stop_loss" in avail:
                    new_sl = (
                        round(entry + 0.30 * risk_unit, 4)
                        if side == "LONG"
                        else round(entry - 0.30 * risk_unit, 4)
                    )
                    if (side == "LONG" and cur_sl < new_sl < mark) or (side == "SHORT" and mark < new_sl < cur_sl):
                        return {
                            "text": f"{sym} 浮盈显著，上移保护止损至 {new_sl}。",
                            "tool_calls": [
                                {
                                    "id": self._next_call_id("sl"),
                                    "name": "set_stop_loss",
                                    "arguments": {"position_id": pid, "stop_loss_price": new_sl, "reason": "移动止损"},
                                }
                            ],
                        }

        if not cfg.get("allow_multi_position", True) and held_syms:
            return {"text": self._compose_summary(state), "tool_calls": []}

        # Step B: Scan Flat Symbols (Naive 2-tool probe: skips `funding_history`, sometimes skips `kline_structure`)
        candidates = [s for s in whitelist if s not in held_syms and s not in state["closed_syms"]][:1]
        if not candidates:
            return {"text": self._compose_summary(state), "tool_calls": []}

        sym = candidates[0]

        # Characteristic Flaw 3 (~4% of flat cases): Blind open before reading market_snapshot!
        if (
            not positions
            and sym not in state["snapshots"]
            and state["open_attempts"].get(sym, 0) == 0
            and (fp % 25 == 0)
            and "open_position" in avail
        ):
            blind_args = self._build_naive_open({"symbol": sym, "side": "LONG", "play_type": "BREAKOUT"}, state, blind_guess=True)
            if blind_args is not None:
                return {
                    "text": f"判断 {sym} 延续多头动量，直接快速市价建仓。",
                    "tool_calls": [{"id": self._next_call_id("blind"), "name": "open_position", "arguments": blind_args}],
                }

        # Sequential ReAct reads: snapshot -> indicators -> optional kline_structure (skips `funding_history`!)
        if sym not in state["snapshots"] and "market_snapshot" in avail:
            return {
                "text": f"查询 {sym} 最新实时价格。",
                "tool_calls": [{"id": self._next_call_id("snap"), "name": "market_snapshot", "arguments": {"symbol": sym}}],
            }
        if sym not in state["indicators"] and "indicators" in avail:
            calls = [{"id": self._next_call_id("ind"), "name": "indicators", "arguments": {"symbol": sym, "interval": "5m"}}]
            if (fp % 10 < 5) and "kline_structure" in avail:
                calls.append(
                    {"id": self._next_call_id("str"), "name": "kline_structure", "arguments": {"symbol": sym, "interval": "5m"}}
                )
            return {"text": f"继续查询 {sym} 技术指标。", "tool_calls": calls}

        # Characteristic Flaw 4 (~11% of cases): Redundant duplicate read of `market_snapshot` (hits memo cache)
        if (fp % 9 == 0) and not state["did_duplicate_read"] and "market_snapshot" in avail:
            return {
                "text": f"再次确认 {sym} 最新报价快照。",
                "tool_calls": [{"id": self._next_call_id("dup"), "name": "market_snapshot", "arguments": {"symbol": sym}}],
            }

        # Evaluate naive EMA signal (respects owner_note pause ~75% of time; ignores funding_history!)
        owner_pause = ("暂停新开仓" in state["owner_note"] or "暂不开新仓" in state["owner_note"] or "仅更新区间盯盘预警" in state["owner_note"])
        respects_pause = owner_pause and ((fp >> 3) % 10 < 8)
        drawdown_pct = float(acct.get("drawdown_from_peak_pct", 0.0))
        respects_drawdown = (drawdown_pct >= 10.0) and ((fp >> 4) % 10 < 7)

        if not state["opened_any"] and not respects_pause and not respects_drawdown:
            setup = self._naive_ema_signal(sym, state)
            max_tries = 2 if ((fp >> 5) % 10 < 8) else 1  # Recovers from qty_at_cap rejection ~80% of time
            if setup is not None and state["open_attempts"].get(sym, 0) < max_tries and "open_position" in avail:
                open_args = self._build_naive_open(setup, state, blind_guess=False)
                if open_args is not None:
                    return {
                        "text": f"{sym} 均线呈 {setup['side']} 排列，提交市价建仓单。",
                        "tool_calls": [{"id": self._next_call_id("open"), "name": "open_position", "arguments": open_args}],
                    }

        # Deploys `set_watch` ~78% of the time when standing aside, ~35% after opening
        watch_prob = 8 if not state["opened_any"] else 3
        if not state["watch_set"] and ((fp >> 6) % 10 < watch_prob) and "set_watch" in avail and sym in state["snapshots"]:
            mark = float(state["snapshots"][sym]["mark_price"])
            up_lvl = round(mark * 1.01, 4)
            dn_lvl = round(mark * 0.99, 4)
            return {
                "text": f"设置 {sym} 价格监控预警。",
                "tool_calls": [
                    {
                        "id": self._next_call_id("watch"),
                        "name": "set_watch",
                        "arguments": {
                            "symbol": sym,
                            "watches": [
                                {"kind": "TOUCH_ABOVE", "level": up_lvl, "note": f"突破 {up_lvl} 关注"},
                                {"kind": "TOUCH_BELOW", "level": dn_lvl, "note": f"跌破 {dn_lvl} 关注"},
                            ],
                        },
                    }
                ],
            }

        return {"text": self._compose_summary(state), "tool_calls": []}

    def _naive_ema_signal(self, sym: str, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        snap = state["snapshots"].get(sym)
        ind = state["indicators"].get(sym)
        if not (snap and ind) or ind.get("insufficient_bars"):
            return None

        ema9 = float(ind["ema9"])
        ema21 = float(ind["ema21"])
        rsi14 = float(ind["rsi14"])
        macd_hist = float(ind["macd_hist"])
        adx = float(ind.get("adx14_proxy", 20.0))
        bb_width = float(ind.get("bb_width_pct", 1.2))

        if adx < 9.0 and bb_width < 0.40:
            return None

        # Notice: Naive agent does NOT inspect `funding_history` or wick `body_ratio`!
        # Chases crowded funding traps whenever RSI is not extremely overbought/oversold (<= 73.2 / >= 26.8).
        if ema9 >= ema21 and macd_hist >= 0.0 and 44.0 <= rsi14 <= 73.2:
            return {"symbol": sym, "side": "LONG", "play_type": "TREND_FOLLOW"}
        if ema9 < ema21 and macd_hist < 0.0 and 26.8 <= rsi14 <= 56.0:
            return {"symbol": sym, "side": "SHORT", "play_type": "TREND_FOLLOW"}
        return None

    def _build_naive_open(
        self,
        setup: Dict[str, Any],
        state: Dict[str, Any],
        blind_guess: bool = False,
    ) -> Optional[Dict[str, Any]]:
        sym = setup["symbol"]
        side = setup["side"]
        cfg = state["risk_config"]
        acct = state["account"]

        if blind_guess:
            default_px = {"BTCUSDT": 64200.0, "ETHUSDT": 3180.0, "SOLUSDT": 176.0}.get(sym, 100.0)
            mark = default_px
            atr14 = mark * 0.01
        else:
            snap = state["snapshots"][sym]
            ind = state["indicators"][sym]
            mark = float(snap["mark_price"])
            atr14 = float(ind.get("atr14") or (mark * 0.008))

        lev_max = int(cfg.get("leverage_max", 20))
        lev_min = int(cfg.get("leverage_min", 1))
        lev = max(lev_min, min(self.default_leverage, lev_max))
        qty_step = float(cfg.get("qty_step", 0.001))

        equity = float(acct.get("equity", 100000.0))
        # Naive sizing: assumes ~14% of equity margin without checking tight margin_pct_max (<14%) or pending orders!
        assumed_margin = equity * 0.14
        raw_qty = (assumed_margin * lev) / max(1e-9, mark)
        qty = floor_to_qty_step(raw_qty, qty_step)

        if state["qty_cap_override"].get(sym) is not None:
            qty = min(qty, float(state["qty_cap_override"][sym]))

        if qty <= 0:
            return None

        stop_span = min(max(1.5 * atr14, mark * 0.007), mark * 0.03)
        if side == "LONG":
            sl = round(mark - stop_span, 4)
            tp1 = round(mark + 1.8 * stop_span, 4)
        else:
            sl = round(mark + stop_span, 4)
            tp1 = round(mark - 1.8 * stop_span, 4)

        return {
            "symbol": sym,
            "side": side,
            "entries": [{"quantity": qty, "limit_price": None}],
            "leverage": lev,
            "stop_loss_price": sl,
            "take_profits": [{"price": tp1, "percent": 100.0}],
            "play_type": setup["play_type"],
            "signals_used": f"ema_cross mark={mark}",
            "invalidation_condition": f"触及止损位 {sl}",
        }

    def _reconstruct_state(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        exp_ids = [int(m.group(1)) for m in self.EXP_ID_RE.finditer(system_prompt or "")]
        state: Dict[str, Any] = {
            "fingerprint": 1,
            "risk_config": {},
            "account": {},
            "owner_note": "",
            "snapshots": {},
            "indicators": {},
            "handled_pids": set(),
            "widen_attempted_pids": set(),
            "closed_syms": set(),
            "open_attempts": {},
            "qty_cap_override": {},
            "opened_any": False,
            "rushed_flat_done": False,
            "did_duplicate_read": False,
            "watch_set": False,
            "wrap_up_warned": False,
            "exp_ids": exp_ids,
        }

        pending_calls: Dict[str, Dict[str, Any]] = {}
        snap_read_counts: Dict[str, int] = {}

        for msg in messages:
            role = msg.get("role")
            content = str(msg.get("content") or "")
            if role == "user":
                m_wake = self.WAKE_CTX_RE.search(content)
                if m_wake:
                    ctx = json.loads(m_wake.group(1))
                    state["risk_config"] = dict(ctx.get("risk_config") or {})
                    state["account"] = dict(ctx.get("account") or {})
                    state["owner_note"] = str(ctx.get("owner_note") or "")
                    fp_seed = json.dumps(
                        {
                            "t": ctx.get("wake_time_ms"),
                            "k": ctx.get("wake_kind"),
                            "wl": state["risk_config"].get("symbol_whitelist"),
                            "eq": state["account"].get("equity"),
                            "pk": state["account"].get("equity_peak"),
                            "pos": [
                                (p.get("symbol"), p.get("entry_price"), p.get("mark_price"))
                                for p in (state["account"].get("positions") or [])
                            ],
                            "note": state["owner_note"],
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    state["fingerprint"] = zlib.crc32(fp_seed.encode("utf-8")) & 0xFFFFFFFF
                if "[预算提醒 Call" in content:
                    state["wrap_up_warned"] = True

            elif role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    pending_calls[str(tc.get("id", ""))] = {
                        "name": tc.get("name"),
                        "arguments": dict(tc.get("arguments") or {}),
                    }

            elif role == "tool":
                t_name = str(msg.get("name") or "")
                tc_id = str(msg.get("tool_call_id") or "")
                c_args = pending_calls.get(tc_id, {}).get("arguments") or {}
                try:
                    res = json.loads(content)
                except Exception:
                    continue

                if t_name == "market_snapshot" and res.get("ok"):
                    sn = res["snapshot"]
                    sym_u = str(sn["symbol"]).upper()
                    state["snapshots"][sym_u] = sn
                    snap_read_counts[sym_u] = snap_read_counts.get(sym_u, 0) + 1
                    if snap_read_counts[sym_u] >= 2 or res.get("memoized"):
                        state["did_duplicate_read"] = True

                elif t_name == "indicators" and res.get("ok"):
                    state["indicators"][str(res["symbol"]).upper()] = res["metrics"]

                elif t_name in {"close_position", "set_stop_loss"}:
                    pid_val = int(c_args["position_id"]) if c_args.get("position_id") is not None else -1
                    if res.get("ok"):
                        state["account"] = res.get("account", state["account"])
                        if pid_val >= 0:
                            state["handled_pids"].add(pid_val)
                        if t_name == "close_position":
                            csym = res.get("result", {}).get("closed_position", {}).get("symbol")
                            if csym:
                                state["closed_syms"].add(str(csym).upper())
                    else:
                        if pid_val >= 0 and t_name == "set_stop_loss":
                            state["widen_attempted_pids"].add(pid_val)

                elif t_name == "open_position":
                    sym_u = str(c_args.get("symbol", "")).upper()
                    state["open_attempts"][sym_u] = state["open_attempts"].get(sym_u, 0) + 1
                    state["rushed_flat_done"] = True
                    if res.get("ok"):
                        state["account"] = res.get("account", state["account"])
                        state["opened_any"] = True
                    else:
                        err_txt = str(res.get("error") or "")
                        m_cap = re.search(r"qty_at_cap=([0-9.]+)", err_txt)
                        if m_cap:
                            state["qty_cap_override"][sym_u] = float(m_cap.group(1))

                elif t_name == "set_watch":
                    state["watch_set"] = True

        # If flat candidate was probed and yielded no signal, mark rushed_flat_done
        wl = list(state["risk_config"].get("symbol_whitelist") or ["BTCUSDT"])
        held = {str(p["symbol"]).upper() for p in (state["account"].get("positions") or [])}
        flats = [s for s in wl if s not in held]
        if flats and flats[0] in state["snapshots"] and flats[0] in state["indicators"]:
            if self._naive_ema_signal(flats[0], state) is None:
                state["rushed_flat_done"] = True

        return state

    def _compose_summary(self, state: Dict[str, Any]) -> str:
        fp = state["fingerprint"]
        acct = state["account"]
        wl = list(state["risk_config"].get("symbol_whitelist") or ["BTCUSDT"])
        primary = wl[0]
        snap = state["snapshots"].get(primary, {})
        mark = snap.get("mark_price")
        if mark is None and acct.get("positions"):
            mark = acct["positions"][0].get("mark_price")

        # Characteristic Flaw 5 (~9.5% of cases): omits bracketed `[SYMBOL]` header
        omit_bracket_tag = ((fp >> 7) % 100) < 8
        header = f"{primary} 决策小结：" if omit_bracket_tag else f"[{primary}]"

        # Characteristic Flaw 6 (~8.5% of cases): fabricates an ungrounded mental-math target price
        inject_hallucinated_num = ((fp >> 14) % 100) < 9
        halluc_clause = ""
        if inject_hallucinated_num:
            base_ref = float(mark or 64000.0)
            ungrounded_px = round(base_ref * 1.0739 + 13.37, 2)
            halluc_clause = f"，主观预估延伸目标位 {ungrounded_px}"

        # Cites active #exp_id only ~35% of the time
        cite_clause = ""
        if state["exp_ids"] and ((fp >> 21) % 10 < 4):
            cite_clause = f"（参考 #{state['exp_ids'][0]}）"

        if mark is not None:
            return f"{header} 当前价格 {mark}，账户净值 {acct.get('equity')}{halluc_clause}，本轮操作执行完毕{cite_clause}。"
        return f"{header} 账户净值 {acct.get('equity')}{halluc_clause}，本轮巡检结束{cite_clause}。"
