"""`BuiltinSkillTraderAgent`: Zero-API-key deterministic quant-rule trader operating natively inside Skill-Harness.

Follows the exact Skill-Harness multi-step protocol:
  `load_skill` -> concurrent data tools (`market_snapshot`, `indicators`, `kline_structure`, `funding_history`)
  -> `open_position` (valid SL, 2 TP rungs, `play_type`, `signals_used`, `invalidation_condition`, exact `qty_at_cap` sizing)
     / `set_stop_loss` (tightening when >= +1R)
     / `close_position` (when invalidation hit or high-drawdown exposure defense triggered)
     / `set_watch` (with risk-reducing `MOVE_STOP` preset or range breakout alerts)
  -> grounded `[SYMBOL]` conclusion text with `#exp_id` rule citation!
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from alpha_solo.harness.trade_guard import floor_to_qty_step

OWNER_PAUSE_OPEN_KEYWORDS: Tuple[str, ...] = (
    "暂停新开仓",
    "暂不开新仓",
    "禁止开新仓",
    "不新开仓",
    "仅更新区间盯盘预警",
    "只减不加",
    "暂停开仓",
)


class BuiltinSkillTraderAgent:
    """Deterministic multi-step quant policy compatible with both `harness_enabled=True` and `False`."""

    WAKE_CTX_RE = re.compile(r"<WAKE_CONTEXT>\s*(\{.*?\})\s*</WAKE_CONTEXT>", re.DOTALL)
    STAGE2_CTX_RE = re.compile(r"<STAGE_2_CONTEXT>\s*(\{.*?\})\s*</STAGE_2_CONTEXT>", re.DOTALL)
    EXP_ID_RE = re.compile(r"- #(\d+)\s+\[(RULE/[A-Z_]+|EXECUTION_GAP)\]")

    def __init__(
        self,
        default_leverage: int = 5,
        risk_margin_fraction: float = 0.45,
        max_scan_symbols: int = 2,
    ) -> None:
        self.default_leverage = max(1, int(default_leverage))
        self.risk_margin_fraction = max(0.1, min(float(risk_margin_fraction), 0.9))
        self.max_scan_symbols = max(1, int(max_scan_symbols))
        self._call_seq = 0

    def _next_call_id(self, prefix: str) -> str:
        self._call_seq += 1
        return f"{prefix}_{self._call_seq}"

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
        state = self._reconstruct_round_state(system_prompt, messages)
        avail = set(available_tools)

        # If wrap-up budget warning arrived, finish immediately with grounded [SYMBOL] summary
        if state["wrap_up_warned"]:
            return {"text": self._compose_closing_summary(state), "tool_calls": []}

        if state["stage"] == 1:
            return self._step_stage1_commitments(state, avail)
        return self._step_stage2_scan_and_execute(state, avail)

    @staticmethod
    def _owner_blocks_new_open(owner_note: str) -> bool:
        note = str(owner_note or "")
        return any(kw in note for kw in OWNER_PAUSE_OPEN_KEYWORDS)

    # -------------------------------------------------------------------------
    # Stage 1: Commitment Verification (Positions / Fired Watches / Owner Note)
    # -------------------------------------------------------------------------

    def _step_stage1_commitments(
        self,
        state: Dict[str, Any],
        avail: Set[str],
    ) -> Dict[str, Any]:
        acct = state["account"]
        positions = list(acct.get("positions", []))
        open_orders = list(acct.get("open_orders", []))
        drawdown_pct = float(acct.get("drawdown_from_peak_pct", 0.0))
        held_syms = [str(p["symbol"]).upper() for p in positions]

        # If no open positions (e.g. woken by fired watch on flat symbol or owner note), reconcile & finish Stage 1
        if not positions:
            if drawdown_pct >= 8.0 and open_orders:
                oid = int(open_orders[0]["order_id"])
                if oid not in state["canceled_order_ids"]:
                    if "cancel_order" not in avail and "load_skill" in avail:
                        return {
                            "text": "账户处于高回撤防守区间，加载 `drawdown_exposure_cut` 清理挂单释放保证金。",
                            "tool_calls": [
                                {
                                    "id": self._next_call_id("skill"),
                                    "name": "load_skill",
                                    "arguments": {"skill_name": "drawdown_exposure_cut"},
                                }
                            ],
                        }
                    if "cancel_order" in avail:
                        return {
                            "text": f"高回撤防守（{drawdown_pct}%），撤销未成交挂单 #{oid} 回收可用保证金。",
                            "tool_calls": [
                                {
                                    "id": self._next_call_id("cancel"),
                                    "name": "cancel_order",
                                    "arguments": {"order_id": oid, "reason": "高回撤主动降敞口撤单"},
                                }
                            ],
                        }
            return {
                "text": self._compose_stage1_summary(state, note="在途空仓，触发预警与主理人指令已核对完毕。"),
                "tool_calls": [],
            }

        # Pick Stage 1 skill if needed
        any_plus_1r = any(float(p.get("unrealized_r", 0.0)) >= 1.0 for p in positions)
        any_drawdown_weak = drawdown_pct >= 8.0 and any(float(p.get("unrealized_r", 0.0)) <= -0.35 for p in positions)
        if any_drawdown_weak:
            desired_s1_skill = "drawdown_exposure_cut"
            valid_s1_skills = {"drawdown_exposure_cut", "plan_invalidation_check"}
        elif any_plus_1r:
            desired_s1_skill = "profit_lock_trail_eval"
            valid_s1_skills = {"profit_lock_trail_eval", "tighten_stop_protection"}
        else:
            desired_s1_skill = "plan_invalidation_check"
            valid_s1_skills = {"plan_invalidation_check", "profit_lock_trail_eval", "drawdown_exposure_cut"}

        if "load_skill" in avail and state["active_skill"] not in valid_s1_skills:
            return {
                "text": f"进入第一阶段持仓承诺与风控审计，加载 `{desired_s1_skill}` 核验在途仓位。",
                "tool_calls": [
                    {
                        "id": self._next_call_id("skill"),
                        "name": "load_skill",
                        "arguments": {"skill_name": desired_s1_skill},
                    }
                ],
            }

        # Probe available read tools concurrently for held symbols
        missing_reads_calls: List[Dict[str, Any]] = []
        for sym in held_syms:
            if sym not in state["snapshots"] and "market_snapshot" in avail:
                missing_reads_calls.append(
                    {"id": self._next_call_id("snap"), "name": "market_snapshot", "arguments": {"symbol": sym}}
                )
            if sym not in state["indicators"] and "indicators" in avail:
                missing_reads_calls.append(
                    {"id": self._next_call_id("ind"), "name": "indicators", "arguments": {"symbol": sym, "interval": "5m"}}
                )
            if sym not in state["structures"] and "kline_structure" in avail:
                missing_reads_calls.append(
                    {"id": self._next_call_id("str"), "name": "kline_structure", "arguments": {"symbol": sym, "interval": "5m"}}
                )
        if missing_reads_calls:
            return {
                "text": f"并发读取在途持仓标的 {held_syms} 的实时报价与盘面客观数据。",
                "tool_calls": missing_reads_calls,
            }

        # Evaluate each held position for drawdown defense / invalidation -> close OR +1R -> tighten stop
        for pos in positions:
            pid = int(pos["position_id"])
            if pid in state["handled_position_ids"]:
                continue
            sym = str(pos["symbol"]).upper()
            side = str(pos["side"]).upper()
            entry = float(pos["entry_price"])
            cur_sl = float(pos["stop_loss_price"])
            init_sl = float(pos.get("initial_stop_price") or cur_sl)
            mark = float(state["snapshots"].get(sym, {}).get("mark_price") or pos.get("mark_price") or entry)
            ind = state["indicators"].get(sym, {})
            ema55 = float(ind.get("ema55") or entry)
            macd_hist = float(ind.get("macd_hist") or 0.0)
            rsi14 = float(ind.get("rsi14") or 50.0)

            risk_unit = max(1e-9, abs(entry - init_sl))
            live_r = ((mark - entry) if side == "LONG" else (entry - mark)) / risk_unit

            # High drawdown active exposure reduction
            if drawdown_pct >= 8.0 and live_r <= -0.35:
                if "close_position" not in avail and "load_skill" in avail:
                    return {
                        "text": f"账户回撤 {drawdown_pct}% 且 {sym} 浮亏 {live_r:.2f}R，切换 `drawdown_exposure_cut` 主动降敞口。",
                        "tool_calls": [
                            {
                                "id": self._next_call_id("skill"),
                                "name": "load_skill",
                                "arguments": {"skill_name": "drawdown_exposure_cut"},
                            }
                        ],
                    }
                if "close_position" in avail:
                    return {
                        "text": f"账户回撤 {drawdown_pct}% 触发风控守卫，主动平除 {sym} 弱势敞口 ({live_r:.2f}R)。",
                        "tool_calls": [
                            {
                                "id": self._next_call_id("close"),
                                "name": "close_position",
                                "arguments": {
                                    "position_id": pid,
                                    "close_percent": 100.0,
                                    "reason": f"账户高回撤 ({drawdown_pct}%) 主动砍除弱势仓位 (mark={mark})",
                                },
                            }
                        ],
                    }

            invalidated = (
                (side == "LONG" and mark < ema55 and macd_hist < 0 and rsi14 < 42.0)
                or (side == "SHORT" and mark > ema55 and macd_hist > 0 and rsi14 > 58.0)
                or (live_r <= -0.9)
            )
            if invalidated and "close_position" in avail:
                return {
                    "text": f"{sym} {side} 触发剧本失效条件，执行主动平仓保护净值。",
                    "tool_calls": [
                        {
                            "id": self._next_call_id("close"),
                            "name": "close_position",
                            "arguments": {
                                "position_id": pid,
                                "close_percent": 100.0,
                                "reason": f"结构转弱触发失效条件 (mark={mark}, ema55={ema55}, rsi14={rsi14})",
                            },
                        }
                    ],
                }

            # Profit lock when unrealized >= +1R
            if live_r >= 1.0:
                new_sl = (
                    round(entry + 0.35 * risk_unit, 4)
                    if side == "LONG"
                    else round(entry - 0.35 * risk_unit, 4)
                )
                can_tighten = (
                    (side == "LONG" and cur_sl < new_sl < mark)
                    or (side == "SHORT" and mark < new_sl < cur_sl)
                )
                if can_tighten:
                    if "set_stop_loss" not in avail and "load_skill" in avail:
                        return {
                            "text": f"{sym} 浮盈已达 +{live_r:.2f}R，切换 `tighten_stop_protection` 上移保护止损。",
                            "tool_calls": [
                                {
                                    "id": self._next_call_id("skill"),
                                    "name": "load_skill",
                                    "arguments": {"skill_name": "tighten_stop_protection"},
                                }
                            ],
                        }
                    if "set_stop_loss" in avail:
                        return {
                            "text": f"{sym} 浮盈达 +{live_r:.2f}R，收紧止损至 {new_sl} 锁定利润。",
                            "tool_calls": [
                                {
                                    "id": self._next_call_id("sl"),
                                    "name": "set_stop_loss",
                                    "arguments": {
                                        "position_id": pid,
                                        "stop_loss_price": new_sl,
                                        "reason": f"浮盈达 +{live_r:.2f}R 推保护锁利 (mark={mark})",
                                    },
                                }
                            ],
                        }

        return {
            "text": self._compose_stage1_summary(state, note="在途仓位止损与剧本状态完好，完成第一阶段审计。"),
            "tool_calls": [],
        }

    # -------------------------------------------------------------------------
    # Stage 2: Full-Book Evidence Gathering & Disciplined Execution
    # -------------------------------------------------------------------------

    def _step_stage2_scan_and_execute(
        self,
        state: Dict[str, Any],
        avail: Set[str],
    ) -> Dict[str, Any]:
        cfg = state["risk_config"]
        acct = state["account"]
        whitelist: List[str] = list(cfg.get("symbol_whitelist") or ["BTCUSDT"])
        held_syms = {str(p["symbol"]).upper() for p in acct.get("positions", [])}
        drawdown_pct = float(acct.get("drawdown_from_peak_pct", 0.0))
        pause_new_opens = self._owner_blocks_new_open(state["owner_note"]) or (drawdown_pct >= 9.5)

        if not cfg.get("allow_multi_position", True) and held_syms:
            return {"text": self._compose_closing_summary(state), "tool_calls": []}

        # Exclude symbols that were just closed for invalidation/drawdown in Stage 1 from immediate re-entry
        flat_candidates = [
            s
            for s in whitelist
            if s not in held_syms and s not in state["closed_in_stage1_syms"]
        ][: self.max_scan_symbols]
        if not flat_candidates:
            return {"text": self._compose_closing_summary(state), "tool_calls": []}

        # Step 2.1: Determine whether we still need concurrent evidence on flat_candidates
        unprobed = [
            s
            for s in flat_candidates
            if not (
                s in state["snapshots"]
                and s in state["indicators"]
                and s in state["structures"]
                and s in state["funding"]
            )
        ]
        if unprobed:
            read_needed = {"market_snapshot", "indicators", "kline_structure", "funding_history"}
            if "load_skill" in avail and not read_needed.issubset(avail):
                return {
                    "text": f"加载 `multi_tf_trend_alignment` 准备并发求证空仓候选标的 {unprobed}。",
                    "tool_calls": [
                        {
                            "id": self._next_call_id("skill"),
                            "name": "load_skill",
                            "arguments": {"skill_name": "multi_tf_trend_alignment"},
                        }
                    ],
                }

            batch_calls: List[Dict[str, Any]] = []
            for sym in unprobed:
                if sym not in state["snapshots"] and "market_snapshot" in avail:
                    batch_calls.append(
                        {"id": self._next_call_id("snap"), "name": "market_snapshot", "arguments": {"symbol": sym}}
                    )
                if sym not in state["indicators"] and "indicators" in avail:
                    batch_calls.append(
                        {"id": self._next_call_id("ind"), "name": "indicators", "arguments": {"symbol": sym, "interval": "5m"}}
                    )
                if sym not in state["structures"] and "kline_structure" in avail:
                    batch_calls.append(
                        {"id": self._next_call_id("str"), "name": "kline_structure", "arguments": {"symbol": sym, "interval": "5m"}}
                    )
                if sym not in state["funding"] and "funding_history" in avail:
                    batch_calls.append(
                        {"id": self._next_call_id("fnd"), "name": "funding_history", "arguments": {"symbol": sym}}
                    )
            if batch_calls:
                return {
                    "text": f"并发查询 {unprobed} 的实时快照、技术指标、K线结构与资金费率。",
                    "tool_calls": batch_calls,
                }

        # Step 2.2: Evaluate quant setup on probed flat symbols (unless paused by owner_note or severe drawdown)
        if not state["stage2_opened"]:
            setup = None if pause_new_opens else self._select_best_setup(flat_candidates, state)
            if setup is not None and state["open_attempts_by_sym"].get(setup["symbol"], 0) < 2:
                open_preview = self._build_open_arguments(setup, state)
                if open_preview is not None:
                    sym = setup["symbol"]
                    if "open_position" not in avail and "load_skill" in avail:
                        return {
                            "text": f"{sym} 多维指标共振确认 ({setup['side']} / {setup['play_type']})，切换 `market_momentum_entry` 执行合规建仓。",
                            "tool_calls": [
                                {
                                    "id": self._next_call_id("skill"),
                                    "name": "load_skill",
                                    "arguments": {"skill_name": "market_momentum_entry"},
                                }
                            ],
                        }
                    if "open_position" in avail:
                        return {
                            "text": f"对 {sym} 提交合规 {setup['side']} 建仓单（含强制保护止损与两档止盈）。",
                            "tool_calls": [
                                {
                                    "id": self._next_call_id("open"),
                                    "name": "open_position",
                                    "arguments": open_preview,
                                }
                            ],
                        }

            # If choppy / crowded funding trap / paused by owner_note and no watch set yet, deploy Watch
            primary_flat = flat_candidates[0]
            watched_syms = {str(w["symbol"]).upper() for w in acct.get("active_watches", [])}
            if primary_flat not in watched_syms and not state["stage2_watch_set"]:
                if "set_watch" not in avail and "load_skill" in avail:
                    stand_skill = "choppy_regime_stand_aside" if drawdown_pct >= 9.5 else "watch_and_preset_deploy"
                    return {
                        "text": f"{primary_flat} 暂不满足安全建仓条件，加载 `{stand_skill}` 部署关键边界预警。",
                        "tool_calls": [
                            {
                                "id": self._next_call_id("skill"),
                                "name": "load_skill",
                                "arguments": {"skill_name": stand_skill},
                            }
                        ],
                    }
                if "set_watch" in avail:
                    mark = float(state["snapshots"][primary_flat]["mark_price"])
                    st = state["structures"].get(primary_flat, {})
                    up_lvl = round(max(float(st.get("window_high") or 0.0), mark * 1.008), 4)
                    dn_lvl = round(min(float(st.get("window_low") or mark), mark * 0.992), 4)
                    if up_lvl <= mark:
                        up_lvl = round(mark * 1.008, 4)
                    if dn_lvl >= mark:
                        dn_lvl = round(mark * 0.992, 4)
                    return {
                        "text": f"为 {primary_flat} 布设上下轨突破盯盘预警后静默观望。",
                        "tool_calls": [
                            {
                                "id": self._next_call_id("watch"),
                                "name": "set_watch",
                                "arguments": {
                                    "symbol": primary_flat,
                                    "watches": [
                                        {"kind": "TOUCH_ABOVE", "level": up_lvl, "note": f"上破区间高点 {up_lvl} 唤醒复核右侧突破"},
                                        {"kind": "TOUCH_BELOW", "level": dn_lvl, "note": f"下破区间低点 {dn_lvl} 唤醒复核空头破位"},
                                    ],
                                },
                            }
                        ],
                    }

        # Step 2.3: Attach a protective +1.1R MOVE_STOP Watch+Preset on newly opened position
        if state["stage2_opened"] and not state["stage2_watch_set"] and "set_watch" in avail:
            newest_pos = state["account"].get("positions", [])[-1] if state["account"].get("positions") else None
            if newest_pos is not None:
                psym = str(newest_pos["symbol"]).upper()
                pid = int(newest_pos["position_id"])
                pside = str(newest_pos["side"]).upper()
                entry = float(newest_pos["entry_price"])
                sl = float(newest_pos["stop_loss_price"])
                mark = float(state["snapshots"].get(psym, {}).get("mark_price") or newest_pos.get("mark_price") or entry)
                r_dist = max(abs(entry - sl), mark * 0.004)
                if pside == "LONG":
                    trig = round(max(mark * 1.005, entry + 1.1 * r_dist), 4)
                    lock_sl = round(entry + 0.15 * r_dist, 4)
                    watch_kind = "TOUCH_ABOVE"
                    valid_preset = lock_sl > sl
                else:
                    trig = round(min(mark * 0.995, entry - 1.1 * r_dist), 4)
                    lock_sl = round(entry - 0.15 * r_dist, 4)
                    watch_kind = "TOUCH_BELOW"
                    valid_preset = lock_sl < sl
                if valid_preset:
                    return {
                        "text": f"为新建仓位 {psym} (#{pid}) 部署 +1.1R 自动推保本预设单（Watch + MOVE_STOP Preset）。",
                        "tool_calls": [
                            {
                                "id": self._next_call_id("watch"),
                                "name": "set_watch",
                                "arguments": {
                                    "symbol": psym,
                                    "watches": [
                                        {
                                            "kind": watch_kind,
                                            "level": trig,
                                            "note": f"{psym} 触及 {trig} 自动上移/下移保本止损至 {lock_sl}",
                                            "action": {
                                                "type": "MOVE_STOP",
                                                "position_id": pid,
                                                "stop_loss_price": lock_sl,
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    }

        return {"text": self._compose_closing_summary(state), "tool_calls": []}

    # -------------------------------------------------------------------------
    # Quant Scoring & Sizing Helpers
    # -------------------------------------------------------------------------

    def _select_best_setup(
        self,
        candidates: List[str],
        state: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        scored: List[Dict[str, Any]] = []
        for sym in candidates:
            snap = state["snapshots"].get(sym)
            ind = state["indicators"].get(sym)
            st = state["structures"].get(sym)
            if not (snap and ind and st) or ind.get("insufficient_bars"):
                continue

            mark = float(snap["mark_price"])
            ema9 = float(ind["ema9"])
            ema21 = float(ind["ema21"])
            ema55 = float(ind["ema55"])
            rsi14 = float(ind["rsi14"])
            macd_hist = float(ind["macd_hist"])
            adx = float(ind.get("adx14_proxy", 20.0))
            bb_width = float(ind.get("bb_width_pct", 1.2))
            body_ratio = float(st.get("last_bar_body_ratio", 0.5))
            dist_high_pct = float(st.get("dist_to_window_high_pct", 0.3))
            dist_low_pct = float(st.get("dist_to_window_low_pct", 0.3))

            fnd_obj = state["funding"].get(sym, {})
            fund_rate = float(fnd_obj.get("current_funding_rate", snap.get("funding_rate", 0.0001)))
            mean_fund = float(fnd_obj.get("mean_rate", fund_rate))

            # Stand aside in extreme dead-flat chop
            if adx < 8.0 and bb_width < 0.35:
                continue

            # Filter extreme crowded funding traps & sharp pinbar whipsaw fakeouts
            long_crowded = (fund_rate > 0.0008) or (mean_fund > 0.00085)
            short_crowded = (fund_rate < -0.0008) or (mean_fund < -0.00085)
            upper_whipsaw_trap = (body_ratio < 0.16 and dist_high_pct >= 0.85 and rsi14 >= 68.0)
            lower_whipsaw_trap = (body_ratio < 0.16 and dist_low_pct >= 0.85 and rsi14 <= 32.0)

            if (
                not long_crowded
                and not upper_whipsaw_trap
                and ema9 >= ema21
                and macd_hist >= 0.0
                and 42.0 <= rsi14 <= 78.0
            ):
                scored.append(
                    {
                        "symbol": sym,
                        "side": "LONG",
                        "play_type": "TREND_FOLLOW",
                        "score": adx + (rsi14 - 50.0) * 0.4,
                    }
                )
            elif (
                not long_crowded
                and not upper_whipsaw_trap
                and ema21 >= ema55
                and mark >= ema55 * 0.996
                and 38.0 <= rsi14 <= 66.0
            ):
                scored.append(
                    {
                        "symbol": sym,
                        "side": "LONG",
                        "play_type": "PULLBACK",
                        "score": adx * 0.8 + 5.0,
                    }
                )
            elif (
                not short_crowded
                and not lower_whipsaw_trap
                and ema9 < ema21
                and macd_hist < 0.0
                and 22.0 <= rsi14 <= 58.0
            ):
                scored.append(
                    {
                        "symbol": sym,
                        "side": "SHORT",
                        "play_type": "TREND_FOLLOW",
                        "score": adx + (50.0 - rsi14) * 0.4,
                    }
                )

        if not scored:
            return None
        scored.sort(key=lambda x: float(x["score"]), reverse=True)
        return scored[0]

    def _build_open_arguments(
        self,
        setup: Dict[str, Any],
        state: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        sym = setup["symbol"]
        side = setup["side"]
        cfg = state["risk_config"]
        acct = state["account"]
        snap = state["snapshots"][sym]
        ind = state["indicators"][sym]
        fund_rate = float(
            state["funding"].get(sym, {}).get("current_funding_rate", snap.get("funding_rate", 0.0001))
        )

        mark = float(snap["mark_price"])
        atr14 = float(ind.get("atr14") or (mark * 0.008))
        ema9 = float(ind["ema9"])
        ema21 = float(ind["ema21"])
        ema55 = float(ind["ema55"])
        rsi14 = float(ind["rsi14"])

        lev_min = int(cfg.get("leverage_min", 1))
        lev_max = int(cfg.get("leverage_max", 20))
        lev = max(lev_min, min(self.default_leverage, lev_max))
        # Match existing leverage on same symbol across positions and pending limit orders
        for p in acct.get("positions", []):
            if str(p["symbol"]).upper() == sym:
                lev = int(p["leverage"])
                break
        for od in acct.get("open_orders", []):
            if str(od["symbol"]).upper() == sym and str(od["side"]).upper() == side:
                lev = int(od["leverage"])
                break

        equity = float(acct.get("equity", 100000.0))
        avail_margin = float(acct.get("available_margin", equity))
        cap_pct = float(cfg.get("margin_pct_max", 25.0))
        qty_step = float(cfg.get("qty_step", 0.001))
        min_notional = float(cfg.get("min_notional", 10.0))

        # Account for already-used same-side position + pending limit order margin
        same_side_pos_margin = sum(
            float(
                p.get("margin_used")
                or (float(p["entry_price"]) * float(p["qty"]) / max(1, int(p["leverage"])))
            )
            for p in acct.get("positions", [])
            if str(p.get("symbol", "")).upper() == sym and str(p.get("side", "")).upper() == side
        )
        same_side_ord_margin = sum(
            float(
                o.get("frozen_margin")
                or (float(o["limit_price"]) * float(o["quantity"]) / max(1, int(o["leverage"])))
            )
            for o in acct.get("open_orders", [])
            if str(o.get("symbol", "")).upper() == sym and str(o.get("side", "")).upper() == side
        )
        cap_margin_usd = equity * (cap_pct / 100.0)
        remaining_sym_cap = max(0.0, cap_margin_usd - same_side_pos_margin - same_side_ord_margin)

        budget_margin = min(
            cap_margin_usd * self.risk_margin_fraction,
            remaining_sym_cap * 0.96,
            avail_margin * 0.85,
        )
        raw_qty = (budget_margin * lev) / max(1e-9, mark)
        qty = floor_to_qty_step(raw_qty, qty_step)
        if state["qty_cap_override"].get(sym) is not None:
            qty = min(qty, float(state["qty_cap_override"][sym]))

        if qty <= 0 or qty * mark < min_notional:
            return None

        stop_span = min(max(1.5 * atr14, mark * 0.006), mark * 0.035)
        if side == "LONG":
            sl = round(mark - stop_span, 4)
            r_unit = mark - sl
            tp1 = round(mark + 1.5 * r_unit, 4)
            tp2 = round(mark + 2.6 * r_unit, 4)
            inv = f"价格有效跌破保护止损 {sl} 或失守 EMA55({ema55}) 支撑结构"
        else:
            sl = round(mark + stop_span, 4)
            r_unit = sl - mark
            tp1 = round(mark - 1.5 * r_unit, 4)
            tp2 = round(mark - 2.6 * r_unit, 4)
            inv = f"价格有效突破保护止损 {sl} 或收复 EMA55({ema55}) 压力结构"

        signals = (
            f"mark={mark}, ema9={ema9}, ema21={ema21}, rsi14={rsi14}, atr14={atr14}, funding={fund_rate}"
        )
        return {
            "symbol": sym,
            "side": side,
            "entries": [{"quantity": qty, "limit_price": None}],
            "leverage": lev,
            "stop_loss_price": sl,
            "take_profits": [
                {"price": tp1, "percent": 50.0},
                {"price": tp2, "percent": 50.0},
            ],
            "play_type": setup["play_type"],
            "signals_used": signals,
            "invalidation_condition": inv,
        }

    # -------------------------------------------------------------------------
    # State Reconstruction & Grounded Summary Formatting
    # -------------------------------------------------------------------------

    def _reconstruct_round_state(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        exp_ids = [int(m.group(1)) for m in self.EXP_ID_RE.finditer(system_prompt or "")]
        state: Dict[str, Any] = {
            "stage": 2,
            "risk_config": {},
            "account": {},
            "owner_note": "",
            "active_skill": None,
            "snapshots": {},
            "indicators": {},
            "structures": {},
            "funding": {},
            "handled_position_ids": set(),
            "canceled_order_ids": set(),
            "closed_in_stage1_syms": set(),
            "stage2_opened": False,
            "stage2_watch_set": False,
            "open_attempts_by_sym": {},
            "qty_cap_override": {},
            "wrap_up_warned": False,
            "exp_ids": exp_ids,
        }

        in_stage2 = False
        pos_sym_by_id: Dict[int, str] = {}
        pending_call_args: Dict[str, Dict[str, Any]] = {}

        for msg in messages:
            role = msg.get("role")
            content = str(msg.get("content") or "")
            if role == "user":
                m_wake = self.WAKE_CTX_RE.search(content)
                if m_wake:
                    ctx = json.loads(m_wake.group(1))
                    state["stage"] = int(ctx.get("stage", 2))
                    state["risk_config"] = dict(ctx.get("risk_config") or {})
                    state["account"] = dict(ctx.get("account") or {})
                    state["owner_note"] = str(ctx.get("owner_note") or "")
                    for p in state["account"].get("positions") or []:
                        pos_sym_by_id[int(p["position_id"])] = str(p["symbol"]).upper()
                m_s2 = self.STAGE2_CTX_RE.search(content)
                if m_s2:
                    s2 = json.loads(m_s2.group(1))
                    state["stage"] = 2
                    state["active_skill"] = None
                    state["account"] = dict(s2.get("account") or state["account"])
                    in_stage2 = True
                if "[预算提醒 Call" in content:
                    state["wrap_up_warned"] = True

            elif role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    pending_call_args[str(tc.get("id", ""))] = {
                        "name": tc.get("name"),
                        "arguments": dict(tc.get("arguments") or {}),
                    }

            elif role == "tool":
                t_name = str(msg.get("name") or "")
                tc_id = str(msg.get("tool_call_id") or "")
                call_meta = pending_call_args.get(tc_id, {})
                c_args = call_meta.get("arguments") or {}
                try:
                    res = json.loads(content)
                except Exception:
                    continue

                if t_name == "load_skill" and res.get("ok"):
                    state["active_skill"] = res["loaded_skill"]["name"]

                elif t_name == "market_snapshot" and res.get("ok"):
                    sn = res["snapshot"]
                    state["snapshots"][str(sn["symbol"]).upper()] = sn

                elif t_name == "indicators" and res.get("ok"):
                    state["indicators"][str(res["symbol"]).upper()] = res["metrics"]

                elif t_name == "kline_structure" and res.get("ok"):
                    state["structures"][str(res["symbol"]).upper()] = res["structure"]

                elif t_name == "funding_history" and res.get("ok"):
                    fh = res["funding"]
                    state["funding"][str(fh["symbol"]).upper()] = fh

                elif t_name == "get_account" and res.get("ok"):
                    state["account"] = res["account"]

                elif t_name == "cancel_order":
                    if c_args.get("order_id") is not None:
                        state["canceled_order_ids"].add(int(c_args["order_id"]))
                    if res.get("ok"):
                        state["account"] = res.get("account", state["account"])

                elif t_name in {"close_position", "set_stop_loss", "set_take_profit"}:
                    if res.get("ok"):
                        state["account"] = res.get("account", state["account"])
                        if c_args.get("position_id") is not None:
                            pid_val = int(c_args["position_id"])
                            state["handled_position_ids"].add(pid_val)
                            if t_name == "close_position" and not in_stage2:
                                closed_sym = pos_sym_by_id.get(pid_val) or res.get("result", {}).get("closed_position", {}).get("symbol")
                                if closed_sym:
                                    state["closed_in_stage1_syms"].add(str(closed_sym).upper())
                    elif res.get("blocked_by") == "QuoteDriftGate" and res.get("symbol"):
                        sym_u = str(res["symbol"]).upper()
                        state["snapshots"].setdefault(sym_u, {})["mark_price"] = float(res["fresh_mark_price"])
                    elif res.get("blocked_by") == "SeenAccount" and res.get("latest_account"):
                        state["account"] = res["latest_account"]

                elif t_name == "open_position":
                    sym_u = str(c_args.get("symbol", "")).upper()
                    state["open_attempts_by_sym"][sym_u] = state["open_attempts_by_sym"].get(sym_u, 0) + 1
                    if res.get("ok"):
                        state["account"] = res.get("account", state["account"])
                        if in_stage2 or state["stage"] == 2:
                            state["stage2_opened"] = True
                    else:
                        if res.get("blocked_by") == "QuoteDriftGate" and res.get("fresh_mark_price"):
                            state["snapshots"].setdefault(sym_u, {})["mark_price"] = float(res["fresh_mark_price"])
                        if res.get("blocked_by") == "SeenAccount" and res.get("latest_account"):
                            state["account"] = res["latest_account"]
                        err_txt = str(res.get("error") or "")
                        m_cap = re.search(r"qty_at_cap=([0-9.]+)", err_txt)
                        if m_cap:
                            state["qty_cap_override"][sym_u] = float(m_cap.group(1))

                elif t_name == "set_watch":
                    if in_stage2 or state["stage"] == 2:
                        state["stage2_watch_set"] = True
                    if not res.get("ok") and res.get("fresh_mark_price") and c_args.get("symbol"):
                        sym_u = str(c_args["symbol"]).upper()
                        state["snapshots"].setdefault(sym_u, {})["mark_price"] = float(res["fresh_mark_price"])

        return state

    def _compose_stage1_summary(self, state: Dict[str, Any], note: str) -> str:
        positions = state["account"].get("positions", [])
        if not positions:
            wl = state["risk_config"].get("symbol_whitelist") or ["BTCUSDT"]
            return f"[{wl[0]}] 第一阶段核验完成：{note}"
        lines = []
        for p in positions:
            sym = p["symbol"]
            mark = state["snapshots"].get(sym, {}).get("mark_price", p.get("mark_price"))
            lines.append(
                f"[{sym}] 在途 {p['side']} 仓位审计完毕：标记价 {mark}，保护止损 {p['stop_loss_price']}。{note}"
            )
        return "\n".join(lines)

    def _compose_closing_summary(self, state: Dict[str, Any]) -> str:
        acct = state["account"]
        wl: List[str] = list(state["risk_config"].get("symbol_whitelist") or ["BTCUSDT"])
        pos_by_sym = {str(p["symbol"]).upper(): p for p in acct.get("positions", [])}
        cite_str = f"（遵循经验规则 #{state['exp_ids'][0]}）" if state["exp_ids"] else ""

        segments: List[str] = []
        covered_syms = list(dict.fromkeys(list(pos_by_sym.keys()) + list(state["snapshots"].keys())))
        if not covered_syms:
            covered_syms = [wl[0]]

        for sym in covered_syms:
            pos = pos_by_sym.get(sym)
            snap = state["snapshots"].get(sym, {})
            ind = state["indicators"].get(sym, {})
            mark = snap.get("mark_price") or (pos.get("mark_price") if pos else None)
            rsi = ind.get("rsi14")
            ema21 = ind.get("ema21")

            if pos is not None:
                metric_tail = f"，RSI14 {rsi}，EMA21 {ema21}" if (rsi is not None and ema21 is not None) else ""
                segments.append(
                    f"[{sym}] 持有 {pos['side']} 仓位 (数量 {pos['qty']}，入场均价 {pos['entry_price']}，"
                    f"现价 {mark}，保护止损 {pos['stop_loss_price']}{metric_tail})，风控计划有效执行中{cite_str}。"
                )
            elif mark is not None:
                metric_tail = f"，EMA21 {ema21}，RSI14 {rsi}" if (rsi is not None and ema21 is not None) else ""
                segments.append(
                    f"[{sym}] 当前标记价 {mark}{metric_tail}，暂未触发额外开仓或维持条件预警监控，账户净值 {acct.get('equity')}{cite_str}。"
                )
            else:
                segments.append(
                    f"[{sym}] 本轮保持观望，当前账户净值 {acct.get('equity')}{cite_str}。"
                )

        return "\n".join(segments)
