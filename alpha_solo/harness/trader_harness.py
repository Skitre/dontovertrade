"""`TraderWakeupHarness` & `DecisionFactVerifier`: Complete Skill-Harness runtime for AlphaTrader-Solo.

Orchestrates each autonomous wakeup round with:
- `harness_enabled=True`: enforces `load_skill` + dynamic active-skill tool whitelist + 4 Hard Runtime Guardrails
- `harness_enabled=False`: raw 20-tool ReAct baseline for Batch 3 ablation experiments
- 4 Hard Runtime Guardrails:
  1. `EvidenceBeforeOpenGate`: requires (`klines` | `indicators` | `kline_structure`) AND `market_snapshot` on symbol before `open_position` / `reverse_position`.
  2. `TwoStageWakeLock`: when waking with open positions, fired watches, or `owner_note` (atomically consumed once!), Stage 1 blocks new openings on flat symbols until Stage 1 concludes, then injects Stage 2 full-book unlock prompt.
  3. `QuoteDriftGate`: before `open_position`, `reverse_position`, or `set_stop_loss`, verifies live `ledger.mark_prices[symbol]` vs `observed_mark_prices[symbol]` within `max_quote_drift_bps` (default 80 bps); blocks once, updates `observed_mark_prices[symbol]`, and returns fresh quote.
  4. `CallLimiter` (max 12 model calls, wrap-up notice on call 11) + `DecisionFactVerifier` (`[SYMBOL]` format check, `#exp_id` citation tracking, and ungrounded fabricated number detection).
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set

from alpha_solo.harness.experience_ledger import ExperienceLedger
from alpha_solo.harness.skills import TRADER_SKILLS_REGISTRY, SkillSpec, list_skill_summaries
from alpha_solo.harness.tools import (
    ALL_TRADER_TOOLS,
    READ_DATA_TOOLS,
    SERIAL_TRADE_TOOLS,
    TraderToolExecutor,
)
from alpha_solo.harness.trade_guard import TradeGuard, TraderRiskConfig
from alpha_solo.market.feed import BinanceMarketFeed
from alpha_solo.sim.ledger import SimTradingLedger

EVIDENCE_STRUCTURE_TOOLS: frozenset[str] = frozenset({"klines", "indicators", "kline_structure"})
DRIFT_GATED_TOOLS: frozenset[str] = frozenset({"open_position", "reverse_position", "set_stop_loss"})
OPEN_OR_REVERSE_TOOLS: frozenset[str] = frozenset({"open_position", "reverse_position"})


def _extract_floats_from_obj(obj: Any, out: List[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        if math.isfinite(val):
            out.append(val)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"open_time", "close_time", "timestamp_ms", "ts_ms", "created_at_ms", "opened_at_ms", "closed_at_ms", "at_ms"}:
                continue
            _extract_floats_from_obj(v, out)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _extract_floats_from_obj(item, out)


class DecisionFactVerifier:
    """Post-decision verifier checking `[SYMBOL]` segment structure, `#exp_id` citations, and numeric grounding."""

    SYMBOL_TAG_RE = re.compile(r"\[([A-Z0-9]{2,12}USDT)\]")
    EXP_CITATION_RE = re.compile(r"#(\d+)\b")
    # Strip benign tokens before scanning numbers for hallucination
    STRIP_PATTERNS = (
        re.compile(r"\[[A-Z0-9_]+\]"),
        re.compile(r"#\d+\b"),
        re.compile(r"\b\d+(?:m|h|d|w|x|R|bps)\b", re.IGNORECASE),
        re.compile(r"[+-]?\d+(?:\.\d+)?R\b", re.IGNORECASE),
        re.compile(r"\bEMA\d+\b", re.IGNORECASE),
        re.compile(r"\bRSI\d+\b", re.IGNORECASE),
        re.compile(r"\bATR\d+\b", re.IGNORECASE),
        re.compile(r"\bADX\d+\b", re.IGNORECASE),
        re.compile(r"\bCall\s*\d+/\d+\b", re.IGNORECASE),
    )
    NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])")

    @classmethod
    def verify(
        cls,
        final_text: str,
        grounded_payloads: List[Any],
        symbol_whitelist: List[str],
        experience_ledger: Optional[ExperienceLedger] = None,
    ) -> Dict[str, Any]:
        text = final_text or ""
        symbol_segments = list(dict.fromkeys(cls.SYMBOL_TAG_RE.findall(text)))
        whitelist_set = {s.upper() for s in symbol_whitelist}
        valid_symbol_segments = [s for s in symbol_segments if s in whitelist_set]
        format_valid = len(valid_symbol_segments) > 0

        cited_raw = [int(m) for m in cls.EXP_CITATION_RE.findall(text)]
        cited_ids = list(dict.fromkeys(cited_raw))
        recorded_citations: List[int] = []
        unknown_citations: List[int] = []
        if experience_ledger is not None and cited_ids:
            recorded_citations = experience_ledger.record_citations(cited_ids)
            unknown_citations = [cid for cid in cited_ids if cid not in recorded_citations]

        grounded_nums: List[float] = [
            0.0,
            1.0,
            2.0,
            3.0,
            5.0,
            10.0,
            12.0,
            15.0,
            20.0,
            24.0,
            25.0,
            50.0,
            80.0,
            100.0,
        ]
        for payload in grounded_payloads:
            _extract_floats_from_obj(payload, grounded_nums)

        scrubbed = text
        for pat in cls.STRIP_PATTERNS:
            scrubbed = pat.sub(" ", scrubbed)

        ungrounded_numbers: List[float] = []
        for token in cls.NUMBER_RE.findall(scrubbed):
            try:
                val = float(token)
            except ValueError:
                continue
            abs_val = abs(val)
            # Ignore small prose enumerations/integers (< 10 without decimals)
            if abs_val < 10.0 and "." not in token:
                continue
            matched = any(
                abs(val - g) <= max(0.05, abs(g) * 0.005)
                or abs(abs_val - abs(g)) <= max(0.05, abs(g) * 0.005)
                for g in grounded_nums
            )
            if not matched:
                ungrounded_numbers.append(val)

        return {
            "format_valid": format_valid,
            "symbol_segments": valid_symbol_segments,
            "cited_exp_ids": cited_ids,
            "recorded_exp_citations": recorded_citations,
            "unknown_exp_citations": unknown_citations,
            "grounding_ok": len(ungrounded_numbers) == 0,
            "ungrounded_numbers": ungrounded_numbers,
        }


class TraderWakeupHarness:
    """Autonomous single-user AI Trader Harness with skill gating, two-stage wake lock, and hard runtime guardrails."""

    def __init__(
        self,
        feed: BinanceMarketFeed,
        ledger: SimTradingLedger,
        risk_config: Optional[TraderRiskConfig] = None,
        experience_ledger: Optional[ExperienceLedger] = None,
        harness_enabled: bool = True,
        max_model_calls: int = 12,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.feed = feed
        self.ledger = ledger
        self.risk_config = risk_config or TraderRiskConfig()
        self.guard = TradeGuard(self.risk_config)
        self.executor = TraderToolExecutor(feed=feed, ledger=ledger, guard=self.guard)
        self.experience_ledger = experience_ledger if experience_ledger is not None else ExperienceLedger()
        self.harness_enabled = bool(harness_enabled)
        self.max_model_calls = max(2, int(max_model_calls))
        self.event_callback = event_callback

        self._note_lock = threading.Lock()
        self._pending_owner_note: Optional[str] = None
        self.round_no = 0

    def set_owner_note(self, note: str) -> None:
        """Queue an owner instruction note to be atomically consumed once on the next wakeup."""
        cleaned = str(note or "").strip()
        with self._note_lock:
            self._pending_owner_note = cleaned if cleaned else None

    def consume_owner_note(self, explicit_note: Optional[str] = None) -> Optional[str]:
        """Atomically pop pending owner note so it is never re-executed on subsequent rounds."""
        with self._note_lock:
            queued = self._pending_owner_note
            self._pending_owner_note = None
        exp_clean = str(explicit_note or "").strip()
        if exp_clean and queued:
            return f"{queued}\n{exp_clean}"
        return exp_clean or queued or None

    def _emit(
        self,
        local_cb: Optional[Callable[[Dict[str, Any]], None]],
        event_type: str,
        payload: Dict[str, Any],
    ) -> None:
        ev = {"event": event_type, "ts_ms": int(time.time() * 1000), **payload}
        cb = local_cb or self.event_callback
        if cb is not None:
            try:
                cb(ev)
            except Exception:
                pass

    def _build_system_prompt(self, exp_memory: str) -> str:
        cfg = self.risk_config
        lines = [
            "你是 AlphaTrader-Solo 自主合约交易智能体，负责管理单一统一 USDT 保证金账户。",
            f"允许交易白名单标的（最多3个）: {cfg.symbol_whitelist}；杠杆范围: [{cfg.leverage_min}x, {cfg.leverage_max}x]；"
            f"单标的保证金上限: {cfg.margin_pct_max}%；报价漂移门禁: {cfg.max_quote_drift_bps} bps。",
            "核心纪律：",
            "1. 所有分析与数值必须严格源自本轮工具返回的客观数据，严禁编造任何未观测价格或指标。",
            "2. 开仓（open_position）或反手（reverse_position）前必须已完成该标的 market_snapshot 及 (klines/indicators/kline_structure) 取证，并附带保护止损与非空失效条件。",
            "3. 止损只许收紧不许放宽；Preset 仅允许 MOVE_STOP / CLOSE / CANCEL_ORDER 减风险动作。",
            "4. 结案输出必须按 `[SYMBOL] 结论与关键客观依据` 分段收尾（若引用经验账本规则请标注 `#编号`）。",
        ]
        if self.harness_enabled:
            lines.append("5. 当前处于 Skill-Harness 受控模式：执行任何业务查询或交易前必须先调用 `load_skill` 激活对应战术技能。")
            if (
                cfg.min_stop_atr_mult > 0
                or cfg.reentry_cooldown_sec > 0
                or cfg.min_market_entry_adx > 0
            ):
                lines.append(
                    f"6. 防高频磨损硬纪律：横盘震荡期（ADX<{cfg.min_market_entry_adx:.0f}）严禁市价追单，"
                    f"应优先空仓观望、挂被动限价单或调用 `set_watch` 部署突破预警；"
                    f"建仓止损距离须 >= {cfg.min_stop_atr_mult:.1f}×ATR14；"
                    f"新仓未满 {cfg.min_hold_before_manual_close_sec}s 或同币平仓冷却 {cfg.reentry_cooldown_sec}s 内严禁频繁倒手刷单。"
                )
            lines.append("可用 20 项交易技能目录：")
            for s in list_skill_summaries():
                lines.append(f"  - {s['name']} ({s['family']}): {s['title']}")
        if exp_memory:
            lines.append("")
            lines.append(exp_memory)
        return "\n".join(lines)

    def _resolve_target_symbol(self, tool_name: str, args: Dict[str, Any]) -> str:
        if args.get("symbol"):
            return str(args["symbol"]).strip().upper()
        pid = args.get("position_id")
        if pid is not None:
            try:
                pos = self.ledger.positions.get(int(pid))
                if pos:
                    return str(pos["symbol"]).strip().upper()
            except (TypeError, ValueError):
                pass
        return ""

    def run_wakeup(
        self,
        agent: Any,
        wake_kind: str = "SCHEDULED",
        end_time: Optional[int] = None,
        owner_note: Optional[str] = None,
        symbol_scope: str = "BOOK",
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run one complete autonomous Trader wakeup round and persist its decision record."""
        self.round_no += 1
        rno = self.round_no

        account_start = self.executor.begin_round(end_time=end_time)
        wake_ts = int(end_time or self.ledger.now_ms or int(time.time() * 1000))
        unreported_events = self.ledger.pop_unreported_events()
        consumed_note = self.consume_owner_note(owner_note)

        held_symbols: Set[str] = {
            str(p["symbol"]).upper() for p in account_start.get("positions", [])
        }
        fired_watches = [e for e in unreported_events if e.get("kind") == "WATCH_FIRED"]

        two_stage_active = bool(
            self.harness_enabled and (held_symbols or fired_watches or consumed_note)
        )
        stage = 1 if two_stage_active else 2

        exp_memory = self.experience_ledger.render_memory()
        system_prompt = self._build_system_prompt(exp_memory)

        wake_context = {
            "round_no": rno,
            "wake_kind": wake_kind,
            "wake_time_ms": wake_ts,
            "harness_enabled": self.harness_enabled,
            "stage": stage,
            "two_stage_locked": stage == 1,
            "held_symbols": sorted(held_symbols),
            "symbol_whitelist": list(self.risk_config.symbol_whitelist),
            "risk_config": self.risk_config.to_dict(),
            "account": account_start,
            "unreported_events": unreported_events,
            "owner_note": consumed_note,
        }

        stage_banner = (
            "【Stage 1：持仓承诺与触发事件优先审计】当前存在在途持仓、触发预警或主理人指令。"
            "本阶段已锁定空仓标的新开仓权限（TwoStageWakeLock），请优先核验并处置现有承诺，完成后输出第一阶段小结以解锁第二阶段全盘扫描。"
            if stage == 1
            else "【全盘扫描与执行阶段】请按需加载战术技能、并发读取客观数据后做出合规决策，结束时按 [SYMBOL] 分段输出结论。"
        )
        initial_user_msg = f"{stage_banner}\n<WAKE_CONTEXT>\n{json.dumps(wake_context, ensure_ascii=False)}\n</WAKE_CONTEXT>"

        messages: List[Dict[str, Any]] = [{"role": "user", "content": initial_user_msg}]
        active_skill: Optional[SkillSpec] = None
        loaded_skills: List[str] = []
        executed_actions: List[Dict[str, Any]] = []
        trace: List[Dict[str, Any]] = []
        grounded_payloads: List[Any] = [account_start, self.risk_config.to_dict(), unreported_events]
        gate_blocks: Dict[str, int] = {
            "skill_whitelist": 0,
            "evidence_before_open": 0,
            "two_stage_wake_lock": 0,
            "quote_drift": 0,
            "seen_account": 0,
            "trade_guard": 0,
        }
        wrap_up_notice_injected = False
        stage2_unlocked = False
        final_text = ""
        model_calls_used = 0

        self._emit(
            event_callback,
            "WAKE_START",
            {
                "round_no": rno,
                "wake_kind": wake_kind,
                "stage": stage,
                "held_symbols": sorted(held_symbols),
                "consumed_owner_note": consumed_note,
                "unreported_events_count": len(unreported_events),
            },
        )

        step_fn = agent.step if hasattr(agent, "step") else agent

        for call_no in range(1, self.max_model_calls + 1):
            model_calls_used = call_no

            # Guardrail 4a: CallLimiter wrap-up warning on penultimate call (call 11 of 12)
            if call_no == self.max_model_calls - 1:
                wrap_up_notice_injected = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[预算提醒 Call {call_no}/{self.max_model_calls}] 本轮唤醒仅剩最后 2 次模型调用预算，"
                            f"请立即停止扩展扫描，完成必要风控收尾并在下一轮直接按 [SYMBOL] 格式输出总结结论。"
                        ),
                    }
                )

            if not self.harness_enabled:
                available_tools = list(ALL_TRADER_TOOLS)
            elif active_skill is None:
                available_tools = ["load_skill"]
            else:
                available_tools = ["load_skill"] + active_skill.allowed_tools()

            resp = step_fn(system_prompt, messages, available_tools)
            step_text = str(resp.get("text") or "")
            raw_tool_calls = list(resp.get("tool_calls") or [])

            normalized_calls: List[Dict[str, Any]] = []
            for idx, tc in enumerate(raw_tool_calls, start=1):
                normalized_calls.append(
                    {
                        "id": str(tc.get("id") or f"call_{rno}_{call_no}_{idx}"),
                        "name": str(tc.get("name") or ""),
                        "arguments": dict(tc.get("arguments") or {}),
                    }
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": step_text,
                    "tool_calls": normalized_calls,
                }
            )
            trace.append(
                {
                    "call_no": call_no,
                    "stage": stage,
                    "active_skill": active_skill.name if active_skill else None,
                    "available_tools": list(available_tools),
                    "assistant_text": step_text,
                    "tool_calls": normalized_calls,
                }
            )
            self._emit(
                event_callback,
                "MODEL_STEP",
                {
                    "round_no": rno,
                    "call_no": call_no,
                    "stage": stage,
                    "text": step_text,
                    "tool_calls": [c["name"] for c in normalized_calls],
                },
            )

            # Check turn completion or Stage 1 -> Stage 2 unlock
            if not normalized_calls:
                if stage == 1 and call_no < self.max_model_calls:
                    stage = 2
                    stage2_unlocked = True
                    active_skill = None
                    fresh_acct = self.ledger.account_snapshot()
                    self.executor.seen_ledger_version = int(fresh_acct["version"])
                    grounded_payloads.append(fresh_acct)
                    held_symbols = {
                        str(p["symbol"]).upper() for p in fresh_acct.get("positions", [])
                    }
                    s2_ctx = {
                        "stage": 2,
                        "two_stage_locked": False,
                        "held_symbols": sorted(held_symbols),
                        "account": fresh_acct,
                    }
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "【Stage 2：全盘机会扫描已解锁】第一阶段持仓承诺与触发事件处置完毕。"
                                "现已解锁全白名单标的扫描与合规建仓权限；请评估空仓标的机会或直接以 [SYMBOL] 格式输出最终总结。\n"
                                f"<STAGE_2_CONTEXT>\n{json.dumps(s2_ctx, ensure_ascii=False)}\n</STAGE_2_CONTEXT>"
                            ),
                        }
                    )
                    self._emit(event_callback, "STAGE_UNLOCKED", {"round_no": rno, "stage": 2})
                    continue

                final_text = step_text
                break

            # Process tool calls with Harness pre-gates & concurrent read batching
            batch_outcomes = self._dispatch_tool_calls(
                round_no=rno,
                stage=stage,
                held_symbols=held_symbols,
                active_skill_ref=[active_skill],
                loaded_skills=loaded_skills,
                tool_calls=normalized_calls,
                gate_blocks=gate_blocks,
                event_callback=event_callback,
            )
            active_skill = batch_outcomes["active_skill"]

            for item in batch_outcomes["results"]:
                tc_id = item["id"]
                tc_name = item["name"]
                res = item["result"]
                grounded_payloads.append(res)

                if res.get("blocked_by") == "SeenAccount":
                    gate_blocks["seen_account"] += 1
                elif res.get("error_code") == "TRADE_GUARD_REJECTED":
                    gate_blocks["trade_guard"] += 1

                if tc_name in SERIAL_TRADE_TOOLS and tc_name != "get_account" and res.get("ok"):
                    executed_actions.append(
                        {
                            "call_no": call_no,
                            "stage": stage,
                            "tool": tc_name,
                            "arguments": item["arguments"],
                            "result": res,
                        }
                    )
                    # Refresh held_symbols if position state changed within Stage 2
                    if isinstance(res.get("account"), dict) and stage == 2:
                        held_symbols = {
                            str(p["symbol"]).upper() for p in res["account"].get("positions", [])
                        }

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tc_name,
                        "content": json.dumps(res, ensure_ascii=False),
                    }
                )

            trace[-1]["tool_results"] = batch_outcomes["results"]

            if call_no == self.max_model_calls:
                # Hard CallLimiter ceiling reached while model was still calling tools
                final_text = step_text or self._synthesize_fallback_summary()

        account_after = self.ledger.account_snapshot()
        grounded_payloads.append(account_after)

        if not final_text.strip():
            final_text = self._synthesize_fallback_summary()

        verification = DecisionFactVerifier.verify(
            final_text=final_text,
            grounded_payloads=grounded_payloads,
            symbol_whitelist=self.risk_config.symbol_whitelist,
            experience_ledger=self.experience_ledger,
        )

        decision_record = {
            "round_no": rno,
            "wake_time_ms": wake_ts,
            "wake_kind": wake_kind,
            "symbol_scope": symbol_scope,
            "loaded_skills": loaded_skills,
            "actions": executed_actions,
            "reasoning": final_text,
            "trace": trace,
            "equity_after": float(account_after["equity"]),
        }
        decision_id = self.ledger.persist_decision(decision_record)

        self._emit(
            event_callback,
            "WAKE_COMPLETE",
            {
                "round_no": rno,
                "decision_id": decision_id,
                "loaded_skills": loaded_skills,
                "actions_count": len(executed_actions),
                "gate_blocks": gate_blocks,
                "verification": verification,
                "final_text": final_text,
                "equity_after": account_after["equity"],
            },
        )

        return {
            "decision_id": decision_id,
            "round_no": rno,
            "wake_kind": wake_kind,
            "harness_enabled": self.harness_enabled,
            "two_stage_triggered": two_stage_active,
            "stage2_unlocked": stage2_unlocked,
            "consumed_owner_note": consumed_note,
            "unreported_events": unreported_events,
            "model_calls_used": model_calls_used,
            "memo_hits": self.executor.memo_hits,
            "wrap_up_notice_injected": wrap_up_notice_injected,
            "loaded_skills": loaded_skills,
            "actions": executed_actions,
            "gate_blocks": gate_blocks,
            "verification": verification,
            "final_text": final_text,
            "account_start": account_start,
            "account_after": account_after,
            "trace": trace,
        }

    def _dispatch_tool_calls(
        self,
        round_no: int,
        stage: int,
        held_symbols: Set[str],
        active_skill_ref: List[Optional[SkillSpec]],
        loaded_skills: List[str],
        tool_calls: List[Dict[str, Any]],
        gate_blocks: Dict[str, int],
        event_callback: Optional[Callable[[Dict[str, Any]], None]],
    ) -> Dict[str, Any]:
        active_skill = active_skill_ref[0]

        # Fast-path: pure read batch when all calls are allowed read tools -> run via ThreadPoolExecutor!
        if len(tool_calls) > 1 and all(tc["name"] in READ_DATA_TOOLS for tc in tool_calls):
            allowed_set = (
                set(ALL_TRADER_TOOLS)
                if not self.harness_enabled
                else (set(active_skill.allowed_tools()) if active_skill else set())
            )
            if all(tc["name"] in allowed_set for tc in tool_calls):
                batch_res = self.executor.execute_batch(tool_calls)
                enriched = []
                for tc, b_item in zip(tool_calls, batch_res):
                    enriched.append(
                        {
                            "id": b_item["id"],
                            "name": b_item["name"],
                            "arguments": tc["arguments"],
                            "result": b_item["result"],
                            "concurrent": b_item["concurrent"],
                        }
                    )
                self._emit(
                    event_callback,
                    "TOOL_RESULT",
                    {
                        "round_no": round_no,
                        "batch_tools": [tc["name"] for tc in tool_calls],
                        "concurrent": True,
                    },
                )
                return {"active_skill": active_skill, "results": enriched}

        # General sequential / gated path
        results: List[Dict[str, Any]] = []
        for tc in tool_calls:
            tc_id = tc["id"]
            t_name = tc["name"]
            t_args = tc["arguments"]

            # Meta-tool: `load_skill`
            if t_name == "load_skill":
                sk_name = str(t_args.get("skill_name", "")).strip()
                if sk_name not in TRADER_SKILLS_REGISTRY:
                    res = {
                        "ok": False,
                        "error_code": "UNKNOWN_SKILL",
                        "error": f"未知技能 {sk_name!r}，可选技能为: {sorted(TRADER_SKILLS_REGISTRY.keys())}",
                    }
                else:
                    active_skill = TRADER_SKILLS_REGISTRY[sk_name]
                    if sk_name not in loaded_skills:
                        loaded_skills.append(sk_name)
                    res = {
                        "ok": True,
                        "loaded_skill": active_skill.to_dict(),
                        "unlocked_tools": active_skill.allowed_tools(),
                    }
                    self._emit(
                        event_callback,
                        "SKILL_LOADED",
                        {
                            "round_no": round_no,
                            "skill_name": sk_name,
                            "family": active_skill.family,
                            "unlocked_tools": active_skill.allowed_tools(),
                        },
                    )
                results.append({"id": tc_id, "name": t_name, "arguments": t_args, "result": res, "concurrent": False})
                continue

            # Dynamic Skill Whitelist check when harness_enabled=True
            if self.harness_enabled:
                allowed_now = set(active_skill.allowed_tools()) if active_skill else set()
                if t_name not in allowed_now:
                    gate_blocks["skill_whitelist"] += 1
                    cur_sk = active_skill.name if active_skill else "未加载任何技能"
                    err_msg = (
                        f"技能白名单拦截（SkillWhitelistGate）：当前激活技能为 [{cur_sk}]，"
                        f"不允许调用 `{t_name}`。请先调用 `load_skill` 切换到包含该工具权限的战术技能。"
                    )
                    res = {
                        "ok": False,
                        "blocked_by": "SkillWhitelistGate",
                        "active_skill": active_skill.name if active_skill else None,
                        "error": err_msg,
                    }
                    self._emit(
                        event_callback,
                        "GATE_BLOCKED",
                        {"round_no": round_no, "gate": "SkillWhitelistGate", "tool": t_name, "error": err_msg},
                    )
                    results.append({"id": tc_id, "name": t_name, "arguments": t_args, "result": res, "concurrent": False})
                    continue

            # Hard Runtime Guardrails when harness_enabled=True
            if self.harness_enabled:
                gate_rejection = self._check_hard_guardrails(
                    round_no=round_no,
                    stage=stage,
                    held_symbols=held_symbols,
                    tool_name=t_name,
                    args=t_args,
                    gate_blocks=gate_blocks,
                    event_callback=event_callback,
                )
                if gate_rejection is not None:
                    results.append(
                        {"id": tc_id, "name": t_name, "arguments": t_args, "result": gate_rejection, "concurrent": False}
                    )
                    continue

            exec_res = self.executor.execute_one(t_name, t_args)
            self._emit(
                event_callback,
                "TOOL_RESULT",
                {"round_no": round_no, "tool": t_name, "ok": bool(exec_res.get("ok")), "concurrent": False},
            )
            results.append({"id": tc_id, "name": t_name, "arguments": t_args, "result": exec_res, "concurrent": False})

        return {"active_skill": active_skill, "results": results}

    def _check_hard_guardrails(
        self,
        round_no: int,
        stage: int,
        held_symbols: Set[str],
        tool_name: str,
        args: Dict[str, Any],
        gate_blocks: Dict[str, int],
        event_callback: Optional[Callable[[Dict[str, Any]], None]],
    ) -> Optional[Dict[str, Any]]:
        target_sym = self._resolve_target_symbol(tool_name, args)

        # Guardrail 2: TwoStageWakeLock (Stage 1 blocks open/reverse on flat symbols!)
        if stage == 1 and tool_name in OPEN_OR_REVERSE_TOOLS:
            if not target_sym or target_sym not in held_symbols:
                gate_blocks["two_stage_wake_lock"] += 1
                msg = (
                    f"两阶段唤醒锁拦截（TwoStageWakeLock）：当前处于 Stage 1 持仓承诺与事件优先审计阶段，"
                    f"禁止在空仓标的 {target_sym or '<未知>'} 上执行 `{tool_name}`。"
                    f"请先完成在途持仓 {sorted(held_symbols)} 或触发预警的核验处置并输出第一阶段小结，随后将自动解锁 Stage 2。"
                )
                self._emit(
                    event_callback,
                    "GATE_BLOCKED",
                    {"round_no": round_no, "gate": "TwoStageWakeLock", "tool": tool_name, "error": msg},
                )
                return {
                    "ok": False,
                    "blocked_by": "TwoStageWakeLock",
                    "symbol": target_sym,
                    "held_symbols": sorted(held_symbols),
                    "error": msg,
                }

        # Guardrail 1: EvidenceBeforeOpenGate
        if tool_name in OPEN_OR_REVERSE_TOOLS and target_sym:
            reads = self.executor.observed_reads_by_symbol.get(target_sym, set())
            has_snap = "market_snapshot" in reads
            has_struct_or_ind = bool(reads & EVIDENCE_STRUCTURE_TOOLS)
            if not (has_snap and has_struct_or_ind):
                gate_blocks["evidence_before_open"] += 1
                missing = []
                if not has_snap:
                    missing.append("market_snapshot")
                if not has_struct_or_ind:
                    missing.append("klines|indicators|kline_structure")
                msg = (
                    f"开仓前求证门禁拦截（EvidenceBeforeOpenGate）：标的 {target_sym} 本轮尚未完成必要客观数据读取，"
                    f"缺失项: {missing}。必须先查询 `{target_sym}` 的 `market_snapshot` 以及 "
                    f"(`klines` / `indicators` / `kline_structure` 至少一项)，严禁无证据盲开或反手。"
                )
                self._emit(
                    event_callback,
                    "GATE_BLOCKED",
                    {"round_no": round_no, "gate": "EvidenceBeforeOpenGate", "tool": tool_name, "error": msg},
                )
                return {
                    "ok": False,
                    "blocked_by": "EvidenceBeforeOpenGate",
                    "symbol": target_sym,
                    "observed_reads": sorted(reads),
                    "missing_reads": missing,
                    "error": msg,
                }

        # Guardrail 3: QuoteDriftGate
        if tool_name in DRIFT_GATED_TOOLS and target_sym:
            live_mark = self.ledger.mark_prices.get(target_sym)
            obs_mark = self.executor.observed_mark_prices.get(target_sym)
            if live_mark is not None and obs_mark is not None and obs_mark > 0:
                drift_bps = abs(float(live_mark) - float(obs_mark)) / float(obs_mark) * 10000.0
                max_bps = float(self.risk_config.max_quote_drift_bps)
                if drift_bps > max_bps:
                    gate_blocks["quote_drift"] += 1
                    self.executor.observed_mark_prices[target_sym] = float(live_mark)
                    self.executor.invalidate_quote_cache(target_sym)
                    msg = (
                        f"报价漂移门禁拦截（QuoteDriftGate）：{target_sym} 实时标记价 {live_mark} 较已观测价格 "
                        f"{obs_mark} 偏移 {drift_bps:.2f} bps（超过上限 {max_bps:.1f} bps）。"
                        f"已同步更新观测基准价为 {live_mark}，请基于最新报价重算入场/止损价后重提。"
                    )
                    self._emit(
                        event_callback,
                        "GATE_BLOCKED",
                        {"round_no": round_no, "gate": "QuoteDriftGate", "tool": tool_name, "error": msg},
                    )
                    return {
                        "ok": False,
                        "blocked_by": "QuoteDriftGate",
                        "symbol": target_sym,
                        "observed_mark_price": obs_mark,
                        "fresh_mark_price": float(live_mark),
                        "drift_bps": round(drift_bps, 2),
                        "max_quote_drift_bps": max_bps,
                        "error": msg,
                    }

        return None

    def _synthesize_fallback_summary(self) -> str:
        acct = self.ledger.account_snapshot()
        syms = list(self.risk_config.symbol_whitelist)
        primary = syms[0] if syms else "BTCUSDT"
        return f"[{primary}] 本轮唤醒已完成风控核验，当前账户净值 {acct['equity']}。"
