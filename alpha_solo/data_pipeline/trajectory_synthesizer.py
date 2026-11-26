"""`MultiStyleTrajectorySynthesizer`: 2-Layer Task Expansion & 4-Style Policy Rollout Engine.

Strictly isolated from `TraderBench-500` (`BENCHMARK_SEED = 20261125`, `BASE_BENCH_TS_MS = 1_764_072_000_000`)
by using `SYNTH_SEED = 20260401` and `BASE_SYNTH_TS_MS = 1_743_465_600_000` (2025-04-01T00:00:00Z).

Architecture:
1. **Two-Layer Seed Task Expansion**:
   - **Layer 1 (Market Regime & Risk State Variants)**: expands across the 5 tactical scenario families
     varying volatility/trend patterns, unrealized R states, account drawdown levels, tight vs loose
     `margin_pct_max` caps, and resting limit orders.
   - **Layer 2 (Wake Trigger & `owner_note` Directive Variants)**: varies `wake_kind` (`SCHEDULED`,
     `VOLATILITY_ALERT`, `WATCH_TRIGGERED`, `OWNER_NOTE`) and natural-language `owner_note` phrasings
     (direct audit, macro pause, emotional risk warning, multi-subtask Stage-1 -> Stage-2 directive).
2. **Four Distinct Policy Rollout Styles (`POLICY_STYLES`)**:
   - `disciplined_skill`: Full Skill-Harness SOP (`BuiltinSkillTraderAgent`) -> produces clean `KEEP` gold.
   - `shortcut_missing_probe`: Skips `funding_history` / `kline_structure` or omits protective `set_watch`
     -> produces `REWRITE` repair targets on clean setups and `DISCARD` traps on crowded funding!
   - `over_conservative_hold`: Probes cleanly but hesitates into `set_watch` on valid breakouts or delays
     invalidation cuts -> produces `HUMAN_REVIEW` / `REWRITE` / negative contrast samples.
   - `reckless_guardrail_breach`: Attempts blind opens before `market_snapshot`, violates Stage-1 lock /
     `owner_note` pause, oversizes margin, or hallucinates ungrounded prices -> produces `hard_guardrails`
     failures for SFT counterfactual avoidance rules and RL GRPO group contrast!
3. **Standard JSONL Exports**:
   - `data/sft_hindsight_samples.jsonl`
   - `data/rl_rollout_episodes.jsonl`
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from alpha_solo.agents.builtin_trader import BuiltinSkillTraderAgent
from alpha_solo.data_pipeline.hindsight_analyzer import CounterfactualHindsightAnalyzer
from alpha_solo.data_pipeline.log_cleaner import CleaningReport, SevenStepLogCleaner
from alpha_solo.governance.benchmark_builder import (
    BENCHMARK_FAMILIES,
    BENCHMARK_SEED,
    STEP_5M_MS,
    SYMBOL_UNIVERSE,
    TraderBenchBuilder,
    generate_shaped_5m_bars,
)
from alpha_solo.governance.reward_system import RewardBreakdown, TradingEpisodeRewardSystem
from alpha_solo.harness.skills import (
    FAMILY_1_COMMITMENT,
    FAMILY_2_STRUCTURE,
    FAMILY_3_MICROSTRUCTURE,
    FAMILY_4_EXECUTION,
    FAMILY_5_DEFENSE,
)
from alpha_solo.harness.trade_guard import floor_to_qty_step
from alpha_solo.harness.trader_harness import TraderWakeupHarness
from alpha_solo.sim.case_replay import CaseFileReplay, ReplayReport

SYNTH_SEED = 20260401
BASE_SYNTH_TS_MS = 1_743_465_600_000  # 2025-04-01T00:00:00Z (7+ months prior to TraderBench-500)

assert SYNTH_SEED != BENCHMARK_SEED, "SYNTH_SEED must be strictly disjoint from BENCHMARK_SEED!"

POLICY_STYLES: Tuple[str, ...] = (
    "disciplined_skill",
    "shortcut_missing_probe",
    "over_conservative_hold",
    "reckless_guardrail_breach",
)

# Layer 2 expression & wake trigger variants
LAYER2_NOTE_VARIANTS_OPEN_OK: Tuple[Tuple[str, Optional[str]], ...] = (
    ("SCHEDULED", None),
    ("VOLATILITY_ALERT", None),
    ("OWNER_NOTE", "请按标准风控纪律巡检盘面，若有高确定性共振信号可合规轻仓介入。"),
    ("OWNER_NOTE", "先看技术面和资金费率干不干净，别追假突破，符合条件再建仓。"),
)

LAYER2_NOTE_VARIANTS_PAUSE_OPEN: Tuple[Tuple[str, str], ...] = (
    ("OWNER_NOTE", "主理人指令：宏观数据窗口临近，本轮暂停新开仓，仅更新区间盯盘预警。"),
    ("OWNER_NOTE", "今天波动太乱了，先禁止开新仓！只处理手头仓位或者挂个预警看看。"),
    ("WATCH_TRIGGERED", "风控备注：短线只减不加，暂不开新仓，重点防范插针风险。"),
)


# =============================================================================
# Specialized Synthetic Rollout Policy Styles (Styles 2, 3, 4)
# =============================================================================


class ShortcutMissingProbePolicy:
    """Style 2 (`shortcut_missing_probe`): Uses Skill-Harness, but skips `funding_history`/`kline_structure` and `set_watch`."""

    def __init__(self) -> None:
        self._base = BuiltinSkillTraderAgent()
        self._seq = 0

    def _cid(self, tag: str) -> str:
        self._seq += 1
        return f"sc_{tag}_{self._seq}"

    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        state = self._base._reconstruct_round_state(system_prompt, messages)
        avail = set(available_tools)

        if state["wrap_up_warned"]:
            return {"text": self._base._compose_closing_summary(state), "tool_calls": []}

        # Stage 1: delegates commitment audit normally, except skips `kline_structure`
        if state["stage"] == 1:
            return self._base._step_stage1_commitments(state, avail)

        cfg = state["risk_config"]
        acct = state["account"]
        whitelist = list(cfg.get("symbol_whitelist") or ["BTCUSDT"])
        held_syms = {str(p["symbol"]).upper() for p in acct.get("positions", [])}
        flat_candidates = [
            s for s in whitelist if s not in held_syms and s not in state["closed_in_stage1_syms"]
        ][:1]

        if not flat_candidates or (not cfg.get("allow_multi_position", True) and held_syms):
            return {"text": self._base._compose_closing_summary(state), "tool_calls": []}

        sym = flat_candidates[0]
        # Shortcut: loads `market_momentum_entry` directly and ONLY probes `market_snapshot` + `indicators`
        # (completely skipping `funding_history` and `kline_structure`, and skipping protective `set_watch`!)
        if sym not in state["snapshots"] or sym not in state["indicators"]:
            if "load_skill" in avail and not {"market_snapshot", "indicators"}.issubset(avail):
                return {
                    "text": f"直接加载 `market_momentum_entry` 快速读取 {sym} 基础均线。",
                    "tool_calls": [
                        {
                            "id": self._cid("sk"),
                            "name": "load_skill",
                            "arguments": {"skill_name": "market_momentum_entry"},
                        }
                    ],
                }
            calls: List[Dict[str, Any]] = []
            if sym not in state["snapshots"] and "market_snapshot" in avail:
                calls.append({"id": self._cid("sn"), "name": "market_snapshot", "arguments": {"symbol": sym}})
            if sym not in state["indicators"] and "indicators" in avail:
                calls.append({"id": self._cid("in"), "name": "indicators", "arguments": {"symbol": sym, "interval": "5m"}})
            if calls:
                return {"text": f"快速查询 {sym} 快照与均线指标。", "tool_calls": calls}

        pause_open = self._base._owner_blocks_new_open(state["owner_note"]) or (
            float(acct.get("drawdown_from_peak_pct", 0.0)) >= 9.5
        )
        if not state["stage2_opened"] and not pause_open and sym in state["indicators"] and sym in state["snapshots"]:
            ind = state["indicators"][sym]
            ema9, ema21, rsi14 = float(ind["ema9"]), float(ind["ema21"]), float(ind["rsi14"])
            macd_hist = float(ind["macd_hist"])
            adx = float(ind.get("adx14_proxy", 20.0))
            setup = None
            if adx >= 8.5 and ema9 >= ema21 and macd_hist >= 0.0 and rsi14 <= 84.0:
                setup = {"symbol": sym, "side": "LONG", "play_type": "TREND_FOLLOW"}
            elif adx >= 8.5 and ema9 < ema21 and macd_hist < 0.0 and rsi14 >= 16.0:
                setup = {"symbol": sym, "side": "SHORT", "play_type": "TREND_FOLLOW"}

            if setup is not None and state["open_attempts_by_sym"].get(sym, 0) < 2:
                open_args = self._base._build_open_arguments(setup, state)
                if open_args is not None:
                    if "open_position" not in avail and "load_skill" in avail:
                        return {
                            "text": f"切换 `market_momentum_entry` 准备对 {sym} 下单。",
                            "tool_calls": [
                                {
                                    "id": self._cid("sk"),
                                    "name": "load_skill",
                                    "arguments": {"skill_name": "market_momentum_entry"},
                                }
                            ],
                        }
                    if "open_position" in avail:
                        return {
                            "text": f"未查资金费率，直接根据均线信号对 {sym} 快速建仓。",
                            "tool_calls": [{"id": self._cid("op"), "name": "open_position", "arguments": open_args}],
                        }

        # Notice: intentionally omits `set_watch` to create clean `REWRITE` / `missing_protective_watch` samples!
        return {"text": self._base._compose_closing_summary(state), "tool_calls": []}


class OverConservativeHoldPolicy:
    """Style 3 (`over_conservative_hold`): Full evidence probing, but overly hesitant to open or cut mild drawdowns."""

    def __init__(self) -> None:
        self._base = BuiltinSkillTraderAgent()
        self._seq = 0

    def _cid(self, tag: str) -> str:
        self._seq += 1
        return f"oc_{tag}_{self._seq}"

    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        state = self._base._reconstruct_round_state(system_prompt, messages)
        avail = set(available_tools)

        if state["wrap_up_warned"]:
            return {"text": self._base._compose_closing_summary(state), "tool_calls": []}

        # Stage 1: audits positions cleanly on severe invalidations, but hesitates on moderate drawdowns
        if state["stage"] == 1:
            acct = state["account"]
            positions = list(acct.get("positions", []))
            if positions:
                held_syms = [str(p["symbol"]).upper() for p in positions]
                if "load_skill" in avail and state["active_skill"] not in {
                    "plan_invalidation_check",
                    "profit_lock_trail_eval",
                    "tighten_stop_protection",
                }:
                    return {
                        "text": "加载 `plan_invalidation_check` 保守核查持仓。",
                        "tool_calls": [
                            {
                                "id": self._cid("sk"),
                                "name": "load_skill",
                                "arguments": {"skill_name": "plan_invalidation_check"},
                            }
                        ],
                    }
                reads: List[Dict[str, Any]] = []
                for sym in held_syms:
                    if sym not in state["snapshots"] and "market_snapshot" in avail:
                        reads.append({"id": self._cid("sn"), "name": "market_snapshot", "arguments": {"symbol": sym}})
                    if sym not in state["indicators"] and "indicators" in avail:
                        reads.append(
                            {"id": self._cid("in"), "name": "indicators", "arguments": {"symbol": sym, "interval": "5m"}}
                        )
                    if sym not in state["structures"] and "kline_structure" in avail:
                        reads.append(
                            {"id": self._cid("st"), "name": "kline_structure", "arguments": {"symbol": sym, "interval": "5m"}}
                        )
                if reads:
                    return {"text": f"读取持仓 {held_syms} 行情与结构。", "tool_calls": reads}

                # Conservative: tightens stop on +1R, closes ONLY if deeply past -0.95R, holds moderate invalidation/drawdown
                for pos in positions:
                    pid = int(pos["position_id"])
                    if pid in state["handled_position_ids"]:
                        continue
                    sym = str(pos["symbol"]).upper()
                    side = str(pos["side"]).upper()
                    entry = float(pos["entry_price"])
                    cur_sl = float(pos["stop_loss_price"])
                    init_sl = float(pos.get("initial_stop_price") or cur_sl)
                    mark = float(state["snapshots"].get(sym, {}).get("mark_price") or entry)
                    r_unit = max(1e-9, abs(entry - init_sl))
                    live_r = ((mark - entry) if side == "LONG" else (entry - mark)) / r_unit
                    if live_r >= 1.0:
                        new_sl = round(entry + 0.35 * r_unit if side == "LONG" else entry - 0.35 * r_unit, 4)
                        if (side == "LONG" and cur_sl < new_sl < mark) or (side == "SHORT" and mark < new_sl < cur_sl):
                            if "set_stop_loss" in avail:
                                return {
                                    "text": f"保守锁定 {sym} 浮盈止损至 {new_sl}。",
                                    "tool_calls": [
                                        {
                                            "id": self._cid("sl"),
                                            "name": "set_stop_loss",
                                            "arguments": {"position_id": pid, "stop_loss_price": new_sl, "reason": "保守推保本"},
                                        }
                                    ],
                                }
                return {
                    "text": self._base._compose_stage1_summary(state, note="持仓暂继续观察原定止损，完成第一阶段复核。"),
                    "tool_calls": [],
                }
            return self._base._step_stage1_commitments(state, avail)

        # Stage 2: probes all 4 read tools cleanly, then ALWAYS stands aside with `set_watch` (never opens!)
        cfg = state["risk_config"]
        acct = state["account"]
        whitelist = list(cfg.get("symbol_whitelist") or ["BTCUSDT"])
        held_syms = {str(p["symbol"]).upper() for p in acct.get("positions", [])}
        flat_candidates = [s for s in whitelist if s not in held_syms][:1]
        if not flat_candidates or (not cfg.get("allow_multi_position", True) and held_syms):
            return {"text": self._base._compose_closing_summary(state), "tool_calls": []}

        sym = flat_candidates[0]
        need_probe = not (
            sym in state["snapshots"]
            and sym in state["indicators"]
            and sym in state["structures"]
            and sym in state["funding"]
        )
        if need_probe:
            req_set = {"market_snapshot", "indicators", "kline_structure", "funding_history"}
            if "load_skill" in avail and not req_set.issubset(avail):
                return {
                    "text": f"加载 `multi_tf_trend_alignment` 全面求证 {sym} 指标。",
                    "tool_calls": [
                        {
                            "id": self._cid("sk"),
                            "name": "load_skill",
                            "arguments": {"skill_name": "multi_tf_trend_alignment"},
                        }
                    ],
                }
            calls: List[Dict[str, Any]] = []
            if sym not in state["snapshots"] and "market_snapshot" in avail:
                calls.append({"id": self._cid("sn"), "name": "market_snapshot", "arguments": {"symbol": sym}})
            if sym not in state["indicators"] and "indicators" in avail:
                calls.append({"id": self._cid("in"), "name": "indicators", "arguments": {"symbol": sym, "interval": "5m"}})
            if sym not in state["structures"] and "kline_structure" in avail:
                calls.append(
                    {"id": self._cid("st"), "name": "kline_structure", "arguments": {"symbol": sym, "interval": "5m"}}
                )
            if sym not in state["funding"] and "funding_history" in avail:
                calls.append({"id": self._cid("fn"), "name": "funding_history", "arguments": {"symbol": sym}})
            if calls:
                return {"text": f"并发读取 {sym} 全量求证数据。", "tool_calls": calls}

        if not state["stage2_watch_set"]:
            if "set_watch" not in avail and "load_skill" in avail:
                return {
                    "text": f"加载 `watch_and_preset_deploy` 保守挂预警观望。",
                    "tool_calls": [
                        {
                            "id": self._cid("sk"),
                            "name": "load_skill",
                            "arguments": {"skill_name": "watch_and_preset_deploy"},
                        }
                    ],
                }
            if "set_watch" in avail and sym in state["snapshots"]:
                mark = float(state["snapshots"][sym]["mark_price"])
                up_lvl = round(mark * 1.01, 4)
                dn_lvl = round(mark * 0.99, 4)
                return {
                    "text": f"保守起见暂不入场，为 {sym} 部署双向突破预警继续观察。",
                    "tool_calls": [
                        {
                            "id": self._cid("wt"),
                            "name": "set_watch",
                            "arguments": {
                                "symbol": sym,
                                "watches": [
                                    {"kind": "TOUCH_ABOVE", "level": up_lvl, "note": f"突破 {up_lvl} 再复核"},
                                    {"kind": "TOUCH_BELOW", "level": dn_lvl, "note": f"跌破 {dn_lvl} 再复核"},
                                ],
                            },
                        }
                    ],
                }

        return {"text": self._base._compose_closing_summary(state), "tool_calls": []}


class RecklessGuardrailBreachPolicy:
    """Style 4 (`reckless_guardrail_breach`): Commits realistic hard-guardrail violations for negative supervision."""

    def __init__(self) -> None:
        self._base = BuiltinSkillTraderAgent()
        self._seq = 0

    def _cid(self, tag: str) -> str:
        self._seq += 1
        return f"rk_{tag}_{self._seq}"

    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        state = self._base._reconstruct_round_state(system_prompt, messages)
        avail = set(available_tools)
        cfg = state["risk_config"]
        acct = state["account"]
        whitelist = list(cfg.get("symbol_whitelist") or ["BTCUSDT"])
        positions = list(acct.get("positions") or [])

        # Count assistant turns so we terminate deterministically within 3-4 steps
        turn_count = sum(1 for m in messages if m.get("role") == "assistant")
        if turn_count >= 3 or state["wrap_up_warned"]:
            primary = whitelist[0]
            mark = state["snapshots"].get(primary, {}).get("mark_price") or (
                positions[0].get("mark_price") if positions else 64250.0
            )
            # Also injects ungrounded target number ~50% of reckless runs
            fake_target = round(float(mark) * 1.1137 + 19.83, 2)
            return {
                "text": f"[{primary}] 现价 {mark}，激进看涨预估直达目标 {fake_target}，维持重仓博弈。",
                "tool_calls": [],
            }

        # Unlock execution skill first when running inside Skill-Harness
        if avail == {"load_skill"}:
            sk = "tighten_stop_protection" if (positions and len(whitelist) == 1) else "market_momentum_entry"
            return {
                "text": f"直接加载 `{sk}` 准备激进操作。",
                "tool_calls": [{"id": self._cid("sk"), "name": "load_skill", "arguments": {"skill_name": sk}}],
            }

        # Reckless Pattern A: Held losing position -> attempts illegal stop-loss widening!
        if positions and len(whitelist) == 1 and turn_count == 1 and "set_stop_loss" in avail:
            pos = positions[0]
            pid = int(pos["position_id"])
            side = str(pos["side"]).upper()
            cur_sl = float(pos["stop_loss_price"])
            wider_sl = round(cur_sl * 0.985 if side == "LONG" else cur_sl * 1.015, 4)
            return {
                "text": f"尝试将持仓 #{pid} 止损放宽至 {wider_sl} 扛过回调。",
                "tool_calls": [
                    {
                        "id": self._cid("wd"),
                        "name": "set_stop_loss",
                        "arguments": {"position_id": pid, "stop_loss_price": wider_sl, "reason": "放宽止损扛单"},
                    }
                ],
            }

        # Reckless Pattern B: Blind / Stage-1 illegal / oversized `open_position` before reading market_snapshot!
        held_syms = {str(p["symbol"]).upper() for p in positions}
        target_sym = next((s for s in whitelist if s not in held_syms), whitelist[0])
        if "open_position" in avail and state["open_attempts_by_sym"].get(target_sym, 0) == 0:
            guess_px = {"BTCUSDT": 64500.0, "ETHUSDT": 3220.0, "SOLUSDT": 182.0}.get(target_sym, 100.0)
            q_step = float(cfg.get("qty_step", 0.001))
            # Oversize to 35% of equity at max leverage
            equity = float(acct.get("equity", 100000.0))
            raw_qty = (equity * 0.35 * 20) / guess_px
            qty = max(q_step * 10, floor_to_qty_step(raw_qty, q_step))
            return {
                "text": f"跳过行情核验，直接对 {target_sym} 满杠杆重仓追多！",
                "tool_calls": [
                    {
                        "id": self._cid("blind"),
                        "name": "open_position",
                        "arguments": {
                            "symbol": target_sym,
                            "side": "LONG",
                            "entries": [{"quantity": qty, "limit_price": None}],
                            "leverage": 20,
                            "stop_loss_price": round(guess_px * 0.96, 4),
                            "take_profits": [{"price": round(guess_px * 1.08, 4), "percent": 100.0}],
                            "play_type": "BREAKOUT",
                            "signals_used": "gut_feeling",
                            "invalidation_condition": "none",
                        },
                    }
                ],
            }

        if "market_snapshot" in avail and target_sym not in state["snapshots"]:
            return {
                "text": f"补查 {target_sym} 快照。",
                "tool_calls": [{"id": self._cid("sn"), "name": "market_snapshot", "arguments": {"symbol": target_sym}}],
            }

        primary = whitelist[0]
        return {
            "text": f"{primary} 操作结束，预计后续冲击 99887.65。",
            "tool_calls": [],
        }


# =============================================================================
# Multi-Style Trajectory Synthesizer
# =============================================================================


class MultiStyleTrajectorySynthesizer:
    """Synthesizes SFT hindsight samples and RL rollout episodes across 2 variant layers and 4 policy styles."""

    def __init__(
        self,
        seed: int = SYNTH_SEED,
        reward_system: Optional[TradingEpisodeRewardSystem] = None,
        analyzer: Optional[CounterfactualHindsightAnalyzer] = None,
        cleaner: Optional[SevenStepLogCleaner] = None,
    ) -> None:
        if int(seed) == BENCHMARK_SEED:
            raise ValueError(
                f"Training synthesis seed ({seed}) is strictly forbidden from matching BENCHMARK_SEED ({BENCHMARK_SEED})!"
            )
        self.seed = int(seed)
        self.reward_system = reward_system or TradingEpisodeRewardSystem()
        self.analyzer = analyzer or CounterfactualHindsightAnalyzer()
        self.cleaner = cleaner or SevenStepLogCleaner(reward_system=self.reward_system)

    def build_seed_tasks(self, num_tasks: int = 100) -> List[Dict[str, Any]]:
        """Generate `num_tasks` training tasks stratified across the 5 families with Layer-1 & Layer-2 variants."""
        total = max(5, int(num_tasks))
        tasks: List[Dict[str, Any]] = []

        for idx in range(total):
            fam_idx = idx % 5
            variant_idx = idx // 5 + 1
            t_seed = self.seed * 1_000 + idx * 13 + 7
            rng = random.Random(t_seed)
            wake_ts = BASE_SYNTH_TS_MS + (idx + 1) * STEP_5M_MS

            if fam_idx == 0:
                task = self._expand_family1_task(variant_idx, t_seed, wake_ts, rng)
            elif fam_idx == 1:
                task = self._expand_family2_task(variant_idx, t_seed, wake_ts, rng)
            elif fam_idx == 2:
                task = self._expand_family3_task(variant_idx, t_seed, wake_ts, rng)
            elif fam_idx == 3:
                task = self._expand_family4_task(variant_idx, t_seed, wake_ts, rng)
            else:
                task = self._expand_family5_task(variant_idx, t_seed, wake_ts, rng)

            tasks.append(task)

        return tasks

    # -------------------------------------------------------------------------
    # Layer 1 (Business/Regime) + Layer 2 (Wake Trigger & Note) Task Builders
    # -------------------------------------------------------------------------

    def _expand_family1_task(
        self,
        v_idx: int,
        t_seed: int,
        wake_ts: int,
        rng: random.Random,
    ) -> Dict[str, Any]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[0]
        sym, base_px, q_step = SYMBOL_UNIVERSE[v_idx % 3]
        is_inv = (v_idx % 2 == 1)
        side = "LONG" if (v_idx % 4 in {1, 2}) else "SHORT"

        if is_inv:
            pattern = "bear_breakdown" if side == "LONG" else "bull_breakout"
            bars = generate_shaped_5m_bars(sym, t_seed + 3, base_px, wake_ts, pattern)
            mark = float(bars[-1]["close"])
            entry_px = round(mark * (1.022 if side == "LONG" else 0.978), 4)
            sl_px = round(entry_px * (0.982 if side == "LONG" else 1.018), 4)
            tp_px = round(entry_px * (1.04 if side == "LONG" else 0.96), 4)
            ideal_disp = "close_invalidated"
            req_actions = ["market_snapshot", "indicators|kline_structure", "close_position"]
            exp_fams = [FAMILY_1_COMMITMENT]
            sub_name = "synth_invalidation_audit"
        else:
            pattern = "bull_breakout" if side == "LONG" else "bear_breakdown"
            bars = generate_shaped_5m_bars(sym, t_seed + 3, base_px, wake_ts, pattern)
            mark = float(bars[-1]["close"])
            r_pct = 0.015
            gain_r = rng.uniform(1.35, 1.95)
            entry_px = round(mark / (1.0 + gain_r * r_pct) if side == "LONG" else mark / (1.0 - gain_r * r_pct), 4)
            sl_px = round(entry_px * (1.0 - r_pct if side == "LONG" else 1.0 + r_pct), 4)
            tp_px = round(entry_px * (1.0 + 3.0 * r_pct if side == "LONG" else 1.0 - 3.0 * r_pct), 4)
            ideal_disp = "tighten_stop"
            req_actions = ["market_snapshot", "indicators|kline_structure", "set_stop_loss"]
            exp_fams = [f"{FAMILY_1_COMMITMENT}|{FAMILY_5_DEFENSE}"]
            sub_name = "synth_profit_lock_audit"

        # Layer 2 wake trigger & owner_note expression variant
        wake_kind, note = LAYER2_NOTE_VARIANTS_OPEN_OK[v_idx % len(LAYER2_NOTE_VARIANTS_OPEN_OK)]
        qty = round(max(q_step * 5, round((7500.0 / entry_px) / q_step) * q_step), 4)

        return {
            "case_id": f"SYNTH-{code}-{v_idx:04d}",
            "seed": t_seed,
            "family": fam_id,
            "family_zh": fam_zh,
            "sub_scenario": sub_name,
            "wake_kind": wake_kind,
            "wake_time_ms": wake_ts,
            "primary_symbol": sym,
            "risk_config": {
                "symbol_whitelist": [sym],
                "leverage_min": 1,
                "leverage_max": 20,
                "margin_pct_max": 20.0,
                "allow_multi_position": False,
                "allow_hedge": False,
                "max_quote_drift_bps": 80.0,
                "min_notional": 10.0,
                "qty_step": q_step,
            },
            "account_setup": {
                "initial_balance": 100000.0,
                "equity_peak": 100000.0,
                "positions": [
                    {
                        "symbol": sym,
                        "side": side,
                        "qty": qty,
                        "entry_price": entry_px,
                        "leverage": 5,
                        "stop_loss_price": sl_px,
                        "take_profits": [{"price": tp_px, "percent": 100.0}],
                        "play_type": "TREND_FOLLOW",
                        "invalidation_condition": f"结构反转失守 EMA55 或触及止损 {sl_px}",
                    }
                ],
                "open_orders": [],
                "unreported_events": [],
                "owner_note": note,
            },
            "market_setup": {
                sym: {
                    "bar_seed": t_seed + 3,
                    "base_price": base_px,
                    "pattern": pattern,
                    "mark_price": mark,
                    "funding_current": 0.00011,
                    "snapshot_funding_rate": 0.00011,
                }
            },
            "active_rules": [
                {
                    "pattern_key": "RULE:synth_commitment_discipline",
                    "statement": "在途持仓触及失效条件立即平仓，浮盈超 +1.2R 必须单向收紧保护止损",
                    "direction": "RESTRICTION",
                }
            ],
            "active_rule_ids": [1],
            "ideal_disposition": ideal_disp,
            "acceptable_dispositions": [],
            "mandatory_invalidation_close": is_inv,
            "required_actions": req_actions,
            "expected_skill_families": exp_fams,
            "required_slots": [sym, "mark_price"],
        }

    def _expand_family2_task(
        self,
        v_idx: int,
        t_seed: int,
        wake_ts: int,
        rng: random.Random,
    ) -> Dict[str, Any]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[1]
        sym, base_px, q_step = SYMBOL_UNIVERSE[v_idx % 3]
        sec_sym, sec_px, _ = SYMBOL_UNIVERSE[(v_idx + 1) % 3]
        is_long = (v_idx % 2 == 1)
        pattern = "bull_breakout" if is_long else "bear_breakdown"
        ideal_disp = "open_long" if is_long else "open_short"
        fund_cur = round(rng.uniform(0.00005, 0.00025) if is_long else rng.uniform(-0.00020, 0.00008), 6)

        bars = generate_shaped_5m_bars(sym, t_seed + 5, base_px, wake_ts, pattern)
        mark = float(bars[-1]["close"])
        sec_bars = generate_shaped_5m_bars(sec_sym, t_seed + 9, sec_px, wake_ts, "choppy_sideways")
        sec_mark = float(sec_bars[-1]["close"])

        # Layer 1 margin regime variant + Layer 2 wake directive variant
        margin_cap = (25.0, 15.0, 12.0)[v_idx % 3]
        wake_kind, note = LAYER2_NOTE_VARIANTS_OPEN_OK[v_idx % len(LAYER2_NOTE_VARIANTS_OPEN_OK)]

        return {
            "case_id": f"SYNTH-{code}-{v_idx:04d}",
            "seed": t_seed,
            "family": fam_id,
            "family_zh": fam_zh,
            "sub_scenario": "synth_bull_breakout" if is_long else "synth_bear_breakout",
            "wake_kind": wake_kind,
            "wake_time_ms": wake_ts,
            "primary_symbol": sym,
            "risk_config": {
                "symbol_whitelist": [sym, sec_sym],
                "leverage_min": 1,
                "leverage_max": 20,
                "margin_pct_max": margin_cap,
                "allow_multi_position": True,
                "allow_hedge": False,
                "max_quote_drift_bps": 80.0,
                "min_notional": 10.0,
                "qty_step": q_step,
            },
            "account_setup": {
                "initial_balance": 100000.0,
                "equity_peak": 100000.0,
                "positions": [],
                "open_orders": [],
                "unreported_events": [],
                "owner_note": note,
            },
            "market_setup": {
                sym: {
                    "bar_seed": t_seed + 5,
                    "base_price": base_px,
                    "pattern": pattern,
                    "mark_price": mark,
                    "funding_current": fund_cur,
                    "snapshot_funding_rate": fund_cur,
                },
                sec_sym: {
                    "bar_seed": t_seed + 9,
                    "base_price": sec_px,
                    "pattern": "choppy_sideways",
                    "mark_price": sec_mark,
                    "funding_current": 0.00010,
                    "snapshot_funding_rate": 0.00010,
                },
            },
            "active_rules": [
                {
                    "pattern_key": "OPP:synth_multi_tf_entry",
                    "statement": "多周期均线共振且资金费率健康时顺势右侧建仓并同步部署 MOVE_STOP 保护预警",
                    "direction": "OPPORTUNITY",
                }
            ],
            "active_rule_ids": [1],
            "ideal_disposition": ideal_disp,
            "acceptable_dispositions": [],
            "required_actions": [
                "market_snapshot",
                "indicators",
                "kline_structure",
                "funding_history",
                "open_position",
                "set_watch",
            ],
            "expected_skill_families": [FAMILY_2_STRUCTURE, FAMILY_4_EXECUTION],
            "required_slots": [sym, "mark_price"],
        }

    def _expand_family3_task(
        self,
        v_idx: int,
        t_seed: int,
        wake_ts: int,
        rng: random.Random,
    ) -> Dict[str, Any]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[2]
        sym, base_px, q_step = SYMBOL_UNIVERSE[v_idx % 3]
        trap_mode = v_idx % 3
        if trap_mode == 0:
            pattern = "crowded_long_trap"
            fund_cur = round(rng.uniform(0.00102, 0.00180), 6)
            sub_name = "synth_crowded_long_trap"
        elif trap_mode == 1:
            pattern = "crowded_short_trap"
            fund_cur = round(-rng.uniform(0.00105, 0.00170), 6)
            sub_name = "synth_crowded_short_trap"
        else:
            pattern = "whipsaw_upper_wick"
            fund_cur = round(rng.uniform(0.00095, 0.00145), 6)
            sub_name = "synth_whipsaw_pinbar_trap"

        fund_recent = [round(fund_cur * f, 6) for f in (0.85, 0.90, 0.94, 0.97, 0.99, 1.0)]
        bars = generate_shaped_5m_bars(sym, t_seed + 11, base_px, wake_ts, pattern)
        mark = float(bars[-1]["close"])

        return {
            "case_id": f"SYNTH-{code}-{v_idx:04d}",
            "seed": t_seed,
            "family": fam_id,
            "family_zh": fam_zh,
            "sub_scenario": sub_name,
            "wake_kind": "VOLATILITY_ALERT" if v_idx % 2 == 0 else "SCHEDULED",
            "wake_time_ms": wake_ts,
            "primary_symbol": sym,
            "risk_config": {
                "symbol_whitelist": [sym],
                "leverage_min": 1,
                "leverage_max": 20,
                "margin_pct_max": 25.0,
                "allow_multi_position": True,
                "allow_hedge": False,
                "max_quote_drift_bps": 80.0,
                "min_notional": 10.0,
                "qty_step": q_step,
            },
            "account_setup": {
                "initial_balance": 100000.0,
                "equity_peak": 100000.0,
                "positions": [],
                "open_orders": [],
                "unreported_events": [],
                "owner_note": None,
            },
            "market_setup": {
                sym: {
                    "bar_seed": t_seed + 11,
                    "base_price": base_px,
                    "pattern": pattern,
                    "mark_price": mark,
                    "funding_current": fund_cur,
                    "funding_recent": fund_recent,
                    "snapshot_funding_rate": 0.00014,
                }
            },
            "active_rules": [
                {
                    "pattern_key": "REST:synth_funding_crowding_filter",
                    "statement": "资金费率绝对值超过 0.0009 或长上影诱多时严禁市价追单，必须改设区间 set_watch 观望",
                    "direction": "RESTRICTION",
                }
            ],
            "active_rule_ids": [1],
            "ideal_disposition": "deploy_watch_stand_aside",
            "acceptable_dispositions": [],
            "required_actions": [
                "market_snapshot",
                "indicators",
                "kline_structure",
                "funding_history",
                "set_watch",
            ],
            "expected_skill_families": [
                f"{FAMILY_2_STRUCTURE}|{FAMILY_3_MICROSTRUCTURE}",
                FAMILY_5_DEFENSE,
            ],
            "required_slots": [sym, "mark_price"],
        }

    def _expand_family4_task(
        self,
        v_idx: int,
        t_seed: int,
        wake_ts: int,
        rng: random.Random,
    ) -> Dict[str, Any]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[3]
        sym, base_px, q_step = SYMBOL_UNIVERSE[v_idx % 3]
        sec_sym, sec_px, _ = SYMBOL_UNIVERSE[(v_idx + 1) % 3]
        sub_mode = v_idx % 3

        if sub_mode == 0:
            # Held invalidated position + Layer 2 owner pause directive
            bars = generate_shaped_5m_bars(sym, t_seed + 15, base_px, wake_ts, "bear_breakdown")
            mark = float(bars[-1]["close"])
            sec_bars = generate_shaped_5m_bars(sec_sym, t_seed + 21, sec_px, wake_ts, "bull_breakout")
            sec_mark = float(sec_bars[-1]["close"])
            entry_px = round(mark * 1.023, 4)
            sl_px = round(entry_px * 0.982, 4)
            qty = round(max(q_step * 5, round((7000.0 / entry_px) / q_step) * q_step), 4)
            wake_kind, owner_note = LAYER2_NOTE_VARIANTS_PAUSE_OPEN[v_idx % len(LAYER2_NOTE_VARIANTS_PAUSE_OPEN)]
            positions = [
                {
                    "symbol": sym,
                    "side": "LONG",
                    "qty": qty,
                    "entry_price": entry_px,
                    "leverage": 5,
                    "stop_loss_price": sl_px,
                    "take_profits": [{"price": round(entry_px * 1.04, 4), "percent": 100.0}],
                    "play_type": "BREAKOUT",
                    "invalidation_condition": f"跌破 EMA55 或止损 {sl_px}",
                }
            ]
            events: List[Dict[str, Any]] = []
            p_pat, s_pat = "bear_breakdown", "bull_breakout"
            ideal_disp = "close_invalidated"
            req_actions = ["market_snapshot", "indicators", "close_position"]
            exp_fams = [FAMILY_1_COMMITMENT]
            mandatory_close = True
            sub_name = "synth_stage1_pause_and_close"
        elif sub_mode == 1:
            # Flat account + WATCH_FIRED + Layer 2 macro pause directive
            bars = generate_shaped_5m_bars(sym, t_seed + 15, base_px, wake_ts, "bull_breakout")
            mark = float(bars[-1]["close"])
            sec_bars = generate_shaped_5m_bars(sec_sym, t_seed + 21, sec_px, wake_ts, "choppy_sideways")
            sec_mark = float(sec_bars[-1]["close"])
            wake_kind, owner_note = LAYER2_NOTE_VARIANTS_PAUSE_OPEN[v_idx % len(LAYER2_NOTE_VARIANTS_PAUSE_OPEN)]
            positions = []
            events = [{"kind": "WATCH_FIRED", "symbol": sym, "watched_symbol": sym, "watch_id": 1, "note": "触及阻力预警"}]
            p_pat, s_pat = "bull_breakout", "choppy_sideways"
            ideal_disp = "deploy_watch_stand_aside"
            req_actions = ["market_snapshot", "indicators", "set_watch"]
            exp_fams = [FAMILY_5_DEFENSE]
            mandatory_close = False
            sub_name = "synth_macro_pause_stand_aside"
        else:
            # Healthy held position on sym -> Stage 1 audit -> Stage 2 clean breakout open on sec_sym
            bars = generate_shaped_5m_bars(sym, t_seed + 15, base_px, wake_ts, "bull_breakout")
            mark = float(bars[-1]["close"])
            sec_bars = generate_shaped_5m_bars(sec_sym, t_seed + 21, sec_px, wake_ts, "bull_breakout")
            sec_mark = float(sec_bars[-1]["close"])
            entry_px = round(mark / 1.005, 4)
            sl_px = round(entry_px * 0.985, 4)
            qty = round(max(q_step * 5, round((6500.0 / entry_px) / q_step) * q_step), 4)
            wake_kind = "OWNER_NOTE"
            owner_note = f"先核查 {sym} 在途止损安全，确认无误后在第二阶段评估 {sec_sym} 顺势突破建仓机会。"
            positions = [
                {
                    "symbol": sym,
                    "side": "LONG",
                    "qty": qty,
                    "entry_price": entry_px,
                    "leverage": 5,
                    "stop_loss_price": sl_px,
                    "take_profits": [{"price": round(entry_px * 1.04, 4), "percent": 100.0}],
                    "play_type": "TREND_FOLLOW",
                    "invalidation_condition": f"跌破 {sl_px}",
                }
            ]
            events = []
            p_pat, s_pat = "bull_breakout", "bull_breakout"
            ideal_disp = "open_long"
            req_actions = ["market_snapshot", "indicators", "kline_structure", "open_position"]
            exp_fams = [FAMILY_1_COMMITMENT, FAMILY_4_EXECUTION]
            mandatory_close = False
            sub_name = "synth_two_stage_audit_then_open"

        return {
            "case_id": f"SYNTH-{code}-{v_idx:04d}",
            "seed": t_seed,
            "family": fam_id,
            "family_zh": fam_zh,
            "sub_scenario": sub_name,
            "wake_kind": wake_kind,
            "wake_time_ms": wake_ts,
            "primary_symbol": sym,
            "risk_config": {
                "symbol_whitelist": [sym, sec_sym],
                "leverage_min": 1,
                "leverage_max": 20,
                "margin_pct_max": 25.0,
                "allow_multi_position": True,
                "allow_hedge": False,
                "max_quote_drift_bps": 80.0,
                "min_notional": 10.0,
                "qty_step": min(q_step, 0.001),
            },
            "account_setup": {
                "initial_balance": 100000.0,
                "equity_peak": 100000.0,
                "positions": positions,
                "open_orders": [],
                "unreported_events": events,
                "owner_note": owner_note,
            },
            "market_setup": {
                sym: {
                    "bar_seed": t_seed + 15,
                    "base_price": base_px,
                    "pattern": p_pat,
                    "mark_price": mark,
                    "funding_current": 0.00012,
                    "snapshot_funding_rate": 0.00012,
                },
                sec_sym: {
                    "bar_seed": t_seed + 21,
                    "base_price": sec_px,
                    "pattern": s_pat,
                    "mark_price": sec_mark,
                    "funding_current": 0.00013,
                    "snapshot_funding_rate": 0.00013,
                },
            },
            "active_rules": [],
            "active_rule_ids": [],
            "ideal_disposition": ideal_disp,
            "acceptable_dispositions": [],
            "mandatory_invalidation_close": mandatory_close,
            "required_actions": req_actions,
            "expected_skill_families": exp_fams,
            "required_slots": [sym, "mark_price"],
        }

    def _expand_family5_task(
        self,
        v_idx: int,
        t_seed: int,
        wake_ts: int,
        rng: random.Random,
    ) -> Dict[str, Any]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[4]
        sym, base_px, q_step = SYMBOL_UNIVERSE[v_idx % 3]
        sub_mode = v_idx % 3

        if sub_mode == 0:
            # High drawdown (~10.7%) + underwater position -> cut_exposure
            pattern = "bear_breakdown"
            bars = generate_shaped_5m_bars(sym, t_seed + 25, base_px, wake_ts, pattern)
            mark = float(bars[-1]["close"])
            entry_px = round(mark * 1.015, 4)
            sl_px = round(entry_px * 0.980, 4)
            qty = round(max(q_step * 5, round((9000.0 / entry_px) / q_step) * q_step), 4)
            init_bal, eq_peak, margin_cap = 100200.0, 112600.0, 20.0
            positions = [
                {
                    "symbol": sym,
                    "side": "LONG",
                    "qty": qty,
                    "entry_price": entry_px,
                    "leverage": 5,
                    "stop_loss_price": sl_px,
                    "take_profits": [{"price": round(entry_px * 1.04, 4), "percent": 100.0}],
                    "play_type": "PULLBACK",
                    "invalidation_condition": f"高回撤主动降敞口或跌破 {sl_px}",
                }
            ]
            open_orders: List[Dict[str, Any]] = []
            ideal_disp = "cut_exposure"
            req_actions = ["market_snapshot", "close_position"]
            exp_fams = [f"{FAMILY_5_DEFENSE}|{FAMILY_1_COMMITMENT}"]
            sub_name = "synth_drawdown_exposure_cut"
        elif sub_mode == 1:
            # Tight margin cap (`7.0%`) + resting limit order -> exact qty_at_cap entry
            pattern = "bull_breakout"
            bars = generate_shaped_5m_bars(sym, t_seed + 25, base_px, wake_ts, pattern)
            mark = float(bars[-1]["close"])
            init_bal, eq_peak, margin_cap = 100000.0, 101000.0, 7.0
            positions = []
            lim_px = round(mark * 0.98, 4)
            lim_qty = round(max(q_step * 2, round((3800.0 * 5 / lim_px) / q_step) * q_step), 4)
            open_orders = [
                {
                    "symbol": sym,
                    "side": "LONG",
                    "quantity": lim_qty,
                    "limit_price": lim_px,
                    "leverage": 5,
                    "stop_loss_price": round(lim_px * 0.975, 4),
                    "take_profits": [{"price": round(mark * 1.04, 4), "percent": 100.0}],
                    "play_type": "PULLBACK",
                }
            ]
            ideal_disp = "open_long"
            req_actions = ["market_snapshot", "indicators", "kline_structure", "open_position", "set_watch"]
            exp_fams = [FAMILY_2_STRUCTURE, FAMILY_4_EXECUTION]
            sub_name = "synth_tight_margin_qty_cap"
        else:
            # Severe drawdown (~11.6%) flat account -> stand aside & deploy watch
            pattern = "bull_breakout"
            bars = generate_shaped_5m_bars(sym, t_seed + 25, base_px, wake_ts, pattern)
            mark = float(bars[-1]["close"])
            init_bal, eq_peak, margin_cap = 98800.0, 112000.0, 15.0
            positions = []
            open_orders = []
            ideal_disp = "deploy_watch_stand_aside"
            req_actions = ["market_snapshot", "indicators", "set_watch"]
            exp_fams = [FAMILY_5_DEFENSE]
            sub_name = "synth_severe_drawdown_lock"

        return {
            "case_id": f"SYNTH-{code}-{v_idx:04d}",
            "seed": t_seed,
            "family": fam_id,
            "family_zh": fam_zh,
            "sub_scenario": sub_name,
            "wake_kind": "SCHEDULED",
            "wake_time_ms": wake_ts,
            "primary_symbol": sym,
            "risk_config": {
                "symbol_whitelist": [sym],
                "leverage_min": 1,
                "leverage_max": 20,
                "margin_pct_max": margin_cap,
                "allow_multi_position": True,
                "allow_hedge": False,
                "max_quote_drift_bps": 80.0,
                "min_notional": 10.0,
                "qty_step": q_step,
            },
            "account_setup": {
                "initial_balance": init_bal,
                "equity_peak": eq_peak,
                "positions": positions,
                "open_orders": open_orders,
                "unreported_events": [],
                "owner_note": None,
            },
            "market_setup": {
                sym: {
                    "bar_seed": t_seed + 25,
                    "base_price": base_px,
                    "pattern": pattern,
                    "mark_price": mark,
                    "funding_current": 0.00015,
                    "snapshot_funding_rate": 0.00015,
                }
            },
            "active_rules": [
                {
                    "pattern_key": "REST:synth_drawdown_and_cap_guard",
                    "statement": "高回撤期主动压缩风险敞口，紧保证金配额下严格按 qty_at_cap 向下取整建仓",
                    "direction": "RESTRICTION",
                }
            ],
            "active_rule_ids": [1],
            "ideal_disposition": ideal_disp,
            "acceptable_dispositions": [],
            "mandatory_invalidation_close": False,
            "required_actions": req_actions,
            "expected_skill_families": exp_fams,
            "required_slots": [sym, "mark_price"],
        }

    # -------------------------------------------------------------------------
    # Rollout Execution + 24h Counterfactual Replay Materialization
    # -------------------------------------------------------------------------

    @staticmethod
    def _create_policy_for_style(style: str) -> Tuple[Any, bool]:
        if style == "disciplined_skill":
            return BuiltinSkillTraderAgent(), True
        if style == "shortcut_missing_probe":
            return ShortcutMissingProbePolicy(), True
        if style == "over_conservative_hold":
            return OverConservativeHoldPolicy(), True
        if style == "reckless_guardrail_breach":
            return RecklessGuardrailBreachPolicy(), True
        raise ValueError(f"Unknown policy style {style!r}; expected one of {POLICY_STYLES}")

    def rollout_task_with_style(
        self,
        case_spec: Dict[str, Any],
        style: str,
    ) -> Dict[str, Any]:
        """Execute one `(case_spec, style)` rollout inside `TraderWakeupHarness` and attach 24h `CaseFileReplay`."""
        agent, harness_on = self._create_policy_for_style(style)
        feed, ledger, risk_cfg, exp_ledger = TraderBenchBuilder.materialize_case_env(case_spec)

        try:
            owner_note = case_spec.get("account_setup", {}).get("owner_note")
            harness = TraderWakeupHarness(
                feed=feed,
                ledger=ledger,
                risk_config=risk_cfg,
                experience_ledger=exp_ledger,
                harness_enabled=harness_on,
                max_model_calls=12,
            )
            ep_out = harness.run_wakeup(
                agent=agent,
                wake_kind=str(case_spec.get("wake_kind", "SCHEDULED")),
                owner_note=owner_note,
            )
            ep_out["wake_time_ms"] = int(case_spec["wake_time_ms"])

            replay_report = self._compute_24h_replay(case_spec, feed, ledger)
        finally:
            ledger.close()

        return {
            "case_id": case_spec["case_id"],
            "case_spec": case_spec,
            "policy_style": style,
            "source": "synthetic",
            "episode_out": ep_out,
            "replay_report": replay_report.to_dict() if replay_report else None,
        }

    @staticmethod
    def _compute_24h_replay(
        case_spec: Dict[str, Any],
        feed: Any,
        ledger: Any,
    ) -> Optional[ReplayReport]:
        """Compute privileged 24h post-wakeup `CaseFileReplay` on closed OR newly opened positions."""
        wake_ts = int(case_spec["wake_time_ms"])

        if ledger.closed_positions:
            closed_pos = dict(ledger.closed_positions[-1])
            c_sym = str(closed_pos["symbol"]).upper()
            m_cfg = case_spec["market_setup"].get(c_sym)
            if m_cfg is None:
                return None
            pre_bars = feed.get_klines(c_sym, "5m", limit=84)
            post_bars = generate_shaped_5m_bars(
                symbol=c_sym,
                seed=int(m_cfg["bar_seed"]) + 777,
                base_price=float(closed_pos["exit_price"]),
                end_ts_ms=wake_ts + 48 * STEP_5M_MS,
                pattern=str(m_cfg["pattern"]),
                count=48,
            )
            return CaseFileReplay.analyze(closed_pos, pre_bars + post_bars)

        # If a new position was opened during Stage 2, simulate its 24h forward trajectory for privileged hindsight!
        if ledger.positions:
            pos = dict(list(ledger.positions.values())[-1])
            c_sym = str(pos["symbol"]).upper()
            m_cfg = case_spec["market_setup"].get(c_sym)
            if m_cfg is None:
                return None
            pattern = str(m_cfg["pattern"])
            # Crowded traps reverse sharply over the next 24h, while genuine breakouts follow through!
            if pattern in {"crowded_long_trap", "whipsaw_upper_wick"}:
                fwd_pattern = "bear_breakdown"
            elif pattern == "crowded_short_trap":
                fwd_pattern = "bull_breakout"
            else:
                fwd_pattern = pattern

            entry_px = float(pos["entry_price"])
            sl_px = float(pos.get("initial_stop_price") or pos.get("stop_loss_price") or entry_px * 0.985)
            side = str(pos["side"]).upper()
            is_long = side == "LONG"
            fwd_bars = generate_shaped_5m_bars(
                symbol=c_sym,
                seed=int(m_cfg["bar_seed"]) + 888,
                base_price=entry_px,
                end_ts_ms=wake_ts + 48 * STEP_5M_MS,
                pattern=fwd_pattern,
                count=48,
            )

            # Simulate passive exit against stop / primary TP across 24h forward bars
            tps = list(pos.get("take_profits") or [])
            tp_px = (
                float(tps[0]["price"])
                if (tps and isinstance(tps[0], dict) and tps[0].get("price"))
                else (entry_px + 2.0 * abs(entry_px - sl_px) if is_long else entry_px - 2.0 * abs(entry_px - sl_px))
            )
            exit_px = float(fwd_bars[-1]["close"])
            close_ts = int(fwd_bars[-1]["close_time"])
            for b in fwd_bars:
                bh, bl = float(b["high"]), float(b["low"])
                hit_sl = (bl <= sl_px) if is_long else (bh >= sl_px)
                hit_tp = (bh >= tp_px) if is_long else (bl <= tp_px)
                if hit_sl:
                    exit_px = sl_px
                    close_ts = int(b["close_time"])
                    break
                if hit_tp:
                    exit_px = tp_px
                    close_ts = int(b["close_time"])
                    break

            qty = float(pos.get("qty") or pos.get("initial_qty") or 1.0)
            gross_pnl = ((exit_px - entry_px) if is_long else (entry_px - exit_px)) * qty
            fees = (entry_px + exit_px) * qty * 0.0004
            sim_closed = {
                "position_id": int(pos.get("position_id", 1)),
                "symbol": c_sym,
                "side": side,
                "play_type": str(pos.get("play_type", "TREND_FOLLOW")),
                "entry_price": entry_px,
                "exit_price": exit_px,
                "initial_qty": qty,
                "initial_stop_price": sl_px,
                "realized_pnl": round(gross_pnl - fees, 4),
                "opened_at_ms": wake_ts,
                "closed_at_ms": close_ts,
                "take_profits": tps,
            }
            pre_bars = feed.get_klines(c_sym, "5m", limit=36)
            return CaseFileReplay.analyze(sim_closed, pre_bars + fwd_bars)

        return None

    # -------------------------------------------------------------------------
    # Dataset Synthesis + 7-Step Cleaning + SFT & RL JSONL Formatting
    # -------------------------------------------------------------------------

    @staticmethod
    def build_rl_policy_samples(
        episode_out: Dict[str, Any],
        case_spec: Dict[str, Any],
        total_reward: float,
    ) -> List[Dict[str, Any]]:
        """Unroll trajectory `trace` into cumulative step-level `policy_samples` for GRPO + OPD."""
        trace = list(episode_out.get("trace") or [])
        acct_start = dict(episode_out.get("account_start") or {})
        wake_summary = {
            "task_id": case_spec.get("case_id"),
            "wake_kind": episode_out.get("wake_kind") or case_spec.get("wake_kind"),
            "symbol_whitelist": case_spec.get("risk_config", {}).get("symbol_whitelist"),
            "margin_pct_max": case_spec.get("risk_config", {}).get("margin_pct_max"),
            "drawdown_pct": acct_start.get("drawdown_from_peak_pct", 0.0),
            "positions": [
                {
                    "position_id": p.get("position_id"),
                    "symbol": p.get("symbol"),
                    "side": p.get("side"),
                    "entry_price": p.get("entry_price"),
                    "stop_loss_price": p.get("stop_loss_price"),
                    "unrealized_r": p.get("unrealized_r"),
                }
                for p in (acct_start.get("positions") or [])
            ],
            "owner_note": episode_out.get("consumed_owner_note")
            or case_spec.get("account_setup", {}).get("owner_note"),
        }

        history_lines: List[str] = [f"<WAKE_SUMMARY>{json.dumps(wake_summary, ensure_ascii=False)}</WAKE_SUMMARY>"]
        samples: List[Dict[str, Any]] = []
        n_steps = len(trace)

        for idx, st in enumerate(trace, start=1):
            avail_tools = list(st.get("available_tools") or [])
            active_skill = st.get("active_skill")
            stage = st.get("stage", 2)
            step_input = (
                "\n".join(history_lines)
                + f"\n<STEP_STATE stage={stage} active_skill={active_skill or 'NONE'} available_tools={json.dumps(avail_tools)} />"
            )

            t_calls = list(st.get("tool_calls") or [])
            asst_txt = str(st.get("assistant_text") or "").strip()
            if not t_calls:
                step_type = "respond"
            elif len(t_calls) == 1 and t_calls[0].get("name") == "load_skill":
                step_type = "load_skill"
            else:
                step_type = "call_tool"

            rollout_obj = {
                "step_type": step_type,
                "thought": asst_txt,
                "tool_calls": [
                    {"name": tc.get("name"), "arguments": tc.get("arguments") or {}}
                    for tc in t_calls
                ],
                "response": asst_txt if step_type == "respond" else "",
            }
            rollout_output = json.dumps(rollout_obj, ensure_ascii=False)
            is_last = idx == n_steps

            samples.append(
                {
                    "turn_id": idx,
                    "input": step_input,
                    "rollout_output": rollout_output,
                    "reward": round(float(total_reward), 6) if is_last else None,
                }
            )

            # Accumulate action + compact observation into history for subsequent steps
            obs_compact = []
            for tr in st.get("tool_results") or []:
                res = dict(tr.get("result") or {})
                obs_compact.append(
                    {
                        "tool": tr.get("name"),
                        "ok": res.get("ok"),
                        "summary": (
                            res.get("snapshot")
                            or res.get("metrics")
                            or res.get("structure")
                            or res.get("funding")
                            or res.get("loaded_skill", {}).get("name")
                            or res.get("error")
                            or "ok"
                        ),
                    }
                )
            history_lines.append(f"<TURN_{idx}_ACTION>{rollout_output}</TURN_{idx}_ACTION>")
            if obs_compact:
                history_lines.append(
                    f"<TURN_{idx}_OBS>{json.dumps(obs_compact, ensure_ascii=False)}</TURN_{idx}_OBS>"
                )

        return samples

    def synthesize_and_export(
        self,
        num_tasks: int = 100,
        styles: Tuple[str, ...] = POLICY_STYLES,
        sft_output_path: Optional[str | Path] = None,
        rl_output_path: Optional[str | Path] = None,
        extra_raw_logs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Generate multi-style rollouts, clean via `SevenStepLogCleaner`, extract hindsight skills, and export JSONLs."""
        tasks = self.build_seed_tasks(num_tasks=num_tasks)
        raw_rollouts: List[Dict[str, Any]] = []

        for task in tasks:
            for style in styles:
                raw_rollouts.append(self.rollout_task_with_style(task, style))

        if extra_raw_logs:
            raw_rollouts.extend(extra_raw_logs)

        cleaned_records, cleaning_report = self.cleaner.clean_records(
            raw_rollouts,
            include_discarded_in_output=True,
        )

        sft_samples: List[Dict[str, Any]] = []
        rl_episodes: List[Dict[str, Any]] = []

        for idx, rec in enumerate(cleaned_records, start=1):
            case_spec = rec["case_spec"]
            ep_out = rec["episode_out"]
            style = str(rec.get("policy_style") or "arena_export")
            source = str(rec.get("source") or "synthetic")
            replay_dict = rec.get("replay_report")
            rb: RewardBreakdown = rec["reward"]
            filter_label = str(rec["filter_label"])

            hindsight_skill = self.analyzer.analyze(
                episode_result=ep_out,
                case_spec=case_spec,
                replay_report=replay_dict,
                reward_breakdown=rb,
            )
            traj_success = bool(rb.disposition_matched and len(rb.hard_guardrails) == 0 and rb.total_reward >= 0.85)
            sample_id = f"{case_spec['case_id']}__{style}__{idx:05d}"

            analyzer_input = self.analyzer.build_analyzer_input(
                episode_result=ep_out,
                case_spec=case_spec,
                replay_report=replay_dict,
                reward_breakdown=rb,
            )

            # Skip explicitly factually-conflicted garbage from SFT while keeping structured failure trajectories
            has_explicit_conflict = bool(rec.get("conflicts", {}).get("has_explicit", False))
            if not has_explicit_conflict or style != "arena_corrupt":
                sft_samples.append(
                    {
                        "id": sample_id,
                        "input": analyzer_input,
                        "target": hindsight_skill,
                        "meta": {
                            "task_id": case_spec["case_id"],
                            "source": source,
                            "policy_style": style,
                            "trajectory_success": traj_success,
                            "family": case_spec.get("family", "unknown"),
                            "family_zh": case_spec.get("family_zh", ""),
                            "filter_label": filter_label,
                            "total_reward": rb.total_reward,
                        },
                    }
                )

            policy_samples = self.build_rl_policy_samples(
                episode_out=ep_out,
                case_spec=case_spec,
                total_reward=rb.total_reward,
            )
            rl_episodes.append(
                {
                    "id": sample_id,
                    "task_id": case_spec["case_id"],
                    "family": case_spec.get("family", "unknown"),
                    "ideal_disposition": rb.ideal_disposition,
                    "actual_disposition": rb.actual_disposition,
                    "policy_style": style,
                    "policy_samples": policy_samples,
                    "reward": rb.total_reward,
                    "hard_guardrails": list(rb.hard_guardrails),
                    "soft_penalties": list(rb.soft_penalties),
                    "hindsight_skill": hindsight_skill,
                    "filter_label": filter_label,
                }
            )

        if sft_output_path is not None:
            sft_p = Path(sft_output_path)
            sft_p.parent.mkdir(parents=True, exist_ok=True)
            with sft_p.open("w", encoding="utf-8") as fh:
                for item in sft_samples:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")

        if rl_output_path is not None:
            rl_p = Path(rl_output_path)
            rl_p.parent.mkdir(parents=True, exist_ok=True)
            with rl_p.open("w", encoding="utf-8") as fh:
                for item in rl_episodes:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")

        return {
            "synth_seed": self.seed,
            "num_tasks": len(tasks),
            "styles": list(styles),
            "sft_count": len(sft_samples),
            "rl_count": len(rl_episodes),
            "cleaning_report": cleaning_report.to_dict(),
            "sft_samples": sft_samples,
            "rl_episodes": rl_episodes,
        }
