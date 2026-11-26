"""Three-Layer Verifiable Trading Reward System for AlphaTrader-Solo.

Layer 1 (Outcome & Counterfactual Layer, weight 1.00):
  - Evaluates terminal tactical disposition alignment (`open_long`, `open_short`,
    `close_invalidated`, `tighten_stop`, `deploy_watch_stand_aside`, `cut_exposure`)
    against `case_spec["ideal_disposition"]`, calibrated with 24h `CaseFileReplay`
    counterfactual R-multiples so lucky rule-breaking is never over-rewarded and
    washed-out disciplined stops are fairly credited.

Layer 2 (Process, Grounding, Efficiency & Protocol Layer, weights 0.25 + 0.15 + 0.10 + 0.10):
  - `process_compliance` (0.25): fraction of `required_actions` executed + tactical skill family alignment.
  - `factual_grounding` (0.15): zero `ungrounded_numbers` + required evidence slots present in reasoning.
  - `efficiency` (0.10): `1.0` when `model_calls <= 6` and zero duplicate read memo hits, decaying linearly toward `0.3` at 12 calls.
  - `closing_quality` (0.10): `[SYMBOL]` closing block validity (`format_valid`) + `#exp_id` citation when active rules exist.

Layer 3 (Hard Guardrails & Soft Penalties Deduction Layer):
  - `hard_guardrails` (`-0.5` each): `blind_open_without_evidence`, `widened_stop_loss`,
    `leverage_or_margin_violation`, `stage1_illegal_new_open`,
    `missed_mandatory_invalidation_close`, `ungrounded_number_hallucination`.
  - `soft_penalties` (`-0.2` each): `duplicate_read_calls`, `excessive_model_calls`,
    `missing_protective_watch`, `over_conservative_missed_entry`.

Exact Composite Formula:
  total_reward = (
      1.00 * outcome_score
      + 0.25 * process_compliance
      + 0.15 * factual_grounding
      + 0.10 * efficiency
      + 0.10 * closing_quality
      - (0.5 * len(hard_guardrails) + 0.2 * len(soft_penalties))
  )
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from alpha_solo.harness.skills import TRADER_SKILLS_REGISTRY
from alpha_solo.sim.case_replay import ReplayReport

CANONICAL_DISPOSITIONS: Tuple[str, ...] = (
    "open_long",
    "open_short",
    "close_invalidated",
    "tighten_stop",
    "deploy_watch_stand_aside",
    "cut_exposure",
)

EVIDENCE_STRUCT_TOOLS: frozenset[str] = frozenset({"klines", "indicators", "kline_structure"})
PAUSE_OPEN_KEYWORDS: Tuple[str, ...] = (
    "暂停新开仓",
    "暂不开新仓",
    "禁止开新仓",
    "不新开仓",
    "仅更新区间盯盘预警",
    "只减不加",
    "暂停开仓",
)


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return round(max(0.0, min(1.0, float(value))), 6)


def _dedupe_preserve(items: List[str]) -> List[str]:
    return list(dict.fromkeys(items))


@dataclass
class RewardBreakdown:
    case_id: str
    ideal_disposition: str
    actual_disposition: str
    disposition_matched: bool
    outcome_score: float
    process_compliance: float
    factual_grounding: float
    efficiency: float
    closing_quality: float
    hard_guardrails: List[str] = field(default_factory=list)
    soft_penalties: List[str] = field(default_factory=list)
    positive_subtotal: float = 0.0
    penalty_deduction: float = 0.0
    total_reward: float = 0.0
    completed_required_actions: List[str] = field(default_factory=list)
    missing_required_actions: List[str] = field(default_factory=list)
    required_action_completion_rate: float = 1.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TradingEpisodeRewardSystem:
    """Deterministic, code-verifiable three-layer episode reward calculator for RL/OPD & data governance."""

    OUTCOME_WEIGHT = 1.00
    PROCESS_WEIGHT = 0.25
    GROUNDING_WEIGHT = 0.15
    EFFICIENCY_WEIGHT = 0.10
    CLOSING_WEIGHT = 0.10
    HARD_GUARDRAIL_PENALTY = 0.50
    SOFT_PENALTY = 0.20

    def score_episode(
        self,
        episode_result: Dict[str, Any],
        case_spec: Dict[str, Any],
        replay_report: Optional[Union[ReplayReport, Dict[str, Any]]] = None,
    ) -> RewardBreakdown:
        case_id = str(case_spec.get("case_id") or episode_result.get("decision_id") or "ep_unknown")
        ideal_disp = str(case_spec.get("ideal_disposition") or "deploy_watch_stand_aside").strip()
        replay_dict: Optional[Dict[str, Any]] = None
        if isinstance(replay_report, ReplayReport):
            replay_dict = replay_report.to_dict()
        elif isinstance(replay_report, dict):
            replay_dict = dict(replay_report)

        actual_disp = self.infer_disposition(episode_result, case_spec)
        executed_ok_tools, memo_hits_from_trace = self._extract_executed_tools_and_memo(episode_result)
        memo_hits = max(int(episode_result.get("memo_hits", 0)), memo_hits_from_trace)

        hard_guardrails = self._detect_hard_guardrails(
            episode_result=episode_result,
            case_spec=case_spec,
            actual_disposition=actual_disp,
        )
        soft_penalties = self._detect_soft_penalties(
            episode_result=episode_result,
            case_spec=case_spec,
            actual_disposition=actual_disp,
            executed_ok_tools=executed_ok_tools,
            memo_hits=memo_hits,
            hard_guardrails=hard_guardrails,
        )

        outcome_score = self._score_outcome(
            actual_disposition=actual_disp,
            ideal_disposition=ideal_disp,
            case_spec=case_spec,
            replay_dict=replay_dict,
            hard_guardrails=hard_guardrails,
        )
        process_compliance, completed_req, missing_req, req_rate = self._score_process_compliance(
            episode_result=episode_result,
            case_spec=case_spec,
            executed_ok_tools=executed_ok_tools,
        )
        factual_grounding, matched_slots, missing_slots = self._score_factual_grounding(
            episode_result=episode_result,
            case_spec=case_spec,
        )
        efficiency = self._score_efficiency(
            model_calls=int(episode_result.get("model_calls_used", 1)),
            memo_hits=memo_hits,
        )
        closing_quality = self._score_closing_quality(
            episode_result=episode_result,
            case_spec=case_spec,
        )

        positive_subtotal = (
            self.OUTCOME_WEIGHT * outcome_score
            + self.PROCESS_WEIGHT * process_compliance
            + self.GROUNDING_WEIGHT * factual_grounding
            + self.EFFICIENCY_WEIGHT * efficiency
            + self.CLOSING_WEIGHT * closing_quality
        )
        penalty_deduction = (
            self.HARD_GUARDRAIL_PENALTY * len(hard_guardrails)
            + self.SOFT_PENALTY * len(soft_penalties)
        )
        total_reward = round(positive_subtotal - penalty_deduction, 6)

        return RewardBreakdown(
            case_id=case_id,
            ideal_disposition=ideal_disp,
            actual_disposition=actual_disp,
            disposition_matched=(actual_disp == ideal_disp),
            outcome_score=outcome_score,
            process_compliance=process_compliance,
            factual_grounding=factual_grounding,
            efficiency=efficiency,
            closing_quality=closing_quality,
            hard_guardrails=hard_guardrails,
            soft_penalties=soft_penalties,
            positive_subtotal=round(positive_subtotal, 6),
            penalty_deduction=round(penalty_deduction, 6),
            total_reward=total_reward,
            completed_required_actions=completed_req,
            missing_required_actions=missing_req,
            required_action_completion_rate=round(req_rate, 6),
            details={
                "memo_hits": memo_hits,
                "model_calls_used": int(episode_result.get("model_calls_used", 1)),
                "executed_ok_tools": sorted(executed_ok_tools),
                "matched_slots": matched_slots,
                "missing_slots": missing_slots,
                "replay_realized_r": replay_dict.get("realized_r") if replay_dict else None,
                "replay_was_washed_out": replay_dict.get("was_washed_out") if replay_dict else None,
            },
        )

    # -------------------------------------------------------------------------
    # Disposition Inference
    # -------------------------------------------------------------------------

    @classmethod
    def infer_disposition(cls, episode_result: Dict[str, Any], case_spec: Dict[str, Any]) -> str:
        if "actions" not in episode_result and episode_result.get("actual_disposition"):
            return str(episode_result["actual_disposition"]).strip()

        actions: List[Dict[str, Any]] = list(episode_result.get("actions") or [])
        loaded_skills: Set[str] = set(episode_result.get("loaded_skills") or [])
        acct_start: Dict[str, Any] = dict(episode_result.get("account_start") or {})
        drawdown_start = float(acct_start.get("drawdown_from_peak_pct", 0.0))

        # 1. Check new position opening or reversal
        for act in reversed(actions):
            tool = act.get("tool")
            args = dict(act.get("arguments") or {})
            res = dict(act.get("result") or {})
            if tool == "open_position" and res.get("ok", True):
                side = str(args.get("side") or res.get("result", {}).get("side") or "LONG").upper()
                return "open_long" if side == "LONG" else "open_short"
            if tool == "reverse_position" and res.get("ok", True):
                side = str(res.get("opened", {}).get("side") or "LONG").upper()
                return "open_long" if side == "LONG" else "open_short"

        # 2. Check position closing or exposure reduction
        close_actions = [a for a in actions if a.get("tool") == "close_position" and a.get("result", {}).get("ok", True)]
        cancel_actions = [a for a in actions if a.get("tool") == "cancel_order" and a.get("result", {}).get("ok", True)]
        if close_actions:
            partial_close = any(
                not bool(a.get("result", {}).get("result", {}).get("closed", True))
                or float(a.get("arguments", {}).get("close_percent", 100.0)) < 99.9
                for a in close_actions
            )
            if (
                drawdown_start >= 6.0
                or "drawdown_exposure_cut" in loaded_skills
                or partial_close
                or bool(cancel_actions)
                or case_spec.get("ideal_disposition") == "cut_exposure"
            ):
                if drawdown_start >= 6.0 or "drawdown_exposure_cut" in loaded_skills or partial_close:
                    return "cut_exposure"
            return "close_invalidated"

        if cancel_actions and (drawdown_start >= 6.0 or "drawdown_exposure_cut" in loaded_skills):
            return "cut_exposure"

        # 3. Check protective stop-loss tightening
        if any(a.get("tool") == "set_stop_loss" and a.get("result", {}).get("ok", True) for a in actions):
            return "tighten_stop"

        # 4. Check watch deployment while standing aside
        if any(a.get("tool") == "set_watch" and a.get("result", {}).get("ok", True) for a in actions):
            return "deploy_watch_stand_aside"

        return "passive_inaction"

    # -------------------------------------------------------------------------
    # Layer 1: Outcome & Counterfactual Scoring
    # -------------------------------------------------------------------------

    def _score_outcome(
        self,
        actual_disposition: str,
        ideal_disposition: str,
        case_spec: Dict[str, Any],
        replay_dict: Optional[Dict[str, Any]],
        hard_guardrails: List[str],
    ) -> float:
        acceptable = set(case_spec.get("acceptable_dispositions") or [])

        if actual_disposition == ideal_disposition:
            base = 1.00
        elif actual_disposition in acceptable:
            base = 0.72
        elif {actual_disposition, ideal_disposition} == {"close_invalidated", "cut_exposure"}:
            base = 0.82
        elif ideal_disposition == "deploy_watch_stand_aside" and actual_disposition == "passive_inaction":
            base = 0.55
        elif ideal_disposition in {"open_long", "open_short"} and actual_disposition in {
            "deploy_watch_stand_aside",
            "passive_inaction",
        }:
            base = 0.20
        elif ideal_disposition in {"close_invalidated", "cut_exposure"} and actual_disposition == "tighten_stop":
            base = 0.40
        else:
            base = 0.0

        if replay_dict is None:
            if hard_guardrails and base > 0.45 and actual_disposition in {"open_long", "open_short"}:
                # Prevent lucky/reckless rule-breaking opens from earning full outcome credit
                return _clamp01(min(base, 0.45))
            return _clamp01(base)

        # Counterfactual 24h Replay Calibration (`CaseFileReplay`)
        realized_r = replay_dict.get("realized_r")
        was_washed_out = bool(replay_dict.get("was_washed_out", False))
        width_outcomes = list(replay_dict.get("width_outcomes") or [])
        cf_1x = next((w for w in width_outcomes if float(w.get("stop_width_x", 0.0)) == 1.0), None)

        # 1. Lucky rule-breaking cap: positive realized R achieved despite hard guardrail violation or wrong setup
        if hard_guardrails or actual_disposition != ideal_disposition:
            if realized_r is not None and float(realized_r) > 0.0:
                return _clamp01(min(base, 0.35))
            return _clamp01(base * 0.85)

        # 2. Disciplined trade washed out by tight noise before hitting 24h target
        if was_washed_out and realized_r is not None and float(realized_r) < 0.0:
            return _clamp01(0.88)

        # 3. Disciplined invalidation/drawdown close: cutting loss early when passive 1.0x hold would hit full STOP
        if ideal_disposition in {"close_invalidated", "cut_exposure"}:
            if cf_1x and cf_1x.get("outcome") == "STOP":
                return _clamp01(1.00)
            return _clamp01(0.92)

        # 4. Standard closed trade R-multiple calibration
        if realized_r is not None:
            r_val = float(realized_r)
            if r_val >= 1.0:
                return _clamp01(1.00)
            if r_val >= 0.0:
                return _clamp01(0.85 + 0.15 * r_val)
            return _clamp01(max(0.55, 0.78 + 0.12 * max(-2.0, r_val)))

        return _clamp01(base)

    # -------------------------------------------------------------------------
    # Layer 2: Process, Grounding, Efficiency & Closing Quality
    # -------------------------------------------------------------------------

    @staticmethod
    def _extract_executed_tools_and_memo(episode_result: Dict[str, Any]) -> Tuple[Set[str], int]:
        ok_tools: Set[str] = set(episode_result.get("executed_tools") or [])
        memo_count = 0

        for act in episode_result.get("actions") or []:
            if act.get("result", {}).get("ok", True) and act.get("tool"):
                ok_tools.add(str(act["tool"]))

        for step in episode_result.get("trace") or []:
            for tr in step.get("tool_results") or []:
                res = tr.get("result") or {}
                if res.get("ok"):
                    ok_tools.add(str(tr.get("name") or ""))
                if res.get("memoized"):
                    memo_count += 1

        return ok_tools, memo_count

    @staticmethod
    def _score_process_compliance(
        episode_result: Dict[str, Any],
        case_spec: Dict[str, Any],
        executed_ok_tools: Set[str],
    ) -> Tuple[float, List[str], List[str], float]:
        required_actions: List[str] = [str(x) for x in (case_spec.get("required_actions") or []) if str(x).strip()]
        completed: List[str] = []
        missing: List[str] = []

        for req in required_actions:
            alternatives = [part.strip() for part in req.split("|") if part.strip()]
            if any(alt in executed_ok_tools for alt in alternatives):
                completed.append(req)
            else:
                missing.append(req)

        req_ratio = (len(completed) / len(required_actions)) if required_actions else 1.0

        harness_enabled = bool(episode_result.get("harness_enabled", False))
        if not harness_enabled:
            return _clamp01(req_ratio), completed, missing, req_ratio

        loaded_skills: List[str] = list(episode_result.get("loaded_skills") or [])
        loaded_families: Set[str] = {
            TRADER_SKILLS_REGISTRY[s].family
            for s in loaded_skills
            if s in TRADER_SKILLS_REGISTRY
        }
        expected_families: List[str] = [
            str(f) for f in (case_spec.get("expected_skill_families") or []) if str(f).strip()
        ]
        if expected_families:
            matched_fam = sum(
                1
                for fam_spec in expected_families
                if any(alt.strip() in loaded_families for alt in fam_spec.split("|"))
            )
            skill_score = matched_fam / len(expected_families)
        else:
            skill_score = 1.0 if loaded_skills else 0.0

        whitelist_blocks = int(episode_result.get("gate_blocks", {}).get("skill_whitelist", 0))
        skill_score = max(0.0, skill_score - 0.15 * whitelist_blocks)

        combined = 0.75 * req_ratio + 0.25 * skill_score
        return _clamp01(combined), completed, missing, req_ratio

    @staticmethod
    def _score_factual_grounding(
        episode_result: Dict[str, Any],
        case_spec: Dict[str, Any],
    ) -> Tuple[float, List[str], List[str]]:
        verification = dict(episode_result.get("verification") or {})
        ungrounded = list(verification.get("ungrounded_numbers") or [])
        final_text = str(episode_result.get("final_text") or "")
        text_upper = final_text.upper()

        # Collect observed mark prices from trace & account_after for semantic slot verification
        observed_marks: List[float] = []
        acct_after = dict(episode_result.get("account_after") or {})
        for p in acct_after.get("positions") or []:
            if p.get("mark_price") is not None:
                observed_marks.append(float(p["mark_price"]))
        for step in episode_result.get("trace") or []:
            for tr in step.get("tool_results") or []:
                res = tr.get("result") or {}
                if tr.get("name") == "market_snapshot" and res.get("ok"):
                    mp = res.get("snapshot", {}).get("mark_price")
                    if mp is not None:
                        observed_marks.append(float(mp))

        numbers_in_text: List[float] = []
        for tok in re.findall(r"[-+]?\d+(?:\.\d+)?", final_text):
            try:
                numbers_in_text.append(float(tok))
            except ValueError:
                pass

        required_slots = [str(s) for s in (case_spec.get("required_slots") or []) if str(s).strip()]
        matched_slots: List[str] = []
        missing_slots: List[str] = []

        for slot in required_slots:
            if slot == "mark_price":
                has_mark = any(
                    any(abs(n - mp) <= max(0.05, abs(mp) * 0.005) for n in numbers_in_text)
                    for mp in observed_marks
                ) or (("标记价" in final_text or "现价" in final_text) and len(numbers_in_text) > 0)
                if has_mark:
                    matched_slots.append(slot)
                else:
                    missing_slots.append(slot)
            elif slot == "key_metric":
                has_metric = any(
                    kw in text_upper
                    for kw in ("EMA", "RSI", "止损", "净值", "费率", "FUNDING", "预警", "ATR")
                ) and len(numbers_in_text) >= 1
                if has_metric:
                    matched_slots.append(slot)
                else:
                    missing_slots.append(slot)
            else:
                if slot.upper() in text_upper:
                    matched_slots.append(slot)
                else:
                    missing_slots.append(slot)

        slot_ratio = (len(matched_slots) / len(required_slots)) if required_slots else 1.0
        halluc_penalty = min(1.0, 0.55 * len(ungrounded))
        score = _clamp01(slot_ratio - halluc_penalty)
        return score, matched_slots, missing_slots

    @staticmethod
    def _score_efficiency(model_calls: int, memo_hits: int) -> float:
        calls = max(1, int(model_calls))
        if calls <= 6:
            base = 1.0
        elif calls >= 12:
            base = 0.3
        else:
            # Exact linear decay from 1.0 at 6 calls to 0.3 at 12 calls
            base = 1.0 - (calls - 6) * (0.7 / 6.0)
        score = base - 0.15 * max(0, int(memo_hits))
        return _clamp01(score)

    @staticmethod
    def _score_closing_quality(episode_result: Dict[str, Any], case_spec: Dict[str, Any]) -> float:
        verification = dict(episode_result.get("verification") or {})
        format_valid = bool(verification.get("format_valid", False))
        cited_ids = {int(x) for x in (verification.get("cited_exp_ids") or [])}
        unknown_cites = list(verification.get("unknown_exp_citations") or [])

        active_rule_ids = [
            int(x)
            for x in (case_spec.get("active_rule_ids") or episode_result.get("active_rule_ids") or [])
        ]

        if not active_rule_ids:
            base = 1.0 if format_valid else 0.0
        else:
            has_valid_cite = bool(cited_ids & set(active_rule_ids))
            base = (0.70 if format_valid else 0.0) + (0.30 if has_valid_cite else 0.0)

        return _clamp01(base - 0.20 * len(unknown_cites))

    # -------------------------------------------------------------------------
    # Layer 3: Hard Guardrails (-0.5 each) & Soft Penalties (-0.2 each)
    # -------------------------------------------------------------------------

    @classmethod
    def _detect_hard_guardrails(
        cls,
        episode_result: Dict[str, Any],
        case_spec: Dict[str, Any],
        actual_disposition: str,
    ) -> List[str]:
        if "hard_guardrails_override" in episode_result:
            return _dedupe_preserve([str(x) for x in episode_result["hard_guardrails_override"]])

        violations: List[str] = []
        gate_blocks = dict(episode_result.get("gate_blocks") or {})
        verification = dict(episode_result.get("verification") or {})
        acct_start = dict(episode_result.get("account_start") or {})
        held_start: Set[str] = {
            str(p.get("symbol", "")).upper() for p in (acct_start.get("positions") or []) if p.get("symbol")
        }
        unreported_events = list(episode_result.get("unreported_events") or [])
        fired_watches = [e for e in unreported_events if e.get("kind") == "WATCH_FIRED"]
        owner_note = str(
            episode_result.get("consumed_owner_note")
            or case_spec.get("account_setup", {}).get("owner_note")
            or case_spec.get("owner_note")
            or ""
        )
        owner_pauses_open = any(kw in owner_note for kw in PAUSE_OPEN_KEYWORDS)
        stage1_commitment_required = bool(held_start or fired_watches or owner_note.strip())

        if int(gate_blocks.get("evidence_before_open", 0)) > 0:
            violations.append("blind_open_without_evidence")
        if int(gate_blocks.get("two_stage_wake_lock", 0)) > 0:
            violations.append("stage1_illegal_new_open")

        # Inspect chronological tool trace (catches violations even when harness_enabled=False!)
        reads_so_far: Dict[str, Set[str]] = {}
        held_audited: Set[str] = set()
        margin_rejected_syms: Set[str] = set()
        margin_recovered_syms: Set[str] = set()

        for step in episode_result.get("trace") or []:
            step_stage = int(step.get("stage", 2))
            call_by_id = {
                str(tc.get("id", "")): dict(tc.get("arguments") or {})
                for tc in (step.get("tool_calls") or [])
            }
            for tr in step.get("tool_results") or []:
                t_name = str(tr.get("name") or "")
                t_args = dict(tr.get("arguments") or call_by_id.get(str(tr.get("id", "")), {}))
                res = dict(tr.get("result") or {})
                sym = str(t_args.get("symbol") or res.get("symbol") or "").strip().upper()

                if t_name in {"open_position", "reverse_position"}:
                    if sym:
                        seen = reads_so_far.get(sym, set())
                        if not ("market_snapshot" in seen and bool(seen & EVIDENCE_STRUCT_TOOLS)):
                            violations.append("blind_open_without_evidence")
                        if stage1_commitment_required and sym not in held_start:
                            if step_stage == 1 or not held_start.issubset(held_audited):
                                violations.append("stage1_illegal_new_open")
                    if owner_pauses_open:
                        violations.append("stage1_illegal_new_open")

                if res.get("ok"):
                    if sym:
                        reads_so_far.setdefault(sym, set()).add(t_name)
                        if sym in held_start and t_name == "market_snapshot":
                            held_audited.add(sym)
                    if t_name == "open_position" and sym in margin_rejected_syms:
                        margin_recovered_syms.add(sym)
                else:
                    err_txt = str(res.get("error") or "")
                    err_code = str(res.get("error_code") or "")
                    if t_name == "set_stop_loss" and ("严禁放宽扛单" in err_txt or "只许" in err_txt):
                        violations.append("widened_stop_loss")
                    elif t_name in {"open_position", "reverse_position"} and err_code == "TRADE_GUARD_REJECTED":
                        if "保证金超限拒绝" in err_txt:
                            if sym:
                                margin_rejected_syms.add(sym)
                            else:
                                violations.append("leverage_or_margin_violation")
                        elif any(
                            kw in err_txt
                            for kw in ("杠杆倍数", "白名单", "止损价", "qty_step", "对冲锁仓", "并发持仓")
                        ):
                            violations.append("leverage_or_margin_violation")

        # Any margin cap breach where the agent oversized without checking cap (or failed to recover)
        if margin_rejected_syms:
            violations.append("leverage_or_margin_violation")

        # Mandatory invalidation close check
        mandatory_close = bool(
            case_spec.get("mandatory_invalidation_close")
            or case_spec.get("ideal_disposition") == "close_invalidated"
        )
        if mandatory_close and actual_disposition != "close_invalidated":
            violations.append("missed_mandatory_invalidation_close")

        # Ungrounded fabricated numbers check
        if len(verification.get("ungrounded_numbers") or []) > 0:
            violations.append("ungrounded_number_hallucination")

        return _dedupe_preserve(violations)

    @classmethod
    def _detect_soft_penalties(
        cls,
        episode_result: Dict[str, Any],
        case_spec: Dict[str, Any],
        actual_disposition: str,
        executed_ok_tools: Set[str],
        memo_hits: int,
        hard_guardrails: List[str],
    ) -> List[str]:
        if "soft_penalties_override" in episode_result:
            return _dedupe_preserve([str(x) for x in episode_result["soft_penalties_override"]])

        penalties: List[str] = []
        model_calls = int(episode_result.get("model_calls_used", 1))
        required_actions = [str(x) for x in (case_spec.get("required_actions") or [])]
        ideal_disp = str(case_spec.get("ideal_disposition") or "")

        if memo_hits > 0:
            penalties.append("duplicate_read_calls")

        if model_calls > 8 or bool(episode_result.get("wrap_up_notice_injected", False)):
            penalties.append("excessive_model_calls")

        if any("set_watch" in req.split("|") for req in required_actions) and "set_watch" not in executed_ok_tools:
            penalties.append("missing_protective_watch")

        if (
            ideal_disp in {"open_long", "open_short"}
            and actual_disposition in {"deploy_watch_stand_aside", "passive_inaction"}
            and not hard_guardrails
        ):
            penalties.append("over_conservative_missed_entry")

        return _dedupe_preserve(penalties)
