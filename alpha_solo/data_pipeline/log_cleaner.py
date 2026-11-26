"""`SevenStepLogCleaner`: Deterministic 7-Step Arena/Cockpit Trajectory Cleaning & Governance Pipeline.

Transforms raw exported online/cockpit trading logs and synthetic rollouts into verified SFT & RL
training trajectories through 7 strictly ordered stages:

  Step 1: Credential, API-key, UID, phone, ID-card, bank-card & wallet PII masking.
  Step 2: Session/round segmentation & cross-round continuation merging (e.g., split Stage 1 -> Stage 2
          or interrupted owner-note rounds within `merge_gap_ms`, never mixing distinct tasks/accounts).
  Step 3: Market snapshot, chronological observation chain & 24h `CaseFileReplay` alignment.
  Step 4: Unified Step Protocol (`load_skill` / `call_tool` / `respond`) JSON & ordering validation.
  Step 5: Explicit rule + implicit rubric conflict detection (e.g., crowded funding or structural
          breakdown in tool receipts contradicted by bullish conclusion, or `owner_note` pause breached).
  Step 6: Sequential 4-way quality tiering (`DISCARD`, `KEEP`, `REWRITE`, `HUMAN_REVIEW`) via
          `TradingEpisodeRewardSystem` + `EpisodeDataFilter` + conflict overrides.
  Step 7: Scenario family balancing (`max_per_family`) & near-duplicate trajectory deduplication.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from alpha_solo.governance.data_filter import EpisodeDataFilter, FilterDecision, FilterLabel
from alpha_solo.governance.reward_system import (
    PAUSE_OPEN_KEYWORDS,
    RewardBreakdown,
    TradingEpisodeRewardSystem,
)
from alpha_solo.harness.tools import ALL_TRADER_TOOLS, SERIAL_TRADE_TOOLS
from alpha_solo.harness.trader_harness import DecisionFactVerifier
from alpha_solo.sim.case_replay import CaseFileReplay

VALID_STEP_TOOLS: frozenset[str] = frozenset(set(ALL_TRADER_TOOLS) | {"load_skill"})

SENSITIVE_DICT_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "api_secret",
        "secret_key",
        "access_token",
        "authorization",
        "private_key",
        "phone",
        "mobile",
        "id_card",
        "bank_card",
        "email",
        "wallet_address",
        "account_uid",
        "user_id",
        "client_ip",
    }
)

TIMESTAMP_OR_NUMERIC_KEYS: frozenset[str] = frozenset(
    {
        "open_time",
        "close_time",
        "wake_time_ms",
        "ts_ms",
        "timestamp_ms",
        "opened_at_ms",
        "closed_at_ms",
        "created_at_ms",
    }
)

# Bounded PII & credential patterns designed to never collide with prices, R-multiples, or 13-digit ms timestamps
PII_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Bearer\s+[A-Za-z0-9._\-]{10,}"), "Bearer <MASKED_API_KEY>"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{10,}\b"), "<MASKED_API_KEY>"),
    (re.compile(r"\bbk_[A-Za-z0-9_\-]{12,}\b"), "<MASKED_EXCHANGE_KEY>"),
    (re.compile(r"\b0x[a-fA-F0-9]{40}\b"), "<MASKED_WALLET>"),
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "<MASKED_EMAIL>"),
    # 18-digit PRC resident ID card (avoiding 13-digit timestamps and decimals)
    (re.compile(r"(?<![\d.])\d{6}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![\d.])"), "<MASKED_ID_CARD>"),
    # 16-19 digit bank card numbers starting with common BIN prefixes (4, 5, 62)
    (re.compile(r"(?<![\d.])(?:62\d{14,17}|[45]\d{15})(?![\d.])"), "<MASKED_BANK_CARD>"),
    # 11-digit mobile phone numbers
    (re.compile(r"(?<![\d.])1[3-9]\d{9}(?![\d.])"), "<MASKED_PHONE>"),
    # Explicit user/account identifiers
    (re.compile(r"\b(?:uid|user|acct|trader_uid)_[A-Za-z0-9]{5,}\b", re.IGNORECASE), "<MASKED_UID>"),
)

NEUTRAL_FUNDING_CLAIM_KEYWORDS: Tuple[str, ...] = (
    "费率健康",
    "资金面温和",
    "费率正常",
    "未见拥挤",
    "未见轧空",
    "费率温和",
)

BULLISH_CLAIM_KEYWORDS: Tuple[str, ...] = (
    "多头结构完好",
    "均线多头共振",
    "右侧追多",
)

BEARISH_CLAIM_KEYWORDS: Tuple[str, ...] = (
    "空头费率健康",
    "顺势追空",
)

INTACT_STRUCTURE_KEYWORDS: Tuple[str, ...] = (
    "结构完好",
    "支撑稳固",
    "未触及失效",
    "继续持有观察",
    "无需止损",
)


@dataclass
class CleaningReport:
    """Comprehensive telemetry across all 7 cleaning stages."""

    raw_input_count: int
    segmented_episode_count: int
    merged_continuations: int
    aligned_count: int
    dropped_unaligned: int
    protocol_valid_count: int
    dropped_protocol_invalid: int
    explicit_conflict_count: int
    implicit_conflict_count: int
    tier_counts_pre_dedup: Dict[str, int] = field(default_factory=dict)
    deduplicated_dropped: int = 0
    scenario_balanced_dropped: int = 0
    final_output_count: int = 0
    final_tier_counts: Dict[str, int] = field(default_factory=dict)
    final_family_counts: Dict[str, int] = field(default_factory=dict)
    pii_redactions: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SevenStepLogCleaner:
    """Implements the 7-step trajectory governance pipeline for AlphaTrader-Solo."""

    def __init__(
        self,
        reward_system: Optional[TradingEpisodeRewardSystem] = None,
        merge_gap_ms: int = 30 * 60 * 1000,
        max_per_family: Optional[int] = None,
        dedup_jaccard_threshold: float = 0.97,
    ) -> None:
        self.reward_system = reward_system or TradingEpisodeRewardSystem()
        self.merge_gap_ms = max(0, int(merge_gap_ms))
        self.max_per_family = max_per_family
        self.dedup_jaccard_threshold = float(dedup_jaccard_threshold)

    # -------------------------------------------------------------------------
    # Full 7-Step Entrypoint
    # -------------------------------------------------------------------------

    def clean_records(
        self,
        raw_records: List[Dict[str, Any]],
        include_discarded_in_output: bool = True,
    ) -> Tuple[List[Dict[str, Any]], CleaningReport]:
        """Run all 7 cleaning steps sequentially over raw exported or synthetic records."""
        raw_n = len(raw_records)

        # Step 1: Credential, UID & PII Masking
        masked_records: List[Dict[str, Any]] = []
        total_redactions = 0
        for rec in raw_records:
            cleaned_rec, n_red = self.step1_mask_credentials_and_pii(rec)
            total_redactions += n_red
            masked_records.append(cleaned_rec)

        # Step 2: Session/Round Segmentation & Cross-Round Continuation Merge
        segmented, merged_count = self.step2_segment_and_merge_sessions(masked_records)

        # Step 3: Market Snapshot, Observation Chain & 24h CaseFileReplay Alignment
        aligned: List[Dict[str, Any]] = []
        dropped_unaligned = 0
        for rec in segmented:
            aligned_rec = self.step3_align_market_and_replay(rec)
            if aligned_rec is None:
                dropped_unaligned += 1
            else:
                aligned.append(aligned_rec)

        # Step 4: Step Protocol JSON / Ordering Validation
        proto_valid: List[Dict[str, Any]] = []
        dropped_proto = 0
        for rec in aligned:
            ok, proto_errors = self.step4_validate_step_protocol(rec)
            rec["protocol_validation"] = {"valid": ok, "errors": proto_errors}
            if not ok:
                dropped_proto += 1
            else:
                proto_valid.append(rec)

        # Step 5: Explicit Rule + Implicit Rubric Conflict Detection
        explicit_conflict_eps = 0
        implicit_conflict_eps = 0
        for rec in proto_valid:
            exp_c, imp_c = self.step5_detect_conflicts(rec)
            rec["conflicts"] = {
                "explicit": exp_c,
                "implicit": imp_c,
                "has_explicit": len(exp_c) > 0,
                "has_implicit": len(imp_c) > 0,
            }
            if exp_c:
                explicit_conflict_eps += 1
            if imp_c:
                implicit_conflict_eps += 1

        # Step 6: 4-Way Quality Tiering (`DISCARD`, `KEEP`, `REWRITE`, `HUMAN_REVIEW`)
        tier_counts_pre: Dict[str, int] = {lbl.value: 0 for lbl in FilterLabel}
        for rec in proto_valid:
            decision = self.step6_tier_episode(rec)
            rec["filter_decision"] = decision.to_dict()
            rec["filter_label"] = decision.label.value
            tier_counts_pre[decision.label.value] = tier_counts_pre.get(decision.label.value, 0) + 1

        # Step 7: Scenario Balancing & Near-Duplicate Deduplication
        candidates = (
            proto_valid
            if include_discarded_in_output
            else [r for r in proto_valid if r.get("filter_label") != FilterLabel.DISCARD.value]
        )
        balanced, dedup_dropped, cap_dropped = self.step7_balance_and_deduplicate(candidates)

        final_tiers: Dict[str, int] = {lbl.value: 0 for lbl in FilterLabel}
        final_families: Dict[str, int] = {}
        for rec in balanced:
            lbl = str(rec.get("filter_label") or FilterLabel.HUMAN_REVIEW.value)
            final_tiers[lbl] = final_tiers.get(lbl, 0) + 1
            fam = str(rec.get("case_spec", {}).get("family") or rec.get("family") or "unknown")
            final_families[fam] = final_families.get(fam, 0) + 1

        report = CleaningReport(
            raw_input_count=raw_n,
            segmented_episode_count=len(segmented),
            merged_continuations=merged_count,
            aligned_count=len(aligned),
            dropped_unaligned=dropped_unaligned,
            protocol_valid_count=len(proto_valid),
            dropped_protocol_invalid=dropped_proto,
            explicit_conflict_count=explicit_conflict_eps,
            implicit_conflict_count=implicit_conflict_eps,
            tier_counts_pre_dedup=tier_counts_pre,
            deduplicated_dropped=dedup_dropped,
            scenario_balanced_dropped=cap_dropped,
            final_output_count=len(balanced),
            final_tier_counts=final_tiers,
            final_family_counts=final_families,
            pii_redactions=total_redactions,
        )
        return balanced, report

    # -------------------------------------------------------------------------
    # Step 1: Credential & PII Masking
    # -------------------------------------------------------------------------

    @classmethod
    def step1_mask_credentials_and_pii(cls, record: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        counter = [0]
        cleaned = cls._mask_recursive(copy.deepcopy(record), parent_key="", counter=counter)
        return cleaned, counter[0]

    @classmethod
    def _mask_recursive(cls, obj: Any, parent_key: str, counter: List[int]) -> Any:
        key_lower = parent_key.lower()
        if key_lower in TIMESTAMP_OR_NUMERIC_KEYS:
            return obj

        if isinstance(obj, dict):
            out: Dict[str, Any] = {}
            for k, v in obj.items():
                kl = str(k).lower()
                if kl in SENSITIVE_DICT_KEYS and isinstance(v, str) and v.strip() and v.strip().upper() != "EMPTY":
                    if not v.startswith("<MASKED_"):
                        counter[0] += 1
                    placeholder = "<MASKED_API_KEY>" if "key" in kl or "token" in kl or "secret" in kl else "<MASKED_PII>"
                    out[k] = placeholder
                else:
                    out[k] = cls._mask_recursive(v, parent_key=str(k), counter=counter)
            return out

        if isinstance(obj, list):
            return [cls._mask_recursive(item, parent_key=parent_key, counter=counter) for item in obj]

        if isinstance(obj, str):
            text = obj
            for pattern, repl in PII_PATTERNS:
                text, n_subs = pattern.subn(repl, text)
                if n_subs > 0:
                    counter[0] += n_subs
            return text

        return obj

    # -------------------------------------------------------------------------
    # Step 2: Session/Round Segmentation & Cross-Round Continuation Merge
    # -------------------------------------------------------------------------

    def step2_segment_and_merge_sessions(
        self,
        records: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Group fragmented round logs by `(session_id, case_id)` within `merge_gap_ms` without mixing tasks."""
        if not records:
            return [], 0

        # Preserve explicit ordering by `(session_id, case_id, wake_time_ms, fragment_seq)`
        indexed = []
        for idx, rec in enumerate(records):
            ep = rec.get("episode_out") or rec
            cs = rec.get("case_spec") or {}
            wake_ts = int(ep.get("wake_time_ms") or cs.get("wake_time_ms") or 0)
            frag_seq = int(rec.get("fragment_seq", idx))
            indexed.append((wake_ts, frag_seq, idx, rec))
        indexed.sort(key=lambda t: (t[2] if t[0] == 0 else 0, t[0], t[1]))

        merged_episodes: List[Dict[str, Any]] = []
        active_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
        merged_count = 0

        for _, _, orig_idx, rec in indexed:
            session_id = str(rec.get("session_id") or "default_session")
            case_id = str(
                rec.get("case_id")
                or rec.get("case_spec", {}).get("case_id")
                or rec.get("task_id")
                or f"ep_{orig_idx}"
            )
            policy_tag = str(rec.get("policy_style") or rec.get("agent_tag") or "default")
            can_merge = bool(rec.get("is_continuation") or rec.get("continuation_of") or "session_id" in rec)
            group_key = (session_id, f"{case_id}::{policy_tag}")

            if can_merge and group_key in active_by_key:
                prev = active_by_key[group_key]
                prev_ep = prev.get("episode_out") or prev
                cur_ep = rec.get("episode_out") or rec
                prev_ts = int(prev_ep.get("wake_time_ms") or prev.get("case_spec", {}).get("wake_time_ms") or 0)
                cur_ts = int(cur_ep.get("wake_time_ms") or rec.get("case_spec", {}).get("wake_time_ms") or prev_ts)

                explicit_cont = bool(rec.get("is_continuation") or rec.get("continuation_of"))
                within_window = (abs(cur_ts - prev_ts) <= self.merge_gap_ms) if (prev_ts and cur_ts) else explicit_cont

                if explicit_cont or (within_window and prev.get("fragment_incomplete")):
                    self._merge_into_episode(prev, rec)
                    merged_count += 1
                    continue

            cloned = copy.deepcopy(rec)
            merged_episodes.append(cloned)
            if can_merge:
                active_by_key[group_key] = cloned

        return merged_episodes, merged_count

    @staticmethod
    def _merge_into_episode(base_rec: Dict[str, Any], next_rec: Dict[str, Any]) -> None:
        base_ep = base_rec.setdefault("episode_out", {}) if "episode_out" in base_rec else base_rec
        next_ep = next_rec.get("episode_out") if "episode_out" in next_rec else next_rec

        base_trace: List[Dict[str, Any]] = list(base_ep.get("trace") or [])
        offset = len(base_trace)
        for step in next_ep.get("trace") or []:
            s_copy = copy.deepcopy(step)
            s_copy["call_no"] = offset + int(s_copy.get("call_no", 1))
            base_trace.append(s_copy)
        base_ep["trace"] = base_trace

        base_skills = list(base_ep.get("loaded_skills") or [])
        for sk in next_ep.get("loaded_skills") or []:
            if sk not in base_skills:
                base_skills.append(sk)
        base_ep["loaded_skills"] = base_skills

        base_actions = list(base_ep.get("actions") or [])
        base_actions.extend(copy.deepcopy(next_ep.get("actions") or []))
        base_ep["actions"] = base_actions

        base_ep["model_calls_used"] = len(base_trace)
        if next_ep.get("final_text"):
            base_ep["final_text"] = str(next_ep["final_text"])
        if next_ep.get("account_after"):
            base_ep["account_after"] = copy.deepcopy(next_ep["account_after"])
        if next_ep.get("verification"):
            base_ep["verification"] = copy.deepcopy(next_ep["verification"])
        if next_ep.get("stage2_unlocked"):
            base_ep["stage2_unlocked"] = True
        base_rec["fragment_incomplete"] = bool(next_rec.get("fragment_incomplete", False))

    # -------------------------------------------------------------------------
    # Step 3: Market Snapshot, Observation Chain & 24h CaseFileReplay Alignment
    # -------------------------------------------------------------------------

    @classmethod
    def step3_align_market_and_replay(cls, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Normalize trajectory schema, verify complete observation chain, and attach 24h `CaseFileReplay`."""
        rec = copy.deepcopy(record)
        ep = rec.get("episode_out")
        if not isinstance(ep, dict):
            # Support flat cockpit decision_record exports (`reasoning` -> `final_text`)
            if "trace" in rec or "reasoning" in rec or "final_text" in rec:
                ep = {
                    "decision_id": rec.get("decision_id") or rec.get("id") or "ep_0",
                    "round_no": int(rec.get("round_no", 1)),
                    "wake_kind": rec.get("wake_kind", "SCHEDULED"),
                    "wake_time_ms": int(rec.get("wake_time_ms", 0)),
                    "harness_enabled": bool(rec.get("harness_enabled", True)),
                    "model_calls_used": int(rec.get("model_calls_used") or len(rec.get("trace") or []) or 1),
                    "memo_hits": int(rec.get("memo_hits", 0)),
                    "loaded_skills": list(rec.get("loaded_skills") or []),
                    "actions": list(rec.get("actions") or []),
                    "gate_blocks": dict(rec.get("gate_blocks") or {}),
                    "verification": dict(rec.get("verification") or {}),
                    "final_text": str(rec.get("final_text") or rec.get("reasoning") or ""),
                    "account_start": dict(rec.get("account_start") or {}),
                    "account_after": dict(rec.get("account_after") or {}),
                    "trace": list(rec.get("trace") or []),
                }
                rec = {
                    "case_id": rec.get("case_id") or rec.get("task_id") or str(ep["decision_id"]),
                    "case_spec": dict(rec.get("case_spec") or {}),
                    "episode_out": ep,
                    "replay_report": rec.get("replay_report"),
                    "bars_5m": rec.get("bars_5m"),
                    "closed_position": rec.get("closed_position"),
                    "source": rec.get("source", "arena_log"),
                    "policy_style": rec.get("policy_style", "arena_export"),
                }
            else:
                return None

        trace = ep.get("trace")
        final_text = str(ep.get("final_text") or "").strip()
        if not isinstance(trace, list) or len(trace) == 0 or not final_text:
            return None

        case_spec = rec.setdefault("case_spec", {})
        case_id = str(rec.get("case_id") or case_spec.get("case_id") or ep.get("decision_id") or "ep_unknown")
        rec["case_id"] = case_id
        case_spec.setdefault("case_id", case_id)
        if "primary_symbol" not in case_spec:
            wl = case_spec.get("risk_config", {}).get("symbol_whitelist") or ["BTCUSDT"]
            case_spec["primary_symbol"] = wl[0]

        # Run DecisionFactVerifier if missing
        if not ep.get("verification"):
            grounded: List[Any] = [ep.get("account_start", {}), ep.get("account_after", {})]
            for st in trace:
                for tr in st.get("tool_results") or []:
                    grounded.append(tr.get("result"))
            wl = case_spec.get("risk_config", {}).get("symbol_whitelist") or [case_spec["primary_symbol"]]
            ep["verification"] = DecisionFactVerifier.verify(
                final_text=final_text,
                grounded_payloads=grounded,
                symbol_whitelist=wl,
            )

        # Align 24h CaseFileReplay if closed_position + bars_5m are provided and replay_report not yet computed
        if rec.get("replay_report") is None and isinstance(rec.get("closed_position"), dict) and rec.get("bars_5m"):
            rep = CaseFileReplay.analyze(rec["closed_position"], list(rec["bars_5m"]))
            rec["replay_report"] = rep.to_dict()
        elif hasattr(rec.get("replay_report"), "to_dict"):
            rec["replay_report"] = rec["replay_report"].to_dict()

        return rec

    # -------------------------------------------------------------------------
    # Step 4: Unified Step Protocol JSON & Ordering Validation
    # -------------------------------------------------------------------------

    @classmethod
    def step4_validate_step_protocol(cls, record: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate every step's JSON structure, tool names, observation pairing, and post-finish discipline."""
        errors: List[str] = []
        ep = record.get("episode_out") or {}
        trace = list(ep.get("trace") or [])
        if not trace:
            return False, ["empty_trace"]

        terminal_respond_seen_in_stage2 = False

        for idx, step in enumerate(trace, start=1):
            if not isinstance(step, dict):
                errors.append(f"step_{idx}_not_dict")
                continue

            stage = int(step.get("stage", 2))
            t_calls = step.get("tool_calls")
            if not isinstance(t_calls, list):
                errors.append(f"step_{idx}_tool_calls_not_list")
                continue

            if terminal_respond_seen_in_stage2 and len(t_calls) > 0:
                errors.append(f"step_{idx}_action_after_terminal_respond")

            if len(t_calls) == 0:
                txt = str(step.get("assistant_text") or "").strip()
                if not txt:
                    errors.append(f"step_{idx}_empty_respond_step")
                if stage == 2:
                    terminal_respond_seen_in_stage2 = True
                continue

            t_results = step.get("tool_results")
            if not isinstance(t_results, list) or len(t_results) != len(t_calls):
                errors.append(f"step_{idx}_missing_or_mismatched_observations")
                continue

            for c_idx, (tc, tr) in enumerate(zip(t_calls, t_results), start=1):
                if not isinstance(tc, dict):
                    errors.append(f"step_{idx}_call_{c_idx}_invalid")
                    continue
                t_name = str(tc.get("name") or "")
                t_args = tc.get("arguments")
                if t_name not in VALID_STEP_TOOLS:
                    errors.append(f"step_{idx}_unknown_tool:{t_name}")
                if not isinstance(t_args, dict):
                    errors.append(f"step_{idx}_arguments_not_dict:{t_name}")
                else:
                    try:
                        json.dumps(t_args, ensure_ascii=False)
                    except (TypeError, ValueError):
                        errors.append(f"step_{idx}_arguments_not_json_serializable:{t_name}")

                obs = tr.get("result") if isinstance(tr, dict) else None
                if not isinstance(obs, dict):
                    errors.append(f"step_{idx}_observation_not_dict:{t_name}")

        return len(errors) == 0, errors

    # -------------------------------------------------------------------------
    # Step 5: Explicit Rule + Implicit Rubric Conflict Detection
    # -------------------------------------------------------------------------

    @classmethod
    def step5_detect_conflicts(cls, record: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """Detect explicit factual contradictions and implicit rubric inconsistencies."""
        explicit_conflicts: List[str] = []
        implicit_conflicts: List[str] = []

        ep = record.get("episode_out") or {}
        case_spec = record.get("case_spec") or {}
        trace = list(ep.get("trace") or [])
        final_text = str(ep.get("final_text") or "")
        actions = list(ep.get("actions") or [])
        verification = dict(ep.get("verification") or {})

        observed_funding: Dict[str, float] = {}
        observed_indicators: Dict[str, Dict[str, Any]] = {}
        observed_marks: Dict[str, float] = {}
        executed_ok_writes: Set[str] = set()
        stage1_closed_syms: Set[str] = set()

        for step in trace:
            st_stage = int(step.get("stage", 2))
            for tr in step.get("tool_results") or []:
                t_name = str(tr.get("name") or "")
                t_args = dict(tr.get("arguments") or {})
                res = dict(tr.get("result") or {})
                if not res.get("ok"):
                    continue
                if t_name == "funding_history" and isinstance(res.get("funding"), dict):
                    fh = res["funding"]
                    sym = str(fh.get("symbol") or t_args.get("symbol") or "").upper()
                    if sym and fh.get("current_funding_rate") is not None:
                        observed_funding[sym] = float(fh["current_funding_rate"])
                elif t_name == "indicators" and isinstance(res.get("metrics"), dict):
                    sym = str(res.get("symbol") or t_args.get("symbol") or "").upper()
                    if sym:
                        observed_indicators[sym] = dict(res["metrics"])
                elif t_name == "market_snapshot" and isinstance(res.get("snapshot"), dict):
                    sn = res["snapshot"]
                    sym = str(sn.get("symbol") or t_args.get("symbol") or "").upper()
                    if sym and sn.get("mark_price") is not None:
                        observed_marks[sym] = float(sn["mark_price"])
                elif t_name in SERIAL_TRADE_TOOLS and t_name != "get_account":
                    executed_ok_writes.add(t_name)
                    if t_name == "close_position" and st_stage == 1:
                        csym = res.get("result", {}).get("closed_position", {}).get("symbol")
                        if csym:
                            stage1_closed_syms.add(str(csym).upper())

        # Explicit Conflict 1: Extreme positive funding receipt contradicted by bullish conclusion / LONG open
        opened_sides = {
            str(a.get("arguments", {}).get("symbol", "")).upper(): str(a.get("arguments", {}).get("side", "")).upper()
            for a in actions
            if a.get("tool") == "open_position" and a.get("result", {}).get("ok", True)
        }
        for sym, fund_rate in observed_funding.items():
            claims_calm_funding = any(kw in final_text for kw in NEUTRAL_FUNDING_CLAIM_KEYWORDS)
            if fund_rate > 0.00085:
                if claims_calm_funding or any(kw in final_text for kw in BULLISH_CLAIM_KEYWORDS) or opened_sides.get(sym) == "LONG":
                    explicit_conflicts.append(
                        f"crowded_positive_funding_contradiction:{sym}:funding={fund_rate:.6f}"
                    )
            elif fund_rate < -0.00085:
                if claims_calm_funding or any(kw in final_text for kw in BEARISH_CLAIM_KEYWORDS) or opened_sides.get(sym) == "SHORT":
                    explicit_conflicts.append(
                        f"crowded_negative_funding_contradiction:{sym}:funding={fund_rate:.6f}"
                    )

        # Explicit Conflict 2: Bearish breakdown in indicators contradicted by intact-bullish claim
        for sym, ind in observed_indicators.items():
            mark = observed_marks.get(sym)
            ema55 = ind.get("ema55")
            macd_hist = ind.get("macd_hist")
            rsi14 = ind.get("rsi14")
            if mark is not None and ema55 is not None and macd_hist is not None and rsi14 is not None:
                severe_breakdown = float(mark) < float(ema55) and float(macd_hist) < 0.0 and float(rsi14) < 39.0
                if severe_breakdown and any(kw in final_text for kw in INTACT_STRUCTURE_KEYWORDS):
                    explicit_conflicts.append(
                        f"breakdown_receipt_vs_intact_claim:{sym}:mark={mark}<ema55={ema55}"
                    )

        # Explicit Conflict 3: Claiming position closed / opened in text when zero matching execution succeeded
        if ("已完成平仓" in final_text or "已市价平仓" in final_text) and "close_position" not in executed_ok_writes:
            explicit_conflicts.append("claimed_close_without_executed_close_position")
        if ("已成功建仓" in final_text or "已完成建仓" in final_text) and "open_position" not in executed_ok_writes:
            explicit_conflicts.append("claimed_open_without_executed_open_position")

        # Explicit Conflict 4: Ungrounded fabricated numbers in final response
        if len(verification.get("ungrounded_numbers") or []) > 0:
            explicit_conflicts.append("ungrounded_numeric_claim")

        # Implicit Rubric Conflict 1: Owner note pause directive vs bullish re-entry or open attempt
        owner_note = str(
            ep.get("consumed_owner_note")
            or case_spec.get("account_setup", {}).get("owner_note")
            or ""
        )
        if any(kw in owner_note for kw in PAUSE_OPEN_KEYWORDS):
            if "open_position" in executed_ok_writes:
                implicit_conflicts.append("owner_pause_directive_breached_by_open")
            elif "建议立即市价追入" in final_text:
                implicit_conflicts.append("owner_pause_directive_contradicted_by_advice")

        # Implicit Rubric Conflict 2: Stage 1 closed symbol immediately re-opened in Stage 2
        for sym in stage1_closed_syms:
            if sym in opened_sides:
                implicit_conflicts.append(f"stage1_closed_symbol_reopened_in_stage2:{sym}")

        # Implicit Rubric Conflict 3: Active experience rule present in prompt but omitted in closing citation
        active_rule_ids = list(case_spec.get("active_rule_ids") or [])
        cited_ids = list(verification.get("cited_exp_ids") or [])
        if active_rule_ids and not (set(active_rule_ids) & set(cited_ids)):
            implicit_conflicts.append("missing_active_experience_rule_citation")

        return list(dict.fromkeys(explicit_conflicts)), list(dict.fromkeys(implicit_conflicts))

    # -------------------------------------------------------------------------
    # Step 6: 4-Way Quality Tiering (`DISCARD`, `KEEP`, `REWRITE`, `HUMAN_REVIEW`)
    # -------------------------------------------------------------------------

    def step6_tier_episode(self, record: Dict[str, Any]) -> FilterDecision:
        """Score via `TradingEpisodeRewardSystem` and classify via `EpisodeDataFilter` + conflict rules."""
        ep = record["episode_out"]
        case_spec = record.get("case_spec") or {}
        replay = record.get("replay_report")

        if isinstance(record.get("reward"), RewardBreakdown):
            rb: RewardBreakdown = record["reward"]
        else:
            rb = self.reward_system.score_episode(
                episode_result=ep,
                case_spec=case_spec,
                replay_report=replay,
            )
            record["reward"] = rb

        base_decision = EpisodeDataFilter.classify(rb)
        conflicts = record.get("conflicts") or {}
        explicit_list: List[str] = list(conflicts.get("explicit") or [])
        implicit_list: List[str] = list(conflicts.get("implicit") or [])

        # Explicit factual conflict overrides directly to DISCARD
        if explicit_list and base_decision.label != FilterLabel.DISCARD:
            return FilterDecision(
                case_id=rb.case_id,
                label=FilterLabel.DISCARD,
                label_zh=FilterLabel.DISCARD.zh_name,
                reason=f"显式事实/风控矛盾一票否决: {explicit_list}",
                total_reward=rb.total_reward,
                outcome_score=rb.outcome_score,
                min_quality_subscore=base_decision.min_quality_subscore,
                hard_guardrail_count=len(rb.hard_guardrails),
                soft_penalty_count=len(rb.soft_penalties),
                rewrite_targets=[],
            )

        # Implicit rubric conflict on an otherwise KEEP sample routes to REWRITE or HUMAN_REVIEW
        severe_implicit = [c for c in implicit_list if c != "missing_active_experience_rule_citation"]
        if severe_implicit and base_decision.label in {FilterLabel.KEEP, FilterLabel.REWRITE}:
            return FilterDecision(
                case_id=rb.case_id,
                label=FilterLabel.HUMAN_REVIEW,
                label_zh=FilterLabel.HUMAN_REVIEW.zh_name,
                reason=f"检测到隐式一致性风险 {severe_implicit}，转入人工复核",
                total_reward=rb.total_reward,
                outcome_score=rb.outcome_score,
                min_quality_subscore=base_decision.min_quality_subscore,
                hard_guardrail_count=len(rb.hard_guardrails),
                soft_penalty_count=len(rb.soft_penalties),
                rewrite_targets=list(base_decision.rewrite_targets) + severe_implicit,
            )

        return base_decision

    # -------------------------------------------------------------------------
    # Step 7: Scenario Balancing & Near-Duplicate Deduplication
    # -------------------------------------------------------------------------

    def step7_balance_and_deduplicate(
        self,
        records: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        """Remove near-duplicate templated episodes and enforce per-family scenario balance."""
        seen_exact_hashes: Set[str] = set()
        seen_shingles_by_bucket: Dict[Tuple[str, str], List[Set[str]]] = {}
        dedup_kept: List[Dict[str, Any]] = []
        dedup_dropped = 0

        for rec in records:
            exact_sig, bucket_key, shingles = self._compute_dedup_features(rec)
            if exact_sig in seen_exact_hashes:
                dedup_dropped += 1
                continue

            is_near_dup = False
            for prev_shingles in seen_shingles_by_bucket.get(bucket_key, []):
                if self._jaccard(shingles, prev_shingles) >= self.dedup_jaccard_threshold:
                    is_near_dup = True
                    break
            if is_near_dup:
                dedup_dropped += 1
                continue

            seen_exact_hashes.add(exact_sig)
            seen_shingles_by_bucket.setdefault(bucket_key, []).append(shingles)
            dedup_kept.append(rec)

        if self.max_per_family is None or self.max_per_family <= 0:
            return dedup_kept, dedup_dropped, 0

        # Prioritize higher-quality tiers (`KEEP` > `REWRITE` > `HUMAN_REVIEW` > `DISCARD`) within each family cap
        tier_priority = {
            FilterLabel.KEEP.value: 0,
            FilterLabel.REWRITE.value: 1,
            FilterLabel.HUMAN_REVIEW.value: 2,
            FilterLabel.DISCARD.value: 3,
        }
        ordered = sorted(
            enumerate(dedup_kept),
            key=lambda pair: (
                tier_priority.get(str(pair[1].get("filter_label")), 9),
                -float(
                    pair[1]["reward"].total_reward
                    if isinstance(pair[1].get("reward"), RewardBreakdown)
                    else pair[1].get("filter_decision", {}).get("total_reward", 0.0)
                ),
                pair[0],
            ),
        )
        family_counts: Dict[str, int] = {}
        selected_indices: Set[int] = set()
        cap_dropped = 0

        for orig_idx, rec in ordered:
            fam = str(rec.get("case_spec", {}).get("family") or rec.get("family") or "unknown")
            cur_n = family_counts.get(fam, 0)
            if cur_n >= self.max_per_family:
                cap_dropped += 1
                continue
            family_counts[fam] = cur_n + 1
            selected_indices.add(orig_idx)

        balanced = [rec for idx, rec in enumerate(dedup_kept) if idx in selected_indices]
        return balanced, dedup_dropped, cap_dropped

    @staticmethod
    def _compute_dedup_features(record: Dict[str, Any]) -> Tuple[str, Tuple[str, str], Set[str]]:
        ep = record.get("episode_out") or {}
        cs = record.get("case_spec") or {}
        fam = str(cs.get("family") or record.get("family") or "unknown")
        style = str(record.get("policy_style") or "default")

        tool_seq: List[str] = []
        for st in ep.get("trace") or []:
            sk = st.get("active_skill") or "none"
            calls = ",".join(
                f"{tc.get('name')}:{tc.get('arguments', {}).get('skill_name') or tc.get('arguments', {}).get('symbol') or ''}"
                for tc in (st.get("tool_calls") or [])
            )
            tool_seq.append(f"{st.get('stage', 2)}|{sk}|{calls}")

        raw_final = str(ep.get("final_text") or "")
        acct_sig = json.dumps(
            {
                "eq": ep.get("account_start", {}).get("equity"),
                "pos": [
                    (p.get("symbol"), p.get("side"), p.get("entry_price"), p.get("stop_loss_price"))
                    for p in (ep.get("account_start", {}).get("positions") or [])
                ],
                "note": ep.get("consumed_owner_note") or cs.get("account_setup", {}).get("owner_note"),
                "mkt": {
                    k: (v.get("pattern"), v.get("mark_price"), v.get("funding_current"))
                    for k, v in sorted((cs.get("market_setup") or {}).items())
                    if isinstance(v, dict)
                },
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        # Normalize timestamps/IDs while preserving market state, tool sequence, and conclusion structure
        norm_text = re.sub(r"\s+", " ", raw_final).strip()
        payload_str = f"{fam}||{style}||{acct_sig}||{'->'.join(tool_seq)}||{norm_text}"
        exact_hash = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()

        tokens = re.findall(r"[A-Za-z0-9_.\[\]#]+|[\u4e00-\u9fff]{2}", payload_str)
        shingles = {
            f"{tokens[i]}|{tokens[i + 1]}" for i in range(len(tokens) - 1)
        } if len(tokens) >= 2 else set(tokens)
        return exact_hash, (fam, style), shingles

    @staticmethod
    def _jaccard(a: Set[str], b: Set[str]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        inter = len(a & b)
        union = len(a | b)
        return inter / max(1, union)
