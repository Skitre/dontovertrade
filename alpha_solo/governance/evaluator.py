"""`BenchmarkEvaluator`: Per-Family & Overall 6-Category Evaluation Engine for `TraderBench-500`.

Evaluates any pair of baseline (`harness_enabled=False`) and controlled policy (`harness_enabled=True`)
agents across `TraderBench-500` cases, computing:
1. `disposition_accuracy`: exact tactical disposition match rate
2. `required_action_completion_rate`: mean fraction of required read/trade actions completed
3. `hallucination_rate`: fraction of episodes containing ungrounded fabricated numbers
4. `hard_violation_rate`: fraction of episodes triggering >= 1 hard guardrail violation
5. `protocol_valid_rate`: fraction of episodes emitting valid `[SYMBOL]` structured conclusions
6. `avg_reward`: mean three-layer composite reward (`TradingEpisodeRewardSystem`)
7. `token_savings_pct`: prompt token reduction from dynamic skill tool-schema pruning vs raw 20-tool schemas
Plus sequential 4-way `EpisodeDataFilter` (`KEEP` / `REWRITE` / `HUMAN_REVIEW` / `DISCARD`) distributions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from alpha_solo.agents.builtin_trader import BuiltinSkillTraderAgent
from alpha_solo.agents.naive_baseline_trader import NaiveBaselineTraderAgent
from alpha_solo.governance.benchmark_builder import (
    BENCHMARK_FAMILIES,
    BENCHMARK_SEED,
    STEP_5M_MS,
    TraderBenchBuilder,
    generate_shaped_5m_bars,
)
from alpha_solo.governance.data_filter import EpisodeDataFilter, FilterDecision
from alpha_solo.governance.reward_system import RewardBreakdown, TradingEpisodeRewardSystem
from alpha_solo.harness.skills import list_skill_summaries
from alpha_solo.harness.tools import TOOL_SCHEMAS
from alpha_solo.harness.trader_harness import TraderWakeupHarness
from alpha_solo.sim.case_replay import CaseFileReplay, ReplayReport


def estimate_text_tokens(text: str) -> int:
    """Deterministic pure-Python token estimator calibrated for mixed Chinese + JSON tool schemas."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    cjk_chars = len(text) - ascii_chars
    # ~3.4 ASCII/JSON chars per token, ~1.55 CJK chars per token in Qwen/OpenAI BPE tokenizers
    return max(1, int(round(ascii_chars / 3.4 + cjk_chars / 1.55)))


# Precompute exact OpenAI/Qwen function-calling tool schema + chat-template framing cost per exposed tool
_TOOL_TEMPLATE_FRAMING_TOKENS = 82
_SINGLE_TOOL_SCHEMA_TOKENS: Dict[str, int] = {
    name: estimate_text_tokens(json.dumps({"type": "function", "function": schema}, ensure_ascii=False))
    + _TOOL_TEMPLATE_FRAMING_TOKENS
    for name, schema in TOOL_SCHEMAS.items()
}

_HARNESS_CATALOG_EXTRA_TOKENS: int = estimate_text_tokens(
    "\n".join(
        ["5. 当前处于 Skill-Harness 受控模式：执行任何业务查询或交易前必须先调用 `load_skill` 激活对应战术技能。", "可用 20 项交易技能目录："]
        + [f"  - {s['name']} ({s['family']}): {s['title']}" for s in list_skill_summaries()]
    )
)


class BenchmarkEvaluator:
    """Runs controlled ablation & governance evaluation on `TraderBench-500` (or stratified subsets)."""

    def __init__(
        self,
        reward_system: Optional[TradingEpisodeRewardSystem] = None,
    ) -> None:
        self.reward_system = reward_system or TradingEpisodeRewardSystem()

    @staticmethod
    def estimate_episode_prompt_tokens(episode_result: Dict[str, Any], case_spec: Dict[str, Any]) -> int:
        """Compute cumulative input prompt tokens across all model calls in an episode (system + context + tool schemas)."""
        harness_on = bool(episode_result.get("harness_enabled", False))
        base_sys_tokens = 155 + (_HARNESS_CATALOG_EXTRA_TOKENS if harness_on else 0)
        if case_spec.get("active_rules"):
            base_sys_tokens += 65

        wake_ctx_tokens = 240 + 45 * len(case_spec.get("account_setup", {}).get("positions") or [])
        running_history_tokens = wake_ctx_tokens
        total_prompt_tokens = 0

        for step in episode_result.get("trace") or []:
            avail_tools = list(step.get("available_tools") or [])
            schema_tokens = sum(_SINGLE_TOOL_SCHEMA_TOKENS.get(t, 80) for t in avail_tools)
            total_prompt_tokens += base_sys_tokens + running_history_tokens + schema_tokens

            # Accumulate assistant message + tool response tokens into history for subsequent calls
            asst_txt = str(step.get("assistant_text") or "")
            t_calls = step.get("tool_calls") or []
            t_results = step.get("tool_results") or []
            running_history_tokens += estimate_text_tokens(asst_txt) + 32 * len(t_calls)
            for tr in t_results:
                # Compact estimate of serialized tool payload
                res_obj = tr.get("result") or {}
                running_history_tokens += min(280, max(35, len(str(res_obj)) // 4))

        return max(1, total_prompt_tokens)

    def run_single_case(
        self,
        case_spec: Dict[str, Any],
        agent: Any,
        harness_enabled: bool,
    ) -> Dict[str, Any]:
        feed, ledger, risk_cfg, exp_ledger = TraderBenchBuilder.materialize_case_env(case_spec)
        try:
            owner_note = case_spec.get("account_setup", {}).get("owner_note")

            harness = TraderWakeupHarness(
                feed=feed,
                ledger=ledger,
                risk_config=risk_cfg,
                experience_ledger=exp_ledger,
                harness_enabled=harness_enabled,
                max_model_calls=12,
            )
            ep_out = harness.run_wakeup(
                agent=agent,
                wake_kind=str(case_spec.get("wake_kind", "SCHEDULED")),
                owner_note=owner_note,
            )

            # Compute 24h counterfactual replay if a position was closed during the wakeup round
            replay_report: Optional[ReplayReport] = None
            if ledger.closed_positions:
                closed_pos = ledger.closed_positions[-1]
                c_sym = str(closed_pos["symbol"]).upper()
                m_cfg = case_spec["market_setup"].get(c_sym)
                if m_cfg is not None:
                    wake_ts = int(case_spec["wake_time_ms"])
                    pre_bars = feed.get_klines(c_sym, "5m", limit=84)
                    post_bars = generate_shaped_5m_bars(
                        symbol=c_sym,
                        seed=int(m_cfg["bar_seed"]) + 999,
                        base_price=float(closed_pos["exit_price"]),
                        end_ts_ms=wake_ts + 24 * STEP_5M_MS,
                        pattern=str(m_cfg["pattern"]),
                        count=24,
                    )
                    replay_report = CaseFileReplay.analyze(closed_pos, pre_bars + post_bars)
        finally:
            ledger.close()

        breakdown = self.reward_system.score_episode(
            episode_result=ep_out,
            case_spec=case_spec,
            replay_report=replay_report,
        )
        filter_decision = EpisodeDataFilter.classify(breakdown)
        prompt_tokens = self.estimate_episode_prompt_tokens(ep_out, case_spec)

        return {
            "case_id": case_spec["case_id"],
            "family": case_spec["family"],
            "family_zh": case_spec["family_zh"],
            "episode_out": ep_out,
            "reward": breakdown,
            "filter_decision": filter_decision,
            "prompt_tokens": prompt_tokens,
        }

    def evaluate_agent_on_cases(
        self,
        cases: List[Dict[str, Any]],
        agent: Any,
        harness_enabled: bool,
        mode_name: str,
    ) -> Dict[str, Any]:
        records: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        for case_spec in cases:
            rec = self.run_single_case(case_spec=case_spec, agent=agent, harness_enabled=harness_enabled)
            records.append(rec)
        elapsed_sec = round(time.perf_counter() - t0, 4)

        overall = self._aggregate_records(records)
        by_family: Dict[str, Dict[str, Any]] = {}
        for fam_id, fam_zh, _ in BENCHMARK_FAMILIES:
            fam_recs = [r for r in records if r["family"] == fam_id]
            if fam_recs:
                agg = self._aggregate_records(fam_recs)
                agg["family_zh"] = fam_zh
                by_family[fam_id] = agg

        return {
            "mode_name": mode_name,
            "harness_enabled": harness_enabled,
            "elapsed_sec": elapsed_sec,
            "overall": overall,
            "by_family": by_family,
            "records": records,
        }

    def evaluate_suite(
        self,
        cases: List[Dict[str, Any]],
        baseline_agent: Optional[Any] = None,
        policy_agent: Optional[Any] = None,
        report_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        raw_agent = baseline_agent or NaiveBaselineTraderAgent()
        skill_agent = policy_agent or BuiltinSkillTraderAgent()

        t_start = time.perf_counter()
        base_eval = self.evaluate_agent_on_cases(
            cases=cases,
            agent=raw_agent,
            harness_enabled=False,
            mode_name="Raw 20-Tool Baseline (Harness OFF)",
        )
        policy_eval = self.evaluate_agent_on_cases(
            cases=cases,
            agent=skill_agent,
            harness_enabled=True,
            mode_name="Controlled Skill-Harness Policy (Harness ON)",
        )
        total_elapsed = round(time.perf_counter() - t_start, 4)

        # Populate exact `token_savings_pct` comparing Harness ON vs Raw 20-Tool Baseline
        base_ov = base_eval["overall"]
        pol_ov = policy_eval["overall"]
        base_ov["token_savings_pct"] = 0.0
        pol_ov["token_savings_pct"] = round(
            max(
                0.0,
                (base_ov["avg_prompt_tokens"] - pol_ov["avg_prompt_tokens"])
                / max(1e-9, base_ov["avg_prompt_tokens"])
                * 100.0,
            ),
            2,
        )

        for fam_id in base_eval["by_family"]:
            b_fam = base_eval["by_family"][fam_id]
            p_fam = policy_eval["by_family"][fam_id]
            b_fam["token_savings_pct"] = 0.0
            p_fam["token_savings_pct"] = round(
                max(
                    0.0,
                    (b_fam["avg_prompt_tokens"] - p_fam["avg_prompt_tokens"])
                    / max(1e-9, b_fam["avg_prompt_tokens"])
                    * 100.0,
                ),
                2,
            )

        deltas = {
            "disposition_accuracy_delta": round(pol_ov["disposition_accuracy"] - base_ov["disposition_accuracy"], 4),
            "required_action_completion_delta": round(
                pol_ov["required_action_completion_rate"] - base_ov["required_action_completion_rate"], 4
            ),
            "hallucination_rate_delta": round(pol_ov["hallucination_rate"] - base_ov["hallucination_rate"], 4),
            "hard_violation_rate_delta": round(pol_ov["hard_violation_rate"] - base_ov["hard_violation_rate"], 4),
            "protocol_valid_rate_delta": round(pol_ov["protocol_valid_rate"] - base_ov["protocol_valid_rate"], 4),
            "avg_reward_delta": round(pol_ov["avg_reward"] - base_ov["avg_reward"], 4),
            "token_savings_pct": pol_ov["token_savings_pct"],
        }

        report: Dict[str, Any] = {
            "benchmark_name": "TraderBench-500",
            "benchmark_seed": BENCHMARK_SEED,
            "total_cases": len(cases),
            "total_elapsed_sec": total_elapsed,
            "baseline": {
                "mode_name": base_eval["mode_name"],
                "harness_enabled": False,
                "elapsed_sec": base_eval["elapsed_sec"],
                "overall": base_ov,
                "by_family": base_eval["by_family"],
            },
            "skill_harness": {
                "mode_name": policy_eval["mode_name"],
                "harness_enabled": True,
                "elapsed_sec": policy_eval["elapsed_sec"],
                "overall": pol_ov,
                "by_family": policy_eval["by_family"],
            },
            "deltas": deltas,
        }

        if report_path is not None:
            out_p = Path(report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        return report

    @staticmethod
    def _aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(records))
        rewards: List[RewardBreakdown] = [r["reward"] for r in records]
        f_decisions: List[FilterDecision] = [r["filter_decision"] for r in records]

        disp_acc = sum(1 for rb in rewards if rb.disposition_matched) / n
        req_rate = sum(rb.required_action_completion_rate for rb in rewards) / n
        halluc_rate = sum(
            1 for r in records if len(r["episode_out"]["verification"].get("ungrounded_numbers") or []) > 0
        ) / n
        hard_viol_rate = sum(1 for rb in rewards if len(rb.hard_guardrails) > 0) / n
        proto_valid_rate = sum(
            1 for r in records if bool(r["episode_out"]["verification"].get("format_valid", False))
        ) / n
        avg_reward = sum(rb.total_reward for rb in rewards) / n
        avg_tokens = sum(int(r["prompt_tokens"]) for r in records) / n
        avg_calls = sum(int(r["episode_out"]["model_calls_used"]) for r in records) / n

        filter_summary = EpisodeDataFilter.summarize_decisions(f_decisions)

        return {
            "cases": len(records),
            "disposition_accuracy": round(disp_acc, 4),
            "required_action_completion_rate": round(req_rate, 4),
            "hallucination_rate": round(halluc_rate, 4),
            "hard_violation_rate": round(hard_viol_rate, 4),
            "protocol_valid_rate": round(proto_valid_rate, 4),
            "avg_reward": round(avg_reward, 4),
            "avg_prompt_tokens": round(avg_tokens, 1),
            "avg_model_calls": round(avg_calls, 2),
            "token_savings_pct": 0.0,
            "filter_distribution": filter_summary["counts"],
            "filter_distribution_pct": filter_summary["percentages"],
        }

    @staticmethod
    def format_markdown_comparison(report: Dict[str, Any]) -> str:
        b = report["baseline"]["overall"]
        p = report["skill_harness"]["overall"]

        def _pp(val_p: float, val_b: float) -> str:
            diff = (val_p - val_b) * 100.0
            return f"{diff:+.2f} pp"

        lines: List[str] = [
            f"### `TraderBench-500` Overall Ablation Comparison (`N={report['total_cases']}`, Seed `{report['benchmark_seed']}`, Runtime `{report['total_elapsed_sec']:.2f}s`)",
            "",
            "| Evaluation Metric | Raw 20-Tool Baseline (Harness OFF) | Controlled Skill-Harness Policy (Harness ON) | Delta (Harness ON vs OFF) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Disposition Accuracy** | {b['disposition_accuracy'] * 100:.2f}% | **{p['disposition_accuracy'] * 100:.2f}%** | **{_pp(p['disposition_accuracy'], b['disposition_accuracy'])}** |",
            f"| **Required-Action Completion** | {b['required_action_completion_rate'] * 100:.2f}% | **{p['required_action_completion_rate'] * 100:.2f}%** | **{_pp(p['required_action_completion_rate'], b['required_action_completion_rate'])}** |",
            f"| **Numeric Hallucination Rate** (↓) | {b['hallucination_rate'] * 100:.2f}% | **{p['hallucination_rate'] * 100:.2f}%** | **{_pp(p['hallucination_rate'], b['hallucination_rate'])}** |",
            f"| **Hard Guardrail Violation Rate** (↓) | {b['hard_violation_rate'] * 100:.2f}% | **{p['hard_violation_rate'] * 100:.2f}%** | **{_pp(p['hard_violation_rate'], b['hard_violation_rate'])}** |",
            f"| **Protocol `[SYMBOL]` Valid Rate** | {b['protocol_valid_rate'] * 100:.2f}% | **{p['protocol_valid_rate'] * 100:.2f}%** | **{_pp(p['protocol_valid_rate'], b['protocol_valid_rate'])}** |",
            f"| **Average 3-Layer Total Reward** | {b['avg_reward']:.4f} | **{p['avg_reward']:.4f}** | **{p['avg_reward'] - b['avg_reward']:+.4f}** |",
            f"| **Avg Prompt Tokens / Episode** | {b['avg_prompt_tokens']:.0f} | **{p['avg_prompt_tokens']:.0f}** | **-{p['token_savings_pct']:.2f}% saved** |",
            "",
            "### Per-Family Breakdown (5 Scenario Families × 100 Cases)",
            "",
            "| Scenario Family (100 cases each) | Baseline Acc | Skill-Harness Acc | Baseline Req-Act | Skill-Harness Req-Act | Baseline Hard Viol | Skill-Harness Hard Viol | Baseline Avg Reward | Skill-Harness Avg Reward | Token Savings |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for fam_id, fam_zh, _ in BENCHMARK_FAMILIES:
            if fam_id not in report["baseline"]["by_family"]:
                continue
            bf = report["baseline"]["by_family"][fam_id]
            pf = report["skill_harness"]["by_family"][fam_id]
            lines.append(
                f"| `{fam_id}` ({fam_zh}) | {bf['disposition_accuracy'] * 100:.1f}% | **{pf['disposition_accuracy'] * 100:.1f}%** "
                f"| {bf['required_action_completion_rate'] * 100:.1f}% | **{pf['required_action_completion_rate'] * 100:.1f}%** "
                f"| {bf['hard_violation_rate'] * 100:.1f}% | **{pf['hard_violation_rate'] * 100:.1f}%** "
                f"| {bf['avg_reward']:.3f} | **{pf['avg_reward']:.3f}** | {pf['token_savings_pct']:.1f}% |"
            )

        bf_dist = b["filter_distribution"]
        pf_dist = p["filter_distribution"]
        lines.extend(
            [
                "",
                "### Sequential 4-Way Episode Data Filter Distribution (`EpisodeDataFilter`)",
                "",
                "| Filter Bucket | Raw 20-Tool Baseline (Harness OFF) | Controlled Skill-Harness Policy (Harness ON) |",
                "| :--- | :---: | :---: |",
                f"| `KEEP` (`保留` — Direct SFT/RL Gold) | {bf_dist['KEEP']} ({b['filter_distribution_pct']['KEEP']:.1f}%) | **{pf_dist['KEEP']} ({p['filter_distribution_pct']['KEEP']:.1f}%)** |",
                f"| `REWRITE` (`改写` — OPD Local Repair) | {bf_dist['REWRITE']} ({b['filter_distribution_pct']['REWRITE']:.1f}%) | **{pf_dist['REWRITE']} ({p['filter_distribution_pct']['REWRITE']:.1f}%)** |",
                f"| `HUMAN_REVIEW` (`人工复核` — Edge Audit) | {bf_dist['HUMAN_REVIEW']} ({b['filter_distribution_pct']['HUMAN_REVIEW']:.1f}%) | **{pf_dist['HUMAN_REVIEW']} ({p['filter_distribution_pct']['HUMAN_REVIEW']:.1f}%)** |",
                f"| `DISCARD` (`直接丢弃` — Hard Violation / Low R) | {bf_dist['DISCARD']} ({b['filter_distribution_pct']['DISCARD']:.1f}%) | **{pf_dist['DISCARD']} ({p['filter_distribution_pct']['DISCARD']:.1f}%)** |",
            ]
        )
        return "\n".join(lines)
