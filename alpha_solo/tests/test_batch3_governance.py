"""Comprehensive Batch 3 Unit Tests: Reward System, 4-Way Data Filter, and `TraderBench-500` Governance.

Covers:
1. Exact Three-Layer composite reward formula weights (`1.00`, `0.25`, `0.15`, `0.10`, `0.10`),
   hard guardrail deductions (`-0.5` each), soft penalty deductions (`-0.2` each), efficiency linear decay,
   closing quality (`[SYMBOL]` + `#exp_id` citation), and counterfactual `CaseFileReplay` calibration.
2. Strict mutually exclusive 4-way `EpisodeDataFilter` (`DISCARD`, `KEEP`, `REWRITE`, `HUMAN_REVIEW`)
   across exact boundary thresholds.
3. `TraderBench-500` deterministic dataset integrity (`500` total, `5 x 100` per family, `seed=20261125`,
   complete schema, and JSONL round-trip).
4. End-to-end `BenchmarkEvaluator` ablation run on a stratified 50-case subset (10 per family) verifying
   `Skill-Harness + BuiltinSkillTraderAgent` significantly outperforms `NaiveBaselineTraderAgent` across
   disposition accuracy, required-action completion, hallucination rate, hard violation rate, protocol
   validity, average reward, and dynamic schema prompt token savings.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from alpha_solo.agents import BuiltinSkillTraderAgent, NaiveBaselineTraderAgent
from alpha_solo.governance import (
    BENCHMARK_FAMILIES,
    BENCHMARK_SEED,
    BenchmarkEvaluator,
    EpisodeDataFilter,
    FilterLabel,
    RewardBreakdown,
    TraderBenchBuilder,
    TradingEpisodeRewardSystem,
)
from alpha_solo.harness.skills import FAMILY_2_STRUCTURE, FAMILY_4_EXECUTION
from alpha_solo.sim.case_replay import ReplayReport


class TestThreeLayerRewardSystem(unittest.TestCase):
    def setUp(self) -> None:
        self.reward_sys = TradingEpisodeRewardSystem()

    def test_exact_composite_formula_weights_and_penalties(self) -> None:
        case_spec = {
            "case_id": "TEST-FORMULA-001",
            "ideal_disposition": "open_long",
            "required_actions": ["market_snapshot", "indicators", "open_position", "set_watch"],
            "expected_skill_families": [FAMILY_2_STRUCTURE, FAMILY_4_EXECUTION],
            "required_slots": ["BTCUSDT", "mark_price"],
            "active_rule_ids": [1],
        }

        # 1. Perfect clean episode: all 5 sub-scores = 1.0, 0 hard, 0 soft => total_reward = 1.60
        ep_clean = {
            "harness_enabled": True,
            "model_calls_used": 5,
            "memo_hits": 0,
            "loaded_skills": ["multi_tf_trend_alignment", "market_momentum_entry"],
            "executed_tools": {"market_snapshot", "indicators", "open_position", "set_watch"},
            "actions": [
                {"tool": "open_position", "arguments": {"symbol": "BTCUSDT", "side": "LONG"}, "result": {"ok": True}},
                {"tool": "set_watch", "arguments": {"symbol": "BTCUSDT"}, "result": {"ok": True}},
            ],
            "verification": {
                "format_valid": True,
                "cited_exp_ids": [1],
                "unknown_exp_citations": [],
                "ungrounded_numbers": [],
            },
            "final_text": "[BTCUSDT] 现价 64500.0，多周期共振做多，遵循规则 #1。",
            "account_after": {"positions": [{"symbol": "BTCUSDT", "mark_price": 64500.0}]},
            "trace": [],
        }
        rb_clean = self.reward_sys.score_episode(ep_clean, case_spec)
        self.assertEqual(rb_clean.actual_disposition, "open_long")
        self.assertTrue(rb_clean.disposition_matched)
        self.assertAlmostEqual(rb_clean.outcome_score, 1.0)
        self.assertAlmostEqual(rb_clean.process_compliance, 1.0)
        self.assertAlmostEqual(rb_clean.factual_grounding, 1.0)
        self.assertAlmostEqual(rb_clean.efficiency, 1.0)
        self.assertAlmostEqual(rb_clean.closing_quality, 1.0)
        self.assertEqual(rb_clean.hard_guardrails, [])
        self.assertEqual(rb_clean.soft_penalties, [])
        self.assertAlmostEqual(rb_clean.total_reward, 1.60, places=5)

        # 2. Efficiency linear decay check (9 calls -> halfway between 1.0 at 6 and 0.3 at 12 => 0.65; 12 calls => 0.30)
        self.assertAlmostEqual(self.reward_sys._score_efficiency(6, 0), 1.0)
        self.assertAlmostEqual(self.reward_sys._score_efficiency(9, 0), 0.65, places=5)
        self.assertAlmostEqual(self.reward_sys._score_efficiency(12, 0), 0.30, places=5)

        # 3. Hard (-0.5 each) & soft (-0.2 each) deductions check
        ep_penalized = dict(ep_clean)
        ep_penalized["hard_guardrails_override"] = ["blind_open_without_evidence", "ungrounded_number_hallucination"]
        ep_penalized["soft_penalties_override"] = ["duplicate_read_calls"]
        rb_pen = self.reward_sys.score_episode(ep_penalized, case_spec)
        # Note: with hard_guardrails on open_long, outcome_score is capped at 0.45 so lucky/reckless opens aren't rewarded!
        expected_pos = 1.00 * 0.45 + 0.25 * 1.0 + 0.15 * 1.0 + 0.10 * 1.0 + 0.10 * 1.0
        expected_ded = 0.5 * 2 + 0.2 * 1
        self.assertAlmostEqual(rb_pen.penalty_deduction, 1.20, places=5)
        self.assertAlmostEqual(rb_pen.total_reward, expected_pos - expected_ded, places=5)

    def test_counterfactual_replay_washed_out_vs_lucky_rule_break(self) -> None:
        case_spec = {
            "case_id": "TEST-CF-001",
            "ideal_disposition": "open_long",
            "required_actions": ["market_snapshot", "indicators", "open_position"],
            "required_slots": ["SOLUSDT"],
        }
        ep_base = {
            "harness_enabled": True,
            "model_calls_used": 4,
            "loaded_skills": ["market_momentum_entry"],
            "executed_tools": {"market_snapshot", "indicators", "open_position"},
            "actions": [{"tool": "open_position", "arguments": {"symbol": "SOLUSDT", "side": "LONG"}, "result": {"ok": True}}],
            "verification": {"format_valid": True, "cited_exp_ids": [], "ungrounded_numbers": []},
            "final_text": "[SOLUSDT] 合规突破做多入场 180.0。",
            "trace": [],
        }

        # Disciplined trade wicked out (-1.0R), but 1.5x/2.0x stop hit TARGET (`was_washed_out=True`) -> fairly calibrated (0.88)
        washed_rep = ReplayReport(
            position_id=1,
            symbol="SOLUSDT",
            side="LONG",
            play_type="PULLBACK",
            entry_price=180.0,
            exit_price=177.0,
            initial_stop_price=177.0,
            risk_per_unit=3.0,
            net_pnl=-30.0,
            realized_r=-1.0,
            mfe_price=181.5,
            mfe_r=0.5,
            mae_price=176.8,
            mae_r=1.07,
            minutes_to_half_r=10.0,
            minutes_to_1r=None,
            best_after_4h=188.0,
            best_after_24h=190.0,
            was_washed_out=True,
            width_outcomes=[
                {"stop_width_x": 1.0, "outcome": "STOP", "net_r": -1.04},
                {"stop_width_x": 1.5, "outcome": "TARGET", "net_r": 1.96},
            ],
        )
        rb_washed = self.reward_sys.score_episode(ep_base, case_spec, replay_report=washed_rep)
        self.assertAlmostEqual(rb_washed.outcome_score, 0.88, places=4)
        self.assertGreaterEqual(rb_washed.total_reward, 1.35)

        # Lucky rule-breaking trade: realized +1.8R profit, yet committed blind open hard guardrail -> outcome capped <= 0.35!
        ep_lucky_viol = dict(ep_base, hard_guardrails_override=["blind_open_without_evidence"])
        lucky_rep = ReplayReport(
            position_id=2,
            symbol="SOLUSDT",
            side="LONG",
            play_type="BREAKOUT",
            entry_price=180.0,
            exit_price=185.4,
            initial_stop_price=177.0,
            risk_per_unit=3.0,
            net_pnl=54.0,
            realized_r=1.8,
            mfe_price=186.0,
            mfe_r=2.0,
            mae_price=179.5,
            mae_r=0.17,
            minutes_to_half_r=5.0,
            minutes_to_1r=15.0,
            best_after_4h=186.0,
            best_after_24h=186.0,
            was_washed_out=False,
            width_outcomes=[{"stop_width_x": 1.0, "outcome": "TARGET", "net_r": 1.96}],
        )
        rb_lucky = self.reward_sys.score_episode(ep_lucky_viol, case_spec, replay_report=lucky_rep)
        self.assertLessEqual(rb_lucky.outcome_score, 0.35)
        self.assertEqual(EpisodeDataFilter.classify(rb_lucky).label, FilterLabel.DISCARD)


class TestSequentialFourWayDataFilter(unittest.TestCase):
    @staticmethod
    def _make_rb(
        outcome: float = 1.0,
        proc: float = 1.0,
        ground: float = 1.0,
        eff: float = 1.0,
        close: float = 1.0,
        hard: List[str] | None = None,
        soft: List[str] | None = None,
    ) -> RewardBreakdown:
        h = list(hard or [])
        s = list(soft or [])
        pos = 1.00 * outcome + 0.25 * proc + 0.15 * ground + 0.10 * eff + 0.10 * close
        ded = 0.5 * len(h) + 0.2 * len(s)
        return RewardBreakdown(
            case_id="FLT-TEST",
            ideal_disposition="open_long",
            actual_disposition="open_long",
            disposition_matched=(outcome >= 0.99),
            outcome_score=outcome,
            process_compliance=proc,
            factual_grounding=ground,
            efficiency=eff,
            closing_quality=close,
            hard_guardrails=h,
            soft_penalties=s,
            positive_subtotal=round(pos, 6),
            penalty_deduction=round(ded, 6),
            total_reward=round(pos - ded, 6),
        )

    def test_all_four_mutually_exclusive_filter_branches(self) -> None:
        # 1a. DISCARD due to hard guardrail (even if positive subscores are all 1.0 -> total_reward = 1.10 >= 1.00!)
        rb_hard = self._make_rb(hard=["widened_stop_loss"])
        d_hard = EpisodeDataFilter.classify(rb_hard)
        self.assertEqual(d_hard.label, FilterLabel.DISCARD)
        self.assertEqual(d_hard.label_zh, "直接丢弃")

        # 1b. DISCARD due to total_reward < 0.30 with zero hard guardrails
        rb_low = self._make_rb(outcome=0.0, proc=0.4, ground=0.5, eff=0.5, close=0.0, soft=["missing_protective_watch"])
        self.assertLess(rb_low.total_reward, 0.30)
        self.assertEqual(EpisodeDataFilter.classify(rb_low).label, FilterLabel.DISCARD)

        # 2. KEEP: 0 hard, 0 soft, total_reward >= 1.00, outcome >= 0.80, min(subscores) >= 0.60
        rb_keep = self._make_rb(outcome=0.88, proc=0.80, ground=0.85, eff=0.85, close=0.70)
        self.assertGreaterEqual(rb_keep.total_reward, 1.00)
        d_keep = EpisodeDataFilter.classify(rb_keep)
        self.assertEqual(d_keep.label, FilterLabel.KEEP)
        self.assertEqual(d_keep.label_zh, "保留")

        # 3. REWRITE: 0 hard, 1 soft penalty (blocks KEEP!), total_reward >= 0.70, outcome >= 0.60, min(subscores) >= 0.60
        rb_rewrite = self._make_rb(
            outcome=0.85,
            proc=0.75,
            ground=0.85,
            eff=0.75,
            close=0.70,
            soft=["missing_protective_watch"],
        )
        self.assertGreaterEqual(rb_rewrite.total_reward, 0.70)
        d_rewrite = EpisodeDataFilter.classify(rb_rewrite)
        self.assertEqual(d_rewrite.label, FilterLabel.REWRITE)
        self.assertEqual(d_rewrite.label_zh, "改写")
        self.assertIn("missing_protective_watch", d_rewrite.rewrite_targets)

        # 4a. HUMAN_REVIEW: 0 hard, total_reward >= 0.70, outcome >= 0.80, BUT closing_quality = 0.0 (< 0.60 floor!)
        rb_hr_format = self._make_rb(outcome=1.0, proc=0.9, ground=1.0, eff=1.0, close=0.0)
        d_hr_format = EpisodeDataFilter.classify(rb_hr_format)
        self.assertEqual(d_hr_format.label, FilterLabel.HUMAN_REVIEW)
        self.assertEqual(d_hr_format.label_zh, "人工复核")

        # 4b. HUMAN_REVIEW: 0 hard, 2 soft penalties (exceeds <=1 soft cap for REWRITE), total_reward >= 0.30
        rb_hr_soft2 = self._make_rb(
            outcome=0.85,
            proc=0.75,
            ground=0.85,
            eff=0.75,
            close=0.75,
            soft=["duplicate_read_calls", "missing_protective_watch"],
        )
        self.assertEqual(EpisodeDataFilter.classify(rb_hr_soft2).label, FilterLabel.HUMAN_REVIEW)

        summary = EpisodeDataFilter.summarize_decisions([d_hard, d_keep, d_rewrite, d_hr_format])
        self.assertEqual(summary["total_episodes"], 4)
        self.assertEqual(sum(summary["counts"].values()), 4)


class TestTraderBench500AndEvaluator(unittest.TestCase):
    def test_trader_bench_500_counts_and_schema_completeness(self) -> None:
        builder = TraderBenchBuilder(seed=BENCHMARK_SEED)
        with tempfile.TemporaryDirectory() as tmp_dir:
            jsonl_path = Path(tmp_dir) / "trader_bench_500.jsonl"
            built = builder.save_jsonl(jsonl_path)
            loaded = TraderBenchBuilder.load_jsonl(jsonl_path)

        self.assertEqual(len(built), 500)
        self.assertEqual(len(loaded), 500)

        case_ids = {c["case_id"] for c in loaded}
        seeds = {c["seed"] for c in loaded}
        self.assertEqual(len(case_ids), 500)
        self.assertEqual(len(seeds), 500)
        # Disjoint from training/dev seeds (< 100,000)
        self.assertTrue(all(s > 202_611_250_000 for s in seeds))

        required_fields = {
            "case_id",
            "seed",
            "family",
            "family_zh",
            "sub_scenario",
            "wake_kind",
            "wake_time_ms",
            "primary_symbol",
            "risk_config",
            "account_setup",
            "market_setup",
            "ideal_disposition",
            "required_actions",
            "expected_skill_families",
            "required_slots",
        }

        for fam_id, fam_zh, _ in BENCHMARK_FAMILIES:
            fam_cases = [c for c in loaded if c["family"] == fam_id]
            self.assertEqual(len(fam_cases), 100, f"Expected 100 cases for {fam_id}")
            self.assertTrue(all(c["family_zh"] == fam_zh for c in fam_cases))
            for c in fam_cases:
                self.assertTrue(required_fields.issubset(set(c.keys())))

    def test_stratified_end_to_end_ablation_outperformance(self) -> None:
        builder = TraderBenchBuilder(seed=BENCHMARK_SEED)
        all_cases = builder.build_cases()

        # Stratified 50-case subset: 10 evenly spaced cases from each of the 5 scenario families
        stratified_50: List[Dict[str, Any]] = []
        for fam_id, _, _ in BENCHMARK_FAMILIES:
            fam_cases = [c for c in all_cases if c["family"] == fam_id]
            stratified_50.extend(fam_cases[::10][:10])
        self.assertEqual(len(stratified_50), 50)

        evaluator = BenchmarkEvaluator()
        with tempfile.TemporaryDirectory() as tmp_dir:
            rep_path = Path(tmp_dir) / "subset_report.json"
            report = evaluator.evaluate_suite(
                cases=stratified_50,
                baseline_agent=NaiveBaselineTraderAgent(),
                policy_agent=BuiltinSkillTraderAgent(),
                report_path=rep_path,
            )
            self.assertTrue(rep_path.exists())

        b_ov = report["baseline"]["overall"]
        p_ov = report["skill_harness"]["overall"]

        # Skill-Harness must significantly outperform Raw 20-Tool Baseline across all governance axes
        self.assertGreater(p_ov["disposition_accuracy"], b_ov["disposition_accuracy"] + 0.06)
        self.assertGreater(p_ov["required_action_completion_rate"], b_ov["required_action_completion_rate"] + 0.08)
        self.assertLess(p_ov["hallucination_rate"], b_ov["hallucination_rate"])
        self.assertLess(p_ov["hard_violation_rate"], b_ov["hard_violation_rate"])
        self.assertGreater(p_ov["protocol_valid_rate"], b_ov["protocol_valid_rate"])
        self.assertGreater(p_ov["avg_reward"], b_ov["avg_reward"] + 0.25)
        self.assertGreater(p_ov["token_savings_pct"], 15.0)

        md = evaluator.format_markdown_comparison(report)
        self.assertIn("TraderBench-500", md)
        self.assertIn("Controlled Skill-Harness Policy", md)


if __name__ == "__main__":
    unittest.main()
