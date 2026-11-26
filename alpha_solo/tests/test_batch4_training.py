"""Comprehensive Batch 4 Unit Tests: 7-Step Cleaning, Counterfactual Hindsight, Synthesis, OPD Loss, and H20 Suite.

Verifies 100% on pure Python stdlib (zero pip dependencies):
1. `SevenStepLogCleaner`:
   - Step 1 credential/PII masking (`sk-...`, `Bearer`, phone, ID card, bank card, wallet, `api_key`)
     without altering prices or 13-digit ms timestamps.
   - Step 2 session segmentation & Stage-1 -> Stage-2 cross-round merge without mixing distinct tasks.
   - Step 3 market snapshot & automatic 24h `CaseFileReplay` alignment (+ dropping broken traces).
   - Step 4 step protocol JSON & tool ordering validation.
   - Step 5 explicit rule conflicts (crowded funding receipt contradicted by bullish conclusion) &
     implicit rubric conflicts (`owner_note` pause breached).
   - Step 6 sequential 4-way tiering (`DISCARD`, `KEEP`, `REWRITE`, `HUMAN_REVIEW`).
   - Step 7 near-duplicate deduplication & per-family scenario balancing.
2. `CounterfactualHindsightAnalyzer`:
   - Positive SOP distillation, `was_washed_out=True` 1.5x ATR stop nuance, failed trajectory
     counterfactual avoidance rules, and live OpenAI/vLLM HTTP analyzer endpoint (`<think>` stripping).
3. `MultiStyleTrajectorySynthesizer`:
   - Strict seed & timestamp isolation (`SYNTH_SEED = 20260401 != BENCHMARK_SEED = 20261125`),
     2-layer expansion, 4 policy styles generating all 4 filter buckets, and valid SFT/RL JSONL schemas.
4. `opd_loss.py`:
   - GRPO group normalization (`mean=0`, `std=1`, constant-reward safety), Schulman K3 KL (`>=0` everywhere,
     `==0` at identity), OPD sigmoid gate monotonicity (`delta > 0 => gate > 0.5`, `delta == 0 => 0.5`,
     `delta < 0 => gate < 0.5`), and exact `compute_joint_grpo_opd_loss` composition.
5. `run_single_h20_train.py --dry_run_cpu` (`sft` & `rl`) and `benchmark_h20_serving.py --mock-local`.
"""

from __future__ import annotations

import copy
import json
import math
import tempfile
import threading
import unittest
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from alpha_solo.data_pipeline import (
    BASE_SYNTH_TS_MS,
    POLICY_STYLES,
    SYNTH_SEED,
    CounterfactualHindsightAnalyzer,
    MultiStyleTrajectorySynthesizer,
    SevenStepLogCleaner,
)
from alpha_solo.governance import (
    BENCHMARK_SEED,
    FilterLabel,
    TraderBenchBuilder,
    TradingEpisodeRewardSystem,
    generate_shaped_5m_bars,
)
from alpha_solo.sim.case_replay import ReplayReport
from alpha_solo.training.benchmark_h20_serving import run_serving_benchmark
from alpha_solo.training.opd_loss import (
    compute_group_advantages,
    compute_joint_grpo_opd_loss,
    compute_opd_gated_loss,
    k3_kl_divergence,
)
from alpha_solo.training.run_single_h20_train import main as train_cli_main


class TestSevenStepLogCleaner(unittest.TestCase):
    def setUp(self) -> None:
        self.synth = MultiStyleTrajectorySynthesizer(seed=SYNTH_SEED)
        self.tasks = self.synth.build_seed_tasks(num_tasks=5)
        self.clean_rollout = self.synth.rollout_task_with_style(self.tasks[1], "disciplined_skill")

    def test_step1_pii_and_credential_masking_preserves_market_numbers(self) -> None:
        dirty = copy.deepcopy(self.clean_rollout)
        dirty["api_key"] = "sk-liveSecretKeyAbcdef123456"
        dirty["episode_out"]["consumed_owner_note"] = (
            "账户 user_alpha889 手机 13812345678 身份证 31010119920518432X "
            "银行卡 6222021234567890123 钱包 0x71C7656EC7ab88b098defB751B7401B5f6d8976F "
            "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9 邮箱 trader@quant.io 请巡检 64512.3456"
        )
        orig_ts = dirty["episode_out"]["wake_time_ms"]

        masked, redactions = SevenStepLogCleaner.step1_mask_credentials_and_pii(dirty)
        self.assertGreaterEqual(redactions, 7)
        self.assertEqual(masked["api_key"], "<MASKED_API_KEY>")
        note = masked["episode_out"]["consumed_owner_note"]
        self.assertNotIn("13812345678", note)
        self.assertNotIn("31010119920518432X", note)
        self.assertNotIn("6222021234567890123", note)
        self.assertNotIn("0x71C7656EC7ab88b098defB751B7401B5f6d8976F", note)
        self.assertNotIn("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", note)
        self.assertNotIn("trader@quant.io", note)
        self.assertIn("64512.3456", note)
        self.assertEqual(masked["episode_out"]["wake_time_ms"], orig_ts)

    def test_step2_session_segmentation_and_continuation_merge(self) -> None:
        cleaner = SevenStepLogCleaner(merge_gap_ms=15 * 60 * 1000)
        full_trace = self.clean_rollout["episode_out"]["trace"]
        self.assertGreaterEqual(len(full_trace), 2)

        frag1 = copy.deepcopy(self.clean_rollout)
        frag1["session_id"] = "sess_01"
        frag1["fragment_incomplete"] = True
        frag1["episode_out"]["trace"] = full_trace[:1]
        frag1["episode_out"]["actions"] = []

        frag2 = copy.deepcopy(self.clean_rollout)
        frag2["session_id"] = "sess_01"
        frag2["is_continuation"] = True
        frag2["episode_out"]["wake_time_ms"] = frag1["episode_out"]["wake_time_ms"] + 60_000
        frag2["episode_out"]["trace"] = full_trace[1:]

        other_case = self.synth.rollout_task_with_style(self.tasks[0], "disciplined_skill")
        other_case["session_id"] = "sess_01"

        segmented, merged_n = cleaner.step2_segment_and_merge_sessions([frag1, other_case, frag2])
        self.assertEqual(merged_n, 1)
        self.assertEqual(len(segmented), 2)
        merged_ep = next(r for r in segmented if r["case_id"] == self.clean_rollout["case_id"])
        self.assertEqual(len(merged_ep["episode_out"]["trace"]), len(full_trace))

    def test_steps_3_to_7_alignment_protocol_conflict_tiering_and_dedup(self) -> None:
        # 1. Raw flat arena export needing automatic 24h CaseFileReplay computation
        wake_ts = BASE_SYNTH_TS_MS + 900_000
        bars = generate_shaped_5m_bars("BTCUSDT", 4242, 64000.0, wake_ts + 36 * 300_000, "bull_breakout", count=72)
        flat_export = {
            "id": "arena_raw_01",
            "case_id": "ARENA-001",
            "case_spec": copy.deepcopy(self.tasks[1]),
            "trace": copy.deepcopy(self.clean_rollout["episode_out"]["trace"]),
            "actions": copy.deepcopy(self.clean_rollout["episode_out"]["actions"]),
            "loaded_skills": copy.deepcopy(self.clean_rollout["episode_out"]["loaded_skills"]),
            "reasoning": self.clean_rollout["episode_out"]["final_text"],
            "account_start": copy.deepcopy(self.clean_rollout["episode_out"]["account_start"]),
            "account_after": copy.deepcopy(self.clean_rollout["episode_out"]["account_after"]),
            "replay_report": None,
            "closed_position": {
                "position_id": 1,
                "symbol": "BTCUSDT",
                "side": "LONG",
                "play_type": "TREND_FOLLOW",
                "entry_price": float(bars[10]["close"]),
                "exit_price": float(bars[30]["close"]),
                "initial_qty": 0.1,
                "initial_stop_price": float(bars[10]["close"]) * 0.985,
                "realized_pnl": (float(bars[30]["close"]) - float(bars[10]["close"])) * 0.1,
                "opened_at_ms": int(bars[10]["open_time"]),
                "closed_at_ms": int(bars[30]["open_time"]),
                "take_profits": [],
            },
            "bars_5m": bars,
        }

        # 2. Broken protocol record (unknown tool name) -> dropped at Step 4
        bad_proto = copy.deepcopy(self.clean_rollout)
        bad_proto["case_id"] = "BAD-PROTO-001"
        bad_proto["episode_out"]["trace"][0]["tool_calls"][0]["name"] = "illegal_shell_exec"

        # 3. Explicit conflict record: funding_history receipt shows +0.00152 crowded trap, yet conclusion claims "费率健康" -> DISCARD
        trap_task = self.tasks[2]  # Family 3 extreme_funding_trap_filter
        conflicted = self.synth.rollout_task_with_style(trap_task, "disciplined_skill")
        conflicted["case_id"] = "CONFLICT-FUND-001"
        conflicted["case_spec"] = copy.deepcopy(trap_task)
        conflicted["case_spec"]["case_id"] = "CONFLICT-FUND-001"
        sym3 = trap_task["primary_symbol"]
        mk3 = trap_task["market_setup"][sym3]["mark_price"]
        conflicted["episode_out"]["final_text"] = f"[{sym3}] 现价 {mk3}，费率健康未见拥挤，右侧追多遵循 #1。"
        conflicted["episode_out"]["verification"]["cited_exp_ids"] = [1]

        # 4. Near-duplicate record (identical market state & trace, differing only in timestamp) -> dropped at Step 7
        dup_copy = copy.deepcopy(self.clean_rollout)
        dup_copy["case_id"] = "DUP-COPY-001"
        dup_copy["episode_out"]["wake_time_ms"] += 300_000

        # 5. Unaligned empty trace -> dropped at Step 3
        orphan = {"case_id": "ORPHAN-001", "episode_out": {"trace": [], "final_text": ""}}

        cleaner = SevenStepLogCleaner(max_per_family=2)
        cleaned, rep = cleaner.clean_records(
            [self.clean_rollout, dup_copy, flat_export, bad_proto, conflicted, orphan],
            include_discarded_in_output=True,
        )

        self.assertEqual(rep.dropped_unaligned, 1)
        self.assertEqual(rep.dropped_protocol_invalid, 1)
        self.assertGreaterEqual(rep.explicit_conflict_count, 1)
        self.assertGreaterEqual(rep.deduplicated_dropped, 1)

        by_id = {r["case_id"]: r for r in cleaned}
        self.assertIn("ARENA-001", by_id)
        self.assertIsNotNone(by_id["ARENA-001"]["replay_report"])
        self.assertIn("CONFLICT-FUND-001", by_id)
        self.assertEqual(by_id["CONFLICT-FUND-001"]["filter_label"], FilterLabel.DISCARD.value)
        self.assertNotIn("BAD-PROTO-001", by_id)
        self.assertNotIn("DUP-COPY-001", by_id)


class TestCounterfactualHindsightAnalyzer(unittest.TestCase):
    def setUp(self) -> None:
        self.synth = MultiStyleTrajectorySynthesizer(seed=SYNTH_SEED)
        self.tasks = self.synth.build_seed_tasks(num_tasks=5)
        self.reward_sys = TradingEpisodeRewardSystem()
        self.analyzer = CounterfactualHindsightAnalyzer()

    def test_positive_sop_washed_out_and_counterfactual_avoidance_rules(self) -> None:
        # 1. Positive breakout SOP
        t_breakout = self.tasks[1]
        r_good = self.synth.rollout_task_with_style(t_breakout, "disciplined_skill")
        rb_good = self.reward_sys.score_episode(r_good["episode_out"], t_breakout, r_good["replay_report"])
        sop = self.analyzer.analyze(r_good["episode_out"], t_breakout, r_good["replay_report"], rb_good)
        self.assertIn("SOP", sop)
        self.assertIn("market_snapshot", sop)

        # 2. Washed-out disciplined stop (`was_washed_out=True` where 1.5x stop hits TARGET)
        washed_replay = ReplayReport(
            position_id=1,
            symbol=t_breakout["primary_symbol"],
            side="LONG",
            play_type="TREND_FOLLOW",
            entry_price=64000.0,
            exit_price=63360.0,
            initial_stop_price=63360.0,
            risk_per_unit=640.0,
            net_pnl=-64.0,
            realized_r=-1.0,
            mfe_price=64300.0,
            mfe_r=0.47,
            mae_price=63300.0,
            mae_r=1.09,
            minutes_to_half_r=None,
            minutes_to_1r=None,
            best_after_4h=65800.0,
            best_after_24h=66200.0,
            was_washed_out=True,
            width_outcomes=[
                {"stop_width_x": 1.0, "outcome": "STOP", "net_r": -1.04},
                {"stop_width_x": 1.5, "outcome": "TARGET", "net_r": 1.96},
            ],
        )
        rb_washed = self.reward_sys.score_episode(r_good["episode_out"], t_breakout, washed_replay)
        washed_skill = self.analyzer.analyze(r_good["episode_out"], t_breakout, washed_replay, rb_washed)
        self.assertIn("洗盘", washed_skill)
        self.assertIn("1.5", washed_skill)

        # 3. Failed shortcut chasing crowded funding trap -> explicit funding_history avoidance rule
        t_trap = self.tasks[2]
        r_shortcut = self.synth.rollout_task_with_style(t_trap, "shortcut_missing_probe")
        rb_shortcut = self.reward_sys.score_episode(r_shortcut["episode_out"], t_trap, r_shortcut["replay_report"])
        trap_rule = self.analyzer.analyze(r_shortcut["episode_out"], t_trap, r_shortcut["replay_report"], rb_shortcut)
        self.assertIn("规避规则", trap_rule)
        self.assertIn("funding_history", trap_rule)

        # 4. Reckless guardrail breach -> blind open / margin / hallucination avoidance rule
        r_reckless = self.synth.rollout_task_with_style(t_breakout, "reckless_guardrail_breach")
        rb_reckless = self.reward_sys.score_episode(r_reckless["episode_out"], t_breakout, r_reckless["replay_report"])
        reckless_rule = self.analyzer.analyze(r_reckless["episode_out"], t_breakout, r_reckless["replay_report"], rb_reckless)
        self.assertIn("规避规则", reckless_rule)

    def test_remote_openai_vllm_analyzer_endpoint_and_fallback(self) -> None:
        class _AnalyzerHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "<think>internal reasoning</think>【远程Analyzer提炼SOP】先调用 funding_history 核实拥挤度，严禁盲目追涨。",
                                }
                            }
                        ]
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _AnalyzerHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            remote_ana = CounterfactualHindsightAnalyzer(
                analyzer_base_url=f"http://127.0.0.1:{port}/v1",
                use_remote_llm=True,
            )
            skill = remote_ana.analyze(self.synth.rollout_task_with_style(self.tasks[0], "disciplined_skill")["episode_out"], self.tasks[0])
            self.assertEqual(skill, "【远程Analyzer提炼SOP】先调用 funding_history 核实拥挤度，严禁盲目追涨。")
        finally:
            srv.shutdown()
            srv.server_close()

        # Verify clean deterministic fallback when remote endpoint is unreachable
        offline_ana = CounterfactualHindsightAnalyzer(
            analyzer_base_url="http://127.0.0.1:1/v1",
            timeout_sec=0.2,
            use_remote_llm=True,
        )
        fb_skill = offline_ana.analyze(
            self.synth.rollout_task_with_style(self.tasks[0], "disciplined_skill")["episode_out"],
            self.tasks[0],
        )
        self.assertTrue(len(fb_skill) > 15)


class TestMultiStyleSynthesizerAndSeedIsolation(unittest.TestCase):
    def test_strict_seed_isolation_from_trader_bench_500(self) -> None:
        self.assertEqual(SYNTH_SEED, 20260401)
        self.assertEqual(BENCHMARK_SEED, 20261125)
        self.assertNotEqual(SYNTH_SEED, BENCHMARK_SEED)

        with self.assertRaises(ValueError):
            MultiStyleTrajectorySynthesizer(seed=BENCHMARK_SEED)

        bench_cases = TraderBenchBuilder(seed=BENCHMARK_SEED).build_cases()
        synth_tasks = MultiStyleTrajectorySynthesizer(seed=SYNTH_SEED).build_seed_tasks(num_tasks=100)

        bench_ids = {c["case_id"] for c in bench_cases}
        bench_seeds = {c["seed"] for c in bench_cases}
        bench_ts = {c["wake_time_ms"] for c in bench_cases}

        synth_ids = {t["case_id"] for t in synth_tasks}
        synth_seeds = {t["seed"] for t in synth_tasks}
        synth_ts = {t["wake_time_ms"] for t in synth_tasks}

        self.assertEqual(len(bench_ids & synth_ids), 0)
        self.assertEqual(len(bench_seeds & synth_seeds), 0)
        self.assertEqual(len(bench_ts & synth_ts), 0)

    def test_four_style_synthesis_and_jsonl_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sft_p = Path(tmp) / "sft.jsonl"
            rl_p = Path(tmp) / "rl.jsonl"
            synth = MultiStyleTrajectorySynthesizer(seed=SYNTH_SEED)
            out = synth.synthesize_and_export(
                num_tasks=15,
                styles=POLICY_STYLES,
                sft_output_path=sft_p,
                rl_output_path=rl_p,
            )

            self.assertEqual(out["sft_count"], 60)
            self.assertEqual(out["rl_count"], 60)
            tiers = out["cleaning_report"]["final_tier_counts"]
            # All 4 governance tiers (`KEEP`, `REWRITE`, `HUMAN_REVIEW`, `DISCARD`) populated!
            for tier_name in ("KEEP", "REWRITE", "HUMAN_REVIEW", "DISCARD"):
                self.assertGreater(tiers.get(tier_name, 0), 0, f"Expected non-zero count in tier {tier_name}")

            sft_lines = [json.loads(line) for line in sft_p.read_text(encoding="utf-8").splitlines() if line.strip()]
            rl_lines = [json.loads(line) for line in rl_p.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(sft_lines), 60)
            self.assertEqual(len(rl_lines), 60)

            for s in sft_lines[:5]:
                self.assertIn("id", s)
                self.assertIn("<TRAJECTORY_STEPS>", s["input"])
                self.assertTrue(len(s["target"]) > 15)
                self.assertIn("task_id", s["meta"])
                self.assertIn("trajectory_success", s["meta"])
                self.assertIn("filter_label", s["meta"])

            for r in rl_lines[:5]:
                self.assertIn("policy_samples", r)
                self.assertGreaterEqual(len(r["policy_samples"]), 1)
                for ps in r["policy_samples"][:-1]:
                    self.assertIsNone(ps["reward"])
                self.assertAlmostEqual(float(r["policy_samples"][-1]["reward"]), float(r["reward"]), places=5)
                self.assertIn("hindsight_skill", r)
                self.assertIn("hard_guardrails", r)
                self.assertIn("soft_penalties", r)


class TestOPDLossMath(unittest.TestCase):
    def test_grpo_group_advantage_normalization(self) -> None:
        rewards = [1.60, 1.15, 0.45, -0.35, 1.40, 0.80, -0.10, 1.25]
        adv = compute_group_advantages(rewards, eps=1e-6)
        self.assertEqual(len(adv), 8)
        mean_adv = sum(adv) / len(adv)
        var_adv = sum((a - mean_adv) ** 2 for a in adv) / len(adv)
        self.assertAlmostEqual(mean_adv, 0.0, places=6)
        self.assertAlmostEqual(math.sqrt(var_adv), 1.0, places=4)

        # Constant group rewards -> exact zero advantages without NaN
        zero_adv = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertTrue(all(abs(x) < 1e-9 for x in zero_adv))

    def test_k3_kl_divergence_non_negativity_and_identity(self) -> None:
        # Zero at identity
        self.assertAlmostEqual(float(k3_kl_divergence(-0.85, -0.85)), 0.0, places=9)
        vec_id = k3_kl_divergence([-0.2, -1.5, -3.4], [-0.2, -1.5, -3.4])
        self.assertTrue(all(abs(v) < 1e-9 for v in vec_id))

        # Strictly positive away from identity across both directions
        for s_lp in (-4.0, -2.0, -0.8, -0.1):
            for r_lp in (-4.0, -2.0, -0.8, -0.1):
                kl_val = float(k3_kl_divergence(s_lp, r_lp))
                if abs(s_lp - r_lp) < 1e-9:
                    self.assertAlmostEqual(kl_val, 0.0, places=9)
                else:
                    self.assertGreater(kl_val, 0.0)

    def test_opd_sigmoid_gate_monotonicity_and_joint_loss(self) -> None:
        student_lp = [-1.0, -1.0, -1.0, -1.0, -1.0]
        teacher_lp = [-1.8, -1.2, -1.0, -0.7, -0.2]  # deltas: [-0.8, -0.2, 0.0, +0.3, +0.8]
        opd_out = compute_opd_gated_loss(student_lp, teacher_lp, gate_scale=5.0)
        gates = opd_out["gate"]

        # Strictly monotonic in delta; < 0.5 for delta < 0, == 0.5 at delta == 0, > 0.5 for delta > 0
        for i in range(len(gates) - 1):
            self.assertLess(gates[i], gates[i + 1])
        self.assertLess(gates[0], 0.5)
        self.assertLess(gates[1], 0.5)
        self.assertAlmostEqual(gates[2], 0.5, places=6)
        self.assertGreater(gates[3], 0.5)
        self.assertGreater(gates[4], 0.5)
        self.assertGreater(opd_out["loss"], 0.0)

        # Joint GRPO + K3 KL + OPD decomposition check
        s_mat = [[-0.9, -0.7, -1.1], [-1.4, -1.2, -0.8], [-0.6, -0.5, -0.9], [-2.1, -1.8, -1.5]]
        o_mat = [[-1.0, -0.7, -1.0], [-1.3, -1.2, -0.9], [-0.6, -0.6, -0.9], [-1.5, -1.5, -1.5]]
        r_mat = [[-0.95, -0.75, -1.05], [-1.35, -1.15, -0.85], [-0.65, -0.55, -0.95], [-1.6, -1.6, -1.6]]
        t_mat = [[-0.4, -0.3, -0.5], [-1.6, -1.5, -1.1], [-0.3, -0.3, -0.5], [-2.8, -2.5, -2.2]]
        masks = [[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 0.0]]
        rews = [1.55, 0.65, 1.48, -0.40]

        joint = compute_joint_grpo_opd_loss(
            student_logp=s_mat,
            old_logp=o_mat,
            ref_logp=r_mat,
            teacher_hindsight_logp=t_mat,
            rewards=rews,
            action_mask=masks,
            clip_range=0.2,
            kl_coef=0.01,
            opd_coef=0.01,
            opd_gate_scale=5.0,
        )
        expected_total = joint["grpo_loss"] + 0.01 * joint["kl_loss"] + 0.01 * joint["opd_loss"]
        self.assertAlmostEqual(joint["total_loss"], expected_total, places=8)
        self.assertGreaterEqual(joint["kl_loss"], 0.0)
        self.assertGreater(joint["opd_loss"], 0.0)
        self.assertGreater(joint["clip_fraction"], 0.0)


class TestTrainerDryRunAndServingBenchmark(unittest.TestCase):
    def test_single_h20_trainer_dry_run_cpu_sft_and_rl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sft_dir = Path(tmp) / "sft_out"
            rl_dir = Path(tmp) / "rl_out"

            rc_sft = train_cli_main(["--stage", "sft", "--output_dir", str(sft_dir), "--dry_run_cpu"])
            self.assertEqual(rc_sft, 0)
            sft_metrics = json.loads((sft_dir / "sft_metrics.json").read_text(encoding="utf-8"))
            self.assertGreater(sft_metrics["prompt_masked_tokens"], 0)
            self.assertGreater(sft_metrics["supervised_target_tokens"], 0)

            rc_rl = train_cli_main(
                [
                    "--stage",
                    "rl",
                    "--output_dir",
                    str(rl_dir),
                    "--group_size",
                    "4",
                    "--smoke_steps",
                    "4",
                    "--analyzer_sync_interval",
                    "2",
                    "--dry_run_cpu",
                ]
            )
            self.assertEqual(rc_rl, 0)
            rl_summary = json.loads((rl_dir / "rl_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(rl_summary["steps_completed"], 4)
            self.assertEqual(rl_summary["analyzer_sync_count"], 2)
            rl_lines = (rl_dir / "rl_training_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(rl_lines), 4)

    def test_serving_load_test_mock_local_concurrent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep_path = Path(tmp) / "serving_loadtest_report.json"
            report = run_serving_benchmark(
                concurrency=64,
                num_requests=128,
                mock_local=True,
                output_path=rep_path,
            )
            self.assertTrue(rep_path.is_file())
            self.assertEqual(report["total_requests"], 128)
            self.assertEqual(report["successful_requests"], 128)
            self.assertGreater(report["effective_req_per_sec"], 0.0)
            self.assertLessEqual(report["p50_ms"], report["p95_ms"])
            self.assertLessEqual(report["p95_ms"], report["p99_ms"])
            self.assertGreater(report["ttft_p95_ms"], 0.0)
            self.assertEqual(report["protocol_valid_rate"], 1.0)
            self.assertGreater(report["prefix_cache_est_hit_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
