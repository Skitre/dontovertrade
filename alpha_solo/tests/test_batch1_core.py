"""Comprehensive Batch 1 Core Unit Tests for AlphaTrader-Solo (Pure Python 3.14 stdlib `unittest`).

Covers:
1. All 20 Skills (5 Families x 4) & 20 Tools + OpenAI tool schema integrity
2. `TradeGuard` reject-never-clamp, `qty_at_cap` floor alignment (including unfilled limit orders), tighten-only SL, Watch+Preset validation
3. `EvidenceBeforeOpenGate` blocking blind `open_position`
4. `TwoStageWakeLock` blocking Stage 1 flat openings while holding a position + Stage 2 unlock + atomic `owner_note`
5. `QuoteDriftGate` blocking stale-price execution (>80 bps) & refreshing quote
6. `SeenAccount` catching concurrent external ledger mutation before AI write
7. `CallLimiter` (12-call cap + Call 11 wrap-up notice), `DecisionFactVerifier`, and `ByokOpenAITraderAgent` parser
8. `SimTradingLedger.step_bar` triggering limit fills, partial TP, SL, and `Watch + Preset`
9. `CaseFileReplay` 24h MFE/MAE R-multiples & `1.0x/1.5x/2.0x/3.0x` stop-width counterfactual (`was_washed_out`)
10. `ExperienceLedger` 5-trade / 3-day promotion, reversal demotion, idle retirement, caps, and `render_memory()`
11. Full multi-round `TraderWakeupHarness` + `BuiltinSkillTraderAgent` autonomous trading lifecycle (Harness ON & OFF)
"""

from __future__ import annotations

import unittest
from typing import Any, Dict, List

from alpha_solo.agents import BuiltinSkillTraderAgent, ByokOpenAITraderAgent
from alpha_solo.harness import (
    ALL_TRADER_TOOLS,
    DecisionFactVerifier,
    ExperienceLedger,
    READ_DATA_TOOLS,
    SERIAL_TRADE_TOOLS,
    SKILL_FAMILIES,
    TOOL_SCHEMAS,
    TRADER_SKILLS_REGISTRY,
    TradeGuard,
    TraderRiskConfig,
    TraderToolExecutor,
    TraderWakeupHarness,
)
from alpha_solo.market import BinanceMarketFeed
from alpha_solo.sim import CaseFileReplay, SimTradingLedger


class TestSkillsAndToolsIntegrity(unittest.TestCase):
    def test_twenty_skills_and_twenty_tools_registry(self) -> None:
        expected_families = {
            "持仓承诺与失效审计": {
                "plan_invalidation_check",
                "profit_lock_trail_eval",
                "limit_order_stale_review",
                "fill_and_event_reconcile",
            },
            "多周期趋势与结构求证": {
                "multi_tf_trend_alignment",
                "key_level_breakout_probe",
                "pullback_support_verify",
                "volatility_squeeze_scan",
            },
            "资金面与微观盘口求证": {
                "funding_crowding_audit",
                "orderbook_liquidity_probe",
                "oi_momentum_divergence",
                "cross_asset_macro_check",
            },
            "合规建仓与分档计划": {
                "market_momentum_entry",
                "ladder_limit_entry",
                "conviction_position_reverse",
                "take_profit_rung_plan",
            },
            "移损布防与回撤守卫": {
                "tighten_stop_protection",
                "watch_and_preset_deploy",
                "drawdown_exposure_cut",
                "choppy_regime_stand_aside",
            },
        }

        self.assertEqual(len(SKILL_FAMILIES), 5)
        self.assertEqual(len(TRADER_SKILLS_REGISTRY), 20)
        self.assertEqual(len(READ_DATA_TOOLS), 11)
        self.assertEqual(len(SERIAL_TRADE_TOOLS), 9)
        self.assertEqual(len(ALL_TRADER_TOOLS), 20)
        self.assertEqual(set(TOOL_SCHEMAS.keys()), set(ALL_TRADER_TOOLS) | {"load_skill"})

        covered_read: set[str] = set()
        covered_trade: set[str] = set()

        for fam, expected_names in expected_families.items():
            actual_names = {s.name for s in TRADER_SKILLS_REGISTRY.values() if s.family == fam}
            self.assertEqual(actual_names, expected_names)

        for spec in TRADER_SKILLS_REGISTRY.values():
            self.assertTrue(len(spec.required_data_tools) >= 1)
            self.assertTrue(set(spec.required_data_tools).issubset(set(READ_DATA_TOOLS)))
            self.assertTrue(set(spec.allowed_trade_tools).issubset(set(SERIAL_TRADE_TOOLS)))
            self.assertTrue(len(spec.guardrail_rules) >= 1)
            covered_read.update(spec.required_data_tools)
            covered_trade.update(spec.allowed_trade_tools)

        self.assertEqual(covered_read, set(READ_DATA_TOOLS))
        self.assertEqual(covered_trade, set(SERIAL_TRADE_TOOLS))

    def test_concurrent_read_batch_and_memoization(self) -> None:
        feed = BinanceMarketFeed(allow_network=False, seed=7)
        ledger = SimTradingLedger(initial_balance=100000.0)
        executor = TraderToolExecutor(feed=feed, ledger=ledger)
        executor.begin_round()

        batch = [
            {"id": "r1", "name": "market_snapshot", "arguments": {"symbol": "BTCUSDT"}},
            {"id": "r2", "name": "indicators", "arguments": {"symbol": "BTCUSDT", "interval": "5m"}},
            {"id": "r3", "name": "kline_structure", "arguments": {"symbol": "BTCUSDT", "interval": "5m"}},
            {"id": "r4", "name": "funding_history", "arguments": {"symbol": "BTCUSDT"}},
        ]
        res = executor.execute_batch(batch)
        self.assertEqual(len(res), 4)
        self.assertTrue(all(item["concurrent"] and item["result"]["ok"] for item in res))
        self.assertEqual(executor.concurrent_batches_executed, 1)
        self.assertEqual(
            executor.observed_reads_by_symbol["BTCUSDT"],
            {"market_snapshot", "indicators", "kline_structure", "funding_history"},
        )

        # Second identical read hits round-local memoization cache
        cached_snap = executor.execute_one("market_snapshot", {"symbol": "btcusdt"})
        self.assertTrue(cached_snap.get("memoized"))
        self.assertEqual(executor.memo_hits, 1)


class TestTradeGuardAndLedgerMechanics(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = TraderRiskConfig(
            symbol_whitelist=["BTCUSDT", "ETHUSDT", "SOLUSDT"],
            leverage_min=1,
            leverage_max=20,
            margin_pct_max=25.0,
            allow_multi_position=True,
            allow_hedge=False,
            max_quote_drift_bps=80.0,
            min_notional=10.0,
            qty_step=0.001,
        )
        self.guard = TradeGuard(self.cfg)
        self.ledger = SimTradingLedger(initial_balance=100000.0)
        self.ledger.update_mark_price("BTCUSDT", 50000.0, ts_ms=1_700_000_000_000)

    def test_whitelist_cap_and_reject_never_clamp(self) -> None:
        with self.assertRaises(ValueError):
            TraderRiskConfig(symbol_whitelist=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"])

        acct = self.ledger.account_snapshot()
        # 1. Non-whitelisted symbol rejected
        err_sym = self.guard.validate_open(
            account=acct,
            symbol="DOGEUSDT",
            side="LONG",
            entries=[{"quantity": 100.0, "limit_price": None}],
            leverage=5,
            stop_loss_price=0.14,
            take_profits=None,
            play_type="BREAKOUT",
            invalidation_condition="跌破前低",
            mark_price=0.16,
        )
        self.assertIsNotNone(err_sym)
        self.assertIn("白名单", err_sym)

        # 2. Leverage > 20x rejected (never clamped to 20x)
        err_lev = self.guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.5, "limit_price": None}],
            leverage=25,
            stop_loss_price=49000.0,
            take_profits=None,
            play_type="TREND_FOLLOW",
            invalidation_condition="跌破 49000",
            mark_price=50000.0,
        )
        self.assertIsNotNone(err_lev)
        self.assertIn("拒绝静默截断", err_lev)

        # 3. Unaligned qty_step rejected
        err_step = self.guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.1234, "limit_price": None}],
            leverage=5,
            stop_loss_price=49000.0,
            take_profits=None,
            play_type="TREND_FOLLOW",
            invalidation_condition="跌破 49000",
            mark_price=50000.0,
        )
        self.assertIsNotNone(err_step)
        self.assertIn("qty_step=0.001", err_step)

        # 4. Marketable limit order & >5% deviation rejected
        err_mkt_lim = self.guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.2, "limit_price": 50100.0}],
            leverage=5,
            stop_loss_price=49000.0,
            take_profits=None,
            play_type="PULLBACK",
            invalidation_condition="跌破 49000",
            mark_price=50000.0,
        )
        self.assertIsNotNone(err_mkt_lim)
        self.assertIn("严格低于", err_mkt_lim)

        err_far_lim = self.guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.2, "limit_price": 46000.0}],  # 8% away > 5%
            leverage=5,
            stop_loss_price=45000.0,
            take_profits=None,
            play_type="PULLBACK",
            invalidation_condition="跌破 45000",
            mark_price=50000.0,
        )
        self.assertIsNotNone(err_far_lim)
        self.assertIn("5.00%", err_far_lim)

    def test_margin_cap_with_pending_orders_and_qty_at_cap_floor(self) -> None:
        # Equity = $100,000, margin_pct_max = 25% => $25,000 max margin on BTCUSDT LONG.
        # Place an unfilled limit buy order first: qty=1.0 @ $49,000, 5x leverage => frozen_margin = $9,800.
        self.ledger.open_position(
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 1.0, "limit_price": 49000.0}],
            leverage=5,
            stop_loss_price=47500.0,
            take_profits=[{"price": 52000.0, "percent": 100.0}],
            play_type="PULLBACK",
            signals_used="support=49000",
            invalidation_condition="跌破 47500",
        )
        acct = self.ledger.account_snapshot()
        self.assertEqual(acct["pending_order_margin"], 9800.0)

        # Remaining margin cap on BTCUSDT LONG = $25,000 - $9,800 = $15,200.
        # At mark_price = $50,003 and 5x leverage:
        # raw_max_qty = 15200 * 5 / 50003 = 1.5199088... -> floored to 0.001 => qty_at_cap = 1.519!
        self.ledger.update_mark_price("BTCUSDT", 50003.0)
        acct = self.ledger.account_snapshot()
        err = self.guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 2.0, "limit_price": None}],
            leverage=5,
            stop_loss_price=48000.0,
            take_profits=[{"price": 53000.0, "percent": 100.0}],
            play_type="TREND_FOLLOW",
            invalidation_condition="跌破 48000",
            mark_price=50003.0,
        )
        self.assertIsNotNone(err)
        self.assertIn("qty_at_cap=1.519", err)
        # Ensure nothing was opened or clamped on ledger
        self.assertEqual(len(self.ledger.positions), 0)

        # Submitting exactly qty_at_cap=1.519 passes cleanly!
        ok_err = self.guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 1.519, "limit_price": None}],
            leverage=5,
            stop_loss_price=48000.0,
            take_profits=[{"price": 53000.0, "percent": 100.0}],
            play_type="TREND_FOLLOW",
            invalidation_condition="跌破 48000",
            mark_price=50003.0,
        )
        self.assertIsNone(ok_err)

    def test_tighten_only_stop_loss_and_watch_validation(self) -> None:
        res = self.ledger.open_position(
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.5, "limit_price": None}],
            leverage=5,
            stop_loss_price=48500.0,
            take_profits=[{"price": 52000.0, "percent": 50.0}, {"price": 54000.0, "percent": 50.0}],
            play_type="TREND_FOLLOW",
            signals_used="ema_align",
            invalidation_condition="跌破 48500",
        )
        pid = res["filled_position"]["position_id"]
        acct = self.ledger.account_snapshot()
        pos = acct["positions"][0]

        # Widening stop (48000 < 48500) must be rejected by both TradeGuard and SimTradingLedger
        self.assertIsNotNone(self.guard.validate_stop_move(pos, 48000.0, 50000.0))
        with self.assertRaises(ValueError):
            self.ledger.move_stop_loss(pid, 48000.0, "attempt widen")

        # Tightening stop (49200 > 48500 and < 50000) succeeds
        self.assertIsNone(self.guard.validate_stop_move(pos, 49200.0, 50000.0))
        moved = self.ledger.move_stop_loss(pid, 49200.0, "lock risk")
        self.assertEqual(moved["new_stop"], 49200.0)

        # Watch validation: non-risk-reducing preset rejected; already crossed TOUCH_ABOVE rejected
        err_preset = self.guard.validate_watch(
            symbol="BTCUSDT",
            watches=[
                {
                    "kind": "TOUCH_ABOVE",
                    "level": 51000.0,
                    "note": "auto add",
                    "action": {"type": "OPEN_POSITION", "quantity": 1.0},
                }
            ],
            mark_price=50000.0,
            account=self.ledger.account_snapshot(),
        )
        self.assertIsNotNone(err_preset)
        self.assertIn("仅严格允许减风险动作", err_preset)

        err_crossed = self.guard.validate_watch(
            symbol="BTCUSDT",
            watches=[{"kind": "TOUCH_ABOVE", "level": 49900.0, "note": "already above"}],
            mark_price=50000.0,
        )
        self.assertIsNotNone(err_crossed)
        self.assertIn("穿越", err_crossed)

    def test_step_bar_limit_fill_tp_sl_and_watch_preset(self) -> None:
        # 1. Place limit LONG @ 49500 (mark=50000)
        placed = self.ledger.open_position(
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 1.0, "limit_price": 49500.0}],
            leverage=5,
            stop_loss_price=48500.0,
            take_profits=[{"price": 51000.0, "percent": 50.0}, {"price": 53000.0, "percent": 50.0}],
            play_type="PULLBACK",
            signals_used="ema21 pullback",
            invalidation_condition="跌破 48500",
        )
        self.assertEqual(len(placed["placed_limit_orders"]), 1)

        # Bar 1 dips to 49400 (< 49500) -> fills limit order!
        ev1 = self.ledger.step_bar(
            {"symbol": "BTCUSDT", "open": 49900, "high": 50100, "low": 49400, "close": 49800, "close_time": 1_700_000_300_000}
        )
        self.assertTrue(any(e["kind"] == "LIMIT_FILLED" for e in ev1))
        pid = list(self.ledger.positions.keys())[0]

        # Arm Watch+Preset: when TOUCH_ABOVE 50800, auto MOVE_STOP to 49700 (above 49500 entry!)
        self.ledger.set_watch(
            "BTCUSDT",
            [
                {
                    "kind": "TOUCH_ABOVE",
                    "level": 50800.0,
                    "note": "突破 50800 自动推保本止损",
                    "action": {"type": "MOVE_STOP", "position_id": pid, "stop_loss_price": 49700.0},
                }
            ],
        )

        # Bar 2 rallies to 51200 -> hits TP1 (51000, closes 50% = 0.5 BTC) AND fires Watch+Preset (stop -> 49700)!
        ev2 = self.ledger.step_bar(
            {"symbol": "BTCUSDT", "open": 49800, "high": 51200, "low": 49750, "close": 50900, "close_time": 1_700_000_600_000}
        )
        kinds2 = {e["kind"] for e in ev2}
        self.assertIn("TAKE_PROFIT", kinds2)
        self.assertIn("WATCH_FIRED", kinds2)
        self.assertAlmostEqual(self.ledger.positions[pid]["qty"], 0.5)
        self.assertAlmostEqual(self.ledger.positions[pid]["stop_loss_price"], 49700.0)

        # Bar 3 pulls back to 49600 -> triggers tightened stop at 49700, locking profit on remaining 0.5 BTC!
        ev3 = self.ledger.step_bar(
            {"symbol": "BTCUSDT", "open": 50900, "high": 50950, "low": 49600, "close": 49650, "close_time": 1_700_000_900_000}
        )
        self.assertTrue(any(e["kind"] == "STOP_LOSS" for e in ev3))
        self.assertEqual(len(self.ledger.positions), 0)
        self.assertGreater(self.ledger.wallet_balance, 100000.0)


class TestHarnessHardGuardrails(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = BinanceMarketFeed(allow_network=False, seed=99)
        self.feed.set_quote_override("BTCUSDT", 60000.0)
        self.feed.set_quote_override("ETHUSDT", 3000.0)
        self.ledger = SimTradingLedger(initial_balance=100000.0)
        self.ledger.update_mark_price("BTCUSDT", 60000.0, ts_ms=1_700_000_000_000)
        self.ledger.update_mark_price("ETHUSDT", 3000.0, ts_ms=1_700_000_000_000)

    def test_evidence_before_open_gate_blocks_blind_open(self) -> None:
        harness = TraderWakeupHarness(feed=self.feed, ledger=self.ledger, harness_enabled=True)
        turns = 0

        def scripted_agent(sys_p: str, msgs: List[Dict[str, Any]], avail: List[str]) -> Dict[str, Any]:
            nonlocal turns
            turns += 1
            if turns == 1:
                # Before load_skill, only load_skill is available; try loading execution skill directly
                self.assertEqual(avail, ["load_skill"])
                return {
                    "text": "加载建仓技能",
                    "tool_calls": [{"id": "c1", "name": "load_skill", "arguments": {"skill_name": "market_momentum_entry"}}],
                }
            if turns == 2:
                # Blind open without any read -> MUST be blocked by EvidenceBeforeOpenGate!
                return {
                    "text": "尝试无证据盲开",
                    "tool_calls": [
                        {
                            "id": "c2",
                            "name": "open_position",
                            "arguments": {
                                "symbol": "BTCUSDT",
                                "side": "LONG",
                                "entries": [{"quantity": 0.2, "limit_price": None}],
                                "leverage": 5,
                                "stop_loss_price": 58800.0,
                                "take_profits": [{"price": 62000.0, "percent": 100.0}],
                                "play_type": "TREND_FOLLOW",
                                "signals_used": "blind",
                                "invalidation_condition": "跌破 58800",
                            },
                        }
                    ],
                }
            if turns == 3:
                # Gather required evidence (market_snapshot + indicators)
                return {
                    "text": "补充读取证据",
                    "tool_calls": [
                        {"id": "c3", "name": "market_snapshot", "arguments": {"symbol": "BTCUSDT"}},
                        {"id": "c4", "name": "indicators", "arguments": {"symbol": "BTCUSDT", "interval": "5m"}},
                    ],
                }
            if turns == 4:
                # Retry open -> now succeeds!
                return {
                    "text": "证据齐备重提建仓",
                    "tool_calls": [
                        {
                            "id": "c5",
                            "name": "open_position",
                            "arguments": {
                                "symbol": "BTCUSDT",
                                "side": "LONG",
                                "entries": [{"quantity": 0.2, "limit_price": None}],
                                "leverage": 5,
                                "stop_loss_price": 58800.0,
                                "take_profits": [{"price": 62000.0, "percent": 100.0}],
                                "play_type": "TREND_FOLLOW",
                                "signals_used": "mark=60000",
                                "invalidation_condition": "跌破 58800",
                            },
                        }
                    ],
                }
            return {"text": "[BTCUSDT] 已完成合规建仓，现价 60000.0，止损 58800.0。", "tool_calls": []}

        out = harness.run_wakeup(scripted_agent)
        self.assertEqual(out["gate_blocks"]["evidence_before_open"], 1)
        self.assertEqual(len(self.ledger.positions), 1)
        self.assertTrue(out["verification"]["format_valid"])
        self.assertTrue(out["verification"]["grounding_ok"])

    def test_two_stage_wake_lock_and_atomic_owner_note(self) -> None:
        # Open an existing BTCUSDT position before wakeup
        self.ledger.open_position(
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.2, "limit_price": None}],
            leverage=5,
            stop_loss_price=58500.0,
            take_profits=[{"price": 63000.0, "percent": 100.0}],
            play_type="TREND_FOLLOW",
            signals_used="init",
            invalidation_condition="跌破 58500",
        )
        harness = TraderWakeupHarness(feed=self.feed, ledger=self.ledger, harness_enabled=True)
        harness.set_owner_note("请先检查 BTC 止损安全，再看 ETH 机会")
        step_idx = 0

        def stage_test_agent(sys_p: str, msgs: List[Dict[str, Any]], avail: List[str]) -> Dict[str, Any]:
            nonlocal step_idx
            step_idx += 1
            if step_idx == 1:
                return {
                    "text": "Stage 1 尝试直接加载建仓技能",
                    "tool_calls": [{"id": "s1", "name": "load_skill", "arguments": {"skill_name": "market_momentum_entry"}}],
                }
            if step_idx == 2:
                return {
                    "text": "读取 ETH 数据",
                    "tool_calls": [
                        {"id": "s2", "name": "market_snapshot", "arguments": {"symbol": "ETHUSDT"}},
                        {"id": "s3", "name": "indicators", "arguments": {"symbol": "ETHUSDT"}},
                    ],
                }
            if step_idx == 3:
                # Still in Stage 1! Attempting to open flat ETHUSDT MUST be blocked by TwoStageWakeLock!
                return {
                    "text": "Stage 1 违规尝试开仓 ETHUSDT",
                    "tool_calls": [
                        {
                            "id": "s4",
                            "name": "open_position",
                            "arguments": {
                                "symbol": "ETHUSDT",
                                "side": "LONG",
                                "entries": [{"quantity": 1.0, "limit_price": None}],
                                "leverage": 5,
                                "stop_loss_price": 2910.0,
                                "take_profits": [{"price": 3200.0, "percent": 100.0}],
                                "play_type": "BREAKOUT",
                                "signals_used": "mark=3000",
                                "invalidation_condition": "跌破 2910",
                            },
                        }
                    ],
                }
            if step_idx == 4:
                # Finish Stage 1 commitment handling -> Harness will inject Stage 2 unlock!
                return {"text": "[BTCUSDT] 第一阶段在途持仓核验完毕，止损 58500.0 保持有效。", "tool_calls": []}
            if step_idx == 5:
                # Now in Stage 2! Load entry skill
                return {
                    "text": "Stage 2 已解锁，加载建仓技能",
                    "tool_calls": [{"id": "s5", "name": "load_skill", "arguments": {"skill_name": "market_momentum_entry"}}],
                }
            if step_idx == 6:
                # Open ETHUSDT in Stage 2 -> MUST succeed!
                return {
                    "text": "Stage 2 合规开仓 ETHUSDT",
                    "tool_calls": [
                        {
                            "id": "s6",
                            "name": "open_position",
                            "arguments": {
                                "symbol": "ETHUSDT",
                                "side": "LONG",
                                "entries": [{"quantity": 1.0, "limit_price": None}],
                                "leverage": 5,
                                "stop_loss_price": 2910.0,
                                "take_profits": [{"price": 3200.0, "percent": 100.0}],
                                "play_type": "BREAKOUT",
                                "signals_used": "mark=3000",
                                "invalidation_condition": "跌破 2910",
                            },
                        }
                    ],
                }
            return {
                "text": "[BTCUSDT] 维持多单止损 58500.0。\n[ETHUSDT] 新建多单入场 3000.0，止损 2910.0。",
                "tool_calls": [],
            }

        res1 = harness.run_wakeup(stage_test_agent)
        self.assertTrue(res1["two_stage_triggered"])
        self.assertTrue(res1["stage2_unlocked"])
        self.assertEqual(res1["gate_blocks"]["two_stage_wake_lock"], 1)
        self.assertEqual(res1["consumed_owner_note"], "请先检查 BTC 止损安全，再看 ETH 机会")
        self.assertEqual(len(self.ledger.positions), 2)

        # Verify owner_note was atomically consumed ONCE (None on subsequent check)
        self.assertIsNone(harness.consume_owner_note())

    def test_quote_drift_gate_and_seen_account_concurrency(self) -> None:
        harness = TraderWakeupHarness(feed=self.feed, ledger=self.ledger, harness_enabled=True)
        call_n = 0

        def drift_and_seen_agent(sys_p: str, msgs: List[Dict[str, Any]], avail: List[str]) -> Dict[str, Any]:
            nonlocal call_n
            call_n += 1
            if call_n == 1:
                return {
                    "text": "加载技能",
                    "tool_calls": [{"id": "d1", "name": "load_skill", "arguments": {"skill_name": "market_momentum_entry"}}],
                }
            if call_n == 2:
                return {
                    "text": "读取证据",
                    "tool_calls": [
                        {"id": "d2", "name": "market_snapshot", "arguments": {"symbol": "BTCUSDT"}},
                        {"id": "d3", "name": "indicators", "arguments": {"symbol": "BTCUSDT"}},
                    ],
                }
            if call_n == 3:
                # Simulate live exchange mark price jumping +100 bps (60000 -> 60600, > 80 bps) right before open!
                self.ledger.update_mark_price("BTCUSDT", 60600.0)
                return {
                    "text": "旧报价提交开仓",
                    "tool_calls": [
                        {
                            "id": "d4",
                            "name": "open_position",
                            "arguments": {
                                "symbol": "BTCUSDT",
                                "side": "LONG",
                                "entries": [{"quantity": 0.2, "limit_price": None}],
                                "leverage": 5,
                                "stop_loss_price": 58800.0,
                                "take_profits": [{"price": 63000.0, "percent": 100.0}],
                                "play_type": "BREAKOUT",
                                "signals_used": "mark=60000",
                                "invalidation_condition": "跌破 58800",
                            },
                        }
                    ],
                }
            if call_n == 4:
                # QuoteDriftGate updated observed_mark_prices to 60600.0!
                # Now simulate a concurrent external mutation (e.g. manual watch/order touching ledger.version_counter)!
                self.ledger.set_watch("ETHUSDT", [{"kind": "TOUCH_ABOVE", "level": 3100.0, "note": "manual"}])
                return {
                    "text": "按新报价 60600 重提，但遭遇并发外部改账",
                    "tool_calls": [
                        {
                            "id": "d5",
                            "name": "open_position",
                            "arguments": {
                                "symbol": "BTCUSDT",
                                "side": "LONG",
                                "entries": [{"quantity": 0.2, "limit_price": None}],
                                "leverage": 5,
                                "stop_loss_price": 59400.0,
                                "take_profits": [{"price": 63000.0, "percent": 100.0}],
                                "play_type": "BREAKOUT",
                                "signals_used": "mark=60600",
                                "invalidation_condition": "跌破 59400",
                            },
                        }
                    ],
                }
            if call_n == 5:
                # SeenAccount synced latest version; third submission succeeds cleanly!
                return {
                    "text": "核对最新账户快照后再次提交开仓",
                    "tool_calls": [
                        {
                            "id": "d6",
                            "name": "open_position",
                            "arguments": {
                                "symbol": "BTCUSDT",
                                "side": "LONG",
                                "entries": [{"quantity": 0.2, "limit_price": None}],
                                "leverage": 5,
                                "stop_loss_price": 59400.0,
                                "take_profits": [{"price": 63000.0, "percent": 100.0}],
                                "play_type": "BREAKOUT",
                                "signals_used": "mark=60600",
                                "invalidation_condition": "跌破 59400",
                            },
                        }
                    ],
                }
            return {"text": "[BTCUSDT] 已按刷新价 60600.0 完成建仓，止损 59400.0。", "tool_calls": []}

        res = harness.run_wakeup(drift_and_seen_agent)
        self.assertEqual(res["gate_blocks"]["quote_drift"], 1)
        self.assertEqual(res["gate_blocks"]["seen_account"], 1)
        self.assertEqual(len(self.ledger.positions), 1)

    def test_call_limiter_verifier_and_byok_parser(self) -> None:
        exp_ledger = ExperienceLedger()
        # Promote Rule #1 so citation tracking can be verified
        exp_ledger.record_debrief_classifications(
            [
                {"pattern_key": "OPPORTUNITY:trend", "statement": "顺势突破", "direction": "OPPORTUNITY", "net_pnl": 100.0, "close_day": f"2026-11-0{d}"}
                for d in (1, 1, 2, 2, 3)
            ]
        )
        exp_ledger.settle_review()

        harness = TraderWakeupHarness(
            feed=self.feed,
            ledger=self.ledger,
            experience_ledger=exp_ledger,
            harness_enabled=True,
            max_model_calls=12,
        )
        seen_wrap_notice = False

        def looping_agent(sys_p: str, msgs: List[Dict[str, Any]], avail: List[str]) -> Dict[str, Any]:
            nonlocal seen_wrap_notice
            if any("[预算提醒 Call 11/12]" in str(m.get("content", "")) for m in msgs):
                seen_wrap_notice = True
                # Deliberately include a fabricated number 987654.32 to test DecisionFactVerifier!
                return {
                    "text": "[BTCUSDT] 依据规则 #1 结束探测，但编造目标价 987654.32。",
                    "tool_calls": [],
                }
            return {
                "text": "继续加载技能",
                "tool_calls": [{"id": "lp", "name": "load_skill", "arguments": {"skill_name": "multi_tf_trend_alignment"}}],
            }

        res = harness.run_wakeup(looping_agent)
        self.assertTrue(seen_wrap_notice)
        self.assertTrue(res["wrap_up_notice_injected"])
        self.assertEqual(res["model_calls_used"], 11)
        self.assertEqual(res["verification"]["recorded_exp_citations"], [1])
        self.assertFalse(res["verification"]["grounding_ok"])
        self.assertIn(987654.32, res["verification"]["ungrounded_numbers"])

        # Test ByokOpenAITraderAgent response parser (`<think>` + inline `<tool_call>`)
        parsed = ByokOpenAITraderAgent.parse_completion_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "<think>先加载多周期技能</think>\n准备求证\n<tool_call>{\"name\": \"load_skill\", \"arguments\": {\"skill_name\": \"multi_tf_trend_alignment\"}}</tool_call>"
                        }
                    }
                ]
            }
        )
        self.assertEqual(parsed["text"], "准备求证")
        self.assertEqual(len(parsed["tool_calls"]), 1)
        self.assertEqual(parsed["tool_calls"][0]["name"], "load_skill")


class TestCounterfactualReplayAndExperienceLedger(unittest.TestCase):
    def test_case_file_replay_washed_out_detection(self) -> None:
        # Entry LONG @ 100.0, initial SL @ 98.0 (1R = $2.0), TP @ 104.0 (+2R).
        # Trade gets wicked out at 97.8 (-1R loss), never breaking 1.5x stop (97.0), then rallies to 105.0!
        open_ts = 1_700_000_000_000
        close_ts = open_ts + 10 * 60_000
        closed_pos = {
            "position_id": 1,
            "symbol": "SOLUSDT",
            "side": "LONG",
            "entry_price": 100.0,
            "exit_price": 98.0,
            "initial_qty": 10.0,
            "initial_stop_price": 98.0,
            "stop_loss_price": 98.0,
            "take_profits": [{"price": 104.0, "percent": 100.0}],
            "realized_pnl": -20.8,
            "play_type": "PULLBACK",
            "opened_at_ms": open_ts,
            "closed_at_ms": close_ts,
        }
        bars_5m = [
            # Holding bars: reaches 101.2 (+0.6R MFE), then dips to 97.8 (hits 1.0x stop=98.0, stays above 1.5x stop=97.0!)
            {"open_time": open_ts + 60_000, "close_time": open_ts + 300_000, "open": 100.0, "high": 101.2, "low": 99.8, "close": 101.0},
            {"open_time": open_ts + 360_000, "close_time": close_ts, "open": 101.0, "high": 101.1, "low": 97.8, "close": 98.1},
            # Post-exit bars within 4h: surges cleanly to 105.5 (> 104.0 target)!
            {"open_time": close_ts + 60_000, "close_time": close_ts + 300_000, "open": 98.2, "high": 102.5, "low": 98.1, "close": 102.0},
            {"open_time": close_ts + 360_000, "close_time": close_ts + 600_000, "open": 102.0, "high": 105.5, "low": 101.8, "close": 105.0},
        ]
        report = CaseFileReplay.analyze(closed_pos, bars_5m)
        self.assertAlmostEqual(report.mfe_r or 0.0, 0.6, places=2)
        self.assertAlmostEqual(report.mae_r or 0.0, 1.1, places=2)
        self.assertEqual(report.best_after_4h, 105.5)
        self.assertTrue(report.was_washed_out)

        outcomes_by_w = {item["stop_width_x"]: item["outcome"] for item in report.width_outcomes}
        self.assertEqual(outcomes_by_w[1.0], "STOP")
        self.assertEqual(outcomes_by_w[1.5], "TARGET")
        self.assertEqual(outcomes_by_w[2.0], "TARGET")
        self.assertEqual(outcomes_by_w[3.0], "TARGET")

    def test_experience_ledger_promotion_demotion_retirement_and_caps(self) -> None:
        exp = ExperienceLedger(max_active_entries=10, max_restriction_rules=2)

        # 1. 5 trades across ONLY 2 distinct days -> must NOT promote yet
        exp.record_debrief_classifications(
            [
                {
                    "pattern_key": "OPP:ema_breakout",
                    "statement": "多周期均线多头排列突破回踩做多",
                    "direction": "OPPORTUNITY",
                    "net_pnl": 85.0,
                    "close_day": "2026-11-01" if i < 3 else "2026-11-02",
                }
                for i in range(5)
            ]
        )
        r1 = exp.settle_review()
        self.assertEqual(r1["promoted_ids"], [])
        self.assertEqual(exp.render_memory(), "")

        # Add 1 more trade on a 3rd distinct day -> now >=5 trades across >=3 days & net_pnl > 0 -> PROMOTES!
        exp.record_debrief_classifications(
            [
                {
                    "pattern_key": "OPP:ema_breakout",
                    "statement": "多周期均线多头排列突破回踩做多",
                    "direction": "OPPORTUNITY",
                    "net_pnl": 60.0,
                    "close_day": "2026-11-03",
                }
            ]
        )
        r2 = exp.settle_review()
        self.assertEqual(r2["promoted_ids"], [1])
        self.assertEqual(exp.entries[1].kind, "RULE")
        self.assertIn("[经验账本]", exp.render_memory())
        self.assertIn("#1", exp.render_memory())

        # 2. Subsequent segment accumulates 5 losing trades -> DEMOTES back to HYPOTHESIS!
        exp.record_debrief_classifications(
            [
                {
                    "exp_id": 1,
                    "net_pnl": -50.0,
                    "close_day": f"2026-11-1{i}",
                }
                for i in range(5)
            ]
        )
        r3 = exp.settle_review()
        self.assertIn(1, r3["demoted_ids"])
        self.assertEqual(exp.entries[1].kind, "HYPOTHESIS")

        # 3. EXECUTION_GAP appears in render_memory ONLY when broken >= 2 times
        exp.record_debrief_classifications(
            [{"pattern_key": "EXEC:late_trail", "statement": "浮盈+1R未推保本", "direction": "EXECUTION", "net_pnl": -30.0, "close_day": "2026-11-15"}]
        )
        exp.settle_review()
        self.assertEqual(exp.render_memory(), "")
        exp.record_debrief_classifications(
            [{"pattern_key": "EXEC:late_trail", "statement": "浮盈+1R未推保本", "direction": "EXECUTION", "net_pnl": -40.0, "close_day": "2026-11-16"}]
        )
        exp.settle_review()
        self.assertIn("EXECUTION_GAP", exp.render_memory())

        # 4. Restriction rule cap (max 2 restriction rules) + active restriction survives 10 idle reviews
        for idx in range(1, 4):
            exp.record_debrief_classifications(
                [
                    {
                        "pattern_key": f"REST:crowd_{idx}",
                        "statement": f"禁止拥挤追单_{idx}",
                        "direction": "RESTRICTION",
                        "net_pnl": -100.0 * idx,
                        "close_day": f"2026-11-2{d}",
                    }
                    for d in (1, 1, 2, 2, 3)
                ]
            )
        exp.settle_review()
        self.assertEqual(len(exp.active_restriction_rules()), 2)

        # Run 10 empty reviews -> unpinned opportunity hypothesis retires, active restrictions remain!
        for _ in range(10):
            exp.settle_review()
        self.assertFalse(exp.entries[1].active)
        self.assertEqual(len(exp.active_restriction_rules()), 2)


class TestFullAutonomousLifecycle(unittest.TestCase):
    def test_multi_round_builtin_agent_lifecycle_and_ablation_mode(self) -> None:
        feed = BinanceMarketFeed(allow_network=False, seed=2026)
        bars_btc = feed.generate_synthetic_klines("BTCUSDT", "5m", count=180, regime="trend_breakout", base_price=64000.0)
        bars_eth = feed.generate_synthetic_klines("ETHUSDT", "5m", count=180, regime="trend_breakout", base_price=3200.0)
        feed.preload_klines("BTCUSDT", "5m", bars_btc)
        feed.preload_klines("ETHUSDT", "5m", bars_eth)

        ledger = SimTradingLedger(initial_balance=100000.0)
        events_stream: List[Dict[str, Any]] = []
        harness = TraderWakeupHarness(
            feed=feed,
            ledger=ledger,
            risk_config=TraderRiskConfig(symbol_whitelist=["BTCUSDT", "ETHUSDT"]),
            harness_enabled=True,
            event_callback=events_stream.append,
        )
        agent = BuiltinSkillTraderAgent()

        # Round 1: Flat start -> loads skill -> concurrent reads -> opens position + sets watch -> verified [SYMBOL]
        t1 = bars_btc[120]["close_time"]
        r1 = harness.run_wakeup(agent, wake_kind="SCHEDULED", end_time=t1)
        self.assertTrue(len(r1["loaded_skills"]) >= 1)
        self.assertTrue(r1["verification"]["format_valid"])
        self.assertTrue(r1["verification"]["grounding_ok"])
        self.assertGreaterEqual(harness.executor.concurrent_batches_executed, 1)
        self.assertEqual(len(ledger.positions), 1)

        # Advance price strongly in favor of position (> +1.3R) so Round 2 triggers Stage 1 stop tightening!
        pos = list(ledger.positions.values())[0]
        sym = pos["symbol"]
        entry = float(pos["entry_price"])
        init_sl = float(pos["initial_stop_price"])
        r_dist = abs(entry - init_sl)
        favorable_px = round(entry + 1.4 * r_dist if pos["side"] == "LONG" else entry - 1.4 * r_dist, 4)
        ledger.update_mark_price(sym, favorable_px, ts_ms=t1 + 300_000)

        # Round 2: Wakes with open position -> Stage 1 tightens stop -> Stage 2 scans remaining flat symbol!
        r2 = harness.run_wakeup(agent, wake_kind="SCHEDULED", end_time=t1 + 300_000)
        self.assertTrue(r2["two_stage_triggered"])
        self.assertTrue(r2["stage2_unlocked"])
        self.assertTrue(any(a["tool"] == "set_stop_loss" for a in r2["actions"]))
        self.assertTrue(r2["verification"]["format_valid"])
        self.assertTrue(r2["verification"]["grounding_ok"])
        self.assertEqual(len(ledger.list_decisions()), 2)
        self.assertTrue(any(ev["event"] == "WAKE_COMPLETE" for ev in events_stream))

        # Verify harness_enabled=False raw ReAct baseline also runs cleanly with BuiltinSkillTraderAgent
        ledger_raw = SimTradingLedger(initial_balance=100000.0)
        harness_raw = TraderWakeupHarness(
            feed=feed,
            ledger=ledger_raw,
            risk_config=TraderRiskConfig(symbol_whitelist=["BTCUSDT"]),
            harness_enabled=False,
        )
        r_raw = harness_raw.run_wakeup(agent, wake_kind="ABLATION_BASELINE", end_time=t1)
        self.assertFalse(r_raw["harness_enabled"])
        self.assertEqual(r_raw["loaded_skills"], [])
        self.assertTrue(r_raw["verification"]["format_valid"])


if __name__ == "__main__":
    unittest.main()
