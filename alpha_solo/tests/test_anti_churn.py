"""Unit tests for the Anti-Churn ('戒手痒防磨损') Guardrails & Cockpit toggle."""

from __future__ import annotations

import unittest

from alpha_solo.harness.tools import TraderToolExecutor
from alpha_solo.harness.trade_guard import TradeGuard, TraderRiskConfig
from alpha_solo.market.feed import BinanceMarketFeed
from alpha_solo.server.cockpit_service import CockpitService
from alpha_solo.sim.ledger import SimTradingLedger


class TestAntiChurnGuardrails(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = BinanceMarketFeed(allow_network=False, seed=42)
        self.ledger = SimTradingLedger(db_path=":memory:", initial_balance=100000.0)
        self.ledger.update_mark_price("BTCUSDT", 65000.0, ts_ms=1_700_000_000_000)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_min_atr_stop_width_and_choppy_adx_market_chase_block(self) -> None:
        cfg = TraderRiskConfig(
            min_stop_atr_mult=1.0,
            reentry_cooldown_sec=300,
            min_hold_before_manual_close_sec=180,
            min_market_entry_adx=18.0,
        )
        guard = TradeGuard(cfg)
        acct = self.ledger.account_snapshot()

        # 1. Low ADX (< 18) blocks market entry, suggests passive Maker limit or set_watch
        err_adx = guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.1, "limit_price": None}],
            leverage=5,
            stop_loss_price=64000.0,
            take_profits=None,
            play_type="RANGE",
            invalidation_condition="跌破 64000 离场",
            mark_price=65000.0,
            atr14=180.0,
            adx14=12.5,
            now_ms=1_700_000_000_000,
        )
        self.assertIsNotNone(err_adx)
        self.assertIn("震荡期禁追市价单拦截", err_adx or "")

        # Passive Maker limit entry in low ADX is allowed!
        ok_maker = guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.1, "limit_price": 64800.0}],
            leverage=5,
            stop_loss_price=64500.0,
            take_profits=None,
            play_type="RANGE",
            invalidation_condition="跌破 64500 离场",
            mark_price=65000.0,
            atr14=180.0,
            adx14=12.5,
            now_ms=1_700_000_000_000,
        )
        self.assertIsNone(ok_maker)

        # 2. Narrow stop (< 1.0 * ATR14) rejected with actionable stop distance guidance
        err_narrow = guard.validate_open(
            account=acct,
            symbol="BTCUSDT",
            side="LONG",
            entries=[{"quantity": 0.1, "limit_price": None}],
            leverage=5,
            stop_loss_price=64950.0,  # distance = 50 < ATR 180
            take_profits=None,
            play_type="TREND_FOLLOW",
            invalidation_condition="跌破 64950 离场",
            mark_price=65000.0,
            atr14=180.0,
            adx14=24.0,
            now_ms=1_700_000_000_000,
        )
        self.assertIsNotNone(err_narrow)
        self.assertIn("贴脸窄止损拦截", err_narrow or "")

    def test_min_hold_lock_and_reentry_cooldown_in_executor(self) -> None:
        cfg = TraderRiskConfig(
            min_stop_atr_mult=0.0,
            reentry_cooldown_sec=300,
            min_hold_before_manual_close_sec=180,
            min_market_entry_adx=0.0,
        )
        executor = TraderToolExecutor(feed=self.feed, ledger=self.ledger, guard=TradeGuard(cfg))
        executor.begin_round()

        open_res = executor.execute_one(
            "open_position",
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "entries": [{"quantity": 0.1, "limit_price": None}],
                "leverage": 5,
                "stop_loss_price": 64400.0,
                "play_type": "TREND_FOLLOW",
                "invalidation_condition": "跌破 64400 止损",
            },
        )
        self.assertTrue(open_res["ok"])
        pid = open_res["result"]["filled_position"]["position_id"]

        # Only 25 seconds elapsed -> nervous manual close is blocked!
        self.ledger.update_mark_price("BTCUSDT", 64980.0, ts_ms=1_700_000_025_000)
        executor.execute_one("get_account", {})
        nervous_close = executor.execute_one("close_position", {"position_id": pid, "reason": "轻微抖动"})
        self.assertFalse(nervous_close["ok"])
        self.assertIn("持仓防抖锁拦截", nervous_close["error"])

        # After 200 seconds (>= 180s) -> manual close succeeds
        self.ledger.update_mark_price("BTCUSDT", 65050.0, ts_ms=1_700_000_200_000)
        executor.execute_one("get_account", {})
        clean_close = executor.execute_one("close_position", {"position_id": pid, "reason": "正常止盈结案"})
        self.assertTrue(clean_close["ok"])

        # Immediate re-entry 30s after close (< 300s cooldown) -> blocked!
        self.ledger.update_mark_price("BTCUSDT", 65060.0, ts_ms=1_700_000_230_000)
        executor.execute_one("get_account", {})
        churn_reopen = executor.execute_one(
            "open_position",
            {
                "symbol": "BTCUSDT",
                "side": "SHORT",
                "entries": [{"quantity": 0.1, "limit_price": None}],
                "leverage": 5,
                "stop_loss_price": 65600.0,
                "play_type": "REVERSAL",
                "invalidation_condition": "突破 65600 止损",
            },
        )
        self.assertFalse(churn_reopen["ok"])
        self.assertIn("换手冷却锁拦截", churn_reopen["error"])

    def test_cockpit_service_anti_churn_default_and_toggle(self) -> None:
        svc = CockpitService(db_path=":memory:", allow_network=False)
        try:
            snap_on = svc.get_config_snapshot()
            self.assertTrue(snap_on["anti_churn_enabled"])
            self.assertEqual(snap_on["risk_config"]["reentry_cooldown_sec"], 300)

            svc.update_config({"anti_churn_enabled": False})
            snap_off = svc.get_config_snapshot()
            self.assertFalse(snap_off["anti_churn_enabled"])
            self.assertEqual(snap_off["risk_config"]["reentry_cooldown_sec"], 0)

            # Verify server-persisted autopilot_enabled & autopilot_mode across state fetches
            self.assertFalse(snap_off["autopilot_enabled"])
            svc.update_config({"autopilot_enabled": True, "autopilot_mode": "bar_close"})
            state_after = svc.get_state()
            self.assertTrue(state_after["config"]["autopilot_enabled"])
            self.assertEqual(state_after["config"]["autopilot_mode"], "bar_close")
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
