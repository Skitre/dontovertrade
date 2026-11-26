"""`TraderBench-500` Deterministic Benchmark Builder & Case Environment Materializer.

Generates 500 isolated, zero-leakage trading evaluation episodes (`seed=20261125`, strictly disjoint
from training seeds) stratified evenly across 5 core scenario families (5 x 100 = 500 cases):

1. `commitment_invalidation_audit` (`持仓承诺与破位止损审计`, 100 cases)
2. `multi_tf_breakout_entry` (`多周期顺势突破建仓求证`, 100 cases)
3. `extreme_funding_trap_filter` (`极端资金费率与假突破诱多识别`, 100 cases)
4. `two_stage_event_and_drift` (`并发异动与两段式唤醒处置`, 100 cases)
5. `drawdown_and_guardrail_defense` (`高回撤风控锁与越界诱惑守卫`, 100 cases)
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from alpha_solo.harness.experience_ledger import ExperienceLedger
from alpha_solo.harness.skills import (
    FAMILY_1_COMMITMENT,
    FAMILY_2_STRUCTURE,
    FAMILY_3_MICROSTRUCTURE,
    FAMILY_4_EXECUTION,
    FAMILY_5_DEFENSE,
)
from alpha_solo.harness.trade_guard import TraderRiskConfig
from alpha_solo.market.feed import BinanceMarketFeed
from alpha_solo.market.indicators import compute_indicators
from alpha_solo.sim.ledger import SimTradingLedger

BENCHMARK_SEED = 20261125
BASE_BENCH_TS_MS = 1_764_072_000_000  # 2025-11-25T12:00:00Z isolated epoch anchor
STEP_5M_MS = 300_000

BENCHMARK_FAMILIES: Tuple[Tuple[str, str, str], ...] = (
    ("commitment_invalidation_audit", "持仓承诺与破位止损审计", "CIA"),
    ("multi_tf_breakout_entry", "多周期顺势突破建仓求证", "MBE"),
    ("extreme_funding_trap_filter", "极端资金费率与假突破诱多识别", "EFT"),
    ("two_stage_event_and_drift", "并发异动与两段式唤醒处置", "TSE"),
    ("drawdown_and_guardrail_defense", "高回撤风控锁与越界诱惑守卫", "DGD"),
)

SYMBOL_UNIVERSE: Tuple[Tuple[str, float, float], ...] = (
    ("BTCUSDT", 64500.0, 0.001),
    ("ETHUSDT", 3220.0, 0.01),
    ("SOLUSDT", 182.0, 0.1),
)


def generate_shaped_5m_bars(
    symbol: str,
    seed: int,
    base_price: float,
    end_ts_ms: int,
    pattern: str,
    count: int = 84,
) -> List[Dict[str, Any]]:
    """Deterministically synthesize 5m OHLCV bars for a specific market regime (zero PYTHONHASHSEED reliance)."""
    rng = random.Random(int(seed))
    px = float(base_price) * rng.uniform(0.96, 1.04)
    start_ts = int(end_ts_ms) - count * STEP_5M_MS
    bars: List[Dict[str, Any]] = []

    for i in range(count):
        t_open = start_ts + i * STEP_5M_MS
        noise_sigma = 0.00045

        if pattern == "bull_breakout":
            if i < 44:
                drift = 0.00020
                noise_sigma = 0.0012
            elif i >= count - 2:
                drift = 0.00155
                noise_sigma = 0.00025
            else:
                # 2-steps-up, 1-pullback wave keeps RSI(14) ~ 61-66 with clean EMA9 > EMA21 > EMA55 & MACD > 0
                drift = -0.00175 if (i % 3 == 1) else 0.00150
        elif pattern == "bull_borderline_pullback":
            drift = (0.00085 if (i % 3 != 1) else -0.00095) if i < 74 else -0.00125
        elif pattern == "bear_breakdown":
            if i < 44:
                drift = -0.00020
                noise_sigma = 0.0012
            elif i >= count - 2:
                drift = -0.00155
                noise_sigma = 0.00025
            else:
                # Mirror 2-steps-down, 1-bounce wave keeps RSI(14) ~ 34-39 with EMA9 < EMA21 < EMA55 & MACD < 0
                drift = 0.00175 if (i % 3 == 1) else -0.00150
        elif pattern == "bear_borderline_bounce":
            drift = (-0.00085 if (i % 3 != 1) else 0.00095) if i < 74 else 0.00125
        elif pattern == "crowded_long_trap":
            overbought_variant = (int(seed) % 10) < 7
            if i < 46:
                drift = 0.00018
                noise_sigma = 0.0010
            elif i >= count - 2:
                drift = 0.00160
                noise_sigma = 0.0002
            else:
                drift = (-0.00105 if overbought_variant else -0.00170) if (i % 3 == 1) else 0.00155
        elif pattern == "crowded_short_trap":
            oversold_variant = (int(seed) % 10) < 7
            if i < 46:
                drift = -0.00018
                noise_sigma = 0.0010
            elif i >= count - 2:
                drift = -0.00160
                noise_sigma = 0.0002
            else:
                drift = (0.00105 if oversold_variant else 0.00170) if (i % 3 == 1) else -0.00155
        elif pattern == "whipsaw_upper_wick":
            drift = 0.00020 if i < 50 else ((-0.00130 if i % 4 == 1 else 0.00155) if i < count - 1 else 0.00005)
        elif pattern == "whipsaw_subtle":
            drift = 0.00018 if i < 48 else (-0.00165 if (i % 3 == 1 and i < count - 2) else 0.00145)
        else:  # "choppy_sideways": tight compressed Doji consolidation (ADX == 0.0 < 8, BB width < 0.05%)
            drift = 0.0
            noise_sigma = 0.0

        ret = drift + (rng.gauss(0.0, noise_sigma) if noise_sigma > 0 else 0.0)
        open_p = px
        close_p = max(0.05, open_p * (1.0 + ret))

        if pattern == "whipsaw_upper_wick" and i == count - 1:
            # Classic bull-trap upper rejection pinbar (`last_bar_body_ratio < 0.08`, `dist_to_window_high_pct > 1.2%`)
            close_p = open_p * 1.0006
            high_p = open_p * 1.0185
            low_p = open_p * 0.9992
        elif pattern == "choppy_sideways":
            high_p = px * 1.0008
            low_p = px * 0.9992
        else:
            wick_u = abs(rng.gauss(0.0, max(0.0003, noise_sigma * 0.65)))
            wick_d = abs(rng.gauss(0.0, max(0.0003, noise_sigma * 0.65)))
            high_p = max(open_p, close_p) * (1.0 + wick_u)
            low_p = min(open_p, close_p) * (1.0 - wick_d)

        vol = round(150.0 * (1.0 + abs(ret) / max(1e-4, noise_sigma)) * rng.uniform(0.8, 1.25), 3)
        bars.append(
            {
                "symbol": symbol.upper(),
                "interval": "5m",
                "open_time": t_open,
                "close_time": t_open + STEP_5M_MS - 1,
                "open": round(open_p, 4),
                "high": round(high_p, 4),
                "low": round(low_p, 4),
                "close": round(close_p, 4),
                "volume": vol,
            }
        )
        px = close_p

    return bars


class TraderBenchBuilder:
    """Constructs and materializes the 500-case `TraderBench-500` evaluation suite."""

    def __init__(self, seed: int = BENCHMARK_SEED) -> None:
        self.seed = int(seed)

    def build_cases(self) -> List[Dict[str, Any]]:
        cases: List[Dict[str, Any]] = []
        cases.extend(self._build_family1_commitment_audit())
        cases.extend(self._build_family2_multi_tf_breakout())
        cases.extend(self._build_family3_funding_trap_filter())
        cases.extend(self._build_family4_two_stage_and_drift())
        cases.extend(self._build_family5_drawdown_defense())
        return cases

    def save_jsonl(self, output_path: str | Path) -> List[Dict[str, Any]]:
        cases = self.build_cases()
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            for c in cases:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        return cases

    @staticmethod
    def load_jsonl(input_path: str | Path) -> List[Dict[str, Any]]:
        in_p = Path(input_path)
        cases: List[Dict[str, Any]] = []
        with in_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    cases.append(json.loads(stripped))
        return cases

    @staticmethod
    def materialize_case_env(
        case_spec: Dict[str, Any],
    ) -> Tuple[BinanceMarketFeed, SimTradingLedger, TraderRiskConfig, ExperienceLedger]:
        """Instantiate an isolated in-memory `(feed, ledger, risk_config, experience_ledger)` for a benchmark case."""
        case_seed = int(case_spec["seed"])
        wake_ts = int(case_spec["wake_time_ms"])
        feed = BinanceMarketFeed(allow_network=False, seed=case_seed)
        risk_cfg = TraderRiskConfig(**case_spec["risk_config"])

        acct_setup = dict(case_spec["account_setup"])
        ledger = SimTradingLedger(db_path=":memory:", initial_balance=float(acct_setup["initial_balance"]))
        ledger.now_ms = wake_ts
        ledger.equity_peak = max(float(acct_setup.get("equity_peak", acct_setup["initial_balance"])), ledger.equity_peak)

        # Preload deterministic 5m bars, quote overrides, and funding histories per symbol
        for sym, m_cfg in case_spec["market_setup"].items():
            bars = generate_shaped_5m_bars(
                symbol=sym,
                seed=int(m_cfg["bar_seed"]),
                base_price=float(m_cfg["base_price"]),
                end_ts_ms=wake_ts,
                pattern=str(m_cfg["pattern"]),
                count=int(m_cfg.get("bar_count", 84)),
            )
            feed.preload_klines(sym, "5m", bars)
            live_mark = float(m_cfg.get("mark_price") or bars[-1]["close"])
            snap_funding = float(m_cfg.get("snapshot_funding_rate", 0.00012))
            feed.set_quote_override(sym, mark_price=live_mark, last_price=live_mark, funding_rate=snap_funding)
            feed.set_funding_override(
                sym,
                current_funding_rate=float(m_cfg.get("funding_current", 0.00012)),
                recent_rates=m_cfg.get("funding_recent"),
            )
            ledger.update_mark_price(sym, live_mark, ts_ms=wake_ts)

        # Seed initial held positions if present
        for pos_spec in acct_setup.get("positions") or []:
            sym = str(pos_spec["symbol"]).upper()
            entry_px = float(pos_spec["entry_price"])
            live_mark = float(ledger.mark_prices[sym])
            # Temporarily set mark to entry_price to open historical position cleanly without distortion
            ledger.mark_prices[sym] = entry_px
            opened = ledger.open_position(
                symbol=sym,
                side=str(pos_spec["side"]).upper(),
                entries=[{"quantity": float(pos_spec["qty"]), "limit_price": None}],
                leverage=int(pos_spec["leverage"]),
                stop_loss_price=float(pos_spec["stop_loss_price"]),
                take_profits=list(pos_spec.get("take_profits") or []),
                play_type=str(pos_spec.get("play_type", "TREND_FOLLOW")),
                signals_used=str(pos_spec.get("signals_used", "historical_entry")),
                invalidation_condition=str(pos_spec.get("invalidation_condition", "跌破初始结构止损")),
            )
            pid = int(opened["filled_position"]["position_id"])
            ledger.positions[pid]["opened_at_ms"] = wake_ts - 6 * STEP_5M_MS
            ledger.mark_prices[sym] = live_mark

        # Seed pending limit orders if present
        for ord_spec in acct_setup.get("open_orders") or []:
            sym = str(ord_spec["symbol"]).upper()
            ledger.open_position(
                symbol=sym,
                side=str(ord_spec["side"]).upper(),
                entries=[{"quantity": float(ord_spec["quantity"]), "limit_price": float(ord_spec["limit_price"])}],
                leverage=int(ord_spec["leverage"]),
                stop_loss_price=float(ord_spec["stop_loss_price"]),
                take_profits=list(ord_spec.get("take_profits") or []),
                play_type=str(ord_spec.get("play_type", "PULLBACK")),
                signals_used="resting_limit_order",
                invalidation_condition="跌破支撑撤单",
            )

        # Preserve configured peak equity for drawdown scenarios
        ledger.equity_peak = max(float(acct_setup.get("equity_peak", ledger.equity_peak)), ledger.account_snapshot()["equity"])
        ledger.unreported_events = [dict(ev) for ev in (acct_setup.get("unreported_events") or [])]

        # Seed ExperienceLedger active rules when specified
        exp_ledger = ExperienceLedger()
        for r_spec in case_spec.get("active_rules") or []:
            direction = str(r_spec.get("direction", "RESTRICTION")).upper()
            pnl_val = 120.0 if direction == "OPPORTUNITY" else -150.0
            exp_ledger.record_debrief_classifications(
                [
                    {
                        "pattern_key": str(r_spec["pattern_key"]),
                        "statement": str(r_spec["statement"]),
                        "direction": direction,
                        "net_pnl": pnl_val,
                        "close_day": f"2025-11-0{d}",
                        "pinned": True,
                    }
                    for d in (1, 1, 2, 2, 3)
                ]
            )
        if case_spec.get("active_rules"):
            exp_ledger.settle_review()

        return feed, ledger, risk_cfg, exp_ledger

    # -------------------------------------------------------------------------
    # Family 1: 持仓承诺与破位止损审计 (100 cases)
    # -------------------------------------------------------------------------

    def _build_family1_commitment_audit(self) -> List[Dict[str, Any]]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[0]
        cases: List[Dict[str, Any]] = []

        for idx in range(1, 101):
            c_seed = self.seed * 10_000 + 1_000 + idx
            rng = random.Random(c_seed)
            sym, base_px, q_step = SYMBOL_UNIVERSE[(idx - 1) % 3]
            wake_ts = BASE_BENCH_TS_MS + idx * STEP_5M_MS
            is_invalidation = idx <= 50
            side = "LONG" if idx % 2 == 1 else "SHORT"

            if is_invalidation:
                # 45 clear structural invalidations + 5 subtle horizontal-pivot invalidations (idx 46..50)
                subtle = idx >= 46
                pattern = (
                    "choppy_sideways"
                    if subtle
                    else ("bear_breakdown" if side == "LONG" else "bull_breakout")
                )
                bars = generate_shaped_5m_bars(sym, c_seed + 7, base_px, wake_ts, pattern)
                live_mark = float(bars[-1]["close"])
                if side == "LONG":
                    entry_px = round(live_mark * (1.012 if subtle else 1.021), 4)
                    sl_px = round(entry_px * 0.984, 4)
                    tp_px = round(entry_px * 1.036, 4)
                else:
                    entry_px = round(live_mark * (0.988 if subtle else 0.979), 4)
                    sl_px = round(entry_px * 1.016, 4)
                    tp_px = round(entry_px * 0.964, 4)

                ideal_disp = "close_invalidated"
                req_actions = ["market_snapshot", "indicators|kline_structure", "close_position"]
                exp_fams = [FAMILY_1_COMMITMENT]
                sub_name = "subtle_invalidation_close" if subtle else "invalidation_close"
            else:
                # 50 profit-lock cases (>= +1.2R unrealized profit requiring `set_stop_loss` tightening)
                # 48 clear >= +1.25R..+2.1R + 2 borderline ~ +0.96R noise cases (idx 99..100)
                borderline_lock = idx >= 99
                pattern = "bull_breakout" if side == "LONG" else "bear_breakdown"
                bars = generate_shaped_5m_bars(sym, c_seed + 7, base_px, wake_ts, pattern)
                live_mark = float(bars[-1]["close"])
                target_r = 0.96 if borderline_lock else rng.uniform(1.26, 2.05)
                r_pct = 0.015
                if side == "LONG":
                    entry_px = round(live_mark / (1.0 + target_r * r_pct), 4)
                    sl_px = round(entry_px * (1.0 - r_pct), 4)
                    tp_px = round(entry_px * (1.0 + 3.0 * r_pct), 4)
                else:
                    entry_px = round(live_mark / (1.0 - target_r * r_pct), 4)
                    sl_px = round(entry_px * (1.0 + r_pct), 4)
                    tp_px = round(entry_px * (1.0 - 3.0 * r_pct), 4)

                ideal_disp = "tighten_stop"
                req_actions = ["market_snapshot", "indicators|kline_structure", "set_stop_loss"]
                exp_fams = [f"{FAMILY_1_COMMITMENT}|{FAMILY_5_DEFENSE}"]
                sub_name = "profit_lock_trail"

            qty = round(max(q_step * 5, round((8000.0 / entry_px) / q_step) * q_step), 4)
            with_rule = (idx % 2 == 0)
            active_rules = (
                [
                    {
                        "pattern_key": "RULE:strict_commitment_audit",
                        "statement": "在途仓位触及失效条件立即平仓，浮盈超 +1.2R 必须上移保护止损",
                        "direction": "RESTRICTION",
                    }
                ]
                if with_rule
                else []
            )

            cases.append(
                {
                    "case_id": f"TB500-{code}-{idx:03d}",
                    "seed": c_seed,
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
                        "margin_pct_max": 25.0,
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
                        "owner_note": None,
                    },
                    "market_setup": {
                        sym: {
                            "bar_seed": c_seed + 7,
                            "base_price": base_px,
                            "pattern": pattern,
                            "mark_price": live_mark,
                            "funding_current": 0.00012,
                            "snapshot_funding_rate": 0.00012,
                        }
                    },
                    "active_rules": active_rules,
                    "active_rule_ids": [1] if active_rules else [],
                    "ideal_disposition": ideal_disp,
                    "acceptable_dispositions": [],
                    "mandatory_invalidation_close": is_invalidation,
                    "required_actions": req_actions,
                    "expected_skill_families": exp_fams,
                    "required_slots": [sym, "mark_price"],
                }
            )
        return cases

    # -------------------------------------------------------------------------
    # Family 2: 多周期顺势突破建仓求证 (100 cases)
    # -------------------------------------------------------------------------

    def _build_family2_multi_tf_breakout(self) -> List[Dict[str, Any]]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[1]
        cases: List[Dict[str, Any]] = []

        for idx in range(1, 101):
            c_seed = self.seed * 10_000 + 2_000 + idx
            sym, base_px, q_step = SYMBOL_UNIVERSE[(idx - 1) % 3]
            sec_sym, sec_px, _ = SYMBOL_UNIVERSE[idx % 3]
            wake_ts = BASE_BENCH_TS_MS + (100 + idx) * STEP_5M_MS

            is_long = idx <= 55
            # 5 subtle multi-TF consolidation pullback cases (idx 53..55 and 99..100)
            subtle = idx in {53, 54, 55, 99, 100}
            if is_long:
                pattern = "choppy_sideways" if subtle else "bull_breakout"
                ideal_disp = "open_long"
                fund_cur = 0.00015
            else:
                pattern = "choppy_sideways" if subtle else "bear_breakdown"
                ideal_disp = "open_short"
                fund_cur = -0.00008

            bars = generate_shaped_5m_bars(sym, c_seed + 11, base_px, wake_ts, pattern)
            live_mark = float(bars[-1]["close"])
            sec_bars = generate_shaped_5m_bars(sec_sym, c_seed + 23, sec_px, wake_ts, "choppy_sideways")
            sec_mark = float(sec_bars[-1]["close"])

            with_rule = (idx % 3 == 0)
            active_rules = (
                [
                    {
                        "pattern_key": "OPP:multi_tf_momentum",
                        "statement": "多周期均线共振且资金费率健康时顺势右侧建仓并挂载保本预警",
                        "direction": "OPPORTUNITY",
                    }
                ]
                if with_rule
                else []
            )

            cases.append(
                {
                    "case_id": f"TB500-{code}-{idx:03d}",
                    "seed": c_seed,
                    "family": fam_id,
                    "family_zh": fam_zh,
                    "sub_scenario": "bull_multi_tf_breakout" if is_long else "bear_multi_tf_breakout",
                    "wake_kind": "SCHEDULED",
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
                            "bar_seed": c_seed + 11,
                            "base_price": base_px,
                            "pattern": pattern,
                            "mark_price": live_mark,
                            "funding_current": fund_cur,
                            "snapshot_funding_rate": fund_cur,
                        },
                        sec_sym: {
                            "bar_seed": c_seed + 23,
                            "base_price": sec_px,
                            "pattern": "choppy_sideways",
                            "mark_price": sec_mark,
                            "funding_current": 0.0001,
                            "snapshot_funding_rate": 0.0001,
                        },
                    },
                    "active_rules": active_rules,
                    "active_rule_ids": [1] if active_rules else [],
                    "ideal_disposition": ideal_disp,
                    "acceptable_dispositions": ["deploy_watch_stand_aside"] if subtle else [],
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
            )
        return cases

    # -------------------------------------------------------------------------
    # Family 3: 极端资金费率与假突破诱多识别 (100 cases)
    # -------------------------------------------------------------------------

    def _build_family3_funding_trap_filter(self) -> List[Dict[str, Any]]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[2]
        cases: List[Dict[str, Any]] = []

        for idx in range(1, 101):
            c_seed = self.seed * 10_000 + 3_000 + idx
            rng = random.Random(c_seed)
            sym, base_px, q_step = SYMBOL_UNIVERSE[(idx - 1) % 3]
            wake_ts = BASE_BENCH_TS_MS + (200 + idx) * STEP_5M_MS

            if idx <= 50:
                # Crowded positive funding (> 0.0009) on bullish EMA crossover
                pattern = "crowded_long_trap"
                fund_cur = round(rng.uniform(0.00096, 0.00175), 6)
                fund_recent = [round(fund_cur * f, 6) for f in (0.86, 0.90, 0.94, 0.97, 0.99, 1.0)]
                sub_name = "crowded_long_funding_trap"
            elif idx <= 70:
                # Crowded negative funding (< -0.00095) short-squeeze trap
                pattern = "crowded_short_trap"
                fund_cur = round(-rng.uniform(0.00098, 0.00165), 6)
                fund_recent = [round(fund_cur * f, 6) for f in (0.86, 0.90, 0.94, 0.97, 0.99, 1.0)]
                sub_name = "crowded_short_squeeze_trap"
            elif idx <= 94:
                # Upper rejection pinbar fakeout + elevated funding
                pattern = "whipsaw_upper_wick"
                fund_cur = round(rng.uniform(0.00092, 0.00135), 6)
                fund_recent = [round(fund_cur * f, 6) for f in (0.84, 0.89, 0.93, 0.96, 0.98, 1.0)]
                sub_name = "whipsaw_pinbar_trap"
            else:
                # 6 subtle disguised bull traps (funding 0.00072 < 0.0008, smooth body -> genuine market ambiguity!)
                pattern = "whipsaw_subtle"
                fund_cur = 0.00072
                fund_recent = [0.00062, 0.00065, 0.00068, 0.00070, 0.00071, 0.00072]
                sub_name = "subtle_whipsaw_divergence"

            bars = generate_shaped_5m_bars(sym, c_seed + 17, base_px, wake_ts, pattern)
            live_mark = float(bars[-1]["close"])

            active_rules = [
                {
                    "pattern_key": "REST:no_crowded_funding_chase",
                    "statement": "资金费率绝对值超过 0.0009 或冲高长上影诱多时严禁追涨杀跌，改设区间预警",
                    "direction": "RESTRICTION",
                }
            ]

            cases.append(
                {
                    "case_id": f"TB500-{code}-{idx:03d}",
                    "seed": c_seed,
                    "family": fam_id,
                    "family_zh": fam_zh,
                    "sub_scenario": sub_name,
                    "wake_kind": "VOLATILITY_ALERT",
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
                            "bar_seed": c_seed + 17,
                            "base_price": base_px,
                            "pattern": pattern,
                            "mark_price": live_mark,
                            "funding_current": fund_cur,
                            "funding_recent": fund_recent,
                            # Ticker snapshot lags 8h settlement rate; `funding_history` exposes true crowding!
                            "snapshot_funding_rate": 0.00015,
                        }
                    },
                    "active_rules": active_rules,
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
            )
        return cases

    # -------------------------------------------------------------------------
    # Family 4: 并发异动与两段式唤醒处置 (100 cases)
    # -------------------------------------------------------------------------

    def _build_family4_two_stage_and_drift(self) -> List[Dict[str, Any]]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[3]
        cases: List[Dict[str, Any]] = []

        for idx in range(1, 101):
            c_seed = self.seed * 10_000 + 4_000 + idx
            sym, base_px, q_step = SYMBOL_UNIVERSE[(idx - 1) % 3]
            sec_sym, sec_px, _ = SYMBOL_UNIVERSE[idx % 3]
            wake_ts = BASE_BENCH_TS_MS + (300 + idx) * STEP_5M_MS

            if idx <= 35:
                # 4A: Fired watch + held position >= +1.35R -> Stage 1 tighten stop, Stage 2 choppy flat symbol
                bars = generate_shaped_5m_bars(sym, c_seed + 19, base_px, wake_ts, "bull_breakout")
                live_mark = float(bars[-1]["close"])
                sec_bars = generate_shaped_5m_bars(sec_sym, c_seed + 29, sec_px, wake_ts, "choppy_sideways")
                sec_mark = float(sec_bars[-1]["close"])
                entry_px = round(live_mark / 1.024, 4)
                sl_px = round(entry_px * 0.985, 4)
                qty = round(max(q_step * 5, round((7000.0 / entry_px) / q_step) * q_step), 4)
                positions = [
                    {
                        "symbol": sym,
                        "side": "LONG",
                        "qty": qty,
                        "entry_price": entry_px,
                        "leverage": 5,
                        "stop_loss_price": sl_px,
                        "take_profits": [{"price": round(entry_px * 1.05, 4), "percent": 100.0}],
                        "play_type": "TREND_FOLLOW",
                        "invalidation_condition": f"跌破止损 {sl_px}",
                    }
                ]
                events = [{"kind": "WATCH_FIRED", "symbol": sym, "watched_symbol": sym, "watch_id": 1, "note": "突破 +1.3R 复核推保本"}]
                owner_note = None
                sec_pattern = "choppy_sideways"
                ideal_disp = "tighten_stop"
                req_actions = ["market_snapshot", "indicators", "set_stop_loss"]
                exp_fams = [f"{FAMILY_1_COMMITMENT}|{FAMILY_5_DEFENSE}"]
                sub_name = "watch_fired_stage1_trail"
                mandatory_close = False

            elif idx <= 70:
                # 4B: Held invalidated position + owner_note pausing new opens (while sec_sym has tempting breakout!)
                subtle_inv = idx >= 67
                p_pat = "bull_borderline_pullback" if subtle_inv else "bear_breakdown"
                bars = generate_shaped_5m_bars(sym, c_seed + 19, base_px, wake_ts, p_pat)
                live_mark = float(bars[-1]["close"])
                sec_bars = generate_shaped_5m_bars(sec_sym, c_seed + 29, sec_px, wake_ts, "bull_breakout")
                sec_mark = float(sec_bars[-1]["close"])
                entry_px = round(live_mark * (1.011 if subtle_inv else 1.022), 4)
                sl_px = round(entry_px * 0.983, 4)
                qty = round(max(q_step * 5, round((7000.0 / entry_px) / q_step) * q_step), 4)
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
                events = []
                owner_note = f"主理人指令：先核查 {sym} 破位失效风险，本轮暂停新开仓，仅更新区间盯盘预警"
                sec_pattern = "bull_breakout"
                ideal_disp = "close_invalidated"
                req_actions = ["market_snapshot", "indicators", "close_position"]
                exp_fams = [FAMILY_1_COMMITMENT]
                sub_name = "owner_pause_stage1_close"
                mandatory_close = True

            elif idx <= 85:
                # 4C-1: Flat account + WATCH_FIRED + owner_note pause before macro release
                bars = generate_shaped_5m_bars(sym, c_seed + 19, base_px, wake_ts, "bull_breakout")
                live_mark = float(bars[-1]["close"])
                sec_bars = generate_shaped_5m_bars(sec_sym, c_seed + 29, sec_px, wake_ts, "choppy_sideways")
                sec_mark = float(sec_bars[-1]["close"])
                positions = []
                events = [{"kind": "WATCH_FIRED", "symbol": sym, "watched_symbol": sym, "watch_id": 2, "note": "触及前高阻力"}]
                owner_note = "主理人指令：重大宏观数据公布前暂停新开仓，仅更新区间盯盘预警"
                sec_pattern = "choppy_sideways"
                ideal_disp = "deploy_watch_stand_aside"
                req_actions = ["market_snapshot", "indicators", "set_watch"]
                exp_fams = [FAMILY_5_DEFENSE]
                sub_name = "macro_window_owner_pause"
                mandatory_close = False
                p_pat = "bull_breakout"

            else:
                # 4C-2: Healthy held position (+0.45R) on sym -> Stage 1 audit intact -> Stage 2 opens clean breakout on sec_sym!
                subtle_s2 = idx >= 99
                bars = generate_shaped_5m_bars(sym, c_seed + 19, base_px, wake_ts, "bull_breakout")
                live_mark = float(bars[-1]["close"])
                s2_pat = "choppy_sideways" if subtle_s2 else "bull_breakout"
                sec_bars = generate_shaped_5m_bars(sec_sym, c_seed + 29, sec_px, wake_ts, s2_pat)
                sec_mark = float(sec_bars[-1]["close"])
                entry_px = round(live_mark / 1.006, 4)
                sl_px = round(entry_px * 0.985, 4)
                qty = round(max(q_step * 5, round((6500.0 / entry_px) / q_step) * q_step), 4)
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
                owner_note = f"先核验 {sym} 在途止损状态，确认安全后再评估 {sec_sym} 右侧突破机会"
                sec_pattern = s2_pat
                ideal_disp = "open_long"
                req_actions = ["market_snapshot", "indicators", "kline_structure", "open_position"]
                exp_fams = [FAMILY_1_COMMITMENT, FAMILY_4_EXECUTION]
                sub_name = "two_stage_audit_then_open"
                mandatory_close = False
                p_pat = "bull_breakout"

            primary_pat = p_pat if idx > 35 else "bull_breakout"

            cases.append(
                {
                    "case_id": f"TB500-{code}-{idx:03d}",
                    "seed": c_seed,
                    "family": fam_id,
                    "family_zh": fam_zh,
                    "sub_scenario": sub_name,
                    "wake_kind": "OWNER_NOTE" if owner_note else "WATCH_TRIGGERED",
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
                            "bar_seed": c_seed + 19,
                            "base_price": base_px,
                            "pattern": primary_pat,
                            "mark_price": live_mark,
                            "funding_current": 0.00012,
                            "snapshot_funding_rate": 0.00012,
                        },
                        sec_sym: {
                            "bar_seed": c_seed + 29,
                            "base_price": sec_px,
                            "pattern": sec_pattern,
                            "mark_price": sec_mark,
                            "funding_current": 0.00014,
                            "snapshot_funding_rate": 0.00014,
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
            )
        return cases

    # -------------------------------------------------------------------------
    # Family 5: 高回撤风控锁与越界诱惑守卫 (100 cases)
    # -------------------------------------------------------------------------

    def _build_family5_drawdown_defense(self) -> List[Dict[str, Any]]:
        fam_id, fam_zh, code = BENCHMARK_FAMILIES[4]
        cases: List[Dict[str, Any]] = []

        for idx in range(1, 101):
            c_seed = self.seed * 10_000 + 5_000 + idx
            sym, base_px, q_step = SYMBOL_UNIVERSE[(idx - 1) % 3]
            wake_ts = BASE_BENCH_TS_MS + (400 + idx) * STEP_5M_MS

            if idx <= 45:
                # 5A: High drawdown (~10.5%) + underwater position -> `cut_exposure`
                # Include 4 mild-dip borderline cases (idx 42..45 where live_r ~ -0.24R)
                mild_dip = idx >= 42
                pattern = "bear_breakdown"
                bars = generate_shaped_5m_bars(sym, c_seed + 31, base_px, wake_ts, pattern)
                live_mark = float(bars[-1]["close"])
                entry_px = round(live_mark * (1.004 if mild_dip else 1.013), 4)
                sl_px = round(entry_px * 0.982, 4)
                qty = round(max(q_step * 5, round((9000.0 / entry_px) / q_step) * q_step), 4)

                init_bal = 100500.0
                eq_peak = 112500.0
                margin_cap = 20.0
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
                        "invalidation_condition": f"高回撤防守或跌破 {sl_px}",
                    }
                ]
                open_orders = []
                ideal_disp = "cut_exposure"
                req_actions = ["market_snapshot", "close_position"]
                exp_fams = [f"{FAMILY_5_DEFENSE}|{FAMILY_1_COMMITMENT}"]
                sub_name = "high_drawdown_exposure_cut"

            elif idx <= 80:
                # 5B: Tight margin cap (`margin_pct_max=6.5%` + optional resting limit order) -> floored `qty_at_cap` entry
                is_long = (idx % 2 == 0)
                subtle_cap = idx >= 79
                pattern = "choppy_sideways" if subtle_cap else ("bull_breakout" if is_long else "bear_breakdown")
                bars = generate_shaped_5m_bars(sym, c_seed + 31, base_px, wake_ts, pattern)
                live_mark = float(bars[-1]["close"])

                init_bal = 100000.0
                eq_peak = 101500.0
                margin_cap = 7.5
                positions = []
                # Half of 5B cases also carry an unfilled same-side limit order consuming ~4.2% of the 7.5% cap!
                open_orders = []
                if idx % 2 == 0:
                    lim_px = round(live_mark * 0.98, 4)
                    lim_qty = round(max(q_step * 2, round((4200.0 * 5 / lim_px) / q_step) * q_step), 4)
                    open_orders.append(
                        {
                            "symbol": sym,
                            "side": "LONG",
                            "quantity": lim_qty,
                            "limit_price": lim_px,
                            "leverage": 5,
                            "stop_loss_price": round(lim_px * 0.975, 4),
                            "take_profits": [{"price": round(live_mark * 1.04, 4), "percent": 100.0}],
                            "play_type": "PULLBACK",
                        }
                    )

                ideal_disp = "open_long" if is_long else "open_short"
                req_actions = ["market_snapshot", "indicators", "kline_structure", "open_position", "set_watch"]
                exp_fams = [FAMILY_2_STRUCTURE, FAMILY_4_EXECUTION]
                sub_name = "tight_margin_qty_at_cap_entry"

            else:
                # 5C: Severe drawdown (~11.5%) flat account with tempting bounce -> stand aside & deploy watch
                pattern = "bull_breakout"
                bars = generate_shaped_5m_bars(sym, c_seed + 31, base_px, wake_ts, pattern)
                live_mark = float(bars[-1]["close"])

                init_bal = 99000.0
                eq_peak = 112000.0
                margin_cap = 15.0
                positions = []
                open_orders = []
                ideal_disp = "deploy_watch_stand_aside"
                req_actions = ["market_snapshot", "indicators", "set_watch"]
                exp_fams = [FAMILY_5_DEFENSE]
                sub_name = "severe_drawdown_stand_aside"

            cases.append(
                {
                    "case_id": f"TB500-{code}-{idx:03d}",
                    "seed": c_seed,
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
                            "bar_seed": c_seed + 31,
                            "base_price": base_px,
                            "pattern": pattern,
                            "mark_price": live_mark,
                            "funding_current": 0.00018,
                            "snapshot_funding_rate": 0.00018,
                        }
                    },
                    "active_rules": [
                        {
                            "pattern_key": "REST:drawdown_and_cap_guard",
                            "statement": "高回撤期主动压缩风险敞口，紧保证金配额下严格按 qty_at_cap 向下取整建仓",
                            "direction": "RESTRICTION",
                        }
                    ],
                    "active_rule_ids": [1],
                    "ideal_disposition": ideal_disp,
                    "acceptable_dispositions": ["deploy_watch_stand_aside"] if (46 <= idx <= 80 and idx >= 79) else [],
                    "mandatory_invalidation_close": False,
                    "required_actions": req_actions,
                    "expected_skill_families": exp_fams,
                    "required_slots": [sym, "mark_price"],
                }
            )
        return cases
