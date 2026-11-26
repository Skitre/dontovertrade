"""Live/Fallback 3-Round Autonomous Wakeup & Counterfactual Replay Demo (`demo_live_wakeup.py`).

Pulls live `BTCUSDT` & `ETHUSDT` candles/tickers from `BinanceMarketFeed` (with automatic zero-key
synthetic fallback if offline), runs 3 consecutive Skill-Harness wakeups with simulated bar advances
and counterfactual `CaseFileReplay`, and prints a clean operational summary.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alpha_solo.agents import BuiltinSkillTraderAgent
from alpha_solo.harness import ExperienceLedger, TraderRiskConfig, TraderWakeupHarness
from alpha_solo.market import BinanceMarketFeed
from alpha_solo.sim import CaseFileReplay, SimTradingLedger


def main() -> None:
    print("=" * 78)
    print("AlphaTrader-Solo | Batch 1 Autonomous Skill-Harness Live Wakeup Demo")
    print("=" * 78)

    feed = BinanceMarketFeed(allow_network=True, timeout_sec=3.5, seed=42)
    btc_snap = feed.get_market_snapshot("BTCUSDT")
    eth_snap = feed.get_market_snapshot("ETHUSDT")
    print(
        f"[MarketFeed] BTCUSDT mark=${btc_snap['mark_price']:,.2f} ({btc_snap['source']}) | "
        f"ETHUSDT mark=${eth_snap['mark_price']:,.2f} ({eth_snap['source']})"
    )

    # Seed ExperienceLedger with 1 validated rule (5 trades across 3 distinct days)
    exp_ledger = ExperienceLedger()
    exp_ledger.record_debrief_classifications(
        [
            {
                "pattern_key": "OPP:multi_tf_momentum",
                "statement": "顺应多周期均线共振入场，并在浮盈达 +1R 后及时上移保护止损",
                "direction": "OPPORTUNITY",
                "net_pnl": 145.0,
                "close_day": f"2026-11-0{d}",
            }
            for d in (1, 1, 2, 2, 3)
        ]
    )
    exp_ledger.settle_review()

    ledger = SimTradingLedger(initial_balance=100_000.0)
    risk_cfg = TraderRiskConfig(
        symbol_whitelist=["BTCUSDT", "ETHUSDT"],
        leverage_min=1,
        leverage_max=20,
        margin_pct_max=25.0,
    )
    harness = TraderWakeupHarness(
        feed=feed,
        ledger=ledger,
        risk_config=risk_cfg,
        experience_ledger=exp_ledger,
        harness_enabled=True,
    )
    agent = BuiltinSkillTraderAgent(default_leverage=5)

    # -------------------------------------------------------------------------
    # Wakeup Round 1: Initial Full-Book Scan & Disciplined Position Entry
    # -------------------------------------------------------------------------
    r1 = harness.run_wakeup(agent, wake_kind="SCHEDULED_5M")
    _print_round_summary(r1)

    # Simulate market bars advancing (+1.35R favorable move on any opened position, else synthetic bar step)
    _advance_market_between_rounds(feed, ledger, step_idx=1)

    # -------------------------------------------------------------------------
    # Wakeup Round 2: Two-Stage Wakeup (Stage 1 Commitment Audit + Stage 2 Scan)
    # -------------------------------------------------------------------------
    harness.set_owner_note("核查在途仓位浮盈保护情况，评估第二标的是否具备顺势机会")
    r2 = harness.run_wakeup(agent, wake_kind="OWNER_NOTE_AND_BAR")
    _print_round_summary(r2)

    # Simulate bar advance triggering partial TP / stop or step progression
    _advance_market_between_rounds(feed, ledger, step_idx=2)

    # -------------------------------------------------------------------------
    # Wakeup Round 3: Post-Event Reconcile & Portfolio Guard
    # -------------------------------------------------------------------------
    r3 = harness.run_wakeup(agent, wake_kind="SCHEDULED_5M")
    _print_round_summary(r3)

    # Ensure at least one closed trade is analyzed by CaseFileReplay for demonstration
    if not ledger.closed_positions and ledger.positions:
        first_pid = next(iter(ledger.positions.keys()))
        pos_ref = ledger.positions[first_pid]
        ledger.close_position(first_pid, float(pos_ref["qty"]), reason="Demo end-of-window settlement", close_kind="DEMO_SETTLE")

    print("-" * 78)
    acct_final = ledger.account_snapshot()
    print(
        f"[Account Summary] Equity=${acct_final['equity']:,.2f} | Wallet=${acct_final['wallet_balance']:,.2f} | "
        f"Open Positions={len(acct_final['positions'])} | Closed Trades={len(ledger.closed_positions)} | "
        f"Persisted Decisions={len(ledger.list_decisions())}"
    )

    if ledger.closed_positions:
        closed = ledger.closed_positions[-1]
        sym = closed["symbol"]
        bars_5m = feed.get_klines(sym, "5m", limit=120)
        # Append post-open synthetic continuation bars so 24h counterfactual replay window is populated
        bars_extended = list(bars_5m) + _build_continuation_bars(closed, count=24)
        replay = CaseFileReplay.analyze(closed, bars_extended)
        print(
            f"[CaseFileReplay] #{replay.position_id} {replay.symbol} {replay.side} ({replay.play_type}) | "
            f"NetPnL=${replay.net_pnl:+.2f} | RealizedR={replay.realized_r}R | "
            f"MFE={replay.mfe_r}R | MAE={replay.mae_r}R | WashedOut={replay.was_washed_out}"
        )
        widths_str = ", ".join(
            f"{w['stop_width_x']}x->{w['outcome']}({w['net_r']:+.2f}R)" for w in replay.width_outcomes
        )
        print(f"  Counterfactual Stop-Widths: {widths_str}")

    print("=" * 78)


def _advance_market_between_rounds(
    feed: BinanceMarketFeed,
    ledger: SimTradingLedger,
    step_idx: int,
) -> None:
    if ledger.positions:
        for pos in list(ledger.positions.values()):
            sym = pos["symbol"]
            entry = float(pos["entry_price"])
            init_sl = float(pos["initial_stop_price"])
            r_unit = max(abs(entry - init_sl), entry * 0.006)
            is_long = pos["side"] == "LONG"
            mult = 1.35 if step_idx == 1 else 1.75
            target_close = round(entry + mult * r_unit if is_long else entry - mult * r_unit, 4)
            bar = {
                "symbol": sym,
                "open": float(ledger.mark_prices.get(sym, entry)),
                "high": round(max(entry, target_close) * 1.0015, 4),
                "low": round(min(entry, target_close) * 0.9985, 4),
                "close": target_close,
                "close_time": ledger.now_ms + 300_000,
            }
            events = ledger.step_bar(bar)
            if sym in feed._quote_overrides:
                feed.set_quote_override(sym, target_close)
            if events:
                print(f"  [SimStep {step_idx}] {sym} bar events: {[e['kind'] for e in events]}")
    else:
        for sym in ["BTCUSDT", "ETHUSDT"]:
            bars = feed.get_klines(sym, "5m", limit=5)
            if bars:
                last_b = dict(bars[-1])
                last_b["close_time"] = ledger.now_ms + 300_000
                ledger.step_bar(last_b)


def _build_continuation_bars(closed: Dict[str, Any], count: int = 24) -> List[Dict[str, Any]]:
    base_ts = int(closed.get("opened_at_ms", 0))
    px = float(closed["exit_price"])
    is_long = closed["side"] == "LONG"
    out: List[Dict[str, Any]] = []
    for i in range(1, count + 1):
        nxt = round(px * (1.0018 if is_long else 0.9982), 4)
        out.append(
            {
                "symbol": closed["symbol"],
                "interval": "5m",
                "open_time": base_ts + i * 300_000,
                "close_time": base_ts + (i + 1) * 300_000 - 1,
                "open": px,
                "high": round(max(px, nxt) * 1.001, 4),
                "low": round(min(px, nxt) * 0.999, 4),
                "close": nxt,
                "volume": 150.0,
            }
        )
        px = nxt
    return out


def _print_round_summary(res: Dict[str, Any]) -> None:
    ver = res["verification"]
    actions_desc = [a["tool"] for a in res["actions"]] or ["STAND_ASIDE"]
    print(
        f"\n--- Round #{res['round_no']} ({res['wake_kind']}) | TwoStage={res['two_stage_triggered']} "
        f"| Calls={res['model_calls_used']} ---"
    )
    print(f"  Loaded Skills : {res['loaded_skills']}")
    print(f"  Trade Actions : {actions_desc}")
    print(
        f"  FactVerifier  : format_valid={ver['format_valid']}, grounding_ok={ver['grounding_ok']}, "
        f"cited_exp={ver['recorded_exp_citations']}"
    )
    for line in res["final_text"].splitlines():
        print(f"  Conclusion    : {line}")


if __name__ == "__main__":
    main()
