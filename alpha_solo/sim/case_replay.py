"""24h Counterfactual Case Replay (`CaseFileReplay`), faithfully ported from wtfibought `CaseFileBuilder.java`.

Computes from 5m klines:
1. Realized R-multiple (`R = |entry_price - initial_stop_loss| * qty`).
2. Path Metrics during holding window: `mfe_price`, `mfe_r`, `mae_price`, `mae_r`, `minutes_to_half_r`, `minutes_to_1r`.
3. Post-exit 4h / 24h best favorable price (`best_after_4h`, `best_after_24h` — checks whether trader sold too early / got washed out!).
4. Counterfactual Unmanaged Replay across 4 stop-loss widths (`1.0x`, `1.5x`, `2.0x`, `3.0x` original R):
   Determines whether holding passively with wider/original stop hits `TARGET`, `STOP`, or `OPEN` within 24h, and its net R!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

STOP_WIDTHS = [1.0, 1.5, 2.0, 3.0]
TAKER_FEE_RATE = 0.0004


@dataclass
class ReplayReport:
    position_id: int
    symbol: str
    side: str
    play_type: str
    entry_price: float
    exit_price: float
    initial_stop_price: float
    risk_per_unit: float
    net_pnl: float
    realized_r: Optional[float]
    mfe_price: Optional[float]
    mfe_r: Optional[float]
    mae_price: Optional[float]
    mae_r: Optional[float]
    minutes_to_half_r: Optional[float]
    minutes_to_1r: Optional[float]
    best_after_4h: Optional[float]
    best_after_24h: Optional[float]
    was_washed_out: bool
    width_outcomes: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CaseFileReplay:
    """Pure-code objective trade path & counterfactual evaluator used by Debrief, ExperienceLedger, and RL OPD."""

    @staticmethod
    def analyze(closed_pos: Dict[str, Any], bars_5m: List[Dict[str, Any]]) -> ReplayReport:
        side = str(closed_pos["side"]).upper()
        is_long = side == "LONG"
        entry = float(closed_pos["entry_price"])
        exit_px = float(closed_pos["exit_price"])
        qty = float(closed_pos["initial_qty"])
        init_stop = float(closed_pos.get("initial_stop_price") or closed_pos.get("stop_loss_price") or 0.0)
        net_pnl = float(closed_pos.get("realized_pnl", 0.0))
        open_ts = int(closed_pos.get("opened_at_ms", 0))
        close_ts = int(closed_pos.get("closed_at_ms", open_ts))
        play_type = str(closed_pos.get("play_type", "OTHER"))
        targets = closed_pos.get("take_profits", [])

        risk_unit = abs(entry - init_stop) if init_stop > 0 else 0.0
        total_risk_usd = risk_unit * qty
        realized_r = round(net_pnl / total_risk_usd, 3) if total_risk_usd > 1e-9 else None

        hold_bars = [b for b in bars_5m if open_ts <= int(b["open_time"]) <= close_ts]
        after_bars_24h = [
            b for b in bars_5m if close_ts < int(b["open_time"]) <= close_ts + 24 * 3600 * 1000
        ]
        after_bars_4h = [
            b for b in after_bars_24h if int(b["open_time"]) <= close_ts + 4 * 3600 * 1000
        ]

        mfe_px: Optional[float] = None
        mae_px: Optional[float] = None
        mfe_r: Optional[float] = None
        mae_r: Optional[float] = None
        min_to_half_r: Optional[float] = None
        min_to_1r: Optional[float] = None

        if hold_bars:
            if is_long:
                mfe_px = max(float(b["high"]) for b in hold_bars)
                mae_px = min(float(b["low"]) for b in hold_bars)
                fav_move = max(0.0, mfe_px - entry)
                adv_move = max(0.0, entry - mae_px)
            else:
                mfe_px = min(float(b["low"]) for b in hold_bars)
                mae_px = max(float(b["high"]) for b in hold_bars)
                fav_move = max(0.0, entry - mfe_px)
                adv_move = max(0.0, mae_px - entry)

            if risk_unit > 1e-9:
                mfe_r = round(fav_move / risk_unit, 3)
                mae_r = round(adv_move / risk_unit, 3)
                for b in hold_bars:
                    reach = (float(b["high"]) - entry) if is_long else (entry - float(b["low"]))
                    elapsed_min = max(0.0, (int(b["close_time"]) - open_ts) / 60000.0)
                    if min_to_half_r is None and reach >= 0.5 * risk_unit:
                        min_to_half_r = round(elapsed_min, 1)
                    if min_to_1r is None and reach >= 1.0 * risk_unit:
                        min_to_1r = round(elapsed_min, 1)

        best_4h: Optional[float] = None
        best_24h: Optional[float] = None
        if after_bars_4h:
            best_4h = round(
                max(float(b["high"]) for b in after_bars_4h)
                if is_long
                else min(float(b["low"]) for b in after_bars_4h),
                4,
            )
        if after_bars_24h:
            best_24h = round(
                max(float(b["high"]) for b in after_bars_24h)
                if is_long
                else min(float(b["low"]) for b in after_bars_24h),
                4,
            )

        # Target reference price: first TP rung or +2R default target
        primary_target_px: Optional[float] = None
        if targets and isinstance(targets[0], dict) and targets[0].get("price"):
            primary_target_px = float(targets[0]["price"])
        elif risk_unit > 1e-9:
            primary_target_px = entry + (2.0 * risk_unit if is_long else -2.0 * risk_unit)

        # Counterfactual replay across 1x, 1.5x, 2x, 3x stop widths over 24h from entry
        window_24h_from_open = [
            b for b in bars_5m if open_ts < int(b["open_time"]) <= open_ts + 24 * 3600 * 1000
        ]
        width_outcomes: List[Dict[str, Any]] = []
        if risk_unit > 1e-9 and primary_target_px is not None:
            fee_r = (entry * qty * TAKER_FEE_RATE * 2.0) / max(1e-9, total_risk_usd)
            for w in STOP_WIDTHS:
                cf_stop = entry - w * risk_unit if is_long else entry + w * risk_unit
                outcome = "OPEN"
                cf_r = 0.0
                for b in window_24h_from_open:
                    bh, bl = float(b["high"]), float(b["low"])
                    hit_stop = (bl <= cf_stop) if is_long else (bh >= cf_stop)
                    hit_tp = (bh >= primary_target_px) if is_long else (bl <= primary_target_px)
                    # Conservative tie-break matching wtfibought: if both touched in same bar, count STOP!
                    if hit_stop:
                        outcome = "STOP"
                        cf_r = round(-w - fee_r, 3)
                        break
                    if hit_tp:
                        outcome = "TARGET"
                        reward_dist = abs(primary_target_px - entry) / risk_unit
                        cf_r = round(reward_dist - fee_r, 3)
                        break
                if outcome == "OPEN" and window_24h_from_open:
                    last_c = float(window_24h_from_open[-1]["close"])
                    floating = ((last_c - entry) if is_long else (entry - last_c)) / risk_unit
                    cf_r = round(floating - fee_r, 3)
                width_outcomes.append({"stop_width_x": w, "outcome": outcome, "net_r": cf_r})

        # Washed out: actual trade lost money by stop, yet 1.5x/2.0x stop hit TARGET!
        was_washed_out = bool(
            net_pnl < 0
            and any(item["stop_width_x"] in {1.5, 2.0} and item["outcome"] == "TARGET" for item in width_outcomes)
        )

        return ReplayReport(
            position_id=int(closed_pos["position_id"]),
            symbol=closed_pos["symbol"],
            side=side,
            play_type=play_type,
            entry_price=round(entry, 4),
            exit_price=round(exit_px, 4),
            initial_stop_price=round(init_stop, 4),
            risk_per_unit=round(risk_unit, 4),
            net_pnl=round(net_pnl, 2),
            realized_r=realized_r,
            mfe_price=round(mfe_px, 4) if mfe_px is not None else None,
            mfe_r=mfe_r,
            mae_price=round(mae_px, 4) if mae_px is not None else None,
            mae_r=mae_r,
            minutes_to_half_r=min_to_half_r,
            minutes_to_1r=min_to_1r,
            best_after_4h=best_4h,
            best_after_24h=best_24h,
            was_washed_out=was_washed_out,
            width_outcomes=width_outcomes,
        )
