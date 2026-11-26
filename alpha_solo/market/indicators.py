"""Neutral raw technical indicators and swing structure calculators (faithful to wtfibought IndicatorToolkit:
pure objective numbers, zero subjective opinion labels).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List


def _ema_series(values: List[float], period: int) -> List[float]:
    if not values:
        return []
    k = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1.0 - k))
    return out


def compute_indicators(bars: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute EMA(9/21/55), RSI(14), MACD(12,26,9), ATR(14), ADX(14), and Bollinger(20,2) from OHLCV bars."""
    if len(bars) < 5:
        last_c = float(bars[-1]["close"]) if bars else 0.0
        return {"close": last_c, "sample_bars": len(bars), "insufficient_bars": True}

    closes = [float(b["close"]) for b in bars]
    highs = [float(b["high"]) for b in bars]
    lows = [float(b["low"]) for b in bars]
    vols = [float(b.get("volume", 0.0)) for b in bars]

    ema9 = _ema_series(closes, 9)[-1]
    ema21 = _ema_series(closes, 21)[-1]
    ema55 = _ema_series(closes, min(55, len(closes)))[-1]

    # RSI(14)
    period = min(14, len(closes) - 1)
    gains, losses = [], []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    avg_gain = sum(gains[-period:]) / max(1, period)
    avg_loss = sum(losses[-period:]) / max(1, period)
    if avg_loss < 1e-12:
        rsi14 = 100.0 if avg_gain > 0 else 50.0
    else:
        rs = avg_gain / avg_loss
        rsi14 = 100.0 - (100.0 / (1.0 + rs))

    # MACD(12, 26, 9)
    ema12_s = _ema_series(closes, 12)
    ema26_s = _ema_series(closes, 26)
    macd_line_s = [a - b for a, b in zip(ema12_s, ema26_s)]
    signal_s = _ema_series(macd_line_s, 9)
    macd_val = macd_line_s[-1]
    macd_sig = signal_s[-1]
    macd_hist = macd_val - macd_sig

    # True Range & ATR(14)
    trs: List[float] = []
    plus_dm: List[float] = []
    minus_dm: List[float] = []
    for i in range(1, len(closes)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
        up_move = highs[i] - highs[i - 1]
        down_move = lows[i - 1] - lows[i]
        plus_dm.append(up_move if (up_move > down_move and up_move > 0) else 0.0)
        minus_dm.append(down_move if (down_move > up_move and down_move > 0) else 0.0)

    atr_win = min(14, len(trs))
    atr14 = sum(trs[-atr_win:]) / max(1, atr_win)
    sum_tr = sum(trs[-atr_win:]) or 1e-9
    p_di = 100.0 * (sum(plus_dm[-atr_win:]) / sum_tr)
    m_di = 100.0 * (sum(minus_dm[-atr_win:]) / sum_tr)
    dx = 100.0 * abs(p_di - m_di) / max(1e-9, (p_di + m_di))

    # Bollinger(20, 2)
    bb_win = min(20, len(closes))
    recent_c = closes[-bb_win:]
    bb_mid = sum(recent_c) / bb_win
    variance = sum((x - bb_mid) ** 2 for x in recent_c) / bb_win
    bb_std = math.sqrt(variance)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width_pct = ((bb_upper - bb_lower) / max(1e-9, bb_mid)) * 100.0
    bb_pct_b = (closes[-1] - bb_lower) / max(1e-9, (bb_upper - bb_lower))

    avg_vol = sum(vols[-bb_win:]) / max(1, bb_win)
    vol_ratio = vols[-1] / max(1e-9, avg_vol)

    return {
        "close": round(closes[-1], 4),
        "ema9": round(ema9, 4),
        "ema21": round(ema21, 4),
        "ema55": round(ema55, 4),
        "rsi14": round(rsi14, 2),
        "macd": round(macd_val, 4),
        "macd_signal": round(macd_sig, 4),
        "macd_hist": round(macd_hist, 4),
        "atr14": round(atr14, 4),
        "atr_pct": round(atr14 / max(1e-9, closes[-1]) * 100.0, 3),
        "adx14_proxy": round(dx, 2),
        "bb_upper": round(bb_upper, 4),
        "bb_mid": round(bb_mid, 4),
        "bb_lower": round(bb_lower, 4),
        "bb_width_pct": round(bb_width_pct, 3),
        "bb_pct_b": round(bb_pct_b, 3),
        "volume_ratio_20": round(vol_ratio, 2),
    }


def compute_kline_structure(bars: List[Dict[str, Any]], lookback: int = 24) -> Dict[str, Any]:
    """Extract swing highs/lows, range amplitude, and objective distance to recent support/resistance."""
    window = bars[-lookback:] if len(bars) >= lookback else bars
    if not window:
        return {}
    highs = [float(b["high"]) for b in window]
    lows = [float(b["low"]) for b in window]
    closes = [float(b["close"]) for b in window]
    cur = closes[-1]

    swing_high = max(highs)
    swing_low = min(lows)
    range_pct = (swing_high - swing_low) / max(1e-9, swing_low) * 100.0
    dist_to_high_pct = (swing_high - cur) / max(1e-9, cur) * 100.0
    dist_to_low_pct = (cur - swing_low) / max(1e-9, cur) * 100.0

    # Local pivot highs / lows (2-bar left/right)
    pivots_high: List[float] = []
    pivots_low: List[float] = []
    for i in range(2, len(window) - 2):
        if highs[i] >= max(highs[i - 2 : i]) and highs[i] >= max(highs[i + 1 : i + 3]):
            pivots_high.append(round(highs[i], 4))
        if lows[i] <= min(lows[i - 2 : i]) and lows[i] <= min(lows[i + 1 : i + 3]):
            pivots_low.append(round(lows[i], 4))

    last_bar = window[-1]
    bar_span = max(1e-9, float(last_bar["high"]) - float(last_bar["low"]))
    body_ratio = abs(float(last_bar["close"]) - float(last_bar["open"])) / bar_span

    return {
        "lookback_bars": len(window),
        "current_close": round(cur, 4),
        "window_high": round(swing_high, 4),
        "window_low": round(swing_low, 4),
        "window_range_pct": round(range_pct, 3),
        "dist_to_window_high_pct": round(dist_to_high_pct, 3),
        "dist_to_window_low_pct": round(dist_to_low_pct, 3),
        "recent_pivot_highs": pivots_high[-3:],
        "recent_pivot_lows": pivots_low[-3:],
        "last_bar_body_ratio": round(body_ratio, 3),
    }
