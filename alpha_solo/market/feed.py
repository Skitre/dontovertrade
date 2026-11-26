"""Zero-key Binance live & historical market feed with deterministic offline/backtest series support."""

from __future__ import annotations

import json
import math
import random
import threading
import time
import urllib.parse
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class KlineBar:
    symbol: str
    interval: str
    open_time: int  # epoch ms
    close_time: int  # epoch ms
    open: float
    high: float
    low: float
    close: float
    volume: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_BASE_PRICES: Dict[str, float] = {
    "BTCUSDT": 64200.0,
    "ETHUSDT": 3180.0,
    "SOLUSDT": 176.0,
    "BNBUSDT": 592.0,
    "DOGEUSDT": 0.162,
    "NVDAUSDT": 136.8,
    "TSLAUSDT": 338.2,
}

INTERVAL_MS: Dict[str, int] = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}


class BinanceMarketFeed:
    """Provides live market data from `data-api.binance.vision` (zero API key needed) and deterministic
    historical/synthetic candle streams with strict `end_time` filtering (no lookahead bias).
    """

    PUBLIC_SPOT_VISION = "https://data-api.binance.vision/api/v3"

    def __init__(self, allow_network: bool = True, timeout_sec: float = 4.0, seed: int = 42) -> None:
        self.allow_network = allow_network
        self.timeout_sec = timeout_sec
        self.seed = seed
        self._cache_lock = threading.RLock()
        self._kline_cache: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
        self._quote_overrides: Dict[str, Dict[str, Any]] = {}
        self._funding_overrides: Dict[str, Dict[str, Any]] = {}
        self._news_items: List[Dict[str, Any]] = self._default_news_archive()

    def _http_get(self, path: str, params: Dict[str, Any]) -> Any:
        qs = urllib.parse.urlencode(params)
        url = f"{self.PUBLIC_SPOT_VISION}{path}?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "AlphaSolo/0.2"})
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def set_quote_override(self, symbol: str, mark_price: float, last_price: Optional[float] = None, funding_rate: float = 0.0001) -> None:
        """Used by historical replay & unit tests to advance current simulated clock/price deterministically."""
        sym = symbol.upper()
        lp = float(last_price if last_price is not None else mark_price)
        self._quote_overrides[sym] = {
            "symbol": sym,
            "last_price": round(lp, 4),
            "mark_price": round(float(mark_price), 4),
            "bid_price": round(lp * 0.9999, 4),
            "ask_price": round(lp * 1.0001, 4),
            "funding_rate": funding_rate,
            "change_1h_pct": 0.45,
            "change_4h_pct": 1.28,
            "change_24h_pct": 2.65,
            "timestamp_ms": int(time.time() * 1000),
            "source": "replay_clock",
        }

    def preload_klines(self, symbol: str, interval: str, bars: List[Dict[str, Any]]) -> None:
        with self._cache_lock:
            self._kline_cache[(symbol.upper(), interval)] = list(bars)

    def set_funding_override(
        self,
        symbol: str,
        current_funding_rate: float,
        recent_rates: Optional[List[float]] = None,
    ) -> None:
        """Set deterministic funding rate history for replay and benchmark trap scenarios."""
        sym = symbol.upper()
        cur = round(float(current_funding_rate), 6)
        rates = [round(float(r), 6) for r in (recent_rates or [cur * 0.82, cur * 0.88, cur * 0.93, cur * 0.97, cur * 0.99, cur])]
        if not rates:
            rates = [cur]
        with self._cache_lock:
            self._funding_overrides[sym] = {
                "symbol": sym,
                "interval_hours": 8,
                "current_funding_rate": rates[-1],
                "recent_rates": rates,
                "mean_rate": round(sum(rates) / len(rates), 6),
            }

    def exit_replay_override(self, symbol: Optional[str] = None) -> None:
        """Clear sandbox replay quote overrides and cached bars so live Binance streaming resumes cleanly."""
        with self._cache_lock:
            if symbol is None:
                self._quote_overrides.clear()
                self._funding_overrides.clear()
                self._kline_cache.clear()
            else:
                sym = symbol.upper()
                self._quote_overrides.pop(sym, None)
                self._funding_overrides.pop(sym, None)
                stale_keys = [k for k in self._kline_cache if k[0] == sym]
                for k in stale_keys:
                    self._kline_cache.pop(k, None)

    def refresh_live_bar(self, symbol: str, interval: str = "5m") -> Optional[Dict[str, Any]]:
        """Poll the latest 2 klines from Binance Vision (`limit=2`) and update `_kline_cache` in-place."""
        sym = symbol.strip().upper()
        iv = interval if interval in INTERVAL_MS else "5m"
        if (
            not self.allow_network
            or sym in self._quote_overrides
            or not sym.endswith("USDT")
            or sym in {"NVDAUSDT", "TSLAUSDT"}
        ):
            return None

        with self._cache_lock:
            has_cache = (sym, iv) in self._kline_cache
        if not has_cache:
            self.get_klines(sym, iv, limit=120)

        try:
            raw = self._http_get("/klines", {"symbol": sym, "interval": iv, "limit": 2})
            if not raw:
                return None
            fetched = [
                {
                    "symbol": sym,
                    "interval": iv,
                    "open_time": int(row[0]),
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                    "close_time": int(row[6]),
                }
                for row in raw
            ]
        except Exception:
            return None

        latest_bar = fetched[-1]
        prev_bar = fetched[-2] if len(fetched) >= 2 else None
        rolled_prev_bar: Optional[Dict[str, Any]] = None

        with self._cache_lock:
            cached = self._kline_cache.get((sym, iv))
            if not cached:
                self._kline_cache[(sym, iv)] = list(fetched)
            else:
                last_open = int(cached[-1]["open_time"])
                new_open = int(latest_bar["open_time"])
                if new_open == last_open:
                    if prev_bar is not None and len(cached) >= 2 and int(cached[-2]["open_time"]) == int(prev_bar["open_time"]):
                        cached[-2].update(prev_bar)
                    cached[-1].update(latest_bar)
                elif new_open > last_open:
                    if prev_bar is not None and last_open == int(prev_bar["open_time"]):
                        cached[-1].update(prev_bar)
                    rolled_prev_bar = dict(cached[-1])
                    cached.append(dict(latest_bar))
                    if len(cached) > 720:
                        del cached[:-720]

        close_px = round(float(latest_bar["close"]), 4)
        return {
            "symbol": sym,
            "interval": iv,
            "latest_bar": dict(latest_bar),
            "prev_bar": dict(prev_bar) if prev_bar else None,
            "rolled_prev_bar": rolled_prev_bar,
            "mark_price": close_px,
            "timestamp_ms": int(time.time() * 1000),
            "live": True,
        }

    def get_klines(
        self,
        symbol: str,
        interval: str = "5m",
        limit: int = 60,
        end_time: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Return OHLCV bars strictly with close_time <= end_time when end_time is specified."""
        sym = symbol.upper()
        iv = interval if interval in INTERVAL_MS else "5m"
        cached = self._kline_cache.get((sym, iv))

        if cached is None and self.allow_network and sym.endswith("USDT") and sym not in {"NVDAUSDT", "TSLAUSDT"}:
            try:
                params: Dict[str, Any] = {"symbol": sym, "interval": iv, "limit": max(limit, 120)}
                if end_time is not None:
                    params["endTime"] = int(end_time)
                raw = self._http_get("/klines", params)
                bars = [
                    {
                        "symbol": sym,
                        "interval": iv,
                        "open_time": int(row[0]),
                        "open": float(row[1]),
                        "high": float(row[2]),
                        "low": float(row[3]),
                        "close": float(row[4]),
                        "volume": float(row[5]),
                        "close_time": int(row[6]),
                    }
                    for row in raw
                ]
                if end_time is None:
                    self._kline_cache[(sym, iv)] = bars
                else:
                    return [b for b in bars if b["close_time"] <= end_time][-limit:]
                cached = bars
            except Exception:
                cached = None

        if cached is None:
            cached = self.generate_synthetic_klines(sym, iv, count=max(limit + 80, 360))
            self._kline_cache[(sym, iv)] = cached

        filtered = [b for b in cached if end_time is None or int(b["close_time"]) <= int(end_time)]
        return filtered[-limit:]

    def get_market_snapshot(self, symbol: str, end_time: Optional[int] = None) -> Dict[str, Any]:
        sym = symbol.upper()
        if sym in self._quote_overrides and end_time is None:
            return dict(self._quote_overrides[sym])

        if self.allow_network and end_time is None and sym.endswith("USDT") and sym not in {"NVDAUSDT", "TSLAUSDT"}:
            try:
                t = self._http_get("/ticker/24hr", {"symbol": sym})
                last_p = float(t["lastPrice"])
                vwap = float(t.get("weightedAvgPrice") or last_p)
                mark_p = round(last_p * 0.85 + vwap * 0.15, 4)
                return {
                    "symbol": sym,
                    "last_price": round(last_p, 4),
                    "mark_price": mark_p,
                    "bid_price": round(float(t.get("bidPrice") or last_p), 4),
                    "ask_price": round(float(t.get("askPrice") or last_p), 4),
                    "funding_rate": 0.0001,
                    "change_1h_pct": round(float(t.get("priceChangePercent", 0.0)) / 6.0, 2),
                    "change_4h_pct": round(float(t.get("priceChangePercent", 0.0)) / 2.2, 2),
                    "change_24h_pct": round(float(t.get("priceChangePercent", 0.0)), 2),
                    "volume_24h": round(float(t.get("quoteVolume", 0.0)), 2),
                    "timestamp_ms": int(t.get("closeTime") or time.time() * 1000),
                    "source": "live_binance_vision",
                }
            except Exception:
                pass

        bars = self.get_klines(sym, "5m", limit=289, end_time=end_time)
        cur = float(bars[-1]["close"])
        p_1h = float(bars[-13]["close"]) if len(bars) >= 13 else float(bars[0]["open"])
        p_4h = float(bars[-49]["close"]) if len(bars) >= 49 else float(bars[0]["open"])
        p_24h = float(bars[0]["open"])
        return {
            "symbol": sym,
            "last_price": round(cur, 4),
            "mark_price": round(cur * 1.0002, 4),
            "bid_price": round(cur * 0.9999, 4),
            "ask_price": round(cur * 1.0001, 4),
            "funding_rate": 0.00012,
            "change_1h_pct": round((cur - p_1h) / max(1e-9, p_1h) * 100.0, 2),
            "change_4h_pct": round((cur - p_4h) / max(1e-9, p_4h) * 100.0, 2),
            "change_24h_pct": round((cur - p_24h) / max(1e-9, p_24h) * 100.0, 2),
            "timestamp_ms": int(bars[-1]["close_time"]),
            "source": "kline_derived",
        }

    def get_orderbook_depth(self, symbol: str, limit: int = 10) -> Dict[str, Any]:
        sym = symbol.upper()
        if self.allow_network and sym not in self._quote_overrides and sym not in {"NVDAUSDT", "TSLAUSDT"}:
            try:
                raw = self._http_get("/depth", {"symbol": sym, "limit": min(max(limit, 5), 20)})
                bids = [(float(p), float(q)) for p, q in raw.get("bids", [])[:limit]]
                asks = [(float(p), float(q)) for p, q in raw.get("asks", [])[:limit]]
                bid_vol = sum(q for _, q in bids)
                ask_vol = sum(q for _, q in asks)
                imb = (bid_vol - ask_vol) / max(1e-9, bid_vol + ask_vol)
                return {
                    "symbol": sym,
                    "top_bid": bids[0][0] if bids else 0.0,
                    "top_ask": asks[0][0] if asks else 0.0,
                    "spread_bps": round((asks[0][0] - bids[0][0]) / max(1e-9, bids[0][0]) * 10000.0, 2) if (bids and asks) else 1.0,
                    "bid_depth_qty": round(bid_vol, 4),
                    "ask_depth_qty": round(ask_vol, 4),
                    "imbalance_ratio": round(imb, 3),
                    "source": "live_binance_vision",
                }
            except Exception:
                pass

        snap = self.get_market_snapshot(sym)
        mid = snap["last_price"]
        return {
            "symbol": sym,
            "top_bid": round(mid * 0.9999, 4),
            "top_ask": round(mid * 1.0001, 4),
            "spread_bps": 2.0,
            "bid_depth_qty": 48.5,
            "ask_depth_qty": 41.2,
            "imbalance_ratio": 0.081,
            "source": "synthetic_depth",
        }

    def get_funding_history(self, symbol: str, periods: int = 6) -> Dict[str, Any]:
        sym = symbol.upper()
        with self._cache_lock:
            override = self._funding_overrides.get(sym)
        if override is not None:
            sliced = list(override["recent_rates"])[-max(1, periods) :]
            return {
                "symbol": sym,
                "interval_hours": 8,
                "current_funding_rate": sliced[-1],
                "recent_rates": sliced,
                "mean_rate": round(sum(sliced) / len(sliced), 6),
            }
        stable_hash = zlib.crc32(sym.encode("utf-8"))
        rng = random.Random(stable_hash ^ self.seed)
        rates = [round(0.0001 + rng.uniform(-0.00025, 0.00035), 6) for _ in range(periods)]
        return {
            "symbol": sym,
            "interval_hours": 8,
            "current_funding_rate": rates[-1],
            "recent_rates": rates,
            "mean_rate": round(sum(rates) / len(rates), 6),
        }

    def get_derivatives_oi(self, symbol: str) -> Dict[str, Any]:
        sym = symbol.upper()
        snap = self.get_market_snapshot(sym)
        chg = snap.get("change_4h_pct", 0.0)
        return {
            "symbol": sym,
            "open_interest_change_4h_pct": round(chg * 1.35 + 0.8, 2),
            "long_short_account_ratio": round(1.08 if chg >= 0 else 0.94, 3),
            "top_trader_long_short_ratio": round(1.14 if chg >= 0 else 0.89, 3),
        }

    def search_news(self, symbol: Optional[str] = None, end_time: Optional[int] = None) -> List[Dict[str, Any]]:
        items = [
            n for n in self._news_items if end_time is None or n["timestamp_ms"] <= end_time
        ]
        if symbol:
            s_clean = symbol.upper().replace("USDT", "")
            matched = [n for n in items if s_clean in n["tags"] or "MACRO" in n["tags"]]
            return matched[-5:]
        return items[-5:]

    def generate_synthetic_klines(
        self,
        symbol: str,
        interval: str = "5m",
        count: int = 360,
        regime: str = "trend_breakout",
        base_price: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Generate realistic multi-regime OHLCV bars for fast deterministic replay & RL benchmark slicing."""
        sym = symbol.upper()
        step_ms = INTERVAL_MS.get(interval, 300_000)
        rng = random.Random((hash((sym, interval, regime)) & 0xFFFFFFFF) ^ self.seed)
        px = float(base_price or DEFAULT_BASE_PRICES.get(sym, 100.0))
        now_aligned = (int(time.time() * 1000) // step_ms) * step_ms
        start_ts = now_aligned - count * step_ms
        bars: List[Dict[str, Any]] = []

        for i in range(count):
            t_open = start_ts + i * step_ms
            if regime == "trend_breakout":
                drift = 0.0008 if i > count // 3 else 0.0001
            elif regime == "bear_breakdown":
                drift = -0.0009 if i > count // 3 else -0.0001
            elif regime == "whipsaw_trap":
                drift = 0.0018 if (count // 3 < i < count // 2) else (-0.0022 if i >= count // 2 else 0.0)
            else:
                drift = 0.0003 * math.sin(i / 9.0)

            vol_pct = 0.0032 if interval == "5m" else 0.0085
            ret = drift + rng.gauss(0.0, vol_pct)
            open_p = px
            close_p = max(0.01, open_p * (1.0 + ret))
            wick_up = abs(rng.gauss(0.0, vol_pct * 0.7))
            wick_dn = abs(rng.gauss(0.0, vol_pct * 0.7))
            high_p = max(open_p, close_p) * (1.0 + wick_up)
            low_p = min(open_p, close_p) * (1.0 - wick_dn)
            vol = round(120.0 * (1.0 + abs(ret) / vol_pct) * rng.uniform(0.7, 1.4), 3)
            bars.append(
                {
                    "symbol": sym,
                    "interval": interval,
                    "open_time": t_open,
                    "close_time": t_open + step_ms - 1,
                    "open": round(open_p, 4),
                    "high": round(high_p, 4),
                    "low": round(low_p, 4),
                    "close": round(close_p, 4),
                    "volume": vol,
                }
            )
            px = close_p
        return bars

    @staticmethod
    def _default_news_archive() -> List[Dict[str, Any]]:
        now_ms = int(time.time() * 1000)
        return [
            {
                "id": "news_01",
                "timestamp_ms": now_ms - 7200_000,
                "tags": ["BTC", "ETH", "MACRO"],
                "headline": "US Core PCE prints in line with consensus; Treasury yields ease 4 bps.",
            },
            {
                "id": "news_02",
                "timestamp_ms": now_ms - 3600_000,
                "tags": ["BTC", "SOL"],
                "headline": "Perpetual futures open interest rises 4.2% across major USDT pairs on steady spot inflows.",
            },
            {
                "id": "news_03",
                "timestamp_ms": now_ms - 900_000,
                "tags": ["ETH", "SOL", "MACRO"],
                "headline": "Intraday implied volatility ticks higher ahead of NY session open; funding remains neutral.",
            },
        ]
