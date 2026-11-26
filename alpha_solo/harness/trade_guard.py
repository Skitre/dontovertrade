"""Pure-Python `TradeGuard` & `TraderRiskConfig` (faithful port of wtfibought's reject-never-clamp risk gate).

Core principle: "越界拒绝不截断 — reject with actionable Chinese guidance, NEVER silently clamp!"
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from typing import Any, Dict, List, Optional

from alpha_solo.sim.ledger import MAINTENANCE_MARGIN_RATIO

PLAY_TYPES: set[str] = {
    "BREAKOUT",
    "PULLBACK",
    "REVERSAL",
    "TREND_FOLLOW",
    "RANGE",
    "NEWS",
    "FUNDING",
    "OTHER",
}

WATCH_KINDS: set[str] = {
    "TOUCH_ABOVE",
    "TOUCH_BELOW",
    "CLOSE_ABOVE",
    "CLOSE_BELOW",
    "AT_TIME",
}

UP_WATCH_KINDS: set[str] = {"TOUCH_ABOVE", "CLOSE_ABOVE"}
DOWN_WATCH_KINDS: set[str] = {"TOUCH_BELOW", "CLOSE_BELOW"}
RISK_REDUCING_PRESET_TYPES: set[str] = {"MOVE_STOP", "CLOSE", "CANCEL_ORDER"}


@dataclass
class TraderRiskConfig:
    symbol_whitelist: List[str] = field(
        default_factory=lambda: ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    )
    leverage_min: int = 1
    leverage_max: int = 20
    margin_pct_max: float = 25.0
    allow_multi_position: bool = True
    allow_hedge: bool = False
    max_quote_drift_bps: float = 80.0
    min_notional: float = 10.0
    qty_step: float = 0.001
    min_stop_atr_mult: float = 0.0
    reentry_cooldown_sec: int = 0
    min_hold_before_manual_close_sec: int = 0
    min_market_entry_adx: float = 0.0

    def __post_init__(self) -> None:
        cleaned = [str(s).strip().upper() for s in self.symbol_whitelist if str(s).strip()]
        # Deduplicate while preserving order
        self.symbol_whitelist = list(dict.fromkeys(cleaned))
        if not self.symbol_whitelist:
            raise ValueError("symbol_whitelist 至少需要配置 1 个交易标的")
        if len(self.symbol_whitelist) > 3:
            raise ValueError(
                f"symbol_whitelist 最多允许配置 3 个标的（当前传入 {len(self.symbol_whitelist)} 个）"
            )
        if self.leverage_min < 1 or self.leverage_max < self.leverage_min:
            raise ValueError(f"杠杆区间配置非法: [{self.leverage_min}, {self.leverage_max}]")
        if self.margin_pct_max <= 0 or self.margin_pct_max > 100.0:
            raise ValueError(f"margin_pct_max 须在 (0, 100] 区间内，当前为 {self.margin_pct_max}")
        if self.qty_step <= 0:
            raise ValueError(f"qty_step 必须为正数，当前为 {self.qty_step}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _is_step_multiple(qty: float, step: float) -> bool:
    try:
        d_qty = Decimal(str(qty))
        d_step = Decimal(str(step))
        if d_step <= 0:
            return False
        rem = d_qty % d_step
        return rem == 0
    except (InvalidOperation, ZeroDivisionError):
        steps = round(qty / step)
        return abs(qty - steps * step) <= 1e-9


def floor_to_qty_step(raw_qty: float, step: float) -> float:
    """Floor raw_qty strictly downward to an exact multiple of `step`."""
    if raw_qty <= 0 or step <= 0:
        return 0.0
    d_raw = Decimal(str(max(0.0, raw_qty)))
    d_step = Decimal(str(step))
    floored_units = int((d_raw / d_step).to_integral_value(rounding=ROUND_FLOOR))
    return float(d_step * floored_units)


def _format_step_qty(qty: float, step: float) -> str:
    d_step = Decimal(str(step)).normalize()
    decimals = max(0, -d_step.as_tuple().exponent)
    return f"{qty:.{decimals}f}"


class TradeGuard:
    """Deterministic pre-trade risk gate enforcing wtfibought's exact risk & schema invariants."""

    def __init__(self, config: Optional[TraderRiskConfig] = None) -> None:
        self.config = config or TraderRiskConfig()

    def validate_open(
        self,
        account: Dict[str, Any],
        symbol: str,
        side: str,
        entries: List[Dict[str, Any]],
        leverage: int,
        stop_loss_price: float,
        take_profits: Optional[List[Dict[str, Any]]],
        play_type: str,
        invalidation_condition: str,
        mark_price: float,
        signals_used: str = "",
        is_reverse: bool = False,
        atr14: Optional[float] = None,
        adx14: Optional[float] = None,
        last_closed_at_ms: Optional[int] = None,
        now_ms: Optional[int] = None,
    ) -> Optional[str]:
        """Return `None` if valid, otherwise a clear actionable Chinese rejection string."""
        cfg = self.config
        if len(cfg.symbol_whitelist) > 3:
            return f"风控配置异常：symbol_whitelist 超出 3 个标的上限（当前 {len(cfg.symbol_whitelist)} 个）。"

        sym = str(symbol or "").strip().upper()
        if sym not in cfg.symbol_whitelist:
            return (
                f"标的 {sym or '<空>'} 不在允许交易白名单 {cfg.symbol_whitelist} 内，拒绝执行。"
            )

        side_u = str(side or "").strip().upper()
        if side_u not in {"LONG", "SHORT"}:
            return f"建仓方向 side={side!r} 非法，仅允许 'LONG' 或 'SHORT'。"

        try:
            mark = float(mark_price)
        except (TypeError, ValueError):
            mark = 0.0
        if mark <= 0:
            return f"{sym} 当前标记价 mark_price={mark_price!r} 无效，无法做风控核验。"

        # Leverage bounds & consistency with existing symbol exposure
        if isinstance(leverage, bool) or not isinstance(leverage, (int, float)) or int(leverage) != leverage:
            return f"杠杆倍数 leverage={leverage!r} 必须为整数，且位于 [{cfg.leverage_min}, {cfg.leverage_max}]。"
        lev = int(leverage)
        if lev < cfg.leverage_min or lev > cfg.leverage_max:
            return (
                f"杠杆倍数 {lev}x 越界：当前允许范围为 [{cfg.leverage_min}x, {cfg.leverage_max}x]，"
                f"系统拒绝静默截断，请主动调整 leverage 参数后重提。"
            )

        positions = list(account.get("positions", []))
        open_orders = list(account.get("open_orders", []))

        # Play type & mandatory non-blank invalidation_condition
        pt = str(play_type or "").strip().upper()
        if pt not in PLAY_TYPES:
            return f"剧本类型 play_type={play_type!r} 非法，允许集合为 {sorted(PLAY_TYPES)}。"

        if not str(invalidation_condition or "").strip():
            return "建仓必须提供非空的失效条件 invalidation_condition（明确何种客观价格/结构触发认错离场）。"

        # Single-position / no-hedge / symbol leverage consistency
        for pos in positions:
            p_sym = str(pos.get("symbol", "")).upper()
            p_side = str(pos.get("side", "")).upper()
            if p_sym == sym:
                if p_side != side_u:
                    if not is_reverse and not cfg.allow_hedge:
                        return (
                            f"禁止同标的对冲锁仓（allow_hedge=False）：{sym} 当前已持有 {p_side} 仓位 "
                            f"(position_id={pos.get('position_id')})，请先平仓或使用 reverse_position。"
                        )
                else:
                    p_lev = int(pos.get("leverage", lev))
                    if p_lev != lev:
                        return (
                            f"{sym} 已存在 {p_lev}x 同向仓位，新增订单杠杆 ({lev}x) 必须与在途杠杆 ({p_lev}x) 保持一致。"
                        )
            else:
                if not cfg.allow_multi_position:
                    return (
                        f"当前风控配置禁止多标的并发持仓（allow_multi_position=False），"
                        f"已持有 {p_sym} 仓位，拒绝新开 {sym}。"
                    )

        for od in open_orders:
            o_sym = str(od.get("symbol", "")).upper()
            o_side = str(od.get("side", "")).upper()
            if o_sym == sym:
                if o_side != side_u:
                    if not is_reverse and not cfg.allow_hedge:
                        return (
                            f"禁止同标的反向挂单对冲（allow_hedge=False）：{sym} 存在未成交 {o_side} 限价单 "
                            f"(order_id={od.get('order_id')})，请先撤单。"
                        )
                else:
                    o_lev = int(od.get("leverage", lev))
                    if o_lev != lev:
                        return (
                            f"{sym} 已存在 {o_lev}x 未成交限价单，新单杠杆 ({lev}x) 必须与其一致。"
                        )
            else:
                if not cfg.allow_multi_position:
                    return (
                        f"当前风控配置禁止多标的并发挂单/持仓（allow_multi_position=False），"
                        f"{o_sym} 已有未成交挂单，拒绝新开 {sym}。"
                    )

        # Anti-Churn Rule 1: Re-entry cooldown after recent close on same symbol
        if (
            not is_reverse
            and cfg.reentry_cooldown_sec > 0
            and last_closed_at_ms is not None
            and now_ms is not None
        ):
            elapsed_sec = (int(now_ms) - int(last_closed_at_ms)) / 1000.0
            if 0.0 <= elapsed_sec < float(cfg.reentry_cooldown_sec):
                remain_sec = int(cfg.reentry_cooldown_sec - elapsed_sec)
                return (
                    f"{sym} 换手冷却锁拦截：该标的距上次平仓仅 {int(elapsed_sec)}s（剩余冷却 {remain_sec}s，"
                    f"要求 >= {cfg.reentry_cooldown_sec}s），严禁在盘中噪音期反复开关仓磨损 0.08% 双边手续费；"
                    f"请调用 set_watch 部署关键位突破预警或直接观望结案。"
                )

        # Entries validation (1..5 rungs, <=1 market rung, qty>0, step multiple, min_notional, limit deviation <=5% & non-marketable)
        if not isinstance(entries, list) or len(entries) < 1 or len(entries) > 5:
            return f"入场分档 entries 数量须为 1..5 档（当前传入 {len(entries) if isinstance(entries, list) else '非列表'}）。"

        market_rungs = 0
        rung_prices: List[float] = []
        new_order_notional = 0.0
        total_req_qty = 0.0

        for idx, rung in enumerate(entries, start=1):
            if not isinstance(rung, dict):
                return f"第 {idx} 档入场参数格式非法，必须为对象。"
            try:
                qty = float(rung.get("quantity", 0.0))
            except (TypeError, ValueError):
                return f"第 {idx} 档入场数量 quantity={rung.get('quantity')!r} 非法。"
            if qty <= 0:
                return f"第 {idx} 档入场数量 quantity={qty} 必须大于 0。"
            if not _is_step_multiple(qty, cfg.qty_step):
                return (
                    f"第 {idx} 档入场数量 quantity={qty} 未对齐最小步长 qty_step={cfg.qty_step}，"
                    f"系统拒绝静默截断，请按 {cfg.qty_step} 的整数倍重提。"
                )

            lim_raw = rung.get("limit_price")
            if lim_raw is None:
                market_rungs += 1
                if market_rungs > 1:
                    return "entries 中最多只允许包含 1 档市价单（limit_price=None），其余分档须使用限价挂单。"
                ref_px = mark
            else:
                try:
                    ref_px = float(lim_raw)
                except (TypeError, ValueError):
                    return f"第 {idx} 档限价 limit_price={lim_raw!r} 非法。"
                if ref_px <= 0:
                    return f"第 {idx} 档限价 limit_price={ref_px} 必须大于 0。"
                if side_u == "LONG" and ref_px >= mark:
                    return (
                        f"第 {idx} 档 LONG 限价买单价格 {ref_px} 高于或等于当前标记价 {mark}（将立即吃单成交），"
                        f"限价买单须严格低于 {mark}，如需立即成交请将 limit_price 设为 null。"
                    )
                if side_u == "SHORT" and ref_px <= mark:
                    return (
                        f"第 {idx} 档 SHORT 限价卖单价格 {ref_px} 低于或等于当前标记价 {mark}（将立即吃单成交），"
                        f"限价卖单须严格高于 {mark}，如需立即成交请将 limit_price 设为 null。"
                    )
                dev_pct = abs(ref_px - mark) / mark * 100.0
                if dev_pct > 5.0 + 1e-9:
                    return (
                        f"第 {idx} 档限价 {ref_px} 偏离当前标记价 {mark} 达 {dev_pct:.2f}%（上限 5.00%），拒绝无效远端挂单。"
                    )

            notional = qty * ref_px
            if notional < cfg.min_notional - 1e-9:
                return (
                    f"第 {idx} 档名义价值 ${notional:.2f} 低于最小开仓门槛 min_notional=${cfg.min_notional:.2f}。"
                )

            rung_prices.append(ref_px)
            new_order_notional += notional
            total_req_qty += qty

        # Anti-Churn Rule 2: Choppy regime (low ADX) blocks Taker market chasing
        if (
            cfg.min_market_entry_adx > 0
            and market_rungs > 0
            and adx14 is not None
            and float(adx14) < float(cfg.min_market_entry_adx)
        ):
            sug_lim = round(mark * (0.997 if side_u == "LONG" else 1.003), 4)
            return (
                f"{sym} 震荡期禁追市价单拦截：当前 5m 趋势强度 ADX={float(adx14):.1f} < {cfg.min_market_entry_adx:.1f}，"
                f"盘面处于无趋势横盘震荡，禁止市价吃单（limit_price=null）白交 0.04% Taker 手续费。"
                f"若确需布局请改挂被动限价单（如 limit_price={sug_lim} 享 0.02% Maker 费率），或优先使用 set_watch 部署区间上下沿突破预警。"
            )

        # Margin cap check (including existing same symbol+side position & pending limit orders!)
        equity = float(account.get("equity", 0.0))
        available_margin = float(account.get("available_margin", equity))
        if is_reverse:
            # In reverse_position, old opposite position & old opposite orders on `sym` will be closed/released first
            released_margin = 0.0
            for p in positions:
                if str(p.get("symbol", "")).upper() == sym and str(p.get("side", "")).upper() != side_u:
                    released_margin += float(
                        p.get("margin_used")
                        or (float(p["entry_price"]) * float(p["qty"]) / max(1, int(p["leverage"])))
                    )
            for o in open_orders:
                if str(o.get("symbol", "")).upper() == sym and str(o.get("side", "")).upper() != side_u:
                    released_margin += float(
                        o.get("frozen_margin")
                        or (float(o["limit_price"]) * float(o["quantity"]) / max(1, int(o["leverage"])))
                    )
            available_margin += released_margin

        same_side_pos_margin = sum(
            float(
                p.get("margin_used")
                or (float(p["entry_price"]) * float(p["qty"]) / max(1, int(p["leverage"])))
            )
            for p in positions
            if str(p.get("symbol", "")).upper() == sym and str(p.get("side", "")).upper() == side_u
        )
        same_side_ord_margin = sum(
            float(
                o.get("frozen_margin")
                or (float(o["limit_price"]) * float(o["quantity"]) / max(1, int(o["leverage"])))
            )
            for o in open_orders
            if str(o.get("symbol", "")).upper() == sym and str(o.get("side", "")).upper() == side_u
        )
        already_used_same_side = same_side_pos_margin + same_side_ord_margin
        cap_margin_usd = equity * (cfg.margin_pct_max / 100.0)
        new_margin = new_order_notional / lev
        remaining_cap_margin = max(0.0, min(cap_margin_usd - already_used_same_side, available_margin))

        if (already_used_same_side + new_margin > cap_margin_usd + 1e-9) or (new_margin > available_margin + 1e-9):
            avg_ref_px = new_order_notional / max(1e-9, total_req_qty)
            raw_cap_qty = (remaining_cap_margin * lev) / max(1e-9, avg_ref_px)
            qty_at_cap = floor_to_qty_step(raw_cap_qty, cfg.qty_step)
            qty_str = _format_step_qty(qty_at_cap, cfg.qty_step)
            return (
                f"{sym} {side_u} 保证金超限拒绝（绝不静默截断）：本次申请保证金 ${new_margin:.2f}，"
                f"同标的同向已占用（含在途仓位与未成交限价挂单）${already_used_same_side:.2f}，"
                f"单标的保证金上限 {cfg.margin_pct_max}%（${cap_margin_usd:.2f}），账户可用保证金 ${available_margin:.2f}。"
                f"按当前 {lev}x 杠杆与参考均价 {avg_ref_px:.4f} 向下对齐步长（{cfg.qty_step}）后的最大可开数量为 "
                f"qty_at_cap={qty_str}，请下调仓位数量后重新提交。"
            )

        # Mandatory protective stop-loss validation
        try:
            sl = float(stop_loss_price)
        except (TypeError, ValueError):
            sl = 0.0
        if sl <= 0:
            return "建仓必须设置大于 0 的强制保护止损价 stop_loss_price。"

        min_entry_px = min(rung_prices)
        max_entry_px = max(rung_prices)
        weighted_entry = new_order_notional / max(1e-9, total_req_qty)

        if side_u == "LONG":
            protective_ref = min(min_entry_px, mark)
            if sl >= protective_ref:
                return (
                    f"LONG 止损价 stop_loss_price={sl} 必须严格低于入场价与当前标记价 ({protective_ref})。"
                )
            liq_px = weighted_entry * (1.0 - 1.0 / lev + MAINTENANCE_MARGIN_RATIO)
            if sl <= liq_px:
                return (
                    f"LONG 止损价 {sl} 低于或等于预估强平价 {liq_px:.4f}（{lev}x 杠杆），"
                    f"仓位将在触发止损前被强平，请收紧止损或降低杠杆。"
                )
        else:
            protective_ref = max(max_entry_px, mark)
            if sl <= protective_ref:
                return (
                    f"SHORT 止损价 stop_loss_price={sl} 必须严格高于入场价与当前标记价 ({protective_ref})。"
                )
            liq_px = weighted_entry * (1.0 + 1.0 / lev - MAINTENANCE_MARGIN_RATIO)
            if sl >= liq_px:
                return (
                    f"SHORT 止损价 {sl} 高于或等于预估强平价 {liq_px:.4f}（{lev}x 杠杆），"
                    f"仓位将在触发止损前被强平，请收紧止损或降低杠杆。"
                )

        # Anti-Churn Rule 3: Minimum ATR stop-loss width to prevent intra-bar noise stop-outs
        if cfg.min_stop_atr_mult > 0 and atr14 is not None and float(atr14) > 0:
            min_sl_dist = float(cfg.min_stop_atr_mult) * float(atr14)
            actual_sl_dist = abs(weighted_entry - sl)
            if actual_sl_dist + 1e-9 < min_sl_dist:
                if side_u == "LONG":
                    sug_sl = round(min(min_entry_px, mark) - min_sl_dist * 1.05, 4)
                else:
                    sug_sl = round(max(max_entry_px, mark) + min_sl_dist * 1.05, 4)
                return (
                    f"{sym} 贴脸窄止损拦截：当前止损距离 {actual_sl_dist:.4f} 小于最小抗噪宽度 "
                    f"{cfg.min_stop_atr_mult:.2f}×ATR14 ({min_sl_dist:.4f})，极易被 5m 盘中正常插针秒扫损。"
                    f"请将 stop_loss_price 放宽至 {sug_sl} 以外并相应下调开仓数量，或放弃本次低盈亏比噪音信号。"
                )

        # Take-profits validation (optional, <=3 rungs, positive price & percent, sum<=100, profitable side)
        if take_profits is not None:
            tp_err = self._validate_tp_list(
                take_profits=take_profits,
                side_u=side_u,
                long_min_px=max(max_entry_px, mark) if market_rungs > 0 else max_entry_px,
                short_max_px=min(min_entry_px, mark) if market_rungs > 0 else min_entry_px,
            )
            if tp_err is not None:
                return tp_err

        return None

    def validate_manual_close(
        self,
        position: Dict[str, Any],
        mark_price: float,
        now_ms: Optional[int] = None,
    ) -> Optional[str]:
        """Prevent nervous intra-bar manual closing shortly after entry unless R threshold is reached."""
        hold_min = int(self.config.min_hold_before_manual_close_sec)
        if hold_min <= 0 or now_ms is None:
            return None

        opened_ms = int(position.get("opened_at_ms") or now_ms)
        held_sec = (int(now_ms) - opened_ms) / 1000.0
        if held_sec < 0 or held_sec >= float(hold_min):
            return None

        entry = float(position["entry_price"])
        init_sl = float(position.get("initial_stop_price") or position["stop_loss_price"])
        is_long = str(position["side"]).upper() == "LONG"
        r_unit = abs(entry - init_sl)
        pnl_unit = (float(mark_price) - entry) if is_long else (entry - float(mark_price))
        unrealized_r = (pnl_unit / r_unit) if r_unit > 1e-9 else 0.0

        # Allow immediate defensive cut near stop (-0.75R) or strong windfall lock (+1.20R)
        if unrealized_r <= -0.75 or unrealized_r >= 1.20:
            return None

        return (
            f"持仓防抖锁拦截：{position['symbol']} 建仓仅 {int(held_sec)}s（未满最小持仓观察期 {hold_min}s），"
            f"当前浮盈亏 {unrealized_r:+.2f}R 属正常盘中呼吸波动，保护止损 ({position['stop_loss_price']}) 已在账本端实时生效；"
            f"严禁因秒级噪音频繁市价平仓白磨手续费，请维持持仓观察或仅在浮盈时使用 set_stop_loss 收紧止损。"
        )

    def validate_stop_move(
        self,
        position: Dict[str, Any],
        new_stop_price: float,
        mark_price: float,
    ) -> Optional[str]:
        """Validate tighten-only stop-loss movement before delegating to ledger."""
        try:
            new_sl = float(new_stop_price)
        except (TypeError, ValueError):
            return f"新止损价 stop_loss_price={new_stop_price!r} 非法。"
        if new_sl <= 0:
            return "新止损价必须大于 0。"

        cur_sl = float(position["stop_loss_price"])
        is_long = str(position["side"]).upper() == "LONG"
        mark = float(mark_price)

        if is_long:
            if new_sl <= cur_sl:
                return (
                    f"LONG 止损只许上移收紧（当前止损 {cur_sl}，提交 {new_sl} 为放宽或未变，严禁放宽扛单）。"
                )
            if new_sl >= mark:
                return f"LONG 新止损价 {new_sl} 必须严格低于当前标记价 {mark}。"
        else:
            if new_sl >= cur_sl:
                return (
                    f"SHORT 止损只许下移收紧（当前止损 {cur_sl}，提交 {new_sl} 为放宽或未变，严禁放宽扛单）。"
                )
            if new_sl <= mark:
                return f"SHORT 新止损价 {new_sl} 必须严格高于当前标记价 {mark}。"
        return None

    def validate_take_profits(
        self,
        position: Dict[str, Any],
        take_profits: List[Dict[str, Any]],
        mark_price: float,
    ) -> Optional[str]:
        side_u = str(position["side"]).upper()
        entry = float(position["entry_price"])
        mark = float(mark_price)
        return self._validate_tp_list(
            take_profits=take_profits,
            side_u=side_u,
            long_min_px=max(entry, mark),
            short_max_px=min(entry, mark),
        )

    @staticmethod
    def _validate_tp_list(
        take_profits: List[Dict[str, Any]],
        side_u: str,
        long_min_px: float,
        short_max_px: float,
    ) -> Optional[str]:
        if not isinstance(take_profits, list):
            return "take_profits 必须为数组列表。"
        if len(take_profits) > 3:
            return f"止盈分档 take_profits 最多允许 3 档（当前提交 {len(take_profits)} 档）。"

        pct_sum = 0.0
        for idx, tp in enumerate(take_profits, start=1):
            if not isinstance(tp, dict):
                return f"第 {idx} 档止盈参数必须为对象。"
            try:
                px = float(tp.get("price", 0.0))
                pct = float(tp.get("percent", 0.0))
            except (TypeError, ValueError):
                return f"第 {idx} 档止盈 price/percent 数值非法。"
            if px <= 0 or pct <= 0:
                return f"第 {idx} 档止盈 price ({px}) 与 percent ({pct}) 均必须大于 0。"
            if side_u == "LONG" and px <= long_min_px:
                return f"第 {idx} 档 LONG 止盈价 {px} 必须严格高于参考入场/现价 {long_min_px}。"
            if side_u == "SHORT" and px >= short_max_px:
                return f"第 {idx} 档 SHORT 止盈价 {px} 必须严格低于参考入场/现价 {short_max_px}。"
            pct_sum += pct

        if pct_sum > 100.0 + 1e-9:
            return f"止盈各档比例之和 ({pct_sum:.2f}%) 不可超过 100%。"
        return None

    def validate_watch(
        self,
        symbol: str,
        watches: List[Dict[str, Any]],
        mark_price: float,
        now_ms: Optional[int] = None,
        account: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Validate watch conditions and optional risk-reducing preset actions."""
        sym = str(symbol or "").strip().upper()
        if sym not in self.config.symbol_whitelist:
            return f"监控标的 {sym or '<空>'} 不在交易白名单 {self.config.symbol_whitelist} 内。"

        if not isinstance(watches, list):
            return "watches 参数必须为列表（传空列表 [] 表示清空该标的预警）。"

        try:
            mark = float(mark_price)
        except (TypeError, ValueError):
            mark = 0.0
        if mark <= 0:
            return f"{sym} 当前标记价 mark_price={mark_price!r} 无效，无法校验 Watch 价位。"

        up_count = 0
        down_count = 0
        time_count = 0

        for idx, spec in enumerate(watches, start=1):
            if not isinstance(spec, dict):
                return f"第 {idx} 条 Watch 格式非法，必须为字典对象。"
            kind = str(spec.get("kind", "")).strip().upper()
            if kind not in WATCH_KINDS:
                return f"第 {idx} 条 Watch kind={kind!r} 非法，仅支持 {sorted(WATCH_KINDS)}。"

            note = str(spec.get("note", "")).strip()
            if not note:
                return f"第 {idx} 条 Watch 必须填写非空备注 note（说明唤醒后的求证意图或应对计划）。"

            if kind in UP_WATCH_KINDS:
                up_count += 1
                if up_count > 1:
                    return f"{sym} 向上方向预警（TOUCH_ABOVE/CLOSE_ABOVE）最多允许设置 1 条。"
            elif kind in DOWN_WATCH_KINDS:
                down_count += 1
                if down_count > 1:
                    return f"{sym} 向下方向预警（TOUCH_BELOW/CLOSE_BELOW）最多允许设置 1 条。"
            elif kind == "AT_TIME":
                time_count += 1
                if time_count > 1:
                    return f"{sym} 定时唤醒预警（AT_TIME）最多允许设置 1 条。"

            if kind == "AT_TIME":
                at_ms = spec.get("at_ms")
                if at_ms is None:
                    return f"第 {idx} 条 AT_TIME 预警必须提供毫秒时间戳 at_ms。"
                try:
                    at_ms_i = int(at_ms)
                except (TypeError, ValueError):
                    return f"第 {idx} 条 AT_TIME at_ms={at_ms!r} 非法。"
                if now_ms is not None and at_ms_i <= int(now_ms):
                    return f"第 {idx} 条 AT_TIME 时间戳 {at_ms_i} 必须晚于当前时间 {now_ms}。"
            else:
                lvl_raw = spec.get("level")
                try:
                    lvl = float(lvl_raw)
                except (TypeError, ValueError):
                    return f"第 {idx} 条 {kind} 预警必须提供大于 0 的触发价 level。"
                if lvl <= 0:
                    return f"第 {idx} 条 {kind} 触发价 level={lvl} 必须大于 0。"
                if kind == "TOUCH_ABOVE" and lvl <= mark:
                    return (
                        f"第 {idx} 条 TOUCH_ABOVE 触发价 {lvl} 已被当前标记价 {mark} 穿越（须严格高于 {mark}）。"
                    )
                if kind == "TOUCH_BELOW" and lvl >= mark:
                    return (
                        f"第 {idx} 条 TOUCH_BELOW 触发价 {lvl} 已被当前标记价 {mark} 穿越（须严格低于 {mark}）。"
                    )

            action = spec.get("action")
            if action is not None:
                if not isinstance(action, dict):
                    return f"第 {idx} 条 Watch 的预设动作 action 必须为字典对象或 null。"
                atype = str(action.get("type", "")).strip().upper()
                if atype not in RISK_REDUCING_PRESET_TYPES:
                    return (
                        f"第 {idx} 条 Watch 预设动作类型 {atype!r} 被拒绝：Preset 仅严格允许减风险动作 "
                        f"{sorted(RISK_REDUCING_PRESET_TYPES)}，严禁自动开仓、加仓或反手。"
                    )
                if atype == "MOVE_STOP":
                    if action.get("position_id") is None or action.get("stop_loss_price") is None:
                        return f"第 {idx} 条 MOVE_STOP 预设必须包含 position_id 与 stop_loss_price。"
                    try:
                        pid = int(action["position_id"])
                        sl_px = float(action["stop_loss_price"])
                    except (TypeError, ValueError):
                        return f"第 {idx} 条 MOVE_STOP 参数数值非法。"
                    if sl_px <= 0:
                        return f"第 {idx} 条 MOVE_STOP stop_loss_price 必须大于 0。"
                    if account is not None:
                        pos = next(
                            (p for p in account.get("positions", []) if int(p["position_id"]) == pid),
                            None,
                        )
                        if pos is None:
                            return f"第 {idx} 条 MOVE_STOP 引用的 position_id={pid} 当前不存在。"
                        cur_sl = float(pos["stop_loss_price"])
                        if pos["side"] == "LONG" and sl_px <= cur_sl:
                            return f"第 {idx} 条 MOVE_STOP 预设新止损 {sl_px} 必须高于当前 LONG 止损 {cur_sl}。"
                        if pos["side"] == "SHORT" and sl_px >= cur_sl:
                            return f"第 {idx} 条 MOVE_STOP 预设新止损 {sl_px} 必须低于当前 SHORT 止损 {cur_sl}。"
                elif atype == "CLOSE":
                    if action.get("position_id") is None:
                        return f"第 {idx} 条 CLOSE 预设必须指定 position_id。"
                    pct = float(action.get("close_percent", 100.0))
                    if pct <= 0 or pct > 100.0:
                        return f"第 {idx} 条 CLOSE 预设 close_percent={pct} 须位于 (0, 100]。"
                elif atype == "CANCEL_ORDER":
                    if action.get("order_id") is None:
                        return f"第 {idx} 条 CANCEL_ORDER 预设必须指定 order_id。"

        return None
