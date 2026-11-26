"""20 Automated Trading Skills organized into 5 Tactical Families for AlphaTrader-Solo Skill-Harness.

Each `SkillSpec` defines the tactical scope, required read tools (subset of the 11 read data tools),
allowed write/account tools (subset of the 9 serial trade tools), and deterministic guardrail rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

FAMILY_1_COMMITMENT = "持仓承诺与失效审计"
FAMILY_2_STRUCTURE = "多周期趋势与结构求证"
FAMILY_3_MICROSTRUCTURE = "资金面与微观盘口求证"
FAMILY_4_EXECUTION = "合规建仓与分档计划"
FAMILY_5_DEFENSE = "移损布防与回撤守卫"

SKILL_FAMILIES: Tuple[str, ...] = (
    FAMILY_1_COMMITMENT,
    FAMILY_2_STRUCTURE,
    FAMILY_3_MICROSTRUCTURE,
    FAMILY_4_EXECUTION,
    FAMILY_5_DEFENSE,
)


@dataclass(frozen=True)
class SkillSpec:
    name: str
    family: str
    title: str
    description: str
    required_data_tools: Tuple[str, ...]
    allowed_trade_tools: Tuple[str, ...]
    guardrail_rules: Tuple[str, ...]

    def allowed_tools(self) -> List[str]:
        """Return deduplicated list of all data and trade tools unlocked by this skill."""
        seen: Dict[str, None] = {}
        for t in self.required_data_tools:
            seen[t] = None
        for t in self.allowed_trade_tools:
            seen[t] = None
        return list(seen.keys())

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["required_data_tools"] = list(self.required_data_tools)
        data["allowed_trade_tools"] = list(self.allowed_trade_tools)
        data["guardrail_rules"] = list(self.guardrail_rules)
        return data


_SKILL_SPECS_LIST: List[SkillSpec] = [
    # =========================================================================
    # Family 1: 持仓承诺与失效审计 (4 skills)
    # =========================================================================
    SkillSpec(
        name="plan_invalidation_check",
        family=FAMILY_1_COMMITMENT,
        title="持仓剧本失效条件逐笔核验",
        description="核对当前在途持仓的原定建仓逻辑与失效条件（invalidation_condition），若客观行情已触发失效则果断平仓或修订剧本，严禁抗单。",
        required_data_tools=("market_snapshot", "indicators", "kline_structure", "klines"),
        allowed_trade_tools=("get_account", "close_position", "write_plan", "set_stop_loss"),
        guardrail_rules=(
            "必须先读取持仓标的 market_snapshot 与关键结构指标，核实是否触及原定 invalidation_condition。",
            "若原失效条件已客观触发，只允许执行 close_position，严禁放宽止损或无依据改写剧本掩盖亏损。",
        ),
    ),
    SkillSpec(
        name="profit_lock_trail_eval",
        family=FAMILY_1_COMMITMENT,
        title="浮盈锁利与分步推保护评估",
        description="针对浮盈达到 +1R 及以上的在途仓位，结合最新波段支撑/阻力评估上移（做多）或下移（做空）保护性止损与止盈分档。",
        required_data_tools=("market_snapshot", "indicators", "kline_structure"),
        allowed_trade_tools=("get_account", "set_stop_loss", "set_take_profit", "close_position"),
        guardrail_rules=(
            "移动止损严格遵循只收紧不放宽（LONG 仅许上移、SHORT 仅许下移）。",
            "新止损位须保留合理 ATR 呼吸空间，避免贴近现价被常规噪音扫出。",
        ),
    ),
    SkillSpec(
        name="limit_order_stale_review",
        family=FAMILY_1_COMMITMENT,
        title="挂单时效与偏离度清理审计",
        description="审查未成交限价挂单的挂出时长、与最新标记价偏离幅度及冻结保证金占用，及时撤销失效或结构已变迁的陈旧挂单。",
        required_data_tools=("market_snapshot", "kline_structure", "orderbook_depth"),
        allowed_trade_tools=("get_account", "cancel_order", "set_watch"),
        guardrail_rules=(
            "对已偏离关键支撑阻力位或冻结过多可用保证金的陈旧限价单优先执行 cancel_order。",
            "撤单后如需继续跟踪价位，改用零保证金占用的 set_watch 条件预警。",
        ),
    ),
    SkillSpec(
        name="fill_and_event_reconcile",
        family=FAMILY_1_COMMITMENT,
        title="成交通知与预警触发对账处置",
        description="在限价成交、止盈止损触发或 Watch+Preset 自动执行后，核对最新账户净值、剩余敞口与历史成交记录，完成善后收尾。",
        required_data_tools=("market_snapshot", "trade_and_round_history", "indicators"),
        allowed_trade_tools=("get_account", "set_stop_loss", "set_take_profit", "cancel_order", "write_plan"),
        guardrail_rules=(
            "必须核对最新账户快照与成交历史，确认剩余仓位均有有效保护止损。",
            "禁止在未完成对账前于空仓标的盲目追单。",
        ),
    ),
    # =========================================================================
    # Family 2: 多周期趋势与结构求证 (4 skills)
    # =========================================================================
    SkillSpec(
        name="multi_tf_trend_alignment",
        family=FAMILY_2_STRUCTURE,
        title="多周期均线与动量共振求证",
        description="联合读取短周期与中周期 K 线、EMA(9/21/55)、MACD 与 ADX 客观数值，验证多周期趋势方向是否一致共振。",
        required_data_tools=("market_snapshot", "klines", "indicators", "kline_structure", "funding_history"),
        allowed_trade_tools=("get_account", "set_watch"),
        guardrail_rules=(
            "求证阶段仅做客观指标对齐与预警布设，如需开仓须在证据齐备后切换到合规建仓技能。",
            "严禁在大小周期均线背离且 ADX 低迷时强行定性为单边趋势。",
        ),
    ),
    SkillSpec(
        name="key_level_breakout_probe",
        family=FAMILY_2_STRUCTURE,
        title="关键高低点突破有效性求证",
        description="结合近期枢轴高低点（Pivot High/Low）、成交量放大倍数（volume_ratio_20）及盘口深度，鉴别真突破与假刺破。",
        required_data_tools=("market_snapshot", "kline_structure", "indicators", "orderbook_depth"),
        allowed_trade_tools=("get_account", "set_watch"),
        guardrail_rules=(
            "突破求证必须核验量能比与收盘实体占比（last_bar_body_ratio），缩量针刺优先视为假突破观察。",
            "关键位尚未突破前仅允许布设 TOUCH/CLOSE 监控预警，不提前左侧重仓猜突破。",
        ),
    ),
    SkillSpec(
        name="pullback_support_verify",
        family=FAMILY_2_STRUCTURE,
        title="顺势回踩支撑/阻力企稳验证",
        description="在主趋势明确的前提下，核验价格回撤至 EMA21/EMA55 或前波段枢轴位时的波幅收敛与 RSI 企稳信号。",
        required_data_tools=("market_snapshot", "klines", "indicators", "kline_structure"),
        allowed_trade_tools=("get_account", "set_watch"),
        guardrail_rules=(
            "回踩验证须明确下方结构失效价，计算潜在盈亏比是否大于等于 1.5R。",
            "若回踩伴随放量长阴击穿关键支撑，立即放弃做多假设。",
        ),
    ),
    SkillSpec(
        name="volatility_squeeze_scan",
        family=FAMILY_2_STRUCTURE,
        title="布林带压缩与波动率扩张扫描",
        description="扫描布林带宽度（bb_width_pct）、ATR 占比与波动率异动统计，识别低波蓄势临界区或极端波动扩张风险。",
        required_data_tools=("market_snapshot", "volatility_alert_stats", "indicators", "kline_structure"),
        allowed_trade_tools=("get_account", "set_watch"),
        guardrail_rules=(
            "压缩蓄势未选择方向前优先通过上下轨双向 set_watch 守株待兔。",
            "波动率极端放大时须等比例下调潜在建仓杠杆与名义本金。",
        ),
    ),
    # =========================================================================
    # Family 3: 资金面与微观盘口求证 (4 skills)
    # =========================================================================
    SkillSpec(
        name="funding_crowding_audit",
        family=FAMILY_3_MICROSTRUCTURE,
        title="资金费率拥挤度与逼仓风险审计",
        description="读取近期资金费率序列与均值，识别多头过热高费率踩踏风险或空头极端负费率轧空结构。",
        required_data_tools=("market_snapshot", "funding_history", "derivatives_oi", "indicators"),
        allowed_trade_tools=("get_account", "set_watch"),
        guardrail_rules=(
            "当资金费率处于极端拥挤区间时，严禁顺着拥挤方向高位市价追单。",
            "费率套利或反向博弈须叠加 K 线结构拐点确认。",
        ),
    ),
    SkillSpec(
        name="orderbook_liquidity_probe",
        family=FAMILY_3_MICROSTRUCTURE,
        title="盘口买卖深度失衡与滑点探测",
        description="检查盘口最优买卖价差（spread_bps）、前十档挂单厚度及买卖失衡度（imbalance_ratio），评估市价冲击成本。",
        required_data_tools=("market_snapshot", "orderbook_depth", "kline_structure"),
        allowed_trade_tools=("get_account", "cancel_order"),
        guardrail_rules=(
            "盘口点差异常拓宽或深度稀薄时禁止使用市价单重仓冲击，应切换限价分档或观望。",
            "不得仅凭瞬时盘口挂单失衡单独开仓。",
        ),
    ),
    SkillSpec(
        name="oi_momentum_divergence",
        family=FAMILY_3_MICROSTRUCTURE,
        title="持仓量（OI）变化与价格动量背离核查",
        description="对比 4h 持仓量增减、大户多空比与价格涨跌幅，辨析新增资金推动型趋势与存量平仓驱动型反抽。",
        required_data_tools=("market_snapshot", "derivatives_oi", "funding_history", "indicators"),
        allowed_trade_tools=("get_account", "set_watch"),
        guardrail_rules=(
            "价格创新高但持仓量显著萎缩且动量背离时，警惕多头力竭，不宜追高。",
            "所有衍生品结论必须引用工具返回的真实比率数值。",
        ),
    ),
    SkillSpec(
        name="cross_asset_macro_check",
        family=FAMILY_3_MICROSTRUCTURE,
        title="跨资产强弱轮动与宏观快讯联检",
        description="横向对比白名单主流币种（BTC/ETH/SOL）涨跌离散度并检索近期宏观与市场快讯，定位领涨龙头与补涨/领跌标的。",
        required_data_tools=("cross_asset_snapshot", "news_archive", "market_snapshot", "indicators"),
        allowed_trade_tools=("get_account", "set_watch"),
        guardrail_rules=(
            "做多优先选择相对强度领先且结构完好的龙头标的，做空优先选择破位领跌弱势标的。",
            "重大宏观风险事件窗口期内严格控制总止损风险敞口。",
        ),
    ),
    # =========================================================================
    # Family 4: 合规建仓与分档计划 (4 skills)
    # =========================================================================
    SkillSpec(
        name="market_momentum_entry",
        family=FAMILY_4_EXECUTION,
        title="右侧动量确认合规建仓",
        description="在完成行情与技术指标求证后，按风控配额执行带强制保护止损、分档止盈与明确失效剧本的右侧市价/混合建仓。",
        required_data_tools=("market_snapshot", "indicators", "kline_structure", "funding_history"),
        allowed_trade_tools=("get_account", "open_position", "set_watch"),
        guardrail_rules=(
            "执行 open_position 前该标的本轮必须已完成 market_snapshot 与技术指标/结构读取（EvidenceBeforeOpenGate）。",
            "必须附带保护侧有效 stop_loss_price、不超过 3 档止盈及非空 invalidation_condition；若触及保证金上限须按 qty_at_cap 下调重提。",
        ),
    ),
    SkillSpec(
        name="ladder_limit_entry",
        family=FAMILY_4_EXECUTION,
        title="支撑阻力分档限价挂单建仓",
        description="围绕关键回踩支撑或反弹阻力区间设计 1-5 档阶梯限价挂单（偏离现价 <=5% 且严守非可立即成交方向），降低入场均价成本。",
        required_data_tools=("market_snapshot", "kline_structure", "indicators", "orderbook_depth"),
        allowed_trade_tools=("get_account", "open_position", "cancel_order", "set_watch"),
        guardrail_rules=(
            "LONG 限价单必须严格低于当前标记价，SHORT 限价单必须严格高于当前标记价，且偏离度不超过 5%。",
            "总挂单加在途同向仓位保证金不得超过单标的 margin_pct_max 上限。",
        ),
    ),
    SkillSpec(
        name="conviction_position_reverse",
        family=FAMILY_4_EXECUTION,
        title="高确信结构反转一键反手",
        description="当原持仓逻辑彻底证伪且反向多维证据充分共振时，原子化平掉旧仓并建立带完整风控计划的反向仓位。",
        required_data_tools=("market_snapshot", "indicators", "kline_structure", "funding_history", "derivatives_oi"),
        allowed_trade_tools=("get_account", "reverse_position", "close_position", "set_watch"),
        guardrail_rules=(
            "反手操作必须通过同标的完整行情证据门禁与新仓位 TradeGuard 校验，严禁情绪化频繁翻空翻多。",
            "第一阶段承诺审计期内禁止借反手在空仓标的违规开新仓。",
        ),
    ),
    SkillSpec(
        name="take_profit_rung_plan",
        family=FAMILY_4_EXECUTION,
        title="多级止盈目标重规划与剧本同步",
        description="根据最新波段阻力/支撑枢轴与波动率水平，动态优化在途仓位的 1-3 档止盈目标比例与持仓剧本记录。",
        required_data_tools=("market_snapshot", "kline_structure", "indicators"),
        allowed_trade_tools=("get_account", "set_take_profit", "write_plan"),
        guardrail_rules=(
            "止盈档位最多 3 档，各档比例之和不得超过 100%，且价格必须位于有利盈利侧。",
            "修改止盈计划时同步维护清晰的剧本失效条件，不降低原定风控标准。",
        ),
    ),
    # =========================================================================
    # Family 5: 移损布防与回撤守卫 (4 skills)
    # =========================================================================
    SkillSpec(
        name="tighten_stop_protection",
        family=FAMILY_5_DEFENSE,
        title="结构跟进止损单向收紧布防",
        description="依据新抬高的波段低点（LONG）或下移的波段高点（SHORT）单向收紧止损位，持续压缩账户最大潜在止损回撤。",
        required_data_tools=("market_snapshot", "kline_structure", "indicators"),
        allowed_trade_tools=("get_account", "set_stop_loss", "write_plan"),
        guardrail_rules=(
            "止损严禁向亏损放大方向移动；执行前通过 QuoteDriftGate 校验最新报价无超限漂移。",
            "新止损位须严格位于当前标记价的安全侧（LONG < mark_price, SHORT > mark_price）。",
        ),
    ),
    SkillSpec(
        name="watch_and_preset_deploy",
        family=FAMILY_5_DEFENSE,
        title="关键位盯盘预警与减风险预设部署",
        description="为在途仓位或重点观察标的部署价格触达/收盘确认/定时唤醒 Watch，并可绑定自动收紧止损、减仓或撤单的减风险 Preset。",
        required_data_tools=("market_snapshot", "kline_structure", "indicators"),
        allowed_trade_tools=("get_account", "set_watch", "cancel_order"),
        guardrail_rules=(
            "单标的最多同时挂载 1 个向上、1 个向下、1 个时间条件预警，且 TOUCH 价位不得已被现价穿越。",
            "Preset 自动动作严格限定为 MOVE_STOP、CLOSE、CANCEL_ORDER 三类减风险动作，严禁无人值守开仓。",
        ),
    ),
    SkillSpec(
        name="drawdown_exposure_cut",
        family=FAMILY_5_DEFENSE,
        title="账户回撤超限主动降敞口守卫",
        description="当账户从净值高点回撤扩大或全部止损潜在亏损占净值比偏高时，主动减平弱势仓位、撤销挂单并收紧剩余止损。",
        required_data_tools=("market_snapshot", "cross_asset_snapshot", "trade_and_round_history"),
        allowed_trade_tools=("get_account", "close_position", "cancel_order", "set_stop_loss"),
        guardrail_rules=(
            "回撤守卫期间严禁逆势补仓摊平亏损成本，只允许执行减仓、平仓、撤单或收紧止损。",
            "优先砍掉未达预期或浮亏逼近止损的弱势敞口，保留现金主权。",
        ),
    ),
    SkillSpec(
        name="choppy_regime_stand_aside",
        family=FAMILY_5_DEFENSE,
        title="无序震荡市空仓克制与边界守望",
        description="当市场处于窄幅无序拉锯、多空信号相互矛盾或费率盘口无明显优势时，主动放弃勉强交易，仅设区间边界预警并静默结案。",
        required_data_tools=("market_snapshot", "indicators", "kline_structure", "volatility_alert_stats"),
        allowed_trade_tools=("get_account", "cancel_order", "set_watch"),
        guardrail_rules=(
            "严禁在无结构优势的震荡中段强行频繁刷单磨损手续费。",
            "空仓观望同样是完整高质量决策，须明确给出区间突破唤醒条件与 [SYMBOL] 总结。",
        ),
    ),
]

TRADER_SKILLS_REGISTRY: Dict[str, SkillSpec] = {spec.name: spec for spec in _SKILL_SPECS_LIST}


def get_skill_spec(name: str) -> SkillSpec:
    if name not in TRADER_SKILLS_REGISTRY:
        raise KeyError(f"Unknown trading skill: {name!r}")
    return TRADER_SKILLS_REGISTRY[name]


def list_skill_summaries() -> List[Dict[str, Any]]:
    return [
        {
            "name": s.name,
            "family": s.family,
            "title": s.title,
            "description": s.description,
            "required_data_tools": list(s.required_data_tools),
            "allowed_trade_tools": list(s.allowed_trade_tools),
        }
        for s in _SKILL_SPECS_LIST
    ]
