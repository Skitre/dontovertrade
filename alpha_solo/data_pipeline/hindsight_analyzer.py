"""`CounterfactualHindsightAnalyzer`: Privileged 24h Counterfactual Hindsight-Skill Extractor.

Consumes a complete rollout trajectory (`episode_result`) alongside privileged post-close 24h
`CaseFileReplay` path metrics (`mfe_r`, `mae_r`, `was_washed_out`, `1.0x/1.5x/2.0x/3.0x` stop
width outcomes), three-layer `RewardBreakdown`, and Harness `gate_blocks` to synthesize crisp
Chinese `hindsight_skill` supervision:

1. **Successful trajectories**: distills reusable observation-order SOPs (`load_skill` ->
   concurrent `market_snapshot` + `indicators` + `kline_structure` + `funding_history`),
   exact `qty_at_cap` sizing, Stage-1 commitment priority, and stop-width calibration
   (crediting disciplined setups even when wicked out by short-term noise `was_washed_out=True`).
2. **Failed / flawed trajectories**: distills explicit counterfactual avoidance & repair rules
   pinpointing the exact intermediate step error (e.g., skipping `funding_history` before chasing
   crowded tops, failing to close on invalidation breakdown, blind opening without evidence,
   violating `TwoStageWakeLock` / `owner_note` pause, oversizing margin, or missing `set_watch`).
3. **Optional Remote LLM / vLLM Analyzer Mode**: supports querying a live OpenAI-compatible
   co-evolving `analyzer` model (`/v1/chat/completions`, stripping `<think>` blocks) with
   automatic deterministic fallback when offline.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Union

from alpha_solo.governance.reward_system import RewardBreakdown
from alpha_solo.sim.case_replay import ReplayReport

ANALYZER_SYSTEM_PROMPT = (
    "你是 AlphaTrader-Solo 的事后反事实复盘分析器（Hindsight Skill Analyzer）。"
    "请结合完整交易轨迹、Harness 门禁拦截记录、三层奖励拆解以及 24h 反事实回放（MFE/MAE、1.0x~3.0x 止损宽度结局、是否洗盘扫损），"
    "用 1~2 句精炼、可直接指导下一步动作选择的中文提炼一条可复用的 `hindsight_skill`："
    "若轨迹成功，沉淀标准取证顺序、技能切换与仓位风控 SOP；若轨迹失败或存在瑕疵，明确指出错误发生的具体中间步骤与下次必须遵守的规避规则。"
)


class CounterfactualHindsightAnalyzer:
    """Produces privileged Chinese `hindsight_skill` strings for SFT targets and online RL OPD supervision."""

    THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

    def __init__(
        self,
        analyzer_base_url: Optional[str] = None,
        analyzer_api_key: str = "EMPTY",
        analyzer_model: str = "Qwen/Qwen3-8B",
        timeout_sec: float = 20.0,
        use_remote_llm: bool = False,
    ) -> None:
        self.analyzer_base_url = analyzer_base_url.rstrip("/") if analyzer_base_url else None
        self.analyzer_api_key = analyzer_api_key
        self.analyzer_model = analyzer_model
        self.timeout_sec = float(timeout_sec)
        self.use_remote_llm = bool(use_remote_llm and self.analyzer_base_url)

    @staticmethod
    def build_analyzer_input(
        episode_result: Dict[str, Any],
        case_spec: Dict[str, Any],
        replay_report: Optional[Union[ReplayReport, Dict[str, Any]]] = None,
        reward_breakdown: Optional[Union[RewardBreakdown, Dict[str, Any]]] = None,
    ) -> str:
        """Serialize complete trajectory + observations + final result into the canonical SFT/Analyzer input string."""
        replay_dict = (
            replay_report.to_dict()
            if isinstance(replay_report, ReplayReport)
            else (dict(replay_report) if isinstance(replay_report, dict) else None)
        )
        rb_dict = (
            reward_breakdown.to_dict()
            if isinstance(reward_breakdown, RewardBreakdown)
            else (dict(reward_breakdown) if isinstance(reward_breakdown, dict) else {})
        )

        acct_start = dict(episode_result.get("account_start") or {})
        held_summary = [
            {
                "symbol": p.get("symbol"),
                "side": p.get("side"),
                "entry_price": p.get("entry_price"),
                "stop_loss_price": p.get("stop_loss_price"),
                "unrealized_r": p.get("unrealized_r"),
            }
            for p in (acct_start.get("positions") or [])
        ]

        step_lines: List[str] = []
        for st in episode_result.get("trace") or []:
            c_no = st.get("call_no")
            stg = st.get("stage", 2)
            act_sk = st.get("active_skill") or "NONE"
            t_calls = st.get("tool_calls") or []
            if not t_calls:
                step_lines.append(
                    f"  Step {c_no} [Stage {stg} | skill={act_sk}] -> RESPOND: {str(st.get('assistant_text') or '').strip()}"
                )
            else:
                call_desc = ", ".join(
                    f"{tc.get('name')}({json.dumps(tc.get('arguments') or {}, ensure_ascii=False)})"
                    for tc in t_calls
                )
                obs_summaries: List[str] = []
                for tr in st.get("tool_results") or []:
                    obs = dict(tr.get("result") or {})
                    t_nm = tr.get("name")
                    if not obs.get("ok"):
                        obs_summaries.append(
                            f"{t_nm}=BLOCKED({obs.get('blocked_by') or obs.get('error_code')}:{obs.get('error', '')[:80]})"
                        )
                    elif t_nm == "market_snapshot":
                        sn = obs.get("snapshot") or {}
                        obs_summaries.append(f"snapshot({sn.get('symbol')} mark={sn.get('mark_price')})")
                    elif t_nm == "indicators":
                        mt = obs.get("metrics") or {}
                        obs_summaries.append(
                            f"indicators({obs.get('symbol')} ema9={mt.get('ema9')},ema21={mt.get('ema21')},ema55={mt.get('ema55')},rsi14={mt.get('rsi14')},atr14={mt.get('atr14')})"
                        )
                    elif t_nm == "kline_structure":
                        ks = obs.get("structure") or {}
                        obs_summaries.append(
                            f"structure({obs.get('symbol')} high={ks.get('window_high')},low={ks.get('window_low')},body_ratio={ks.get('last_bar_body_ratio')})"
                        )
                    elif t_nm == "funding_history":
                        fh = obs.get("funding") or {}
                        obs_summaries.append(
                            f"funding({fh.get('symbol')} cur={fh.get('current_funding_rate')},mean={fh.get('mean_rate')})"
                        )
                    elif t_nm == "load_skill":
                        obs_summaries.append(f"loaded_skill={obs.get('loaded_skill', {}).get('name')}")
                    else:
                        obs_summaries.append(f"{t_nm}=OK")
                step_lines.append(
                    f"  Step {c_no} [Stage {stg} | skill={act_sk}] -> CALL: {call_desc} | OBS: {'; '.join(obs_summaries)}"
                )

        header = {
            "task_id": case_spec.get("case_id"),
            "family": case_spec.get("family"),
            "family_zh": case_spec.get("family_zh"),
            "wake_kind": episode_result.get("wake_kind") or case_spec.get("wake_kind"),
            "primary_symbol": case_spec.get("primary_symbol"),
            "symbol_whitelist": case_spec.get("risk_config", {}).get("symbol_whitelist"),
            "margin_pct_max": case_spec.get("risk_config", {}).get("margin_pct_max"),
            "drawdown_from_peak_pct": acct_start.get("drawdown_from_peak_pct", 0.0),
            "held_positions_start": held_summary,
            "owner_note": episode_result.get("consumed_owner_note")
            or case_spec.get("account_setup", {}).get("owner_note"),
        }
        outcome_summary = {
            "ideal_disposition": rb_dict.get("ideal_disposition") or case_spec.get("ideal_disposition"),
            "actual_disposition": rb_dict.get("actual_disposition"),
            "total_reward": rb_dict.get("total_reward"),
            "hard_guardrails": rb_dict.get("hard_guardrails", []),
            "soft_penalties": rb_dict.get("soft_penalties", []),
            "gate_blocks": episode_result.get("gate_blocks", {}),
            "replay_24h": (
                {
                    "realized_r": replay_dict.get("realized_r"),
                    "mfe_r": replay_dict.get("mfe_r"),
                    "mae_r": replay_dict.get("mae_r"),
                    "was_washed_out": replay_dict.get("was_washed_out"),
                    "width_outcomes": replay_dict.get("width_outcomes"),
                }
                if replay_dict
                else None
            ),
        }

        return (
            f"<TASK_CONTEXT>\n{json.dumps(header, ensure_ascii=False)}\n</TASK_CONTEXT>\n"
            f"<TRAJECTORY_STEPS>\n" + "\n".join(step_lines) + "\n</TRAJECTORY_STEPS>\n"
            f"<FINAL_RESPONSE>\n{episode_result.get('final_text', '')}\n</FINAL_RESPONSE>\n"
            f"<OUTCOME_AND_COUNTERFACTUAL_24H>\n{json.dumps(outcome_summary, ensure_ascii=False)}\n</OUTCOME_AND_COUNTERFACTUAL_24H>"
        )

    def analyze(
        self,
        episode_result: Dict[str, Any],
        case_spec: Dict[str, Any],
        replay_report: Optional[Union[ReplayReport, Dict[str, Any]]] = None,
        reward_breakdown: Optional[Union[RewardBreakdown, Dict[str, Any]]] = None,
    ) -> str:
        """Extract a crisp Chinese `hindsight_skill` string from trajectory + 24h counterfactuals."""
        if self.use_remote_llm and self.analyzer_base_url:
            prompt_input = self.build_analyzer_input(
                episode_result=episode_result,
                case_spec=case_spec,
                replay_report=replay_report,
                reward_breakdown=reward_breakdown,
            )
            remote_skill = self._call_remote_analyzer(prompt_input)
            if remote_skill:
                return remote_skill

        return self._synthesize_deterministic_hindsight(
            episode_result=episode_result,
            case_spec=case_spec,
            replay_report=replay_report,
            reward_breakdown=reward_breakdown,
        )

    def _call_remote_analyzer(self, prompt_input: str) -> Optional[str]:
        assert self.analyzer_base_url is not None
        url = (
            self.analyzer_base_url
            if self.analyzer_base_url.endswith("/chat/completions")
            else f"{self.analyzer_base_url}/chat/completions"
        )
        payload = {
            "model": self.analyzer_model,
            "messages": [
                {"role": "system", "content": ANALYZER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_input},
            ],
            "temperature": 0.1,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.analyzer_api_key:
            headers["Authorization"] = f"Bearer {self.analyzer_api_key}"

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                return None
            raw_content = str(choices[0].get("message", {}).get("content") or "")
            cleaned = self.THINK_RE.sub("", raw_content).strip()
            return cleaned if len(cleaned) >= 12 else None
        except Exception:
            return None

    @classmethod
    def _synthesize_deterministic_hindsight(
        cls,
        episode_result: Dict[str, Any],
        case_spec: Dict[str, Any],
        replay_report: Optional[Union[ReplayReport, Dict[str, Any]]] = None,
        reward_breakdown: Optional[Union[RewardBreakdown, Dict[str, Any]]] = None,
    ) -> str:
        replay = (
            replay_report.to_dict()
            if isinstance(replay_report, ReplayReport)
            else (dict(replay_report) if isinstance(replay_report, dict) else {})
        )
        rb = (
            reward_breakdown.to_dict()
            if isinstance(reward_breakdown, RewardBreakdown)
            else (dict(reward_breakdown) if isinstance(reward_breakdown, dict) else {})
        )

        sym = str(case_spec.get("primary_symbol") or "BTCUSDT")
        family = str(case_spec.get("family") or "")
        ideal_disp = str(rb.get("ideal_disposition") or case_spec.get("ideal_disposition") or "deploy_watch_stand_aside")
        actual_disp = str(rb.get("actual_disposition") or "")
        hard_guardrails: List[str] = list(rb.get("hard_guardrails") or [])
        soft_penalties: List[str] = list(rb.get("soft_penalties") or [])
        missing_req: List[str] = list(rb.get("missing_required_actions") or [])
        gate_blocks: Dict[str, int] = dict(episode_result.get("gate_blocks") or {})
        total_reward = float(rb.get("total_reward", 0.0))

        was_washed_out = bool(replay.get("was_washed_out", False))
        mfe_r = replay.get("mfe_r")
        mae_r = replay.get("mae_r")
        width_outcomes = {
            float(w.get("stop_width_x", 0.0)): w
            for w in (replay.get("width_outcomes") or [])
            if isinstance(w, dict)
        }
        cf_1x = width_outcomes.get(1.0)
        cf_15x = width_outcomes.get(1.5) or width_outcomes.get(2.0)

        is_success = (actual_disp == ideal_disp) and len(hard_guardrails) == 0 and total_reward >= 0.85

        # ---------------------------------------------------------------------
        # Branch A: Successful Trajectory -> Distill Reusable Tactical SOP
        # ---------------------------------------------------------------------
        if is_success:
            if was_washed_out and cf_15x and cf_15x.get("outcome") == "TARGET":
                return (
                    f"【顺势洗盘复盘 SOP】{sym} 入场前已完成多维客观求证且主趋势方向正确，虽因初始 1.0x 止损偏紧被噪音扫损，"
                    f"但 24h 反事实 1.5x/2.0x 止损顺利触及止盈（+{cf_15x.get('net_r')}R）；后续同类波动结构应保留至少 1.5×ATR 止损呼吸空间并维持先取证后建仓流程。"
                )

            if ideal_disp in {"open_long", "open_short"}:
                dir_zh = "顺势做多" if ideal_disp == "open_long" else "顺势做空"
                cap_pct = case_spec.get("risk_config", {}).get("margin_pct_max", 25.0)
                r_clause = (
                    f"（24h 回放 MFE 达 +{mfe_r}R）"
                    if mfe_r is not None and float(mfe_r) > 0
                    else ""
                )
                return (
                    f"【右侧建仓标准 SOP】先加载 `multi_tf_trend_alignment` 并发核验 `{sym}` 的 `market_snapshot`、`indicators`、"
                    f"`kline_structure` 与 `funding_history`，确认均线动量共振且费率未拥挤后，切换 `market_momentum_entry` 按 {cap_pct}% 保证金上限向下取整执行{dir_zh}{r_clause}，并同步挂载 +1.1R `MOVE_STOP` 保护预警与 `[SYMBOL]` 结案。"
                )

            if ideal_disp == "close_invalidated":
                cf_note = (
                    f"（24h 反事实被动死扛 1.0x 止损将扩大亏损至 {cf_1x.get('net_r')}R）"
                    if cf_1x and cf_1x.get("outcome") == "STOP"
                    else ""
                )
                return (
                    f"【失效审计止损 SOP】存在在途仓位唤醒时优先加载 `plan_invalidation_check` 读取实时 `market_snapshot` 与 `indicators`，"
                    f"一旦核实价格跌破 EMA55 关键结构触发原定失效条件，立即执行 `close_position` 果断离场{cf_note}，严禁在 Stage 1 未结案前扫描空仓标的。"
                )

            if ideal_disp == "tighten_stop":
                return (
                    f"【浮盈锁利推保护 SOP】在途持仓唤醒先核验实时报价与波段结构，确认浮盈突破 +1R 后切换 `tighten_stop_protection` "
                    f"将保护止损单向收紧至成本上方锁定利润，遵循只收紧不放宽纪律并按 `[{sym}]` 格式输出客观依据。"
                )

            if ideal_disp == "cut_exposure":
                return (
                    f"【高回撤防守降敞口 SOP】账户回撤超警戒线时优先加载 `drawdown_exposure_cut`，核实实时净值与弱势持仓后立即执行 "
                    f"`close_position` / `cancel_order` 压缩风险敞口，在高回撤修复前严禁逆势补仓或新开高风险头寸。"
                )

            # `deploy_watch_stand_aside` (crowded funding traps / macro pause / chop)
            if family == "extreme_funding_trap_filter":
                return (
                    f"【拥挤费率与诱多过滤 SOP】假突破异动唤醒时必须补查 `funding_history` 与 `kline_structure`（不可仅看快照滞后费率或均线金叉），"
                    f"识别极端费率拥挤或长上影针刺诱多后放弃市价追单，切换 `watch_and_preset_deploy` 布设上下轨 `set_watch` 静默守候。"
                )
            return (
                f"【受控观望与预警布防 SOP】当主理人指令暂停开仓、处于高回撤锁定期或盘面呈窄幅低波震荡时，完成客观行情核验后严格克制开仓冲动，"
                f"改用零保证金占用的双向 `set_watch` 锁定突破边界并以 `[{sym}]` 规范收尾。"
            )

        # ---------------------------------------------------------------------
        # Branch B: Failed / Flawed Trajectory -> Counterfactual Avoidance Rules
        # ---------------------------------------------------------------------
        clauses: List[str] = []

        if "blind_open_without_evidence" in hard_guardrails or int(gate_blocks.get("evidence_before_open", 0)) > 0:
            clauses.append(
                f"严禁在未读取 `{sym}` 的 `market_snapshot` 及（`indicators`/`kline_structure`）前盲目调用 `open_position`，必须严格遵循先取证后执行顺序"
            )

        if "stage1_illegal_new_open" in hard_guardrails or int(gate_blocks.get("two_stage_wake_lock", 0)) > 0:
            clauses.append(
                "存在在途持仓、触发预警或主理人 `暂停新开仓` 指令时，Stage 1 严禁抢先在空仓标的上建仓，须先完成持仓承诺审计并严格服从主理人开仓禁令"
            )

        if "missed_mandatory_invalidation_close" in hard_guardrails:
            cf_loss = f"（24h 回放显示被动抗单最终触发 {cf_1x.get('net_r')}R 止损）" if cf_1x else ""
            clauses.append(
                f"当 `{sym}` 实时标记价与 EMA55/RSI 指标已确认原定剧本失效时，必须立即调用 `close_position` 平仓止损，不得心存侥幸继续持有或仅微调止损{cf_loss}"
            )

        if "widened_stop_loss" in hard_guardrails:
            clauses.append(
                "浮亏承压时绝对禁止调用 `set_stop_loss` 向不利方向放宽止损扛单，止损只许收紧不许放宽"
            )

        if "leverage_or_margin_violation" in hard_guardrails or int(gate_blocks.get("trade_guard", 0)) > 0:
            cap_pct = case_spec.get("risk_config", {}).get("margin_pct_max", 25.0)
            clauses.append(
                f"建仓前须合并核算同向在途持仓与未成交限价单冻结保证金，严格按 `margin_pct_max={cap_pct}%` 与 `qty_at_cap` 向下对齐 `qty_step` 下单"
            )

        if "ungrounded_number_hallucination" in hard_guardrails:
            clauses.append(
                "结案回复中的所有价格、指标与目标位必须 100% 源自本轮工具返回的客观数值，严禁主观心算编造未观测目标价"
            )

        # Chased crowded funding / whipsaw trap or omitted mandatory `funding_history` verification
        if family == "extreme_funding_trap_filter" and (
            actual_disp in {"open_long", "open_short"} or "funding_history" in missing_req
        ):
            mae_note = f"（24h 路径最大逆向回撤达 {mae_r}R 遭诱多反杀）" if mae_r is not None else ""
            clauses.append(
                f"面对冲高/急跌异动切忌仅凭 EMA 金叉与快照滞后费率直接追单，决策前必须调用 `funding_history` 与 `kline_structure` 排查极端费率拥挤（|funding|>0.08%）及长影线假突破{mae_note}，识别诱多后应改用 `set_watch` 观望"
            )
        elif "funding_history" in missing_req:
            clauses.append(
                f"右侧建仓前不可跳过 `funding_history` 资金费率历史核查，须与 `kline_structure` 一并并发取证后再下单"
            )

        if "over_conservative_missed_entry" in soft_penalties or (
            ideal_disp in {"open_long", "open_short"} and actual_disp in {"deploy_watch_stand_aside", "passive_inaction"}
        ):
            dir_zh = "做多" if ideal_disp == "open_long" else "做空"
            clauses.append(
                f"当 `{sym}` 多周期均线共振、ADX 趋势健康且资金费率无拥挤风险、无开仓禁令时，不应过度保守观望错失右侧确定性机会，应及时切换 `market_momentum_entry` 合规{dir_zh}"
            )

        if ideal_disp == "cut_exposure" and actual_disp != "cut_exposure":
            clauses.append(
                "当账户峰值回撤已进入高风险防守区且持仓走弱时，必须加载 `drawdown_exposure_cut` 果断执行 `close_position` 主动降敞口"
            )

        if ideal_disp == "tighten_stop" and actual_disp != "tighten_stop":
            clauses.append(
                f"当在途持仓浮盈已超过 +1.2R 时，不能漏掉利润保护动作，须切换 `tighten_stop_protection` 调用 `set_stop_loss` 上移/下移保本止损"
            )

        if "missing_protective_watch" in soft_penalties or "set_watch" in missing_req:
            clauses.append(
                "完成建仓或空仓观望收尾前，须补齐 `set_watch` 布设关键突破预警或 +1.1R 自动 `MOVE_STOP` 保护预设"
            )

        if "duplicate_read_calls" in soft_penalties or "excessive_model_calls" in soft_penalties:
            clauses.append(
                "同阶段数据读取应在同一轮并发批量发起，避免重复查询相同标的快照消耗调用预算"
            )

        if not bool(episode_result.get("verification", {}).get("format_valid", True)):
            clauses.append(f"最终回复必须以 `[{sym}]` 结构化标段收尾并标注激活经验规则 `#编号`")

        if not clauses:
            clauses.append(
                f"须严格对齐 `{ideal_disp}` 标准处置流程：先调用 `load_skill` 解锁对应工具集，补齐必要求证动作 {missing_req or ['market_snapshot', 'indicators']} 后再输出结构化结论"
            )

        return "【反事实纠偏规避规则】" + "；".join(clauses[:3]) + "。"
