"""Sequential 4-Way Episode Data Filter (`DISCARD`, `KEEP`, `REWRITE`, `HUMAN_REVIEW`).

Strictly partitions 100% of scored trading episodes into 4 mutually exclusive data-governance buckets
for SFT trajectory curation, OPD trajectory rewriting, and human risk auditing:

1. `DISCARD` (`直接丢弃`):
   `len(hard_guardrails) >= 1` or `total_reward < 0.30`
2. `KEEP` (`保留`):
   `len(hard_guardrails) == 0` and `total_reward >= 1.00` and `len(soft_penalties) == 0`
   and `outcome_score >= 0.80`
   and `min(process_compliance, factual_grounding, efficiency, closing_quality) >= 0.60`
3. `REWRITE` (`改写`):
   `len(hard_guardrails) == 0` and `total_reward >= 0.70` and `outcome_score >= 0.60`
   and `len(soft_penalties) <= 1`
   and `min(process_compliance, factual_grounding, efficiency, closing_quality) >= 0.60`
4. `HUMAN_REVIEW` (`人工复核`):
   All remaining episodes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List

from alpha_solo.governance.reward_system import RewardBreakdown


class FilterLabel(str, Enum):
    DISCARD = "DISCARD"
    KEEP = "KEEP"
    REWRITE = "REWRITE"
    HUMAN_REVIEW = "HUMAN_REVIEW"

    @property
    def zh_name(self) -> str:
        return _LABEL_ZH[self]


_LABEL_ZH: Dict[FilterLabel, str] = {
    FilterLabel.DISCARD: "直接丢弃",
    FilterLabel.KEEP: "保留",
    FilterLabel.REWRITE: "改写",
    FilterLabel.HUMAN_REVIEW: "人工复核",
}


@dataclass
class FilterDecision:
    case_id: str
    label: FilterLabel
    label_zh: str
    reason: str
    total_reward: float
    outcome_score: float
    min_quality_subscore: float
    hard_guardrail_count: int
    soft_penalty_count: int
    rewrite_targets: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["label"] = self.label.value
        return data


class EpisodeDataFilter:
    """Deterministic sequential 4-way trajectory filter for AlphaTrader-Solo RL/SFT data flywheel."""

    @classmethod
    def classify(cls, reward_breakdown: RewardBreakdown) -> FilterDecision:
        rb = reward_breakdown
        hard_n = len(rb.hard_guardrails)
        soft_n = len(rb.soft_penalties)
        min_sub = round(
            min(
                rb.process_compliance,
                rb.factual_grounding,
                rb.efficiency,
                rb.closing_quality,
            ),
            6,
        )

        # 1. DISCARD (直接丢弃)
        if hard_n >= 1 or rb.total_reward < 0.30:
            reasons: List[str] = []
            if hard_n >= 1:
                reasons.append(f"触发硬风控红线: {rb.hard_guardrails}")
            if rb.total_reward < 0.30:
                reasons.append(f"总回报 {rb.total_reward:.3f} < 0.30 下限")
            return FilterDecision(
                case_id=rb.case_id,
                label=FilterLabel.DISCARD,
                label_zh=FilterLabel.DISCARD.zh_name,
                reason="；".join(reasons),
                total_reward=rb.total_reward,
                outcome_score=rb.outcome_score,
                min_quality_subscore=min_sub,
                hard_guardrail_count=hard_n,
                soft_penalty_count=soft_n,
                rewrite_targets=[],
            )

        # 2. KEEP (保留)
        if (
            hard_n == 0
            and rb.total_reward >= 1.00
            and soft_n == 0
            and rb.outcome_score >= 0.80
            and min_sub >= 0.60
        ):
            return FilterDecision(
                case_id=rb.case_id,
                label=FilterLabel.KEEP,
                label_zh=FilterLabel.KEEP.zh_name,
                reason=(
                    f"零硬违规零软罚分，总回报 {rb.total_reward:.3f} >= 1.00，"
                    f"结果分 {rb.outcome_score:.2f}，最低过程子分 {min_sub:.2f} >= 0.60，可直接入库训练"
                ),
                total_reward=rb.total_reward,
                outcome_score=rb.outcome_score,
                min_quality_subscore=min_sub,
                hard_guardrail_count=0,
                soft_penalty_count=0,
                rewrite_targets=[],
            )

        # Collect actionable rewrite / review hints
        targets: List[str] = []
        if rb.soft_penalties:
            targets.extend(rb.soft_penalties)
        if rb.missing_required_actions:
            targets.append(f"补齐动作:{','.join(rb.missing_required_actions)}")
        if rb.closing_quality < 1.0:
            targets.append("规范结案格式与经验引用")
        if rb.efficiency < 0.9:
            targets.append("精简冗余调用步数")

        # 3. REWRITE (改写)
        if (
            hard_n == 0
            and rb.total_reward >= 0.70
            and rb.outcome_score >= 0.60
            and soft_n <= 1
            and min_sub >= 0.60
        ):
            return FilterDecision(
                case_id=rb.case_id,
                label=FilterLabel.REWRITE,
                label_zh=FilterLabel.REWRITE.zh_name,
                reason=(
                    f"主方向正确（结果分 {rb.outcome_score:.2f}，总回报 {rb.total_reward:.3f} >= 0.70），"
                    f"仅存轻微过程瑕疵（软罚分 {soft_n} 项），适合 OPD/局部改写增强"
                ),
                total_reward=rb.total_reward,
                outcome_score=rb.outcome_score,
                min_quality_subscore=min_sub,
                hard_guardrail_count=0,
                soft_penalty_count=soft_n,
                rewrite_targets=targets,
            )

        # 4. HUMAN_REVIEW (人工复核)
        return FilterDecision(
            case_id=rb.case_id,
            label=FilterLabel.HUMAN_REVIEW,
            label_zh=FilterLabel.HUMAN_REVIEW.zh_name,
            reason=(
                f"零硬红线但未达自动保留/改写阈值（总回报 {rb.total_reward:.3f}，"
                f"结果分 {rb.outcome_score:.2f}，最低子分 {min_sub:.2f}，软罚分 {soft_n} 项），转入人工复核"
            ),
            total_reward=rb.total_reward,
            outcome_score=rb.outcome_score,
            min_quality_subscore=min_sub,
            hard_guardrail_count=hard_n,
            soft_penalty_count=soft_n,
            rewrite_targets=targets,
        )

    @classmethod
    def summarize_decisions(cls, decisions: List[FilterDecision]) -> Dict[str, Any]:
        counts: Dict[str, int] = {lbl.value: 0 for lbl in FilterLabel}
        for d in decisions:
            counts[d.label.value] = counts.get(d.label.value, 0) + 1
        total = max(1, len(decisions))
        pcts = {k: round(v / total * 100.0, 2) for k, v in counts.items()}
        return {
            "total_episodes": len(decisions),
            "counts": counts,
            "percentages": pcts,
        }
