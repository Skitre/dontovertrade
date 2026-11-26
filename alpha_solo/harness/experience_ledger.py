"""Deterministic pure-Python `ExperienceLedger` for AlphaTrader-Solo.

Implements wtfibought's anti-hallucination experience governance:
- Entry kinds: `HYPOTHESIS`, `RULE`, `EXECUTION_GAP`
- Directions: `OPPORTUNITY`, `RESTRICTION`, `EXECUTION`
- Deterministic code accounting (never trusting LLM self-grading):
  * Promote `HYPOTHESIS -> RULE` when current segment has `>= 5` trades across `>= 3` distinct `close_day`s
    and net PnL supports it (`> 0` for `OPPORTUNITY`, `< 0` for violated `RESTRICTION`).
  * Demote `RULE -> HYPOTHESIS` if subsequent segment accumulates `>= 5` trades with opposite net PnL
    (unless `pinned=True`).
  * Retire after 10 consecutive reviews with no new trades (unless `pinned` or active `RESTRICTION`).
  * Enforce caps: max 10 active entries, max 2 restriction rules.
- `render_memory()` injects concise `[经验账本]` text containing ONLY `RULE`s and `EXECUTION_GAP`s broken `>= 2` times.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

ENTRY_KINDS: set[str] = {"HYPOTHESIS", "RULE", "EXECUTION_GAP"}
ENTRY_DIRECTIONS: set[str] = {"OPPORTUNITY", "RESTRICTION", "EXECUTION"}

MAX_ACTIVE_ENTRIES = 10
MAX_RESTRICTION_RULES = 2
PROMOTE_MIN_TRADES = 5
PROMOTE_MIN_DISTINCT_DAYS = 3
DEMOTE_MIN_TRADES = 5
RETIRE_IDLE_REVIEWS = 10


def _ms_to_utc_day(ts_ms: Optional[int]) -> str:
    if not ts_ms:
        return "1970-01-01"
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


@dataclass
class ExperienceEntry:
    exp_id: int
    pattern_key: str
    kind: str  # HYPOTHESIS | RULE | EXECUTION_GAP
    direction: str  # OPPORTUNITY | RESTRICTION | EXECUTION
    statement: str
    pinned: bool = False
    active: bool = True
    retired_reason: Optional[str] = None
    segment_trades: List[Dict[str, Any]] = field(default_factory=list)
    total_trades: int = 0
    total_net_pnl: float = 0.0
    broken_count: int = 0
    idle_reviews: int = 0
    citations_count: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)

    def segment_net_pnl(self) -> float:
        return round(sum(float(t.get("net_pnl", 0.0)) for t in self.segment_trades), 4)

    def segment_distinct_days(self) -> int:
        return len({str(t.get("close_day", "")) for t in self.segment_trades if t.get("close_day")})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperienceLedger:
    """Code-settled experience ledger preventing premature rule crystallization and superstitions."""

    def __init__(
        self,
        max_active_entries: int = MAX_ACTIVE_ENTRIES,
        max_restriction_rules: int = MAX_RESTRICTION_RULES,
    ) -> None:
        self.max_active_entries = int(max_active_entries)
        self.max_restriction_rules = int(max_restriction_rules)
        self.entries: Dict[int, ExperienceEntry] = {}
        self._key_to_id: Dict[str, int] = {}
        self._next_id = 1
        self._touched_in_cycle: set[int] = set()
        self.review_count = 0

    def upsert_entry(
        self,
        pattern_key: str,
        statement: str,
        kind: str = "HYPOTHESIS",
        direction: str = "OPPORTUNITY",
        pinned: bool = False,
    ) -> ExperienceEntry:
        kind_u = kind.strip().upper()
        dir_u = direction.strip().upper()
        if kind_u not in ENTRY_KINDS:
            raise ValueError(f"Unsupported kind={kind!r}, expected {sorted(ENTRY_KINDS)}")
        if dir_u not in ENTRY_DIRECTIONS:
            raise ValueError(f"Unsupported direction={direction!r}, expected {sorted(ENTRY_DIRECTIONS)}")

        key = pattern_key.strip()
        existing_id = self._key_to_id.get(key)
        if existing_id is not None and existing_id in self.entries:
            ent = self.entries[existing_id]
            if statement.strip():
                ent.statement = statement.strip()
            if pinned:
                ent.pinned = True
            if not ent.active:
                ent.active = True
                ent.retired_reason = None
                ent.idle_reviews = 0
                ent.segment_trades = []
            self._enforce_caps()
            return ent

        eid = self._next_id
        self._next_id += 1
        ent = ExperienceEntry(
            exp_id=eid,
            pattern_key=key,
            kind=kind_u,
            direction=dir_u,
            statement=statement.strip() or key,
            pinned=bool(pinned),
            active=True,
            history=[{"event": "CREATED", "kind": kind_u, "direction": dir_u}],
        )
        self.entries[eid] = ent
        self._key_to_id[key] = eid
        self._enforce_caps()
        return ent

    def record_debrief_classifications(
        self,
        classifications: List[Dict[str, Any]],
    ) -> List[ExperienceEntry]:
        """Ingest objective trade debrief classifications before calling `settle_review()`.

        Each classification item supports:
        - `exp_id` (int, optional) or `pattern_key` (str)
        - `statement` (str)
        - `kind` ("HYPOTHESIS" | "RULE" | "EXECUTION_GAP")
        - `direction` ("OPPORTUNITY" | "RESTRICTION" | "EXECUTION")
        - `net_pnl` (float)
        - `close_day` ("YYYY-MM-DD", optional; or derived from `closed_at_ms`)
        - `position_id` (int, optional)
        - `violated` (bool, optional; default True for EXECUTION_GAP / RESTRICTION)
        - `pinned` (bool, optional)
        """
        updated: List[ExperienceEntry] = []
        for item in classifications:
            exp_id = item.get("exp_id")
            ent: Optional[ExperienceEntry] = None
            if exp_id is not None and int(exp_id) in self.entries:
                ent = self.entries[int(exp_id)]
                if not ent.active:
                    ent.active = True
                    ent.retired_reason = None
                    ent.idle_reviews = 0
                    ent.segment_trades = []
            else:
                direction = str(item.get("direction", "OPPORTUNITY")).upper()
                default_kind = "EXECUTION_GAP" if direction == "EXECUTION" else "HYPOTHESIS"
                kind = str(item.get("kind", default_kind)).upper()
                key = str(item.get("pattern_key") or f"{direction}:{item.get('statement', '')[:32]}").strip()
                ent = self.upsert_entry(
                    pattern_key=key,
                    statement=str(item.get("statement") or key),
                    kind=kind,
                    direction=direction,
                    pinned=bool(item.get("pinned", False)),
                )

            close_day = str(
                item.get("close_day") or _ms_to_utc_day(item.get("closed_at_ms"))
            ).strip()
            net_pnl = float(item.get("net_pnl", 0.0))
            violated = bool(item.get("violated", ent.direction in {"RESTRICTION", "EXECUTION"}))

            trade_rec = {
                "position_id": int(item.get("position_id", 0)),
                "close_day": close_day,
                "net_pnl": round(net_pnl, 4),
                "violated": violated,
            }
            ent.segment_trades.append(trade_rec)
            ent.total_trades += 1
            ent.total_net_pnl = round(ent.total_net_pnl + net_pnl, 4)
            if ent.kind == "EXECUTION_GAP" and violated:
                ent.broken_count += 1
            ent.idle_reviews = 0
            self._touched_in_cycle.add(ent.exp_id)
            updated.append(ent)

        return updated

    def settle_review(self) -> Dict[str, Any]:
        """Run deterministic promotion, demotion, idle retirement, and capacity enforcement."""
        self.review_count += 1
        promoted: List[int] = []
        demoted: List[int] = []
        retired: List[int] = []

        for eid, ent in sorted(self.entries.items()):
            if not ent.active:
                continue

            touched = eid in self._touched_in_cycle
            if touched:
                ent.idle_reviews = 0
            else:
                ent.idle_reviews += 1

            seg_count = len(ent.segment_trades)
            seg_days = ent.segment_distinct_days()
            seg_pnl = ent.segment_net_pnl()

            # 1. Promotion: HYPOTHESIS -> RULE
            if ent.kind == "HYPOTHESIS" and seg_count >= PROMOTE_MIN_TRADES and seg_days >= PROMOTE_MIN_DISTINCT_DAYS:
                supports_rule = (
                    (ent.direction == "OPPORTUNITY" and seg_pnl > 0.0)
                    or (ent.direction == "RESTRICTION" and seg_pnl < 0.0)
                )
                if supports_rule:
                    ent.kind = "RULE"
                    ent.history.append(
                        {
                            "review": self.review_count,
                            "event": "PROMOTED_TO_RULE",
                            "segment_trades": seg_count,
                            "distinct_days": seg_days,
                            "segment_net_pnl": seg_pnl,
                        }
                    )
                    ent.segment_trades = []
                    promoted.append(eid)

            # 2. Demotion: RULE -> HYPOTHESIS (when subsequent segment has >=5 trades with opposite net PnL)
            elif ent.kind == "RULE" and (not ent.pinned) and seg_count >= DEMOTE_MIN_TRADES:
                opposite_pnl = (
                    (ent.direction == "OPPORTUNITY" and seg_pnl < 0.0)
                    or (ent.direction == "RESTRICTION" and seg_pnl > 0.0)
                )
                if opposite_pnl:
                    ent.kind = "HYPOTHESIS"
                    ent.history.append(
                        {
                            "review": self.review_count,
                            "event": "DEMOTED_TO_HYPOTHESIS",
                            "segment_trades": seg_count,
                            "segment_net_pnl": seg_pnl,
                        }
                    )
                    ent.segment_trades = []
                    demoted.append(eid)

            # 3. Retirement after 10 consecutive idle reviews (unless pinned or active restriction)
            if (
                ent.active
                and ent.idle_reviews >= RETIRE_IDLE_REVIEWS
                and (not ent.pinned)
                and ent.direction != "RESTRICTION"
            ):
                ent.active = False
                ent.retired_reason = f"连续 {ent.idle_reviews} 轮复盘无新增关联样本自动退役"
                ent.history.append(
                    {
                        "review": self.review_count,
                        "event": "RETIRED_IDLE",
                        "idle_reviews": ent.idle_reviews,
                    }
                )
                retired.append(eid)

        self._touched_in_cycle.clear()
        cap_changes = self._enforce_caps()

        return {
            "review_no": self.review_count,
            "promoted_ids": promoted,
            "demoted_ids": demoted + cap_changes["demoted_restriction_ids"],
            "retired_ids": retired + cap_changes["evicted_entry_ids"],
            "active_count": len(self.active_entries()),
            "restriction_rule_count": len(self.active_restriction_rules()),
        }

    def _enforce_caps(self) -> Dict[str, List[int]]:
        demoted_restrictions: List[int] = []
        evicted_entries: List[int] = []

        # Cap 1: Max 2 active restriction RULEs
        rest_rules = self.active_restriction_rules()
        if len(rest_rules) > self.max_restriction_rules:
            # Keep pinned first, then strongest negative loss evidence (abs(total_net_pnl)), then most trades
            rest_rules_sorted = sorted(
                rest_rules,
                key=lambda e: (
                    1 if e.pinned else 0,
                    abs(e.total_net_pnl),
                    e.total_trades,
                    e.exp_id,
                ),
                reverse=True,
            )
            for overflow in rest_rules_sorted[self.max_restriction_rules :]:
                if not overflow.pinned:
                    overflow.kind = "HYPOTHESIS"
                    overflow.history.append(
                        {"review": self.review_count, "event": "CAP_DEMOTED_RESTRICTION_RULE"}
                    )
                    demoted_restrictions.append(overflow.exp_id)

        # Cap 2: Max 10 active entries
        actives = self.active_entries()
        if len(actives) > self.max_active_entries:
            def _keep_priority(e: ExperienceEntry) -> tuple[int, int, int, int]:
                kind_rank = 3 if e.kind == "RULE" else (2 if (e.kind == "EXECUTION_GAP" and e.broken_count >= 2) else 1)
                return (1 if e.pinned else 0, kind_rank, e.total_trades + e.broken_count, e.exp_id)

            actives_sorted = sorted(actives, key=_keep_priority, reverse=True)
            for overflow in actives_sorted[self.max_active_entries :]:
                if not overflow.pinned:
                    overflow.active = False
                    overflow.retired_reason = f"超出活跃经验上限 ({self.max_active_entries}) 自动淘汰"
                    overflow.history.append(
                        {"review": self.review_count, "event": "CAP_EVICTED_ACTIVE"}
                    )
                    evicted_entries.append(overflow.exp_id)

        return {
            "demoted_restriction_ids": demoted_restrictions,
            "evicted_entry_ids": evicted_entries,
        }

    def active_entries(self) -> List[ExperienceEntry]:
        return [e for _, e in sorted(self.entries.items()) if e.active]

    def active_restriction_rules(self) -> List[ExperienceEntry]:
        return [
            e
            for e in self.active_entries()
            if e.kind == "RULE" and e.direction == "RESTRICTION"
        ]

    def record_citations(self, exp_ids: List[int]) -> List[int]:
        recorded: List[int] = []
        for eid in dict.fromkeys(exp_ids):
            ent = self.entries.get(int(eid))
            if ent is not None and ent.active:
                ent.citations_count += 1
                recorded.append(ent.exp_id)
        return recorded

    def render_memory(self) -> str:
        """Render concise `[经验账本]` memory containing ONLY active `RULE`s and `EXECUTION_GAP`s broken >= 2 times."""
        qualifying: List[ExperienceEntry] = [
            e
            for e in self.active_entries()
            if e.kind == "RULE" or (e.kind == "EXECUTION_GAP" and e.broken_count >= 2)
        ]
        if not qualifying:
            return ""

        lines = ["[经验账本]（请在决策中严格遵守已验证规则，引用时标注 #编号）"]
        for e in qualifying:
            pin_tag = "[PIN]" if e.pinned else ""
            if e.kind == "RULE":
                lines.append(
                    f"- #{e.exp_id} [{e.kind}/{e.direction}]{pin_tag} {e.statement} "
                    f"(样本:{e.total_trades}笔, 累计PnL:${e.total_net_pnl:+.2f})"
                )
            else:
                lines.append(
                    f"- #{e.exp_id} [EXECUTION_GAP]{pin_tag} {e.statement} "
                    f"(历史违背:{e.broken_count}次)"
                )
        return "\n".join(lines)

    def snapshot(self) -> List[Dict[str, Any]]:
        return [copy.deepcopy(e.to_dict()) for _, e in sorted(self.entries.items())]
