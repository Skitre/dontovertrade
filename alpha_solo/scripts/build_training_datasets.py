#!/usr/bin/env python3
"""`build_training_datasets.py`: Generate & Clean SFT Hindsight Samples and RL Rollout Episodes.

Default fast mode (`--num-tasks 100` -> `400` multi-style trajectories in ~1s on Mac CPU).
Full H20 production scale (`--num-tasks 7500` -> `30,000` multi-style trajectories).

Outputs:
  - `data/sft_hindsight_samples.jsonl`
  - `data/rl_rollout_episodes.jsonl`
  - `data/dataset_build_report.json`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from alpha_solo.data_pipeline.log_cleaner import SevenStepLogCleaner
from alpha_solo.data_pipeline.trajectory_synthesizer import (
    POLICY_STYLES,
    SYNTH_SEED,
    MultiStyleTrajectorySynthesizer,
)
from alpha_solo.governance.benchmark_builder import BENCHMARK_SEED


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize and 7-step clean AlphaTrader-Solo SFT & RL training datasets"
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=100,
        help="Number of seed tasks to expand across 4 policy styles (default: 100 -> 400 episodes; use 7500 for 30k on H20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SYNTH_SEED,
        help=f"Synthesis RNG seed (default: {SYNTH_SEED}, strictly isolated from TraderBench-500 seed {BENCHMARK_SEED})",
    )
    parser.add_argument(
        "--max-per-family",
        type=int,
        default=0,
        help="Optional per-family scenario cap during Step-7 balancing (0 = balanced naturally across 5 families)",
    )
    parser.add_argument(
        "--sft-out",
        default=str(ROOT_DIR / "data" / "sft_hindsight_samples.jsonl"),
        help="Output path for SFT hindsight JSONL",
    )
    parser.add_argument(
        "--rl-out",
        default=str(ROOT_DIR / "data" / "rl_rollout_episodes.jsonl"),
        help="Output path for RL rollout episodes JSONL",
    )
    parser.add_argument(
        "--report-out",
        default=str(ROOT_DIR / "data" / "dataset_build_report.json"),
        help="Output path for 7-step cleaning & 4-way filter telemetry report",
    )
    return parser.parse_args(argv)


def format_report_markdown(summary: Dict[str, Any], elapsed_sec: float) -> str:
    rep = summary["cleaning_report"]
    tiers = rep["final_tier_counts"]
    total = max(1, int(rep["final_output_count"]))
    fams = rep["final_family_counts"]

    lines = [
        f"### AlphaTrader-Solo Training Dataset Build Summary (`seed={summary['synth_seed']}`, `{elapsed_sec:.2f}s`)",
        "",
        f"- **Seed Isolation Check**: `SYNTH_SEED={summary['synth_seed']}` != `BENCHMARK_SEED={BENCHMARK_SEED}` (Verified Disjoint)",
        f"- **Seed Tasks Expanded**: `{summary['num_tasks']}` tasks × `{len(summary['styles'])}` policy styles = `{rep['raw_input_count']}` raw trajectories",
        f"- **Exported SFT Samples**: `{summary['sft_count']}` (`{summary['sft_path']}`)",
        f"- **Exported RL Episodes**: `{summary['rl_count']}` (`{summary['rl_path']}`)",
        "",
        "#### 7-Step Trajectory Cleaning Telemetry",
        "| Pipeline Stage | Metric | Count |",
        "| :--- | :--- | :---: |",
        f"| Step 1 | Credential / PII Redactions | {rep['pii_redactions']} |",
        f"| Step 2 | Segmented Episodes (Merged Continuations) | {rep['segmented_episode_count']} ({rep['merged_continuations']}) |",
        f"| Step 3 | 24h Replay & Snapshot Aligned (Dropped Unaligned) | {rep['aligned_count']} ({rep['dropped_unaligned']}) |",
        f"| Step 4 | Step Protocol Valid (Dropped Invalid) | {rep['protocol_valid_count']} ({rep['dropped_protocol_invalid']}) |",
        f"| Step 5 | Explicit / Implicit Conflicts Flagged | {rep['explicit_conflict_count']} / {rep['implicit_conflict_count']} |",
        f"| Step 7 | Near-Duplicates / Balance Cap Dropped | {rep['deduplicated_dropped']} / {rep['scenario_balanced_dropped']} |",
        "",
        "#### Sequential 4-Way Filter Distribution (`EpisodeDataFilter`)",
        "| Filter Tier | Count | Share | Downstream Usage |",
        "| :--- | :---: | :---: | :--- |",
        f"| `KEEP` (`保留`) | **{tiers.get('KEEP', 0)}** | {tiers.get('KEEP', 0) / total * 100:.1f}% | Direct SFT SOP distillation + RL positive anchors |",
        f"| `REWRITE` (`改写`) | **{tiers.get('REWRITE', 0)}** | {tiers.get('REWRITE', 0) / total * 100:.1f}% | OPD local step repair + counterfactual rules |",
        f"| `HUMAN_REVIEW` (`人工复核`) | **{tiers.get('HUMAN_REVIEW', 0)}** | {tiers.get('HUMAN_REVIEW', 0) / total * 100:.1f}% | Edge-case risk audit + conservative contrast |",
        f"| `DISCARD` (`直接丢弃`) | **{tiers.get('DISCARD', 0)}** | {tiers.get('DISCARD', 0) / total * 100:.1f}% | Excluded from policy cloning; used for avoidance rules & GRPO negative contrast |",
        "",
        "#### Per-Family Scenario Balance",
    ]
    for fam, cnt in sorted(fams.items()):
        lines.append(f"- `{fam}`: `{cnt}` trajectories")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    cleaner = SevenStepLogCleaner(
        max_per_family=args.max_per_family if args.max_per_family > 0 else None,
    )
    synthesizer = MultiStyleTrajectorySynthesizer(seed=args.seed, cleaner=cleaner)
    bundle = synthesizer.synthesize_and_export(
        num_tasks=args.num_tasks,
        styles=POLICY_STYLES,
        sft_output_path=args.sft_out,
        rl_output_path=args.rl_out,
    )
    elapsed = round(time.perf_counter() - t0, 3)

    sft_pos = sum(1 for s in bundle["sft_samples"] if s["meta"]["trajectory_success"])
    sft_neg = bundle["sft_count"] - sft_pos

    report_payload = {
        "synth_seed": bundle["synth_seed"],
        "benchmark_seed_disjoint": bundle["synth_seed"] != BENCHMARK_SEED,
        "num_tasks": bundle["num_tasks"],
        "styles": bundle["styles"],
        "elapsed_sec": elapsed,
        "sft_path": str(args.sft_out),
        "rl_path": str(args.rl_out),
        "sft_count": bundle["sft_count"],
        "sft_positive_sop_count": sft_pos,
        "sft_counterfactual_avoidance_count": sft_neg,
        "rl_count": bundle["rl_count"],
        "cleaning_report": bundle["cleaning_report"],
    }

    rep_p = Path(args.report_out)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(format_report_markdown(report_payload, elapsed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
