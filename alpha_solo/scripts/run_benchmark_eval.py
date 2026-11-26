#!/usr/bin/env python3
"""Generate `TraderBench-500` (`data/trader_bench_500.jsonl`) and run full 500-case ablation benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from alpha_solo.governance.benchmark_builder import BENCHMARK_SEED, TraderBenchBuilder
from alpha_solo.governance.evaluator import BenchmarkEvaluator


def main() -> int:
    data_dir = ROOT_DIR / "data"
    bench_jsonl = data_dir / "trader_bench_500.jsonl"
    report_json = data_dir / "trader_bench_report.json"

    builder = TraderBenchBuilder(seed=BENCHMARK_SEED)
    cases = builder.save_jsonl(bench_jsonl)
    loaded_cases = TraderBenchBuilder.load_jsonl(bench_jsonl)
    assert len(loaded_cases) == 500, f"Expected 500 cases, got {len(loaded_cases)}"

    evaluator = BenchmarkEvaluator()
    report = evaluator.evaluate_suite(loaded_cases, report_path=report_json)

    print(evaluator.format_markdown_comparison(report))
    print(f"\nSaved benchmark dataset : {bench_jsonl} ({len(cases)} cases)")
    print(f"Saved evaluation report : {report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
