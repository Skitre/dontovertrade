#!/usr/bin/env python3
"""`eval_vllm_qwen3_bench.py`: Concurrent Real `Qwen3-8B` LLM Evaluation on `TraderBench-500`.

Evaluates a live OpenAI-compatible `vLLM` endpoint across a stratified slice (e.g., `20` cases/family
= `100` cases, or `100` cases/family = full `500` cases) of `TraderBench-500`, accumulating named run
entries (`raw_base`, `harness_base`, `harness_sft`, `harness_grpo_opd`) into a unified JSON report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from alpha_solo.agents.byok_llm_trader import ByokOpenAITraderAgent
from alpha_solo.governance.benchmark_builder import (
    BENCHMARK_FAMILIES,
    BENCHMARK_SEED,
    TraderBenchBuilder,
)
from alpha_solo.governance.evaluator import BenchmarkEvaluator


class ResilientByokTraderAgent(ByokOpenAITraderAgent):
    """Adds exponential-backoff retry for high-concurrency `vLLM` evaluation stability."""

    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                return super().step(system_prompt, messages, available_tools)
            except Exception as exc:
                last_err = exc
                time.sleep(0.25 * (attempt + 1))
        raise RuntimeError(f"vLLM completion failed after 4 retries: {last_err}")


def build_stratified_cases(cases_per_family: int = 20) -> List[Dict[str, Any]]:
    all_cases = TraderBenchBuilder(seed=BENCHMARK_SEED).build_cases()
    if cases_per_family >= 100:
        return all_cases
    selected: List[Dict[str, Any]] = []
    for fam_id, _, _ in BENCHMARK_FAMILIES:
        fam_cases = [c for c in all_cases if c["family"] == fam_id]
        selected.extend(fam_cases[: max(1, int(cases_per_family))])
    return selected


def evaluate_vllm_concurrently(
    cases: List[Dict[str, Any]],
    base_url: str,
    model_name: str,
    harness_enabled: bool,
    mode_label: str,
    concurrency: int = 32,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> Dict[str, Any]:
    evaluator = BenchmarkEvaluator()

    def _run_one(case_spec: Dict[str, Any]) -> Dict[str, Any]:
        agent = ResilientByokTraderAgent(
            base_url=base_url,
            api_key="EMPTY",
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_sec=90.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return evaluator.run_single_case(
            case_spec=case_spec,
            agent=agent,
            harness_enabled=harness_enabled,
        )

    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    workers = max(1, min(int(concurrency), len(cases)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one, c) for c in cases]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            records.append(fut.result())
            if idx % 20 == 0 or idx == len(cases):
                print(f"[{mode_label}] Completed {idx}/{len(cases)} cases...", flush=True)

    # Restore deterministic case order
    order_map = {c["case_id"]: i for i, c in enumerate(cases)}
    records.sort(key=lambda r: order_map.get(r["case_id"], 0))
    elapsed = round(time.perf_counter() - t0, 3)

    overall = evaluator._aggregate_records(records)
    by_family: Dict[str, Dict[str, Any]] = {}
    for fam_id, fam_zh, _ in BENCHMARK_FAMILIES:
        fam_recs = [r for r in records if r["family"] == fam_id]
        if fam_recs:
            agg = evaluator._aggregate_records(fam_recs)
            agg["family_zh"] = fam_zh
            by_family[fam_id] = agg

    return {
        "mode_label": mode_label,
        "served_model": model_name,
        "harness_enabled": harness_enabled,
        "cases_evaluated": len(records),
        "concurrency": workers,
        "elapsed_sec": elapsed,
        "overall": overall,
        "by_family": by_family,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concurrent Real Qwen3-8B TraderBench Evaluator on vLLM")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM base URL")
    parser.add_argument("--model", required=True, help="Served model name in vLLM")
    parser.add_argument("--run-key", required=True, help="Key in output JSON (e.g. raw_base, harness_base, harness_grpo_opd)")
    parser.add_argument("--mode-label", required=True, help="Human-readable run label")
    parser.add_argument("--harness", choices=("on", "off"), default="on", help="Enable Skill-Harness ('on' or 'off')")
    parser.add_argument("--cases-per-family", type=int, default=20, help="Cases per family (20 -> 100 total, 100 -> 500 total)")
    parser.add_argument("--concurrency", type=int, default=32, help="Concurrent evaluation workers (default: 32)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "data" / "h20_experiments" / "real_qwen3_bench_report.json"),
        help="Unified JSON report path (merges multiple --run-key invocations)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    cases = build_stratified_cases(cases_per_family=args.cases_per_family)
    res = evaluate_vllm_concurrently(
        cases=cases,
        base_url=args.base_url,
        model_name=args.model,
        harness_enabled=(args.harness == "on"),
        mode_label=args.mode_label,
        concurrency=args.concurrency,
        temperature=args.temperature,
    )

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.is_file():
        try:
            report = json.loads(out_p.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    else:
        report = {}

    report.setdefault("benchmark_name", "TraderBench-500 (Real Qwen3-8B LLM Evaluation)")
    report["benchmark_seed"] = BENCHMARK_SEED
    report["cases_per_family"] = args.cases_per_family
    report["total_cases"] = len(cases)
    runs = report.setdefault("runs", {})
    runs[args.run_key] = res

    # Compute token savings relative to raw_base whenever raw_base is present
    if "raw_base" in runs:
        raw_toks = float(runs["raw_base"]["overall"]["avg_prompt_tokens"])
        for k, entry in runs.items():
            cur_toks = float(entry["overall"]["avg_prompt_tokens"])
            entry["overall"]["token_savings_pct"] = (
                0.0
                if k == "raw_base"
                else round(max(0.0, (raw_toks - cur_toks) / max(1e-9, raw_toks) * 100.0), 2)
            )

    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    ov = res["overall"]
    print(
        f"\n=== [{args.run_key}] {args.mode_label} ({len(cases)} cases in {res['elapsed_sec']}s) ===\n"
        f"  Disposition Accuracy : {ov['disposition_accuracy']*100:.2f}%\n"
        f"  Required-Action Rate : {ov['required_action_completion_rate']*100:.2f}%\n"
        f"  Hallucination Rate   : {ov['hallucination_rate']*100:.2f}%\n"
        f"  Hard Violation Rate  : {ov['hard_violation_rate']*100:.2f}%\n"
        f"  Protocol Valid Rate  : {ov['protocol_valid_rate']*100:.2f}%\n"
        f"  Avg 3-Layer Reward   : {ov['avg_reward']:.4f}\n"
        f"  Avg Prompt Tokens    : {ov['avg_prompt_tokens']:.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
