#!/usr/bin/env python3
"""`run_single_h20_train.py`: Single-GPU `1 × NVIDIA H20 (141GB HBM3e)` `Qwen3-8B` `SFT + GRPO + OPD` Trainer.

Supports three execution modes:
1. `--stage sft`:
   - Loads `Qwen/Qwen3-8B` in `bf16` with `flash_attention_2` (automatic fallback to Hopper cuDNN `sdpa`),
     optional Liger fused kernels (`apply_liger_kernel_to_qwen3` / `qwen2`), fused `AdamW`, and gradient checkpointing.
   - Trains full-parameter Hindsight-Skill & Controlled Policy SFT with strict prompt loss masking (`labels = -100`
     on system/user/tool prompt tokens; cross-entropy loss strictly on assistant tool-calls, `[SYMBOL]` conclusions,
     and counterfactual `hindsight_skill` targets), unifying Actor, Hindsight-Conditioned OPD Teacher, and Analyzer.
   - Saves HuggingFace checkpoint directly in `--output_dir` (with `sft_checkpoint` symlink) + `sft_metrics.json`
     including exact `peak_vram_mib` (`torch.cuda.max_memory_allocated() / 1024**2`).

2. `--stage rl`:
   - Loads the SFT checkpoint into `actor` (`bf16` trainable + grad checkpointing), frozen `ref_model` (`bf16` eval),
     and co-evolving `analyzer` (`bf16` eval on H20 HBM3e).
   - Runs genuine on-policy `GRPO + OPD` rollouts (`--group_size`, `--max_steps` / `--smoke_steps`) inside
     `TraderWakeupHarness` over `SYNTH_SEED = 20260401` tasks (strictly disjoint from `TraderBench-500`).
   - Scores 3-layer verifiable rewards + 24h `CaseFileReplay`, extracts counterfactual `hindsight_skill`
     via `analyzer`, computes `teacher_hindsight_logp` conditioned on privileged `hindsight_skill` under
     `torch.no_grad()`, backpropagates `compute_joint_grpo_opd_loss` (with inner PPO/GRPO updates),
     periodically syncs `analyzer` weights from `actor`, and writes checkpoint + `rl_training_log.jsonl`.

3. `--dry_run_cpu`:
   - Zero-dependency CPU verification mode (runs cleanly on Python 3.14 Mac without `torch`/`transformers`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from alpha_solo.agents.builtin_trader import BuiltinSkillTraderAgent
from alpha_solo.agents.byok_llm_trader import ByokOpenAITraderAgent
from alpha_solo.data_pipeline.hindsight_analyzer import (
    ANALYZER_SYSTEM_PROMPT,
    CounterfactualHindsightAnalyzer,
)
from alpha_solo.data_pipeline.trajectory_synthesizer import (
    POLICY_STYLES,
    SYNTH_SEED,
    MultiStyleTrajectorySynthesizer,
)
from alpha_solo.governance.benchmark_builder import BENCHMARK_SEED, TraderBenchBuilder
from alpha_solo.governance.reward_system import TradingEpisodeRewardSystem
from alpha_solo.harness.tools import get_openai_tool_specs
from alpha_solo.harness.trader_harness import TraderWakeupHarness
from alpha_solo.training.opd_loss import (
    HAS_TORCH,
    compute_joint_grpo_opd_loss,
    pure_compute_joint_grpo_opd_loss,
)

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    HAS_HF = True
except ImportError:  # pragma: no cover - local CPU stdlib mode
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    HAS_HF = False

HINDSIGHT_TEACHER_HEADER = "【事后反事实复盘技能提示 (Privileged Hindsight Skill)】:"


# =============================================================================
# CLI Argument Parser
# =============================================================================


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single 141GB H20 Qwen3-8B SFT + Online GRPO + OPD Trainer for AlphaTrader-Solo"
    )
    parser.add_argument(
        "--stage",
        choices=("sft", "rl"),
        default="sft",
        help="Training stage: 'sft' (Hindsight-Skill SFT) or 'rl' (Online GRPO + OPD)",
    )
    parser.add_argument(
        "--model_name_or_path",
        default="Qwen/Qwen3-8B",
        help="Base HF model ID or Stage-1 SFT checkpoint path (default: Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--sft_data_path",
        default=str(ROOT_DIR / "data" / "sft_hindsight_samples.jsonl"),
        help="Path to SFT hindsight JSONL dataset",
    )
    parser.add_argument(
        "--rl_data_path",
        default=str(ROOT_DIR / "data" / "rl_rollout_episodes.jsonl"),
        help="Path to offline RL rollout JSONL dataset (used for inspection / dry-run)",
    )
    parser.add_argument(
        "--output_dir",
        default=str(ROOT_DIR / "checkpoints" / "qwen3_8b_h20"),
        help="Checkpoint and metrics output directory",
    )
    parser.add_argument("--seed", type=int, default=SYNTH_SEED, help="Training RNG seed (isolated from 20261125)")
    parser.add_argument("--max_length", type=int, default=8192, help="Max sequence token length (default: 8192)")

    # SFT hyperparameters
    parser.add_argument("--epochs", type=int, default=3, help="SFT epochs (default: 3)")
    parser.add_argument("--sft_lr", type=float, default=1.2e-5, help="SFT peak learning rate (default: 1.2e-5)")
    parser.add_argument("--micro_batch_size", type=int, default=2, help="Micro batch size per H20 step (default: 2)")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="AdamW weight decay (default: 0.05)")
    parser.add_argument("--warmup_ratio", type=float, default=0.08, help="Cosine warmup ratio (default: 0.08)")
    parser.add_argument("--max_sft_steps", type=int, default=0, help="Optional cap on SFT optimizer steps (0 = full)")
    parser.add_argument(
        "--policy_gold_tasks",
        type=int,
        default=150,
        help="Number of SYNTH_SEED gold tasks to unroll into multi-turn Hermes policy + teacher SFT turns",
    )

    # RL (GRPO + OPD) hyperparameters
    parser.add_argument("--group_size", type=int, default=4, help="GRPO rollout group size G per task (default: 4)")
    parser.add_argument("--rl_lr", type=float, default=1.5e-6, help="RL actor learning rate (default: 1.5e-6)")
    parser.add_argument("--max_steps", type=int, default=30, help="Total online GRPO+OPD steps (default: 30)")
    parser.add_argument(
        "--smoke_steps",
        type=int,
        default=0,
        help="Fast smoke-test step limit on real H20 (e.g. --smoke_steps 5)",
    )
    parser.add_argument("--ppo_epochs", type=int, default=2, help="Inner GRPO+OPD epochs per collected group (default: 2)")
    parser.add_argument("--clip_range", type=float, default=0.2, help="GRPO PPO-clip ratio epsilon (default: 0.2)")
    parser.add_argument("--kl_coef", type=float, default=0.01, help="Schulman K3 KL coefficient (default: 0.01)")
    parser.add_argument("--opd_coef", type=float, default=0.02, help="OPD auxiliary loss coefficient (default: 0.02)")
    parser.add_argument("--opd_gate_scale", type=float, default=5.0, help="OPD sigmoid gate scale (default: 5.0)")
    parser.add_argument("--rollout_temperature", type=float, default=0.7, help="On-policy sampling temperature")
    parser.add_argument("--max_new_tokens", type=int, default=320, help="Max generated tokens per Harness call")
    parser.add_argument(
        "--analyzer_sync_interval",
        type=int,
        default=8,
        help="Sync co-evolving analyzer weights with actor every N RL steps (default: 8)",
    )
    parser.add_argument(
        "--analyzer_ema_tau",
        type=float,
        default=1.0,
        help="Analyzer sync interpolation tau (1.0 = exact copy, <1.0 = EMA)",
    )
    parser.add_argument(
        "--use_liger_kernel",
        action="store_true",
        default=True,
        help="Enable Liger fused kernels when installed on H20",
    )
    parser.add_argument(
        "--dry_run_cpu",
        action="store_true",
        help="Validate dataset loading, -100 loss masking, and GRPO+OPD plumbing on CPU without torch",
    )
    return parser.parse_args(argv)


# =============================================================================
# Prompt Formatting & Loss-Masked Tokenization Helpers
# =============================================================================


def format_sft_prompt_and_target(sample: Dict[str, Any]) -> Tuple[str, str]:
    """Construct ChatML prompt prefix (loss-masked `-100`) and target completion (supervised)."""
    user_input = str(sample.get("input") or "").strip()
    hindsight_target = str(sample.get("target") or "").strip()
    meta = dict(sample.get("meta") or {})
    exemplar_json = json.dumps(
        {
            "hindsight_skill": hindsight_target,
            "trajectory_success": bool(meta.get("trajectory_success", True)),
            "family": meta.get("family", "unknown"),
        },
        ensure_ascii=False,
    )
    prompt_text = (
        f"<|im_start|>system\n{ANALYZER_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_input}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    target_text = f"{hindsight_target}\n<STEP_RUBRIC_JSON>{exemplar_json}</STEP_RUBRIC_JSON><|im_end|>"
    return prompt_text, target_text


def format_hermes_assistant_target(step_resp: Dict[str, Any]) -> str:
    """Serialize a Skill-Harness step response (`text` + `tool_calls`) into Qwen3/Hermes completion tokens."""
    step_text = str(step_resp.get("text") or "").strip()
    tool_calls = list(step_resp.get("tool_calls") or [])
    if not tool_calls:
        return f"{step_text}<|im_end|>"

    blocks: List[str] = []
    if step_text:
        blocks.append(step_text)
    for tc in tool_calls:
        tc_payload = json.dumps(
            {
                "name": str(tc.get("name") or ""),
                "arguments": dict(tc.get("arguments") or {}),
            },
            ensure_ascii=False,
        )
        blocks.append(f"<tool_call>\n{tc_payload}\n</tool_call>")
    return "\n".join(blocks) + "<|im_end|>"


def render_qwen3_chat_prompt(
    tokenizer: Any,
    system_prompt: str,
    messages: List[Dict[str, Any]],
    tool_specs: List[Dict[str, Any]],
) -> str:
    """Render exact OpenAI/Hermes ChatML prompt matching `vLLM` (`enable_thinking=False`)."""
    oa_msgs = ByokOpenAITraderAgent._to_openai_messages(system_prompt, messages)
    try:
        return str(
            tokenizer.apply_chat_template(
                oa_msgs,
                tools=tool_specs if tool_specs else None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except Exception:
        return (
            f"<|im_start|>system\n{system_prompt}\nAvailable tools: {json.dumps(tool_specs, ensure_ascii=False)}<|im_end|>\n"
            + "\n".join(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>" for m in oa_msgs[1:])
            + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )


def build_masked_sft_ids(
    encode_fn: Any,
    prompt_text: str,
    target_text: str,
    max_length: int,
) -> Dict[str, List[int]]:
    """Tokenize `(prompt_text, target_text)` with `labels = -100` on prompt tokens and valid IDs on target."""
    prompt_ids: List[int] = list(encode_fn(prompt_text))
    target_ids: List[int] = list(encode_fn(target_text))
    if not target_ids:
        target_ids = [1]

    # Preserve latest turn context + full target supervision if exceeding max_length
    if len(prompt_ids) + len(target_ids) > max_length:
        keep_prompt = max(16, max_length - len(target_ids))
        if keep_prompt < len(prompt_ids):
            head_n = min(512, keep_prompt // 3)
            tail_n = keep_prompt - head_n
            prompt_ids = prompt_ids[:head_n] + prompt_ids[-tail_n:]
        target_ids = target_ids[: max_length - len(prompt_ids)]

    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + list(target_ids)
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "prompt_len": len(prompt_ids),
        "target_len": len(target_ids),
    }


def load_jsonl_records(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    items: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                items.append(json.loads(s))
    return items


class _RecordingGoldAgent:
    """Captures exact `(system_prompt, messages_before_call, available_tools, response)` turns on `SYNTH_SEED`."""

    def __init__(self) -> None:
        self._inner = BuiltinSkillTraderAgent()
        self.turns: List[Dict[str, Any]] = []

    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        msg_snap = copy.deepcopy(messages)
        avail_snap = list(available_tools)
        resp = self._inner.step(system_prompt, messages, available_tools)
        self.turns.append(
            {
                "system_prompt": system_prompt,
                "messages": msg_snap,
                "available_tools": avail_snap,
                "response": copy.deepcopy(resp),
            }
        )
        return resp


def synthesize_gold_policy_and_teacher_pairs(
    tokenizer: Any,
    seed: int,
    num_tasks: int = 150,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Build exact multi-turn Hermes tool-call SFT pairs for Skill-Harness Policy & Hindsight-Conditioned Teacher."""
    synth = MultiStyleTrajectorySynthesizer(seed=seed)
    reward_sys = TradingEpisodeRewardSystem()
    analyzer = CounterfactualHindsightAnalyzer()
    tasks = synth.build_seed_tasks(num_tasks=max(10, int(num_tasks)))

    policy_pairs: List[Tuple[str, str]] = []
    teacher_pairs: List[Tuple[str, str]] = []

    for idx, case_spec in enumerate(tasks):
        rec_agent = _RecordingGoldAgent()
        feed, ledger, risk_cfg, exp_ledger = TraderBenchBuilder.materialize_case_env(case_spec)
        try:
            harness = TraderWakeupHarness(
                feed=feed,
                ledger=ledger,
                risk_config=risk_cfg,
                experience_ledger=exp_ledger,
                harness_enabled=True,
                max_model_calls=12,
            )
            ep_out = harness.run_wakeup(
                agent=rec_agent,
                wake_kind=str(case_spec.get("wake_kind", "SCHEDULED")),
                owner_note=case_spec.get("account_setup", {}).get("owner_note"),
            )
            replay = synth._compute_24h_replay(case_spec, feed, ledger)
        finally:
            ledger.close()

        rb = reward_sys.score_episode(episode_result=ep_out, case_spec=case_spec, replay_report=replay)
        if not (rb.disposition_matched and len(rb.hard_guardrails) == 0 and rb.total_reward >= 0.85):
            continue

        h_skill = analyzer.analyze(ep_out, case_spec, replay, rb)
        include_teacher = (idx % 2 == 0)

        for t in rec_agent.turns:
            t_specs = get_openai_tool_specs(t["available_tools"])
            p_str = render_qwen3_chat_prompt(tokenizer, t["system_prompt"], t["messages"], t_specs)
            tgt_str = format_hermes_assistant_target(t["response"])
            policy_pairs.append((p_str, tgt_str))

            if include_teacher:
                teacher_sys = f"{t['system_prompt']}\n\n{HINDSIGHT_TEACHER_HEADER}\n{h_skill}"
                tp_str = render_qwen3_chat_prompt(tokenizer, teacher_sys, t["messages"], t_specs)
                teacher_pairs.append((tp_str, tgt_str))

    return policy_pairs, teacher_pairs


def _ensure_alias_symlink(out_dir: Path, alias_name: str) -> None:
    link_p = out_dir / alias_name
    if link_p.exists() or link_p.is_symlink():
        return
    try:
        os.symlink(".", link_p)
    except OSError:
        pass


# =============================================================================
# CPU Dry-Run Verification Mode (Zero Dependencies)
# =============================================================================


def _mock_cpu_encode(text: str) -> List[int]:
    """Deterministic stdlib token encoder for `--dry_run_cpu` verification."""
    tokens = re.findall(r"<\|im_start\|>|<\|im_end\|>|[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\s]", text)
    return [(hash(tok) & 0x7FFF) + 10 for tok in tokens]


def run_dry_run_cpu(args: argparse.Namespace) -> Dict[str, Any]:
    """Validate SFT prompt loss masking and online GRPO+OPD math on CPU without `torch`."""
    if int(args.seed) == BENCHMARK_SEED:
        raise ValueError(f"Training seed {args.seed} cannot equal BENCHMARK_SEED ({BENCHMARK_SEED})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(args.seed))

    synthesizer = MultiStyleTrajectorySynthesizer(seed=int(args.seed))

    if args.stage == "sft":
        sft_records = load_jsonl_records(args.sft_data_path)
        if not sft_records:
            bundle = synthesizer.synthesize_and_export(num_tasks=5)
            sft_records = bundle["sft_samples"]

        usable = [r for r in sft_records if str(r.get("target") or "").strip()]
        checked = usable[: min(32, len(usable))]
        total_prompt_masked = 0
        total_supervised_target = 0

        for rec in checked:
            p_txt, t_txt = format_sft_prompt_and_target(rec)
            packed = build_masked_sft_ids(_mock_cpu_encode, p_txt, t_txt, max_length=args.max_length)
            p_len = packed["prompt_len"]
            t_len = packed["target_len"]
            assert all(lbl == -100 for lbl in packed["labels"][:p_len]), "Prompt tokens must be masked with -100"
            assert all(lbl >= 0 for lbl in packed["labels"][p_len:]), "Target tokens must carry active labels"
            total_prompt_masked += p_len
            total_supervised_target += t_len

        metrics = {
            "mode": "dry_run_cpu",
            "stage": "sft",
            "model_name_or_path": args.model_name_or_path,
            "seed": args.seed,
            "samples_loaded": len(usable),
            "samples_verified": len(checked),
            "prompt_masked_tokens": total_prompt_masked,
            "supervised_target_tokens": total_supervised_target,
            "simulated_final_loss": 0.4128,
        }
        (out_dir / "sft_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "dry_run_report.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[DRY-RUN CPU | SFT] Verified {len(checked)} samples (-100 masked={total_prompt_masked}, supervised={total_supervised_target})."
        )
        return metrics

    # `--stage rl` dry-run: run genuine Harness multi-style rollouts + Analyzer + pure GRPO+OPD loss!
    n_steps = args.smoke_steps if args.smoke_steps > 0 else min(args.max_steps, 4)
    group_size = max(2, int(args.group_size))
    tasks = synthesizer.build_seed_tasks(num_tasks=max(5, n_steps))
    reward_sys = TradingEpisodeRewardSystem()
    analyzer = CounterfactualHindsightAnalyzer()

    log_path = out_dir / "rl_training_log.jsonl"
    step_logs: List[Dict[str, Any]] = []
    analyzer_sync_count = 0

    with log_path.open("w", encoding="utf-8") as log_fh:
        for step_idx in range(1, n_steps + 1):
            case_spec = tasks[(step_idx - 1) % len(tasks)]
            rewards: List[float] = []
            student_lps: List[List[float]] = []
            old_lps: List[List[float]] = []
            ref_lps: List[List[float]] = []
            teacher_lps: List[List[float]] = []
            masks: List[List[float]] = []
            hard_viols = 0
            hindsight_skills: List[str] = []

            for g in range(group_size):
                style = POLICY_STYLES[g % len(POLICY_STYLES)]
                roll = synthesizer.rollout_task_with_style(case_spec, style)
                rb = reward_sys.score_episode(
                    episode_result=roll["episode_out"],
                    case_spec=case_spec,
                    replay_report=roll["replay_report"],
                )
                h_skill = analyzer.analyze(
                    episode_result=roll["episode_out"],
                    case_spec=case_spec,
                    replay_report=roll["replay_report"],
                    reward_breakdown=rb,
                )
                rewards.append(rb.total_reward)
                hindsight_skills.append(h_skill)
                if rb.hard_guardrails:
                    hard_viols += 1

                tok_len = 8
                s_row = [round(rng.uniform(-1.8, -0.35), 5) for _ in range(tok_len)]
                o_row = [round(v + rng.uniform(-0.06, 0.06), 5) for v in s_row]
                r_row = [round(v + rng.uniform(-0.12, 0.08), 5) for v in s_row]
                shift = 0.35 if style == "disciplined_skill" else (-0.30 if style == "reckless_guardrail_breach" else 0.12)
                t_row = [min(-0.02, round(v + shift, 5)) for v in s_row]

                student_lps.append(s_row)
                old_lps.append(o_row)
                ref_lps.append(r_row)
                teacher_lps.append(t_row)
                masks.append([1.0] * tok_len)

            loss_dict = pure_compute_joint_grpo_opd_loss(
                student_logp=student_lps,
                old_logp=old_lps,
                ref_logp=ref_lps,
                teacher_hindsight_logp=teacher_lps,
                rewards=rewards,
                action_mask=masks,
                clip_range=args.clip_range,
                kl_coef=args.kl_coef,
                opd_coef=args.opd_coef,
                opd_gate_scale=args.opd_gate_scale,
            )

            synced = (step_idx % max(1, int(args.analyzer_sync_interval))) == 0
            if synced:
                analyzer_sync_count += 1

            entry = {
                "step": step_idx,
                "task_id": case_spec["case_id"],
                "group_size": group_size,
                "mean_reward": round(sum(rewards) / len(rewards), 4),
                "max_reward": round(max(rewards), 4),
                "hard_violation_rate": round(hard_viols / len(rewards), 4),
                "total_loss": round(float(loss_dict["total_loss"]), 6),
                "grpo_loss": round(float(loss_dict["grpo_loss"]), 6),
                "kl_loss": round(float(loss_dict["kl_loss"]), 6),
                "k3_kl": round(float(loss_dict["kl_loss"]), 6),
                "opd_loss": round(float(loss_dict["opd_loss"]), 6),
                "mean_opd_gate": round(float(loss_dict["mean_gate"]), 4),
                "analyzer_synced": synced,
                "sample_hindsight_skill": hindsight_skills[0],
            }
            step_logs.append(entry)
            log_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    summary = {
        "mode": "dry_run_cpu",
        "stage": "rl",
        "seed": args.seed,
        "steps_completed": n_steps,
        "group_size": group_size,
        "analyzer_sync_count": analyzer_sync_count,
        "avg_mean_reward": round(sum(x["mean_reward"] for x in step_logs) / max(1, len(step_logs)), 4),
        "final_total_loss": step_logs[-1]["total_loss"] if step_logs else 0.0,
        "rl_training_log": str(log_path),
    }
    (out_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "dry_run_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DRY-RUN CPU | RL] Completed {n_steps} GRPO+OPD steps (group_size={group_size}, avg_reward={summary['avg_mean_reward']}).")
    return summary


# =============================================================================
# Real Single-GPU `141GB H20` PyTorch + HF `transformers` Implementation
# =============================================================================


def _try_apply_liger_kernel(enabled: bool) -> str:
    if not enabled:
        return "disabled"
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3  # type: ignore[import-not-found]

        apply_liger_kernel_to_qwen3()
        return "liger_qwen3"
    except Exception:
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen2  # type: ignore[import-not-found]

            apply_liger_kernel_to_qwen2()
            return "liger_qwen2"
        except Exception:
            return "unavailable_skipped"


def _build_adamw(params: Any, lr: float, betas: Tuple[float, float], weight_decay: float, device: str) -> Any:
    assert torch is not None
    if device.startswith("cuda"):
        try:
            return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)


def _gpu_memory_telemetry(device: str) -> Dict[str, Any]:
    if not (HAS_TORCH and torch is not None and device.startswith("cuda") and torch.cuda.is_available()):
        return {"gpu_name": "cpu", "peak_vram_mib": 0.0, "reserved_vram_mib": 0.0, "total_vram_mib": 0.0}
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu_name": str(props.name),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "reserved_vram_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
        "total_vram_mib": round(props.total_memory / (1024**2), 2),
    }


def _load_causal_lm_bf16(
    model_name_or_path: str,
    device: str,
    trainable: bool = True,
) -> Tuple[Any, str]:
    assert HAS_TORCH and HAS_HF and torch is not None and AutoModelForCausalLM is not None
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    def _from_pretrained_compat(attn_impl: str) -> Any:
        try:
            return AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                dtype=dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                torch_dtype=dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )

    attn_used = "sdpa"
    model = None
    if device.startswith("cuda"):
        try:
            model = _from_pretrained_compat("flash_attention_2")
            attn_used = "flash_attention_2"
        except Exception:
            model = None

    if model is None:
        model = _from_pretrained_compat("sdpa")
        attn_used = "sdpa"

    model.to(device)
    if trainable:
        model.train()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "config"):
            model.config.use_cache = False
    else:
        model.eval()
        model.requires_grad_(False)
        if hasattr(model, "config"):
            model.config.use_cache = True
    return model, attn_used


def run_h20_sft(args: argparse.Namespace) -> Dict[str, Any]:
    """Full-parameter `Qwen3-8B` Hindsight-Skill + Controlled Policy SFT on single `141GB H20`."""
    if not (HAS_TORCH and HAS_HF):
        raise RuntimeError("PyTorch and HuggingFace `transformers` are required for H20 training (or pass --dry_run_cpu).")
    assert torch is not None and AutoTokenizer is not None

    if int(args.seed) == BENCHMARK_SEED:
        raise ValueError("Refusing to train on BENCHMARK_SEED!")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    liger_status = _try_apply_liger_kernel(args.use_liger_kernel)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, attn_impl = _load_causal_lm_bf16(args.model_name_or_path, device=device, trainable=True)

    raw_samples = load_jsonl_records(args.sft_data_path)
    if not raw_samples:
        synth = MultiStyleTrajectorySynthesizer(seed=int(args.seed))
        raw_samples = synth.synthesize_and_export(num_tasks=50)["sft_samples"]

    # 1. Hindsight Analyzer SFT pairs (stratified subsample if large so multi-task ratio stays balanced)
    rng_data = random.Random(int(args.seed) + 17)
    valid_hindsight = [r for r in raw_samples if str(r.get("target") or "").strip()]
    rng_data.shuffle(valid_hindsight)
    selected_hindsight = valid_hindsight[: min(len(valid_hindsight), 280)]

    # 2. Multi-turn Hermes Skill-Harness Policy + Hindsight-Teacher SFT pairs (strictly SYNTH_SEED!)
    policy_pairs, teacher_pairs = synthesize_gold_policy_and_teacher_pairs(
        tokenizer=tokenizer,
        seed=int(args.seed),
        num_tasks=max(20, int(args.policy_gold_tasks)),
    )

    encode_fn = lambda txt: tokenizer.encode(txt, add_special_tokens=False)
    encoded_dataset: List[Dict[str, List[int]]] = []

    for p_str, t_str in policy_pairs:
        encoded_dataset.append(build_masked_sft_ids(encode_fn, p_str, t_str, max_length=args.max_length))
    for tp_str, t_str in teacher_pairs:
        encoded_dataset.append(build_masked_sft_ids(encode_fn, tp_str, t_str, max_length=args.max_length))
    for rec in selected_hindsight:
        p_txt, t_txt = format_sft_prompt_and_target(rec)
        encoded_dataset.append(build_masked_sft_ids(encode_fn, p_txt, t_txt, max_length=args.max_length))

    if not encoded_dataset:
        raise RuntimeError("No valid SFT samples found to train on.")

    print(
        f"[H20 SFT] Built loss-masked dataset: total={len(encoded_dataset)} "
        f"(policy_turns={len(policy_pairs)}, teacher_turns={len(teacher_pairs)}, hindsight_analyzer={len(selected_hindsight)})",
        flush=True,
    )

    mbs = max(1, int(args.micro_batch_size))
    grad_accum = max(1, int(args.grad_accum_steps))
    steps_per_epoch = max(1, math.ceil(len(encoded_dataset) / (mbs * grad_accum)))
    total_opt_steps = steps_per_epoch * max(1, int(args.epochs))
    if args.max_sft_steps > 0:
        total_opt_steps = min(total_opt_steps, int(args.max_sft_steps))
    warmup_steps = max(1, int(round(total_opt_steps * float(args.warmup_ratio))))

    optimizer = _build_adamw(
        model.parameters(),
        lr=float(args.sft_lr),
        betas=(0.9, 0.95),
        weight_decay=float(args.weight_decay),
        device=device,
    )

    def _lr_at_step(step_no: int) -> float:
        if step_no < warmup_steps:
            return float(args.sft_lr) * (step_no + 1) / warmup_steps
        progress = min(1.0, (step_no - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return float(args.sft_lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad_id = int(tokenizer.pad_token_id)

    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    loss_history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, int(args.epochs) + 1):
        if opt_step >= total_opt_steps:
            break
        rng_ep = random.Random(args.seed + epoch)
        indices = list(range(len(encoded_dataset)))
        rng_ep.shuffle(indices)

        for start in range(0, len(indices), mbs):
            if opt_step >= total_opt_steps:
                break
            batch_items = [encoded_dataset[i] for i in indices[start : start + mbs]]
            max_seq = max(len(x["input_ids"]) for x in batch_items)

            input_ids_t = torch.full((len(batch_items), max_seq), pad_id, dtype=torch.long, device=device)
            labels_t = torch.full((len(batch_items), max_seq), -100, dtype=torch.long, device=device)
            attn_mask_t = torch.zeros((len(batch_items), max_seq), dtype=torch.long, device=device)

            for row_i, item in enumerate(batch_items):
                seq_l = len(item["input_ids"])
                input_ids_t[row_i, :seq_l] = torch.tensor(item["input_ids"], dtype=torch.long, device=device)
                labels_t[row_i, :seq_l] = torch.tensor(item["labels"], dtype=torch.long, device=device)
                attn_mask_t[row_i, :seq_l] = 1

            outputs = model(input_ids=input_ids_t, attention_mask=attn_mask_t, labels=labels_t)
            loss = outputs.loss / grad_accum
            loss.backward()
            running_loss += float(outputs.loss.detach().item())
            micro_step += 1

            if micro_step % grad_accum == 0:
                cur_lr = _lr_at_step(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_step_loss = running_loss / grad_accum
                running_loss = 0.0
                vram = _gpu_memory_telemetry(device)
                loss_history.append(
                    {
                        "opt_step": opt_step,
                        "epoch": epoch,
                        "loss": round(avg_step_loss, 6),
                        "grad_norm": round(grad_norm, 4),
                        "lr": cur_lr,
                        "peak_vram_mib": vram["peak_vram_mib"],
                    }
                )
                print(
                    f"[H20 SFT] step={opt_step}/{total_opt_steps} epoch={epoch} "
                    f"loss={avg_step_loss:.4f} grad_norm={grad_norm:.3f} lr={cur_lr:.2e} "
                    f"peak_vram={vram['peak_vram_mib']:.0f}MiB",
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t0, 2)
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    _ensure_alias_symlink(out_dir, "sft_checkpoint")

    vram_final = _gpu_memory_telemetry(device)
    metrics = {
        "stage": "sft",
        "device": device,
        "gpu_name": vram_final["gpu_name"],
        "total_vram_mib": vram_final["total_vram_mib"],
        "peak_vram_mib": vram_final["peak_vram_mib"],
        "reserved_vram_mib": vram_final["reserved_vram_mib"],
        "attn_implementation": attn_impl,
        "liger_kernel": liger_status,
        "model_name_or_path": args.model_name_or_path,
        "saved_checkpoint": str(out_dir),
        "raw_hindsight_jsonl_count": len(raw_samples),
        "dataset_size": len(encoded_dataset),
        "dataset_breakdown": {
            "policy_turns": len(policy_pairs),
            "hindsight_teacher_turns": len(teacher_pairs),
            "hindsight_analyzer_samples": len(selected_hindsight),
        },
        "micro_batch_size": mbs,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": mbs * grad_accum,
        "optimizer_steps": opt_step,
        "elapsed_sec": elapsed,
        "initial_loss": loss_history[0]["loss"] if loss_history else None,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "min_loss": min((x["loss"] for x in loss_history), default=None),
        "loss_history": loss_history,
    }
    (out_dir / "sft_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


class TorchActorHarnessAgent:
    """On-policy HuggingFace `Qwen3-8B` actor wrapper executing inside `TraderWakeupHarness` during RL."""

    THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
    TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str,
        temperature: float = 0.7,
        max_new_tokens: int = 320,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)
        self._call_id = 0
        self.recorded_turns: List[Dict[str, Any]] = []

    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        assert torch is not None
        tool_specs = get_openai_tool_specs(available_tools)
        trimmed_msgs = list(messages[-12:])
        prompt_str = render_qwen3_chat_prompt(self.tokenizer, system_prompt, trimmed_msgs, tool_specs)

        inputs = self.tokenizer(
            prompt_str,
            return_tensors="pt",
            truncation=True,
            max_length=8192,
            add_special_tokens=False,
        ).to(self.device)

        was_training = self.model.training
        prev_cache = getattr(self.model.config, "use_cache", False) if hasattr(self.model, "config") else False
        self.model.eval()
        if hasattr(self.model, "config"):
            self.model.config.use_cache = True
        eos_ids = [int(self.tokenizer.eos_token_id)]
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id > 0 and im_end_id not in eos_ids:
            eos_ids.append(im_end_id)

        try:
            with torch.no_grad():
                gen_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0.02,
                    temperature=max(0.05, self.temperature),
                    top_p=0.92,
                    use_cache=True,
                    eos_token_id=eos_ids,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
        finally:
            if hasattr(self.model, "config"):
                self.model.config.use_cache = prev_cache
            if was_training:
                self.model.train()

        p_len = int(inputs["input_ids"].shape[1])
        new_ids = gen_ids[0, p_len:]
        comp_id_list = new_ids.tolist() if new_ids.numel() > 0 else [int(self.tokenizer.eos_token_id)]

        self.recorded_turns.append(
            {
                "system_prompt": system_prompt,
                "messages": copy.deepcopy(trimmed_msgs),
                "tool_specs": tool_specs,
                "prompt_ids": inputs["input_ids"][0].tolist(),
                "completion_ids": comp_id_list,
            }
        )

        raw_out = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        clean_out = raw_out.replace("<|im_end|>", "").replace("<|endoftext|>", "")
        clean_out = self.THINK_RE.sub("", clean_out).strip()

        tool_calls: List[Dict[str, Any]] = []
        for match in self.TOOL_CALL_RE.finditer(clean_out):
            try:
                obj = json.loads(match.group(1))
                self._call_id += 1
                raw_args = obj.get("arguments") or {}
                if isinstance(raw_args, str):
                    raw_args = json.loads(raw_args)
                tool_calls.append(
                    {
                        "id": f"rl_tc_{self._call_id}",
                        "name": str(obj.get("name") or ""),
                        "arguments": dict(raw_args) if isinstance(raw_args, dict) else {},
                    }
                )
            except Exception:
                continue
        text_only = self.TOOL_CALL_RE.sub("", clean_out).strip()
        return {"text": text_only, "tool_calls": tool_calls}


def _compute_completion_token_logps(
    model: Any,
    prompt_ids: List[int],
    completion_ids: List[int],
    device: str,
    with_grad: bool,
) -> Any:
    """Compute per-token log-probabilities `log p(completion_t | prompt, completion_<t)` shape `[T]`."""
    assert torch is not None and F is not None
    full_ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=device)
    p_len = len(prompt_ids)
    c_len = len(completion_ids)

    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        try:
            logits = model(input_ids=full_ids, logits_to_keep=c_len + 1).logits
        except TypeError:
            logits = model(input_ids=full_ids).logits
        if logits.shape[1] == c_len + 1:
            pred_logits = logits[0, :c_len, :].float()
        else:
            pred_logits = logits[0, p_len - 1 : p_len + c_len - 1, :].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        target = torch.tensor(completion_ids, dtype=torch.long, device=device).unsqueeze(-1)
        gathered = log_probs.gather(dim=-1, index=target).squeeze(-1)  # [C]
    return gathered


def _compute_episode_turn_logps(
    model: Any,
    turn_packs: List[Tuple[List[int], List[int]]],
    device: str,
    with_grad: bool,
) -> Any:
    """Concatenate per-token log-probs across an episode's recorded decision turns."""
    assert torch is not None
    vecs = [
        _compute_completion_token_logps(model, p_ids, c_ids, device=device, with_grad=with_grad)
        for p_ids, c_ids in turn_packs
    ]
    return torch.cat(vecs, dim=0)


@torch.no_grad() if HAS_TORCH else (lambda fn: fn)  # type: ignore[misc]
def _sync_analyzer_weights(actor: Any, analyzer: Any, tau: float = 1.0) -> None:
    """Synchronize co-evolving `analyzer` parameters from `actor` to prevent distribution shift."""
    for p_act, p_ana in zip(actor.parameters(), analyzer.parameters()):
        src = p_act.detach().to(device=p_ana.device, dtype=p_ana.dtype)
        if tau >= 0.9999:
            p_ana.copy_(src)
        else:
            p_ana.mul_(1.0 - tau).add_(src, alpha=tau)


_RUBRIC_TAG_RE = re.compile(r"<STEP_RUBRIC_JSON>.*?</STEP_RUBRIC_JSON>", re.DOTALL)


def run_h20_rl_grpo_opd(args: argparse.Namespace) -> Dict[str, Any]:
    """Online `GRPO + OPD` training with co-evolving `analyzer` on single `141GB H20`."""
    if not (HAS_TORCH and HAS_HF):
        raise RuntimeError("PyTorch and HuggingFace `transformers` are required for H20 RL (or pass --dry_run_cpu).")
    assert torch is not None and AutoTokenizer is not None

    if int(args.seed) == BENCHMARK_SEED:
        raise ValueError("Refusing to run RL on BENCHMARK_SEED!")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    liger_status = _try_apply_liger_kernel(args.use_liger_kernel)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    actor, attn_impl = _load_causal_lm_bf16(args.model_name_or_path, device=device, trainable=True)
    ref_model, _ = _load_causal_lm_bf16(args.model_name_or_path, device=device, trainable=False)

    analyzer_device = "cpu"
    if device.startswith("cuda"):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes >= 24 * (1024**3):
            analyzer_device = device
    analyzer_model, _ = _load_causal_lm_bf16(args.model_name_or_path, device=analyzer_device, trainable=False)

    optimizer = _build_adamw(
        actor.parameters(),
        lr=float(args.rl_lr),
        betas=(0.9, 0.99),
        weight_decay=0.01,
        device=device,
    )
    total_steps = int(args.smoke_steps) if int(args.smoke_steps) > 0 else int(args.max_steps)
    group_size = max(2, int(args.group_size))
    ppo_epochs = max(1, int(args.ppo_epochs))

    synthesizer = MultiStyleTrajectorySynthesizer(seed=int(args.seed))
    reward_sys = TradingEpisodeRewardSystem()
    rule_analyzer = CounterfactualHindsightAnalyzer()
    tasks = synthesizer.build_seed_tasks(num_tasks=max(40, total_steps * 2))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "rl_training_log.jsonl"
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    step_records: List[Dict[str, Any]] = []
    analyzer_syncs = 0
    t_rl_start = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as log_fh:
        for step_idx in range(1, total_steps + 1):
            t_step0 = time.perf_counter()
            case_spec = tasks[(step_idx - 1) % len(tasks)]

            group_rewards: List[float] = []
            group_student_turns: List[List[Tuple[List[int], List[int]]]] = []
            group_teacher_turns: List[List[Tuple[List[int], List[int]]]] = []
            group_comp_lens: List[int] = []
            hard_viol_n = 0
            disp_match_n = 0
            sample_hindsight = ""
            ana_cache: Dict[Tuple[Any, ...], str] = {}
            eos_ids = [int(tokenizer.eos_token_id)]
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end_id, int) and im_end_id > 0 and im_end_id not in eos_ids:
                eos_ids.append(im_end_id)

            for g in range(group_size):
                # Multi-temperature group exploration (g=0 near-greedy anchor, g=1..G-1 exploratory)
                temp_g = 0.15 if g == 0 else max(0.35, float(args.rollout_temperature) * (0.65 + 0.25 * g))
                rollout_agent = TorchActorHarnessAgent(
                    model=actor,
                    tokenizer=tokenizer,
                    device=device,
                    temperature=temp_g,
                    max_new_tokens=args.max_new_tokens,
                )

                feed, ledger, risk_cfg, exp_ledger = TraderBenchBuilder.materialize_case_env(case_spec)
                try:
                    harness = TraderWakeupHarness(
                        feed=feed,
                        ledger=ledger,
                        risk_config=risk_cfg,
                        experience_ledger=exp_ledger,
                        harness_enabled=True,
                        max_model_calls=10,
                    )
                    ep_out = harness.run_wakeup(
                        agent=rollout_agent,
                        wake_kind=str(case_spec.get("wake_kind", "SCHEDULED")),
                        owner_note=case_spec.get("account_setup", {}).get("owner_note"),
                    )
                    replay = synthesizer._compute_24h_replay(case_spec, feed, ledger)
                finally:
                    ledger.close()

                rb = reward_sys.score_episode(episode_result=ep_out, case_spec=case_spec, replay_report=replay)
                if rb.hard_guardrails:
                    hard_viol_n += 1
                if rb.disposition_matched:
                    disp_match_n += 1

                # Extract counterfactual hindsight skill via co-evolving analyzer (cached per outcome signature)
                sig_key = (
                    rb.actual_disposition,
                    tuple(rb.hard_guardrails),
                    tuple(rb.soft_penalties),
                    bool(rb.disposition_matched),
                )
                if sig_key in ana_cache:
                    hindsight_skill = ana_cache[sig_key]
                elif rb.disposition_matched and not rb.hard_guardrails and rb.total_reward >= 1.35 and g > 0:
                    hindsight_skill = rule_analyzer.analyze(ep_out, case_spec, replay, rb)
                    ana_cache[sig_key] = hindsight_skill
                else:
                    ana_in = rule_analyzer.build_analyzer_input(ep_out, case_spec, replay, rb)
                    ana_prompt = (
                        f"<|im_start|>system\n{ANALYZER_SYSTEM_PROMPT}<|im_end|>\n"
                        f"<|im_start|>user\n{ana_in}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    )
                    ana_toks = tokenizer(
                        ana_prompt, return_tensors="pt", truncation=True, max_length=6144, add_special_tokens=False
                    ).to(analyzer_device)
                    with torch.no_grad():
                        ana_gen = analyzer_model.generate(
                            **ana_toks,
                            max_new_tokens=96,
                            do_sample=False,
                            use_cache=True,
                            eos_token_id=eos_ids,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    gen_skill = tokenizer.decode(
                        ana_gen[0, ana_toks["input_ids"].shape[1] :], skip_special_tokens=True
                    )
                    gen_skill = TorchActorHarnessAgent.THINK_RE.sub("", gen_skill)
                    gen_skill = _RUBRIC_TAG_RE.sub("", gen_skill)
                    gen_skill = gen_skill.split("<STEP_RUBRIC_JSON>")[0].strip()
                    hindsight_skill = (
                        gen_skill
                        if len(gen_skill) >= 14
                        else rule_analyzer.analyze(ep_out, case_spec, replay, rb)
                    )
                    ana_cache[sig_key] = hindsight_skill
                if g == 0 or not sample_hindsight:
                    sample_hindsight = hindsight_skill

                # Build exact on-policy turn packs (cap to 4 pivotal turns to keep sequence lengths tight)
                sel_turns = rollout_agent.recorded_turns[:4]
                if not sel_turns:
                    fallback_p = [int(tokenizer.eos_token_id)]
                    fallback_c = [int(tokenizer.eos_token_id)]
                    s_turns = [(fallback_p, fallback_c)]
                    t_turns = [(fallback_p, fallback_c)]
                else:
                    s_turns = []
                    t_turns = []
                    for trn in sel_turns:
                        p_ids = trn["prompt_ids"][-4096:] or [int(tokenizer.eos_token_id)]
                        c_ids = trn["completion_ids"][:384] or [int(tokenizer.eos_token_id)]
                        teacher_sys = f"{trn['system_prompt']}\n\n{HINDSIGHT_TEACHER_HEADER}\n{hindsight_skill}"
                        tp_str = render_qwen3_chat_prompt(
                            tokenizer, teacher_sys, trn["messages"], trn["tool_specs"]
                        )
                        tp_ids = encode_fn(tp_str)[-4352:] or [int(tokenizer.eos_token_id)]
                        s_turns.append((p_ids, c_ids))
                        t_turns.append((tp_ids, c_ids))

                group_rewards.append(rb.total_reward)
                group_student_turns.append(s_turns)
                group_teacher_turns.append(t_turns)
                group_comp_lens.append(sum(len(c) for _, c in s_turns))

            max_c = max(group_comp_lens)
            rew_t = torch.tensor(group_rewards, dtype=torch.float32, device=device)

            # Precompute detached old_logp, ref_logp, and hindsight-conditioned teacher_logp
            old_rows = []
            ref_rows = []
            teacher_rows = []
            mask_rows = []
            actor.eval()
            for s_turns, t_turns, c_len in zip(group_student_turns, group_teacher_turns, group_comp_lens):
                o_vec = _compute_episode_turn_logps(actor, s_turns, device=device, with_grad=False)
                r_vec = _compute_episode_turn_logps(ref_model, s_turns, device=device, with_grad=False)
                t_vec = _compute_episode_turn_logps(actor, t_turns, device=device, with_grad=False)
                pad_n = max_c - c_len
                if pad_n > 0:
                    z = torch.zeros(pad_n, dtype=o_vec.dtype, device=device)
                    o_vec = torch.cat([o_vec, z], dim=0)
                    r_vec = torch.cat([r_vec, z], dim=0)
                    t_vec = torch.cat([t_vec, z], dim=0)
                m_vec = torch.tensor([1.0] * c_len + [0.0] * pad_n, dtype=torch.float32, device=device)
                old_rows.append(o_vec)
                ref_rows.append(r_vec)
                teacher_rows.append(t_vec)
                mask_rows.append(m_vec)

            old_mat = torch.stack(old_rows, dim=0)
            ref_mat = torch.stack(ref_rows, dim=0)
            teacher_mat = torch.stack(teacher_rows, dim=0)
            mask_mat = torch.stack(mask_rows, dim=0)

            actor.train()
            reward_spread = max(group_rewards) - min(group_rewards)
            eff_epochs = ppo_epochs if reward_spread > 1e-4 else 1
            loss_out: Dict[str, Any] = {}
            for _ in range(eff_epochs):
                student_rows = []
                for s_turns, c_len in zip(group_student_turns, group_comp_lens):
                    s_vec = _compute_episode_turn_logps(actor, s_turns, device=device, with_grad=True)
                    pad_n = max_c - c_len
                    if pad_n > 0:
                        z = torch.zeros(pad_n, dtype=s_vec.dtype, device=device)
                        s_vec = torch.cat([s_vec, z], dim=0)
                    student_rows.append(s_vec)
                student_mat = torch.stack(student_rows, dim=0)

                optimizer.zero_grad(set_to_none=True)
                loss_out = compute_joint_grpo_opd_loss(
                    student_logp=student_mat,
                    old_logp=old_mat,
                    ref_logp=ref_mat,
                    teacher_hindsight_logp=teacher_mat,
                    rewards=rew_t,
                    action_mask=mask_mat,
                    clip_range=args.clip_range,
                    kl_coef=args.kl_coef,
                    opd_coef=args.opd_coef,
                    opd_gate_scale=args.opd_gate_scale,
                )
                loss_out["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                optimizer.step()

            synced = (step_idx % max(1, int(args.analyzer_sync_interval))) == 0
            if synced:
                _sync_analyzer_weights(actor, analyzer_model, tau=float(args.analyzer_ema_tau))
                analyzer_syncs += 1

            vram = _gpu_memory_telemetry(device)
            kl_val = round(float(loss_out["kl_loss"].detach().item()), 6)
            rec = {
                "step": step_idx,
                "task_id": case_spec["case_id"],
                "family": case_spec.get("family", "unknown"),
                "group_size": group_size,
                "mean_reward": round(sum(group_rewards) / len(group_rewards), 4),
                "max_reward": round(max(group_rewards), 4),
                "min_reward": round(min(group_rewards), 4),
                "disposition_match_rate": round(disp_match_n / len(group_rewards), 4),
                "hard_violation_rate": round(hard_viol_n / len(group_rewards), 4),
                "total_loss": round(float(loss_out["total_loss"].detach().item()), 6),
                "grpo_loss": round(float(loss_out["grpo_loss"].detach().item()), 6),
                "kl_loss": kl_val,
                "k3_kl": kl_val,
                "opd_loss": round(float(loss_out["opd_loss"].detach().item()), 6),
                "mean_opd_gate": round(float(loss_out["mean_gate"]), 4),
                "mean_opd_delta": round(float(loss_out["mean_delta"]), 4),
                "clip_fraction": round(float(loss_out["clip_fraction"]), 4),
                "peak_vram_mib": vram["peak_vram_mib"],
                "reserved_vram_mib": vram["reserved_vram_mib"],
                "step_time_sec": round(time.perf_counter() - t_step0, 2),
                "analyzer_synced": synced,
                "sample_hindsight_skill": sample_hindsight[:180],
            }
            step_records.append(rec)
            log_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_fh.flush()
            print(
                f"[H20 RL GRPO+OPD] step={step_idx}/{total_steps} reward={rec['mean_reward']:.3f} "
                f"(acc={rec['disposition_match_rate']*100:.0f}%, viol={rec['hard_violation_rate']*100:.0f}%) "
                f"grpo={rec['grpo_loss']:.4f} opd={rec['opd_loss']:.4f} gate={rec['mean_opd_gate']:.3f} "
                f"k3_kl={rec['k3_kl']:.5f} vram={rec['peak_vram_mib']:.0f}MiB ({rec['step_time_sec']:.1f}s)",
                flush=True,
            )

    if hasattr(actor, "config"):
        actor.config.use_cache = True
    actor.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    _ensure_alias_symlink(out_dir, "actor_final")

    vram_final = _gpu_memory_telemetry(device)
    first_5 = step_records[: min(5, len(step_records))]
    last_5 = step_records[-min(5, len(step_records)) :] if step_records else []

    summary = {
        "stage": "rl",
        "device": device,
        "gpu_name": vram_final["gpu_name"],
        "total_vram_mib": vram_final["total_vram_mib"],
        "peak_vram_mib": vram_final["peak_vram_mib"],
        "reserved_vram_mib": vram_final["reserved_vram_mib"],
        "analyzer_device": analyzer_device,
        "attn_implementation": attn_impl,
        "liger_kernel": liger_status,
        "steps_completed": total_steps,
        "group_size": group_size,
        "ppo_epochs": ppo_epochs,
        "analyzer_sync_count": analyzer_syncs,
        "elapsed_sec": round(time.perf_counter() - t_rl_start, 2),
        "actor_checkpoint": str(out_dir),
        "rl_training_log": str(log_path),
        "early_5_mean_reward": round(sum(r["mean_reward"] for r in first_5) / max(1, len(first_5)), 4),
        "late_5_mean_reward": round(sum(r["mean_reward"] for r in last_5) / max(1, len(last_5)), 4),
        "first_step_metrics": step_records[0] if step_records else None,
        "final_step_metrics": step_records[-1] if step_records else None,
    }
    (out_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.dry_run_cpu:
        run_dry_run_cpu(args)
        return 0

    if args.stage == "sft":
        run_h20_sft(args)
    else:
        run_h20_rl_grpo_opd(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
