# dontovertrade

**[English](README.md) | [简体中文](README_zh-CN.md)**

> **Guardrailed, Anti-Churn Autonomous Perpetual Futures AI Workbench & `Qwen3-8B` `Hindsight SFT + GRPO + OPD` Suite**

`dontovertrade` (core package `alpha_solo`) is a zero-login, single-user autonomous perpetual futures trading system built around one hard lesson from live markets: **unguarded LLM traders don't usually blow up in one shot — they bleed to death by intra-bar overtrading, narrow noise stop-outs, and round-trip Taker fees.**

It pairs a **warm Claude/Notion-style live Binance workbench** with **deterministic Skill-Harness & Anti-Churn runtime guardrails**, **24-hour counterfactual replay (`CaseFileReplay`)**, **code-verifiable 3-layer rewards**, and a **single-`141GB NVIDIA H20` `Qwen3-8B` Hindsight-Skill `SFT + GRPO + OPD` training & `vLLM FP8` serving pipeline**.

- **Zero-Dependency Local Runtime**: The login-free Web Cockpit, `SimTradingLedger`, `TraderWakeupHarness`, Anti-Churn `TradeGuard` (`≥1.0×ATR` stop width, `ADX<18` Taker-chase block, `3m` hold anti-jitter lock, `5m` re-entry cooldown), `5m` bar-close & `Watch`-driven persistent Auto-Pilot, and `TraderBench-500` suite run on **100% Python standard library** with zero `pip` dependencies.
- **Real Single-`141GB H20` Training & Serving**: `alpha_solo/training/` and `configs/` provide full-parameter `bf16` Hindsight-Skill SFT, online `GRPO + Token-Gated OPD` with a co-evolving `analyzer`, `veRL` configs, `vLLM --quantization fp8 --enable-prefix-caching` serving, and a `200`-concurrency streaming load tester.

---

## Architecture Overview

| Layer | Module | Key Capabilities |
| :--- | :--- | :--- |
| **Market & Simulation** | `alpha_solo/market/`, `alpha_solo/sim/` | Live Binance Vision public klines/tickers with offline synthetic fallback; SQLite `SimTradingLedger` (positions, SL/TP, `Watch + Preset`); 24h counterfactual `CaseFileReplay` (`1.0x/1.5x/2.0x/3.0x` stop widths, `mfe_r`, `mae_r`, `was_washed_out`). |
| **Skill-Harness Runtime** | `alpha_solo/harness/` | **20 Trading Skills** across **5 Tactical Families** + dynamic tool-schema pruning (~38% prompt token savings) + **4 Hard Runtime Guardrails** (`EvidenceBeforeOpenGate`, `TwoStageWakeLock`, `QuoteDriftGate`, `CallLimiter + DecisionFactVerifier`) + `ExperienceLedger` (`#exp_id` rule promotion & citation). |
| **Governance & `TraderBench-500`** | `alpha_solo/governance/` | **3-Layer Verifiable Reward** (`1.00*outcome + 0.25*process + 0.15*grounding + 0.10*efficiency + 0.10*closing - 0.5*hard - 0.2*soft`), **Sequential 4-Way Filter** (`DISCARD`, `KEEP`, `REWRITE`, `HUMAN_REVIEW`), and 500 isolated evaluation cases (`BENCHMARK_SEED = 20261125`). |
| **7-Step Data Flywheel** | `alpha_solo/data_pipeline/` | `SevenStepLogCleaner` (PII/key masking, session continuation merge, 24h replay alignment, step protocol check, explicit/implicit conflict detection, 4-way tiering, deduplication & family balancing), `CounterfactualHindsightAnalyzer`, and `MultiStyleTrajectorySynthesizer` (`SYNTH_SEED = 20260401`). |
| **`SFT + GRPO + OPD` & Serving** | `alpha_solo/training/`, `configs/` | Schulman K3 KL + Clipped GRPO + Sigmoid Token-Gated OPD (`gate_scale=5.0`, `opd_coef=0.01`), single-`141GB H20` trainer (`run_single_h20_train.py`), `veRL` YAML configs, and `200`-concurrency `vLLM` load tester (`benchmark_h20_serving.py`). |

---

## Real Hardware Benchmarks on `1 × NVIDIA H20-3e (141GB HBM3e)`

All end-to-end post-training, `Qwen3-8B` 4-stage progression evaluations, and `200`-concurrency `vLLM` load-test artifacts are archived in [`data/h20_experiments/`](data/h20_experiments/).

### 1. Single-GPU Full-Parameter Training Telemetry (`143,072 MiB` Total HBM3e, Zero CPU Offload)

| Stage | Configuration | Peak Allocated VRAM | Reserved VRAM | Wall-Clock Time | Key Convergence Metric |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 1: Multi-Task Hindsight SFT** | `Qwen3-8B` full-param `bf16` (`1,584` loss-masked Policy + Teacher + Analyzer turns, `bs=8`, `80` opt steps) | **`91,417.8 MiB`** (`89.3 GiB`) | `107,772.0 MiB` | `27.5 min` (`1,651s`) | CE Loss `1.8699` $\to$ **`0.0485`** (min `0.0023`) |
| **Stage 2: Online `GRPO + OPD`** | 3 × `Qwen3-8B` co-resident on `cuda:0` (`actor` + `ref` + co-evolving `analyzer` synced every `6` steps, `G=4`, `logits_to_keep`) | **`112,472.9 MiB`** (`109.8 GiB`) | `117,318.0 MiB` | `53.9 min` (`3,236s`) | Mean Reward `0.8521` $\to$ **`0.8830`**, `mean_opd_gate ≈ 0.50` |

### 2. Real `Qwen3-8B` 4-Stage Progression on Isolated `TraderBench-500` (`seed=20261125`, Stratified 100 Cases)

| Evaluation Stage | Disposition Acc | Required Actions | Hallucination Rate | Hard Violation Rate | Protocol Valid | Avg Reward | Avg Prompt Tokens (Calls) | `KEEP` Gold % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Base `Qwen3-8B`** (Raw 20-Tool, Harness OFF) | `3.0%` | `67.0%` | `83.0%` | `91.0%` | `14.0%` | `-0.1893` | `21,940` (`4.16`) | `0.0%` |
| **2. Base `Qwen3-8B` + `Skill-Harness`** | `5.0%` | `63.7%` | `63.0%` | `78.0%` | `30.0%` | `-0.1848` | `28,646` (`9.61`) | `0.0%` |
| **3. SFT `Qwen3-8B` + `Skill-Harness`** | `53.0%` | `88.3%` | `4.0%` | `12.0%` | `93.0%` | `+0.8807` | `19,840` (`6.38`) | `39.0%` |
| **4. `GRPO+OPD` `Qwen3-8B` + `Skill-Harness`** | **`57.0%`** | **`89.0%`** | **`3.0%`** | **`10.0%`** | **`96.0%`** | **`+0.9807`** | **`17,504` (`5.83`)** | **`50.0%`** |

> **Per-Family Highlights (`AlphaTrader-Qwen3-8B-OPD`)**: Extreme Funding Trap Identification **`0.0%` $\to$ `100.0%`** (`0%` hallucination, `0%` violation, `100% KEEP`), Position Invalidation Audit **`5.0%` $\to$ `85.0%`**, High-Drawdown Guardrail Defense **`0.0%` $\to$ `85.0%`**. *(Deterministic `Skill-Harness` policy upper-bound on full 500 cases: `75.4%` $\to$ **`95.0%`** accuracy, `18.2%` $\to$ **`1.0%`** hard violations, **`28.9%`** prompt token savings.)*

### 3. `vLLM` `200`-Concurrency Streaming Load Test (`BF16` Baseline vs Hopper `FP8 + APC`)

| Serving Configuration (`1 × H20-3e 141GB`) | KV Cache Capacity | Success / Error Rate | Prefix Cache Hit | Protocol Valid | Effective Throughput | P50 Latency | TTFT P50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BF16` + No Prefix Caching** (`200` conc) | `~779K` tokens | `100.0%` / `0.0%` | `0.0%` | `90.0%` | `0.792 req/s` | `224.58s` | `210.62s` |
| **Hopper `FP8` Weights & KV + `APC`** (`200` conc) | **`1,562,080` tokens (`2.01×`)** | **`100.0%` / `0.0%`** | **`95.96%`** | **`100.0%`** | **`1.903 req/s` (`2.40×`)** | **`99.86s` (`-55.5%`)** | **`89.96s` (`-57.3%`)** |

---

## 1. Launch the Login-Free Web Cockpit (Local Mac / Linux)

No `pip install` or API key is required. Out of the box, the cockpit runs with `BuiltinSkillTraderAgent` and live Binance public market data (or `--offline` synthetic replay):

```bash
# Live Binance Vision market feed + SQLite persistence
python3 run.py --host 127.0.0.1 --port 8080

# Pure offline deterministic sandbox mode
python3 run.py --offline --port 8080
```

Open `http://127.0.0.1:8080` in your browser to inspect live candlesticks, trigger autonomous Skill-Harness wakeups, queue atomic `owner_note` directives, step sandbox candles, run 24h counterfactual debriefs, and audit `#exp_id` rules.

---

## 2. Run `TraderBench-500` Ablation Evaluation

Generate `data/trader_bench_500.jsonl` (`seed=20261125`, 5 families × 100 cases) and compare the raw 20-tool ReAct baseline (`harness_enabled=False`) against the controlled Skill-Harness policy (`harness_enabled=True`):

```bash
python3 alpha_solo/scripts/run_benchmark_eval.py
```

Writes the full per-family breakdown, 4-way filter distribution, and token-savings report to `data/trader_bench_report.json`.

---

## 3. Build & Clean Training Datasets (`SFT` + `RL`)

Synthesize trajectories across 2 expansion layers (market/risk regimes × wake/`owner_note` directives) and 4 policy styles (`disciplined_skill`, `shortcut_missing_probe`, `over_conservative_hold`, `reckless_guardrail_breach`) using `SYNTH_SEED = 20260401` (strictly disjoint from `TraderBench-500`), then run `SevenStepLogCleaner`:

```bash
# Fast sample dataset on local laptop (100 tasks x 4 styles = 400 trajectories in ~1s)
python3 alpha_solo/scripts/build_training_datasets.py --num-tasks 100

# Full 30,000-trajectory dataset on the H20 server
python3 alpha_solo/scripts/build_training_datasets.py --num-tasks 7500
```

Outputs:
- `data/sft_hindsight_samples.jsonl`: Full trajectory + 24h counterfactuals $\to$ Chinese `hindsight_skill` supervision.
- `data/rl_rollout_episodes.jsonl`: Cumulative step-level `policy_samples`, 3-layer verifiable rewards, guardrail tags, and `filter_label`.
- `data/dataset_build_report.json`: 7-step cleaning telemetry & 4-way filter distribution.

---

## 4. Train `Qwen3-8B` (`SFT -> GRPO + OPD`) on `1 × NVIDIA H20 (141GB)`

### 4.1 Install GPU Dependencies on the H20 Server

```bash
pip install -r requirements-h20.txt
bash scripts/h20_quickstart.sh check
```

### 4.2 Fast 3-Minute Real H20 Smoke Test (or CPU Dry-Run Locally)

```bash
# On local CPU (zero torch dependency): verifies -100 prompt loss masking & GRPO+OPD math
python3 alpha_solo/training/run_single_h20_train.py --stage sft --dry_run_cpu
python3 alpha_solo/training/run_single_h20_train.py --stage rl --smoke_steps 4 --dry_run_cpu

# On real 141GB H20: end-to-end bf16 FlashAttention-2 + Liger smoke verification
bash scripts/h20_quickstart.sh smoke
```

### 4.3 Full Two-Stage Training (`Hindsight-Skill SFT` $\to$ `Online GRPO + OPD`)

A single `141GB HBM3e H20` holds full-parameter `Qwen3-8B` `bf16` weights (`16.4 GB`), gradients (`16.4 GB`), and `fp32` AdamW states (`65.6 GB`) natively without CPU offload bottlenecks:

```bash
# 1-click full pipeline (dataset -> SFT -> RL)
bash scripts/h20_quickstart.sh data
bash scripts/h20_quickstart.sh train
```

Or run via `veRL` using the provided single-H20 configs:
- Stage 1 SFT config: `configs/sft_qwen3_8b_h20_141g.yaml`
- Stage 2 RL (`GRPO + OPD` + FP8 `vLLM` sleep mode) config: `configs/rl_qwen3_8b_grpo_opd_h20_141g.yaml`

---

## 5. Serve with `vLLM FP8`, Load-Test at `200` Concurrency & Connect to Web Cockpit

### 5.1 Launch `vLLM` with Hopper FP8 Quantization & Automatic Prefix Caching

```bash
bash scripts/h20_quickstart.sh serve
```

### 5.2 Run the `200`-Concurrency Streaming Load Test

```bash
# Against live H20 vLLM (:8000)
bash scripts/h20_quickstart.sh loadtest

# Local CPU self-test with ephemeral multi-threaded SSE mock server
python3 alpha_solo/training/benchmark_h20_serving.py --mock-local --concurrency 200 --requests 400
```

Writes `effective_req_per_sec`, `p50_ms`, `p95_ms`, `p99_ms`, `ttft_p95_ms`, `protocol_valid_rate`, and `prefix_cache_est_hit_rate` to `data/serving_loadtest_report.json`.

### 5.3 Connect the Trained H20 `vLLM` Endpoint to the Web Cockpit

1. Forward your remote GPU `vLLM` server (`:8000`) to your local laptop (`:18000`) with an SSH tunnel:
   ```bash
   ssh -N -L 18000:127.0.0.1:8000 -p <SSH_PORT> root@<YOUR_GPU_HOST>
   ```
2. Launch the Web Cockpit directly in `byok` mode (`python3 run.py --port 8080 --agent-mode byok`) or switch the AI Engine to **BYOK / Self-Hosted vLLM** in the **Model & Risk Config** drawer at `http://127.0.0.1:8080` (or via REST):
   ```bash
   curl -X POST http://127.0.0.1:8080/api/config \
     -H "Content-Type: application/json" \
     -d '{
       "agent_mode": "byok",
       "harness_enabled": true,
       "anti_churn_enabled": true,
       "autopilot_mode": "bar_close",
       "byok": {
         "base_url": "http://127.0.0.1:18000/v1",
         "api_key": "EMPTY",
         "model": "AlphaTrader-Qwen3-8B-OPD"
       }
     }'
   ```
3. Click **Wake AI Trader** in the Cockpit — `ByokOpenAITraderAgent` will stream live tool calls from your trained H20 `Qwen3-8B` model directly through the 4 Hard Runtime Guardrails!

---

## 6. Run the Complete Unit Test Suite (Batches 1–4)

```bash
python3 -m unittest discover -s alpha_solo/tests -v
```
