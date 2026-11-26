#!/usr/bin/env bash
# ==============================================================================
# Step 5 & 6: Real H20 vLLM 200-Concurrency Load Tests (BF16 vs FP8+APC)
#             + Stratified TraderBench-500 Real Qwen3-8B LLM Evaluation
#             + Persistent Background FP8+APC vLLM Service on 127.0.0.1:8000
# ==============================================================================
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY="127.0.0.1,localhost"

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${ROOT_DIR}"

VLLM_BIN="${VLLM_BIN:-vllm}"
PY_BIN="${PY_BIN:-python3}"
EXP_DIR="${ROOT_DIR}/data/h20_experiments"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${EXP_DIR}" "${LOG_DIR}"

cp -f "${ROOT_DIR}/data/dataset_build_report.json" "${EXP_DIR}/dataset_build_report.json"
cp -f "${ROOT_DIR}/checkpoints/qwen3_8b_sft/sft_metrics.json" "${EXP_DIR}/sft_metrics.json"
cp -f "${ROOT_DIR}/checkpoints/qwen3_8b_grpo_opd/rl_training_log.jsonl" "${EXP_DIR}/rl_training_log.jsonl"
cp -f "${ROOT_DIR}/checkpoints/qwen3_8b_grpo_opd/rl_summary.json" "${EXP_DIR}/rl_summary.json"
rm -f "${EXP_DIR}/real_qwen3_bench_report.json"

query_models() {
  "${PY_BIN}" -c "import urllib.request, sys; sys.stdout.write(urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2).read().decode())" 2>/dev/null
}

stop_vllm() {
  ps -ef | grep "[v]llm serve" | awk '{print $2}' | xargs -r kill -15 || true
  for _ in $(seq 1 25); do
    if ! ps -ef | grep -q "[v]llm serve"; then
      break
    fi
    sleep 1
  done
  ps -ef | grep "[v]llm serve" | awk '{print $2}' | xargs -r kill -9 || true
  sleep 4
}

wait_vllm_ready() {
  local log_file="$1"
  echo "Waiting for vLLM on http://127.0.0.1:8000/v1/models ..."
  for i in $(seq 1 150); do
    if query_models >/dev/null; then
      echo "vLLM ready after $((i * 2))s!"
      nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
      return 0
    fi
    sleep 2
  done
  echo "ERROR: vLLM failed to start! Last 60 lines of ${log_file}:"
  tail -n 60 "${log_file}" || true
  return 1
}

inject_vram_into_json() {
  local json_file="$1"
  local label="$2"
  local vram_mib
  vram_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  "${PY_BIN}" -c "
import json
p = '${json_file}'
d = json.load(open(p, encoding='utf-8'))
d['serving_config_label'] = '${label}'
d['vram_used_mib'] = float('${vram_mib}')
json.dump(d, open(p, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
"
}

echo "=================================================================="
echo "[5.1] Base Qwen3-8B Evaluation (Raw 20-Tool OFF vs Skill-Harness ON)"
echo "=================================================================="
if ! query_models | grep -q '"id":"Qwen3-8B"'; then
  stop_vllm
  "${VLLM_BIN}" serve "${ROOT_DIR}/models/Qwen3-8B" \
    --served-model-name "Qwen3-8B" \
    --host 127.0.0.1 \
    --port 8000 \
    --generation-config vllm \
    --quantization fp8 \
    --kv-cache-dtype fp8 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --max-model-len 16384 \
    --max-num-seqs 256 \
    --gpu-memory-utilization 0.85 \
    > "${LOG_DIR}/vllm_base_eval.log" 2>&1 &
  wait_vllm_ready "${LOG_DIR}/vllm_base_eval.log"
else
  echo "Reusing already-live Base Qwen3-8B vLLM server on 127.0.0.1:8000!"
fi

"${PY_BIN}" alpha_solo/scripts/eval_vllm_qwen3_bench.py \
  --base-url "http://127.0.0.1:8000/v1" \
  --model "Qwen3-8B" \
  --run-key "raw_base" \
  --mode-label "Base Qwen3-8B (Raw 20-Tool, Harness OFF)" \
  --harness off \
  --cases-per-family 20 \
  --concurrency 32 \
  --output "${EXP_DIR}/real_qwen3_bench_report.json"

"${PY_BIN}" alpha_solo/scripts/eval_vllm_qwen3_bench.py \
  --base-url "http://127.0.0.1:8000/v1" \
  --model "Qwen3-8B" \
  --run-key "harness_base" \
  --mode-label "Base Qwen3-8B + Skill-Harness" \
  --harness on \
  --cases-per-family 20 \
  --concurrency 32 \
  --output "${EXP_DIR}/real_qwen3_bench_report.json"

stop_vllm

echo "=================================================================="
echo "[5.2] Stage-1 SFT Qwen3-8B-SFT + Skill-Harness Evaluation"
echo "=================================================================="
"${VLLM_BIN}" serve "${ROOT_DIR}/checkpoints/qwen3_8b_sft" \
  --served-model-name "Qwen3-8B-SFT" \
  --host 127.0.0.1 \
  --port 8000 \
  --generation-config vllm \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --max-model-len 16384 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.85 \
  > "${LOG_DIR}/vllm_sft_eval.log" 2>&1 &

wait_vllm_ready "${LOG_DIR}/vllm_sft_eval.log"

"${PY_BIN}" alpha_solo/scripts/eval_vllm_qwen3_bench.py \
  --base-url "http://127.0.0.1:8000/v1" \
  --model "Qwen3-8B-SFT" \
  --run-key "harness_sft" \
  --mode-label "SFT Qwen3-8B + Skill-Harness" \
  --harness on \
  --cases-per-family 20 \
  --concurrency 32 \
  --output "${EXP_DIR}/real_qwen3_bench_report.json"

stop_vllm

echo "=================================================================="
echo "[5.3] Test A: Unoptimized Baseline vLLM (BF16, No Prefix Caching) @ 200 Concurrency"
echo "=================================================================="
"${VLLM_BIN}" serve "${ROOT_DIR}/checkpoints/qwen3_8b_grpo_opd" \
  --served-model-name "AlphaTrader-Qwen3-8B-OPD" \
  --host 127.0.0.1 \
  --port 8000 \
  --generation-config vllm \
  --dtype bfloat16 \
  --no-enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --max-model-len 16384 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.85 \
  > "${LOG_DIR}/vllm_baseline_bf16.log" 2>&1 &

wait_vllm_ready "${LOG_DIR}/vllm_baseline_bf16.log"

"${PY_BIN}" alpha_solo/training/benchmark_h20_serving.py \
  --base-url "http://127.0.0.1:8000/v1" \
  --model "AlphaTrader-Qwen3-8B-OPD" \
  --concurrency 6 \
  --requests 6 \
  --timeout 120 \
  --output "/tmp/warmup_bf16.json" >/dev/null

"${PY_BIN}" alpha_solo/training/benchmark_h20_serving.py \
  --base-url "http://127.0.0.1:8000/v1" \
  --model "AlphaTrader-Qwen3-8B-OPD" \
  --concurrency 200 \
  --requests 200 \
  --timeout 180 \
  --output "${EXP_DIR}/vllm_loadtest_baseline.json"

inject_vram_into_json "${EXP_DIR}/vllm_loadtest_baseline.json" "BF16 + No-Prefix-Caching"

stop_vllm

echo "=================================================================="
echo "[5.4] Test B: Hopper FP8 + Automatic Prefix Caching @ 200 Concurrency + RL+OPD Eval (LEFT LIVE!)"
echo "=================================================================="
nohup setsid "${VLLM_BIN}" serve "${ROOT_DIR}/checkpoints/qwen3_8b_grpo_opd" \
  --served-model-name "AlphaTrader-Qwen3-8B-OPD" \
  --host 127.0.0.1 \
  --port 8000 \
  --generation-config vllm \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --max-model-len 16384 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.85 \
  > "${LOG_DIR}/vllm_serve.log" 2>&1 < /dev/null &

wait_vllm_ready "${LOG_DIR}/vllm_serve.log"

"${PY_BIN}" alpha_solo/training/benchmark_h20_serving.py \
  --base-url "http://127.0.0.1:8000/v1" \
  --model "AlphaTrader-Qwen3-8B-OPD" \
  --concurrency 6 \
  --requests 6 \
  --timeout 120 \
  --output "/tmp/warmup_fp8.json" >/dev/null

"${PY_BIN}" alpha_solo/training/benchmark_h20_serving.py \
  --base-url "http://127.0.0.1:8000/v1" \
  --model "AlphaTrader-Qwen3-8B-OPD" \
  --concurrency 200 \
  --requests 400 \
  --timeout 180 \
  --output "${EXP_DIR}/vllm_loadtest_fp8_apc.json"

inject_vram_into_json "${EXP_DIR}/vllm_loadtest_fp8_apc.json" "Hopper FP8 Weights & KV + Automatic Prefix Caching"

"${PY_BIN}" alpha_solo/scripts/eval_vllm_qwen3_bench.py \
  --base-url "http://127.0.0.1:8000/v1" \
  --model "AlphaTrader-Qwen3-8B-OPD" \
  --run-key "harness_grpo_opd" \
  --mode-label "Trained Qwen3-8B-GRPO-OPD + Skill-Harness" \
  --harness on \
  --cases-per-family 20 \
  --concurrency 32 \
  --output "${EXP_DIR}/real_qwen3_bench_report.json"

echo "=== Verifying Live Persistent vLLM Server on 127.0.0.1:8000 ==="
query_models
echo ""
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
echo "ALL STEP 5 & 6 REMOTE EXPERIMENTS COMPLETED SUCCESSFULLY!"
