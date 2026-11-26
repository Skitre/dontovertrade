#!/usr/bin/env bash
# ==============================================================================
# dontovertrade: Single 1 x NVIDIA H20 (141GB HBM3e) End-to-End Quickstart
#
# Usage:
#   bash scripts/h20_quickstart.sh check     # 1. Verify CUDA, 141GB H20 VRAM & Python packages
#   bash scripts/h20_quickstart.sh data      # 2. Synthesize & 7-step clean 30k SFT/RL trajectories
#   bash scripts/h20_quickstart.sh smoke     # 3. Fast ~3-min real H20 smoke verification (SFT + RL)
#   bash scripts/h20_quickstart.sh train     # 4. Full Stage-1 SFT -> Stage-2 Online GRPO+OPD training
#   bash scripts/h20_quickstart.sh serve     # 5. Launch vLLM FP8 + Prefix-Caching OpenAI server (:8000)
#   bash scripts/h20_quickstart.sh loadtest  # 6. Run 200-concurrency TTFT / P95 / protocol benchmark
#   bash scripts/h20_quickstart.sh all       # Run check -> data -> train -> background serve -> loadtest
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-8B}"
NUM_TASKS="${NUM_TASKS:-7500}"          # 7,500 tasks x 4 styles = 30,000 trajectories
SFT_DIR="${SFT_DIR:-checkpoints/qwen3_8b_sft_h20}"
RL_DIR="${RL_DIR:-checkpoints/qwen3_8b_rl_opd_h20}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-AlphaTrader-Qwen3-8B-OPD}"
VLLM_PORT="${VLLM_PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-200}"
REQUESTS="${REQUESTS:-400}"

step_check() {
  echo "=================================================================="
  echo "[1/5] Checking Single NVIDIA H20 (141GB HBM3e) Environment"
  echo "=================================================================="
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
  else
    echo "[WARN] nvidia-smi not found; running CPU dry-run checks instead."
  fi

  python3 -c '
import sys
print("Python:", sys.version.split()[0])
try:
    import torch, transformers
    print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {props.name} | Total HBM: {props.total_memory / (1024**3):.1f} GiB | BF16: {torch.cuda.is_bf16_supported()}")
    print("Transformers:", transformers.__version__)
except ImportError as e:
    print("[INFO] Optional GPU package missing locally:", e)
'
}

step_data() {
  echo "=================================================================="
  echo "[2/5] Building & 7-Step Cleaning Training Datasets (NUM_TASKS=${NUM_TASKS})"
  echo "=================================================================="
  python3 alpha_solo/scripts/build_training_datasets.py \
    --num-tasks "${NUM_TASKS}" \
    --sft-out data/sft_hindsight_samples.jsonl \
    --rl-out data/rl_rollout_episodes.jsonl \
    --report-out data/dataset_build_report.json
}

step_smoke() {
  echo "=================================================================="
  echo "[SMOKE] Fast 3-Minute Real H20 Verification (SFT -> GRPO + OPD)"
  echo "=================================================================="
  python3 alpha_solo/scripts/build_training_datasets.py --num-tasks 100
  python3 alpha_solo/training/run_single_h20_train.py \
    --stage sft \
    --model_name_or_path "${BASE_MODEL}" \
    --output_dir "${SFT_DIR}_smoke" \
    --micro_batch_size 2 \
    --grad_accum_steps 4 \
    --max_sft_steps 5
  python3 alpha_solo/training/run_single_h20_train.py \
    --stage rl \
    --model_name_or_path "${SFT_DIR}_smoke/sft_checkpoint" \
    --output_dir "${RL_DIR}_smoke" \
    --group_size 4 \
    --smoke_steps 5 \
    --analyzer_sync_interval 2
}

step_train() {
  echo "=================================================================="
  echo "[3/5] Stage 1: Full-Parameter Hindsight-Skill SFT on 1x 141GB H20"
  echo "=================================================================="
  python3 alpha_solo/training/run_single_h20_train.py \
    --stage sft \
    --model_name_or_path "${BASE_MODEL}" \
    --sft_data_path data/sft_hindsight_samples.jsonl \
    --output_dir "${SFT_DIR}" \
    --max_length 16384 \
    --epochs 3 \
    --sft_lr 5e-6 \
    --micro_batch_size 2 \
    --grad_accum_steps 16 \
    --weight_decay 0.1

  echo "=================================================================="
  echo "[4/5] Stage 2: Online GRPO + Token-Gated OPD + Co-Evolving Analyzer"
  echo "=================================================================="
  python3 alpha_solo/training/run_single_h20_train.py \
    --stage rl \
    --model_name_or_path "${SFT_DIR}/sft_checkpoint" \
    --rl_data_path data/rl_rollout_episodes.jsonl \
    --output_dir "${RL_DIR}" \
    --max_length 16384 \
    --group_size 8 \
    --rl_lr 1e-6 \
    --max_steps 300 \
    --clip_range 0.2 \
    --kl_coef 0.01 \
    --opd_coef 0.01 \
    --opd_gate_scale 5.0 \
    --analyzer_sync_interval 10
}

step_serve() {
  local ckpt_path="${RL_DIR}/actor_final"
  if [[ ! -d "${ckpt_path}" ]]; then
    echo "[WARN] Trained RL checkpoint ${ckpt_path} not found yet; serving ${BASE_MODEL}."
    ckpt_path="${BASE_MODEL}"
  fi
  echo "=================================================================="
  echo "[5/5] Launching vLLM Hopper FP8 + Prefix-Caching Server on :${VLLM_PORT}"
  echo "=================================================================="
  exec vllm serve "${ckpt_path}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host 0.0.0.0 \
    --port "${VLLM_PORT}" \
    --quantization fp8 \
    --kv-cache-dtype fp8 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --max-model-len 16384 \
    --max-num-seqs 256 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code
}

step_loadtest() {
  echo "=================================================================="
  echo "[LOADTEST] Running ${CONCURRENCY}-Concurrency Benchmark (${REQUESTS} reqs)"
  echo "=================================================================="
  python3 alpha_solo/training/benchmark_h20_serving.py \
    --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --model "${SERVED_MODEL_NAME}" \
    --concurrency "${CONCURRENCY}" \
    --requests "${REQUESTS}" \
    --output data/serving_loadtest_report.json
}

CMD="${1:-help}"
case "${CMD}" in
  check)    step_check ;;
  data)     step_data ;;
  smoke)    step_smoke ;;
  train)    step_train ;;
  serve)    step_serve ;;
  loadtest) step_loadtest ;;
  all)
    step_check
    step_data
    step_train
    step_serve &
    VLLM_PID=$!
    trap 'kill "${VLLM_PID}" >/dev/null 2>&1 || true' EXIT
    echo "Waiting for vLLM server on port ${VLLM_PORT}..."
    for _ in $(seq 1 90); do
      if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
    step_loadtest
    ;;
  *)
    echo "Usage: bash scripts/h20_quickstart.sh {check|data|smoke|train|serve|loadtest|all}"
    exit 1
    ;;
esac
