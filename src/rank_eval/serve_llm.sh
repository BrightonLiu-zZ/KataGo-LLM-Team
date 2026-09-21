#!/usr/bin/env bash
# Serve base Qwen3-8B + the v4 and v5c LoRA adapters from ONE vLLM process
# (multi-LoRA), inside the katago-llm image, for the rank-evaluation bots.
#
#   bash src/rank_eval/serve_llm.sh start|stop|status|logs|wait
#
# Served model names (use these in llm_gtp.py --model / gtp2ogs configs):
#   qwen3-8b-base   un-fine-tuned Qwen3-8B
#   go-v4           runs/Qwen3-8B-GRPO-Go-Pro-v4/checkpoint-5000
#   go-v5c          runs/Qwen3-8B-GRPO-Go-Pro-v5c/checkpoint-5000
#
# Serve different adapters with LORA_MODULES (and MAX_LORA_RANK — the v6 SFT
# adapters are r=128, and a server sized for r=16 will refuse them):
#   LORA_MODULES="go-v6b=/workspace/runs/Qwen3-8B-SFT-Go-v6b" MAX_LORA_RANK=128 \
#     bash src/rank_eval/serve_llm.sh start
#
# GPU footprint is capped by GPU_MEM_UTIL (fraction of the card); the 8B
# weights alone need ~16.4 GB, so anything below ~0.20 will fail to start.
# `stop` removes the container and frees the GPU completely — that is the
# "pause" everybody else on the server needs (ogs_bots.sh calls it).
set -euo pipefail

CONTAINER=${CONTAINER:-ogs-llm}
IMAGE=${IMAGE:-katago-llm}
PORT=${PORT:-8100}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.25}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1280}     # prompts <=518 tok + 512 completion (measured)
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
WORKSPACE=${WORKSPACE:-/home/tyliu/katago_workspace}
HF_CACHE=${HF_CACHE:-/home/tyliu/hf_cache_docker}
FLASHINFER_CACHE=${FLASHINFER_CACHE:-/home/tyliu/flashinfer_cache_docker}
V4_CKPT=/workspace/runs/Qwen3-8B-GRPO-Go-Pro-v4/checkpoint-5000
V5C_CKPT=/workspace/runs/Qwen3-8B-GRPO-Go-Pro-v5c/checkpoint-5000
V6A_CKPT=/workspace/runs/Qwen3-8B-SFT-Go-v6a
V6B_CKPT=/workspace/runs/Qwen3-8B-SFT-Go-v6b

# The base the adapters attach to. exp06c's LoRA was trained on top of the
# *merged* exp06b weights, not on stock Qwen3-8B, so serving it against the
# stock base silently evaluates the wrong model. Override both together:
#   BASE_MODEL=/workspace/runs/Qwen3-8B-SFT-Go-v6b-merged SERVED_NAME=qwen3-8b-v6b \
#     LORA_MODULES="go-v6c2=/workspace/runs/Qwen3-8B-GRPO-Go-v6c2/checkpoint-4000" \
#     bash src/rank_eval/serve_llm.sh start
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-8B}
SERVED_NAME=${SERVED_NAME:-qwen3-8b-base}

# vLLM 0.25.1 dropped the VLLM_ATTENTION_BACKEND env var -- it is no longer in
# `vllm.envs`, so the `-e VLLM_ATTENTION_BACKEND=FLASHINFER` below is silently
# ignored and vLLM picks FLASH_ATTN, whose sm_120 kernels are PTX-only on this
# host's 12.8 driver. The backend is now an engine argument, the same one
# train_grpo_v6.py injects into TRL's LLM constructor.
ATTENTION_BACKEND=${ATTENTION_BACKEND:-FLASHINFER}

# ENFORCE_EAGER=1 disables CUDA-graph capture. The engine wedges
# ("Running: N reqs, 0.0 tokens/s", API server still answering /v1/models)
# at the START OF THE SECOND BATCH of a ladder -- the first batch of games
# always completes. vLLM captures graphs at sizes [1,2,4,8,16] and specialises
# them per LoRA (`cudagraph_specialize_lora`), so batch turnover is when a
# fresh specialisation is needed. Slower, but a ladder that finishes beats one
# that does not.
ENFORCE_EAGER=${ENFORCE_EAGER:-0}
EAGER_FLAG=""
[ "$ENFORCE_EAGER" = "1" ] && EAGER_FLAG="--enforce-eager"

# Which adapters to serve, and the rank to size the LoRA slots for. The v6 SFT
# adapters are r=128, so a server started with the v5 default (16) refuses to
# load them.
LORA_MODULES=${LORA_MODULES:-"go-v4=$V4_CKPT go-v5c=$V5C_CKPT"}
MAX_LORA_RANK=${MAX_LORA_RANK:-16}
MAX_LORAS=${MAX_LORAS:-2}

cmd=${1:-status}

start() {
  if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "$CONTAINER already running"; return 0
  fi
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker run -d --name "$CONTAINER" --gpus all --network host --shm-size 8g \
    -v "$WORKSPACE:/workspace" -v "$HF_CACHE:/root/.cache/huggingface" \
    -v "$FLASHINFER_CACHE:/root/.cache/flashinfer" \
    -e HF_HUB_OFFLINE=1 -e VLLM_ATTENTION_BACKEND=FLASHINFER \
    -w /workspace "$IMAGE" \
    vllm serve "$BASE_MODEL" \
      --served-model-name "$SERVED_NAME" \
      --enable-lora --max-lora-rank "$MAX_LORA_RANK" --max-loras "$MAX_LORAS" \
      --lora-modules $LORA_MODULES \
      --attention-backend "$ATTENTION_BACKEND" $EAGER_FLAG \
      --dtype bfloat16 --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
      --gpu-memory-utilization "$GPU_MEM_UTIL" --port "$PORT" --host 127.0.0.1
  echo "started $CONTAINER (port $PORT, gpu_mem_util $GPU_MEM_UTIL); 'serve_llm.sh wait' blocks until ready"
}

stop() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    docker rm -f "$CONTAINER" >/dev/null && echo "stopped $CONTAINER (GPU released)"
  else
    echo "$CONTAINER not running"
  fi
}

status() {
  if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "$CONTAINER: RUNNING and ready on :$PORT"
      curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import sys,json; print("  models:", ", ".join(m["id"] for m in json.load(sys.stdin)["data"]))'
    else
      echo "$CONTAINER: container up, server not ready yet (see 'logs')"
    fi
  else
    echo "$CONTAINER: not running"
  fi
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/  GPU: /'
}

wait_ready() {
  local t=0
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
    if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
      echo "container died; last log lines:"; docker logs --tail 40 "$CONTAINER" 2>&1; return 1
    fi
    sleep 5; t=$((t+5))
    if (( t % 60 == 0 )); then echo "  ...still loading (${t}s)"; fi
    if (( t > 1200 )); then echo "timeout waiting for server"; return 1; fi
  done
  echo "ready after ${t}s"; status
}

case "$cmd" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  logs) docker logs --tail "${2:-100}" -f "$CONTAINER" ;;
  wait) wait_ready ;;
  *) echo "usage: $0 start|stop|status|logs|wait"; exit 1 ;;
esac
