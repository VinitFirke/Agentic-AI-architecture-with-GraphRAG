#!/usr/bin/env bash
# Start Qwen/Qwen3.5-9B on vLLM (video action recognition, features 06-09). Run it on kiserver,
# in its own terminal, before  python -m assembly_assistant.server.video_action_app
#
#   scripts/serve_vllm.sh
#   VLLM_PORT=8021 VLLM_GPU_MEM=0.4 scripts/serve_vllm.sh
#
# Check:  curl 127.0.0.1:8020/v1/models
#
# Flags:
#   --reasoning-parser + enable_thinking false: the model answers at once, no <think> text.
#   --media-io-kwargs num_frames -1: vLLM keeps every frame that we send (no resampling);
#       the request gives the fps (media_io_kwargs in extra_body).
#   --trust-request-mm-kwargs: allows media_io_kwargs per request. vLLM listens on 127.0.0.1
#       only, and the action server is the only client.
#   --limit-mm-per-prompt: the live video plus the demonstration videos (feature 09); no images.
#       Must be more than the sum of DEMOS_PER_LABEL in server/config.py.
#   --logprobs-mode processed_logprobs: log probabilities after the JSON rule, so only the
#       allowed labels count for the confidence.
set -euo pipefail

VLLM_BIN="${VLLM_BIN:-$HOME/vllm-env/bin/vllm}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3.5-9B}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8020}"  # 8000, 8001 and 8010 are used by others on kiserver
VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.5}"
VLLM_MAX_LEN="${VLLM_MAX_LEN:-32768}"
VLLM_MAX_VIDEOS="${VLLM_MAX_VIDEOS:-8}"

exec "$VLLM_BIN" serve "$VLLM_MODEL" \
  --host "$VLLM_HOST" --port "$VLLM_PORT" \
  --max-model-len "$VLLM_MAX_LEN" --gpu-memory-utilization "$VLLM_GPU_MEM" \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}' \
  --media-io-kwargs '{"video": {"num_frames": -1}}' --trust-request-mm-kwargs \
  --limit-mm-per-prompt "{\"image\": 0, \"video\": $VLLM_MAX_VIDEOS}" \
  --logprobs-mode processed_logprobs \
  "$@"
