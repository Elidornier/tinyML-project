#!/bin/bash
# Start vLLM the same way serve_eval.sbatch does (same max length as the final runs), then:
#  1. scripts/check_server_prompt.py: does past reasoning reach the prompt? (gate 1 needs OK)
#  2. scripts/probe_server.py: prefill and decode speed, and whether cached_tokens is reported and high on a
#     multi-turn follow-up.
#
#   mkdir -p logs/slurm && sbatch -p <partition> --gres=gpu:h200:1 cluster/orcd/probe.sbatch
#
# Results: logs/probe/probe_<jobid>.json, and a block to paste into TEAM_PLAN.md at the end of the job's output.
# The vLLM log's "Maximum concurrency" line (printed last) says how many full-length contexts fit in the KV cache.
#SBATCH -J pear-probe
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -o logs/slurm/%x-%j.out

set -euo pipefail
source "$(dirname "$0")/env.sh" 2>/dev/null || source cluster/orcd/env.sh

EFFORT=${EFFORT:-low}
EFFORT_KEY=${EFFORT_KEY:-reasoning_effort}        # confirmed on PEAR's chat template (xhigh | medium | low)
WORKERS=${WORKERS:-4}
MAX_LEN=${MAX_LEN:-260096}                        # as serve_eval.sbatch: PEAR's max_model_len
PREFILL_SIZES=${PREFILL_SIZES:-8000,32000,128000}
PORT=${PORT:-$((8000 + RANDOM % 1000))}
OUT_DIR=$REPO/logs/probe
mkdir -p "$OUT_DIR" "$REPO/logs/slurm"

# Same server command as serve_eval.sbatch; keep the two in step.
SERVER_CMD=${SERVER_CMD:-"vllm serve $MODEL_DIR --served-model-name qwen3_8_27b --port $PORT \
  --max-model-len $MAX_LEN --enable-prefix-caching --enable-prompt-tokens-details \
  --gpu-memory-utilization 0.92 --max-num-seqs $((WORKERS * 2)) --limit-mm-per-prompt '{\"image\": 1024}' $PEAR_SERVER_ARGS"}

( eval "$SERVER_ACTIVATE"; eval "$SERVER_CMD" ) > "$OUT_DIR/vllm_$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM on port $PORT ..."
T0=$(date +%s)
for i in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/health" >/dev/null && break
  kill -0 $SERVER_PID 2>/dev/null || { echo "vLLM died"; tail -50 "$OUT_DIR/vllm_$SLURM_JOB_ID.log"; exit 1; }
  sleep 10
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vLLM did not come up"; exit 1; }
echo "server up after $(( $(date +%s) - T0 )) s (model load time)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

eval "$EVAL_ACTIVATE"
cd "$REPO"
echo "==== does past reasoning reach the prompt? (Person 2's check, needed for gate 1)"
python scripts/check_server_prompt.py --base-url "http://localhost:$PORT/v1" --model qwen3_8_27b || true
echo "==== speeds and prefix cache"
python scripts/probe_server.py --base-url "http://localhost:$PORT/v1" --model qwen3_8_27b \
  --effort "$EFFORT" --effort-key "$EFFORT_KEY" --workers "$WORKERS" --prefill-sizes "$PREFILL_SIZES" \
  --out "$OUT_DIR/probe_$SLURM_JOB_ID.json"
grep -m3 -i "maximum concurrency\|GPU KV cache size" "$OUT_DIR/vllm_$SLURM_JOB_ID.log" || true
