#!/bin/bash
# Serve PEAR with vLLM on this node, then run one condition with WORKERS episodes at a time
# against that server. Logs are resumable, so if the job is preempted or times out, resubmit it.
#
#   CONDITION=full_history EFFORT=xhigh TASKS=0-9 INITS=0-3 WORKERS=4 \
#     sbatch -p <partition> --gres=gpu:h200:1 cluster/orcd/serve_eval.sbatch
#
# Development run (plan Step 1): EFFORT=low TASKS=0 INITS=0-1 WORKERS=2 MAX_LEN=65536
#SBATCH -J pear-eval
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 06:00:00
#SBATCH -o logs/slurm/%x-%j.out

set -euo pipefail
source "$(dirname "$0")/env.sh" 2>/dev/null || source cluster/orcd/env.sh

CONDITION=${CONDITION:?set CONDITION=full_history|drop_reasoning|stage_compaction}
EFFORT=${EFFORT:-xhigh}
EFFORT_KEY=${EFFORT_KEY:-reasoning_effort}        # confirmed on PEAR's chat template (xhigh | medium | low)
TASKS=${TASKS:-0-9}
INITS=${INITS:-0-3}
SEED=${SEED:-0}
WORKERS=${WORKERS:-4}
MAX_LEN=${MAX_LEN:-260096}                        # PEAR's max_model_len (4096 prompt + 256000 response tokens)
MAX_NEW=${MAX_NEW:-32768}                         # cap per reply (final runs, for a bounded run time); 0 = none, as PEAR
SHADOW=${SHADOW:-0}                               # set SHADOW=1 for a separate diagnostic run
if [[ "$SHADOW" == 1 ]]; then
  RUN_NAME=${RUN_NAME:-shadow_${CONDITION}_${EFFORT}_trial${INITS}}
else
  RUN_NAME=${RUN_NAME:-${CONDITION}_${EFFORT}_init${INITS}}
fi
if [[ ! "$WORKERS" =~ ^[1-9][0-9]*$ ]]; then
  echo "WORKERS must be a positive integer" >&2
  exit 1
fi
SYSTEM_PROMPT=${SYSTEM_PROMPT:-$REPO/prompts/pear_libero_system.txt}
PORT=${PORT:-$((8000 + RANDOM % 1000))}
OUT_DIR=$REPO/logs/$RUN_NAME
mkdir -p "$OUT_DIR" "$REPO/logs/slurm"

# ---------------------------------------------------------------- server
# Default is plain vLLM with prefix caching. PEAR's own launcher can replace it (it also wires in the
# DFlash2 draft model for speculative decoding):
#   SERVER_CMD="GPU=gb300 MODEL=$MODEL_DIR DRAFT=$DRAFT_DIR RUN=$OUT_DIR/server bash $WORK_DIR/pear/examples/models/qwen3_8_27b_pear/deploy/run_server.sh"
# If you use it, set PORT to whatever port that script serves on (8000 per its README).
SERVER_CMD=${SERVER_CMD:-"vllm serve $MODEL_DIR --served-model-name qwen3_8_27b --port $PORT \
  --max-model-len $MAX_LEN --enable-prefix-caching --enable-prompt-tokens-details \
  --gpu-memory-utilization 0.92 --max-num-seqs $((WORKERS * 2)) --limit-mm-per-prompt '{\"image\": 1024}' $PEAR_SERVER_ARGS"}

( eval "$SERVER_ACTIVATE"; eval "$SERVER_CMD" ) > "$OUT_DIR/vllm_$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM on port $PORT ..."
for i in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/health" >/dev/null && break
  kill -0 $SERVER_PID 2>/dev/null || { echo "vLLM died"; tail -50 "$OUT_DIR/vllm_$SLURM_JOB_ID.log"; exit 1; }
  sleep 10
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vLLM did not come up"; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

# ---------------------------------------------------------------- episodes
eval "$EVAL_ACTIVATE"
cd "$REPO"
SP_ARG=""; [ -f "$SYSTEM_PROMPT" ] && SP_ARG="--system-prompt-file $SYSTEM_PROMPT" || echo "WARNING: $SYSTEM_PROMPT missing, using placeholder prompt"
SH_ARG=""; [ "$SHADOW" = 1 ] && SH_ARG="--shadow"
worker_pids=()
for ((w = 0; w < WORKERS; w++)); do
  python scripts/run_eval.py --condition "$CONDITION" --client openai \
    --base-url "http://localhost:$PORT/v1" --model qwen3_8_27b \
    --effort "$EFFORT" --effort-key "$EFFORT_KEY" $SP_ARG $SH_ARG \
    --tasks "$TASKS" --inits "$INITS" --seed "$SEED" \
    --context-limit "$MAX_LEN" --fallback-budget $((MAX_LEN * 25 / 32)) --max-new-tokens "$MAX_NEW" \
    --libero-root "$LIBERO_ROOT" --shard "$w/$WORKERS" --require-complete-shard \
    --out "$OUT_DIR/episodes.shard$w.jsonl" > "$OUT_DIR/worker$w.log" 2>&1 &
  worker_pids+=("$!")
done
failed=0
for w in "${!worker_pids[@]}"; do
  if wait "${worker_pids[$w]}"; then
    continue
  else
    status=$?
    echo "Worker $w exited with status $status. See $OUT_DIR/worker$w.log" >&2
    failed=1
  fi
done
if [[ "$failed" == 1 ]]; then
  exit 1
fi
echo "All $WORKERS workers finished and verified their episode logs in $OUT_DIR"
grep -h "prompt_tokens\|Throughput" "$OUT_DIR/vllm_$SLURM_JOB_ID.log" | tail -5 || true
