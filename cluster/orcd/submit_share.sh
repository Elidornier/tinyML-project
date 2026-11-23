#!/bin/bash
# Submit one person's share of the final runs: all 10 LIBERO-Long tasks at ONE initial state,
# one SLURM job per condition (10 episodes each). Four people x inits 0-3 = 40 paired episodes.
#
#   PARTITION=<partition> bash cluster/orcd/submit_share.sh <init> [conditions...]
#
# Examples:
#   PARTITION=mit_normal_gpu bash cluster/orcd/submit_share.sh 2 full_history drop_reasoning   # after gate 1
#   PARTITION=mit_normal_gpu bash cluster/orcd/submit_share.sh 2 stage_compaction             # after gate 2
#
# Run from the repo root. Get the partition and GPU names from:  sinfo -o "%P %G %l %a" | grep -i gpu
set -euo pipefail

INIT=${1:?usage: submit_share.sh <init 0-3> [conditions...]}
shift
CONDITIONS=${*:-full_history drop_reasoning stage_compaction}
PARTITION=${PARTITION:?set PARTITION (see sinfo)}
GRES=${GRES:-gpu:h200:1}            # e.g. gpu:h100:1, gpu:b200:1
EFFORT=${EFFORT:-xhigh}
WORKERS=${WORKERS:-4}

mkdir -p logs/slurm
for c in $CONDITIONS; do
  SHADOW=""; [ "$c" = stage_compaction ] && SHADOW=1
  CONDITION=$c EFFORT=$EFFORT TASKS=0-9 INITS=$INIT SEED=0 WORKERS=$WORKERS SHADOW=$SHADOW \
  RUN_NAME=${c}_${EFFORT}_init${INIT} \
    sbatch -p "$PARTITION" --gres="$GRES" -J "pear-$c-i$INIT" cluster/orcd/serve_eval.sbatch
done
echo "Submitted. Watch with: squeue --me"
echo "When done, share logs: git add logs/*_init${INIT}/episodes.shard*.jsonl && git commit -m 'runs: init ${INIT}' && git pull --rebase && git push"
