#!/bin/bash
# Person 1's pilot runs for the gates (TEAM_PLAN.md): one SLURM job per condition, through serve_eval.sbatch.
# Default is the xhigh BF16 pilot the gates ask for: tasks 0-3 at init 0, 4 workers, the final runs' max length,
# so its wall time and memory tell us the worker count for the final runs.
#
#   bash cluster/orcd/dev_runs.sh                    # full_history + stage_compaction
#   bash cluster/orcd/dev_runs.sh stage_compaction   # just one condition
#   EFFORT=low TASKS=0 WORKERS=1 bash cluster/orcd/dev_runs.sh   # quick smoke test first
#
# Logs go to logs/dev_<condition>_<effort>/ (outside the *_xhigh_init* pattern the final report reads). Then:
#   python -m stagecompact.analysis.gate logs/dev_*/episodes.shard*.jsonl
# Task 0 has two goals (alphabet soup, then tomato sauce into the basket), so stage_compaction compacts once the
# soup is in the basket. Resubmitting skips finished episodes; delete the log folder to start over.
set -euo pipefail

CONDITIONS=${*:-full_history stage_compaction}
PARTITION=${PARTITION:-mit_normal_gpu}   # ORCD: 6 h limit; mit_preemptable is the fallback
GRES=${GRES:-gpu:h200:1}
# Nodes to keep off (comma-separated). node3101's GPU fails at start (cudaGetDeviceCount error 919, 2026-12-01).
# EXCLUDE= (empty) lifts it.
EXCLUDE=${EXCLUDE-node3101}
EFFORT=${EFFORT:-xhigh}
TASKS=${TASKS:-0-3}
INITS=${INITS:-0}
WORKERS=${WORKERS:-4}

mkdir -p logs/slurm
for c in $CONDITIONS; do
  CONDITION=$c EFFORT=$EFFORT TASKS=$TASKS INITS=$INITS SEED=0 WORKERS=$WORKERS SHADOW=0 \
  RUN_NAME=dev_${c}_${EFFORT} \
    sbatch -p "$PARTITION" --gres="$GRES" ${EXCLUDE:+--exclude="$EXCLUDE"} -J "pear-dev-$c" cluster/orcd/serve_eval.sbatch
done
echo "Submitted. Watch with: squeue --me     Progress: tail -f logs/dev_*_${EFFORT}/worker0.log"
echo "Then: python -m stagecompact.analysis.gate logs/dev_*/episodes.shard*.jsonl"
