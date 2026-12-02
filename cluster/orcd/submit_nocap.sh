#!/bin/bash
# Rerun, WITHOUT the 32,768-token cap per reply (MAX_NEW=0, as PEAR), only the episodes of one person's share
# that ended at that cap. Episodes that never reached the cap are already uncapped results and are not rerun.
# Same settings as submit_share.sh otherwise; logs go to a separate folder:
#   logs/<condition>_xhigh_nocap_init<init>/     (the capped runs in logs/<condition>_xhigh_init<init>/ are untouched)
#
#   bash cluster/orcd/submit_nocap.sh <init> [conditions...]
#
# Run from the repo root, after the capped run for that init has finished (all 10 episodes per condition).
# A job that hits the 6 h limit is resubmitted with the same command; finished episodes are skipped.
# See docs/NOCAP_RERUN.md.
set -euo pipefail

INIT=${1:?usage: submit_nocap.sh <init 0-3> [conditions...]}
shift
[[ "$INIT" =~ ^[0-3]$ ]] || { echo "init must be 0, 1, 2 or 3" >&2; exit 1; }
CONDITIONS=${*:-full_history stage_compaction drop_reasoning}
PARTITION=${PARTITION:-mit_normal_gpu}   # ORCD: 6 h limit; mit_preemptable is the fallback
GRES=${GRES:-gpu:h200:1}
EXCLUDE=${EXCLUDE-node3101}              # nodes to keep off (comma-separated); EXCLUDE= (empty) lifts it
EFFORT=xhigh
WORKERS=4
# any Python with numpy works; the shared LIBERO env has it even when nothing is activated
PY=${PY:-$(command -v python || echo "${WORK_DIR:-/orcd/pool/007/jxl26/pear}/envs/libero/bin/python")}

mkdir -p logs/slurm
for c in $CONDITIONS; do
  case $c in full_history|drop_reasoning|stage_compaction) ;; *) echo "unknown condition: $c" >&2; exit 1 ;; esac
  TASKS=$("$PY" scripts/nocap.py tasks "$INIT" "$c")
  if [[ -z "$TASKS" ]]; then
    echo "$c init $INIT: no episode ended at the cap, nothing to rerun"
    continue
  fi
  echo "$c init $INIT: rerunning tasks $TASKS"
  CONDITION=$c EFFORT=$EFFORT TASKS=$TASKS INITS=$INIT SEED=0 WORKERS=$WORKERS SHADOW=0 MAX_NEW=0 \
  RUN_NAME=${c}_${EFFORT}_nocap_init${INIT} \
    sbatch -p "$PARTITION" --gres="$GRES" ${EXCLUDE:+--exclude="$EXCLUDE"} -J "pear-$c-nocap-i$INIT" cluster/orcd/serve_eval.sbatch
done
echo "Submitted. Watch with: squeue --me"
echo "When done, share logs: git add logs/*_nocap_init${INIT}/episodes.shard*.jsonl && git commit -m 'runs: no cap, init ${INIT}' && git pull --rebase && git push"
