# Running on ORCD

Which GPU for what:

| Use | GPU | Why |
|---|---|---|
| Dev runs (plan Step 1): low effort, 1–2 tasks | 1× H100 or H200 | Runs the BF16 **LIBERO-only** model directly, so no 4-bit stand-in is needed |
| Final runs: three conditions, 40 episodes each, xhigh | 1× H200 or B200 per condition, `WORKERS=4` | 54 GB of weights leaves room for several 256k-token contexts. Run the three conditions as three jobs at the same time |
| Optional speed-up | B300 with PEAR's own server script (`GPU=gb300`) + DFlash2 draft | Speculative decoding, the setup PEAR's numbers come from. Check that the GB300 config works on an HGX B300 node first |
| NVFP4 checkpoint | B200/B300 only | Only if useful. It is the final PEAR model, not LIBERO-only, so keep it out of the paper's numbers |

Steps (from the project root on ORCD):

```bash
bash cluster/orcd/setup.sh                       # once: PEAR installer, LIBERO, weights
```
```bash
sinfo -o "%P %G %l %a" | grep -i gpu             # which partitions / GPU types / time limits you have
```
```bash
mkdir -p logs/slurm && sbatch -p <partition> --gres=gpu:h200:1 cluster/orcd/check_node.sbatch
```
```bash
sbatch -p <partition> --gres=gpu:h200:1 cluster/orcd/probe.sbatch   # speeds + cached_tokens; paste its summary into TEAM_PLAN.md
```
```bash
PARTITION=<partition> bash cluster/orcd/dev_runs.sh                 # xhigh pilot, tasks 0-3: full_history + stage_compaction
python -m stagecompact.analysis.gate logs/dev_*/episodes.shard*.jsonl   # when they finish: gate 1 / gate 2 PASS or FAIL
```

Final runs. Submit all three at once, with the same episodes and seeds:

```bash
for c in full_history drop_reasoning stage_compaction; do
  CONDITION=$c EFFORT=xhigh TASKS=0-9 INITS=0-3 WORKERS=4 SHADOW=0 \
    sbatch -p <partition> --gres=gpu:h200:1 cluster/orcd/serve_eval.sbatch
done
```

Jobs pick up where they stopped. If one is preempted or hits the time limit, submit the same command again;
finished episodes are skipped. Report:

```bash
python -m stagecompact.analysis.report logs/*_xhigh_init*/episodes.shard*.jsonl --expected-episodes 40 --out results/
```

Use a separate job for shadow planning and judging. For example, run a small diagnostic sample and inspect its
report separately from the final timing results:

```bash
CONDITION=stage_compaction EFFORT=xhigh TASKS=0-2 INITS=0 WORKERS=1 SHADOW=1 \
  sbatch -p <partition> --gres=gpu:h200:1 cluster/orcd/serve_eval.sbatch
python -m stagecompact.analysis.report logs/shadow_stage_compaction_xhigh_trial0/episodes.shard*.jsonl --out results/shadow/
```

The gres names (`gpu:h200:1`) and partition names differ between clusters, so take them from `sinfo`.
PEAR's docs ask for a CUDA 13 driver; `check_node.sbatch` prints the driver version.
