# Rerun without the per-reply cap (for teammates and their coding agents)

A second copy of the final runs with **no cap on reply length** (`MAX_NEW=0`), which is how PEAR itself runs.
Everything else is the same as Phase 2: same 120 episodes, same split, same commit rules. The capped results stay
where they are; this run writes to new folders.

**Before you submit, check with Person 1 that the team is doing this rerun and what the stop time is.** It only
helps if all four initial states are rerun with the same settings.

## Why

In the capped runs for initial states 0 and 1, most failures were the cap itself, not the task:

| | full history | drop reasoning | stage compaction |
|---|---|---|---|
| Success, init 0 / init 1 | 7 / 5 | 2 / 0 | 2 / 2 |
| Episodes ended on the 32,768-token cap, init 0 / init 1 | 1 / 2 | 4 / 7 | 7 / 8 |

An episode "ended on the cap" when its last reply was 32,768 tokens of reasoning with no action, which the loop
records as `unparseable`. Without the cap, a reply can use all the context that is left. A reply that fills the
context is then recorded as `context_limit`, the outcome this project is about.

## Your share

| Person | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `<init>` | 0 | 1 | 2 | 3 |

30 episodes each (3 conditions × 10 tasks), 120 in total.

## Steps

**1. Get the script** (on ORCD; the shared install from `docs/PHASE2_GUIDE.md` step 2 must already work)
```bash
cd ~/tinyML-project && git pull
```

**2. Submit (one command)**
```bash
cd ~/tinyML-project && bash cluster/orcd/submit_nocap.sh <init>
```
It submits three jobs, one per condition. Do not use `submit_share.sh` for this: it writes to the capped folders,
finds every episode already done and runs nothing.

**3. Watch**
```bash
squeue --me
tail -n 3 logs/*_xhigh_nocap_init<init>/worker*.log
sacct -X --starttime today --format=JobID,JobName%34,NodeList,State,Elapsed
```

**4. When a job ends, check it**
```bash
tail -n 3 logs/slurm/pear-<condition>-nocap-i<init>-<jobid>.out
```
- `All 4 workers finished and verified their episode logs` → done.
- `TIMEOUT` in `sacct` → **expected for this run.** Submit that condition again; finished episodes are skipped:
  `bash cluster/orcd/submit_nocap.sh <init> <condition>`. Repeat until it finishes.
- `FAILED` within a few minutes → bad node or permissions, same as `docs/PHASE2_GUIDE.md` step 5.

**5. Share results**
```bash
cd ~/tinyML-project
git add logs/*_nocap_init<init>/episodes.shard*.jsonl
git commit -m "runs: no cap, init <init>"
git pull --rebase && git push
```

## How long it takes

Estimated **9–14 hours of job time per person** (the capped runs took 4–5). This is an estimate, not a measurement:
nobody has run the model past 32,768 tokens in one reply.

- The capped runs took about 15 worker-hours per person (4 workers, about 4 hours, plus an 11-minute model load per job).
- 12 episodes (init 0) and 17 (init 1) hit the cap, with about 180k–215k tokens of context left on average.
- At 50–59 tokens per second per worker, a reply that runs to the context limit takes about an hour.
- So expect roughly 12–17 extra worker-hours per person, more if drop-reasoning episodes get stuck more than once,
  less if replies end soon after 32k.

Jobs have a 6-hour limit and your three jobs run one after another (per-user CPU limit), so plan for at least one
resubmit per condition. An episode that is still running when a job times out starts again from its first step.

## Report

The two sets are kept apart by folder name, so report them separately:

```bash
# capped (the Phase 2 runs)
python -m stagecompact.analysis.report logs/*_xhigh_init*/episodes.shard*.jsonl --expected-episodes 40 --out results/
# no cap (this rerun)
python -m stagecompact.analysis.report logs/*_xhigh_nocap_init*/episodes.shard*.jsonl --expected-episodes 40 --out results_nocap/
```

## Settings (for the report)

Identical to Phase 2 (xhigh effort, BF16 `Qwen3.8-27B-PEAR-LIBERO_only` on one H200, 4 workers, seed 0, context limit
260,096 tokens, 520 simulator steps per episode), except that a reply has no length cap of its own.

## For an agent helping a teammate

- You cannot reach ORCD yourself; give the person commands to paste and read what they paste back.
- Do not edit code or settings. `submit_nocap.sh` fixes `EFFORT`, `WORKERS`, `SEED` and `MAX_NEW=0` so all shares match.
- `PARTITION` and `EXCLUDE` may be set in front of the command, as with `submit_share.sh`.
