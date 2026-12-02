# Rerun without the per-reply cap (for teammates and their coding agents)

**Approved by Person 1 (2026-12-02): rerun only the episodes that ended at the cap.** No cap on reply length
(`MAX_NEW=0`), which is how PEAR itself runs. Everything else is the same as Phase 2. The capped results stay where
they are; reruns write to new folders.

## Why only those episodes

In the capped runs, many failures were the cap itself, not the task. An episode "ended at the cap" when its last
reply was 32,768 tokens of reasoning with no action (logged as `unparseable`, last reply `completion_tokens` = 32768).

An episode in which no reply reached 32,768 tokens is **already an uncapped result**: the cap never acted on it, so
running it again without the cap would sample the same process. Only the episodes that ended at the cap are rerun.
The uncapped result set is then:

> capped-run episodes that never reached the cap **+** reruns without the cap of those that did.

Episodes to rerun, from the logs on GitHub (`python scripts/nocap.py tasks <init> <condition>` prints them):

| init | full history | drop reasoning | stage compaction | total |
|---|---|---|---|---|
| 0 (Person 1) | 9 | 3,5,7,9 | all 10 (already running) | 15 |
| 1 (Person 2) | 5,9 | 0,3,4,5,6,7,9 | 0,2,3,5,6,7,8,9 | 17 |
| 2 (Person 3) | 3,8,9 | 2,3,4,5,7 | 2,3,4,5,8,9 | 14 |
| 3 (Person 4) | 2,3,7,9 | after the capped run | after the capped run | |

Person 1's init 0 is already submitted by hand. **Person 1 does not run `submit_nocap.sh`.**

## Steps

**1. Get the scripts** (on ORCD; the shared install from `docs/PHASE2_GUIDE.md` step 2 must already work)
```bash
cd ~/tinyML-project && git pull
```
Your capped run must be finished and pushed first: the script reads it to find the episodes to rerun, and stops
with `has N episodes, expected 10` if a condition is incomplete.

**2. Submit (one command)**
```bash
cd ~/tinyML-project && bash cluster/orcd/submit_nocap.sh <init>
```
For each condition it prints `rerunning tasks …` and submits one job (or says there is nothing to rerun). Do not use
`submit_share.sh` for this: it writes to the capped folders, finds every episode already done and runs nothing.
Person 4: submit `full_history` now (`bash cluster/orcd/submit_nocap.sh 3 full_history`) and the other two
conditions once their capped runs have finished.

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
- `TIMEOUT` in `sacct` → expected for conditions with more than 4 episodes. Submit that condition again; finished
  episodes are skipped: `bash cluster/orcd/submit_nocap.sh <init> <condition>`.
- `FAILED` within a few minutes → bad node or permissions, same as `docs/PHASE2_GUIDE.md` step 5.

**5. Share results**
```bash
cd ~/tinyML-project
git add logs/*_nocap_init<init>/episodes.shard*.jsonl
git commit -m "runs: no cap, init <init>"
git pull --rebase && git push
```

## How long it takes

An estimate, not a measurement (Person 1's init 0 rerun is the first). Each rerun starts the episode from its first
step, so it repeats the part before the old cap (typically under an hour), and then a reply may run past 32k tokens,
up to about an hour at 50–60 tokens per second. Expect 1–3 hours per episode. A job runs 4 episodes at once, so a
condition with up to 4 episodes takes one round, and one with 5–8 takes two and may need one resubmit. Your jobs run
one after another (per-user CPU limit): plan for roughly **6–12 hours per person**. Person 1 posts the stop time.

## Report

```bash
# capped (the Phase 2 runs)
python -m stagecompact.analysis.report logs/*_xhigh_init*/episodes.shard*.jsonl --expected-episodes 40 --out results/
# no cap: build the uncapped set, then report it
python scripts/nocap.py merge                      # writes logs/nocap_merged/<condition>.jsonl
python -m stagecompact.analysis.report logs/nocap_merged/*.jsonl --expected-episodes 40 --out results_nocap/
```
`merge` lists the reruns that are still missing and exits with an error while any are. At the hard stop, use
`python scripts/nocap.py merge --paired-only`: it keeps only episodes with an uncapped result in all three conditions;
pass that count as `--expected-episodes`. Each merged episode records where it came from in
`meta["nocap_source"]` (`rerun without cap` or `capped run, cap never reached`).

## Settings (for the report)

Identical to Phase 2 (xhigh effort, BF16 `Qwen3.8-27B-PEAR-LIBERO_only` on one H200, 4 workers, seed 0, context limit
260,096 tokens, 520 simulator steps per episode), except that a reply has no length cap of its own. State in the
report that the uncapped set reuses capped-run episodes in which the cap was never reached.

## For an agent helping a teammate

- You cannot reach ORCD yourself; give the person commands to paste and read what they paste back.
- Do not edit code or settings. `submit_nocap.sh` fixes `EFFORT`, `WORKERS`, `SEED` and `MAX_NEW=0` so all shares
  match, and picks the tasks itself.
- `PARTITION` and `EXCLUDE` may be set in front of the command, as with `submit_share.sh`.
