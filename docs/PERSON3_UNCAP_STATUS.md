# Person 3 uncapped runs — updated 2026-12-13

Scope: init 2, all 10 tasks under each of the three policies, seed 0. All 30 episodes are to be rerun with no per-reply cap (`MAX_NEW=0`); context remains 260,096 tokens, simulator budget 520 steps, xhigh effort, four workers, one H200 per job. Do not reuse the capped results for the remaining 16 episodes.

## Final status: complete — 30/30 (December 13, 14:16 EST)

Final retry job 32953050 completed successfully at 14:16:46 EST after 1h05m18s. Its batch log confirms all four workers finished and verified their episode records. Missing tasks 0/1/6 were saved, and the existing task-7 record was preserved.

| Policy | Complete | Success | Other outcomes |
| --- | --- | --- | --- |
| full_history | 10/10 | 4/10 (40%) | 4 context_limit, 2 step_budget |
| stage_compaction | 10/10 | 3/10 (30%) | 6 step_budget, 1 unparseable |
| drop_reasoning | 10/10 | 0/10 (0%) | 7 step_budget, 3 unparseable |

Final raw records were pushed in 7f395ac. Verified locally with `scripts/nocap.py merge --inits 2` and an independent exact-ID check: each condition contains exactly task IDs 0–9, init 2, seed 0, with no duplicates, missing records, or capped-result substitution. These results describe Person 3's 10 matched tasks per policy, not all teammates' experiments. The historical queue/failure snapshots below are superseded by this completion status. The old node3000 crash root cause remains unresolved; the resumed jobs completed on node4100-c1 without the earlier aborts.

## Priority subset: complete (14/14)

These were the episodes that originally stopped at the 32,768-token reply cap. Logs are in `logs/<condition>_xhigh_nocap_init2/episodes.shard*.jsonl`.

| Policy | Tasks | Success | Other outcomes |
| --- | --- | --- | --- |
| full_history | 3,8,9 | 0/3 | 2 context_limit, 1 step_budget |
| stage_compaction | 2,3,4,5,8,9 | 1/6 | 4 step_budget, 1 unparseable |
| drop_reasoning | 2,3,4,5,7 | 0/5 | 3 step_budget, 2 unparseable |

The final stage-compaction episode (task 9) was completed by job 31539752 on node4100-c1. It ended at the 520-step budget after 56 rounds, not in success. The complete priority logs were pushed in commit f9fdf5b. This is a subset selected for prior failure, not the success rate of the full 30-episode experiment.

## Remaining subset: resubmitted (16 episodes)

Jobs 31541553, 31541556 and 31541558 all failed on node2433 during vLLM startup on December 8. Each server log reports `cudaGetDeviceCount()` error 802, `system not yet initialized`, followed by engine initialization failure. These are model-serving startup failures, not robot-task outcomes.

On December 9, resubmitted the same task lists into the same output directories, adding node2433 to the existing node3101 exclusion. No model, policy, simulator, context, generation, or worker settings were changed. No shared environment or node configuration was modified.

| Policy | Tasks | New job | Output directory |
| --- | --- | --- | --- |
| full_history | 0,1,2,4,5,6,7 | 32468059 | logs/full_history_xhigh_nocap_remaining_init2 |
| stage_compaction | 0,1,6,7 | 32468060 | logs/stage_compaction_xhigh_nocap_remaining_init2 |
| drop_reasoning | 0,1,6,8,9 | 32468061 | logs/drop_reasoning_xhigh_nocap_remaining_init2 |

Verified all three new jobs have no dependencies, exclude node[2433,3101], and have END/FAIL/TIME_LIMIT mail notifications. At the last check all were PENDING (Priority), with START_TIME N/A. Excluding the node is a workaround; it does not establish that the cluster fault has been repaired.

For the eventual full-init-2 analysis, combine the priority and remaining directories by `(condition, episode_id)` and require exactly 10 unique episodes per condition. The current `scripts/nocap.py merge` reads both directories (updated upstream by December 12) and must not substitute capped episodes for missing reruns. Resume each subset using its original task list and four-worker sharding so completed records stay in their original shard files.


## December 12 queue and CPU allocation update

All 16 remaining episodes were confirmed not started: the three jobs were PENDING (Priority), none had an assigned node, and their output directories contained zero episode JSONL files. The scheduler estimated December 13 starts at 13:30 (full history), 14:00 (stage compaction), and 15:30 (drop reasoning), all EST. These are changeable start estimates, not completion guarantees.

The partition QOS `mit_normal_gpu` reports per-user limits of `cpu=32,gres/gpu=2,mem=515G`. Each pending job requested 32 CPUs and 200G host RAM. Prior completed jobs reported TotalCPU of 20m44s over 1h28m, 1h02m15s over 4h55m, and 36m27s over 3h16m; 32 CPUs per job were therefore conservative requests.

Updated all three existing jobs in place to `CPUsPerTask=16 NumCPUs=16 MinCPUsNode=16`, verified by `scontrol`. Kept one H200, 200G host RAM, six-hour walltime, four evaluation workers, all model and evaluation settings, output folders, and excluded nodes unchanged. This permits up to two jobs within the measured per-user CPU/GPU/RAM limits; actual concurrency remains subject to cluster availability. CPU allocation differs from the earlier 32-CPU jobs and must be retained as run metadata; no throughput measurement under 16 CPUs is available yet.

No job was canceled or resubmitted. Verified all three original job IDs retain `SubmitTime=2026-12-09T22:34:10`, `EligibleTime=2026-12-09T22:34:10`, and `AccrueTime=2026-12-09T22:34:11`. Queue priority remained positive and estimated start times had not moved later at the check. Resource changes trigger scheduler reconsideration; retaining queue age does not guarantee an unchanged position or earlier start.


## December 13 results and final missing-episode retry

Verified 27 unique completed uncapped episodes for init 2 (seed 0), combining both rerun directories. The additional 13 completed records were pushed in b9edee2. No capped records were substituted.

| Policy | Complete | Success | Other outcomes | Missing tasks |
| --- | --- | --- | --- | --- |
| full_history | 10/10 | 4 | 4 context_limit, 2 step_budget | none |
| stage_compaction | 7/10 | 1 | 5 step_budget, 1 unparseable | 0,1,6 |
| drop_reasoning | 10/10 | 0 | 7 step_budget, 3 unparseable | none |

Jobs 32468059 (full history, 1h47m34s) and 32468061 (drop reasoning, 2h40m22s) completed on node4100-c1. Stage-compaction job 32468060 failed after 1h16m23s on node3000: workers 0/1/2 aborted with status 134 and no episode record. Their logs contain initialization warnings but no explanatory traceback. Worker 3 saved task 7's valid step-budget result, then logged ignored EGL_NOT_INITIALIZED exceptions during renderer cleanup. Those cleanup errors do not establish why the other three workers aborted. The exact native-crash cause remains unconfirmed.

Archived the four original worker logs on ORCD in `logs/diagnostics/job32468060/`. Native core dumps remain on ORCD and were not committed. No shared dependencies, simulator code, or model code were modified.

Submitted retry job 32953050 using the same original task list `0,1,6,7`, output directory, four workers, 16 CPUs, H200, 200G RAM, six-hour walltime, and uncapped settings. The existing task-7 record remains in shard 3 and will be skipped; only missing tasks 0/1/6 run. Added node3000 to the existing node2433/node3101 exclusion as a precaution, not a proven root-cause repair. Enabled `PYTHONFAULTHANDLER=1` to capture a Python stack on another native abort. Verified PENDING (Priority), no dependency, mail notifications configured, START_TIME N/A at the check.

Stage-compaction success is provisional until all 10 episodes are complete; do not compare its partial 7-episode rate against the other full 10-episode conditions.


### December 13, 13:13 EST follow-up

Retry 32953050 started at 13:11:28 EST on node4100-c1, confirmed RUNNING by both squeue and sacct. This node completed the full-history and drop-reasoning remainder jobs. The previous PENDING / START_TIME N/A snapshot is superseded. A rough completion estimate is 14:30–16:30 EST based on earlier episode runtimes, not a scheduler guarantee; the six-hour allocation ends around 19:11 if the job does not finish first.

Further crash diagnostics: Slurm reports FAILED rather than OUT_OF_MEMORY for 32468060, with batch MaxRSS 69,912,652K under its 200G host-memory request. This does not rule out every memory-related library/driver failure. The available eu-stack tool could read the core but unwound only one libc/libpthread frame per thread before callback failures, so no actionable native call site was recovered. The original crash cause remains unresolved. The partial stack output remains under logs/diagnostics/job32468060 on ORCD; full core dumps were not uploaded.
