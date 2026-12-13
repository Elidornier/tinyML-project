# Person 3 uncapped runs — updated 2026-12-12

Scope: init 2, all 10 tasks under each of the three policies, seed 0. All 30 episodes are to be rerun with no per-reply cap (`MAX_NEW=0`); context remains 260,096 tokens, simulator budget 520 steps, xhigh effort, four workers, one H200 per job. Do not reuse the capped results for the remaining 16 episodes.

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
