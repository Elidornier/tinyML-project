# Person 3: simulator validation

Person 3 in `TEAM_PLAN.md` owns notebook **A**, the simulator/oracle prep, and initial
state **2** in the gated final ORCD runs. Notebook C belongs to model serving.

## Run locally or on a CPU Colab runtime

Use Python 3.11 and a fresh virtual environment. The pinned MuJoCo version avoids
incompatibilities between robosuite 1.4.1 and current MuJoCo releases.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-simulator.txt
git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
.venv/bin/python -m pytest -q tests

# Selects demos 0–9 per task and fetches actions/states using HTTP ranges.
# It copies scene XML metadata, skips camera images, and records the source revision.
# The destination must be fresh; the subset is around 23 MB compressed.
.venv/bin/python scripts/download_demo_subset.py --out ../demo-subset --demos-per-task 10

# All 10 tasks; 8 pose/gripper checks; 100 demos; 90 mock episodes.
.venv/bin/python scripts/validate_simulator.py \
  --libero-root ../LIBERO --datasets-dir ../demo-subset \
  --out logs/person3 --demos-per-task 10

.venv/bin/python -m stagecompact.analysis.report logs/person3/mock_*.jsonl \
  --out logs/person3/mock_report
```

The script inserts the LIBERO source directory into `sys.path` and writes its
configuration under the output directory. Text-only simulator checks disable camera
observations and the offscreen renderer. On Linux, image-enabled runs use EGL; on
macOS the setup preserves the native graphics backend.

## Interpret the measurements

- `stage_inventory.json`: actual LIBERO goal predicates and model-facing stages for
  each task. The loader also checks that our BDDL parser matches LIBERO's parsed goals.
  Named initial regions distinguish left/right plates and moka pots. Stage text and
  task instructions use the same image-side convention. Closing a container is listed
  after putting its contents inside, even if BDDL conjunction order is reversed.
  Book reach/grasp phases use gripper contacts as well as geometry: the demonstrated
  grasp is about 10.6 cm from the book's centre, beyond the old 6/10 cm cutoffs.
  Release requires no gripper contact, preventing a held book from counting as released.
- `pose_executor_checks.json`: unrounded robot-base coordinates, full translation
  error, geodesic rotation error, native step counts, executor outcomes, and assertions.
  Arm probes reset independently. Gripper close/open/hold probes follow a lift.
  Position tolerance is 1 cm; rotation tolerance is 0.05 rad. This is a free-space
  sanity check at task 0/init 0, not a workspace-wide guarantee.
- `demo_stage_timelines.json`: initial state **0** and each subsequent sampled state,
  current predicate truth, motion-phase truth, tracker completions/reopenings,
  compaction boundaries, first-true times, and segment durations/fractions. Zero is
  preserved as a real completion time; missing stages are `null`.
- `validation_summary.json`: simulator versions, LIBERO commit, coverage, oracle
  mismatches, replay success, and mean per-task stage completion fractions. Oracle
  agreement and replay success are separate counts. The oracle shares LIBERO's
  predicate evaluator; the comparison validates goal parsing and integration rather
  than independently proving LIBERO's geometric predicate definitions.
- `mock_*.jsonl`: three conditions × 10 tasks × 3 initial states, with mock reasoning
  and notes and a privileged scripted controller. These are pipeline diagnostics.
  Token counts, success rates, and context-limit outcomes are **not PEAR results**.
  The controller is a basic pick/place routine and does not solve articulated tasks.

The default demo mode restores the recorded simulator states with each demonstration's
saved scene XML. This tests the oracle on the demonstrated trajectory without allowing
physics replay drift to change the trajectory. State indices refer to the recorded
pre-action state sequence, which can omit the final post-action state.

To measure free-running action replay separately, use a **different output directory**:

```bash
.venv/bin/python scripts/validate_simulator.py \
  --libero-root ../LIBERO --datasets-dir ../demo-subset \
  --out logs/person3-actions --sections demos --replay-mode actions
```

Action replay restores the saved scene XML and initial state, then executes native
demonstration actions. Differences between MuJoCo versions and simulator hidden state
can still change outcomes. A failed replay with zero oracle mismatches is a replay
failure, not an oracle disagreement. Investigate failures before using replay-derived
timing as the reference trajectory. The CLI exits nonzero if a requested pose check
fails, any requested demo fails, or oracle disagreement is observed.

`--sections stages pose`, `--sections demos`, and `--sections smoke` can run separately.
Use fresh output directories when changing a configuration; resume mock logs only with
the same code, seed, and initial-state count.

## Hand off and final ORCD share

Share the timeline JSON, pose measurements, inventory, validation summary, and mock
logs/report with the team. `TEAM_PLAN.md` records the actual measurements and remaining
limitations. Mock logs use shadow mode and must stay separate from final experiment logs.

After Person 1 opens gate 1, Person 3's final-run command is:

```bash
bash cluster/orcd/submit_share.sh 2 full_history drop_reasoning
```

After gate 2:

```bash
bash cluster/orcd/submit_share.sh 2 stage_compaction
```

These require ORCD access, the team's common revision and serving settings, and the
model-serving checks owned by Person 1. CPU validation does not open either global gate.

## Follow-up: diagnosing native-action replay failures

The original 81/100 result predates a replay-initialization fix. Restoring MuJoCo's
flattened state does **not** restore the OSC controller's cached pose or its position
and orientation targets. Before replay, we now force a controller update and reset
its targets to the restored robot pose. This is done once, before the first action;
recorded states are never forced during subsequent action replay.

Panda's incremental gripper command is also absent from the saved state. The default
leaves that unknown command at the environment's reset value. An explicit
`--initial-gripper-command 1` can test a fully open starting command, but physical
finger positions alone do not prove the exact previous actuator command. The follow-up
records both settings separately instead of silently guessing or mixing them per demo.

For historical demonstration replay, use a separate MuJoCo 2.3.7 environment:

```bash
python3.11 -m venv .venv-replay
.venv-replay/bin/python -m pip install -r requirements-demo-replay.txt
.venv-replay/bin/python scripts/validate_simulator.py \
  --libero-root ../LIBERO --datasets-dir ../demo-subset \
  --sections demos --replay-mode actions --out logs/person3-replay-fixed
```

The PEAR evaluation environment keeps its existing simulator settings. A change in
MuJoCo version is a separately measured replay-compatibility experiment, not evidence
that MuJoCo itself is broken. The exact MuJoCo version used when the original dataset
was collected is not recorded in the downloaded subset metadata.

The reproducible comparison script runs the old reset, the controller fix, and an
explicit open-gripper initialization against identical recorded native actions:

```bash
.venv-replay/bin/python scripts/diagnose_replay.py \
  --libero-root ../LIBERO --datasets-dir ../demo-subset \
  --cases-json logs/person3/replay_original_failures.json \
  --out logs/person3/replay_comparison.json
```

Omit `--cases-json` to compare all 100 sampled demos. Run the same command from the
MuJoCo 3.2.3 environment for the version comparison. Each JSON record includes the
cached-pose offset before synchronization, first and maximum trajectory discrepancy,
first success step, and predicate/success disagreements. `qpos` discrepancies combine
joint angles and object coordinates, so their norm is a diagnostic value, not a
physical distance in metres. Per-case snapshots and measured counts are in the
follow-up JSON artifacts under `logs/person3/`.

All 100 source episodes have terminal `reward=1` and `done=1`. These labels are also
written by the official conversion script, so they are not an independent geometric
check. The previous 100/100 recorded-state check provides the separate geometric
check. The source collection script retains successful human teleoperation episodes;
this replay exercise never invokes PEAR or another learned policy.

Measured follow-up results on this Mac (robosuite 1.4.1 throughout):

| Initialization | MuJoCo | Successes / 100 sampled demos |
|---|---|---:|
| Previous controller reset | 3.2.3 | 81 |
| Synchronized controller, reset gripper command unchanged | 3.2.3 | 90 |
| Synchronized controller, reset gripper command unchanged | 2.3.7 | 99 |

All original 19 failures recovered in the last configuration, but task 9/demo_0 is a
new failure. The cup is inside the microwave while its door remains outside the close
predicate's threshold. Explicitly initializing the gripper fully open recovers demo_0
but loses demo_7 (still 99/100). We retain one uniform setting across all demos and
report the unresolved replay. Recorded-state oracle validation remains 100/100.
