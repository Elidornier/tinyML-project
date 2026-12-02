# Team runbook (4 people, ORCD + Colab Pro)

The work runs in two phases. **Phase 1:** each person does one prep job, in parallel. **Phase 2:** each person
submits the same final-run jobs for their own quarter of the episodes. We write the report together at the end.

Code: https://github.com/Elidornier/tinyML-project (private). Clone it on ORCD into `$HOME/tinyML-project`.
For Colab, put a copy in Drive at `My Drive/tinyML-project` (the notebooks read it from there).

---

## Phase 1: prep (in parallel, days 1–3)

| | Person 1: ORCD lead | Person 2: PEAR format | Person 3: simulator | Person 4: analysis |
|---|---|---|---|---|
| **Where** | ORCD (H100/H200) | Colab CPU (or laptop) | Colab CPU | Colab CPU |
| **Run** | `cluster/orcd/setup.sh`, `check_node.sbatch`, then low-effort dev runs (`cluster/orcd/README.md`) | `notebooks/B_prompt_format_and_tokens.ipynb` | `notebooks/A_simulator_and_stage_oracle.ipynb` | `notebooks/D_analysis_and_compute.ipynb`, then `report` on Person 3's mock logs |
| **Answers** | Does the model serve? Decode/prefill speed, `cached_tokens` within a stage, do real episodes parse and move the arm? | Chat template: is past `<think>` kept? Effort kwarg name. Real system prompt, state/action keys, gripper sign, step budget, tokens per image | Stages for all 10 tasks read right. Pose executor moves the EE as commanded. Oracle agrees with `_check_success` on demo replays. Stage-timing stats | Report pipeline works. Stuck/progressing rule tuned. GPU-hours estimate from Person 1's speeds |
| **Pushes** | Partition/GRES names and env paths in `cluster/orcd/env.sh`; speeds under *Findings* | `prompts/pear_libero_system.txt` + fixes to every `CHECK` in the code (done, see *Findings*) | `logs/demo_stage_timelines.json`; fixes to `libero_env.py` if needed | Notes under *Findings* |

**Everyone, on day 1:** get an ORCD environment you can submit from. Either Person 1 installs into a group
directory everyone can read (then everyone sets `WORK_DIR` in `cluster/orcd/env.sh` to it), or each person runs
`bash cluster/orcd/setup.sh` themselves (it's mostly download time). Then everyone runs `check_node.sbatch` once.

### Gates (who says go)
- **Gate 1 → full history + drop reasoning.** Person 3 validates the pose executor in LIBERO. Person 1 verifies
  reasoning preservation, parsed actions and `cached_tokens` on ORCD. Run a small xhigh BF16 pilot across several
  tasks to estimate time and memory before settling on the worker count. Person 1 posts "gate 1 open".
- **Gate 2 → stage compaction.** Person 3 confirms the oracle, and the xhigh BF16 pilot compacts at least once
  with a usable note and continues to the next action. Person 1 posts "gate 2 open".

---

## Phase 2: final runs (everyone, same commands)

**24-hour deadline (2026-12-01): follow `docs/PHASE2_GUIDE.md`.** It uses Person 1's shared install, so no setup.

**Rerun without the per-reply cap (proposed 2026-12-02): `docs/NOCAP_RERUN.md`.** Same episodes, new log folders
(`logs/*_xhigh_nocap_init<init>/`), submitted with `cluster/orcd/submit_nocap.sh`. Check with Person 1 before submitting.

Each person owns **one initial state** across all 10 tasks, so each person runs 10 episodes per condition and 30 in total.
Together that's 40 paired episodes per condition, all with seed 0.

| Person | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `<init>` | 0 | 1 | 2 | 3 |

From the repo root on ORCD, use the same agreed commit, model revision and serving settings. Use fresh log
directories for a new configuration. Resume only with the same configuration and worker count.

```bash
# after gate 1
bash cluster/orcd/submit_share.sh <init> full_history drop_reasoning
```
```bash
# after gate 2
bash cluster/orcd/submit_share.sh <init> stage_compaction
```

That is three one-GPU jobs per person, each running 10 episodes, 4 at a time. They take a few hours each; the
proposal's estimate works out to roughly 3–5 GPU-hours per person. If a job is preempted or times out, run the
same command again and finished episodes are skipped.
Watch with `squeue --me`; logs are in `logs/<condition>_xhigh_init<init>/`.

When your jobs finish, share the episode logs. They are the only files under `logs/` that git tracks, and each
person writes different files, so there are no conflicts:

```bash
git add logs/*_init<init>/episodes.shard*.jsonl && git commit -m "runs: init <init>" && git pull --rebase && git push
```

Results for the report (anyone, once all four have pushed):

```bash
python -m stagecompact.analysis.report logs/*_xhigh_init*/episodes.shard*.jsonl --expected-episodes 40 --out results/
```

Final timing runs have shadow mode disabled. Run shadow planning and judging separately as described in
`cluster/orcd/README.md`. Progress notes remain part of the stage compaction timing and token totals.

---

## Things to confirm (`CHECK` in the code)
- [x] [P2] Chat template: past reasoning is kept, but only from `message["reasoning_content"]` with `preserve_thinking`
  true or unset. `AssistantFormat` now defaults to `mode="field"`. Inline `<think>` in the content is wrong for this
  template (the turn gets two think blocks).
- [x] [P2] Effort kwarg: `reasoning_effort`, values `xhigh` (template default), `medium`, `low`. Any other value raises.
- [x] [P2] PEAR's LIBERO system prompt → `prompts/pear_libero_system.txt`. The task goes in its `## TASK` section, not in
  the first user turn.
- [x] [P2] Observation format → state JSON, blank line, reminder sentence; then `[agentview]` + frame, `[wrist]` + frame.
  Frames are 512×512 and rotated 180°, so "left"/"right" in the instruction are swapped.
- [x] [P2] Action keys `{"arm": {x,y,z,roll,pitch,yaw}, "gripper": {width}}`, cm / rad, robot **base** frame. Angles are
  added to the current roll/pitch/yaw. Width > 0 opens fully, < 0 closes fully, 0 holds. Anything that is not exactly
  this schema is a parse failure.
- [x] [P2] Step budget: 520 native steps per episode for `libero_10`, at most 100 per action.
- [x] [P3] Pose executor moves the EE by the commanded delta (± tolerance), and gripper open/close signs are right.
  **The executor is now PEAR's own `MotionController` (`stagecompact/pear_controller.py`). Validated on task 0/init 0: all 8
  pose/gripper probes passed. See the 2026-11-30 Person 3 findings below.**
- [x] [P3] The oracle's per-predicate checks agree with `_check_success` on demo replays.
- [x] [P1] `cached_tokens` is reported and high (>90%) within a stage, which checks our prefix-cache accounting.
  Probe on an H200: a follow-up turn has 96.1% of the previous prompt + output cached (see *Findings*, 2026-11-30).
  Still to see on real episodes: the gate check reports it per episode.
- [x] [P1] **New, before gate 1:** run `python scripts/check_server_prompt.py --base-url ... --model qwen3_8_27b` on the
  live server. It checks that vLLM passes `reasoning_content` on past assistant turns into the template. If it prints
  PROBLEM, full history is silently drop reasoning. **OK on ORCD: +2001 tokens, KEPT** (`probe.sbatch` runs it).

## Risks found while building
1. **The 4-bit checkpoint is not the LIBERO-only model.** `Qwen3.8-27B-PEAR-NVFP4` is the *final* PEAR model.
   With ORCD we don't need it: develop directly on the BF16 LIBERO-only model at low effort. The proposal's §4.4 can drop it.
2. **Statistical power.** With 30 episodes, about 5 context-limit failures get rescued, and even 5:0 gives exact McNemar
   p = 0.0625. That's why we run 40 episodes and lead with the episode-by-episode table.
3. **In-stage fallback can fire every round** if a stage runs long enough that even reasoning-free history exceeds B.
   Then the prefix cache misses every round. It's logged; if it shows up on real runs, also drop old images in the fallback.
4. **Chat template may strip past reasoning** (first `CHECK` item). If we miss this, the full-history baseline is wrong.

## Findings
_(fill in as you go: date, who, what)_

### 2026-11-29, Person 2 (PEAR format). Sources: tokenizer/processor of `mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only`; `github.com/mit-han-lab/pear` @ `b941485`

**Chat template**
- Past reasoning is rendered as `<think>\n{r}\n</think>\n\n{action}` only when it is sent in `reasoning_content`.
  `preserve_thinking=false` strips it from every turn before the last user message.
- A past turn sent without `reasoning_content` renders an empty `<think>\n\n</think>\n\n` before the action. That is
  what drop reasoning and the in-stage fallback now produce (about 4 tokens per turn).
- `reasoning_effort`: `xhigh` and `low` each put one sentence at the top of the system message; `medium` adds nothing.
- PEAR's client always sends `enable_thinking=True, preserve_thinking=True`. `OpenAIClient` now does the same.

**Tokens (measured with the real processor)**
- 512×512 frame: 258 tokens (256 + 2 markers). 256×256 would be 66. `EnvConfig.image_tokens = 258`.
- One user turn (state + reminder + 2 labelled frames): 609 tokens, of which 93 are text.
- System prompt with the LIBERO section: 369 tokens before the task text.

**Harness facts (`pear/envs/libero/env.py`, `controller.py`, `pear/envs/tool.py`, `pear/agent_loop/`)**
- Context: `max_model_len` 260096 = 4096 prompt + 256000 response tokens. `MAX_LEN` and `--context-limit` now default to it.
- Sampling: temperature 1, top_p 0.95, top_k −1, repetition_penalty 1 (we had top_k 20).
- Reset: 10 no-op steps with the gripper open; scene seed 7 (we still pass our own seed; the init state is set explicitly).
- Success: the simulator ends the episode and the action earned a reward.
- Server: PEAR serves with `reasoning_parser: qwen3`. Our parser also handles reasoning left inline, so either works.

**Offline context model, 2-stage task, boundary at the midpoint (peak context in tokens; limit 260,096)**

| rounds | effort | full history | drop reasoning | stage compaction |
|---|---|---|---|---|
| 20 | xhigh | 77,057 | 16,257 | 42,584 |
| 40 | xhigh | 153,777 | 28,977 | 80,944 |
| 70 | xhigh | 268,857 (over) | 48,057 | 138,484 |
| 70 | low | 105,057 | 45,717 | 54,244 |

Full history at xhigh (3,200 reasoning tokens per round, the paper's figure) crosses the limit at about 68 rounds.
With 520 native steps and up to 100 per action, an episode needs actions of under 8 steps on average to get there.
Person 1's dev runs will show how many rounds real episodes take.

**Open**
- `libero_env.py` was rewritten around PEAR's controller without a simulator on hand (see the P3 item above).
- `ScriptedPickPlace` (mock runs only) now converts its deltas to the base frame; also untested in the simulator.
- Notebook B still says 256×256 and `IMG_TOK = 256`; use 512 and 258 if you rerun it.

### 2026-11-30, Person 1 (ORCD). Install under `/home/jxl26/orcd/pool/pear`; probe job 31114511

**Cluster**
- Partition `mit_normal_gpu` (6 h limit, not preempted), GPU `gpu:h200:1`. These are now the defaults of
  `submit_share.sh` and `dev_runs.sh`. Fallback: `mit_preemptable` (2 days, preemptible; our runs resume).
- Node check: H200 141 GB, driver 595.112 (CUDA 13.2), vLLM 0.28.0, torch 2.13.0+cu130. LIBERO task 0 loads, its
  two stages read right, both cameras render.
- There is a per-user CPU cap on `mit_normal_gpu` (a second job waited with `QOSMaxCpuPerUserLimit` while one 32-core
  eval job ran). Expect your three Phase 2 jobs to run one after another, not side by side.
- **node3101 has a broken GPU** (2026-12-01: vLLM dies within a minute, `cudaGetDeviceCount()` error 919). `submit_share.sh`
  and `dev_runs.sh` now keep off it (`EXCLUDE`, comma-separated; add any other node that fails the same way).

**Setup fixes (all in `cluster/orcd/`; a fresh `setup.sh` gets them)**
- PEAR's `libero_run` target needs a GPU and also builds the training env; `setup.sh` now installs `server` + `libero`.
- `vllm serve` rejects two of PEAR's server flags (`--prefix-cache-retention-interval`, `--no-enable-extensible-kv-cache`;
  they belong to PEAR's launcher). Left out; caching still works (below).
- vLLM's FlashInfer sampler compiles a kernel at first start. It needs PEAR's `scripts/gpu_process_variables.sh`
  (CUDA toolkit from the server env) and gcc 12's `libstdc++` on `LD_LIBRARY_PATH`. `env.sh` does both.

**Server probe** (`cluster/orcd/probe.sbatch`, max length 260,096, text only)

| | |
|---|---|
| Past reasoning reaches the prompt (`check_server_prompt.py`) | OK: +2001 tokens via `reasoning_content` |
| Model load (every job start) | 650 s |
| GPU memory with the server up | 130 GB of 141 GB |
| KV cache | 1,204,290 tokens = 4.63 contexts of 260,096: 4 workers fit even if all hit the limit |
| Prefill, cold | 11.5k tok/s at 9k tokens, 10.5k at 37k, 7.7k at 146k |
| Prefill, warm repeat | 93.4% / 98.2% / 99.6% cached (0.09–0.39 s) |
| Decode | 66.3 tok/s for 1 stream; 62.9 each, 215 total for 4 streams |
| Follow-up turn (reasoning written back as the loop does) | 96.1% of the previous prompt + output cached |

**Rough time per final-run job, for Person 4's estimate (replace with the pilot's numbers once they're in):** at
xhigh (~3,200 generated tokens a round) and ~54 tok/s per stream with 4 workers, a round takes about a minute, so a
40-round episode is ~40 min. 10 episodes on 4 workers is 3 waves: ~2–2.5 h per job plus the 11-minute load, so about
2.5 GPU-hours per condition and ~7.5 per person. Episodes over ~110 rounds would not finish a wave inside the 6 h limit;
the job then needs a resubmit (it resumes). **Superseded by the pilot below: time depends on stuck episodes.**

### 2026-12-01, Person 1: xhigh pilot (tasks 0–3, init 0, 4 workers; jobs 31121064, 31121065)

| condition | task 0 | task 1 | task 2 | task 3 | job time |
|---|---|---|---|---|---|
| full_history | success, 23 steps, 4 min | success, 26 steps, 4 min | unparseable, 13 steps, 40 min | unparseable, 34 steps, 37 min | 44 min |
| stage_compaction | success, 22 steps, 12 min | step budget, 64 steps, 91 min | unparseable, 12 steps, 27 min | unparseable, 49 steps, 98 min | 1 h 41 min |

- Parsing, arm motion (20–53 cm per episode) and the in-stage cache (87–97% hit) all work on real episodes.
  Compaction happened on tasks 0 and 2 with good notes, and the model kept acting after it.
- **Reasoning length:** usually 100–600 tokens a step (5–10 s). When the model is stuck it grows step after step until
  the cap (task 2: 7.7k → 11.5k → 15k → 22.7k → 23.9k → 32.8k). Episode time is set almost entirely by these runs.
- **All four `unparseable` episodes ended on our 32,768-token cap per reply**: the reply was all reasoning, no action.
  PEAR has no cap per reply (`pear/agent_loop/agent_loop.py`: "A turn may use all of the episode's remaining budget"),
  only a 256k-token episode budget; a reply with no valid action ends the episode there too.
  **Decision (2026-12-01, 24 h left for the runs): the final runs keep the 32,768 cap** (`MAX_NEW` in `serve_eval.sbatch`),
  so every job finishes in predictable time. It is the same for all three conditions; report it as a deviation from
  PEAR. `MAX_NEW=0` removes it (`LoopConfig.max_new_tokens=None`); a reply cut off by the context counts as `context_limit`.
- **stage_compaction task 1 never compacted:** stage 1 finished at step 12 but the note came back `invalid` (an action
  or empty), so the episode ran as full history. **Fixed:** an invalid or cut-off note is asked again (3 attempts, new
  seeds), `note_max_tokens` 2048 → 8192. If all attempts fail, the stage keeps its history as before. The gate check
  now names this case.
- **Gates:** no time for a second pilot. Phase 2 starts now on this commit (`docs/PHASE2_GUIDE.md`); Person 1 runs the
  gate check on the first finished final-run episodes.

### 2026-11-30, Person 3 (simulator and stage oracle)

Validated on Apple Silicon macOS, Python 3.11.1, robosuite 1.4.1, MuJoCo 3.2.3,
NumPy 1.26.4. LIBERO source `8f1084e3132a39270c3a13ebe37270a43ece2a01`.
Commands and interpretation: `docs/PERSON3.md`; measured evidence: `logs/person3/`.

- **All 10 task inventories checked** against LIBERO's parsed goals. Fixed ambiguous
  left/right plate and moka-pot names, applied the same visual-side convention as
  the task instruction, and put the bowl-in-drawer stage before closing the drawer.
- **8/8 pose/gripper checks passed**, task 0/init 0/seed 0. Full 3D positional errors
  for x +5 cm, y -3 cm, z +5 cm, yaw +0.3 rad were 0.384, 0.624, 0.922, 0.403 mm;
  rotation errors 0.0101, 0.0006, 0.0038, 0.0055 rad. Closing changed the gap from
  7.82 to 0.40 cm; reopening from 0.31 to 7.60 cm. Hold checks also passed.
  Camera checks produced both labelled 512×512 PNG observations.
- **Recorded-state oracle validation: 100/100 demos, 26,538 sampled states,
  zero disagreements** between the conjunction of goal predicates and `_check_success`.
  The saved scene XML is restored and asset paths are localized. Source dataset
  revision and the exact ten demos per task are in `dataset_manifest.json`.
- **Initial free-running native-action replay (before the follow-up fix): 81/100 successes**, 26,758 checked states,
  zero oracle disagreements. This diagnostic remains below 100% on the local
  simulator; it does not establish deterministic action replay on ORCD. Use the
  recorded-state trajectories for the reference stage timings.
- **Book motion phases fixed using contact checks.** The demonstrated grasp is about
  10.6 cm from the book centre; the old 6/10 cm cutoffs missed reach/grasp. Reach,
  grasp/lift, transport and placement now have distinct completion times. Release
  requires no gripper contact; it is unobserved before LIBERO reports success in
  all ten book demos, and remains `null` rather than being invented at success.
- Fixed `numpy.bool_` values that crashed JSON logging in the single-goal shadow
  run. Fixed the mock controller's repeated-close loop when a wide held object kept
  the gap above 6 cm. Goals already true at reset (the stove in task 8) are marked
  initially done without generating a progress note or compaction.

**Mock pipeline (CPU simulator, synthetic model output; not PEAR results):**

| Condition | Episodes | Outcomes | Compactions | Fallbacks |
|---|---:|---|---:|---:|
| full_history | 30 | {'context_limit': 29, 'success': 1} | 0 | 0 |
| drop_reasoning | 30 | {'step_budget': 28, 'success': 2} | 0 | 0 |
| stage_compaction | 30 | {'step_budget': 28, 'success': 2} | 11 | 93 |

All 90 episode IDs are present exactly once; no error/unparseable outcomes. The
report pipeline is exercised under `logs/person3/mock_report/`. The nine book
smoke episodes were rerun after the contact-oracle fix; all other task episodes
use the same final simulator behavior. The 43-test suite passed.

**Recorded-state timing (mean first-true time / success time; per-task n=10):**

| Task | Stage fractions in inventory order |
|---:|---|
| 0 | 0.514, 1.000 |
| 1 | 0.546, 1.000 |
| 2 | 0.351, 1.000 |
| 3 | 0.618, 1.000 |
| 4 | 0.462, 1.000 |
| 5 | 0.349, 0.427, 0.820, 1.000, unobserved |
| 6 | 0.505, 1.000 |
| 7 | 0.495, 1.000 |
| 8 | 1.000, 0.470, 0.000 |
| 9 | 0.584, 1.000 |

Fractions are completion times, not exclusive durations; complete per-step truth,
actual boundary order and segment fractions are in `logs/demo_stage_timelines.json`.
Motion phases are contact/geometry heuristics; goal predicates reuse LIBERO's evaluator.

**Final runs remain pending.** No ORCD job or model inference was launched. Person 3
owns init **2** once Person 1 opens the relevant gates. Local P3 validation does not
open gate 1 or gate 2 and does not replace the xhigh BF16 pilot.


### 2026-11-30, Person 3 follow-up: why 19 native-action replays failed

The official source has terminal reward/done labels for all 100 sampled episodes,
and the recorded-state check independently reaches the official goal in all 100.
These are human teleoperation demonstrations; no learned policy is used in replay.

**Confirmed initialization bug:** restoring qpos/qvel did not update the OSC's cached
pose or position/orientation targets. The pre-replay cached tool pose was centimetres
away from the restored pose. `restore_demo_controller` now forces an update and
resets its goals immediately after the initial state is restored. Recorded actions
are unchanged; no intermediate recorded state is forced in action mode.

**Version compatibility also matters:** keeping robosuite at 1.4.1 and applying the
same code fix in both MuJoCo versions gave the following measured results:

| Replay configuration | Successful sampled episodes |
|---|---:|
| Previous reset, MuJoCo 3.2.3 | 81/100 |
| Corrected controller initialization, MuJoCo 3.2.3 | 90/100 |
| Corrected controller initialization, MuJoCo 2.3.7 | 99/100 |

All 19 originally failing cases passed through the actual corrected
`demo_stage_timeline(..., replay_mode="actions")` API in the 2.3.7 environment.
The full 100-episode comparison also checks for regressions in previously successful
cases. The latest counts and each original failure's outcome are recorded in
`logs/person3/replay_followup_summary.json`; complete comparisons are alongside it.

The saved state also omits Panda's incremental gripper command. An explicit-open
ablation is retained separately (99/100 on MuJoCo 2.3.7; 88/100 on 3.2.3). Since
finger position does not prove the actuator's previous command, the default keeps
the environment's reset command rather than guessing. This setting is identical for
every episode; no case-specific recovery actions or resynchronization are used.

`requirements-demo-replay.txt` pins a separate MuJoCo 2.3.7 environment for this
historical-data check; the PEAR evaluation environment retains its existing settings.
This demonstrates a replay compatibility issue, not a defect in the learning model
or proof that MuJoCo's newer physics is incorrect. The dataset metadata does not
identify the exact original MuJoCo build. The exact recorded trajectory need not be
bitwise identical even when its goal is reached.

`diagnose_replay.py` reproduces the initialization comparisons. The downloader now
also retains available reward/done arrays for provenance. All 46 tests pass, including
a regression that verifies action replay only restores the first state and forwards
the recorded actions unchanged. ORCD model experiments remain pending.

The full corrected 2.3.7 run still has one failure: task 9/demo_0. It was successful
in the old 3.2.3 run, so the 19-case recovery is not a claim that every sampled demo
is now reliable. All 100 must be considered together: the current result is 99/100.
The remaining replay places the mug inside but fails the microwave-door close goal.
An explicit-open gripper command recovers demo_0 but makes demo_7 fail instead; that
ablation also scores 99/100. We do not choose initialization separately per demo.
