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
| **Pushes** | Partition/GRES names and env paths in `cluster/orcd/env.sh`; speeds under *Findings* | `prompts/pear_libero_system.txt` + fixes to every `CHECK` in the code | `logs/demo_stage_timelines.json`; fixes to `libero_env.py` if needed | Notes under *Findings* |

**Everyone, on day 1:** get an ORCD environment you can submit from. Either Person 1 installs into a group
directory everyone can read (then everyone sets `WORK_DIR` in `cluster/orcd/env.sh` to it), or each person runs
`bash cluster/orcd/setup.sh` themselves (it's mostly download time). Then everyone runs `check_node.sbatch` once.

### Gates (who says go)
- **Gate 1 → full history + drop reasoning.** Person 2's `CHECK` fixes are pushed, and Person 1 has one low-effort dev
  episode on ORCD with parsed actions and high `cached_tokens`. Person 1 posts "gate 1 open".
- **Gate 2 → stage compaction.** Person 3 confirms the oracle and pose executor, and Person 1 has one low-effort
  `stage_compaction` dev episode that compacts at least once. Person 1 posts "gate 2 open".

---

## Phase 2: final runs (everyone, same commands)

Each person owns **one initial state** across all 10 tasks, so each person runs 10 episodes per condition and 30 in total.
Together that's 40 paired episodes per condition, all with seed 0.

| Person | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `<init>` | 0 | 1 | 2 | 3 |

From the repo root on ORCD, after `git pull`:

```bash
# after gate 1
PARTITION=<partition> GRES=gpu:h200:1 bash cluster/orcd/submit_share.sh <init> full_history drop_reasoning
```
```bash
# after gate 2
PARTITION=<partition> GRES=gpu:h200:1 bash cluster/orcd/submit_share.sh <init> stage_compaction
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
python -m stagecompact.analysis.report logs/*_xhigh_init*/episodes.shard*.jsonl --out results/
```

---

## Things to confirm (`CHECK` in the code)
- [P2] Chat template: are past assistant `<think>` blocks kept? → `AssistantFormat(mode=...)` in `context_policy.py`.
  If the template strips them, full history over the chat API is really drop reasoning, so we must render prompts ourselves.
- [P2] Effort kwarg name and values → `EFFORT_KEY` in `serve_eval.sbatch` / `--effort-key` in `scripts/run_eval.py`.
- [P2] PEAR's LIBERO system prompt → `prompts/pear_libero_system.txt` (the job scripts pick it up automatically).
- [P2] Observation format (state text, cameras, image size) → `LiberoLongEnv.state_dict/observation`, `EnvConfig`.
- [P2] Action keys, units, rotation frame, gripper sign → `actions.ACTION_KEYS`, `EnvConfig.rot_frame`, `LiberoLongEnv.step`.
- [P2] Step budget per episode in PEAR's LIBERO harness → `LoopConfig.step_budget` / `--step-budget` (now 520 sim steps).
- [P3] Pose executor moves the EE by the commanded delta (± tolerance), and gripper open/close signs are right.
- [P3] The oracle's per-predicate checks agree with `_check_success` on demo replays.
- [P1] `cached_tokens` is reported and high (>90%) within a stage, which checks our prefix-cache accounting.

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
