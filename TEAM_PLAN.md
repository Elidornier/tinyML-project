# Pre-compute work plan (4 people, Colab Pro)

Everything here runs **before** we know our H100 allocation. Goal: when GPUs arrive, the only
thing left is pressing "run" on the three BF16 conditions.

## Getting the code into Colab
Put this folder in a shared Google Drive folder, and have each person add a shortcut to it at
`My Drive/tinyML-project` (or push it to a private GitHub repo and change `REPO` in the first cell of each notebook).
Logs go to `tinyML-project/logs/`, so everyone sees everyone's results.

## Assignments

| Who | Notebook | Runtime | What it answers | Blocks |
|---|---|---|---|---|
| **A**: simulator + stage oracle | `notebooks/A_simulator_and_stage_oracle.ipynb` | CPU | Does LIBERO run on Colab? Are the stages right for all 10 tasks? Does an action move the arm the way we think? When does each sub-goal complete in human demos? | C's real episodes, all runs |
| **B**: prompt format + tokens | `notebooks/B_prompt_format_and_tokens.ipynb` | CPU | Does PEAR's chat template keep past `<think>`? What is the effort kwarg called? Tokens per image? PEAR's real system prompt, action keys, step budget | A's state/action format, C's dev runs |
| **C**: model serving + dev runs | `cluster/orcd/` (see its README) | **ORCD H100/H200** | Install PEAR's stack and weights on ORCD, serve the BF16 LIBERO-only model, measure throughput and prefix-cache hits, run real low-effort episodes through our loop (= plan Step 1). The Colab notebook C is now only a backup | D's compute estimate, all final runs |
| **D**: analysis + compute | `notebooks/D_analysis_and_compute.ipynb` | CPU | Report pipeline, stuck/progressing rule, power at n=30 vs 40, GPU-hours for the real study | the paper's results section |

**Order:** B starts the PEAR-repo reading right away, since A and C need what B finds. A and D can start at the
same time. C starts `cluster/orcd/setup.sh` on day 1, because the installer and the 54 GB download are the slowest
part. C runs dev episodes once B has the system prompt and effort kwarg.

**With ORCD, plan Step 2 can start early.** Once the dev episodes look right, C submits the full-history xhigh job
(`cluster/orcd/README.md`) while A, B and D finish their parts. Drop reasoning only needs a flag, so it can go
in the same day. Stage compaction follows once A has confirmed the stage oracle.

## Things to confirm (`CHECK` in the code)
Owner in brackets. Write answers under *Findings* and fix the code.
- [B] Chat template: are past assistant `<think>` blocks kept? → `AssistantFormat(mode=...)` in `context_policy.py`.
  If the template strips them, full history over the chat API is really drop reasoning, so we must render prompts ourselves.
- [B] Effort kwarg name and values → `--effort-key` / `--effort` in `scripts/run_eval.py`.
- [B] PEAR's LIBERO system prompt → `prompts/pear_libero_system.txt`, passed with `--system-prompt-file`.
- [B] Observation format (state text, cameras, image size) → `LiberoLongEnv.state_dict/observation`, `EnvConfig`.
- [B] Action keys, units, rotation frame, gripper sign → `actions.ACTION_KEYS`, `EnvConfig.rot_frame`, `LiberoLongEnv.step`.
- [B] Step budget per episode in PEAR's LIBERO harness → `LoopConfig.step_budget` (now 520 sim steps).
- [A] Pose executor moves the EE by the commanded delta (± tolerance), and gripper open/close signs are right.
- [A] The oracle's per-predicate checks agree with `_check_success` on demo replays.
- [C] `cached_tokens` is reported and high (>90%) within a stage, which checks our prefix-cache accounting.

## Risks found while building
1. **The 4-bit checkpoint is not the LIBERO-only model.** `Qwen3.8-27B-PEAR-NVFP4` is the *final* PEAR model.
   With ORCD we don't need it: develop directly on the BF16 LIBERO-only model at low effort on one H100/H200.
   This also removes the 4-bit-vs-BF16 mismatch the proposal worried about, so the proposal's §4.4 can be updated.
2. **Statistical power at n=30.** With 30 episodes, about 5 context-limit failures get rescued. Even 5:0 gives exact McNemar
   p = 0.0625, so it is not significant. With 40 episodes (~7 rescued) we need ≥ 7:0. We should **use 40 episodes** and
   lead with the episode-by-episode table.
3. **In-stage fallback can fire every round.** If a stage keeps going until observations *without* reasoning exceed B,
   the fallback strips reasoning every round and misses the prefix cache each time (seen in synthetic runs). Log it.
   If it happens on real runs, also drop old images in the fallback.
4. **Chat template may strip past reasoning** (see the CHECK list above). If we miss this, the full-history baseline is wrong.

## Findings
_(fill in as you go: date, who, what)_
