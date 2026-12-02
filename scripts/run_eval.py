"""Run one condition on LIBERO-Long and append episodes to a JSONL log (resumable).

Mock model, CPU only (pipeline check, Person A/B):
    python scripts/run_eval.py --condition stage_compaction --client mock --tasks 0-9 --inits 0-2 \
        --out logs/mock_stage_compaction.jsonl --no-images

Real model behind an OpenAI-compatible server (Person C, later the BF16 runs):
    python scripts/run_eval.py --condition full_history --client openai \
        --base-url http://localhost:8000/v1 --model qwen3_8_27b --effort xhigh \
        --tasks 0-9 --inits 0-3 --out logs/full_history.jsonl
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stagecompact.context_policy import AssistantFormat, make_policy  # noqa: E402
from stagecompact.loop import DEFAULT_CONTEXT_LIMIT, LoopConfig, run_condition  # noqa: E402
from stagecompact.schema import read_episodes  # noqa: E402

# Fallback only: the real prompt is prompts/pear_libero_system.txt (PEAR's system_prompt.md with the LIBERO
# ENVIRONMENT section filled in and the {instruction} slot left for the task), used when the file exists.
PEAR_SYSTEM_PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompts" / "pear_libero_system.txt"
DEFAULT_SYSTEM_PROMPT = """You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

OBSERVATION: the state is {"arm": {"x","y","z" (cm), "roll","pitch","yaw" (rad)}, "gripper": {"width" (cm)}}, followed by the agent-view and wrist camera images.
ACTION: changes to apply, {"arm": {"x": dx, "y": dy, "z": dz, "roll": dr, "pitch": dp, "yaw": dyaw}, "gripper": {"width": dw}}; lengths in cm, angles in rad, 0 leaves a quantity as it is. Positive gripper width opens, negative closes.
RESPONSE FORMAT: End your response with exactly one fenced json block containing the action, and nothing after it."""


def rng(s: str):
    """"0-9", "9" or a comma list of either, e.g. "3,5,7-9"."""
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def check_shard(path: str, condition: str, expected: set[str], *, complete: bool) -> None:
    counts = Counter()
    if Path(path).exists():
        for ep in read_episodes(path):
            if ep.condition != condition:
                raise ValueError(f"{path} contains {ep.condition}, expected {condition}")
            counts[ep.episode_id] += 1
    duplicates = sorted(eid for eid, n in counts.items() if n > 1)
    extra = sorted(counts.keys() - expected)
    missing = sorted(expected - counts.keys()) if complete else []
    if duplicates or extra or missing:
        raise ValueError(f"{path}: duplicate IDs={duplicates}, unexpected IDs={extra}, missing IDs={missing}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["full_history", "drop_reasoning", "stage_compaction"])
    ap.add_argument("--client", default="mock", choices=["mock", "openai"])
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--inits", default="0-2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system-prompt-file")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="qwen3_8_27b")
    ap.add_argument("--effort", default=None, help="value for the chat-template effort kwarg")
    ap.add_argument("--effort-key", default="reasoning_effort",
                    help="PEAR's chat-template kwarg (confirmed); values: xhigh (template default), medium, low")
    ap.add_argument("--assistant-format", default="field", choices=["inline", "field"],
                    help="field (correct for PEAR's template): past reasoning goes in reasoning_content")
    ap.add_argument("--context-limit", type=int, default=DEFAULT_CONTEXT_LIMIT,
                    help="PEAR's max_model_len: 4096 prompt tokens + 256000 response tokens")
    ap.add_argument("--fallback-budget", type=int, default=200_000)
    ap.add_argument("--max-new-tokens", type=int, default=32_768,
                    help="cap per action reply (the final runs use 32768); 0 = none, as PEAR (a reply may use all "
                         "the context room left)")
    ap.add_argument("--step-budget", type=int, default=520)
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--mock-reasoning-tokens", type=int, default=3200)
    ap.add_argument("--mock-stuck-prob", type=float, default=0.02)
    ap.add_argument("--libero-root", default=os.environ.get("LIBERO_ROOT", "/content/LIBERO"))
    ap.add_argument("--shard", default="0/1",
                    help="i/N: run every N-th episode starting at i, so N processes can share one vLLM server. "
                         "Give each shard its own --out file; the report reads them all.")
    ap.add_argument("--require-complete-shard", action="store_true",
                    help="Fail if the output has duplicate, unexpected, or missing episodes for this shard.")
    a = ap.parse_args()

    episodes = [(t, i, a.seed) for t in rng(a.tasks) for i in rng(a.inits)]
    if not episodes:
        ap.error("--tasks and --inits must be nonempty ranges")
    si, sn = map(int, a.shard.split("/"))
    if not 0 <= si < sn:
        ap.error("--shard must use 0 <= i < N")
    episodes = episodes[si::sn]
    expected = {f"{t}-{i}-{seed}" for t, i, seed in episodes}
    if a.require_complete_shard:
        check_shard(a.out, a.condition, expected, complete=False)
    if not episodes:
        return

    from stagecompact.libero_env import EnvConfig, LiberoLongEnv, ScriptedPickPlace, setup_libero_config
    setup_libero_config(a.libero_root)

    if a.system_prompt_file:
        sys_prompt = Path(a.system_prompt_file).read_text()
    elif PEAR_SYSTEM_PROMPT_FILE.exists():
        sys_prompt = PEAR_SYSTEM_PROMPT_FILE.read_text()
    else:
        sys_prompt = DEFAULT_SYSTEM_PROMPT
    env_cfg = EnvConfig(include_images=not a.no_images, step_budget=a.step_budget)
    envs: dict = {}

    def make_env(task_id):
        if task_id not in envs:
            for e in envs.values():
                e.close()
            envs.clear()
            envs[task_id] = LiberoLongEnv(task_id, env_cfg)
            if a.client == "mock":
                ctl.env = envs[task_id]
        return envs[task_id]

    if a.client == "mock":
        from stagecompact.clients import MockClient
        ctl = ScriptedPickPlace(env=None)
        client = MockClient(controller=ctl, reasoning_tokens_mean=a.mock_reasoning_tokens,
                            reasoning_tokens_sd=a.mock_reasoning_tokens // 4, stuck_prob=a.mock_stuck_prob,
                            image_tokens=env_cfg.image_tokens,
                            judge=lambda i: envs and next(iter(envs.values())).stage_holds(
                                next(iter(envs.values())).stages()[i]))
    else:
        from stagecompact.clients import OpenAIClient
        ctk = {a.effort_key: a.effort} if a.effort else None
        client = OpenAIClient(a.base_url, a.model, max_tokens=a.max_new_tokens or a.context_limit, chat_template_kwargs=ctk)

    policy = make_policy(a.condition, fmt=AssistantFormat(mode=a.assistant_format))
    cfg = LoopConfig(context_limit=a.context_limit, fallback_budget=a.fallback_budget,
                     max_new_tokens=a.max_new_tokens or None, step_budget=a.step_budget, shadow=a.shadow)
    run_condition(make_env, client, policy, sys_prompt, episodes, a.out, cfg)
    if a.require_complete_shard:
        check_shard(a.out, a.condition, expected, complete=True)


if __name__ == "__main__":
    main()
