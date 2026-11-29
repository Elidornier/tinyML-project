"""Our own agent loop (the 'small loop of our own' fallback from Sec. 5 of the proposal).

Drives: env (LIBERO or a fake) <-> client (vLLM or mock) through a context policy, with the
simulator stage tracker, optional shadow mode, prefix-cache accounting and JSONL logging.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from .actions import EEDelta, parse_response, split_response
from .clients import Completion
from .context_policy import ContextPolicy, Observation, StageCompaction
from .prefix_cache import PrefixCacheSim
from .schema import EpisodeRecord, RoundRecord
from .shadow import judge_request, parse_judge, parse_plan, plan_request
from .stages import Stage, StageTracker


@dataclass
class StepResult:
    obs: Observation
    sim_steps: int
    success: bool
    ee_pos: Optional[list[float]] = None
    gripper: Optional[float] = None


class Env(Protocol):
    task_id: int
    task_name: str
    instruction: str

    def reset(self, init_idx: int, seed: int) -> Observation: ...
    def step(self, delta: EEDelta, t: int) -> StepResult: ...
    def stages(self) -> list[Stage]: ...
    def stage_holds(self, stage: Stage) -> bool: ...
    def predicates(self) -> dict[str, bool]: ...
    # optional: def progress(self) -> float  (distance-to-go, for the failure diagnosis)


@dataclass
class LoopConfig:
    context_limit: int = 260_096        # PEAR's max_model_len; applied per model call under compaction
    fallback_budget: int = 200_000      # B in Algorithm 1 (in-stage fallback)
    max_new_tokens: int = 32_768        # per action call
    note_max_tokens: int = 2_048        # progress note call (reasoning + note)
    step_budget: int = 520              # native sim steps; PEAR's LiberoEnv.MAX_STEP_N_BY_SUITE["libero_10"]
    max_rounds: int = 200
    shadow: bool = False
    shadow_max_tokens: int = 4_096
    log_reasoning: bool = False         # reasoning is huge; keep off unless debugging
    obs_tokens_estimate: int = 1_000    # used to predict next prompt length before the call
    block_size: int = 16


def run_episode(env: Env, client, policy: ContextPolicy, system_prompt: str,
                init_idx: int, seed: int, cfg: LoopConfig = LoopConfig()) -> EpisodeRecord:
    t_ep = time.time()
    if hasattr(client, "reset"):
        client.reset(seed)
    obs = env.reset(init_idx, seed)
    stages = env.stages()
    policy.reset(system_prompt, env.instruction, obs, stages)
    tracker = StageTracker(stages, env.stage_holds)
    cache = PrefixCacheSim(block_size=cfg.block_size)
    ep = EpisodeRecord(episode_id=f"{env.task_id}-{init_idx}-{seed}", condition=policy.name,
                       task_id=env.task_id, task_name=env.task_name, init_idx=init_idx, seed=seed,
                       stages=[s.text for s in stages])
    side = {"note_tokens": 0, "shadow_tokens": 0, "note_reprocessed": 0}

    if cfg.shadow:
        c = client.chat(plan_request(policy.messages()), purpose="shadow_plan",
                        max_tokens=cfg.shadow_max_tokens, seed=seed)
        ep.shadow_stages = parse_plan(c.text)
        side["shadow_tokens"] += c.completion_tokens

    notes: list[str] = []
    sim_steps = 0
    last_ctx = 0
    outcome = None
    for t in range(1, cfg.max_rounds + 1):
        segs = policy.segments()
        msgs = [s.message() for s in segs]
        predicted_prompt = max(policy.est_tokens(), last_ctx + cfg.obs_tokens_estimate if t > 1 else 0)
        room = cfg.context_limit - predicted_prompt
        if room <= 0:
            outcome = "context_limit"
            break
        rec = RoundRecord(t=t, prompt_tokens=0, completion_tokens=0, stage_idx=tracker.current or 0)
        t0 = time.time()
        try:
            comp: Completion = client.chat(msgs, purpose="act", max_tokens=min(cfg.max_new_tokens, room), seed=seed + t)
        except Exception as e:   # vLLM rejects prompts longer than max_model_len
            if "context" in str(e).lower() or "maximum" in str(e).lower() or "too long" in str(e).lower():
                outcome = "context_limit"
                break
            raise
        cost = cache.call(segs, comp.prompt_tokens)
        rec.prompt_tokens, rec.completion_tokens = comp.prompt_tokens, comp.completion_tokens
        rec.reprocessed_tokens = (comp.prompt_tokens - comp.cached_tokens) if comp.cached_tokens is not None else cost.reprocessed_tokens
        last_ctx = comp.prompt_tokens + comp.completion_tokens
        if last_ctx >= cfg.context_limit or (comp.finish_reason == "length" and room < cfg.max_new_tokens):
            rec.wall_s = time.time() - t0
            ep.rounds.append(rec)
            outcome = "context_limit"
            break
        parsed = parse_response(comp.text, comp.reasoning)
        rec.reasoning_tokens = comp.reasoning_tokens or len(parsed.reasoning) // 4
        rec.action_text, rec.action = parsed.action_text, parsed.action
        if cfg.log_reasoning:
            rec.reasoning = parsed.reasoning
        if parsed.delta is None:
            rec.wall_s = time.time() - t0
            ep.rounds.append(rec)
            outcome = "unparseable"
            break

        sr = env.step(parsed.delta, t)
        sim_steps += sr.sim_steps
        rec.sim_steps, rec.ee_pos, rec.gripper = sr.sim_steps, sr.ee_pos, sr.gripper
        rec.predicates = env.predicates()
        if hasattr(env, "progress"):
            rec.progress = env.progress()
        if sr.success:
            rec.wall_s = time.time() - t0
            ep.rounds.append(rec)
            outcome = "success"
            break
        if sim_steps >= cfg.step_budget:
            rec.wall_s = time.time() - t0
            ep.rounds.append(rec)
            outcome = "step_budget"
            break

        policy.record_round(parsed.reasoning, parsed.action_text, sr.obs,
                            reasoning_tokens=rec.reasoning_tokens,
                            action_tokens=max(1, comp.completion_tokens - rec.reasoning_tokens))
        g = policy.generated_segment()
        cache.add_generated(g.key, g.est_tokens)

        if cfg.shadow and tracker.current is not None:
            cur = stages[tracker.current]
            jc = client.chat(judge_request(policy.messages(), cur.text), purpose="shadow_judge",
                             max_tokens=cfg.shadow_max_tokens, stage_idx=cur.idx, seed=seed + t)
            rec.shadow_done = parse_judge(jc.text)
            rec.shadow_truth = env.stage_holds(cur)
            side["shadow_tokens"] += jc.completion_tokens

        ev = tracker.update(task_success=False)
        if ev.completed:
            rec.stage_done = ev.completed[-1]
        rec.reopened = ev.reopened
        if isinstance(policy, StageCompaction):
            if ev.boundary:
                st = stages[ev.completed[-1]]
                if len(ev.completed) > 1:
                    st = Stage(st.idx, "; ".join(stages[i].text for i in ev.completed), st.kind, st.predicate)
                nc = client.chat(policy.note_request(st), purpose="note",
                                 max_tokens=cfg.note_max_tokens, seed=seed + t)
                note_text = split_response(nc.text, nc.reasoning)[1].strip()
                notes.append(f"Stage {st.idx + 1} ({st.text}): {note_text}")
                side["note_tokens"] += nc.completion_tokens
                policy.compact(notes, tracker.done, tracker.current)
                rec.compacted = True
            elif ev.reopened is not None:
                policy.update_stage_marks(tracker.done, tracker.current)
            else:
                rec.fallback = policy.maybe_fallback(cfg.fallback_budget, last_ctx + cfg.obs_tokens_estimate)
        rec.wall_s = time.time() - t0
        ep.rounds.append(rec)
    else:
        outcome = "step_budget"

    ep.outcome = outcome or "error"
    ep.notes = notes
    ep.wall_s = time.time() - t_ep
    ep.meta.update(side, sim_steps=sim_steps)
    return ep.finalize()


def run_condition(make_env, client, policy: ContextPolicy, system_prompt: str,
                  episodes: Sequence[tuple[int, int, int]], out_path: str,
                  cfg: LoopConfig = LoopConfig(), resume: bool = True, verbose: bool = True):
    """episodes: list of (task_id, init_idx, seed). make_env(task_id) -> Env (cached by caller)."""
    from .schema import append_episode, done_episode_ids
    done = done_episode_ids(out_path, policy.name) if resume else set()
    for task_id, init_idx, seed in episodes:
        eid = f"{task_id}-{init_idx}-{seed}"
        if eid in done:
            continue
        env = make_env(task_id)
        ep = run_episode(env, client, policy, system_prompt, init_idx, seed, cfg)
        append_episode(out_path, ep)
        if verbose:
            print(f"[{policy.name}] {eid}: {ep.outcome:13s} rounds={len(ep.rounds):3d} "
                  f"peak_ctx={ep.peak_context:7d} gen={ep.total_generated:7d} "
                  f"compactions={ep.n_compactions} fallbacks={ep.n_fallbacks} {ep.wall_s:.0f}s", flush=True)
