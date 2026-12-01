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
from .context_policy import ContextPolicy, Observation, Segment, StageCompaction, est_text_tokens
from .prefix_cache import PrefixCacheSim
from .schema import AuxiliaryCall, EpisodeRecord, RoundRecord
from .shadow import JUDGE_PROMPT, PLAN_PROMPT, parse_judge, parse_plan
from .stages import Stage, StageTracker

DEFAULT_CONTEXT_LIMIT = 260_096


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
    # optional: progress_measurement() returns (goal, distance) for the failure diagnosis.


@dataclass
class LoopConfig:
    context_limit: int = DEFAULT_CONTEXT_LIMIT  # PEAR's max_model_len; applied per model call under compaction
    fallback_budget: int = 200_000      # B in Algorithm 1 (in-stage fallback)
    # Per action call. None = no cap of its own, as PEAR (pear/agent_loop/agent_loop.py: "A turn may use all of the
    # episode's remaining budget: there is no cap per turn"); the call then gets all the context room left.
    max_new_tokens: Optional[int] = None
    note_max_tokens: int = 8_192        # progress note call (reasoning + note); xhigh reasoning can be long
    note_attempts: int = 3              # a note that comes back as an action or empty is asked for again
    step_budget: int = 520              # native sim steps; PEAR's LiberoEnv.MAX_STEP_N_BY_SUITE["libero_10"]
    max_rounds: int = 200
    shadow: bool = False
    shadow_max_tokens: int = 4_096
    log_reasoning: bool = False         # reasoning is huge; keep off unless debugging
    block_size: int = 16


def _is_context_limit(exc: Exception) -> bool:
    # A transport or server failure is not a budget rejection, even if its message mentions context.
    status = getattr(exc, "status_code", None)
    if status not in (400, 413, 422) and not (status is None and isinstance(exc, ValueError)):
        return False
    msg = str(exc).lower()
    return any(term in msg for term in ("context length", "context window", "context limit",
                                       "max_model_len", "maximum sequence length"))


def run_episode(env: Env, client, policy: ContextPolicy, system_prompt: str,
                init_idx: int, seed: int, cfg: LoopConfig = LoopConfig()) -> EpisodeRecord:
    t_ep = time.perf_counter()
    if hasattr(client, "reset"):
        client.reset(seed)
    obs = env.reset(init_idx, seed)
    stages = env.stages()
    policy.reset(system_prompt, env.instruction, obs, stages)
    tracker = StageTracker(stages, env.stage_holds)
    initially_done = tracker.update(task_success=False).completed
    if isinstance(policy, StageCompaction) and initially_done:
        policy.update_stage_marks(tracker.done, tracker.current)
    cache = PrefixCacheSim(block_size=cfg.block_size)
    ep = EpisodeRecord(episode_id=f"{env.task_id}-{init_idx}-{seed}", condition=policy.name,
                       task_id=env.task_id, task_name=env.task_name, init_idx=init_idx, seed=seed,
                       stages=[s.text for s in stages], meta={"context_limit": cfg.context_limit,
                                                            "initial_stage_done": initially_done})
    previous_prompt: list[Segment] = []
    previous_prompt_tokens = 0

    def prompt_tokens(segments: list[Segment]) -> int:
        estimate = sum(s.est_tokens for s in segments)
        n = len(previous_prompt)
        if n and len(segments) >= n and all(a.key == b.key for a, b in zip(segments, previous_prompt)):
            # Calibrate an append-only prompt using the server's last measurement.
            # Rewritten prompts must never inherit the old prompt's size.
            estimate = max(estimate, previous_prompt_tokens + sum(s.est_tokens for s in segments[n:]))
        return estimate

    def record_usage(rec: RoundRecord | AuxiliaryCall, comp: Completion, segments: list[Segment]) -> None:
        cost = cache.call(segments, comp.prompt_tokens)
        rec.prompt_tokens = comp.prompt_tokens
        rec.completion_tokens = comp.completion_tokens
        rec.cached_tokens = comp.cached_tokens
        rec.reprocessed_tokens = (comp.prompt_tokens - comp.cached_tokens
                                  if comp.cached_tokens is not None else cost.reprocessed_tokens)

    def auxiliary(purpose: str, t: int, prefix: list[Segment], prompt: str, limit: int, attempt: int = 0, **kwargs):
        record = AuxiliaryCall(purpose, t)
        ep.auxiliary_calls.append(record)
        request = [*prefix, Segment("user", prompt, est_text_tokens(prompt) + 4, f"aux:{prompt}")]
        room = cfg.context_limit - prompt_tokens(request)
        if room <= 0:
            record.status = "no_context_room"
            return record, None
        start = time.perf_counter()
        try:
            comp = client.chat([seg.message() for seg in request], purpose=purpose,
                               max_tokens=min(limit, room), seed=seed + t + 1_000_003 * attempt, **kwargs)
        except Exception as exc:
            if not _is_context_limit(exc):
                raise
            record.status = "context_limit"
            return record, None
        finally:
            record.wall_s = time.perf_counter() - start
        record_usage(record, comp, request)
        if comp.finish_reason == "length":
            record.status = "truncated"
            return record, None
        return record, split_response(comp.text, comp.reasoning)[1].strip()

    if cfg.shadow:
        call, text = auxiliary("shadow_plan", 0, policy.initial_segments(), PLAN_PROMPT, cfg.shadow_max_tokens)
        if text:
            ep.shadow_stages = parse_plan(text)
        elif text is not None:
            call.status = "invalid"

    notes: list[str] = []
    sim_steps = 0
    outcome = None
    for t in range(1, cfg.max_rounds + 1):
        segs = policy.segments()
        msgs = [s.message() for s in segs]
        room = cfg.context_limit - prompt_tokens(segs)
        if room <= 0:
            outcome = "context_limit"
            break
        rec = RoundRecord(t=t, prompt_tokens=0, completion_tokens=0, stage_idx=tracker.current or 0)
        cap = room if cfg.max_new_tokens is None else min(cfg.max_new_tokens, room)
        t0 = time.perf_counter()
        try:
            comp: Completion = client.chat(msgs, purpose="act", max_tokens=cap, seed=seed + t)
        except Exception as e:   # vLLM can reject prompts that exceed the estimate
            if _is_context_limit(e):
                outcome = "context_limit"
                break
            raise
        record_usage(rec, comp, segs)
        previous_prompt, previous_prompt_tokens = segs, comp.prompt_tokens
        last_ctx = comp.prompt_tokens + comp.completion_tokens
        # cut off by the context room (not by a cap of our own): PEAR's "budget" end
        if last_ctx >= cfg.context_limit or (comp.finish_reason == "length" and cap >= room):
            rec.wall_s = time.perf_counter() - t0
            ep.rounds.append(rec)
            outcome = "context_limit"
            break
        parsed = parse_response(comp.text, comp.reasoning)
        rec.reasoning_tokens = comp.reasoning_tokens or len(parsed.reasoning) // 4
        rec.action_text, rec.action = parsed.action_text, parsed.action
        if cfg.log_reasoning:
            rec.reasoning = parsed.reasoning
        if parsed.delta is None:
            rec.wall_s = time.perf_counter() - t0
            ep.rounds.append(rec)
            outcome = "unparseable"
            break

        sr = env.step(parsed.delta, t)
        sim_steps += sr.sim_steps
        rec.sim_steps, rec.ee_pos, rec.gripper = sr.sim_steps, sr.ee_pos, sr.gripper
        rec.predicates = env.predicates()
        if hasattr(env, "progress_measurement"):
            rec.progress_goal, rec.progress = env.progress_measurement()
        elif hasattr(env, "progress"):
            rec.progress = env.progress()

        policy.record_round(parsed.reasoning, parsed.action_text, sr.obs,
                            reasoning_tokens=rec.reasoning_tokens,
                            action_tokens=max(1, comp.completion_tokens - rec.reasoning_tokens))
        g = policy.generated_segment()
        cache.add_generated(g.key, g.est_tokens)

        if cfg.shadow and tracker.current is not None:
            cur = stages[tracker.current]
            rec.shadow_truth = env.stage_holds(cur)
            call, text = auxiliary("shadow_judge", t, policy.segments(),
                                   JUDGE_PROMPT.format(stage=cur.text), cfg.shadow_max_tokens, stage_idx=cur.idx)
            if text is not None:
                rec.shadow_done = parse_judge(text)
                if rec.shadow_done is None:
                    call.status = "invalid"

        if sr.success or sim_steps >= cfg.step_budget:
            rec.wall_s = time.perf_counter() - t0
            ep.rounds.append(rec)
            outcome = "success" if sr.success else "step_budget"
            break

        ev = tracker.update(task_success=False)
        if ev.completed:
            rec.stage_done = ev.completed[-1]
        rec.reopened = ev.reopened
        if isinstance(policy, StageCompaction):
            if ev.boundary:
                st = stages[ev.completed[-1]]
                if len(ev.completed) > 1:
                    st = Stage(st.idx, "; ".join(stages[i].text for i in ev.completed), st.kind, st.predicate)
                # The model sometimes answers the note request with an action, or with reasoning only: ask again
                # with a new seed. Each attempt is logged as its own note call. If every attempt fails, the stage
                # is not compacted (its rounds stay in full; see 02a160d).
                for attempt in range(cfg.note_attempts):
                    call, note_text = auxiliary("note", t, policy.segments(), policy.note_prompt(st),
                                                cfg.note_max_tokens, attempt=attempt)
                    if note_text and "<think>" not in note_text and "```json" not in note_text.lower():
                        notes.append(f"Stage {st.idx + 1} ({st.text}): {note_text}")
                        rec.compacted = policy.compact(notes, tracker.done, tracker.current)
                        break
                    if note_text is not None:
                        call.status = "invalid"
                    elif call.status != "truncated":   # no context room, or the server refused: retrying won't help
                        break
            if not rec.compacted:
                if ev.boundary or ev.reopened is not None:
                    policy.update_stage_marks(tracker.done, tracker.current)
                rec.fallback = policy.maybe_fallback(cfg.fallback_budget, prompt_tokens(policy.segments()))
        rec.wall_s = time.perf_counter() - t0
        ep.rounds.append(rec)
    else:
        outcome = "step_budget"

    ep.outcome = outcome or "error"
    ep.notes = notes
    ep.wall_s = time.perf_counter() - t_ep
    note_calls = [c for c in ep.auxiliary_calls if c.purpose == "note"]
    ep.meta.update(sim_steps=sim_steps, shadow=cfg.shadow,
                   note_tokens=sum(c.completion_tokens for c in note_calls),
                   note_reprocessed=sum(c.reprocessed_tokens for c in note_calls),
                   shadow_tokens=sum(c.completion_tokens for c in ep.auxiliary_calls if c.purpose.startswith("shadow_")))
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
