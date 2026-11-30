"""The three conditions of Table 1, as context policies.

A policy owns the episode's history and decides what the next model call sees.
It never calls the model or the simulator itself; loop.py does that.

    policy.reset(system_prompt, instruction, first_obs, stages)
    msgs = policy.messages()                  # -> OpenAI-style chat messages for this call
    policy.record_round(reasoning, action_text, next_obs)
    # stage-wise compaction only:
    policy.note_request()                     # messages asking the model for a progress note
    policy.compact(note, done_flags)          # rewrite context at a stage boundary
    policy.maybe_fallback(budget)             # in-stage fallback when context > B

Every message is built from Segments with stable ids, so prefix_cache.py can tell exactly
which part of the context changed between calls (and therefore what must be reprocessed).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .stages import Stage, render_stage_list

# --------------------------------------------------------------------------- observations / segments


@dataclass
class Observation:
    state_text: str                          # robot state as PEAR writes it (JSON-ish text)
    images: list[str] = field(default_factory=list)   # data URLs ("data:image/png;base64,...") or placeholders
    image_tokens: int = 0                    # estimated tokens per image (for prefix-cache / budget estimates)
    t: int = 0                               # round this observation was taken before
    # PEAR's user turn (pear/envs/tool.py, EnvironmentTool._observation): the state JSON, a blank line and a
    # reminder in one text block, then for each camera a "[name]" text block followed by its frame.
    reminder: str = ""                       # PEAR_REMINDER on real runs; "" keeps the bare state text
    image_labels: list[str] = field(default_factory=list)   # camera names, one per image ("" / missing = no label)

    def text(self) -> str:
        return self.state_text + ("\n\n" + self.reminder if self.reminder else "")

    def content(self, header: str = "") -> list[dict]:
        parts: list[dict] = []
        text = (header + "\n\n" if header else "") + self.text()
        parts.append({"type": "text", "text": text})
        for i, url in enumerate(self.images):
            label = self.image_labels[i] if i < len(self.image_labels) else ""
            if label:
                parts.append({"type": "text", "text": f"[{label}]"})
            parts.append({"type": "image_url", "image_url": {"url": url}})
        return parts

    def est_tokens(self) -> int:
        labels = sum(est_text_tokens(f"[{x}]") for x in self.image_labels if x)
        return est_text_tokens(self.text()) + labels + self.image_tokens * len(self.images)


# repeated every turn by PEAR ("without it the model drops the json block")
PEAR_REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
INSTRUCTION_SLOT = "{instruction}"           # in PEAR's system prompt template: the task goes in the system prompt


def est_text_tokens(s: str) -> int:
    return max(1, len(s) // 4) if s else 0


@dataclass
class Segment:
    """One chat message plus a stable identity for prefix-cache accounting."""
    role: str
    content: Any               # str or list of content parts
    est_tokens: int
    key: str                   # stable id: same key == byte-identical message
    extra: dict = field(default_factory=dict)   # e.g. {"reasoning_content": ...}

    def message(self) -> dict:
        m = {"role": self.role, "content": self.content}
        m.update(self.extra)
        return m


def _h(*parts: Any) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:16]


@dataclass
class AssistantFormat:
    """How past assistant turns are written back into the context.

    PEAR keeps each episode as one growing token sequence, so past reasoning is *in* the
    context. Confirmed on the chat template of mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only:
      - "field" (default, correct): content = action, reasoning in message["reasoning_content"].
        The template renders "<think>\\n{r}\\n</think>\\n\\n{action}" for every past turn as long as
        preserve_thinking is true or unset (PEAR's client sends preserve_thinking=True). A turn sent
        without reasoning_content renders an empty "<think>\\n\\n</think>\\n\\n" before the action,
        which is what drop_reasoning and the in-stage fallback produce.
      - "inline" (wrong for this template): the template never parses <think> out of content, so it
        prepends its own empty think block and the turn carries two. Only for a server whose template
        differs, or when rendering prompts ourselves for /v1/completions.
    """
    mode: str = "field"
    think_open: str = "<think>\n"
    think_close: str = "\n</think>\n\n"

    def render(self, reasoning: Optional[str], action_text: str) -> tuple[Any, dict]:
        if self.mode == "field":
            return action_text, ({"reasoning_content": reasoning} if reasoning else {})
        if reasoning is None:
            return self.think_open.rstrip("\n") + self.think_close.lstrip("\n") + action_text, {}
        return self.think_open + reasoning + self.think_close + action_text, {}


@dataclass
class RoundEntry:
    t: int
    reasoning: Optional[str]
    action_text: str
    obs_after: Observation
    reasoning_tokens: int = 0
    action_tokens: int = 0


# --------------------------------------------------------------------------- base policy


class ContextPolicy:
    name = "base"
    keep_reasoning = True

    def __init__(self, fmt: Optional[AssistantFormat] = None):
        self.fmt = fmt or AssistantFormat()

    # ---- episode lifecycle
    def reset(self, system_prompt: str, instruction: str, first_obs: Observation,
              stages: Optional[Sequence[Stage]] = None) -> None:
        self.system_prompt = system_prompt
        self.instruction = instruction
        self.first_obs = first_obs
        self.stages = list(stages or [])
        self.rounds: list[RoundEntry] = []

    def record_round(self, reasoning: str, action_text: str, next_obs: Observation,
                     reasoning_tokens: int = 0, action_tokens: int = 0) -> None:
        t = len(self.rounds) + 1
        self.rounds.append(RoundEntry(t, reasoning, action_text, next_obs,
                                      reasoning_tokens or est_text_tokens(reasoning),
                                      action_tokens or est_text_tokens(action_text)))

    # ---- context construction
    def _system_text(self) -> str:
        """PEAR puts the task in the system prompt ("## TASK" section of its template)."""
        return self.system_prompt.replace(INSTRUCTION_SLOT, self.instruction)

    def _head(self) -> list[Segment]:
        s = self._system_text()
        return [Segment("system", s, est_text_tokens(s), _h("sys", s))]

    def _task_text(self) -> str:
        # only for a system prompt without PEAR's {instruction} slot (placeholder prompt, tests)
        return "" if INSTRUCTION_SLOT in self.system_prompt else f"Task: {self.instruction}"

    def _first_user(self, obs: Observation, extra_text: str = "") -> Segment:
        header = "\n\n".join(x for x in (self._task_text(), extra_text) if x)
        return Segment("user", obs.content(header), est_text_tokens(header) + obs.est_tokens(),
                       _h("u0", header, obs.t, obs.state_text, len(obs.images)))

    def _assistant(self, r: RoundEntry, keep_reasoning: bool) -> Segment:
        reasoning = r.reasoning if keep_reasoning else None
        content, extra = self.fmt.render(reasoning, r.action_text)
        est = r.action_tokens + (r.reasoning_tokens if keep_reasoning else 0) + 4
        return Segment("assistant", content, est, _h("a", r.t, keep_reasoning), extra)

    def _obs_user(self, obs: Observation) -> Segment:
        return Segment("user", obs.content(), obs.est_tokens(), _h("o", obs.t, obs.state_text, len(obs.images)))

    def initial_segments(self) -> list[Segment]:
        """Task and initial observation, without stage guidance."""
        return self._head() + [self._first_user(self.first_obs)]

    def segments(self) -> list[Segment]:
        segs = self.initial_segments()
        for r in self.rounds:
            segs.append(self._assistant(r, self.keep_reasoning))
            segs.append(self._obs_user(r.obs_after))
        return segs

    def messages(self) -> list[dict]:
        return [s.message() for s in self.segments()]

    def est_tokens(self) -> int:
        return sum(s.est_tokens for s in self.segments())

    def generated_segment(self) -> Segment:
        """The last round's assistant turn exactly as the model generated it (with reasoning)."""
        return self._assistant(self.rounds[-1], keep_reasoning=True)

    # ---- hooks used only by stage compaction (no-ops elsewhere)
    def note_request(self, stage: Stage) -> Optional[list[dict]]:
        return None

    def compact(self, notes: Sequence[str], done: Sequence[bool], current: Optional[int]) -> bool:
        return False

    def maybe_fallback(self, budget_tokens: int, measured_tokens: Optional[int] = None) -> bool:
        return False


class FullHistory(ContextPolicy):
    """PEAR's default loop: every past round in full."""
    name = "full_history"


class DropReasoning(ContextPolicy):
    """Every past round's observations and actions, without its reasoning."""
    name = "drop_reasoning"
    keep_reasoning = False


NOTE_PROMPT = (
    "Stage {k} ({text}) is now complete. Before continuing, write a short progress note "
    "(at most {words} words) for your future self: what was done in this stage, and where the "
    "gripper and the relevant objects are now. Reply with the note only; do not output an action."
)


class StageCompaction(ContextPolicy):
    """Algorithm 1. Context = [p, l + S + N, (o_t, r_t, a_t, o_{t+1}), current-stage rounds...].

    - Within a stage the context only grows -> prefix cache stays valid.
    - At a boundary, finished-stage rounds are replaced by notes; the last full round is kept
      so the newest history still looks like training data.
    - In-stage fallback: when the context exceeds budget B, past reasoning in the current stage
      is dropped (all but the last round), exactly like DropReasoning.
    """
    name = "stage_compaction"

    def __init__(self, fmt: Optional[AssistantFormat] = None, note_words: int = 80):
        super().__init__(fmt)
        self.note_words = note_words

    def reset(self, system_prompt, instruction, first_obs, stages=None):
        super().reset(system_prompt, instruction, first_obs, stages)
        if not self.stages:
            raise ValueError("StageCompaction needs stages")
        self.done = [False] * len(self.stages)
        self.current: Optional[int] = 0
        self.notes: list[str] = []
        self.anchor_obs: Optional[Observation] = None   # o_t of the kept last round (None before 1st boundary)
        self.start = 0                                  # index into self.rounds where the live window starts
        self.stripped_upto = 0                          # rounds[< this] have reasoning dropped (fallback)
        self.epoch = 0                                  # bumps at each compaction (changes segment keys)

    def _stage_block(self) -> str:
        s = render_stage_list(self.stages, self.done, self.current)
        if self.notes:
            s += "\n\nProgress notes from finished stages:\n" + "\n".join(
                f"- {n.strip()}" for n in self.notes)
        return s

    def segments(self) -> list[Segment]:
        segs = self._head()
        if self.anchor_obs is None:
            first = self.first_obs
        else:
            first = self.anchor_obs
        u = self._first_user(first, self._stage_block())
        u.key = _h(u.key, "epoch", self.epoch)
        segs.append(u)
        for i, r in enumerate(self.rounds[self.start:], start=self.start):
            keep = i >= self.stripped_upto
            a = self._assistant(r, keep)
            segs.append(a)
            segs.append(self._obs_user(r.obs_after))
        return segs

    def note_prompt(self, stage: Stage) -> str:
        return NOTE_PROMPT.format(k=stage.idx + 1, text=stage.text, words=self.note_words)

    def note_request(self, stage: Stage) -> list[dict]:
        return self.messages() + [{"role": "user", "content": self.note_prompt(stage)}]

    def compact(self, notes, done, current) -> bool:
        """Call after record_round() of the round that finished a stage."""
        assert self.rounds, "compact() before any round"
        last = len(self.rounds) - 1
        self.notes = list(notes)
        self.done = list(done)
        self.current = current
        # o_t = observation the last round acted on
        self.anchor_obs = self.rounds[last - 1].obs_after if last >= 1 else self.first_obs
        self.start = last
        self.stripped_upto = max(self.stripped_upto, last)   # keep last round's reasoning
        self.epoch += 1
        return True

    def update_stage_marks(self, done, current) -> None:
        """Final check reopened a stage: update marks *without* compaction.
        This changes the first user message, so it costs one cache miss; it is rare."""
        if list(done) != self.done or current != self.current:
            self.done, self.current = list(done), current
            self.epoch += 1

    def maybe_fallback(self, budget_tokens: int, measured_tokens: Optional[int] = None) -> bool:
        n = measured_tokens if measured_tokens is not None else self.est_tokens()
        last = len(self.rounds) - 1
        if n > budget_tokens and self.stripped_upto < last:
            self.stripped_upto = last
            return True
        return False


POLICIES = {c.name: c for c in (FullHistory, DropReasoning, StageCompaction)}


def make_policy(name: str, **kw) -> ContextPolicy:
    return POLICIES[name](**kw)
