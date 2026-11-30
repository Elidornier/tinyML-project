"""Model clients.

OpenAIClient  - any OpenAI-compatible server (vLLM / SGLang) serving PEAR or a stand-in model.
MockClient    - no model at all: scripted actions + filler reasoning of realistic length.
                Lets the whole pipeline (env, policies, tracker, logging, analysis) run on a
                CPU-only Colab before we have GPUs.

Every call carries a `purpose`: "act" | "note" | "shadow_plan" | "shadow_judge".
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .actions import format_action


@dataclass
class Completion:
    text: str                           # content (action block, note, or answer)
    reasoning: Optional[str]            # separated reasoning if the server splits it, else None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int = 0
    cached_tokens: Optional[int] = None # from usage.prompt_tokens_details, if the server reports it
    finish_reason: str = "stop"
    wall_s: float = 0.0


def estimate_message_tokens(messages: list[dict], image_tokens: int) -> int:
    n = 0
    for m in messages:
        n += 4
        c = m.get("content")
        if isinstance(c, str):
            n += len(c) // 4
        elif isinstance(c, list):
            for p in c:
                if p.get("type") == "text":
                    n += len(p["text"]) // 4
                else:
                    n += image_tokens
        if m.get("reasoning_content"):
            n += len(m["reasoning_content"]) // 4
    return n


class OpenAIClient:
    """Thin wrapper over the `openai` SDK. Example (vLLM on Colab):
        OpenAIClient(base_url="http://localhost:8000/v1", model="qwen3_8_27b",
                     chat_template_kwargs={"reasoning_effort": "low"})
    Confirmed on PEAR's chat template: the kwarg is `reasoning_effort`, values xhigh (default) | medium | low.
    Defaults follow PEAR's own client and server config (pear/deploy/station/agent_loop/clients/vllm.py,
    pear/models/qwen3_5/deploy.yaml): temperature 1, top_p 0.95, top_k -1 (all tokens), repetition_penalty 1,
    and chat_template_kwargs enable_thinking=True, preserve_thinking=True.
    """

    # what PEAR's client always sends; preserve_thinking keeps past reasoning_content in the rendered prompt
    TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": True}

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY",
                 temperature: float = 1.0, top_p: float = 0.95, top_k: int = -1,
                 max_tokens: int = 32768, chat_template_kwargs: Optional[dict] = None,
                 timeout: float = 3600.0, extra_body: Optional[dict] = None):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.sampling = dict(temperature=temperature, top_p=top_p)
        self.extra_body = {"top_k": top_k, "repetition_penalty": 1.0, **(extra_body or {})}
        self.extra_body["chat_template_kwargs"] = {**self.TEMPLATE_KWARGS, **(chat_template_kwargs or {})}
        self.max_tokens = max_tokens

    def chat(self, messages: list[dict], purpose: str = "act", max_tokens: Optional[int] = None,
             seed: Optional[int] = None, **_) -> Completion:
        t0 = time.time()
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, max_tokens=max_tokens or self.max_tokens,
            seed=seed, extra_body=self.extra_body, **self.sampling)
        ch = r.choices[0]
        msg = ch.message
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        u = r.usage
        cached = None
        details = getattr(u, "prompt_tokens_details", None)
        if details is not None:
            cached = getattr(details, "cached_tokens", None)
        rtok = 0
        cdet = getattr(u, "completion_tokens_details", None)
        if cdet is not None:
            rtok = getattr(cdet, "reasoning_tokens", 0) or 0
        return Completion(msg.content or "", reasoning, u.prompt_tokens, u.completion_tokens,
                          rtok, cached, ch.finish_reason, time.time() - t0)


@dataclass
class MockClient:
    """Scripted stand-in for the model.

    controller(purpose, messages, ctx) -> (delta_cm: dict, grip: float) supplies actions.
    In libero_env there is a privileged pick-and-place controller; tests use simple lambdas.

    stuck_prob: per-round probability of entering a 'stuck' mode where the same action
    repeats for the rest of the episode -- lets us test the failure classifier.
    judge(stage_idx) -> bool: ground truth for shadow judgements; flip_prob adds noise.
    """
    controller: Callable[..., tuple[dict, float]]
    reasoning_tokens_mean: int = 3200       # xhigh ~3.2k/round; low ~0.86k (PEAR paper)
    reasoning_tokens_sd: int = 800
    image_tokens: int = 258
    stuck_prob: float = 0.0
    judge: Optional[Callable[[int], bool]] = None
    flip_prob: float = 0.1
    seed: int = 0
    ctx: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self._stuck_action: Optional[str] = None

    def reset(self, seed: Optional[int] = None):
        self.rng = random.Random(self.seed if seed is None else seed)
        self._stuck_action = None

    def _filler(self, n_tokens: int) -> str:
        words = ("consider gripper position relative target object height clearance approach "
                 "align descend grasp lift carry place release check camera view state").split()
        return " ".join(self.rng.choice(words) for _ in range(max(1, n_tokens)))  # ~1 tok/word

    def chat(self, messages: list[dict], purpose: str = "act", max_tokens: Optional[int] = None,
             **kw) -> Completion:
        p_tok = estimate_message_tokens(messages, self.image_tokens)
        if purpose == "note":
            text = "Stage finished. Gripper is above the placed object; remaining objects unchanged."
            return Completion(text, "", p_tok, len(text) // 4 + 1)
        if purpose == "shadow_plan":
            text = kw.get("plan_text", "1. first sub-goal\n2. second sub-goal")
            return Completion(text, "", p_tok, len(text) // 4 + 1)
        if purpose == "shadow_judge":
            truth = bool(self.judge(kw.get("stage_idx", 0))) if self.judge else False
            ans = (not truth) if self.rng.random() < self.flip_prob else truth
            text = "yes" if ans else "no"
            return Completion(text, "", p_tok, 1)
        n_r = max(16, int(self.rng.gauss(self.reasoning_tokens_mean, self.reasoning_tokens_sd)))
        reasoning = self._filler(n_r)
        if self._stuck_action is None and self.rng.random() < self.stuck_prob:
            d, g = self.controller(purpose, messages, self.ctx)
            self._stuck_action = format_action(d, g)   # repeat this exact move from now on
        action_text = self._stuck_action or format_action(*self.controller(purpose, messages, self.ctx))
        return Completion(action_text, reasoning, p_tok, n_r + len(action_text) // 4, n_r)
