"""Prefix-cache accounting: how many prompt tokens each call must (re)process.

vLLM/SGLang automatic prefix caching reuses KV for the longest cached prefix, at block
granularity. Note that PEAR's model is hybrid: 3/4 of layers are linear attention whose
state can only be reused at the exact cached position (vLLM caches it per block), so the
same longest-common-prefix rule applies.

When the server reports `usage.prompt_tokens_details.cached_tokens` (vLLM with
--enable-prompt-tokens-details), prefer that measurement; this simulator is for offline
estimates, mock runs, and as a cross-check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from .context_policy import Segment


@dataclass
class CallCost:
    prompt_tokens: int
    cached_tokens: int
    reprocessed_tokens: int


@dataclass
class PrefixCacheSim:
    block_size: int = 16
    keep_all: bool = True          # True: every past prefix stays cached (single episode on a big GPU)
    _history: list[list[tuple[str, int]]] = field(default_factory=list)

    def call(self, segments: Sequence[Segment], prompt_tokens: Optional[int] = None) -> CallCost:
        seq = [(s.key, s.est_tokens) for s in segments]
        total_est = sum(n for _, n in seq)
        best = 0
        candidates = self._history if self.keep_all else self._history[-1:]
        for prev in candidates:
            hit = 0
            for (k1, n1), (k2, _) in zip(seq, prev):
                if k1 != k2:
                    break
                hit += n1
            best = max(best, hit)
        self._history.append(seq)
        total = prompt_tokens if prompt_tokens is not None else total_est
        # scale the segment estimate onto the measured prompt length, then block-align
        if prompt_tokens is not None and total_est > 0:
            best = int(best * prompt_tokens / total_est)
        best = min((best // self.block_size) * self.block_size, max(total - 1, 0))
        return CallCost(total, best, total - best)

    def add_generated(self, key: str, n_tokens: int) -> None:
        """vLLM also caches the blocks of the tokens it just generated, so the last call's
        prompt + its output is a cached prefix. Call after the round is recorded, with the key
        of the assistant segment *as generated* (i.e. with reasoning). Note: this only hits if
        re-rendering that turn through the chat template reproduces the generated tokens
        exactly -- check `cached_tokens` on the real server."""
        if self._history:
            self._history[-1] = self._history[-1] + [(key, n_tokens)]

    def reset(self) -> None:
        self._history.clear()
