"""Shadow mode: the model proposes a stage list and judges stage completion; we only record.

Shadow calls are *not* added to the agent's context. The judge call appends one question to
the current context, so it shares the prefix with the next action call (cheap with caching).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

PLAN_PROMPT = (
    "Before acting, split the task into the ordered sub-goals you must achieve, one per line, "
    "as a numbered list (e.g. '1. put the X in the Y'). Use as few sub-goals as possible. "
    "Reply with the list only; do not output an action."
)

JUDGE_PROMPT = (
    "Look at the latest camera images and robot state. Is this sub-goal now complete: "
    "\"{stage}\"? Answer with exactly one word: yes or no."
)


def plan_request(messages: list[dict]) -> list[dict]:
    return list(messages) + [{"role": "user", "content": PLAN_PROMPT}]


def judge_request(messages: list[dict], stage_text: str) -> list[dict]:
    return list(messages) + [{"role": "user", "content": JUDGE_PROMPT.format(stage=stage_text)}]


def parse_plan(text: str) -> list[str]:
    items = re.findall(r"^\s*\d+[.)]\s*(.+?)\s*$", text, flags=re.M)
    return items or [l.strip("-* ").strip() for l in text.splitlines() if l.strip()]


def parse_judge(text: str) -> Optional[bool]:
    m = re.fullmatch(r"(yes|no)[.!]?", text.strip().lower())
    return None if not m else m.group(1) == "yes"


# --------------------------------------------------------------------------- metrics


@dataclass
class JudgeStats:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    invalid: int = 0

    def add(self, pred: Optional[bool], truth: bool):
        if pred is None:
            self.invalid += 1
        elif pred and truth:
            self.tp += 1
        elif pred and not truth:
            self.fp += 1
        elif not pred and truth:
            self.fn += 1
        else:
            self.tn += 1

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")


def _norm(s: str) -> set[str]:
    stop = {"the", "a", "an", "and", "of", "to", "it", "on", "in", "put", "place", "both"}
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in stop}


def plan_agreement(proposed: Sequence[str], truth: Sequence[str], thresh: float = 0.5) -> dict:
    """Greedy match by word overlap (Jaccard). Crude, but enough to report
    'same number of stages' and 'fraction of true stages covered'."""
    used: set[int] = set()
    matched = 0
    for t in truth:
        tw = _norm(t)
        best, bj = 0.0, None
        for j, p in enumerate(proposed):
            if j in used:
                continue
            pw = _norm(p)
            jac = len(tw & pw) / len(tw | pw) if tw | pw else 0.0
            if jac > best:
                best, bj = jac, j
        if bj is not None and best >= thresh:
            used.add(bj)
            matched += 1
    return {"n_proposed": len(proposed), "n_true": len(truth),
            "same_count": len(proposed) == len(truth),
            "coverage": matched / len(truth) if truth else float("nan")}
