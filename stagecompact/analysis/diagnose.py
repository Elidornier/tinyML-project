"""First experiment (Sec. 4.2): classify context-limit episodes as *progressing* or *stuck*.

Signals per episode (all from the log, no simulator needed):
  - predicate progress: rounds since the last time the number of satisfied goal predicates rose
  - motion: end-effector path length and net displacement over the last W rounds
  - repetition: fraction of the last W actions that duplicate an earlier action in that window
  - which stage the episode was in when it ran out of context

  - distance-to-go (RoundRecord.progress, logged by the env): did it hit a new minimum recently?

Rule (tunable; report it in the paper and sanity-check by watching ~10 videos):
  stuck      if no predicate progress in the last `stall_frac` of the episode AND
             distance-to-go has not improved in the last `window` rounds
             (if distance-to-go is missing: repetition >= rep_thresh OR net displacement < disp_thresh)
  progressing otherwise
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

import numpy as np

from ..schema import EpisodeRecord


@dataclass
class Diagnosis:
    episode_id: str
    outcome: str
    label: str                     # "progressing" | "stuck" | "n/a"
    n_rounds: int
    stage_at_end: int              # 0-based stage index the episode ended in
    n_stages: int
    max_predicates: int
    rounds_since_progress: int
    path_len_last_w: float         # m
    net_disp_last_w: float         # m
    repeat_frac_last_w: float
    reasons: str


def _canon(a: Optional[dict], ndigits: int = 1) -> str:
    if a is None:
        return "None"
    def r(x):
        if isinstance(x, dict):
            return {k: r(v) for k, v in sorted(x.items())}
        if isinstance(x, float):
            return round(x, ndigits)
        return x
    return json.dumps(r(a), sort_keys=True)


def _improving(R, window: int, eps: float) -> Optional[bool]:
    """Did distance improve within the current uninterrupted goal?"""
    if not R or R[-1].progress is None:
        return None
    last = R[-1]
    prog = []
    for r in reversed(R):
        # Old logs lack a goal ID, so use unchanged predicate state as a conservative proxy.
        same_goal = (r.progress_goal == last.progress_goal if last.progress_goal is not None
                     else r.progress_goal is None and r.predicates == last.predicates)
        if r.progress is None or not same_goal:
            break
        prog.append(r.progress)
    if len(prog) < 2:
        return None
    recent = min(window, len(prog) - 1)
    return min(prog[:recent]) < min(prog[recent:]) - eps


def diagnose_episode(ep: EpisodeRecord, window: int = 6, stall_frac: float = 0.3,
                     rep_thresh: float = 0.5, disp_thresh: float = 0.03,
                     progress_eps: float = 0.01) -> Diagnosis:
    # rounds that ended the episode before the action was executed carry no state
    R = [r for r in ep.rounds if r.predicates or r.ee_pos is not None]
    n = len(R)
    counts = [sum(r.predicates.values()) for r in R]
    max_pred = max(counts, default=0)
    last_rise = 0
    best = 0
    for i, c in enumerate(counts):
        if c > best:
            best, last_rise = c, i + 1
    since = n - last_rise
    W = R[-window:]
    pts = [np.array(r.ee_pos) for r in W if r.ee_pos is not None]
    path = float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:]))) if len(pts) > 1 else 0.0
    disp = float(np.linalg.norm(pts[-1] - pts[0])) if len(pts) > 1 else 0.0
    acts = [_canon(r.action) for r in W]
    cnt = Counter(acts)
    rep = sum(v - 1 for v in cnt.values()) / max(1, len(acts) - 1) if len(acts) > 1 else 0.0
    stage_end = R[-1].stage_idx if R else 0

    if ep.outcome != "context_limit":
        label, why = "n/a", "not a context-limit episode"
    else:
        stalled = since >= max(2, int(stall_frac * n))
        looping = rep >= rep_thresh or disp < disp_thresh
        improving = _improving(R, window, progress_eps)
        if improving is None:      # no distance-to-go logged: fall back to motion/repetition
            label = "stuck" if (stalled and looping) else "progressing"
        else:
            label = "stuck" if (stalled and not improving) else "progressing"
        why = (f"stalled={stalled} (no new predicate for {since}/{n} rounds), improving={improving}, "
               f"looping={looping} (repeat={rep:.2f}, disp={disp * 100:.1f}cm)")
    return Diagnosis(ep.episode_id, ep.outcome, label, n, stage_end, len(ep.stages), max_pred, since,
                     path, disp, rep, why)


def diagnose_all(eps: Iterable[EpisodeRecord], **kw) -> list[Diagnosis]:
    return [diagnose_episode(e, **kw) for e in eps]


def summarize(diags: list[Diagnosis]) -> dict:
    cl = [d for d in diags if d.outcome == "context_limit"]
    by_stage = Counter(f"stage {d.stage_at_end + 1}/{d.n_stages}" for d in cl)
    return {"n_episodes": len(diags), "n_context_limit": len(cl),
            "stuck": sum(d.label == "stuck" for d in cl),
            "progressing": sum(d.label == "progressing" for d in cl),
            "context_limit_by_stage": dict(by_stage)}


def to_rows(diags: list[Diagnosis]) -> list[dict]:
    return [asdict(d) for d in diags]
