"""Log schema. One JSON object per episode, one JSONL file per (condition, run).

Everything the analysis needs is in here, so analysis code never touches the simulator.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

OUTCOMES = ("success", "context_limit", "step_budget", "unparseable", "error")
CONDITIONS = ("full_history", "drop_reasoning", "stage_compaction")


@dataclass
class RoundRecord:
    t: int                                   # 1-based round index
    prompt_tokens: int                       # context length of this model call
    completion_tokens: int                   # generated tokens (reasoning + action)
    reasoning_tokens: int = 0
    reprocessed_tokens: int = 0              # prompt tokens not served from prefix cache
    action_text: str = ""                    # raw ```json block (reasoning kept out of logs by default)
    action: Optional[dict] = None            # parsed action, None if unparseable
    reasoning: Optional[str] = None          # only stored if log_reasoning=True
    ee_pos: Optional[list[float]] = None     # end-effector position after executing the action (m)
    gripper: Optional[float] = None          # gripper opening after the action
    progress: Optional[float] = None         # distance-to-go for the first unfinished goal (m); lower is better
    predicates: dict[str, bool] = field(default_factory=dict)  # goal predicate -> holds, after action
    stage_idx: int = 0                       # current (0-based) stage index *before* this round
    stage_done: Optional[int] = None         # stage index completed by this round, if any
    compacted: bool = False                  # context was rewritten at the end of this round
    fallback: bool = False                   # in-stage fallback (drop reasoning) fired
    reopened: Optional[int] = None           # final check reopened this stage
    shadow_done: Optional[bool] = None       # model's shadow-mode judgement for the current stage
    shadow_truth: Optional[bool] = None      # simulator's answer to the same question
    sim_steps: int = 0                       # simulator steps used by this round's action
    wall_s: float = 0.0
    cached_tokens: Optional[int] = None       # server measurement, if available
    progress_goal: Optional[str] = None      # predicate used for the distance measurement


@dataclass
class AuxiliaryCall:
    purpose: str                              # note | shadow_plan | shadow_judge
    round_idx: int                           # 0 for the initial plan
    status: str = "ok"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: Optional[int] = None
    reprocessed_tokens: int = 0
    wall_s: float = 0.0


@dataclass
class EpisodeRecord:
    episode_id: str                          # f"{task_id}-{init_idx}-{seed}"; identical across conditions
    condition: str
    task_id: int
    task_name: str
    init_idx: int
    seed: int
    outcome: str = "error"
    success: bool = False
    stages: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    shadow_stages: Optional[list[str]] = None
    rounds: list[RoundRecord] = field(default_factory=list)
    peak_context: int = 0
    total_generated: int = 0
    total_reprocessed: int = 0
    n_compactions: int = 0
    n_fallbacks: int = 0
    wall_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    auxiliary_calls: list[AuxiliaryCall] = field(default_factory=list)

    def finalize(self) -> "EpisodeRecord":
        self.success = self.outcome == "success"
        calls = [*self.rounds, *self.auxiliary_calls]
        self.peak_context = max((r.prompt_tokens + r.completion_tokens for r in calls), default=0)
        self.total_generated = sum(r.completion_tokens for r in calls)
        self.total_reprocessed = sum(r.reprocessed_tokens for r in calls)
        self.n_compactions = sum(r.compacted for r in self.rounds)
        self.n_fallbacks = sum(r.fallback for r in self.rounds)
        return self

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_dict(d: dict) -> "EpisodeRecord":
        d = dict(d)
        d["rounds"] = [RoundRecord(**r) for r in d.get("rounds", [])]
        d["auxiliary_calls"] = [AuxiliaryCall(**r) for r in d.get("auxiliary_calls", [])]
        return EpisodeRecord(**d)


def append_episode(path: str | Path, ep: EpisodeRecord) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(ep.to_json() + "\n")


def read_episodes(paths: str | Path | Iterable[str | Path]) -> Iterator[EpisodeRecord]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for p in paths:
        with Path(p).open() as f:
            for line in f:
                line = line.strip()
                if line:
                    yield EpisodeRecord.from_dict(json.loads(line))


def done_episode_ids(path: str | Path, condition: Optional[str] = None) -> set[str]:
    """For resuming a Colab run that was disconnected."""
    p = Path(path)
    if not p.exists():
        return set()
    return {e.episode_id for e in read_episodes(p) if condition is None or e.condition == condition}
