"""A tiny simulator stand-in with the same interface as LiberoLongEnv (no MuJoCo).

Two goal predicates; predicate i becomes true the first round the end effector comes
within 3 cm of target i (in order-free fashion). Lets the loop, policies, tracker,
logging and analysis be tested end to end on a laptop.
"""

from __future__ import annotations

import json

import numpy as np

from stagecompact.actions import EEDelta
from stagecompact.context_policy import Observation
from stagecompact.loop import StepResult
from stagecompact.stages import Stage, predicate_key, stages_from_goal

GOAL = [("in", "alphabet_soup_1", "basket_1_contain_region"),
        ("in", "tomato_sauce_1", "basket_1_contain_region")]


class FakeEnv:
    task_id = 0
    task_name = "fake_put_both_in_basket"
    instruction = "put both the alphabet soup and the tomato sauce in the basket"

    def __init__(self, goal=GOAL, targets=((0.10, 0.0, 0.0), (0.0, 0.10, 0.0)), steps_per_action=10,
                 undo_at_round=None):
        self.goal = list(goal)
        self.targets = [np.array(t) for t in targets[:len(goal)]]
        self.spa = steps_per_action
        self.undo_at_round = undo_at_round

    def reset(self, init_idx, seed):
        self.ee = np.zeros(3)
        self.sat = [False] * len(self.goal)
        self.t = 0
        return self._obs(0)

    def _obs(self, t):
        return Observation(json.dumps({"arm": {k: round(v * 100, 1) for k, v in zip("xyz", self.ee)}}),
                           images=["<img0>", "<img1>"], image_tokens=256, t=t)

    def step(self, d: EEDelta, t: int) -> StepResult:
        self.t = t
        self.ee = self.ee + np.array([d.dx, d.dy, d.dz])
        for i, tgt in enumerate(self.targets):
            if np.linalg.norm(self.ee - tgt) < 0.03:
                self.sat[i] = True
        if self.undo_at_round is not None and t == self.undo_at_round:
            self.sat[0] = False
        return StepResult(self._obs(t), self.spa, all(self.sat), self.ee.tolist(), 0.08)

    def stages(self):
        return stages_from_goal(self.goal)

    def stage_holds(self, s: Stage) -> bool:
        return self.sat[self.goal.index(s.predicate)]

    def progress(self):
        todo = [t for t, s in zip(self.targets, self.sat) if not s]
        return float(np.linalg.norm(self.ee - todo[0])) if todo else 0.0

    def predicates(self):
        return {predicate_key(p): v for p, v in zip(self.goal, self.sat)}


def slow_controller(env: FakeEnv, step_cm: float = 1.0):
    """Moves toward the first unsatisfied target at `step_cm` per round (slow -> long episodes)."""
    def ctl(purpose, messages, ctx):
        todo = [tgt for tgt, s in zip(env.targets, env.sat) if not s]
        if not todo:
            return {"x": 0.0, "y": 0.0, "z": 0.0}, 0.0
        d = (todo[0] - env.ee) * 100
        n = np.linalg.norm(d)
        if n > step_cm:
            d = d * step_cm / n
        return {"x": float(d[0]), "y": float(d[1]), "z": float(d[2])}, 0.0
    return ctl
