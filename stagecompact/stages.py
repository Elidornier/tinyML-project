"""Stages from BDDL goal predicates, and the stage tracker (Algorithm 1, lines 11-14 + final check).

A stage is a sub-goal with a completion condition. For multi-goal tasks each top-level
goal predicate is a stage. For single-goal tasks we split into motion phases
(reach, grasp, transport, place, release) whose checks need simulator geometry
(see libero_env.MotionPhaseChecker).

The tracker is simulator-agnostic: it takes a `holds(stage) -> bool` callback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

# --------------------------------------------------------------------------- BDDL parsing


def _tokenize(s: str) -> list[str]:
    s = re.sub(r";[^\n]*", "", s)  # comments
    return re.findall(r"\(|\)|[^\s()]+", s)


def parse_sexpr(s: str):
    """Parse a BDDL/PDDL file into nested lists of strings."""
    toks = _tokenize(s)
    stack: list[list] = [[]]
    for tok in toks:
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) < 2:
                raise ValueError("unbalanced ')' in BDDL")
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(tok)
    if len(stack) != 1:
        raise ValueError("unbalanced '(' in BDDL")
    return stack[0]


def _find(tree, head: str):
    if isinstance(tree, list):
        if tree and isinstance(tree[0], str) and tree[0].lower() == head.lower():
            return tree
        for x in tree:
            r = _find(x, head)
            if r is not None:
                return r
    return None


def bddl_language(text: str) -> str:
    m = re.search(r"\(:language\s+([^)]*)\)", text, flags=re.I)
    return m.group(1).strip() if m else ""


def bddl_goal_predicates(text: str) -> list[tuple[str, ...]]:
    """Top-level goal predicates, lower-cased, e.g. [('in','alphabet_soup_1','basket_1_contain_region'), ...].

    Matches LIBERO's parsed_problem['goal_state'] for the (And ...) goals used in LIBERO.
    """
    goal = _find(parse_sexpr(text), ":goal")
    if goal is None:
        raise ValueError("no :goal in BDDL")
    body = goal[1]
    if isinstance(body, list) and body and str(body[0]).lower() == "and":
        preds = body[1:]
    else:
        preds = [body]
    out = []
    for p in preds:
        if not isinstance(p, list) or any(isinstance(x, list) for x in p):
            raise ValueError(f"nested goal predicate not supported: {p}")
        out.append(tuple(x.lower() for x in p))
    return out


# --------------------------------------------------------------------------- stage text

_SUFFIX = re.compile(r"_\d+$")


def humanize_object(name: str) -> str:
    """'alphabet_soup_1' -> 'alphabet soup'; 'basket_1_contain_region' -> 'basket';
    'wooden_cabinet_1_bottom_region' -> 'bottom drawer of the wooden cabinet'."""
    n = name.lower()
    m = re.match(r"(.+?)_\d+_(.+)$", n)
    if m:
        base, region = m.group(1).replace("_", " "), m.group(2)
        region = region.replace("_region", "").replace("_", " ").strip()
        if region in ("bottom", "middle", "top") and "cabinet" in base:
            return f"{region} drawer of the {base}"
        if region in ("contain", "", "top side", "top"):
            return base
        if region.endswith("side"):
            return f"{region} of the {base}"
        if region in ("heating", "cook"):
            return base
        if region.endswith("contain"):
            return f"{region.removesuffix('contain').strip()} compartment of the {base}".strip()
        return f"{region} of the {base}"
    # LIBERO's placement sites can have no numbered object in their identifier.
    m = re.search(r"_plate_(left|right)_region$", n)
    if m:
        return f"{m.group(1)} side of the plate"
    return _SUFFIX.sub("", n).replace("_", " ")


_PRED_TEXT = {
    "in": "put the {a} in the {b}",
    "on": "put the {a} on the {b}",
    "open": "open the {a}",
    "close": "close the {a}",
    "turnon": "turn on the {a}",
    "turnoff": "turn off the {a}",
    "under": "put the {a} under the {b}",
    "righttoof": "put the {a} to the right of the {b}",
    "lefttoof": "put the {a} to the left of the {b}",
    "infront": "put the {a} in front of the {b}",
    "behind": "put the {a} behind the {b}",
}


def predicate_text(pred: Sequence[str], names: Optional[dict[str, str]] = None) -> str:
    name = pred[0].lower()
    names = names or {}
    a = names.get(pred[1], humanize_object(pred[1])) if len(pred) > 1 else ""
    b = names.get(pred[2], humanize_object(pred[2])) if len(pred) > 2 else ""
    tmpl = _PRED_TEXT.get(name)
    if tmpl is None:
        return f"{name}({', '.join(pred[1:])})"
    return tmpl.format(a=a, b=b)


def predicate_key(pred: Sequence[str]) -> str:
    return "(" + " ".join(pred) + ")"


# --------------------------------------------------------------------------- stages

MOTION_PHASES = ("reach", "grasp", "transport", "place", "release")


@dataclass
class Stage:
    idx: int
    text: str                         # what the model sees in the stage list
    kind: str                         # "predicate" | "motion:<phase>"
    predicate: Optional[tuple] = None # goal predicate this stage is (or belongs to)


def stages_from_goal(goal: list[tuple[str, ...]], names: Optional[dict[str, str]] = None) -> list[Stage]:
    names = names or {}
    if len(goal) >= 2:
        # BDDL conjunction order is not a plan: e.g. the drawer task lists Close
        # before In. Put contents inside before asking the model to close it.
        pending, ordered = list(goal), []
        while pending:
            for idx, p in enumerate(pending):
                if p[0] == "close" and any(q[0] == "in" and
                        (q[2] == p[1] or q[2].startswith(p[1] + "_")) for q in pending):
                    continue
                ordered.append(pending.pop(idx))
                break
            else:
                raise ValueError("cyclic stage dependencies")
        return [Stage(i, predicate_text(p, names), "predicate", tuple(p)) for i, p in enumerate(ordered)]
    (p,) = goal
    a = names.get(p[1], humanize_object(p[1])) if len(p) > 1 else "object"
    b = names.get(p[2], humanize_object(p[2])) if len(p) > 2 else "target"
    texts = {
        "reach": f"move the gripper to the {a}",
        "grasp": f"grasp and lift the {a}",
        "transport": f"carry the {a} to the {b}",
        "place": predicate_text(p, names),
        "release": f"release the {a} and move the gripper away",
    }
    return [Stage(i, texts[ph], f"motion:{ph}", tuple(p)) for i, ph in enumerate(MOTION_PHASES)]


def stages_from_bddl(text: str) -> list[Stage]:
    # Keep distinct same-type objects distinguishable using their named initial regions.
    # The identifiers in predicates remain exactly as the simulator expects.
    init = _find(parse_sexpr(text), ":init") or []
    names = {}
    for pred in init[1:]:
        if len(pred) != 3 or str(pred[0]).lower() != "on":
            continue
        obj, region = pred[1].lower(), pred[2].lower()
        base = _SUFFIX.sub("", obj)
        for side in ("left", "right"):
            if region.endswith(f"_{base}_{side}_region") or region.endswith(f"_{base}_{side}_init_region"):
                names[obj] = f"{side} {humanize_object(obj)}"
    return stages_from_goal(bddl_goal_predicates(text), names)


def render_stage_list(stages: Sequence[Stage], done: Sequence[bool], current: Optional[int]) -> str:
    lines = ["Stages of this task:"]
    for s, d in zip(stages, done):
        mark = "done" if d else ("current" if s.idx == current else "todo")
        lines.append(f"{s.idx + 1}. [{mark}] {s.text}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- tracker


@dataclass
class TrackerEvent:
    completed: list[int] = field(default_factory=list)  # stages newly marked done this round
    reopened: Optional[int] = None                      # final check reopened this stage
    boundary: bool = False                              # -> compact the context


class StageTracker:
    """Decides stage boundaries after each round.

    ordered=False (predicate stages): any unfinished stage that now holds is completed, in
        list order -- LIBERO sub-goals can be achieved in either order.
    ordered=True (motion phases): phases are sequential; if a later phase already holds,
        all phases up to it are completed at once (one boundary, not several).

    Final check: when all stages are marked done but the task has not succeeded, every
    stage is re-evaluated and the first one that no longer holds is reopened (no compaction).
    If all still hold, nothing happens and no further compaction occurs.
    For motion phases, re-evaluation only makes sense for the goal predicate, so the
    caller's `holds` should implement that (libero_env does: reach/grasp/transport count
    as holding once the final 'place' predicate holds).
    """

    def __init__(self, stages: Sequence[Stage], holds: Callable[[Stage], bool], ordered: Optional[bool] = None):
        self.stages = list(stages)
        self.holds = holds
        self.ordered = ordered if ordered is not None else any(s.kind.startswith("motion:") for s in stages)
        self.done = [False] * len(self.stages)

    @property
    def current(self) -> Optional[int]:
        for i, d in enumerate(self.done):
            if not d:
                return i
        return None

    @property
    def all_done(self) -> bool:
        return all(self.done)

    def update(self, task_success: bool) -> TrackerEvent:
        ev = TrackerEvent()
        if task_success:
            return ev
        if self.all_done:
            for s in self.stages:
                if not self.holds(s):
                    self.done[s.idx] = False
                    ev.reopened = s.idx
                    break
            return ev
        if self.ordered:
            k = self.current
            for j in range(len(self.stages) - 1, k - 1, -1):
                if self.holds(self.stages[j]):
                    for i in range(k, j + 1):
                        self.done[i] = True
                        ev.completed.append(i)
                    break
        else:
            for s in self.stages:
                if not self.done[s.idx] and self.holds(s):
                    self.done[s.idx] = True
                    ev.completed.append(s.idx)
        ev.boundary = bool(ev.completed)
        return ev
