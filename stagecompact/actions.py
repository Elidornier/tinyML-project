"""Parse PEAR-style responses: reasoning, then exactly one ```json action block at the end.

PEAR's action format (paper, Sec. on action space): {"<part>": {"<quantity>": <change>, ...}, ...}
with *deltas* in centimetres and radians; 0 leaves a quantity unchanged. The exact LIBERO
part/key names were not in the public docs we could read, so the key map below is a guess
that must be checked against PEAR's LIBERO system prompt (Step 1). Everything downstream
uses the normalized EEDelta, so only ACTION_KEYS needs to change.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

JSON_BLOCK = re.compile(r"```json\s*(.*?)```", re.S)
THINK = re.compile(r"<think>(.*?)</think>", re.S)

# normalized name -> accepted spellings (lower-case)
ACTION_KEYS = {
    "dx": ("x", "dx"), "dy": ("y", "dy"), "dz": ("z", "dz"),
    "droll": ("roll", "droll"), "dpitch": ("pitch", "dpitch"), "dyaw": ("yaw", "dyaw"),
    "dgrip": ("width", "gripper", "grip", "dwidth"),
}
ARM_PARTS = ("arm", "right_arm", "left_arm", "ee", "end_effector", "eef")
GRIPPER_PARTS = ("gripper", "right_gripper", "left_gripper", "hand")


@dataclass
class EEDelta:
    dx: float = 0.0        # metres (converted from cm)
    dy: float = 0.0
    dz: float = 0.0
    droll: float = 0.0     # radians
    dpitch: float = 0.0
    dyaw: float = 0.0
    dgrip: float = 0.0     # as written by the model (sign convention: >0 opens, <0 closes)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Parsed:
    reasoning: str
    action_text: str              # the raw ```json ...``` block, '' if none
    action: Optional[dict]        # parsed JSON dict, None if unparseable
    delta: Optional[EEDelta]


def split_response(text: str, reasoning_field: Optional[str] = None) -> tuple[str, str]:
    """Return (reasoning, remainder). Handles vLLM's reasoning_content field or inline <think>."""
    if reasoning_field is not None:
        return reasoning_field, text
    m = THINK.search(text)
    if m:
        return m.group(1).strip(), text[m.end():]
    if "</think>" in text:   # template already opened <think> in the prompt
        r, rest = text.split("</think>", 1)
        return r.replace("<think>", "").strip(), rest
    return "", text


def parse_response(text: str, reasoning_field: Optional[str] = None) -> Parsed:
    reasoning, rest = split_response(text, reasoning_field)
    blocks = list(JSON_BLOCK.finditer(rest))
    if not blocks:
        return Parsed(reasoning, "", None, None)
    last = blocks[-1]
    action_text = last.group(0)
    try:
        action = json.loads(last.group(1))
    except json.JSONDecodeError:
        return Parsed(reasoning, action_text, None, None)
    if not isinstance(action, dict):
        return Parsed(reasoning, action_text, None, None)
    return Parsed(reasoning, action_text, action, to_delta(action))


def _get(d: dict, names) -> float:
    for n in names:
        for k, v in d.items():
            if k.lower() == n and isinstance(v, (int, float)):
                return float(v)
    return 0.0


def to_delta(action: dict) -> Optional[EEDelta]:
    """Map {"arm": {...}, "gripper": {...}} (or a flat dict) to an EEDelta in SI units."""
    arm: dict = {}
    grip: dict = {}
    for k, v in action.items():
        kl = k.lower()
        if isinstance(v, dict):
            if kl in ARM_PARTS or "arm" in kl:
                arm.update(v)
            elif kl in GRIPPER_PARTS or "grip" in kl:
                grip.update(v)
    if not arm and not grip:            # flat form
        arm = grip = action
    if not arm and not grip:
        return None
    return EEDelta(
        dx=_get(arm, ACTION_KEYS["dx"]) / 100.0,
        dy=_get(arm, ACTION_KEYS["dy"]) / 100.0,
        dz=_get(arm, ACTION_KEYS["dz"]) / 100.0,
        droll=_get(arm, ACTION_KEYS["droll"]),
        dpitch=_get(arm, ACTION_KEYS["dpitch"]),
        dyaw=_get(arm, ACTION_KEYS["dyaw"]),
        dgrip=_get(grip, ACTION_KEYS["dgrip"]) if grip else _get(arm, ACTION_KEYS["dgrip"]),
    )


def format_action(delta_cm: dict, grip: float = 0.0) -> str:
    """Render an action the way the model should write it (used by the mock client)."""
    body = {"arm": {k: round(v, 2) for k, v in delta_cm.items()}, "gripper": {"width": grip}}
    return "```json\n" + json.dumps(body) + "\n```"
