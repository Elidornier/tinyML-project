"""Parse PEAR-style responses: reasoning, then exactly one ```json action block at the end.

PEAR's action format (paper, Sec. on action space): {"<part>": {"<quantity>": <change>, ...}, ...}
with *deltas* in centimetres and radians; 0 leaves a quantity unchanged.

Confirmed against PEAR's LIBERO harness (pear/envs/libero/controller.py, MotionController.SCHEMA,
and pear/agent_loop/protocol.py): the action must give exactly the parts and quantities of
SCHEMA as finite numbers, otherwise PEAR ends the episode as a parse failure. The pose is the
tool point in the robot's *base* frame; a positive gripper width change opens, a negative one
closes, 0 holds.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from typing import Optional

JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.S)   # PEAR's JsonBlockProtocol.JSON_BLOCK_PATTERN
# PEAR's LIBERO schema (MotionController.SCHEMA): what an action must set, per part
SCHEMA = {"arm": ("x", "y", "z", "roll", "pitch", "yaw"), "gripper": ("width",)}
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


def check_action(action, schema: dict = SCHEMA) -> Optional[str]:
    """PEAR's JsonBlockProtocol.check_action: None if valid, else the reason. The action must map
    exactly the schema's parts to exactly their quantities, each a finite number (a bool is not one)."""
    if not isinstance(action, dict) or set(action) != set(schema):
        return f"the json block must map exactly the parts {', '.join(schema)} to their quantities"
    for part, quantities in action.items():
        if not isinstance(quantities, dict) or set(quantities) != set(schema[part]):
            return f"{part!r} must give exactly its quantities {', '.join(schema[part])}"
        for name, value in quantities.items():
            if type(value) not in (int, float) or not abs(value) <= sys.float_info.max:
                return f"{part}.{name} must be a finite number"
    return None


def to_delta(action: dict, strict: bool = True) -> Optional[EEDelta]:
    """Map {"arm": {...}, "gripper": {...}} to an EEDelta in SI units.
    strict (default, as PEAR): an action that is not exactly SCHEMA gives None (a parse failure).
    strict=False keeps the old lenient mapping (alternate spellings, flat dicts, missing keys = 0)."""
    if strict and check_action(action) is not None:
        return None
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
    arm = {q: round(float(delta_cm.get(q, 0.0)), 2) for q in SCHEMA["arm"]}   # every quantity, as PEAR requires
    body = {"arm": arm, "gripper": {"width": grip}}
    return "```json\n" + json.dumps(body) + "\n```"
