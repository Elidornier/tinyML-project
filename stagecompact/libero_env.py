"""LIBERO-Long wrapper: observations as PEAR-style text + images, a pose executor for
EE-delta actions, the simulator stage oracle (per goal predicate + motion phases),
a privileged scripted controller for the mock client, and demo replay.

CPU-only: runs on a plain Colab runtime with MUJOCO_GL=egl (or osmesa).

Matched to PEAR's own LIBERO harness (github.com/mit-han-lab/pear @ b941485,
pear/envs/libero/{env,controller}.py and pear/envs/tool.py):
  - frames: 512x512, cameras agentview then wrist, each rotated 180 degrees; because of that
    rotation PEAR swaps "left"/"right" in the task instruction, and so do we
  - state: MotionController.state -> tool point in the robot *base* frame, cm (1 decimal) and
    fixed-axis roll/pitch/yaw in rad (2 decimals), gripper width in cm (1 decimal)
  - action: target = current base-frame quantities + the action's changes (roll/pitch/yaw are
    added as angles, not composed as a rotation); gripper goes fully open for a positive width
    change, fully closed for a negative one, holds for 0
  - executor: PEAR's MotionController itself (pear_controller.py, vendored verbatim), at most
    100 native steps per action and 520 per episode
  - reset: 10 no-op steps with the gripper open, as PEAR
Not copied: PEAR seeds the scene with 7 (LiberoEnv.SEED); we pass our own episode seed. The
initial state is set explicitly from LIBERO's init-state file either way.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .actions import EEDelta
from .context_policy import PEAR_REMINDER, Observation
from .loop import StepResult
from .stages import Stage, StageTracker, bddl_goal_predicates, predicate_key, stages_from_bddl

SUITE = "libero_10"   # = LIBERO-Long


# --------------------------------------------------------------------------- setup helpers


def setup_libero_config(libero_root: str, datasets_dir: Optional[str] = None) -> None:
    """LIBERO asks an interactive question on first import unless ~/.libero/config.yaml exists."""
    pkg = Path(libero_root) / "libero" / "libero"
    cfg_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ds = datasets_dir or str(Path(libero_root) / "datasets")
    (cfg_dir / "config.yaml").write_text(
        f"benchmark_root: {pkg}\n"
        f"bddl_files: {pkg / 'bddl_files'}\n"
        f"init_states: {pkg / 'init_files'}\n"
        f"datasets: {ds}\n"
        f"assets: {pkg / 'assets'}\n")
    if sys.platform != "darwin":
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    # LIBERO's init states are pickled torch tensors; torch>=2.6 defaults to weights_only=True
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def list_tasks() -> list[dict]:
    from libero.libero import benchmark, get_libero_path
    b = benchmark.get_benchmark_dict()[SUITE]()
    out = []
    for i in range(b.n_tasks):
        t = b.get_task(i)
        bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
        out.append({"task_id": i, "name": t.name, "language": t.language, "bddl": bddl,
                    "n_init_states": len(b.get_task_init_states(i))})
    return out


# --------------------------------------------------------------------------- rotations (xyzw quats)


def quat2mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy2mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mat2rpy(R):
    pitch = np.arcsin(-np.clip(R[2, 0], -1, 1))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def mat2axisangle(R):
    cos = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = np.arccos(cos)
    if ang < 1e-6:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    return axis * ang


def png_data_url(img: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- env


# PEAR's camera names (the "[name]" label before each frame) -> LIBERO's observation keys, in PEAR's order
CAMERAS = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
MIRRORED_SIDE = {"left": "right", "right": "left"}


def mirror_sides(instruction: str) -> str:
    """PEAR's LiberoEnv: the frames are rotated 180 degrees, so the side an instruction names is swapped."""
    return re.sub(r"\b(left|right)\b", lambda m: MIRRORED_SIDE[m.group(1)], instruction)


@dataclass
class EnvConfig:
    image_size: int = 512                    # PEAR's LiberoEnv.FRAME_SIZE
    cameras: tuple = tuple(CAMERAS)          # PEAR's LiberoEnv.CAMERAS: ("agentview", "wrist")
    image_tokens: int = 258                  # measured with PEAR's processor: 256 pads + 2 vision markers at 512x512
    include_images: bool = True              # False -> text-only (fast mock runs)
    reminder: str = PEAR_REMINDER            # appended to the state text every turn, as PEAR
    step_budget: int = 520                   # native steps per episode (PEAR, libero_10); keep equal to LoopConfig's
    # motion-phase thresholds (single-goal task)
    reach_dist: float = 0.06
    lift_height: float = 0.03
    transport_xy: float = 0.10
    release_dist: float = 0.08
    no_op_steps: int = 10                    # settle steps after reset (objects fall into place)


class LiberoLongEnv:
    def __init__(self, task_id: int, cfg: EnvConfig = EnvConfig()):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv
        self.cfg = cfg
        self.bench = benchmark.get_benchmark_dict()[SUITE]()
        task = self.bench.get_task(task_id)
        self.task_id, self.task_name = task_id, task.name
        self.instruction = mirror_sides(str(task.language))
        self.bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self.init_states = self.bench.get_task_init_states(task_id)
        env_class = OffScreenRenderEnv if cfg.include_images else ControlEnv
        self.env = env_class(bddl_file_name=self.bddl, camera_heights=cfg.image_size,
                             camera_widths=cfg.image_size, hard_reset=False,
                             use_camera_obs=cfg.include_images,
                             has_offscreen_renderer=cfg.include_images)
        self.goal = [tuple(str(x).lower() for x in g) for g in self.inner.parsed_problem["goal_state"]]
        bddl_text = Path(self.bddl).read_text()
        if self.goal != bddl_goal_predicates(bddl_text):
            raise ValueError("BDDL parser disagrees with LIBERO's goal predicates")
        self._stages = stages_from_bddl(bddl_text)
        # Stage guidance must use the same visual left/right convention as the instruction.
        # Keep predicate identifiers untouched: they refer to simulator objects and sites.
        for stage in self._stages:
            stage.text = mirror_sides(stage.text)
        self._native_steps = 0
        self._obs = None

    # inner robosuite/BDDL domain (OffScreenRenderEnv -> ControlEnv.env)
    @property
    def inner(self):
        return self.env.env

    # ---------------- state access
    def ee_pos(self) -> np.ndarray:
        return np.array(self._obs["robot0_eef_pos"], dtype=float)

    def ee_mat(self) -> np.ndarray:
        return quat2mat(np.array(self._obs["robot0_eef_quat"], dtype=float))

    def gripper_width(self) -> float:
        q = np.array(self._obs["robot0_gripper_qpos"], dtype=float)
        return float(abs(q[0] - q[1]))

    def obj_pos(self, name: str) -> np.ndarray:
        st = self.inner.object_states_dict[name]
        try:
            return np.array(st.get_geom_state()["pos"], dtype=float)
        except Exception:
            return np.array(self.inner.sim.data.body_xpos[self.inner.obj_body_id[name]], dtype=float)

    def eval_predicate(self, pred) -> bool:
        return bool(self.inner._eval_predicate(list(pred)))

    def predicates(self) -> dict[str, bool]:
        return {predicate_key(p): self.eval_predicate(p) for p in self.goal}

    def progress_measurement(self) -> tuple[Optional[str], Optional[float]]:
        """First unfinished two-object goal and its distance in metres."""
        for p in self.goal:
            if len(p) == 3 and not self.eval_predicate(p):
                o = self.obj_pos(p[1])
                distance = np.linalg.norm(self.ee_pos() - o) + np.linalg.norm(o - self.obj_pos(p[2]))
                return predicate_key(p), float(distance)
        return None, None

    def progress(self) -> Optional[float]:
        return self.progress_measurement()[1]

    def task_success(self) -> bool:
        return bool(self.inner._check_success())

    def gripper_contact(self, obj: str, both_fingers: bool = False) -> bool:
        """Use simulator contacts: elongated objects can be grasped far from their centre."""
        gripper = self.env.robots[0].gripper
        object_geoms = self.inner.get_object(obj).contact_geoms
        if both_fingers:
            return bool(self.inner._check_grasp(gripper, object_geoms))
        return bool(self.inner.check_contact(gripper, object_geoms))

    # ---------------- stages (simulator oracle)
    def stages(self) -> list[Stage]:
        return list(self._stages)

    def stage_holds(self, stage: Stage) -> bool:
        if stage.kind == "predicate":
            return self.eval_predicate(stage.predicate)
        phase = stage.kind.split(":", 1)[1]
        p = stage.predicate
        goal_holds = self.eval_predicate(p)
        if phase in ("reach", "grasp", "transport", "place") and goal_holds:
            return True              # later phases imply earlier ones (used by the final check)
        obj = p[1]
        d_ee = float(np.linalg.norm(self.ee_pos() - self.obj_pos(obj)))
        if phase == "reach":
            return d_ee < self.cfg.reach_dist or self.gripper_contact(obj)
        if phase == "grasp":
            return bool((self.obj_pos(obj)[2] - self._obj_z0[obj] > self.cfg.lift_height)
                        and self.gripper_contact(obj, both_fingers=True))
        if phase == "transport":
            tgt = self.obj_pos(p[2]) if len(p) > 2 else None
            if tgt is None:
                return False
            lifted = self.obj_pos(obj)[2] - self._obj_z0[obj] > self.cfg.lift_height / 2
            return bool(lifted and self.gripper_contact(obj, both_fingers=True)
                        and float(np.linalg.norm(self.obj_pos(obj)[:2] - tgt[:2])) < self.cfg.transport_xy)
        if phase == "place":
            return goal_holds
        if phase == "release":
            return goal_holds and not self.gripper_contact(obj) and d_ee > self.cfg.release_dist
        raise ValueError(phase)

    # ---------------- observations
    def state_dict(self) -> dict:
        """The quantities exactly as PEAR's model reads them (MotionController.state): base frame, cm / rad."""
        from .pear_controller import MotionController
        return MotionController.state(self.env, self._obs)

    def observation(self, t: int) -> Observation:
        images, labels = [], []
        if self.cfg.include_images:
            for cam in self.cfg.cameras:
                img = np.asarray(self._obs[CAMERAS[cam]], dtype=np.uint8)[::-1, ::-1]   # rotated 180 degrees, as PEAR
                images.append(png_data_url(np.ascontiguousarray(img)))
                labels.append(cam)
        return Observation(state_text=json.dumps(self.state_dict()), images=images,
                           image_tokens=self.cfg.image_tokens, t=t,
                           reminder=self.cfg.reminder, image_labels=labels)

    # ---------------- episode
    def reset(self, init_idx: int, seed: int) -> Observation:
        self.env.seed(seed)
        self.env.reset()
        self._obs = self.env.set_init_state(self.init_states[init_idx])
        for _ in range(self.cfg.no_op_steps):
            self._obs, _, _, _ = self.env.step([0.0] * 6 + [-1.0])
        self._native_steps = 0              # PEAR's budget counts the model's native actions, not the settling
        self._obj_z0 = {}
        for p in self.goal:
            for name in p[1:]:
                if name in self.inner.object_states_dict:
                    self._obj_z0[name] = float(self.obj_pos(name)[2])
        return self.observation(0)

    def step_raw(self, action) -> bool:
        self._obs, _, _, _ = self.env.step(list(action))
        self._native_steps += 1
        return self.task_success()

    def step(self, delta: EEDelta, t: int) -> StepResult:
        """Execute one PEAR action with PEAR's own MotionController: closed loop on native OSC actions until
        the targets are reached at rest, the robot stops short, the task ends, or a budget runs out."""
        from .pear_controller import MotionController
        action = {"arm": {"x": delta.dx * 100.0, "y": delta.dy * 100.0, "z": delta.dz * 100.0,
                          "roll": delta.droll, "pitch": delta.dpitch, "yaw": delta.dyaw},
                  "gripper": {"width": delta.dgrip}}
        budget = self.cfg.step_budget - self._native_steps
        if budget <= 0:
            return StepResult(self.observation(t), 0, False,
                              ee_pos=[float(x) for x in self.ee_pos()], gripper=self.gripper_width())
        self._obs, actions, rewards, done, self.last_outcome = MotionController(
            self.env, self._obs, action).move(budget)
        self._native_steps += len(actions)
        # PEAR's Episode.is_success: the episode ended and the action earned a reward
        success = (bool(done) and sum(rewards) > 0.0) or self.task_success()
        return StepResult(self.observation(t), len(actions), success,
                          ee_pos=[float(x) for x in self.ee_pos()], gripper=self.gripper_width())

    def close(self):
        self.env.close()


# --------------------------------------------------------------------------- privileged controller (mock)


class ScriptedPickPlace:
    """Privileged controller for MockClient: reads object positions from the sim and outputs
    PEAR-style EE deltas (cm) for the current unfinished goal predicate. It will not solve
    every task (drawers, stoves, microwaves) -- it only exists to exercise the pipeline.
    """

    def __init__(self, env: LiberoLongEnv, max_step_cm: float = 10.0, hover: float = 0.10):
        self.env, self.max_cm, self.hover = env, max_step_cm, hover
        self.phase = 0

    def reset(self):
        self.phase = 0

    def __call__(self, purpose, messages, ctx):
        env = self.env
        todo = [p for p in env.goal if len(p) == 3 and not env.eval_predicate(p)]
        if not todo:
            return {"x": 0.0, "y": 0.0, "z": 5.0}, 1.0
        _, obj, tgt = todo[0]
        ee, o, g = env.ee_pos(), env.obj_pos(obj), env.obj_pos(tgt)
        held = env.obj_pos(obj)[2] - env._obj_z0.get(obj, o[2]) > 0.02
        # A wide object can hold a fully commanded-closed gripper above 6 cm.
        # Use the commanded opening, or we keep issuing "close" forever instead of lifting.
        is_open = float(env.env.robots[0].gripper.current_action[0]) > 0.0
        if not held:
            if np.linalg.norm(ee[:2] - o[:2]) > 0.015:
                goal, grip = o + [0, 0, self.hover], 1.0          # hover above object, open
            elif ee[2] - o[2] > 0.03 and is_open:
                goal, grip = o + [0, 0, 0.01], 1.0                # descend
            elif is_open:
                goal, grip = ee, -1.0                             # close in place
            elif ee[2] - o[2] > 0.05:
                goal, grip = o + [0, 0, self.hover], 1.0          # missed grasp: reopen, retry
            else:
                goal, grip = ee + [0, 0, 0.12], -1.0              # lift
        else:
            if np.linalg.norm(ee[:2] - g[:2]) > 0.02:
                goal, grip = g + [0, 0, self.hover + 0.05], -1.0  # carry above target
            else:
                goal, grip = g + [0, 0, 0.06], 1.0                # lower and release
        d = (goal - ee) * 100.0
        n = np.linalg.norm(d)
        if n > self.max_cm:
            d = d * self.max_cm / n
        from .pear_controller import MotionController
        d = MotionController._base(env.env)[1].T @ d      # world -> robot base frame, where actions live
        return {"x": float(d[0]), "y": float(d[1]), "z": float(d[2])}, grip


# --------------------------------------------------------------------------- demo replay


def localize_demo_xml(xml: str, robosuite_root: str, libero_assets: str) -> str:
    """Rebase captured asset paths without changing the demonstration's scene geometry."""
    root = ET.fromstring(xml)
    for element in root.findall("./asset/*"):
        file = element.get("file")
        if not file:
            continue
        if "/robosuite/" in file:
            file = str(Path(robosuite_root) / file.rsplit("/robosuite/", 1)[1])
        elif "/assets/" in file:
            file = str(Path(libero_assets) / file.rsplit("/assets/", 1)[1])
        element.set("file", file)
    return ET.tostring(root, encoding="unicode")


def restore_demo_controller(scene, initial_gripper_command: Optional[float] = None) -> None:
    """Synchronize the OSC cache/targets after restoring a recorded MuJoCo state.

    The flattened state does not contain OSC caches/goals or Panda's incremental
    gripper command. None preserves an unknown gripper command; an explicitly known
    opening of 1 means the two finger commands are [1, -1]. The sampled LIBERO demos
    start with native opening actions (-1); their exact prior command is not saved.
    This restores the start once; subsequent actions run freely without state forcing.
    """
    if initial_gripper_command is not None:
        initial_gripper_command = float(initial_gripper_command)
        if not np.isfinite(initial_gripper_command) or abs(initial_gripper_command) > 1:
            raise ValueError("initial_gripper_command must be finite and in [-1, 1]")
    for robot in scene.robots:
        robot.controller.update(force=True)
        robot.controller.reset_goal()
        if initial_gripper_command is not None:
            robot.gripper.current_action = np.array([initial_gripper_command, -initial_gripper_command])


def demo_stage_timeline(env: LiberoLongEnv, hdf5_path: str, demo_key: str, seed: int = 0,
                        replay_mode: str = "actions", initial_gripper_command: Optional[float] = None) -> dict:
    """Replay a human demo and record, per sim step, which goal predicates / stages hold.
    Validates the stage oracle and gives stage-length statistics (Person A)."""
    import h5py
    if replay_mode not in ("actions", "states"):
        raise ValueError(f"Unknown replay mode: {replay_mode}")
    with h5py.File(hdf5_path, "r") as f:
        g = f["data"][demo_key]
        actions = np.array(g["actions"])
        initial_state = np.array(g["states"][0])
        states = np.array(g["states"]) if replay_mode == "states" else None
        model_xml = g.attrs.get("model_file")
    env.env.seed(seed)
    env.env.reset()
    if model_xml is not None:
        import robosuite
        from libero.libero import get_libero_path
        if isinstance(model_xml, bytes):
            model_xml = model_xml.decode()
        model_xml = localize_demo_xml(model_xml, str(Path(robosuite.__file__).parent), get_libero_path("assets"))
        env.env.reset_from_xml_string(model_xml)
        env.env.sim.reset()
    env._obs = env.env.set_init_state(initial_state)
    if replay_mode == "actions":
        restore_demo_controller(env.env, initial_gripper_command)
    env._native_steps = 0
    env._obj_z0 = {n: float(env.obj_pos(n)[2]) for p in env.goal for n in p[1:]
                   if n in env.inner.object_states_dict}
    tracker = StageTracker(env.stages(), env.stage_holds)
    first_true = {predicate_key(p): None for p in env.goal}
    stage_first = [None] * len(env.stages())
    success_step, timeline, mismatches = None, [], []

    def sample(step):
        nonlocal success_step
        predicates = env.predicates()
        success = env.task_success()
        # Compare current truth, never the cumulative "has ever held" flags.
        if all(predicates.values()) != success:
            mismatches.append(step)
        holds = [env.stage_holds(s) for s in env.stages()]
        for key, value in predicates.items():
            if value and first_true[key] is None:
                first_true[key] = step
        for idx, value in enumerate(holds):
            if value and stage_first[idx] is None:
                stage_first[idx] = step
        event = tracker.update(task_success=False)
        timeline.append(dict(step=step, predicates=predicates, stage_holds=holds,
                             completed=event.completed, reopened=event.reopened,
                             boundary=event.boundary, success=success))
        if success and success_step is None:
            success_step = step
        return success

    if not sample(0):
        sequence = actions if replay_mode == "actions" else states[1:]
        for i, value in enumerate(sequence, 1):
            if replay_mode == "actions":
                env.step_raw(value)
            else:
                # Restoring each recorded state tests the oracle on the demonstrated
                # trajectory independently of action-replay drift between MuJoCo versions.
                env._obs = env.env.set_init_state(value)
            if sample(i):
                break
    boundaries = [row["step"] for row in timeline if row["boundary"]]
    # Durations follow actual boundary order, including a final segment until success.
    end = timeline[-1]["step"]
    edges = sorted(set([0, *boundaries, end]))
    durations = [b - a for a, b in zip(edges, edges[1:])]
    return {"task_id": env.task_id, "demo": demo_key, "n_actions": len(actions),
            "success_step": success_step, "predicate_first_true": first_true,
            "stage_first_true": stage_first, "stages": [s.text for s in env.stages()],
            "seed": seed, "replay_mode": replay_mode, "checked_states": len(timeline),
            "restored_demo_xml": model_xml is not None,
            "restored_controller": replay_mode == "actions",
            "initial_gripper_command": initial_gripper_command if replay_mode == "actions" else None,
            "oracle_mismatch_steps": mismatches, "oracle_agrees": not mismatches,
            "boundary_steps": boundaries, "segment_steps": durations,
            "segment_fractions": [d / end for d in durations] if end else [],
            "timeline": timeline}
