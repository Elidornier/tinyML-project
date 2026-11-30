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
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .actions import EEDelta
from .context_policy import PEAR_REMINDER, Observation
from .loop import StepResult
from .stages import MOTION_PHASES, Stage, predicate_key, stages_from_goal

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
        from libero.libero.envs import OffScreenRenderEnv
        self.cfg = cfg
        self.bench = benchmark.get_benchmark_dict()[SUITE]()
        task = self.bench.get_task(task_id)
        self.task_id, self.task_name = task_id, task.name
        self.instruction = mirror_sides(str(task.language))
        self.bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self.init_states = self.bench.get_task_init_states(task_id)
        self.env = OffScreenRenderEnv(bddl_file_name=self.bddl, camera_heights=cfg.image_size,
                                      camera_widths=cfg.image_size, hard_reset=False)
        self.goal = [tuple(str(x).lower() for x in g) for g in self.inner.parsed_problem["goal_state"]]
        self._stages = stages_from_goal(self.goal)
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
            return d_ee < self.cfg.reach_dist
        if phase == "grasp":
            return (self.obj_pos(obj)[2] - self._obj_z0[obj] > self.cfg.lift_height) and d_ee < 0.10
        if phase == "transport":
            tgt = self.obj_pos(p[2]) if len(p) > 2 else None
            if tgt is None:
                return False
            lifted = self.obj_pos(obj)[2] - self._obj_z0[obj] > self.cfg.lift_height / 2
            return lifted and float(np.linalg.norm(self.obj_pos(obj)[:2] - tgt[:2])) < self.cfg.transport_xy
        if phase == "place":
            return goal_holds
        if phase == "release":
            return goal_holds and d_ee > self.cfg.release_dist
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
        self._obs, _, done, _ = self.env.step(list(action))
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
        is_open = env.gripper_width() > 0.06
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


def demo_stage_timeline(env: LiberoLongEnv, hdf5_path: str, demo_key: str) -> dict:
    """Replay a human demo and record, per sim step, which goal predicates / stages hold.
    Validates the stage oracle and gives stage-length statistics (Person A)."""
    import h5py
    with h5py.File(hdf5_path, "r") as f:
        g = f["data"][demo_key]
        actions = np.array(g["actions"])
        states = np.array(g["states"])
    env.env.reset()
    env._obs = env.env.set_init_state(states[0])
    env._obj_z0 = {n: float(env.obj_pos(n)[2]) for p in env.goal for n in p[1:]
                   if n in env.inner.object_states_dict}
    tracker_done = [False] * len(env._stages)
    first_true = {predicate_key(p): None for p in env.goal}
    stage_first = [None] * len(env._stages)
    success_step = None
    for i, a in enumerate(actions):
        succ = env.step_raw(a)
        for p in env.goal:
            k = predicate_key(p)
            if first_true[k] is None and env.eval_predicate(p):
                first_true[k] = i + 1
        for s in env._stages:
            if stage_first[s.idx] is None and env.stage_holds(s):
                stage_first[s.idx] = i + 1
        if succ:
            success_step = i + 1
            break
    return {"task_id": env.task_id, "demo": demo_key, "n_actions": len(actions),
            "success_step": success_step, "predicate_first_true": first_true,
            "stage_first_true": stage_first, "stages": [s.text for s in env._stages]}
