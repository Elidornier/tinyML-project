"""Person 3's simulator measurements. No model or GPU is required."""

from dataclasses import asdict

import numpy as np

from .actions import EEDelta
from .pear_controller import MotionController


def pose_executor_checks(env, init_idx=0, seed=0, pos_tol_m=0.01, rot_tol_rad=0.05):
    """Check unrounded base-frame pose targets, including cross-axis drift.

    Each arm probe starts at the same initial state. Gripper probes run after lifting
    clear of the table. Tolerances are Euclidean metres / geodesic radians.
    """
    rows = []
    probes = [("x +5cm", EEDelta(dx=0.05)), ("y -3cm", EEDelta(dy=-0.03)),
              ("z +5cm", EEDelta(dz=0.05)), ("yaw +0.3rad", EEDelta(dyaw=0.3))]

    def measured():
        return MotionController._measured_quantities(env.env, env._obs)

    for label, delta in probes:
        env.reset(init_idx, seed)
        before = measured()
        result = env.step(delta, 1)
        after = measured()
        expected_xyz = np.array([before[k] for k in "xyz"]) / 100 + [delta.dx, delta.dy, delta.dz]
        actual_xyz = np.array([after[k] for k in "xyz"]) / 100
        expected_rot = MotionController._rpy_to_matrix(
            np.array([before[k] for k in ("roll", "pitch", "yaw")]) +
            [delta.droll, delta.dpitch, delta.dyaw])
        actual_rot = MotionController._rpy_to_matrix([after[k] for k in ("roll", "pitch", "yaw")])
        pos_error = float(np.linalg.norm(actual_xyz - expected_xyz))
        rot_error = float(np.arccos(np.clip((np.trace(expected_rot.T @ actual_rot) - 1) / 2, -1, 1)))
        rows.append(dict(probe=label, delta=asdict(delta), before=before, after=after,
                         position_error_m=pos_error, rotation_error_rad=rot_error,
                         native_steps=result.sim_steps, outcome=env.last_outcome,
                         passed=bool(pos_error <= pos_tol_m and rot_error <= rot_tol_rad
                                     and 0 < result.sim_steps <= 100)))

    env.reset(init_idx, seed)
    env.step(EEDelta(dz=0.05), 1)
    for t, (label, change) in enumerate([("close", -1), ("hold closed", 0), ("open", 1), ("hold open", 0)], 2):
        before = env.gripper_width()
        result = env.step(EEDelta(dgrip=change), t)
        after = env.gripper_width()
        passed = ((after < 0.015 and before - after > 0.04) if change < 0 else
                  (after > 0.06 and after - before > 0.04) if change > 0 else
                  abs(after - before) < 0.005)
        rows.append(dict(probe=label, width_change=change, before_m=before, after_m=after,
                         native_steps=result.sim_steps, outcome=env.last_outcome,
                         passed=bool(passed and 0 < result.sim_steps <= 100)))
    return dict(task_id=env.task_id, init_idx=init_idx, seed=seed,
                position_tolerance_m=pos_tol_m, rotation_tolerance_rad=rot_tol_rad,
                checks=rows, passed=all(row["passed"] for row in rows))


def summarize_demo_timelines(rows):
    """Separate replay success from oracle agreement; missing coverage cannot pass."""
    tasks = {}
    for tid in sorted({row["task_id"] for row in rows}):
        group = [row for row in rows if row["task_id"] == tid]
        successful = [row for row in group if row["success_step"] is not None]
        fractions = []
        for idx in range(len(group[0]["stages"])):
            values = [row["stage_first_true"][idx] / row["success_step"] for row in successful
                      if row["success_step"] and row["stage_first_true"][idx] is not None]
            fractions.append(float(np.mean(values)) if values else None)
        tasks[str(tid)] = dict(demos=len(group), successful_replays=len(successful),
                               checked_states=sum(r["checked_states"] for r in group),
                               oracle_mismatches=sum(len(r["oracle_mismatch_steps"]) for r in group),
                               mean_stage_completion_fraction=fractions, stages=group[0]["stages"])
    return dict(demos=len(rows), successful_replays=sum(r["success_step"] is not None for r in rows),
                checked_states=sum(r["checked_states"] for r in rows),
                oracle_mismatches=sum(len(r["oracle_mismatch_steps"]) for r in rows), tasks=tasks)
