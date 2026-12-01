"""Compare legacy and repaired native-action replay; no learned model is invoked.

Use separate Python environments to compare MuJoCo versions. See docs/PERSON3.md.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--libero-root", type=Path, required=True)
    ap.add_argument("--datasets-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases-json", type=Path, help="Optional list of {task_id, demo} cases")
    ap.add_argument("--demos-per-task", type=int, default=10)
    ap.add_argument("--variants", nargs="+", choices=["baseline", "sync_arm", "sync_arm_open"],
                    default=["baseline", "sync_arm", "sync_arm_open"])
    args = ap.parse_args()
    if args.demos_per_task < 1:
        ap.error("--demos-per-task must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(args.out.resolve().with_suffix(".config")))
    sys.path.insert(0, str(args.libero_root.resolve()))
    from stagecompact.libero_env import (EnvConfig, LiberoLongEnv, localize_demo_xml,
                                          restore_demo_controller, setup_libero_config)
    setup_libero_config(str(args.libero_root.resolve()), str(args.datasets_dir.resolve()))
    import mujoco
    import robosuite
    from libero.libero import get_libero_path
    cases = (json.loads(args.cases_json.read_text()) if args.cases_json else
             [dict(task_id=t, demo=f"demo_{i}") for t in range(10) for i in range(args.demos_per_task)])
    rows = []
    for tid in sorted({case["task_id"] for case in cases}):
        env = LiberoLongEnv(tid, EnvConfig(include_images=False))
        try:
            paths = list(args.datasets_dir.rglob(f"{env.task_name}_demo.hdf5"))
            if len(paths) != 1:
                raise ValueError(f"Expected one demo file for task {tid}, found {paths}")
            with h5py.File(paths[0], "r") as f:
                for case in [c for c in cases if c["task_id"] == tid]:
                    group = f["data"][case["demo"]]
                    actions, states = group["actions"][:], group["states"][:]
                    xml = localize_demo_xml(group.attrs["model_file"], str(Path(robosuite.__file__).parent),
                                             get_libero_path("assets"))
                    for variant in args.variants:
                        env.env.seed(0)
                        env.env.reset()
                        env.env.reset_from_xml_string(xml)
                        env.env.sim.reset()
                        env._obs = env.env.set_init_state(states[0])
                        ctrl = env.env.robots[0].controller
                        cached_error = float(np.linalg.norm(
                            ctrl.ee_pos - env.env.sim.data.get_site_xpos(ctrl.eef_name)))
                        if variant != "baseline":
                            restore_demo_controller(env.env, 1.0 if variant == "sync_arm_open" else None)
                        success, first_error, max_error, mismatches, early = None, None, 0., 0, []
                        nq = env.env.sim.model.nq
                        for i, action in enumerate(actions):
                            # No recorded state is restored after the initial state.
                            env.env.step(action)
                            ok = env.task_success()
                            mismatches += all(env.predicates().values()) != ok
                            if ok and success is None:
                                success = i + 1
                            if i + 1 < len(states):
                                actual = env.env.sim.get_state().flatten()
                                error = float(np.linalg.norm(actual[1:1+nq] - states[i+1, 1:1+nq]))
                                if first_error is None:
                                    first_error = error
                                max_error = max(max_error, error)
                                if i < 5:
                                    early.append(error)
                        row = dict(task_id=tid, demo=case["demo"], variant=variant,
                                   mujoco=mujoco.__version__, robosuite=robosuite.__version__,
                                   success_step=success, cached_pose_error_m=cached_error,
                                   first_qpos_error=first_error, max_qpos_error=max_error,
                                   early_qpos_errors=early, oracle_mismatches=int(mismatches),
                                   final_predicates=env.predicates())
                        rows.append(row)
                        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
                        print(tid, case["demo"], variant, "success@", success, flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
