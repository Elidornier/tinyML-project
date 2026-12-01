"""Reproducible Person 3 checks: stages, pose executor, demo oracle, mock logs.

Run from the repo root; see docs/PERSON3.md for setup and full commands.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--libero-root", required=True)
    ap.add_argument("--datasets-dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("logs/person3"))
    ap.add_argument("--sections", nargs="+", choices=["stages", "pose", "demos", "smoke"],
                    default=["stages", "pose", "demos", "smoke"])
    ap.add_argument("--demos-per-task", type=int, default=10)
    ap.add_argument("--replay-mode", choices=["states", "actions"], default="states",
                    help="Recorded states isolate oracle validation; actions also measure physics replay drift")
    ap.add_argument("--initial-gripper-command", type=float, default=None,
                    help="Optional known Panda opening in [-1,1]; 1=open. Defaults to leaving it unchanged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inits", type=int, default=3, help="Number of initial states for smoke runs")
    args = ap.parse_args()
    if args.demos_per_task < 1 or args.inits < 1:
        ap.error("demo and init counts must be positive")
    if "demos" in args.sections and args.datasets_dir is None:
        ap.error("--datasets-dir is required for demo checks")
    root = Path(args.libero_root).resolve()
    sys.path.insert(0, str(root))
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(args.out.resolve() / "libero_config"))
    from stagecompact.libero_env import (EnvConfig, LiberoLongEnv, ScriptedPickPlace,
                                          demo_stage_timeline, list_tasks, setup_libero_config)
    from stagecompact.validation import pose_executor_checks, summarize_demo_timelines
    setup_libero_config(str(root), str(args.datasets_dir) if args.datasets_dir else None)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = list_tasks()
    versions = {}
    for name in ["numpy", "robosuite", "mujoco", "torch", "h5py"]:
        versions[name] = importlib.metadata.version(name)
    summary_path = args.out / "validation_summary.json"
    report = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    previous_sections = report.get("requested_sections", [])
    report.update(python=sys.version, platform=sys.platform, versions=versions, seed=args.seed,
                  libero_commit=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
                  requested_sections=list(dict.fromkeys([*previous_sections, *args.sections])))
    cfg = EnvConfig(include_images=False)
    if "stages" in args.sections:
        inventory = []
        for task in tasks:
            env = LiberoLongEnv(task["task_id"], cfg)
            try:
                inventory.append(dict(task_id=env.task_id, task_name=env.task_name,
                                      instruction=env.instruction, goal=env.goal,
                                      stages=[asdict(s) for s in env.stages()]))
                print(env.task_id, env.instruction, [s.text for s in env.stages()], flush=True)
            finally:
                env.close()
        write_json(args.out / "stage_inventory.json", inventory)
        report["stage_tasks"] = len(inventory)
    if "pose" in args.sections:
        env = LiberoLongEnv(0, cfg)
        try:
            pose = pose_executor_checks(env, seed=args.seed)
        finally:
            env.close()
        write_json(args.out / "pose_executor_checks.json", pose)
        report["pose_passed"] = pose["passed"]
        print("Pose checks:", pose["passed"], flush=True)
    if "demos" in args.sections:
        import h5py
        rows = []
        files = list(args.datasets_dir.rglob("*.hdf5"))
        for task in tasks:
            matches = [p for p in files if p.name == f'{task["name"]}_demo.hdf5']
            if len(matches) != 1:
                raise ValueError(f'Expected one demo file for {task["name"]}; found {matches}')
            path = matches[0]
            with h5py.File(path) as f:
                keys = sorted(f["data"], key=lambda k: int(k.rsplit("_", 1)[-1]))[:args.demos_per_task]
            if len(keys) != args.demos_per_task:
                raise ValueError(f"{path}: expected {args.demos_per_task} demos, found {len(keys)}")
            env = LiberoLongEnv(task["task_id"], cfg)
            try:
                for key in keys:
                    row = demo_stage_timeline(env, str(path), key, seed=args.seed, replay_mode=args.replay_mode,
                                              initial_gripper_command=args.initial_gripper_command)
                    rows.append(row)
                    write_json(args.out / "demo_stage_timelines.json", rows)
                    print(task["task_id"], key, "success@", row["success_step"],
                          "oracle mismatches", row["oracle_mismatch_steps"], flush=True)
            finally:
                env.close()
        report["demo_summary"] = summarize_demo_timelines(rows)
        report["oracle_passed"] = bool(len(rows) == len(tasks) * args.demos_per_task and
                                       all(r["oracle_agrees"] and r["success_step"] is not None for r in rows))
    if "smoke" in args.sections:
        from stagecompact.clients import MockClient
        from stagecompact.context_policy import make_policy
        from stagecompact.loop import LoopConfig, run_condition
        from stagecompact.schema import read_episodes
        prompt = (Path(__file__).resolve().parents[1] / "prompts/pear_libero_system.txt").read_text()
        report["smoke"] = {}
        for condition in ["full_history", "drop_reasoning", "stage_compaction"]:
            controller = ScriptedPickPlace(None)
            current = None
            def make_env(tid):
                nonlocal current
                if current is None or current.task_id != tid:
                    if current is not None:
                        current.close()
                    current = LiberoLongEnv(tid, cfg)
                    controller.env = current
                return current
            client = MockClient(controller=controller, reasoning_tokens_mean=3200,
                                judge=lambda i: current.stage_holds(current.stages()[i]))
            path = args.out / f"mock_{condition}.jsonl"
            episodes = [(t["task_id"], i, args.seed) for t in tasks for i in range(args.inits)]
            try:
                run_condition(make_env, client, make_policy(condition), prompt, episodes, path,
                              LoopConfig(shadow=True))
            finally:
                if current is not None:
                    current.close()
            rows = list(read_episodes(path))
            expected = {f"{tid}-{init}-{seed}" for tid, init, seed in episodes}
            if (len(rows) != len(expected) or {r.episode_id for r in rows} != expected or
                    any(r.condition != condition for r in rows)):
                raise ValueError(f"Incomplete, duplicated or incompatible mock log: {path}")
            report["smoke"][condition] = dict(episodes=len(rows), successes=sum(e.success for e in rows),
                                               compactions=sum(e.n_compactions for e in rows),
                                               outcomes=dict(Counter(e.outcome for e in rows)))
        report["smoke_passed"] = all(not any(row["outcomes"].get(k) for k in ("error", "unparseable"))
                                     for row in report["smoke"].values())
    write_json(args.out / "validation_summary.json", report)
    if (("pose" in args.sections and report.get("pose_passed") is False) or
            ("demos" in args.sections and report.get("oracle_passed") is False)):
        return 1
    if "smoke" in args.sections and not report["smoke_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
