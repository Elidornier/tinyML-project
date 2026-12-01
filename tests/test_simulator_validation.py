"""Validation bookkeeping regressions; real physics checks live in validate_simulator.py."""

import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from stagecompact.libero_env import (EnvConfig, LiberoLongEnv, ScriptedPickPlace, demo_stage_timeline,
                                     localize_demo_xml, mirror_sides, restore_demo_controller)
from stagecompact.stages import humanize_object, predicate_key, stages_from_bddl, stages_from_goal
from stagecompact.validation import pose_executor_checks, summarize_demo_timelines


class ReplayEnv:
    task_id = 0
    goal = [("in", "a", "basket"), ("in", "b", "basket")]
    def __init__(self, truths, wrong_success_at=None):
        self.truths = truths
        self.index = 0
        self.wrong_success_at = wrong_success_at
        self.inner = SimpleNamespace(object_states_dict={})
        self.env = SimpleNamespace(seed=lambda seed: None, reset=lambda: None,
                                   set_init_state=lambda state: {}, robots=[SimpleNamespace(
                                       controller=SimpleNamespace(update=lambda force: None, reset_goal=lambda: None),
                                       gripper=SimpleNamespace(current_action=np.zeros(1)))])
    def stages(self):
        return stages_from_goal(self.goal)
    def predicates(self):
        return {predicate_key(p): bool(v) for p, v in zip(self.goal, self.truths[self.index])}
    def stage_holds(self, s):
        return bool(self.truths[self.index][s.idx])
    def task_success(self):
        return all(self.truths[self.index]) or self.index == self.wrong_success_at
    def step_raw(self, action):
        self.index += 1


@pytest.fixture
def demo(tmp_path):
    path = tmp_path / "demo.hdf5"
    with h5py.File(path, "w") as f:
        group = f.create_group("data/demo_0")
        group.create_dataset("actions", data=np.zeros((3, 7)))
        group.create_dataset("states", data=np.zeros((3, 5)))
    return str(path)


def test_replay_samples_initial_truth_and_transient_goals(demo):
    env = ReplayEnv([(False, False), (True, False), (False, True), (True, True)])
    row = demo_stage_timeline(env, demo, "demo_0")
    assert row["success_step"] == 3
    assert row["checked_states"] == 4
    assert row["oracle_agrees"]
    assert row["timeline"][2]["success"] is False
    assert row["segment_steps"] == [1, 1, 1]
    assert sum(row["segment_fractions"]) == pytest.approx(1)
    assert row["timeline"][3]["reopened"] is None
    json.dumps(row, allow_nan=False)


def test_replay_preserves_step_zero(demo):
    row = demo_stage_timeline(ReplayEnv([(True, True)]), demo, "demo_0")
    assert row["success_step"] == 0
    assert row["stage_first_true"] == [0, 0]
    assert row["checked_states"] == 1
    assert row["segment_fractions"] == []
    summary = summarize_demo_timelines([row])
    assert summary["successful_replays"] == 1
    assert summary["tasks"]["0"]["mean_stage_completion_fraction"] == [None, None]


def test_replay_reports_oracle_disagreement(demo):
    row = demo_stage_timeline(ReplayEnv([(False, False), (True, False)], wrong_success_at=1), demo, "demo_0")
    assert row["oracle_agrees"] is False
    assert row["oracle_mismatch_steps"] == [1]
    assert summarize_demo_timelines([row])["oracle_mismatches"] == 1


def test_recorded_state_replay_does_not_advance_physics(tmp_path):
    path = tmp_path / "states.hdf5"
    with h5py.File(path, "w") as f:
        group = f.create_group("data/demo_0")
        group.create_dataset("actions", data=np.zeros((4, 7)))
        group.create_dataset("states", data=np.arange(4)[:, None])
    env = ReplayEnv([(False, False), (True, False), (False, True), (True, True)])
    def restore(state):
        env.index = int(state[0])
        return {}
    env.env.set_init_state = restore
    def no_physics(action):
        raise AssertionError("Recorded state replay must not run actions")
    env.step_raw = no_physics
    row = demo_stage_timeline(env, str(path), "demo_0", replay_mode="states")
    assert row["replay_mode"] == "states"
    assert row["success_step"] == 3
    assert row["oracle_agrees"]


def test_action_replay_restores_only_the_start_and_preserves_recorded_actions(tmp_path):
    path = tmp_path / "actions.hdf5"
    actions = np.arange(21, dtype=float).reshape(3, 7) / 30
    with h5py.File(path, "w") as f:
        group = f.create_group("data/demo_0")
        group.create_dataset("actions", data=actions)
        group.create_dataset("states", data=np.arange(20).reshape(4, 5))
    env = ReplayEnv([(False, False), (True, False), (False, True), (True, True)])
    restored, executed = [], []
    env.env.set_init_state = lambda state: restored.append(np.array(state)) or {}
    def step(action):
        executed.append(np.array(action))
        env.index += 1
    env.step_raw = step
    row = demo_stage_timeline(env, str(path), "demo_0", replay_mode="actions")
    assert row["success_step"] == 3
    assert row["restored_controller"]
    assert len(restored) == 1
    np.testing.assert_array_equal(executed, actions)


def test_stage_text_disambiguates_plates_without_changing_predicates():
    text = """(define (:init (On plate_1 living_room_table_plate_left_region)
                            (On plate_2 living_room_table_plate_right_region))
                     (:goal (And (On mug_1 plate_1) (On mug_2 plate_2))))"""
    stages = stages_from_bddl(text)
    assert stages[0].text == "put the mug on the left plate"
    assert stages[1].text == "put the mug on the right plate"
    assert mirror_sides(stages[0].text) == "put the mug on the right plate"
    assert stages[0].predicate == ("on", "mug_1", "plate_1")
    assert humanize_object("desk_caddy_1_back_contain_region") == "back compartment of the desk caddy"
    assert humanize_object("living_room_table_plate_right_region") == "right side of the plate"


def test_demo_xml_rebases_assets_and_preserves_fixture_pose():
    xml = '''<mujoco><asset>
        <mesh name="robot" file="/old/robosuite/models/assets/robot.stl"/>
        <texture name="scene" file="/old/chiliocosm/assets/scenes/wall.png"/>
        </asset><worldbody><body name="cabinet" pos="1 2 3"/></worldbody></mujoco>'''
    rebased = localize_demo_xml(xml, "/new/robosuite", "/new/libero/assets")
    assert '/new/robosuite/models/assets/robot.stl' in rebased
    assert '/new/libero/assets/scenes/wall.png' in rebased
    assert 'pos="1 2 3"' in rebased


def test_replay_restores_cached_pose_before_resetting_goal_and_opens_gripper():
    events = []
    class Controller:
        ee_pos = np.array([9., 9., 9.])
        def update(self, force):
            assert force is True
            self.ee_pos = np.array([1., 2., 3.])
            events.append("update")
        def reset_goal(self):
            self.goal_pos = self.ee_pos.copy()
            events.append("reset_goal")
    robot = SimpleNamespace(controller=Controller(), gripper=SimpleNamespace(current_action=np.zeros(1)))
    restore_demo_controller(SimpleNamespace(robots=[robot]), 1.0)
    assert events == ["update", "reset_goal"]
    np.testing.assert_array_equal(robot.controller.goal_pos, [1., 2., 3.])
    np.testing.assert_array_equal(robot.gripper.current_action, [1., -1.])


def test_replay_can_leave_an_unknown_gripper_command_unchanged():
    grip = SimpleNamespace(current_action=np.array([0.5, -0.5]))
    scene = SimpleNamespace(robots=[SimpleNamespace(gripper=grip, controller=SimpleNamespace(
        update=lambda force: None, reset_goal=lambda: None))])
    restore_demo_controller(scene, None)
    np.testing.assert_array_equal(grip.current_action, [.5, -.5])
    with pytest.raises(ValueError, match="finite"):
        restore_demo_controller(scene, float("nan"))


def test_drawer_guidance_puts_contents_before_closing():
    goal = [("close", "cabinet_1_bottom_region"), ("in", "bowl_1", "cabinet_1_bottom_region")]
    stages = stages_from_goal(goal)
    assert [s.predicate[0] for s in stages] == ["in", "close"]
    assert [s.idx for s in stages] == [0, 1]


def test_initially_true_goals_do_not_trigger_progress_notes():
    from tests.fake_env import FakeEnv, slow_controller
    from stagecompact.clients import MockClient
    from stagecompact.context_policy import StageCompaction
    from stagecompact.loop import LoopConfig, run_episode
    class InitialEnv(FakeEnv):
        def reset(self, init_idx, seed):
            obs = super().reset(init_idx, seed)
            self.sat[0] = True
            return obs
    env = InitialEnv()
    ep = run_episode(env, MockClient(controller=slow_controller(env)), StageCompaction(), "SYS", 0, 0, LoopConfig())
    assert ep.success
    assert ep.meta["initial_stage_done"] == [0]
    assert ep.n_compactions == 0


def test_scripted_controller_lifts_a_wide_grasped_object(monkeypatch):
    env = SimpleNamespace(goal=[("in", "soup", "basket")], eval_predicate=lambda p: False,
                          _obj_z0={"soup": 0.}, gripper_width=lambda: 0.063,
                          ee_pos=lambda: np.array([0., 0., 0.01]),
                          obj_pos=lambda name: np.array([0., 0., 0.]),
                          env=SimpleNamespace(robots=[SimpleNamespace(
                              gripper=SimpleNamespace(current_action=np.array([-1., 1.])))]))
    monkeypatch.setattr("stagecompact.pear_controller.MotionController._base",
                        lambda scene: (np.zeros(3), np.eye(3)))
    arm, grip = ScriptedPickPlace(env)("act", [], {})
    assert arm["z"] > 0
    assert grip == -1


@pytest.mark.parametrize("lift", [0., 0.05])
def test_motion_oracle_returns_json_serializable_bools(lift):
    env = LiberoLongEnv.__new__(LiberoLongEnv)
    env.cfg = EnvConfig(include_images=False)
    env._obj_z0 = {"book": 0.}
    env.eval_predicate = lambda p: False
    env.gripper_contact = lambda obj, both_fingers=False: True
    env.ee_pos = lambda: np.array([0., 0., lift + 0.02])
    env.obj_pos = lambda name: np.array([0., 0., lift if name == "book" else 0.])
    values = [env.stage_holds(s) for s in stages_from_goal([("in", "book", "caddy")])]
    assert all(type(value) is bool for value in values)
    json.dumps(values)


def test_off_centre_book_grasp_uses_contacts_and_release_requires_no_contact():
    env = LiberoLongEnv.__new__(LiberoLongEnv)
    env.cfg = EnvConfig(include_images=False)
    env._obj_z0 = {"book": 0.}
    env.eval_predicate = lambda p: False
    env.ee_pos = lambda: np.array([0., 0., 0.16])
    env.obj_pos = lambda name: np.array([0., 0., 0.05])
    env.gripper_contact = lambda obj, both_fingers=False: True
    stages = stages_from_goal([("in", "book", "caddy")])
    assert env.stage_holds(stages[0]) is True
    assert env.stage_holds(stages[1]) is True
    env.eval_predicate = lambda p: True
    assert env.stage_holds(stages[-1]) is False
    env.gripper_contact = lambda obj, both_fingers=False: False
    assert env.stage_holds(stages[-1]) is True


@pytest.mark.parametrize("drift,passed", [(0, True), (0.02, False)])
def test_pose_checks_detect_cross_axis_drift_and_gripper_signs(monkeypatch, drift, passed):
    class Env:
        task_id = 0
        env = None
        _obs = None
        last_outcome = "reached"
        def reset(self, init, seed):
            self.values = dict(x=0., y=0., z=100., roll=0., pitch=0., yaw=3.1, width=8.)
        def step(self, delta, t):
            for key, change in zip("xyz", [delta.dx, delta.dy, delta.dz]):
                self.values[key] += change * 100
            self.values["y"] += drift * 100
            self.values["yaw"] = (self.values["yaw"] + delta.dyaw + np.pi) % (2 * np.pi) - np.pi
            if delta.dgrip:
                self.values["width"] = 8. if delta.dgrip > 0 else 0.
            return SimpleNamespace(sim_steps=10)
        def gripper_width(self):
            return self.values["width"] / 100
    env = Env()
    monkeypatch.setattr("stagecompact.validation.MotionController._measured_quantities",
                        lambda scene, obs: env.values.copy())
    result = pose_executor_checks(env)
    assert result["passed"] is passed
    assert all(r["passed"] for r in result["checks"][4:])
