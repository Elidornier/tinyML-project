import json
import math

import pytest

from stagecompact.actions import check_action, format_action, parse_response, to_delta
from stagecompact.analysis.diagnose import diagnose_all, summarize
from stagecompact.analysis.report import main as report_main
from stagecompact.analysis.stats import mcnemar, min_lopsided_split, wilson
from stagecompact.clients import MockClient
from stagecompact.context_policy import PEAR_REMINDER, DropReasoning, FullHistory, Observation, StageCompaction
from stagecompact.loop import LoopConfig, run_condition, run_episode
from stagecompact.prefix_cache import PrefixCacheSim
from stagecompact.schema import read_episodes
from stagecompact.shadow import parse_judge, parse_plan, plan_agreement
from stagecompact.stages import (StageTracker, bddl_goal_predicates, bddl_language, humanize_object,
                                 stages_from_bddl, stages_from_goal)

from .fake_env import FakeEnv, slow_controller

BDDL = """
(define (problem LIBERO_Living_Room_Tabletop_Manipulation)
  (:domain robosuite)
  (:language put both the alphabet soup and the tomato sauce in the basket)
  (:regions
    (basket_init_region (:target living_room_table) (:ranges ((-0.01 0.25 0.01 0.27))))
  )
  (:fixtures living_room_table - living_room_table)
  (:objects alphabet_soup_1 - alphabet_soup tomato_sauce_1 - tomato_sauce basket_1 - basket)
  (:obj_of_interest alphabet_soup_1 tomato_sauce_1 basket_1)
  (:init (On alphabet_soup_1 living_room_table_alphabet_soup_init_region))
  (:goal
    (And (In alphabet_soup_1 basket_1_contain_region) (In tomato_sauce_1 basket_1_contain_region))
  )
)
"""

BDDL_ONE = BDDL.replace("(And (In alphabet_soup_1 basket_1_contain_region) (In tomato_sauce_1 basket_1_contain_region))",
                        "(And (In black_book_1 desk_caddy_1_back_contain_region))")


# ---------------------------------------------------------------- stages

def test_bddl_parse():
    assert bddl_language(BDDL).startswith("put both the alphabet soup")
    g = bddl_goal_predicates(BDDL)
    assert g == [("in", "alphabet_soup_1", "basket_1_contain_region"),
                 ("in", "tomato_sauce_1", "basket_1_contain_region")]
    st = stages_from_bddl(BDDL)
    assert [s.text for s in st] == ["put the alphabet soup in the basket", "put the tomato sauce in the basket"]


def test_single_goal_motion_phases():
    st = stages_from_bddl(BDDL_ONE)
    assert [s.kind for s in st] == ["motion:reach", "motion:grasp", "motion:transport", "motion:place", "motion:release"]
    assert "back contain of the desk caddy" in st[3].text or "desk caddy" in st[3].text


def test_humanize():
    assert humanize_object("wooden_cabinet_1_bottom_region") == "bottom drawer of the wooden cabinet"
    assert humanize_object("flat_stove_1_cook_region") == "flat stove"
    assert humanize_object("moka_pot_2") == "moka pot"


def test_tracker_unordered_and_final_check():
    st = stages_from_bddl(BDDL)
    holds = {0: False, 1: False}
    tr = StageTracker(st, lambda s: holds[s.idx])
    assert tr.update(False).completed == []
    holds[1] = True                       # second sub-goal done first
    ev = tr.update(False)
    assert ev.completed == [1] and ev.boundary and tr.current == 0
    holds[0] = True
    assert tr.update(False).completed == [0] and tr.all_done
    holds[1] = False                      # knocked over
    ev = tr.update(False)
    assert ev.reopened == 1 and not ev.boundary and tr.current == 1
    holds[1] = True
    assert tr.update(False).completed == [1]


def test_tracker_ordered_skip_ahead():
    st = stages_from_bddl(BDDL_ONE)
    holds = {i: False for i in range(5)}
    tr = StageTracker(st, lambda s: holds[s.idx])
    holds[0] = True
    assert tr.update(False).completed == [0]
    holds[2] = True                       # transport already true -> grasp completed too
    assert tr.update(False).completed == [1, 2]


# ---------------------------------------------------------------- policies + cache

def _obs(t):
    return Observation(f'{{"t": {t}}}', images=["<a>", "<b>"], image_tokens=256, t=t)


def _run_rounds(pol, n, start=1):
    for t in range(start, start + n):
        pol.record_round("r" * 4 * 3000, "```json\n{}\n```", _obs(t))


def test_full_vs_drop():
    st = stages_from_bddl(BDDL)
    f, d = FullHistory(), DropReasoning()
    for p in (f, d):
        p.reset("SYS", "do it", _obs(0), st)
        _run_rounds(p, 5)
    assert f.est_tokens() > d.est_tokens() + 5 * 2900
    assert "rrrr" in json.dumps(f.messages()) and "rrrr" not in json.dumps(d.messages())
    assert len(f.messages()) == 1 + 1 + 2 * 5


def test_compaction_and_cache():
    st = stages_from_bddl(BDDL)
    p = StageCompaction()
    p.reset("SYS", "do it", _obs(0), st)
    sim = PrefixCacheSim(block_size=1)
    costs = []
    for t in range(1, 7):
        costs.append(sim.call(p.segments()))
        p.record_round(f"reason{t} " * 3000, "```json\n{}\n```", _obs(t))
    # within a stage only the new round is reprocessed
    assert all(c.reprocessed_tokens < 8000 for c in costs[1:])
    before = p.est_tokens()
    p.compact(["Stage 1 (soup): done, gripper above basket."], [True, False], 1)
    after = p.est_tokens()
    assert after < before / 3
    msgs = p.messages()
    assert "[done] put the alphabet soup" in msgs[1]["content"][0]["text"]
    assert "Progress notes" in msgs[1]["content"][0]["text"]
    assert "reason6" in json.dumps(msgs) and "reason5" not in json.dumps(msgs)   # last full round kept
    assert len(msgs) == 1 + 1 + 2                                                 # p | l+S+N+o_t | r_t,a_t | o_t+1
    c = sim.call(p.segments())
    assert c.reprocessed_tokens > 0.9 * c.prompt_tokens                          # one miss per boundary
    p.record_round("next " * 3000, "```json\n{}\n```", _obs(7))
    c2 = sim.call(p.segments())
    assert c2.reprocessed_tokens < 8000                                          # cache works again


def test_fallback():
    st = stages_from_bddl(BDDL)
    p = StageCompaction()
    p.reset("SYS", "do it", _obs(0), st)
    _run_rounds(p, 6)
    n = p.est_tokens()
    assert p.maybe_fallback(budget_tokens=n - 1)
    assert p.est_tokens() < n / 3
    assert sum("rrrr" in json.dumps(m) for m in p.messages()) == 1               # only last round's reasoning
    assert not p.maybe_fallback(budget_tokens=10**9)


# ---------------------------------------------------------------- parsing / stats / shadow

def test_parse_response():
    full = '{"arm": {"x": -2, "y": 0, "z": 1.5, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": -1}}'
    p = parse_response(f"<think>move left</think>\nOk.\n```json\n{full}\n```")
    assert p.reasoning == "move left"
    assert math.isclose(p.delta.dx, -0.02) and math.isclose(p.delta.dz, 0.015) and p.delta.dgrip == -1
    assert parse_response("no action here").delta is None
    assert parse_response("```json\n{bad json\n```").action is None
    p2 = parse_response(f"```json\n{full}\n```", reasoning_field="think")
    assert p2.reasoning == "think" and math.isclose(p2.delta.dx, -0.02)


def test_action_schema_is_pears():
    """PEAR ends the episode on an action that is not exactly its schema; so do we."""
    ok = {"arm": {"x": 1, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0.1}, "gripper": {"width": 0}}
    assert check_action(ok) is None and to_delta(ok).dyaw == 0.1
    missing = {"arm": {"x": 1, "z": 0}, "gripper": {"width": 0}}
    extra = {**ok, "base": {"x": 0}}
    not_number = {"arm": {**ok["arm"], "x": True}, "gripper": {"width": 0}}
    infinite = {"arm": {**ok["arm"], "x": float("inf")}, "gripper": {"width": 0}}
    for bad in (missing, extra, not_number, infinite, {"x": 1}, [1]):
        assert check_action(bad) is not None and to_delta(bad) is None
    assert parse_response('```json\n{"arm": {"x": 1}, "gripper": {"width": 0}}\n```').delta is None
    assert math.isclose(to_delta({"x": 1}, strict=False).dx, 0.01)       # the lenient mapping is still there
    assert parse_response(format_action({"x": 1.0}, 1.0)).delta.dgrip == 1.0   # the mock writes valid actions


def test_pear_prompt_layout():
    """System prompt carries the task; a user turn is state + reminder, then a label before each frame."""
    o = Observation('{"arm": {}}', images=["<a>", "<b>"], image_tokens=258, t=0,
                    reminder=PEAR_REMINDER, image_labels=["agentview", "wrist"])
    pol = FullHistory()
    pol.reset("PROTOCOL\n\n## TASK\n\n{instruction}\n", "put the bowl on the plate", o)
    sys_msg, user = pol.messages()
    assert sys_msg["content"].endswith("## TASK\n\nput the bowl on the plate\n")
    parts = user["content"]
    assert parts[0] == {"type": "text", "text": '{"arm": {}}\n\n' + PEAR_REMINDER}      # no "Task:" header
    assert [x.get("text") for x in parts[1:]] == ["[agentview]", None, "[wrist]", None]
    pol.record_round("because", "```json\n{}\n```", o)
    a = pol.messages()[2]
    assert a["content"] == "```json\n{}\n```" and a["reasoning_content"] == "because"     # field mode is the default
    dr = DropReasoning()
    dr.reset("S {instruction}", "t", o)
    dr.record_round("because", "```json\n{}\n```", o)
    assert "reasoning_content" not in dr.messages()[2]
    legacy = FullHistory()
    legacy.reset("no slot", "do it", o)                                   # a prompt without the slot keeps the header
    assert legacy.messages()[1]["content"][0]["text"].startswith("Task: do it\n\n")


def test_stats():
    p, lo, hi = wilson(16, 30)
    assert 0.35 < lo < 0.37 and 0.69 < hi < 0.71
    pr = mcnemar([True] * 10 + [False] * 10, [True] * 8 + [False] * 2 + [True] * 9 + [False])
    assert (pr.only_a, pr.only_b) == (2, 9) and pr.p_exact < 0.07
    assert min_lopsided_split(10) == 9


def test_shadow_parsers():
    assert parse_plan("1. put soup in basket\n2) put sauce in basket") == ["put soup in basket", "put sauce in basket"]
    assert parse_judge("Yes.") is True and parse_judge("no") is False and parse_judge("maybe") is None
    a = plan_agreement(["put the soup in basket", "put sauce in basket"],
                       ["put the alphabet soup in the basket", "put the tomato sauce in the basket"], thresh=0.3)
    assert a["same_count"] and a["coverage"] == 1.0


# ---------------------------------------------------------------- end to end

SYS = "You are controlling a robot."


def _client(env, **kw):
    return MockClient(controller=slow_controller(env), reasoning_tokens_mean=3200, reasoning_tokens_sd=0, **kw)


def test_end_to_end_three_conditions(tmp_path):
    cfg = LoopConfig(context_limit=60_000, fallback_budget=45_000, step_budget=10_000, shadow=True)
    out = tmp_path / "logs.jsonl"
    for pol in (FullHistory(), DropReasoning(), StageCompaction()):
        env = FakeEnv()
        client = _client(env, judge=lambda i, env=env: env.sat[i], flip_prob=0.0)
        run_condition(lambda _t, env=env: env, client, pol, SYS, [(0, 0, 0), (0, 1, 1)], str(out), cfg,
                      verbose=False)
    eps = {(e.condition, e.episode_id): e for e in read_episodes(out)}
    assert eps[("full_history", "0-0-0")].outcome == "context_limit"
    sc = eps[("stage_compaction", "0-0-0")]
    assert sc.outcome == "success" and sc.n_compactions == 1 and sc.peak_context < 60_000
    assert eps[("drop_reasoning", "0-0-0")].outcome == "success"
    # perfect judge -> perfect shadow stats
    js = [(r.shadow_done, r.shadow_truth) for r in sc.rounds if r.shadow_truth is not None]
    assert js and all(a == b for a, b in js)
    report_main([str(out), "--out", str(tmp_path / "res")])
    assert (tmp_path / "res" / "report.md").exists()


def test_resume_skips_done(tmp_path):
    out = tmp_path / "l.jsonl"
    env = FakeEnv()
    run_condition(lambda _t: env, _client(env), FullHistory(), SYS, [(0, 0, 0)], str(out),
                  LoopConfig(context_limit=10**6), verbose=False)
    run_condition(lambda _t: env, _client(env), FullHistory(), SYS, [(0, 0, 0), (0, 1, 1)], str(out),
                  LoopConfig(context_limit=10**6), verbose=False)
    assert [e.episode_id for e in read_episodes(out)] == ["0-0-0", "0-1-1"]


def test_final_check_reopen_logged():
    env = FakeEnv(undo_at_round=30)
    ep = run_episode(env, _client(env, ), StageCompaction(), SYS, 0, 0,
                     LoopConfig(context_limit=10**6, step_budget=10**6, max_rounds=60))
    assert ep.outcome in ("success", "step_budget")


def test_diagnose_stuck_vs_progressing():
    cfg = LoopConfig(context_limit=150_000, step_budget=10**6)
    env = FakeEnv()
    stuck = run_episode(env, _client(env, stuck_prob=1.0), FullHistory(), SYS, 0, 0, cfg)
    env2 = FakeEnv()
    prog = run_episode(env2, MockClient(controller=slow_controller(env2, step_cm=0.3),
                                        reasoning_tokens_sd=0), FullHistory(), SYS, 0, 1, cfg)
    assert stuck.outcome == prog.outcome == "context_limit"
    d = {x.episode_id: x.label for x in diagnose_all([stuck, prog])}
    assert d["0-0-0"] == "stuck", d
    assert d["0-0-1"] == "progressing", d
    s = summarize(diagnose_all([stuck, prog]))
    assert s["stuck"] == 1 and s["progressing"] == 1


# ---------------------------------------------------------------- Person 1 gate check

class _CachingClient:
    """MockClient plus a server-style `cached_tokens`: the previous action call's prompt + output is cached."""

    def __init__(self, inner):
        self.inner, self.prev = inner, 0

    def reset(self, seed=None):
        self.inner.reset(seed)
        self.prev = 0

    def chat(self, messages, purpose="act", **kw):
        c = self.inner.chat(messages, purpose=purpose, **kw)
        if purpose == "act":
            c.cached_tokens = min(self.prev, c.prompt_tokens - 1)
            self.prev = c.prompt_tokens + c.completion_tokens
        return c


def test_gate_check(tmp_path, capsys):
    from stagecompact.analysis.gate import main as gate_main
    cfg = LoopConfig(context_limit=10**6, step_budget=10_000)
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    for pol in (FullHistory(), StageCompaction()):
        env = FakeEnv()
        run_condition(lambda _t, env=env: env, _CachingClient(_client(env)), pol, SYS, [(0, 0, 0)], str(good), cfg,
                      verbose=False)
    env = FakeEnv()
    run_condition(lambda _t: env, _client(env), FullHistory(), SYS, [(0, 0, 0)], str(bad), cfg, verbose=False)

    assert gate_main([str(good)]) == 0
    out = capsys.readouterr().out
    assert "Gate 1: PASS" in out and "Gate 2: PASS" in out
    assert gate_main([str(bad)]) == 1
    assert "no server-reported cached_tokens" in capsys.readouterr().out


# ---------------------------------------------------------------- pilot fixes (2026-12-01)

class _RecordingClient:
    """MockClient that records each call's max_tokens and seed, and answers the first `bad_notes` note calls with an
    action instead of a note (what the xhigh pilot saw on task 1)."""

    def __init__(self, inner, bad_notes=0):
        self.inner, self.bad_notes, self.calls = inner, bad_notes, []

    def reset(self, seed=None):
        self.inner.reset(seed)

    def chat(self, messages, purpose="act", max_tokens=None, seed=None, **kw):
        self.calls.append((purpose, max_tokens, seed))
        c = self.inner.chat(messages, purpose=purpose, max_tokens=max_tokens, **kw)
        if purpose == "note" and self.bad_notes:
            self.bad_notes -= 1
            c.text = '```json\n{"arm": {}, "gripper": {}}\n```'
        return c


def test_no_cap_per_reply_by_default():
    # PEAR has no per-turn cap: an action call may use all the context room left
    env = FakeEnv()
    client = _RecordingClient(_client(env))
    run_episode(env, client, FullHistory(), SYS, 0, 0, LoopConfig(context_limit=10**6, max_rounds=3))
    act = [m for p, m, _ in client.calls if p == "act"]
    assert act and all(m > 900_000 for m in act)
    # an explicit cap still applies
    client = _RecordingClient(_client(env))
    run_episode(FakeEnv(), client, FullHistory(), SYS, 0, 0,
                LoopConfig(context_limit=10**6, max_rounds=3, max_new_tokens=32_768))
    assert all(m == 32_768 for p, m, _ in client.calls if p == "act")


def test_bad_note_is_asked_again():
    cfg = LoopConfig(context_limit=10**6, step_budget=10**6)
    env = FakeEnv()
    client = _RecordingClient(_client(env), bad_notes=1)
    ep = run_episode(env, client, StageCompaction(), SYS, 0, 0, cfg)
    notes = [a for a in ep.auxiliary_calls if a.purpose == "note"]
    assert [a.status for a in notes[:2]] == ["invalid", "ok"]
    assert ep.n_compactions >= 1
    seeds = [s for p, _, s in client.calls if p == "note"]
    assert seeds[0] != seeds[1]                       # the retry samples anew
    # every attempt failing leaves the stage uncompacted, as before
    env = FakeEnv()
    ep = run_episode(env, _RecordingClient(_client(env), bad_notes=10**6), StageCompaction(), SYS, 0, 0, cfg)
    assert ep.n_compactions == 0
    assert [a.status for a in ep.auxiliary_calls if a.purpose == "note"][:3] == ["invalid"] * 3
