import json

import pytest

from scripts.run_eval import check_shard
from stagecompact.actions import format_action
from stagecompact.analysis.diagnose import diagnose_episode
from stagecompact.analysis.report import load, main_table, plots, require_complete
from stagecompact.clients import Completion, MockClient
from stagecompact.context_policy import StageCompaction
from stagecompact.loop import LoopConfig, run_condition, run_episode
from stagecompact.schema import CONDITIONS, AuxiliaryCall, EpisodeRecord, RoundRecord, append_episode, read_episodes
from stagecompact.shadow import parse_judge

from .fake_env import FakeEnv, slow_controller


def test_compaction_recomputes_room_after_a_long_action():
    class Client:
        limits = []

        def chat(self, messages, purpose="act", max_tokens=None, **kwargs):
            if purpose == "note":
                return Completion("First object placed.", None, 9_800, 5)
            self.limits.append(max_tokens)
            action = format_action({"x": 2.0})
            if len(self.limits) == 1:
                return Completion(action, "r" * 20_000, 700, 5_000, 4_950)
            if len(self.limits) == 2:
                return Completion(action, "r" * 12_600, 6_000, 3_200, 3_150)
            return Completion("end test", None, 4_500, 2)

    client = Client()
    ep = run_episode(FakeEnv(targets=((0.06, 0, 0), (0, 1, 0))), client, StageCompaction(), "SYS", 0, 0,
                     LoopConfig(context_limit=10_000, max_new_tokens=9_500, fallback_budget=9_900))
    assert ep.n_compactions == 1
    assert len(client.limits) == 3
    assert client.limits[2] > client.limits[1]
    assert ep.outcome == "unparseable"


@pytest.mark.parametrize("note,status", [
    (Completion("", "unfinished reasoning", 1_000, 50, finish_reason="length"), "truncated"),
    (Completion(" ", None, 1_000, 1), "invalid"),
    (ValueError("maximum context length exceeded"), "context_limit"),
])
def test_bad_note_keeps_history_and_episode_continues(note, status):
    class Client(MockClient):
        just_attempted_note = False
        saw_preserved_history = False

        def chat(self, messages, purpose="act", **kwargs):
            if purpose == "note":
                self.just_attempted_note = True
                if isinstance(note, Exception):
                    raise note
                return note
            if self.just_attempted_note:
                # Before the first boundary, multiple rounds were needed to reach the first object.
                assert len([m for m in messages if m["role"] == "assistant"]) >= 2
                self.saw_preserved_history = True
                self.just_attempted_note = False
            return super().chat(messages, purpose=purpose, **kwargs)

    env = FakeEnv()
    client = Client(controller=slow_controller(env), reasoning_tokens_mean=100, reasoning_tokens_sd=0)
    policy = StageCompaction()
    ep = run_episode(env, client, policy, "SYS", 0, 0, LoopConfig(context_limit=100_000))
    assert ep.success and ep.n_compactions == 0 and ep.notes == []
    assert client.saw_preserved_history
    # an empty or cut-off note is asked for again (LoopConfig.note_attempts); a server refusal is not
    tries = LoopConfig().note_attempts if status in ("truncated", "invalid") else 1
    assert [c.status for c in ep.auxiliary_calls] == [status] * tries
    assert ep.rounds[-1].stage_idx == 1


def test_note_connection_failure_leaves_episode_available_for_resume(tmp_path):
    class Client(MockClient):
        fail_second_note = True
        notes = 0

        def chat(self, messages, purpose="act", **kwargs):
            if purpose == "note":
                self.notes += 1
                if self.fail_second_note and self.notes == 2:
                    raise ConnectionError("Connection reset while checking context length")
            return super().chat(messages, purpose=purpose, **kwargs)

    env = FakeEnv()
    client = Client(controller=slow_controller(env), reasoning_tokens_mean=100, reasoning_tokens_sd=0)
    path = tmp_path / "episodes.jsonl"
    episodes = [(0, 0, 0), (0, 1, 0)]

    with pytest.raises(ConnectionError, match="Connection reset"):
        run_condition(lambda _: env, client, StageCompaction(), "SYS", episodes, path, verbose=False)
    assert [ep.episode_id for ep in read_episodes(path)] == ["0-0-0"]

    client.fail_second_note = False
    run_condition(lambda _: env, client, StageCompaction(), "SYS", episodes, path, verbose=False)
    assert [(ep.episode_id, ep.n_compactions) for ep in read_episodes(path)] == [("0-0-0", 1), ("0-1-0", 1)]


def test_judge_accepts_formatting_and_explanation():
    assert parse_judge("Yes, it is complete") is True
    assert parse_judge("**Yes**") is True
    assert parse_judge("**No.** The object is outside the basket.") is False
    assert parse_judge("Maybe yes") is None
    assert parse_judge("Yes and no") is None


def test_shadow_plan_is_blind_and_usage_includes_terminal_judgment():
    class Client(MockClient):
        def chat(self, messages, purpose="act", **kwargs):
            if purpose == "shadow_plan":
                prompt = json.dumps(messages)
                assert "Stages of this task:" not in prompt
                assert FakeEnv.instruction in prompt
            if purpose == "note":
                return Completion("Object placed in basket.", None, 25_000, 8, cached_tokens=24_500)
            return super().chat(messages, purpose=purpose, **kwargs)

    env = FakeEnv()
    client = Client(controller=slow_controller(env), reasoning_tokens_mean=100, reasoning_tokens_sd=0,
                    judge=lambda i: env.sat[i], flip_prob=0.0)
    ep = run_episode(env, client, StageCompaction(), "SYS", 0, 0, LoopConfig(context_limit=100_000, shadow=True))
    assert ep.success and ep.rounds[-1].shadow_truth is True and ep.rounds[-1].shadow_done is True
    assert ep.meta["note_reprocessed"] == 500
    assert ep.meta["context_limit"] == 100_000
    assert ep.peak_context == 25_008
    assert ep.total_generated == sum(c.completion_tokens for c in [*ep.rounds, *ep.auxiliary_calls])
    assert ep.total_reprocessed == sum(c.reprocessed_tokens for c in [*ep.rounds, *ep.auxiliary_calls])
    assert EpisodeRecord.from_dict(json.loads(ep.to_json())) == ep


@pytest.mark.parametrize("has_goal_ids", [True, False])
def test_progress_after_switching_goals(has_goal_ids):
    ep = EpisodeRecord("0-0-0", "full_history", 0, "task", 0, 0, outcome="context_limit")
    for t in range(1, 25):
        ep.rounds.append(RoundRecord(
            t, 100, 100, progress=0.05 if t == 1 else 1.2 - (t - 2) * 0.04,
            progress_goal=(("first" if t == 1 else "second") if has_goal_ids else None),
            predicates={"first": t >= 2, "second": False}, ee_pos=[0.01 * t, 0, 0], action={"x": t}))
    assert diagnose_episode(ep).label == "progressing"


def test_final_report_and_shards_reject_incomplete_or_duplicate_ids(tmp_path):
    paths = []
    for c in CONDITIONS:
        path = tmp_path / f"{c}.jsonl"
        paths.append(path)
        append_episode(path, EpisodeRecord("0-0-0", c, 0, "task", 0, 0))
    complete = load(paths)
    require_complete(complete, 1)
    assert len({line.count("|") for line in main_table(complete).splitlines()}) == 1
    with pytest.raises(ValueError, match="expected 2 episodes"):
        require_complete(complete, 2)
    with pytest.raises(ValueError, match="missing IDs"):
        check_shard(paths[0], CONDITIONS[0], {"0-0-0", "0-1-0"}, complete=True)
    complete["stage_compaction"]["0-0-0"].meta["shadow"] = True
    with pytest.raises(ValueError, match="shadow diagnostics"):
        require_complete(complete, 1)
    ep = complete["drop_reasoning"].pop("0-0-0")
    complete["drop_reasoning"]["0-1-0"] = ep
    with pytest.raises(ValueError, match="IDs differ"):
        require_complete(complete, 1)
    append_episode(paths[0], complete["full_history"]["0-0-0"])
    with pytest.raises(ValueError, match="Duplicate episode ID"):
        load(paths)
    with pytest.raises(ValueError, match="duplicate IDs"):
        check_shard(paths[0], CONDITIONS[0], {"0-0-0"}, complete=True)


def test_report_counts_non_ok_calls_and_rejects_old_request_errors():
    by_cond = {c: {"0-0-0": EpisodeRecord("0-0-0", c, 0, "task", 0, 0)} for c in CONDITIONS}
    ep = by_cond["stage_compaction"]["0-0-0"]
    ep.auxiliary_calls.extend([AuxiliaryCall("note", 1), AuxiliaryCall("note", 2, "truncated"),
                               AuxiliaryCall("note", 3, "no_context_room")])
    header, _, *rows = main_table(by_cond).splitlines()
    columns = [column.strip() for column in header.strip("|").split("|")]
    stage_row = next(row for row in rows if row.startswith("| stage_compaction "))
    assert stage_row.strip("|").split("|")[columns.index("Aux calls non-OK")].strip() == "2"
    require_complete(by_cond, 1)
    ep.auxiliary_calls.append(AuxiliaryCall("note", 4, "request_error:ConnectionError"))
    with pytest.raises(ValueError, match="rerun episodes with auxiliary request errors"):
        require_complete(by_cond, 1)


def test_context_plot_uses_logged_limit_and_labels_old_log_default(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    original = Axes.axhline
    limits = []

    def record_limit(self, y, *args, **kwargs):
        limits.append((y, kwargs["label"]))
        return original(self, y, *args, **kwargs)

    monkeypatch.setattr(Axes, "axhline", record_limit)
    episode = EpisodeRecord("0-0-0", "full_history", 0, "task", 0, 0, meta={"context_limit": 65_536})
    legacy = EpisodeRecord("0-1-0", "full_history", 0, "task", 1, 0)
    plots({"full_history": {e.episode_id: e for e in [episode, legacy]}}, tmp_path)
    assert limits == [(65.536, "Limit (65.536k)"), (260.096, "Default limit for old logs (260.096k)")]


def test_task_lists_accept_ranges_and_commas():
    from scripts.run_eval import rng
    assert rng("0-9") == list(range(10))
    assert rng("9") == [9]
    assert rng("3,5,7,9") == [3, 5, 7, 9]
    assert rng("0-2,5") == [0, 1, 2, 5]


def test_nocap_merge_uses_only_uncapped_episodes_from_both_rerun_folders(tmp_path, monkeypatch, capsys):
    import scripts.nocap as nocap

    def add(folder, c, tasks, outcome="success", last_tokens=300):
        for task in tasks:
            e = EpisodeRecord(f"{task}-0-0", c, task, "task", 0, 0, outcome=outcome)
            e.rounds.append(RoundRecord(1, 100, last_tokens))
            append_episode(tmp_path / f"{c}_xhigh_{folder}init0" / "episodes.shard0.jsonl", e)

    monkeypatch.setattr(nocap, "LOGS", tmp_path)
    out = tmp_path / "merged"
    for c in CONDITIONS:
        add("", c, [t for t in range(10) if t not in (3, 5)])
        add("", c, (3, 5), "unparseable", nocap.CAP)
        add("nocap_", c, (3, 5), "context_limit")
        add("nocap_remaining_", c, (0, 1, 2, 4, 6, 7, 8), "step_budget")
    assert nocap.cap_tasks(0, "drop_reasoning") == [3, 5]
    assert nocap.merge([0], out) == 1      # task 9 only has a capped run: not used, nothing written
    assert "full_history init 0: tasks 9" in capsys.readouterr().out
    assert not list(out.glob("*.jsonl"))

    for c in CONDITIONS:
        add("nocap_remaining_", c, (9,), "step_budget")
    assert nocap.main(["merge", "--inits", "0", "--out", str(out)]) == 0
    merged = load(sorted(out.glob("*.jsonl")))
    require_complete(merged, 10)
    assert {e.outcome for e in merged["full_history"].values()} == {"context_limit", "step_budget"}

    add("nocap_", "full_history", (0,))    # the same episode in both folders
    with pytest.raises(SystemExit, match="already run"):
        nocap.merge([0], out)
