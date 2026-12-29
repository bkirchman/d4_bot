from dataclasses import replace

import pytest

from d4_bot.planner import LoopFacts, RulePlanner
from d4_bot.skill_result import to_skill_result


def facts(stage, **changes):
    base = LoopFacts(stage, 0, 0, 0, 0, 0, None, False, 0, 1, 3, 5, False, True,
                     300, 30, 15, 2, 2, 3, 10)
    return replace(base, **changes)


def test_choose_first_accepted_or_none():
    from d4_bot.planner import WhisperChoice
    from d4_bot.skill_result import SkillResult

    result = SkillResult("SELECT", "ok", "surveyed", False, 0, 0, 1,
                         {"candidates": [{"visited": False}, {"accepted": True}, {"accepted": True}]})
    assert RulePlanner().choose_whisper(result) == WhisperChoice(1, "first_accepted")
    assert RulePlanner().choose_whisper(replace(result, facts={"candidates": []})) == WhisperChoice(
        None, "none_accepted")


@pytest.mark.parametrize("stage,outcome,child,expected", [
    ("TOWN", "in_town", {}, "FAVORS"),
    ("TOWN", "not_in_town", {}, "TOWN"),
    ("FAVORS", "favors_read", {"favors": 10}, "TURN_IN"),
    ("FAVORS", "favors_read", {"favors": 9}, "SELECT"),
    ("TURN_IN", "turnin_done", {}, "FAVORS"),
    ("TURN_IN", "timeout", {}, "STOP"),
    ("SELECT", "ready_to_travel", {}, "TRAVEL"),
    ("SELECT", "walk", {}, "TRAVEL"),
    ("SELECT", "arrived_no_pin", {}, "TOWN"),
    ("SELECT", "no_whisper_found", {}, "FAVORS"),
    ("SELECT", "pan_failed", {}, "FAVORS"),
    ("TRAVEL", "arrived", {}, "CLEAR"),
    ("TRAVEL", "guide_lost", {}, "TOWN"),
    ("TRAVEL", "pin_not_reached", {}, "TOWN"),
    ("TRAVEL", "whisper_complete", {}, "STOP"),
    ("CLEAR", "whisper_complete", {}, "STOP"),
    ("CLEAR", "no_targets", {}, "TOWN"),
    ("TOWN", "character_dead", {}, "STOP"),
])
def test_transition_rows(stage, outcome, child, expected):
    from types import SimpleNamespace

    result = to_skill_result(stage, SimpleNamespace(**child), outcome, 0, 1, 1.0)
    assert RulePlanner().decide(result, facts(stage)).next_stage == expected


def test_world_return_decisions():
    planner = RulePlanner()
    assert planner.decide_world_return("CLEAR", True, facts("CLEAR")).resume_stage
    assert planner.decide_world_return("CLEAR", False, facts("CLEAR")).count_failure
    assert planner.decide_world_return("CLEAR", False, facts("CLEAR", cycle_silenced=True)).next_stage == "TOWN"
    assert planner.decide_world_return("CLEAR", False, facts("CLEAR", consecutive_failures=2)).stop_reason == "max_consecutive_failures"


def test_decision_thresholds_and_side_effects():
    from types import SimpleNamespace

    planner = RulePlanner()
    def decide(stage, outcome, child=None, **changes):
        return planner.decide(to_skill_result(stage, child or SimpleNamespace(), outcome, 0, 1, 1),
                              facts(stage, **changes))

    assert decide("TOWN", "not_in_town", town_attempts=1, consecutive_failures=2).stop_reason == "town_unreachable"
    assert decide("TOWN", "not_in_town", consecutive_failures=2).stop_reason == "max_consecutive_failures"
    assert decide("TOWN", "in_town").reset_town_attempts
    assert decide("TURN_IN", "turnin_done").count_turnin
    assert decide("TURN_IN", "timeout").count_failure
    assert decide("TRAVEL", "pin_not_reached", pin_lost_streak=4).stop_reason == "pin_lost_repeated"
    assert decide("TRAVEL", "arrived").reset_pin_lost
    complete = decide("CLEAR", "whisper_complete", max_cycles=2)
    assert complete.cycle_complete and complete.reset_pin_lost and complete.next_stage == "TOWN"
    assert decide("CLEAR", "no_targets", consecutive_failures=2).stop_reason == "max_consecutive_failures"
    assert decide("SELECT", "pan_failed", consecutive_failures=2).close_map_and_wait_seconds == 30
    assert decide("SELECT", "pan_failed", consecutive_failures=2).stop_reason == "max_consecutive_failures"
    select = SimpleNamespace(record={"seed_bearing": (2.0, 5.0)},
                             select=SimpleNamespace(visits=1, rejects=[]))
    seeded = decide("SELECT", "arrived_no_pin", select, seed_walk_enabled=True, pin_lost_restart=False)
    assert seeded.next_stage == "CLEAR" and seeded.seed_bearing == (2.0, 5.0)
    select.record["seed_bearing"] = None
    assert decide("SELECT", "arrived_no_pin", select, seed_walk_enabled=True,
                  pin_lost_restart=False).close_map_and_wait_seconds == 30


@pytest.mark.parametrize("rejects,retries,expected_wait,retry", [
    ([{"reason": "expiry_unread"}], 0, 15, True),
    ([{"reason": "pan_wrong_card"}], 0, 15, True),
    ([{"reason": "expiry_short"}], 0, 300, False),
    ([{"reason": "expiry_unread"}], 3, 300, False),
    ([], 0, 300, False),
])
def test_unread_expiry_decisions(rejects, retries, expected_wait, retry):
    from types import SimpleNamespace

    child = SimpleNamespace(record={}, select=SimpleNamespace(visits=1, rejects=rejects))
    result = to_skill_result("SELECT", child, "no_whisper_found", 0, 1, 1)
    decision = RulePlanner().decide(result, facts("SELECT", unread_retries=retries))
    assert decision.close_map_and_wait_seconds == expected_wait
    assert decision.unread_retry is retry and not decision.count_failure


def test_configured_thresholds():
    from types import SimpleNamespace

    planner = RulePlanner()
    failure = to_skill_result("TOWN", SimpleNamespace(), "not_in_town", 0, 1, 1)
    assert planner.decide(failure, facts("TOWN", max_town_attempts=1)).stop_reason == "town_unreachable"
    favors = to_skill_result("FAVORS", SimpleNamespace(favors=8), "favors_read", 0, 1, 1)
    assert planner.decide(favors, facts("FAVORS", turnin_favors=8)).next_stage == "TURN_IN"


def test_injected_planner_and_world_return_log():
    import io
    import json

    from test_whisper_loop import Rig, _world_return

    class RecordingPlanner(RulePlanner):
        def __init__(self):
            self.world_calls = []

        def decide_world_return(self, stage, tracker_incomplete, loop_facts):
            self.world_calls.append((stage, tracker_incomplete))
            return super().decide_world_return(stage, tracker_incomplete, loop_facts)

    planner, log = RecordingPlanner(), io.StringIO()
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [(None,), (None,)]},
              planner=planner, planner_log_stream=log)
    rig.until(lambda: rig.loop.stage == "TRAVEL")
    while rig.loop._neutral_pending or rig.i < rig.loop._fresh_from:
        rig.tick()
    _world_return(rig)
    assert planner.world_calls == [("TRAVEL", True)]
    event = json.loads(log.getvalue().splitlines()[-1])
    assert event["result"]["outcome"] == "left_world"
    assert event["decision"]["resume_stage"] is True


def test_runner_uses_configured_turnin_threshold(tmp_path, monkeypatch):
    from test_run_whisper_loop import test_real_child_factories_share_survival
    import run_whisper_loop as runner

    load = runner.load_layered_config
    child_class = runner.ReadFavorsSkill
    seen = []

    def settings(path):
        config = load(path)
        config["whisper_loop"]["turnin_favors"] = 8
        return config

    def child(*args, **kwargs):
        seen.append(kwargs["keep_open_below"])
        return child_class(*args, **kwargs)

    monkeypatch.setattr(runner, "load_layered_config", settings)
    monkeypatch.setattr(runner, "ReadFavorsSkill", child)
    test_real_child_factories_share_survival(tmp_path, monkeypatch, True, False, 5)
    assert seen == [8]


def test_runner_planner_log(tmp_path, monkeypatch):
    import json

    from test_run_whisper_loop import test_runner_builds_stages_and_neutralizes

    test_runner_builds_stages_and_neutralizes(tmp_path, monkeypatch, 3)
    lines = (tmp_path / "run" / "planner.jsonl").read_text(encoding="utf-8").splitlines()
    decisions = [json.loads(line) for line in lines]
    assert [entry["result"]["skill"] for entry in decisions] == ["TOWN", "FAVORS", "SELECT", "TRAVEL", "CLEAR"]
    assert all(entry["event"] == "decision" and entry["planner"] == "rule" for entry in decisions)


@pytest.mark.parametrize("value", [None, "other", 1])
def test_runner_rejects_unknown_planner(monkeypatch, value):
    import test_run_whisper_loop
    import run_whisper_loop as runner

    load = runner.load_layered_config
    def config(path):
        settings = load(path)
        settings["whisper_loop"]["planner"] = value
        return settings
    monkeypatch.setattr(runner, "load_layered_config", config)
    with pytest.raises(ValueError, match="planner"):
        runner.main(["--start-delay", "0"])


def test_scripted_transition_log_and_planner_log():
    import io
    import json

    from test_whisper_loop import Rig

    planner_log = io.StringIO()
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [("arrived",)],
               "CLEAR": [("whisper_complete",)]}, planner_log_stream=planner_log)
    rig.until(lambda: rig.loop.outcome is not None)
    expected = [
        {"from": "TOWN", "to": "FAVORS", "child_outcome": "in_town", "favors": None, "elapsed_s": 0},
        {"from": "FAVORS", "to": "SELECT", "child_outcome": "favors_read", "favors": 5, "elapsed_s": 4},
        {"from": "SELECT", "to": "TRAVEL", "child_outcome": "ready_to_travel", "favors": 5, "elapsed_s": 4},
        {"from": "TRAVEL", "to": "CLEAR", "child_outcome": "arrived", "favors": 5, "elapsed_s": 4},
        {"from": "CLEAR", "to": "TOWN", "child_outcome": "whisper_complete", "favors": 5, "elapsed_s": 4,
         "completion_reason": None},
        {"from": "TOWN", "to": "STOP", "child_outcome": "max_cycles", "favors": 5, "elapsed_s": 0},
    ]
    for event in expected:
        event.update(cycle=1, consecutive_failures=0, pin_lost_streak=0)
    assert rig.log.getvalue() == "".join(json.dumps(event, sort_keys=True, allow_nan=False) + "\n" for event in expected)
    decisions = [json.loads(line) for line in planner_log.getvalue().splitlines()]
    assert [entry["result"]["outcome"] for entry in decisions] == [
        "in_town", "favors_read", "ready_to_travel", "arrived", "whisper_complete"]
    assert all(entry["event"] == "decision" and entry["planner"] == "rule" for entry in decisions)
    assert decisions[-1]["decision"]["cycle_complete"] is True