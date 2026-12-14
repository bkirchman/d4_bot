import io
import json
from collections import defaultdict, deque
from types import SimpleNamespace

import pytest

from framework.interfaces import Action, StampedFrame
from d4_bot.processors.whisper_loop import NEUTRAL, WhisperLoop


class Updater:
    def __init__(self):
        self.calls = []
        self.mode = "IN_WORLD"
        self.tracker = None
        self.banner = None

    def update(self, frame):
        self.calls.append(frame.frame_id)
        return SimpleNamespace(screen_mode=self.mode, screen_mode_frame_id=frame.frame_id,
                               frame_id=frame.frame_id, timestamp=frame.timestamp,
                               whisper_silenced=self.banner, whisper_silenced_frame_id=frame.frame_id,
                               objective_tracker=self.tracker,
                               objective_tracker_frame_id=self.tracker.frame_id if self.tracker is not None else frame.frame_id)


class Survival:
    def __init__(self):
        self.terminal = None
        self.expected_absence_until = None

    def check_terminal(self, frame, state):
        return self.terminal or ("character_dead" if state.screen_mode == "DEATH" else None)

    def expect_absence_until(self, timestamp):
        self.expected_absence_until = timestamp

    def clear_expected_absence(self):
        self.expected_absence_until = None

    def clear_left_world(self):
        self.terminal = None


class Child:
    def __init__(self, stage, outcome, favors=None, waypoint_active=False, seed=None):
        self.stage, self.result, self.favors = stage, outcome, favors
        self.waypoint_active = waypoint_active
        self.outcome = self.terminal_status = None
        self.record = {"whisper": {"title": "Cull A"}, "waypoint": {"travel_title": "Town"}, "seed_bearing": seed}
        self.kwargs = {}
        self.select = SimpleNamespace(visits=2, rejects=[{"title": "Cull Missed",
                                      "reason": "pan_wrong_card", "position": (700, 500),
                                      "expiry_minutes": 12}])
        self.frames = []

    def step(self, frame, state, services):
        self.frames.append(frame.frame_id)
        if self.stage in ("TRAVEL", "CLEAR"):
            self.terminal_status = self.result
        else:
            self.outcome = self.result
        return None


class Rig:
    def __init__(self, scripted, *, survival=None, **kwargs):
        self.queues = {stage: deque(values) for stage, values in scripted.items()}
        self.children = defaultdict(list)
        self.updaters = {name: Updater() for name in ("town", "favors", "turnin", "map", "field")}
        self.survival = survival or Survival()
        def factory(stage):
            def create(**factory_kwargs):
                values = self.queues[stage].popleft() if self.queues.get(stage) else ("unused",)
                child = Child(stage, *values)
                child.kwargs = factory_kwargs
                self.children[stage].append(child)
                return child
            return create
        self.log = io.StringIO()
        self.loop = WhisperLoop(self.updaters, {name: factory(name) for name in
            ("TOWN", "FAVORS", "TURN_IN", "SELECT", "TRAVEL", "CLEAR")},
            self.survival, {"button_2": 1, "button_2_duration": 80}, latency_frames=2,
            loop_margin_frames=1, max_cycles=kwargs.pop("max_cycles", 1),
            max_wall_seconds=1000, log_stream=self.log, **kwargs)
        self.i = 0

    def tick(self, timestamp=None):
        frame = StampedFrame(self.i, self.i if timestamp is None else timestamp, None)
        self.i += 1
        return self.loop.process(frame, {})

    def until(self, condition, limit=200):
        for _ in range(limit):
            if condition():
                return
            self.tick()
        pytest.fail("condition not reached")


def test_happy_path_and_handoff():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [("arrived",)],
               "CLEAR": [("whisper_complete",)]})
    rig.tick()
    assert rig.loop.stage == "FAVORS"
    assert rig.tick().payload == NEUTRAL
    rig.tick()
    rig.tick()
    assert not rig.children["FAVORS"][0].frames
    rig.tick()
    assert rig.children["FAVORS"][0].frames == [4]
    rig.until(lambda: rig.loop.outcome is not None)
    assert rig.loop.outcome == "max_cycles"
    assert rig.loop.cycles_completed == 1
    assert len(rig.loop.records) == 1
    transitions = [json.loads(line) for line in rig.log.getvalue().splitlines()]
    assert all(event["cycle"] == 1 for event in transitions)
    assert rig.loop.records[0]["whisper_title"] == "Cull A"
    for frame_id in range(rig.i):
        assert sum(frame_id in updater.calls for updater in rig.updaters.values()) == 1


def test_turnin_and_failure():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 10), ("favors_read", 5)],
               "TURN_IN": [("turnin_done",)], "SELECT": [("ready_to_travel",)]})
    rig.until(lambda: rig.loop.stage == "TRAVEL")
    assert rig.loop.turnins == 1
    bad = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 10)],
               "TURN_IN": [("reward_dialog_missing",)]})
    bad.until(lambda: bad.loop.outcome is not None)
    assert bad.loop.outcome == "turnin_failed"


def test_terminal_input_then_neutral_then_latency_gate():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)]})
    town = rig.loop.child
    def finish_with_input(frame, state, services):
        town.outcome = "in_town"
        return Action(frame.frame_id, frame.timestamp, {"button_1": 1})
    town.step = finish_with_input
    assert rig.tick().payload == {"button_1": 1}
    assert rig.tick().payload == NEUTRAL
    rig.tick()
    rig.tick()
    assert rig.children["FAVORS"][0].frames == []
    rig.tick()
    assert rig.children["FAVORS"][0].frames == [4]


def test_no_whisper_closes_once_and_waits():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("no_whisper_found",)]})
    rig.loop.consecutive_failures = 2
    rig.updaters["map"].mode = "MAP"
    rig.until(lambda: rig.loop._close_pending)
    event = json.loads(rig.log.getvalue().splitlines()[-1])
    assert event == {"event": "select_end", "outcome": "no_whisper_found", "visits": 2,
                     "rejects": [{"title": "Cull Missed", "reason": "pan_wrong_card",
                                  "position": [700, 500]}]}
    assert rig.tick().payload == {"button_2": 1, "button_2_duration": 80}
    started = rig.loop._waiting_since
    map_calls = len(rig.updaters["map"].calls)
    assert rig.tick(timestamp=started + 299.9) is None
    assert rig.loop.stage == "SELECT"
    assert rig.tick(timestamp=started + 300) is None
    assert rig.loop.stage == "FAVORS"
    assert rig.loop.failures == 0 and rig.loop.consecutive_failures == 2
    assert len(rig.updaters["map"].calls) == map_calls
    assert len(rig.updaters["town"].calls) == 3


def test_select_failure_counts_and_waits_30_seconds():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("pan_failed",)]})
    rig.updaters["map"].mode = "MAP"
    rig.until(lambda: rig.loop._close_pending)
    assert json.loads(rig.log.getvalue().splitlines()[-1])["outcome"] == "pan_failed"
    assert rig.loop.failures == rig.loop.consecutive_failures == 1
    assert rig.tick().payload["button_2"] == 1
    started = rig.loop._waiting_since
    rig.tick(timestamp=started + 29.9)
    assert rig.loop.stage == "SELECT"
    rig.tick(timestamp=started + 30)
    assert rig.loop.stage == "FAVORS"


@pytest.mark.parametrize("rejects,wait", [
    ([{"reason": "expiry_unread", "expiry_minutes": None}] * 2, 15),
    ([{"reason": "expiry_unread"}, {"reason": "pan_target_lost"}], 15),
    ([{"reason": "pan_wrong_card"}, {"reason": "pan_target_lost"}], 15),
    ([{"reason": "expiry_unread"}, {"reason": "expiry_short", "expiry_minutes": 1}], 300),
    ([{"reason": "expiry_unread"}, {"reason": "title"}], 300),
    ([{"reason": "expiry_unread"}, {"reason": "objective"}], 300),
    ([{"reason": "pan_target_lost", "expiry_minutes": 12}], 300),
    ([], 300),
])
def test_unread_retry_closes_waits_then_reopens_via_favors(rejects, wait):
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5), ("favors_read", 5)],
               "SELECT": [("no_whisper_found",), ("ready_to_travel",)]})
    rig.updaters["map"].mode = "MAP"
    rig.until(lambda: rig.loop.stage == "SELECT")
    old = rig.loop.child
    old.select.rejects = rejects
    rig.until(lambda: rig.loop._close_pending)
    assert rig.loop._wait_seconds == wait
    assert rig.tick().payload == {"button_2": 1, "button_2_duration": 80}
    started = rig.loop._waiting_since
    frames = list(old.frames)
    assert rig.tick(timestamp=started + wait - .01) is None
    assert rig.loop.stage == "SELECT" and old.frames == frames
    assert rig.tick(timestamp=started + wait) is None
    assert rig.loop.stage == "FAVORS"
    rig.i = int(started + wait) + 1
    assert rig.tick().payload == NEUTRAL
    rig.until(lambda: rig.loop.stage == "SELECT")
    assert rig.loop.child is not old
    rig.until(lambda: rig.loop.stage == "TRAVEL")
    assert rig.loop._unread_retries == 0
    assert rig.loop.failures == rig.loop.consecutive_failures == 0


def test_three_unread_retries_then_normal_backoff():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)] * 6,
               "SELECT": [("no_whisper_found",)] * 5})
    rig.updaters["map"].mode = "MAP"
    for wait in (15, 15, 15, 300, 15):
        rig.until(lambda: rig.loop.stage == "SELECT")
        rig.loop.child.select.rejects = [{"reason": "expiry_unread"}]
        rig.until(lambda: rig.loop._close_pending)
        assert rig.loop._wait_seconds == wait
        assert rig.tick().payload["button_2"] == 1
        rig.i += wait
        rig.tick()
        assert rig.loop.stage == "FAVORS"
    events = [json.loads(line) for line in rig.log.getvalue().splitlines()]
    assert [event["attempt"] for event in events if event.get("event") == "unread_retry"] == [1, 2, 3, 1]
    assert rig.loop.failures == rig.loop.consecutive_failures == 0


@pytest.mark.parametrize("value", [0, -1, True, None, "15", float("inf"), float("nan")])
def test_invalid_unread_retry_seconds(value):
    with pytest.raises(ValueError, match="unread_retry_seconds"):
        Rig({"TOWN": [("in_town",)]}, unread_retry_seconds=value)


def test_unread_retry_seconds_override():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("no_whisper_found",)]}, unread_retry_seconds=7)
    rig.until(lambda: rig.loop.stage == "SELECT")
    rig.loop.child.select.rejects = [{"reason": "expiry_unread"}]
    rig.until(lambda: rig.loop._close_pending)
    assert rig.loop._wait_seconds == 7


def test_wait_keeps_absence_until_fresh_world_observation():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("no_whisper_found",)]})
    rig.updaters["map"].mode = "MAP"
    rig.until(lambda: rig.loop._close_pending)
    rig.tick()
    assert rig.survival.expected_absence_until is not None
    rig.tick()
    rig.tick()
    assert rig.survival.expected_absence_until is not None
    rig.tick()
    assert rig.survival.expected_absence_until is None


def test_select_failure_cap_still_closes_map():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("pan_failed",)]}, max_consecutive_failures=1)
    rig.updaters["map"].mode = "MAP"
    rig.until(lambda: rig.loop._close_pending)
    assert rig.tick().payload == {"button_2": 1, "button_2_duration": 80}
    assert rig.loop.outcome == "max_consecutive_failures"


def test_waypoint_failure_closes_and_waits():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("dialog_not_seen", None, True)]})
    rig.updaters["map"].mode = "MAP"
    rig.until(lambda: rig.loop.failures == 1)
    assert rig.loop.stage == "SELECT" and rig.loop._close_pending
    event = json.loads(rig.log.getvalue().splitlines()[-1])
    assert event["waypoint"]["travel_title"] == "Town"
    assert rig.tick().payload["button_2"] == 1
    started = rig.loop._waiting_since
    rig.tick(timestamp=started + 30)
    assert rig.loop.stage == "FAVORS"


def test_arrived_no_pin_with_seed_skips_travel_to_clear():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("arrived_no_pin", None, True, (13.0, -73.0))], "CLEAR": [("whisper_complete",)]},
              seed_walk_enabled=True, pin_lost_restart=False)
    rig.until(lambda: rig.loop.stage == "CLEAR")
    assert not rig.children["TRAVEL"]
    assert rig.children["CLEAR"][0].kwargs == {"seed_bearing": (13.0, -73.0)}
    assert json.loads(rig.log.getvalue().splitlines()[-2])["seed_bearing"] == [13.0, -73.0]
    rig.until(lambda: rig.loop.outcome is not None)
    assert rig.loop.outcome == "max_cycles" and rig.loop.cycles_completed == 1 and rig.loop.failures == 0


@pytest.mark.parametrize("seed", [None, (13.0, -73.0)])
@pytest.mark.parametrize("settings", [{}, {"seed_walk_enabled": True},
                                      {"pin_lost_restart": False}])
def test_arrived_no_pin_restarts_town_without_failure(seed, settings):
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("arrived_no_pin", None, True, seed)]}, **settings)
    rig.loop.consecutive_failures = 2
    rig.until(lambda: rig.loop.pin_lost_streak == 1)
    assert rig.loop.stage == "TOWN" and not rig.children["CLEAR"]
    assert not rig.children["TRAVEL"] and not rig.loop._close_pending
    assert rig.loop.failures == 0 and rig.loop.consecutive_failures == 2
    events = [json.loads(line) for line in rig.log.getvalue().splitlines()]
    assert events[-2]["event"] == "select_end"
    assert events[-1]["child_outcome"] == "arrived_no_pin"
    assert events[-1]["pin_lost_streak"] == 1
    assert rig.tick().payload == NEUTRAL
    rig.tick()
    rig.tick()
    assert not rig.children["TOWN"][-1].frames
    rig.tick()
    assert rig.children["TOWN"][-1].frames


@pytest.mark.parametrize("outcome", ["arrived_no_pin", "guide_lost", "pin_not_reached"])
def test_repeated_pin_loss_stops_without_failures(outcome):
    rig = Rig({"TOWN": [("in_town",)] * 5, "FAVORS": [("favors_read", 5)] * 5,
               "SELECT": [(outcome if outcome == "arrived_no_pin" else "ready_to_travel",)] * 5,
               "TRAVEL": [(outcome,)] * 5})
    rig.until(lambda: rig.loop.outcome is not None)
    assert rig.loop.outcome == "pin_lost_repeated"
    assert rig.loop.pin_lost_streak == 5
    assert rig.loop.failures == rig.loop.consecutive_failures == 0


def test_mixed_pin_losses_share_configured_cap():
    rig = Rig({"TOWN": [("in_town",)] * 2, "FAVORS": [("favors_read", 5)] * 2,
               "SELECT": [("arrived_no_pin",), ("ready_to_travel",)],
               "TRAVEL": [("guide_lost",)]}, max_consecutive_pin_lost=2)
    rig.loop.consecutive_failures = 2
    rig.until(lambda: rig.loop.outcome is not None)
    assert rig.loop.outcome == "pin_lost_repeated" and rig.loop.pin_lost_streak == 2
    assert rig.loop.failures == 0 and rig.loop.consecutive_failures == 2


def test_opted_in_seed_walk_without_bearing_keeps_failure_wait():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("arrived_no_pin", None, True)]},
              seed_walk_enabled=True, pin_lost_restart=False)
    rig.until(lambda: rig.loop._close_pending)
    assert rig.loop.failures == rig.loop.consecutive_failures == 1
    assert rig.loop.pin_lost_streak == 0
    assert not rig.children["CLEAR"]


@pytest.mark.parametrize("stage,outcome", [("TRAVEL", "arrived"),
                                          ("TRAVEL", "whisper_complete"),
                                          ("CLEAR", "whisper_complete")])
def test_progress_resets_pin_lost_streak(stage, outcome):
    rig = Rig({"TOWN": [("in_town",)] * 2, "FAVORS": [("favors_read", 5)] * 2,
               "SELECT": [("arrived_no_pin",), ("ready_to_travel",)],
               "TRAVEL": [(outcome if stage == "TRAVEL" else "arrived",)],
               "CLEAR": [("whisper_complete",)]})
    rig.until(lambda: rig.loop.pin_lost_streak == 1)
    rig.until(lambda: rig.loop.stage == stage)
    rig.loop.pin_lost_streak = 2
    rig.until(lambda: rig.loop.stage != stage)
    assert rig.loop.pin_lost_streak == 0


@pytest.mark.parametrize("key,value", [
    ("pin_lost_restart", 1), ("pin_lost_restart", "false"),
    ("seed_walk_enabled", 0), ("seed_walk_enabled", None),
    ("max_consecutive_pin_lost", True), ("max_consecutive_pin_lost", 0),
    ("max_consecutive_pin_lost", -1), ("max_consecutive_pin_lost", 1.5),
])
def test_invalid_pin_loss_config(key, value):
    with pytest.raises(ValueError, match=key):
        Rig({}, **{key: value})


def test_select_failure_wait_in_world_does_not_leave_world():
    from d4_bot.commands import build_command_registry
    from d4_bot.survival import SurvivalReflex

    survival = SurvivalReflex(build_command_registry({}), None, 0, 3.0)
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("dialog_not_seen", None, True)]}, survival=survival)
    for updater in rig.updaters.values():
        updater.mode = "IN_WORLD"
    rig.until(lambda: rig.loop._close_pending)
    start = rig.i
    while rig.loop.stage == "SELECT" and rig.i - start < 40 * 60:
        assert rig.tick(timestamp=start + (rig.i - start) / 60) is None
    assert rig.loop.stage == "FAVORS" and rig.loop.outcome is None
    assert survival.terminal_reason is None
    assert all(json.loads(line).get("to") != "STOP" for line in rig.log.getvalue().splitlines())


def test_town_closes_map_before_child():
    rig = Rig({"TOWN": [("in_town",)]})
    rig.updaters["town"].mode = "MAP"
    assert rig.tick().payload["button_2"] == 1
    assert not rig.children["TOWN"][0].frames
    rig.updaters["town"].mode = "IN_WORLD"
    rig.tick()
    rig.tick()
    assert not rig.children["TOWN"][0].frames
    rig.tick()
    assert rig.children["TOWN"][0].frames == [3]


def test_town_failure_retries_once():
    rig = Rig({"TOWN": [("teleport_not_started",), ("arrival_timeout",)]})
    rig.until(lambda: rig.loop.outcome is not None)
    assert len(rig.children["TOWN"]) == 2
    assert rig.loop.outcome == "town_unreachable"


def test_three_failures_stop():
    rig = Rig({"TOWN": [("in_town",)] * 3, "FAVORS": [("favors_read", 5)] * 3,
               "SELECT": [("ready_to_travel",)] * 3, "TRAVEL": [("stuck_unrecoverable",)] * 3})
    rig.until(lambda: rig.loop.outcome is not None)
    assert rig.loop.outcome == "max_consecutive_failures"
    assert rig.loop.failures == 3


def test_success_resets_failures():
    rig = Rig({"TOWN": [("in_town",)] * 4, "FAVORS": [("favors_read", 5)] * 3,
               "SELECT": [("ready_to_travel",)] * 3,
               "TRAVEL": [("stuck_unrecoverable",), ("arrived",), ("stuck_unrecoverable",)],
               "CLEAR": [("whisper_complete",)]}, max_cycles=2)
    rig.until(lambda: rig.loop.cycles_completed == 1)
    assert rig.loop.consecutive_failures == 0
    rig.until(lambda: rig.loop.failures == 2)
    assert rig.loop.consecutive_failures == 1
    assert rig.loop.outcome is None


@pytest.mark.parametrize("stage", ["TOWN", "FAVORS", "TURN_IN", "SELECT", "TRAVEL", "CLEAR"])
def test_death_stops(stage):
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 10 if stage == "TURN_IN" else 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [("arrived",)]})
    rig.until(lambda: rig.loop.stage == stage)
    rig.survival.terminal = "character_dead"
    rig.tick()
    assert rig.loop.outcome == "character_dead"


def test_left_world_in_travel_waits_for_return():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [("left_world",)]})
    rig.until(lambda: rig.loop._world_wait_started is not None)
    rig.survival.terminal = "left_world"
    rig.until(lambda: rig.loop.stage == "TOWN")
    assert rig.loop.failures == 1 and rig.loop.outcome is None


def _world_return(rig, *, counts=(10, 50), age=0):
    from d4_bot.objective_tracker import ObjectiveTrackerResult

    field = rig.updaters["field"]
    field.tracker = (None if counts is None else ObjectiveTrackerResult(
        *counts, "Slay Demons", rig.i, rig.i - age))
    field.mode = "UNKNOWN"
    rig.survival.terminal = "left_world"
    assert rig.tick().payload == NEUTRAL
    started = rig.loop._world_wait_started
    field.tracker = None
    rig.tick()
    rig.tick()
    field.mode = "MENU_OTHER"
    rig.tick()
    field.mode = "IN_WORLD"
    rig.tick()
    rig.tick()
    assert rig.loop._world_wait_started is None
    return started


@pytest.mark.parametrize("stage", ["TRAVEL", "CLEAR"])
@pytest.mark.parametrize("silenced", [False, True])
def test_world_return_resumes_same_stage_and_preserves_cycle(stage, silenced):
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [("arrived",), (None,)],
               "CLEAR": [(None,), (None,)]})
    rig.until(lambda: rig.loop.stage == stage)
    # Finish the handoff so the sample is at/after the input freshness boundary.
    while rig.loop._neutral_pending or rig.i < rig.loop._fresh_from:
        rig.tick()
    child, record, completion = rig.loop.child, rig.loop._record, rig.loop._cycle_completion
    rig.loop._cycle_silenced = silenced
    started = _world_return(rig, age=30)
    assert rig.loop.stage == stage and rig.loop.child is not child
    assert rig.loop.failures == rig.loop.consecutive_failures == 0
    assert rig.loop._record is record and rig.loop._cycle_completion is completion
    assert record["resumes"] == 1 and rig.loop._cycle_silenced is silenced
    events = [json.loads(line) for line in rig.log.getvalue().splitlines()]
    returned = next(e for e in events if e.get("event") == "world_return")
    resumed = events[-1]
    assert returned["screen_modes"] == ["UNKNOWN", "MENU_OTHER", "IN_WORLD"]
    assert returned["left_world_seconds"] == rig.i - 1 - started
    assert resumed == {"event": "resume_after_world_return", "stage": stage, "done": 10,
                       "total": 50, "resume": 1, "left_world_seconds": returned["left_world_seconds"],
                       "screen_modes": returned["screen_modes"]}
    assert rig.tick().payload == NEUTRAL
    rig.tick()
    rig.tick()
    assert not rig.loop.child.frames
    rig.tick()
    assert rig.loop.child.frames


@pytest.mark.parametrize("counts,age,cap", [
    ((50, 50), 0, 2), ((10, 50), 30.01, 2), (None, 0, 2), ((10, 50), 0, 0),
])
def test_world_return_without_eligible_tracker_keeps_town_failure(counts, age, cap):
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [(None,)]},
              max_resumes_per_cycle=cap)
    rig.until(lambda: rig.loop.stage == "TRAVEL")
    while rig.loop._neutral_pending or rig.i < rig.loop._fresh_from:
        rig.tick()
    _world_return(rig, counts=counts, age=age)
    assert rig.loop.stage == "TOWN"
    assert rig.loop.failures == rig.loop.consecutive_failures == 1
    assert rig.loop._record["resumes"] == 0
    event = next(json.loads(line) for line in rig.log.getvalue().splitlines()
                 if json.loads(line).get("event") == "world_return")
    assert event["left_world_seconds"] > 0
    assert event["screen_modes"] == ["UNKNOWN", "MENU_OTHER", "IN_WORLD"]


def test_world_return_resume_cap_per_cycle():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [(None,)] * 3})
    rig.until(lambda: rig.loop.stage == "TRAVEL")
    for attempt in range(3):
        while rig.loop._neutral_pending or rig.i < rig.loop._fresh_from:
            rig.tick()
        _world_return(rig)
        assert rig.loop.stage == ("TRAVEL" if attempt < 2 else "TOWN")
    assert rig.loop._record["resumes"] == 2
    assert rig.loop.failures == rig.loop.consecutive_failures == 1


def test_world_return_retains_read_from_before_tracker_disappears():
    from d4_bot.objective_tracker import ObjectiveTrackerResult

    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [(None,), (None,)]})
    rig.until(lambda: rig.loop.stage == "TRAVEL")
    while rig.loop._neutral_pending or rig.i < rig.loop._fresh_from:
        rig.tick()
    rig.updaters["field"].tracker = ObjectiveTrackerResult(10, 50, "Slay Demons", rig.i, rig.i)
    rig.tick()
    _world_return(rig, counts=None)
    assert rig.loop.stage == "TRAVEL"
    assert rig.loop._record["resumes"] == 1 and rig.loop.failures == 0


def test_resumed_cycle_completion_records_count_and_resets_next_cycle():
    rig = Rig({"TOWN": [("in_town",)] * 2, "FAVORS": [("favors_read", 5)] * 2,
               "SELECT": [("ready_to_travel",)] * 2, "TRAVEL": [(None,), ("arrived",), (None,)],
               "CLEAR": [("whisper_complete",)]}, max_cycles=2)
    rig.until(lambda: rig.loop.stage == "TRAVEL")
    while rig.loop._neutral_pending or rig.i < rig.loop._fresh_from:
        rig.tick()
    _world_return(rig)
    rig.until(lambda: rig.loop.cycles_completed == 1)
    assert rig.loop.records[0]["resumes"] == 1
    assert rig.loop._record["resumes"] == 0
    rig.until(lambda: rig.loop.stage == "TRAVEL")
    assert rig.loop.failures == 0


@pytest.mark.parametrize("value", [-1, True, 1.5, None, "2"])
def test_invalid_resume_cap(value):
    with pytest.raises(ValueError, match="max_resumes_per_cycle"):
        Rig({}, max_resumes_per_cycle=value)


def test_left_world_timeout_stops():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [("arrived",)]})
    rig.until(lambda: rig.loop.stage == "CLEAR")
    rig.updaters["field"].mode = "UNKNOWN"
    rig.survival.terminal = "left_world"
    rig.tick()
    rig.tick(timestamp=rig.loop._world_wait_started + 30)
    assert rig.loop.outcome == "left_world"


def test_death_during_world_wait_stops():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("walk",)], "TRAVEL": [("arrived",)]})
    rig.until(lambda: rig.loop.stage == "CLEAR")
    rig.survival.terminal = "left_world"
    assert rig.tick().payload == NEUTRAL
    rig.updaters["field"].mode = "DEATH"
    rig.tick()
    assert rig.loop.outcome == "character_dead"


def test_whisper_complete_in_travel_counts_cycle():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("walk",)], "TRAVEL": [("whisper_complete",)]})
    rig.until(lambda: rig.loop.outcome is not None)
    assert rig.loop.outcome == "max_cycles" and rig.loop.cycles_completed == 1


@pytest.mark.parametrize("counts,banner,expected", [
    ((48, 150), True, None), (None, True, "banner"),
    ((150, 150), True, "banner_tracker"), ((150, 150), False, "tracker"),
])
def test_world_return_uses_guarded_cycle_completion(counts, banner, expected):
    from d4_bot.objective_tracker import ObjectiveTrackerResult

    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("walk",)], "TRAVEL": [("arrived",)], "CLEAR": [(None,)]})
    rig.until(lambda: rig.loop.stage == "CLEAR")
    field = rig.updaters["field"]
    while rig.loop._neutral_pending or rig.i < rig.loop._fresh_from:
        rig.tick()
    field.banner = banner
    for _ in range(3):
        field.tracker = (None if counts is None else
                         ObjectiveTrackerResult(*counts, "Slay Demons", rig.i, rig.i))
        rig.tick()
    assert rig.loop._cycle_silenced is (expected is not None)
    rig.survival.terminal = "left_world"
    rig.until(lambda: rig.loop._world_wait_started is not None)
    rig.until(lambda: rig.loop.stage == "TOWN")
    assert rig.loop.failures == (1 if expected is None else 0)


@pytest.mark.parametrize("stage", ["TRAVEL", "CLEAR"])
def test_loop_completion_reason_is_logged(stage):
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("walk",)], "TRAVEL": [("whisper_complete" if stage == "TRAVEL" else "arrived",)],
               "CLEAR": [("whisper_complete",)]})
    rig.until(lambda: rig.loop.stage == stage)
    clear_log = io.StringIO()
    rig.loop.clear_log_stream = clear_log
    rig.loop.child.completion_reason = "tracker"
    rig.until(lambda: rig.loop.outcome is not None)
    events = [json.loads(line) for line in rig.log.getvalue().splitlines()]
    event = next(event for event in events if event.get("child_outcome") == "whisper_complete")
    assert event["completion_reason"] == "tracker"
    if stage == "TRAVEL":
        outcome = json.loads(clear_log.getvalue().splitlines()[-1])
        assert outcome["outcome"] == "whisper_complete" and outcome["completion_reason"] == "tracker"


def test_wall_timeout_uses_frame_timestamps():
    rig = Rig({"TOWN": [("in_town",)]})
    rig.tick(timestamp=0)
    rig.tick(timestamp=1000)
    assert rig.loop.outcome == "max_wall_seconds"


@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf"), "30"])
def test_invalid_select_failure_wait(value):
    with pytest.raises(ValueError, match="select_failure_wait_seconds"):
        Rig({"TOWN": [("in_town",)]}, select_failure_wait_seconds=value)
