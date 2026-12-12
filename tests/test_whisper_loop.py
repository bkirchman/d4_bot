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

    def update(self, frame):
        self.calls.append(frame.frame_id)
        return SimpleNamespace(screen_mode=self.mode)


class Survival:
    def __init__(self):
        self.terminal = None

    def check_terminal(self, frame, state):
        return self.terminal or ("character_dead" if state.screen_mode == "DEATH" else None)

    def expect_absence_until(self, timestamp):
        pass

    def clear_expected_absence(self):
        pass


class Child:
    def __init__(self, stage, outcome, favors=None, waypoint_active=False):
        self.stage, self.result, self.favors = stage, outcome, favors
        self.waypoint_active = waypoint_active
        self.outcome = self.terminal_status = None
        self.record = {"whisper": {"title": "Cull A"}, "waypoint": {"travel_title": "Town"}}
        self.frames = []

    def step(self, frame, state, services):
        self.frames.append(frame.frame_id)
        if self.stage in ("TRAVEL", "CLEAR"):
            self.terminal_status = self.result
        else:
            self.outcome = self.result
        return None


class Rig:
    def __init__(self, scripted, **kwargs):
        self.queues = {stage: deque(values) for stage, values in scripted.items()}
        self.children = defaultdict(list)
        self.updaters = {name: Updater() for name in ("town", "favors", "turnin", "map", "field")}
        self.survival = Survival()
        def factory(stage):
            def create():
                values = self.queues[stage].popleft() if self.queues.get(stage) else ("unused",)
                child = Child(stage, *values)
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
               "SELECT": [("no_whisper_found",)]}, no_whisper_wait_seconds=5)
    rig.updaters["map"].mode = "MAP"
    rig.until(lambda: rig.loop._close_pending)
    assert rig.tick().payload == {"button_2": 1, "button_2_duration": 80}
    for _ in range(4):
        assert rig.tick() is None
        assert rig.loop.stage == "SELECT"
    assert rig.tick() is None
    assert rig.loop.stage == "FAVORS"
    assert rig.loop.failures == 1


def test_select_failure_cap_still_closes_map():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("no_whisper_found",)]}, max_consecutive_failures=1)
    rig.updaters["map"].mode = "MAP"
    rig.until(lambda: rig.loop._close_pending)
    assert rig.tick().payload == {"button_2": 1, "button_2_duration": 80}
    assert rig.loop.outcome == "max_consecutive_failures"


def test_waypoint_failure_returns_to_town():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("dialog_not_seen", None, True)]})
    rig.until(lambda: rig.loop.failures == 1)
    assert rig.loop.stage == "TOWN"
    assert not rig.loop._close_pending


def test_town_failure_retries_once():
    rig = Rig({"TOWN": [("teleport_not_started",), ("arrival_timeout",)]})
    rig.until(lambda: rig.loop.outcome is not None)
    assert len(rig.children["TOWN"]) == 2
    assert rig.loop.outcome == "town_unreachable"


def test_three_failures_stop():
    rig = Rig({"TOWN": [("in_town",)] * 3, "FAVORS": [("favors_read", 5)] * 3,
               "SELECT": [("ready_to_travel",)] * 3, "TRAVEL": [("pin_not_reached",)] * 3})
    rig.until(lambda: rig.loop.outcome is not None)
    assert rig.loop.outcome == "max_consecutive_failures"
    assert rig.loop.failures == 3


def test_success_resets_failures():
    rig = Rig({"TOWN": [("in_town",)] * 4, "FAVORS": [("favors_read", 5)] * 3,
               "SELECT": [("ready_to_travel",)] * 3,
               "TRAVEL": [("pin_not_reached",), ("arrived",), ("pin_not_reached",)],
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


def test_left_world_in_travel():
    rig = Rig({"TOWN": [("in_town",)], "FAVORS": [("favors_read", 5)],
               "SELECT": [("ready_to_travel",)], "TRAVEL": [("left_world",)]})
    rig.until(lambda: rig.loop.outcome is not None)
    assert rig.loop.outcome == "left_world"


def test_wall_timeout_uses_frame_timestamps():
    rig = Rig({"TOWN": [("in_town",)]})
    rig.tick(timestamp=0)
    rig.tick(timestamp=1000)
    assert rig.loop.outcome == "max_wall_seconds"
