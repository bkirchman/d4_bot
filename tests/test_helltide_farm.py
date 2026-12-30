import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import StampedFrame
from d4_bot.helltide_farm_config import load_helltide_farm_config
from d4_bot.helltide_panel import HelltidePanelResult
from d4_bot.processors.helltide_farm import HelltideFarmProcessor
from d4_bot.state import GameState


ROOT = Path(__file__).resolve().parents[1]


class Updater:
    def __init__(self):
        self.mode = "IN_WORLD"
        self.present = True
        self.cinders = 100
        self.timer = 120
        self.engaged = False
        self.panel_id = None

    def update(self, frame):
        panel_id = frame.frame_id if self.panel_id is None else self.panel_id
        panel = HelltidePanelResult(self.present, .9, self.cinders, self.timer, panel_id, panel_id)
        return GameState(frame.frame_id, frame.timestamp, False, frame.frame_id, screen_mode=self.mode,
                         screen_mode_frame_id=frame.frame_id, helltide_panel=panel,
                         helltide_panel_frame_id=panel_id, enemy_present=self.engaged,
                         enemy_present_frame_id=frame.frame_id, enemy_nearby_frame_id=frame.frame_id)


class Field:
    terminal_status = None
    mode = SimpleNamespace(value="navigate")
    non_fight = SimpleNamespace(pursuing=False, walking_no_target=False)

    def step(self, frame, state, services):
        return None


class Town:
    def __init__(self, outcome):
        self.outcome = None
        self.result = outcome
    def step(self, frame, state, services):
        self.outcome = self.result


class Rig:
    def __init__(self, latency=0, margin=0, town_results=("in_town",), **kwargs):
        self.config = replace(load_helltide_farm_config(ROOT / "configs", "s14"), **kwargs)
        self.updater = Updater()
        self.log = io.StringIO()
        self.fields = []
        self.town_results = iter(town_results)
        self.town_count = 0
        commands = CommandRegistry()
        commands.register("press_y", lambda: {"button_3": 1, "button_3_duration": 80})
        def field():
            child = Field()
            self.fields.append(child)
            return child
        def town():
            self.town_count += 1
            return Town(next(self.town_results))
        self.processor = HelltideFarmProcessor({"field": self.updater, "town": self.updater},
                                               {"field": field, "town": town}, commands, self.config,
                                               latency, margin, self.log)
        self.i = -1
        self.timestamp = -1.0
        self.actions = []

    def tick(self, dt=1):
        self.i += 1
        self.timestamp += dt
        frame = StampedFrame(self.i, self.timestamp, None)
        action = self.processor.process(frame, {"capture": SimpleNamespace(fps=10)})
        if action is not None:
            self.actions.append(action)
        return action

    def until(self, condition, limit=100):
        for _ in range(limit):
            if condition():
                return
            self.tick()
        pytest.fail(f"condition not reached; state={self.processor.state}, outcome={self.processor.outcome}")


@pytest.mark.parametrize("kind", ["cinder_target", "time_cap", "no_progress", "helltide_over"])
def test_stops_go_to_town(kind):
    kwargs = {"cinder_target": 100} if kind == "cinder_target" else (
        {"time_cap_seconds": 2} if kind == "time_cap" else
        {"no_progress_seconds": 2} if kind == "no_progress" else {})
    rig = Rig(**kwargs)
    if kind == "helltide_over":
        rig.updater.present = False
        rig.updater.timer = 30
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == kind
    assert rig.processor.town_outcome == "in_town"
    if kind == "helltide_over":
        assert rig.processor.reason == "ended"


def test_single_missing_panel_and_stale_reads_do_not_stop():
    rig = Rig()
    rig.tick()
    rig.updater.present = False
    rig.tick()
    rig.updater.present = True
    rig.tick()
    rig.updater.present = False
    rig.updater.panel_id = rig.i
    for _ in range(10):
        rig.tick()
    assert rig.processor.state == "FARM"


def test_missing_panel_with_time_remaining_reports_left_zone():
    rig = Rig()
    rig.updater.present = False
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == "helltide_over"
    assert rig.processor.reason == "left_zone"


@pytest.mark.parametrize("changes", [
    {"cinder_target": 0}, {"revive_attempts": True}, {"time_cap_seconds": float("nan")},
    {"stall_exclusion_degrees": 181}, {"navigation_overrides": {"unexpected": 1}},
    {"navigation_overrides": {"stuck_window_seconds": 0}},
])
def test_farm_config_rejects_invalid_values(changes):
    with pytest.raises(ValueError):
        Rig(**changes)


def test_rolling_restart_budget():
    rig = Rig(max_restarts=1, restart_window_seconds=5)
    rig.tick()
    rig.fields[-1].terminal_status = "travel_timeout"
    rig.tick()
    assert len(rig.fields) == 2
    for _ in range(7):
        rig.tick()
    rig.fields[-1].terminal_status = "travel_timeout"
    rig.tick()
    assert rig.processor.state == "FARM"
    rig.tick()
    rig.fields[-1].terminal_status = "travel_timeout"
    rig.tick()
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == "travel_timeout"


@pytest.mark.parametrize("outcome", ["travel_timeout", "stuck_unrecoverable", "combat_timeouts_exceeded",
                                     "mounted_at_start"])
def test_field_failure_stops_in_town(outcome):
    rig = Rig(max_restarts=0)
    rig.tick()
    rig.fields[-1].terminal_status = outcome
    rig.tick()
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == outcome
    assert rig.processor.town_outcome == "in_town"


def test_interrupted_cast_clears_and_retries():
    rig = Rig(cinder_target=100, town_results=("teleport_not_started", "in_town"))
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.town_count == 2
    assert rig.processor.outcome == "cinder_target"
    assert rig.processor.town_outcome == "in_town"


def test_no_cast_while_engaged_and_only_after_a_long_enough_gap():
    rig = Rig(cinder_target=100)
    rig.updater.engaged = True
    for _ in range(30):
        rig.tick()
    assert rig.processor.state == "TO_TOWN" and rig.town_count == 0

    def gap(seconds):
        rig.updater.engaged = False
        rig.tick()
        rig.tick(seconds)

    gap(0.3)
    assert rig.town_count == 0
    rig.updater.engaged = True
    rig.tick()
    gap(0.5)
    assert rig.town_count == 1
    assert '"event": "town_cast", "frame_id"' in rig.log.getvalue()


def test_failed_casts_retry_without_using_up_attempts():
    rig = Rig(cinder_target=100, town_attempts=3,
              town_results=("teleport_not_started",) * 5 + ("in_town",))
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.town_count == 6 and rig.processor.town_outcome == "in_town"
    assert rig.processor._town_attempts == 0
    assert rig.log.getvalue().count('"event": "town_cast_failed"') == 5


def test_last_cast_at_the_give_up_time_whatever_is_near():
    rig = Rig(cinder_target=100, town_give_up_seconds=20, town_results=("teleport_not_started",))
    rig.updater.engaged = True
    rig.until(lambda: rig.processor.state == "TO_TOWN")
    since = rig.timestamp
    rig.until(lambda: rig.town_count == 1)
    assert rig.timestamp - since == 20
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == "cinder_target"
    assert rig.processor.town_outcome == "teleport_not_started" and rig.town_count == 1


def test_revive_retry_respects_latency_and_stops_after_attempts():
    rig = Rig(latency=2, margin=1, revive_delay_seconds=1, revive_retry_seconds=1, revive_attempts=2)
    rig.tick()
    rig.updater.mode = "DEATH"
    rig.until(lambda: rig.processor._revive_attempts == 1)
    first = rig.actions[-1].frame_id
    rig.until(lambda: rig.processor._revive_attempts == 2)
    second = rig.actions[-1].frame_id
    assert second - first >= 4
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == "revive_failed"
    assert rig.town_count == 0


def test_fifth_death_resumes_sixth_goes_to_town():
    rig = Rig(revive_delay_seconds=1)
    rig.tick()
    for death in range(1, 7):
        rig.updater.mode = "DEATH"
        rig.until(lambda: rig.processor.state == "REVIVE" and rig.processor._revive_attempts == 1)
        rig.updater.mode = "IN_WORLD"
        rig.until(lambda: rig.processor.state in ("FARM", "TO_TOWN") and rig.processor.deaths == death)
        if death <= 5:
            assert rig.processor.state == "FARM"
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == "too_many_deaths"
    assert rig.processor.town_outcome == "in_town"
    assert len(rig.processor.death_records) == 6
    assert all(record["after"] == 100 for record in rig.processor.death_records)


@pytest.mark.parametrize("during_cast", [False, True])
def test_town_deaths_exhaust_attempts_then_revive(during_cast):
    rig = Rig(cinder_target=100, revive_delay_seconds=1, town_attempts=2,
              town_results=("in_town", "in_town"))
    rig.updater.engaged = not during_cast
    for attempt in (1, 2):
        rig.until(lambda: rig.processor.state == "TO_TOWN" and rig.processor._town_casting == during_cast)
        rig.updater.mode = "DEATH"
        rig.until(lambda: rig.processor.state == "REVIVE" and rig.processor._revive_attempts == 1)
        assert rig.processor._town_attempts == attempt
        rig.updater.mode = "IN_WORLD"
        if attempt == 1:
            rig.until(lambda: rig.processor.state == "TO_TOWN")
            assert rig.processor.outcome is None
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == "cinder_target"
    assert rig.processor.town_outcome == "died" and rig.processor.deaths == 2
    assert rig.town_count == (2 if during_cast else 0)


def test_left_world_wait_timeout():
    rig = Rig(world_return_timeout_seconds=3)
    rig.tick()
    rig.fields[-1].terminal_status = "left_world"
    rig.tick()
    rig.updater.mode = "UNKNOWN"
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == "left_world"


def test_left_world_recovers_with_fresh_child():
    rig = Rig()
    rig.tick()
    rig.fields[-1].terminal_status = "left_world"
    rig.tick()
    rig.until(lambda: rig.processor.state == "FARM" and len(rig.fields) == 2)
    assert rig.processor.outcome is None


def test_interrupted_during_revive_finishes_immediately():
    rig = Rig(revive_delay_seconds=1)
    rig.tick()
    rig.updater.mode = "DEATH"
    rig.until(lambda: rig.processor.state == "REVIVE")
    rig.processor.request_stop(StampedFrame(rig.i, rig.timestamp, None), "time_cap")
    rig.processor.interrupt(StampedFrame(rig.i, rig.timestamp, None))
    assert rig.processor.outcome == "interrupted" and rig.processor.town_outcome is None
    assert rig.tick() is None and rig.town_count == 0
    assert '"event": "stop"' in rig.log.getvalue()


def test_interrupted_overrides_a_just_completed_stop():
    rig = Rig(cinder_target=100)
    rig.until(lambda: rig.processor.outcome is not None)
    rig.processor.interrupt(StampedFrame(rig.i, rig.timestamp, None))
    assert rig.processor.outcome == "interrupted"


def test_new_death_during_world_stabilization_is_counted():
    rig = Rig(revive_delay_seconds=1, world_return_seconds=5)
    rig.tick()
    rig.updater.mode = "DEATH"
    rig.until(lambda: rig.processor._revive_attempts == 1)
    rig.updater.mode = "IN_WORLD"
    rig.until(lambda: rig.processor.state == "WAIT_WORLD" and rig.processor._world_seen_since is not None)
    rig.updater.mode = "DEATH"
    rig.tick()
    assert rig.processor.deaths == 2 and rig.processor.state == "REVIVE"


def test_town_death_during_stabilization_uses_an_attempt():
    rig = Rig(cinder_target=100, revive_delay_seconds=1, world_return_seconds=5, town_attempts=2)
    rig.updater.engaged = True
    rig.until(lambda: rig.processor.state == "TO_TOWN")
    rig.updater.mode = "DEATH"
    rig.until(lambda: rig.processor.state == "REVIVE" and rig.processor._revive_attempts == 1)
    rig.updater.mode = "IN_WORLD"
    rig.until(lambda: rig.processor.state == "WAIT_WORLD" and rig.processor._world_seen_since is not None)
    rig.updater.mode = "DEATH"
    rig.until(lambda: rig.processor.state == "REVIVE" and rig.processor._revive_attempts == 1)
    assert rig.processor._town_attempts == 2
    rig.updater.mode = "IN_WORLD"
    rig.until(lambda: rig.processor.outcome is not None)
    assert rig.processor.outcome == "cinder_target" and rig.processor.town_outcome == "died"
