from dataclasses import replace
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
import yaml

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import StampedFrame
from d4_bot.clear_config import load_clear_config
from d4_bot.detectors.minimap_enemy_dots import BandSummary, ClusterBearing, DotBlob, MinimapEnemyDotsResult
from d4_bot.processors.clear import ClearProcessor
from d4_bot.processors.pursue import PursueMode
from d4_bot.processors.travel import TravelMode, TravelProcessor
from d4_bot.state import GameState
from test_clear import CONFIG as CLEAR_CONFIG
from test_navigation_arrival import _make_config
from test_travel_processor import COMBAT_CONFIG, CONFIG_DIR, TRAVEL, Rig
from test_run_travel import FakeCapture
import run_clear
import run_travel


SERVICES = {"capture": SimpleNamespace(fps=60)}


def mode():
    config = {**_make_config(), "emission_interval_ms": 1, "stuck_window_ticks": 2,
              "stuck_event_budget": 4, "recovery_reverse_ticks": 4,
              "recovery_interact_press_count": 2, "recovery_interact_press_interval_ticks": 2,
              "recovery_reapproach_ticks": 3}
    commands = CommandRegistry()
    commands.register(config["steering_command"], lambda: {"move_duration": config["burst_duration_ms"]})
    commands.register("press_b", lambda: {"button_2": 1, "button_2_duration": 80})
    return PursueMode(commands, 0, config, 30, stall_exclusion_seconds=60, stall_exclusion_degrees=45)


def state(i, t, points, *, enemy=False, bar=False, health="OK"):
    blobs = tuple(DotBlob(x, y, 10, 1, band) for x, y, band in points)
    reds = [dot for dot in blobs if dot.band == "red"]
    first = min(reds, key=lambda dot: dot.dx ** 2 + dot.dy ** 2) if reds else None
    cluster = (ClusterBearing(first.dx, first.dy, (first.dx ** 2 + first.dy ** 2) ** 0.5, 1)
               if first else None)
    dots = MinimapEnemyDotsResult(len(blobs), len(blobs), enemy, {}, dots=blobs,
                                  nearest_cluster=cluster,
                                  by_band={"red": BandSummary(len(reds), len(reds), cluster)},
                                  bearing_radius_px=100)
    return GameState(i, t, True, i, screen_mode="IN_WORLD", health_status=health,
                     enemy_nearby=enemy, enemy_nearby_frame_id=i,
                     enemy_present=bar, enemy_present_frame_id=i, minimap_enemy_dots=dots)


def tick(pursue, i, t, points):
    return pursue.step(StampedFrame(i, t, None), state(i, t, points), SERVICES)


def test_exclusion_chooses_nearest_allowed_blob_not_cluster_mean():
    pursue = mode()
    pursue.note_stall((1, 0), 0)
    action = tick(pursue, 1, 1, [(50, 0, "red"), (0, 60, "red"), (10, 70, "red"),
                                  (0, -101, "red"), (0, -31, "orange")])
    assert action is not None
    assert action.payload["move_x"] == 0 and action.payload["move_y"] == 100
    assert pursue.last_bearing == (0, 60, 60)
    assert pursue.pursuit_exclusions == 1


def test_exclusion_boundary_and_no_allowed_target_stands():
    pursue = mode()
    pursue.note_stall((1, 0), 0)
    assert tick(pursue, 1, 1, [(50, 0, "red"), (40, 40, "red"), (0, 101, "red")]) is None
    assert not pursue.pursuing
    assert pursue.stuck_event_count == 0


def test_exclusion_stops_an_active_recovery_when_no_target_allowed():
    pursue = mode()
    for i in range(10):
        s = replace(state(i, i / 60, [(50, 0, "red")]), character_moving=False,
                    character_moving_raw=False)
        pursue.step(StampedFrame(i, i / 60, None), s, SERVICES)
        if pursue._driver.active_recovery is not None:
            break
    assert pursue._driver.active_recovery is not None
    pursue.note_stall((1, 0), 1)
    assert tick(pursue, i + 1, 2, [(50, 0, "red")]) is None
    assert pursue._driver.active_recovery is None
    assert not pursue.pursuing


def test_exclusion_expires_by_timestamp():
    pursue = mode()
    pursue.note_stall((1, 0), 10)
    assert tick(pursue, 1, 69.99, [(50, 0, "red")]) is None
    assert tick(pursue, 2, 70, [(50, 0, "red")]) is not None
    assert pursue.last_bearing == (50, 0, 50)


def test_new_stall_replaces_previous_cone():
    pursue = mode()
    pursue.note_stall((1, 0), 0)
    pursue.note_stall((0, 1), 1)
    assert tick(pursue, 2, 2, [(50, 0, "red"), (0, 50, "red")]) is not None
    assert pursue.last_bearing == (50, 0, 50)
    assert pursue.pursuit_exclusions == 2


def test_none_bearing_removes_exclusion():
    pursue = mode()
    pursue.note_stall((1, 0), 0)
    pursue.note_stall(None, 1)
    assert tick(pursue, 2, 2, [(50, 0, "red")]) is not None
    assert pursue.pursuit_exclusions == 1


@pytest.mark.parametrize("kind", ["bar", "far_dot"])
def test_travel_notifies_pursuit_on_both_stalls(kind):
    rig = Rig(combat_config=replace(COMBAT_CONFIG, stall_window_seconds=2,
                                    far_stall_window_seconds=2, engagement_timeout_seconds=100),
              travel=replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=0))
    calls = []
    rig.non_fight.note_stall = lambda bearing, timestamp: calls.append((bearing, timestamp))
    for i, t in [(0, 0), (1, 2)]:
        s = state(i, t, [(40, 0, "red")], enemy=True, bar=kind == "bar")
        if kind == "bar":
            s = replace(s, target_bar_fill_px=318, target_bar_fill_frame_id=i)
        rig.travel.step(StampedFrame(i, t, None), s, SERVICES)
    assert calls == [((40, 0), 2)]
    assert rig.travel.last_switch_reason == "episode_stalled"
    assert rig.combat.last_stall_kind == kind


def clear_rig():
    rig = Rig(combat_config=replace(COMBAT_CONFIG, far_stall_window_seconds=2,
                                    stall_ignore_seconds=3, engagement_timeout_seconds=100),
              travel=replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=0))
    pursue = mode()
    travel = TravelProcessor(None, pursue, rig.combat, rig.survival,
                             replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=0), 0)
    return ClearProcessor(None, travel, CLEAR_CONFIG), travel, pursue


def clear_tick(clear, i, t, points, *, enemy=False, health="OK"):
    return clear.step(StampedFrame(i, t, None), state(i, t, points, enemy=enemy, health=health), SERVICES)


def test_clear_ignores_excluded_red_until_no_targets_even_after_suppression():
    clear, travel, pursue = clear_rig()
    red = [(40, 0, "red")]
    clear_tick(clear, 0, 0, red, enemy=True)
    clear_tick(clear, 1, 2, red, enemy=True)
    assert travel.mode == TravelMode.NAVIGATE
    assert pursue.pursuit_exclusions == 1
    seen = clear.counters.red_seen_ticks
    clear_tick(clear, 2, 5, red, enemy=True)
    assert travel.mode == TravelMode.NAVIGATE
    clear_tick(clear, 3, 7, red, enemy=True)
    assert clear.status == "no_targets"
    assert clear.counters.red_seen_ticks == seen


def test_clear_outside_red_refreshes_clock():
    clear, travel, pursue = clear_rig()
    pursue.note_stall((1, 0), 0)
    clear_tick(clear, 0, 0, [(40, 0, "red")])
    clear_tick(clear, 1, 4, [(0, 50, "red")])
    assert clear.counters.red_seen_ticks == 1
    clear_tick(clear, 2, 8.9, [(40, 0, "red")])
    assert not clear.is_terminal
    clear_tick(clear, 3, 9, [(40, 0, "red")])
    assert clear.status == "no_targets"


def test_excluded_engagement_preserves_low_health_bar_and_orange():
    pursue = mode()
    pursue.note_stall((1, 0), 0)
    red = [(40, 0, "red")]
    assert not pursue.allows_engagement(state(0, 1, red, enemy=True), 1)
    assert pursue.allows_engagement(state(1, 1, red, enemy=True, health="LOW"), 1)
    assert pursue.allows_engagement(state(2, 1, red, bar=True), 1)
    assert pursue.allows_engagement(state(3, 1, red + [(35, 0, "orange")], enemy=True), 1)


@pytest.mark.parametrize("key", ["stall_exclusion_seconds", "stall_exclusion_degrees"])
@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf"), "1", None])
def test_exclusion_config_rejects_invalid_values(key, value):
    with pytest.raises(ValueError, match=key):
        replace(CLEAR_CONFIG, **{key: value})


def test_exclusion_config_rejects_half_angle_over_180():
    with pytest.raises(ValueError, match="stall_exclusion_degrees"):
        replace(CLEAR_CONFIG, stall_exclusion_degrees=181)


@pytest.mark.parametrize("key", ["stall_exclusion_seconds", "stall_exclusion_degrees"])
def test_exclusion_config_keys_required(tmp_path: Path, key):
    values = yaml.safe_load((CONFIG_DIR / "clear.yaml").read_text(encoding="utf-8"))
    del values["clear"][key]
    (tmp_path / "clear.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_clear_config(tmp_path, "s09")


def test_exclusion_wraps_across_angle_boundary():
    pursue = mode()
    pursue.note_stall((-1, 0.01), 0)
    assert tick(pursue, 1, 1, [(-50, -1, "red")]) is None


def test_exclusion_requires_detector_bearing_radius():
    pursue = mode()
    pursue.note_stall((1, 0), 0)
    s = state(1, 1, [(0, 50, "red")])
    assert s.minimap_enemy_dots is not None
    s = replace(s, minimap_enemy_dots=replace(s.minimap_enemy_dots, bearing_radius_px=None))
    with pytest.raises(ValueError, match="bearing_radius_px"):
        pursue.step(StampedFrame(1, 1, None), s, SERVICES)


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
@pytest.mark.parametrize("kind", ["bar", "far_dot"])
def test_scripts_stall_event_and_summary_include_kind_and_bearing(tmp_path, monkeypatch, runner, kind):
    class Capture(FakeCapture):
        def __init__(self):
            super().__init__()
            self.i = 0

        def get_frame(self):
            frame = StampedFrame(self.i, 100 + self.i, np.zeros((1080, 1920, 3), dtype=np.uint8))
            self.i += 1
            return frame

    class FakeTravel:
        def __init__(self, updater, non_fight, combat, *args):
            self.combat = combat
            self.mode = TravelMode.STARTING
            self.status = "running"
            self.is_terminal = False
            self.last_switch_reason = None
            self.latest_state = state(0, 100, [(40, 0, "red")])
            self.counters = SimpleNamespace(episodes=1, engagements=0, combat_timeouts=0, potions_used=0,
                                            bursts_sent=0, sustains_sent=0, aims_sent=0, suspends=0, ticks=3,
                                            stalls=1, rotation_casts=0)

        def process(self, frame, services):
            if frame.frame_id == 0:
                self.mode = TravelMode.FIGHT
                self.last_switch_reason = "enemy_engaged"
            elif frame.frame_id == 1:
                self.combat._record_stall(frame, self.latest_state, kind)
                self.mode = TravelMode.NAVIGATE
                self.last_switch_reason = "episode_stalled"
            else:
                self.mode = TravelMode.TERMINAL
                self.status = "whisper_complete" if runner is run_clear else "arrived"
                self.is_terminal = True
                self.last_switch_reason = self.status
            return None

    class FakeClear:
        def __init__(self, updater, travel, config, **kwargs):
            self.travel = travel
            self.is_terminal = False
            self.status = "running"
            self.counters = SimpleNamespace(ticks=3, red_seen_ticks=0)
            self.latest_state = travel.latest_state

        def process(self, frame, services):
            result = self.travel.process(frame, services)
            self.status = self.travel.status
            self.is_terminal = self.travel.is_terminal
            return result

    monkeypatch.setattr(runner, "TravelProcessor", FakeTravel)
    if runner is run_clear:
        monkeypatch.setattr(runner, "ClearProcessor", FakeClear)
    detectors = {name: object() for name in ("target_bar_presence", "target_bar_fill", "minimap_enemy_dots",
                                              "health_globe", "screen_mode", "whisper_silenced", "interact_prompt")}
    output = io.StringIO()
    deps = runner.Dependencies(build_capture=lambda path: (Capture(), StampedFrame(-1, 100, None)),
                               build_detectors=lambda *args, **kwargs: detectors, time=lambda: 100, stdout=output)
    assert runner.main(["--dry-run", "--skip-opener", "--start-delay", "0", "--season", "s09",
                        "--record", "--record-dir", str(tmp_path)], deps=deps) == 0
    filename = "clear_events.jsonl" if runner is run_clear else "travel_events.jsonl"
    events = [json.loads(line) for line in (tmp_path / filename).read_text(encoding="utf-8").splitlines()]
    event = next(event for event in events if event["event"] == "stall")
    assert event["kind"] == kind and event["bearing"] == [40, 0]
    summary = next(line for line in output.getvalue().splitlines() if line.startswith(("CLEAR ", "TERMINAL ")))
    assert f"bar_stalls={int(kind == 'bar')} far_dot_stalls={int(kind == 'far_dot')} static_stalls=0 pursuit_exclusions=0" in summary
