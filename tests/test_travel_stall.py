from __future__ import annotations

from dataclasses import replace
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from framework.interfaces import StampedFrame
from d4_bot.processors.travel import TravelCounters, TravelMode
from d4_bot.state import GameState
from test_travel_processor import COMBAT_CONFIG, TRAVEL, Rig
from test_run_travel import FakeCapture
import run_clear
import run_travel


def make_rig() -> Rig:
    return Rig(
        combat_config=replace(COMBAT_CONFIG, stall_window_seconds=2, stall_ignore_seconds=5,
                              engagement_timeout_seconds=100),
        travel=replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=0),
    )


def tick(rig: Rig, frame_id: int, timestamp: float, *, fill: int | None = 318,
         enemy: bool = True, health: str = "OK") -> None:
    rig.updater.states.append(GameState(
        frame_id, timestamp, False, frame_id, enemy_present=enemy, enemy_present_frame_id=frame_id,
        screen_mode="IN_WORLD", health_status=health, health_low=health == "LOW",
        target_bar_fill_px=fill, target_bar_fill_frame_id=frame_id,
    ))
    rig.travel.process(StampedFrame(frame_id, timestamp, None), {"capture": type("Capture", (), {"fps": 60})()})


def stall(rig: Rig) -> None:
    tick(rig, 0, 0)
    assert rig.travel.mode == TravelMode.FIGHT
    tick(rig, 1, 2)
    assert rig.travel.mode == TravelMode.NAVIGATE
    assert rig.travel.last_switch_reason == "episode_stalled"


def test_suppression_expires_and_counters_include_stalls() -> None:
    rig = make_rig()
    stall(rig)
    assert rig.travel.counters.stalls == 1
    assert rig.travel.counters.combat_timeouts == 0
    tick(rig, 2, 6.99)
    assert rig.travel.mode == TravelMode.NAVIGATE
    tick(rig, 3, 7)
    assert rig.travel.mode == TravelMode.FIGHT
    assert rig.travel.counters.episodes == 2


def test_low_health_lifts_suppression() -> None:
    rig = make_rig()
    stall(rig)
    tick(rig, 2, 3, health="LOW")
    tick(rig, 3, 3.1, health="OK")
    assert rig.travel.mode == TravelMode.FIGHT


def test_stalled_episode_followed_by_cleared_episode() -> None:
    rig = make_rig()
    stall(rig)
    tick(rig, 2, 7)
    assert rig.travel.mode == TravelMode.FIGHT
    tick(rig, 3, 7.1, enemy=False, fill=None)
    tick(rig, 30, 8, enemy=False, fill=None)
    assert rig.travel.mode == TravelMode.NAVIGATE
    assert rig.travel.last_switch_reason == "episode_cleared"
    assert rig.travel.counters.stalls == 1
    assert rig.travel.counters.engagements == 1


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_scripts_record_stall_event_and_summary(tmp_path, monkeypatch, runner) -> None:
    class Capture(FakeCapture):
        def __init__(self):
            super().__init__()
            self.i = 0

        def get_frame(self):
            frame = StampedFrame(self.i, 100 + self.i, np.zeros((1080, 1920, 3), dtype=np.uint8))
            self.i += 1
            return frame

    class FakeTravel:
        def __init__(self, *args):
            self.mode = TravelMode.STARTING
            self.status = "running"
            self.is_terminal = False
            self.last_switch_reason = None
            self.latest_state = GameState(0, 100, False, 0)
            self.counters = TravelCounters(1, 0, 0, 0, 0, 0, 0, 0, 3, stalls=1)

        def process(self, frame, services):
            if frame.frame_id == 0:
                self.mode = TravelMode.FIGHT
                self.last_switch_reason = "enemy_engaged"
            elif frame.frame_id == 1:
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
            self.travel.process(frame, services)
            self.status = self.travel.status
            self.is_terminal = self.travel.is_terminal
            return None

    monkeypatch.setattr(runner, "TravelProcessor", FakeTravel)
    if runner is run_clear:
        monkeypatch.setattr(runner, "ClearProcessor", FakeClear)
    detectors = {name: object() for name in (
        "target_bar_presence", "target_bar_fill", "minimap_enemy_dots",
        "health_globe", "screen_mode", "whisper_silenced", "interact_prompt",
    )}
    output = io.StringIO()
    deps = runner.Dependencies(
        build_capture=lambda path: (Capture(), StampedFrame(-1, 100, None)),
        build_detectors=lambda *args, **kwargs: detectors, time=lambda: 100, stdout=output,
    )
    assert runner.main(["--dry-run", "--skip-opener", "--start-delay", "0", "--season", "s09",
                        "--record", "--record-dir", str(tmp_path)], deps=deps) == 0
    name = "clear_events.jsonl" if runner is run_clear else "travel_events.jsonl"
    events = [json.loads(line) for line in (tmp_path / name).read_text(encoding="utf-8").splitlines()]
    stalls = [event for event in events if event["event"] == "stall"]
    assert len(stalls) == 1 and stalls[0]["frame_id"] == 1
    summary = next(line for line in output.getvalue().splitlines() if line.startswith(("CLEAR ", "TERMINAL ")))
    assert summary.endswith("stalls=1 bar_stalls=0 far_dot_stalls=0 static_stalls=0 pursuit_exclusions=0 minimap_samples=0 minimap_sample_failures=0")
