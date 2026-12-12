from __future__ import annotations

import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_clear
import run_travel
from framework.interfaces import Action, StampedFrame
from d4_bot.detectors.minimap_enemy_dots import BandSummary, ClusterBearing, DotBlob, MinimapEnemyDotsResult
from d4_bot.processors.travel import TravelCounters, TravelMode
from d4_bot.state import GameState
from test_run_travel import FakeCapture


DOTS = MinimapEnemyDotsResult(
    2, 0, False, {40: 0}, dots=(DotBlob(20.0, -30.0, 7, 2, "red"),),
    by_band={"red": BandSummary(2, 0, ClusterBearing(20.0, -30.0, 36.0, 2))},
)
STATE = GameState(0, 100, False, 0, enemy_present=True, target_bar_present=False,
                  minimap_enemy_dots=DOTS, screen_mode="IN_WORLD")


def run_script(monkeypatch, runner, record_dir: Path, states, *, record=True, verbose=False):
    output = io.StringIO()
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    image[50:260, 1605:1895] = (13, 57, 91)

    class Capture(FakeCapture):
        def __init__(self):
            super().__init__()
            self.i = 0

        def get_frame(self):
            frame = StampedFrame(self.i, 100 + self.i / 60, image)
            self.i += 1
            return frame

    class Recorder:
        def __init__(self, output_dir):
            pass

        def record(self, frame, action):
            pass

        def close(self):
            pass

    class FakeTravel:
        def __init__(self, *args):
            self.mode = TravelMode.STARTING
            self.status = "running"
            self.is_terminal = False
            self.last_switch_reason = None
            self.latest_state = None
            self.counters = TravelCounters(0, 0, 0, 0, 0, 0, 0, 0, 0)

        def process(self, frame, services):
            state, episode = states[frame.frame_id]
            self.latest_state = replace(state, frame_id=frame.frame_id, timestamp=frame.timestamp)
            self.counters = TravelCounters(episode, 0, 0, 0, 0, 0, 0, 0, 30)
            if frame.frame_id == len(states) - 1:
                self.mode = TravelMode.TERMINAL
                self.status = "whisper_complete" if runner is run_clear else "arrived"
                self.is_terminal = True
                self.last_switch_reason = self.status
            else:
                self.mode = TravelMode.FIGHT
                self.last_switch_reason = "enemy_engaged"
            return Action(frame.frame_id, frame.timestamp, {"move_x": 12, "move_duration": 10})

    class FakeClear:
        def __init__(self, updater, travel, config, **kwargs):
            self.travel = travel
            self.is_terminal = False
            self.status = "running"
            self.latest_state = None
            self.counters = SimpleNamespace(ticks=30, red_seen_ticks=0)

        def process(self, frame, services):
            action = self.travel.process(frame, services)
            self.latest_state = self.travel.latest_state
            self.status = self.travel.status
            self.is_terminal = self.travel.is_terminal
            return action

    monkeypatch.setattr(runner, "TravelProcessor", FakeTravel)
    monkeypatch.setattr(runner, "FrameRecorder", Recorder)
    if runner is run_clear:
        monkeypatch.setattr(runner, "ClearProcessor", FakeClear)
    detectors = {name: object() for name in (
        "target_bar_presence", "target_bar_fill", "minimap_enemy_dots", "health_globe",
        "screen_mode", "whisper_silenced", "interact_prompt",
    )}
    deps = runner.Dependencies(build_capture=lambda path: (Capture(), StampedFrame(-1, 100, image)),
                               build_detectors=lambda *args, **kwargs: detectors, time=lambda: 100, stdout=output)
    args = ["--dry-run", "--skip-opener", "--start-delay", "0", "--season", "s09",
            "--record-dir", str(record_dir)]
    if record:
        args.append("--record")
    if verbose:
        args.append("--verbose")
    assert runner.main(args, deps=deps) == 0
    return output.getvalue(), image


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
@pytest.mark.parametrize(("state", "suffix"), [
    (STATE, "bar=0 present=1 nearby=0 in_radius=0"),
    (replace(STATE, target_bar_present=True, enemy_present=False, enemy_nearby=True,
             minimap_enemy_dots=replace(DOTS, dots_in_radius=2)), "bar=1 present=0 nearby=1 in_radius=2"),
    (replace(STATE, target_bar_present=None, minimap_enemy_dots=None), "bar=None present=1 nearby=0 in_radius=None"),
])
def test_verbose_flags_appended_in_order(monkeypatch, tmp_path, runner, state, suffix):
    output, _ = run_script(monkeypatch, runner, tmp_path / "record", [(state, 1)], record=False, verbose=True)
    line = next(line for line in output.splitlines() if " screen_mode=" in line and "mode=" in line)
    assert line.endswith(suffix)


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_action_and_mode_events_include_flags_and_existing_fields(monkeypatch, tmp_path, runner):
    folder = tmp_path / "record"
    run_script(monkeypatch, runner, folder, [(STATE, 1), (STATE, 1)])
    filename = "travel_events.jsonl" if runner is run_travel else "clear_events.jsonl"
    events = [json.loads(line) for line in (folder / filename).read_text(encoding="utf-8").splitlines()]
    for event in (event for event in events if event["event"] in ("action", "mode")):
        assert {key: event[key] for key in ("target_bar_present", "enemy_present", "enemy_nearby", "dots_in_radius")} == {
            "target_bar_present": False, "enemy_present": True, "enemy_nearby": False, "dots_in_radius": 0,
        }
        assert "frame_id" in event and "timestamp" in event
        if event["event"] == "mode":
            assert {"from_mode", "to_mode", "reason"} <= event.keys()
        else:
            assert event["payload"] == {"move_x": 12, "move_duration": 10}
            assert "command" in event


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_events_preserve_unknown_flags(monkeypatch, tmp_path, runner):
    folder = tmp_path / "record"
    state = replace(STATE, target_bar_present=None, minimap_enemy_dots=None)
    run_script(monkeypatch, runner, folder, [(state, 1)])
    filename = "travel_events.jsonl" if runner is run_travel else "clear_events.jsonl"
    events = [json.loads(line) for line in (folder / filename).read_text(encoding="utf-8").splitlines()]
    for event in (event for event in events if event["event"] in ("action", "mode")):
        assert event["target_bar_present"] is None and event["dots_in_radius"] is None
        assert event["enemy_present"] is True and event["enemy_nearby"] is False


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_anomaly_saves_raw_png_flags_once_per_episode(monkeypatch, tmp_path, runner):
    folder = tmp_path / "record"
    output, raw = run_script(monkeypatch, runner, folder, [(STATE, 1)] * 15)
    paths = list((folder / "anomaly").glob("*"))
    assert {path.name for path in paths} == {"frame_9_minimap.png", "frame_9_flags.json"}
    assert np.array_equal(cv2.imread(str(folder / "anomaly" / "frame_9_minimap.png")), raw[50:260, 1605:1895])
    data = json.loads((folder / "anomaly" / "frame_9_flags.json").read_text(encoding="utf-8"))
    assert data["frame_id"] == 9 and data["timestamp"] == 100 + 9 / 60
    assert (data["target_bar_present"], data["enemy_present"], data["enemy_nearby"], data["dots_in_radius"]) == (False, True, False, 0)
    assert data["minimap_enemy_dots"]["dots"] == [{"dx": 20.0, "dy": -30.0, "area": 7, "est_count": 2, "band": "red"}]
    assert data["minimap_enemy_dots"]["by_band"]["red"]["nearest_cluster"]["est_count"] == 2
    assert "ANOMALY f=9 engaged with no bar and no dots in radius, saved " in output
    assert "anomaly_snapshots=1 anomaly_failures=0" in output


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
@pytest.mark.parametrize("reset", [
    replace(STATE, target_bar_present=True),
    replace(STATE, minimap_enemy_dots=replace(DOTS, dots_in_radius=1)),
    replace(STATE, minimap_enemy_dots=None),
    replace(STATE, enemy_present=False),
], ids=["bar", "dot", "unknown", "not-engaged"])
def test_anomaly_count_resets(monkeypatch, tmp_path, runner, reset):
    folder = tmp_path / "record"
    states = [(STATE, 1)] * 9 + [(reset, 1)] + [(STATE, 1)] * 10
    run_script(monkeypatch, runner, folder, states)
    assert {path.name for path in (folder / "anomaly").glob("*")} == {
        "frame_19_minimap.png", "frame_19_flags.json",
    }


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_snapshot_cap_at_five_episodes(monkeypatch, tmp_path, runner):
    folder = tmp_path / "record"
    states = [(STATE, episode) for episode in range(1, 7) for _ in range(10)]
    output, _ = run_script(monkeypatch, runner, folder, states)
    assert len(list((folder / "anomaly").glob("*_minimap.png"))) == 5
    assert "anomaly_snapshots=5 anomaly_failures=0" in output


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_no_record_creates_no_files(monkeypatch, tmp_path, runner):
    folder = tmp_path / "record"
    output, _ = run_script(monkeypatch, runner, folder, [(STATE, 1)] * 12, record=False)
    if runner is run_clear:
        assert {path.name for path in folder.iterdir()} == {"clear.jsonl"}
    else:
        assert not folder.exists()
    assert "ANOMALY f=" not in output


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_snapshot_oserror_is_reported_without_stopping(monkeypatch, tmp_path, runner):
    def fail_write(path, data):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", fail_write)
    output, _ = run_script(monkeypatch, runner, tmp_path / "record", [(STATE, 1)] * 12)
    assert "ANOMALY f=9 snapshot failed: disk full" in output
    assert "anomaly_snapshots=0 anomaly_failures=1" in output
