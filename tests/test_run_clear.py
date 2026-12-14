from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_clear as runner
from framework.interfaces import Action, StampedFrame
from framework.contrib.detection import BorderedBarResult, FillLevelResult, ScreenModeResult
from d4_bot.detectors.minimap_enemy_dots import BandSummary, ClusterBearing, MinimapEnemyDotsResult
from d4_bot.processors.travel import TravelCounters, TravelMode
from d4_bot.state import GameState
from test_run_travel import FakeCapture


@pytest.fixture(autouse=True)
def fake_text_engine(monkeypatch):
    class Engine:
        def warmup(self):
            pass

        def read(self, image, allowlist):
            return "", 0.0
    monkeypatch.setattr(runner, "EasyOcrEngine", Engine)


@pytest.mark.parametrize("status,expected", list(runner.EXIT_CODES.items()))
def test_exit_codes_and_clear_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, expected: int) -> None:
    output = io.StringIO()
    capture = FakeCapture(interrupt=status == "interrupted")

    class FakeTravel:
        def __init__(self, *args):
            self.mode = TravelMode.STARTING
            self.last_switch_reason = None
            self.counters = TravelCounters(1, 2, 0, 3, 0, 0, 0, 0, 1)

    class FakeClear:
        def __init__(self, updater, travel, config, **kwargs):
            assert "objective_tracker" in updater._detectors
            assert isinstance(updater._detectors["objective_tracker"], runner.ObjectiveTrackerReader)
            self.travel = travel
            self.is_terminal = False
            self.status = "running"
            self.counters = SimpleNamespace(ticks=1, red_seen_ticks=0)
            self.latest_state = GameState(0, 100, False, 0)

        def process(self, frame, services):
            self.status = status
            self.is_terminal = True
            return None

    monkeypatch.setattr(runner, "TravelProcessor", FakeTravel)
    monkeypatch.setattr(runner, "ClearProcessor", FakeClear)
    detectors = {name: object() for name in ("target_bar_presence", "target_bar_fill", "minimap_enemy_dots", "health_globe",
                                              "screen_mode", "whisper_silenced", "interact_prompt")}
    deps = runner.Dependencies(build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
                               build_detectors=lambda *args, **kwargs: detectors, time=lambda: 100, stdout=output)
    assert runner.main(["--dry-run", "--start-delay", "0", "--season", "s09", "--record-dir", str(tmp_path)], deps=deps) == expected
    assert (tmp_path / "clear.jsonl").exists()
    assert f"CLEAR outcome={status} " in output.getvalue()
    assert "stalls=0" in output.getvalue()
    assert capture.closed and capture.flushed


def test_refuses_nonempty_record_directory(tmp_path: Path) -> None:
    (tmp_path / "existing").write_text("keep")
    output = io.StringIO()
    result = runner.main(["--dry-run", "--season", "s09", "--record", "--record-dir", str(tmp_path)],
                         deps=runner.Dependencies(stdout=output))
    assert result == 1 and "REFUSING recording" in output.getvalue()
    assert (tmp_path / "existing").read_text() == "keep"


@pytest.mark.parametrize("missing", ["whisper_silenced", "minimap_enemy_dots"])
def test_missing_required_detector_rejected(missing: str) -> None:
    detectors = {name: object() for name in ("target_bar_presence", "target_bar_fill", "minimap_enemy_dots", "health_globe",
                                              "screen_mode", "whisper_silenced", "interact_prompt") if name != missing}
    deps = runner.Dependencies(build_detectors=lambda *args, **kwargs: detectors)
    with pytest.raises(ValueError, match=missing):
        runner.main(["--dry-run", "--season", "s09"], deps=deps)


def test_recording_writes_pursue_and_terminal_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = io.StringIO()

    class Capture(FakeCapture):
        def get_frame(self):
            return StampedFrame(0, 100, np.zeros((1080, 1920, 3), dtype=np.uint8))

    class FakeTravel:
        def __init__(self, updater, pursue, *args):
            self.pursue = pursue
            self.mode = TravelMode.STARTING
            self.last_switch_reason = None
            self.counters = TravelCounters(0, 0, 0, 0, 0, 0, 0, 0, 1)

    class FakeClear:
        def __init__(self, updater, travel, config, **kwargs):
            self.travel = travel
            self.is_terminal = False
            self.status = "running"
            self.counters = SimpleNamespace(ticks=1, red_seen_ticks=1)
            self.latest_state = GameState(0, 100, False, 0)

        def process(self, frame, services):
            self.travel.pursue.bursts_sent += 1
            self.travel.pursue.last_bearing = (50, 0, 50)
            self.status = "whisper_complete"
            self.is_terminal = True
            return Action(frame.frame_id, frame.timestamp, {"move_x": 100, "move_y": 0, "move_duration": 400})

    monkeypatch.setattr(runner, "TravelProcessor", FakeTravel)
    monkeypatch.setattr(runner, "ClearProcessor", FakeClear)
    detectors = {name: object() for name in ("target_bar_presence", "target_bar_fill", "minimap_enemy_dots", "health_globe",
                                              "screen_mode", "whisper_silenced", "interact_prompt")}
    deps = runner.Dependencies(build_capture=lambda path: (Capture(), StampedFrame(-1, 100, None)),
                               build_detectors=lambda *args, **kwargs: detectors, time=lambda: 100, stdout=output)
    assert runner.main(["--dry-run", "--start-delay", "0", "--season", "s09", "--record",
                        "--record-dir", str(tmp_path)], deps=deps) == 0
    events = [json.loads(line) for line in (tmp_path / "clear_events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["action", "pursue", "terminal"]
    assert events[1]["bearing"] == [50, 0, 50]


def test_real_stack_pursues_red_then_confirms_popup(tmp_path: Path) -> None:
    output = io.StringIO()

    class Capture(FakeCapture):
        def __init__(self):
            super().__init__()
            self.i = 0

        def get_frame(self):
            i = self.i
            self.i += 1
            assert i < 10
            return StampedFrame(i, 100 + i / 60, np.zeros((1080, 1920, 3), dtype=np.uint8))

    class Detector:
        def __init__(self, value):
            self.value = value
            self.last_inference_frame_id = None
            self.mounted_evidence = ()

        def update(self, frame):
            self.last_inference_frame_id = frame.frame_id
            return self.value(frame.frame_id)

    cluster = ClusterBearing(50, 0, 50, 1)
    dots = MinimapEnemyDotsResult(1, 0, False, {}, by_band={"red": BandSummary(1, 0, cluster)})
    detectors = {
        "target_bar_presence": Detector(lambda i: BorderedBarResult(False, None, None, None)),
        "target_bar_fill": Detector(lambda i: None),
        "minimap_enemy_dots": Detector(lambda i: dots),
        "health_globe": Detector(lambda i: FillLevelResult(True, 0, 1.0, 0)),
        "screen_mode": Detector(lambda i: ScreenModeResult("IN_WORLD", "IN_WORLD", ())),
        "whisper_silenced": Detector(lambda i: i >= 2),
        "interact_prompt": Detector(lambda i: None),
    }
    capture = Capture()
    deps = runner.Dependencies(build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
                               build_detectors=lambda *args, **kwargs: detectors, time=lambda: 100, stdout=output)
    assert runner.main(["--dry-run", "--skip-opener", "--start-delay", "0", "--season", "s09", "--record",
                        "--record-dir", str(tmp_path)], deps=deps) == 0
    events = [json.loads(line) for line in (tmp_path / "clear_events.jsonl").read_text().splitlines()]
    assert any(event["event"] == "pursue" and event["bearing"] == [50, 0, 50] for event in events)
    assert events[-1]["event"] == "terminal" and events[-1]["status"] == "whisper_complete"
    assert "pursue_bursts=1" in output.getvalue()
