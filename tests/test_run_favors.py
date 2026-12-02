from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_favors as runner
from framework.contrib.detection import ScreenModeResult
from framework.interfaces import StampedFrame
from d4_bot.detectors.segment_bar import SegmentBarResult
from test_run_combat import FakeCapture, FakeDetector, FakeOutput


@pytest.mark.parametrize("outcome,exit_code", [
    ("favors_read", 0), ("map_open_timeout", 2), ("favors_unreadable", 2),
    ("map_close_timeout", 2), ("character_dead", 3), ("left_world", 4), ("interrupted", 130),
])
def test_runner_outcomes_and_favors_line(tmp_path: Path, outcome: str, exit_code: int) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for name in ("map.yaml", "hardware.yaml", "buttons.yaml", "rois.yaml", "health.yaml", "survival.yaml"):
        shutil.copy2(ROOT / "configs" / name, config_dir / name)
    closed: list[str] = []
    now = [0.0]
    stdout = io.StringIO()
    capture = FakeCapture(
        now, closed, latency=2, frames=400,
        failure_at=0 if outcome == "interrupted" else None,
        failure=KeyboardInterrupt() if outcome == "interrupted" else None,
    )
    output = FakeOutput(closed)
    selected: list[tuple[str, ...]] = []

    def mode(frame_id: int) -> str:
        if outcome == "character_dead":
            return "DEATH"
        if outcome == "left_world":
            return "UNKNOWN"
        if outcome in ("map_open_timeout", "interrupted"):
            return "IN_WORLD"
        if frame_id < 2:
            return "IN_WORLD"
        if outcome == "favors_read" and frame_id >= 8:
            return "IN_WORLD"
        if outcome == "favors_unreadable" and frame_id >= 130:
            return "IN_WORLD"
        return "MAP"

    def detectors(path: Path, rois: dict, overrides: dict, *, include: tuple[str, ...]) -> dict[str, object]:
        selected.append(include)

        def favors(frame: StampedFrame) -> SegmentBarResult | None:
            if outcome == "favors_unreadable" or frame.frame_id % 2:
                return None
            return SegmentBarResult((1.0,) * 5 + (0.0,) * 5, 5, True, frame.frame_id)

        return {
            "screen_mode": FakeDetector(lambda frame: ScreenModeResult(mode(frame.frame_id), mode(frame.frame_id), ())),
            "grim_favors": FakeDetector(favors),
        }

    deps = runner.Dependencies(
        build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
        build_output=lambda path: output,
        build_detectors=detectors,
        time=lambda: now[0],
        sleep=lambda seconds: None,
        stdout=stdout,
    )
    assert runner.main(["--config-dir", str(config_dir), "--start-delay", "0"], deps=deps) == exit_code
    expected = "5" if outcome in ("favors_read", "map_close_timeout") else "?"
    assert f"FAVORS favors={expected}/10 outcome={outcome}" in stdout.getvalue()
    assert selected == [("screen_mode", "grim_favors")]
    assert closed == ["output", "capture"]
    if outcome == "favors_read":
        assert [action.payload for action in output.actions] == [
            {"button_8": 1, "button_8_duration": 80}, {"button_2": 1, "button_2_duration": 80},
        ]


def test_dry_run_does_not_build_output(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for name in ("map.yaml", "hardware.yaml", "buttons.yaml", "rois.yaml", "health.yaml", "survival.yaml"):
        shutil.copy2(ROOT / "configs" / name, config_dir / name)
    closed: list[str] = []
    now = [0.0]
    stdout = io.StringIO()
    capture = FakeCapture(now, closed, latency=2)

    def detectors(path: Path, rois: dict, overrides: dict, *, include: tuple[str, ...]) -> dict[str, object]:
        return {
            "screen_mode": FakeDetector(lambda frame: ScreenModeResult("DEATH", "DEATH", ())),
            "grim_favors": FakeDetector(lambda frame: None),
        }

    def forbidden_output(path: Path) -> FakeOutput:
        pytest.fail("dry-run must not construct an output device")

    deps = runner.Dependencies(
        build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
        build_output=forbidden_output, build_detectors=detectors,
        time=lambda: now[0], sleep=lambda seconds: None, stdout=stdout,
    )
    assert runner.main(["--config-dir", str(config_dir), "--start-delay", "0", "--dry-run"], deps=deps) == 3
    assert "FAVORS favors=?/10 outcome=character_dead" in stdout.getvalue()
    assert closed == ["capture"]
