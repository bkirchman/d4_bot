from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_town as runner
from framework.contrib.detection import ScreenModeResult
from framework.interfaces import StampedFrame
from test_run_combat import FakeCapture, FakeDetector, FakeOutput


@pytest.mark.parametrize("outcome,exit_code", [
    ("in_town", 0), ("teleport_not_started", 2), ("arrival_timeout", 2),
    ("not_in_town", 2), ("character_dead", 3), ("left_world", 4), ("interrupted", 130),
])
def test_runner_outcomes_and_town_line(tmp_path: Path, outcome: str, exit_code: int) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for name in ("town.yaml", "hardware.yaml", "buttons.yaml", "rois.yaml", "health.yaml", "survival.yaml"):
        shutil.copy2(ROOT / "configs" / name, config_dir / name)
    closed: list[str] = []
    now = [0.0]
    stdout = io.StringIO()
    capture = FakeCapture(
        now, closed, latency=2, frames=2000,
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
        if outcome in ("teleport_not_started", "interrupted") or frame_id < 2:
            return "IN_WORLD"
        if outcome in ("in_town", "not_in_town") and frame_id >= 362:
            return "IN_WORLD"
        return "UNKNOWN"

    def detectors(path: Path, rois: dict, overrides: dict, *, include: tuple[str, ...]) -> dict[str, object]:
        selected.append(include)
        return {
            "screen_mode": FakeDetector(lambda frame: ScreenModeResult(mode(frame.frame_id), mode(frame.frame_id), ())),
            "skill_bar_color": FakeDetector(lambda frame: outcome == "not_in_town"),
        }

    deps = runner.Dependencies(
        build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
        build_output=lambda path: output, build_detectors=detectors,
        time=lambda: now[0], sleep=lambda seconds: None, stdout=stdout,
    )
    assert runner.main(["--config-dir", str(config_dir), "--start-delay", "0"], deps=deps) == exit_code
    assert f"TOWN outcome={outcome}" in stdout.getvalue()
    assert selected == [("screen_mode", "skill_bar_color")]
    assert closed == ["output", "capture"]
    if outcome in ("in_town", "teleport_not_started", "arrival_timeout", "not_in_town"):
        assert [action.payload for action in output.actions] == [{"hat_x": 0, "hat_y": -1, "hat_duration": 80}]


def test_dry_run_does_not_build_output(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for name in ("town.yaml", "hardware.yaml", "buttons.yaml", "rois.yaml", "health.yaml", "survival.yaml"):
        shutil.copy2(ROOT / "configs" / name, config_dir / name)
    closed: list[str] = []
    now = [0.0]
    stdout = io.StringIO()
    capture = FakeCapture(now, closed, latency=2)

    def detectors(path: Path, rois: dict, overrides: dict, *, include: tuple[str, ...]) -> dict[str, object]:
        return {
            "screen_mode": FakeDetector(lambda frame: ScreenModeResult("DEATH", "DEATH", ())),
            "skill_bar_color": FakeDetector(lambda frame: False),
        }

    def forbidden_output(path: Path) -> FakeOutput:
        pytest.fail("dry-run must not construct an output device")

    deps = runner.Dependencies(
        build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
        build_output=forbidden_output, build_detectors=detectors,
        time=lambda: now[0], sleep=lambda seconds: None, stdout=stdout,
    )
    assert runner.main(["--config-dir", str(config_dir), "--start-delay", "0", "--dry-run"], deps=deps) == 3
    assert "TOWN outcome=character_dead" in stdout.getvalue()
    assert closed == ["capture"]
