from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_turnin as runner
from d4_bot.processors.turnin import TurnInState
from framework.contrib.detection import ScreenModeResult
from framework.interfaces import Action, StampedFrame
from test_run_combat import FakeCapture, FakeDetector, FakeOutput


def setup(tmp_path: Path, *, favors: bool = False):
    directory = tmp_path / "configs"
    directory.mkdir()
    for name in ("turnin.yaml", "town.yaml", "map.yaml", "hardware.yaml", "buttons.yaml",
                 "rois.yaml", "health.yaml", "survival.yaml"):
        shutil.copy2(ROOT / "configs" / name, directory / name)
    if favors:
        values = yaml.safe_load((directory / "turnin.yaml").read_text())
        values["verify"]["favors_check"] = True
        (directory / "turnin.yaml").write_text(yaml.safe_dump(values))
    closed: list[str] = []
    now = [0.0]
    stdout = io.StringIO()
    capture = FakeCapture(now, closed, latency=2, frames=500)
    output = FakeOutput(closed)
    selected = []

    def detectors(path, rois, overrides, *, include):
        selected.append(include)
        return {
            "screen_mode": FakeDetector(lambda frame: ScreenModeResult("IN_WORLD", "IN_WORLD", ())),
            "skill_bar_color": FakeDetector(lambda frame: False),
        }

    deps = runner.Dependencies(build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
                               build_output=lambda path: output, build_detectors=detectors,
                               time=lambda: now[0], stdout=stdout)
    return directory, capture, output, selected, closed, stdout, deps


@pytest.mark.parametrize(("outcome", "code"), [
    ("turnin_done", 0), ("teleport_failed", 2), ("prompt_not_found", 5),
    ("reward_dialog_missing", 5), ("reward_not_accepted", 5), ("timeout", 5),
])
def test_exit_codes_and_final_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, code: int) -> None:
    directory, capture, output, selected, closed, stdout, deps = setup(tmp_path)

    class Skill:
        state = TurnInState.TELEPORT
        reason = "teleport"
        verify_note = None

        def __init__(self, *args):
            self.outcome = None

        def step(self, frame, state, services):
            self.outcome = outcome
            self.state = TurnInState.TERMINAL
            return None

    monkeypatch.setattr(runner, "TurnInSkill", Skill)
    assert runner.main(["--config-dir", str(directory), "--start-delay", "0", "--verbose"], deps=deps) == code
    assert f"TURNIN outcome={outcome} reason=teleport" in stdout.getvalue()
    assert "label=None" in stdout.getvalue() and "highlight=None" in stdout.getvalue()
    assert selected == [("screen_mode", "skill_bar_color", "interact_label", "reward_dialog")]
    assert closed == ["output", "capture"]


@pytest.mark.parametrize(("mode", "code"), [("DEATH", 3), ("UNKNOWN", 4)])
def test_survival_terminal(tmp_path: Path, mode: str, code: int) -> None:
    directory, capture, output, selected, closed, stdout, deps = setup(tmp_path)
    deps = runner.Dependencies(
        build_capture=deps.build_capture, build_output=deps.build_output, time=deps.time, stdout=stdout,
        build_detectors=lambda *args, **kwargs: {
            "screen_mode": FakeDetector(lambda frame: ScreenModeResult(mode, mode, ())),
            "skill_bar_color": FakeDetector(lambda frame: False),
        },
    )
    assert runner.main(["--config-dir", str(directory), "--start-delay", "0"], deps=deps) == code
    assert f"TURNIN outcome={'character_dead' if mode == 'DEATH' else 'left_world'} reason=teleport" in stdout.getvalue()
    assert not output.actions


def test_interrupted_returns_130(tmp_path: Path) -> None:
    directory, capture, output, selected, closed, stdout, deps = setup(tmp_path)
    capture.failure_at = 0
    capture.failure = KeyboardInterrupt()
    assert runner.main(["--config-dir", str(directory), "--start-delay", "0"], deps=deps) == 130
    assert "TURNIN outcome=interrupted reason=teleport" in stdout.getvalue()
    assert closed == ["output", "capture"]


def test_dry_run_prints_action_without_output_device(tmp_path: Path) -> None:
    directory, capture, output, selected, closed, stdout, deps = setup(tmp_path)
    capture.failure_at = 1
    capture.failure = KeyboardInterrupt()
    def forbidden(path):
        pytest.fail("dry-run constructed output")
    deps = runner.Dependencies(build_capture=deps.build_capture, build_output=forbidden,
                               build_detectors=deps.build_detectors, time=deps.time, stdout=stdout)
    assert runner.main(["--config-dir", str(directory), "--start-delay", "0", "--dry-run"], deps=deps) == 130
    assert "DRY-RUN f=0" in stdout.getvalue()
    assert closed == ["capture"]


def test_countdown_uses_frame_timestamps(tmp_path: Path) -> None:
    directory, capture, output, selected, closed, stdout, deps = setup(tmp_path)
    capture.failure_at = 61
    capture.failure = KeyboardInterrupt()
    assert runner.main(["--config-dir", str(directory), "--start-delay", "1"], deps=deps) == 130
    assert "Starting in 1.0s" in stdout.getvalue()
    assert len(output.actions) == 1 and output.actions[0].frame_id == 60


def test_favors_detector_only_when_enabled(tmp_path: Path) -> None:
    directory, capture, output, selected, closed, stdout, deps = setup(tmp_path, favors=True)
    capture.failure_at = 0
    capture.failure = KeyboardInterrupt()
    assert runner.main(["--config-dir", str(directory), "--start-delay", "0"], deps=deps) == 130
    assert selected == [("screen_mode", "skill_bar_color", "interact_label", "reward_dialog", "grim_favors")]


def test_parse_args() -> None:
    args = runner.parse_args(["--season", "s09", "--config-dir", "custom", "--dry-run", "--verbose", "--start-delay", "1.5"])
    assert (args.season, args.config_dir, args.dry_run, args.verbose, args.start_delay) == ("s09", "custom", True, True, 1.5)
    with pytest.raises(SystemExit):
        runner.parse_args(["--start-delay", "nan"])
