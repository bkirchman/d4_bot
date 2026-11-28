from __future__ import annotations

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.detection import FillLevelDetector, FillLevelResult, ScreenModeResult
from framework.contrib.content_loops.interpreter import LoopInterpreter
from framework.contrib.content_loops.registries import CommandRegistry
from framework.contrib.content_loops.schema import BranchStep, CommandStep, LoopDefinition
from framework.interfaces import StampedFrame
from d4_bot.detectors import build_detector_registry, build_detectors, load_rois
from d4_bot.detectors.fill_level import CadencedFillLevelDetector
from d4_bot.health import load_health_config
from d4_bot.state import GameState, GameStateUpdater


@pytest.fixture
def configured_detector_dir(tmp_path: Path) -> Path:
    detector_dir = tmp_path / "detectors"
    detector_dir.mkdir()
    shutil.copyfile(REPO_ROOT / "configs" / "detectors" / "health_globe.yaml", detector_dir / "health_globe.yaml")
    return detector_dir


def _config() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "detectors" / "health_globe.yaml").read_text(encoding="utf-8"))


def _image(filled: bool) -> np.ndarray:
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    x, y, w, h = rois["health_globe"]
    image = np.zeros((y + h, x + w, 3), dtype=np.uint8)
    if filled:
        top = _config()["full_row"]
        image[y + top : y + h, x : x + w] = (0, 0, 255)
    return image


def _frame(frame_id: int, filled: bool) -> StampedFrame:
    return StampedFrame(frame_id=frame_id, timestamp=float(frame_id), frame=_image(filled))


def test_build_health_globe_from_yaml(configured_detector_dir: Path) -> None:
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    detector = build_detectors(configured_detector_dir, rois, {})["health_globe"]
    assert isinstance(detector, CadencedFillLevelDetector)
    assert isinstance(detector.detector, FillLevelDetector)
    cfg = _config()
    assert detector.detector.roi == rois["health_globe"]
    assert detector.detector.hue_range == tuple(cfg["hue_range"])
    assert detector.detector.saturation_min == cfg["saturation_min"]
    assert detector.detector.value_min == cfg["value_min"]
    assert detector.detector.row_fraction == cfg["row_fraction"]
    assert detector.detector.min_consecutive_rows == cfg["min_consecutive_rows"]
    assert detector.detector.full_row == cfg["full_row"]
    assert detector.detector.empty_row == cfg["empty_row"]


def test_health_globe_cadence_and_state_origin(configured_detector_dir: Path) -> None:
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    detector = build_detectors(configured_detector_dir, rois, {})["health_globe"]
    updater = GameStateUpdater({"health_globe": detector}, load_health_config(REPO_ROOT / "configs", "s09"))

    before_first = updater.update(_frame(1, True))
    assert before_first.health_fill_fraction is None
    assert before_first.health_liquid_found is False
    assert before_first.health_fill_frame_id is None

    measured = updater.update(_frame(2, True))
    assert measured.health_fill_fraction == pytest.approx(1.0)
    assert measured.health_liquid_found is True
    assert measured.health_fill_frame_id == 2

    cached = updater.update(_frame(3, False))
    assert cached.health_fill_fraction == measured.health_fill_fraction
    assert cached.health_liquid_found is True
    assert cached.health_fill_frame_id == 2

    missing = updater.update(_frame(4, False))
    assert missing.health_fill_fraction is None
    assert missing.health_liquid_found is False
    assert missing.health_fill_frame_id == 4


def test_health_state_defaults_when_detector_missing() -> None:
    state = GameStateUpdater({}, load_health_config(REPO_ROOT / "configs", "s09")).update(_frame(0, False))
    assert state.health_fill_fraction is None
    assert state.health_liquid_found is False
    assert state.health_fill_frame_id is None


def test_health_state_uses_current_frame_for_uncadenced_detector() -> None:
    result = FillLevelResult(True, 10, 0.75, 20)
    state = GameStateUpdater({"health_globe": lambda frame: result}, load_health_config(REPO_ROOT / "configs", "s09")).update(_frame(9, True))
    assert state.health_fill_fraction == 0.75
    assert state.health_liquid_found is True
    assert state.health_fill_frame_id == 9


def test_health_registry_reads_snapshot_not_detector(configured_detector_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    def fail_inference(detector: FillLevelDetector, frame: object) -> bool:
        raise AssertionError("registry must not run the health detector")

    monkeypatch.setattr(FillLevelDetector, "__call__", fail_inference)
    state = GameState(frame_id=4, timestamp=0.0, character_moving=False, character_moving_frame_id=4)
    registry = build_detector_registry(configured_detector_dir, rois, {}, state_provider=lambda: state)
    assert "health_globe" not in registry
    predicate = registry.get("health_low")
    assert predicate(_image(True)) is False
    state = replace(state, health_status="LOW", health_low=True)
    assert predicate(_image(False)) is True
    state = replace(state, health_status="OCCLUDED", health_low=False)
    assert predicate(_image(True)) is False


def test_health_registry_requires_available_snapshot(configured_detector_dir: Path) -> None:
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    without_provider = build_detector_registry(configured_detector_dir, rois, {})
    with pytest.raises(RuntimeError, match="requires a GameState provider"):
        without_provider.get("health_low")(_image(True))
    without_state = build_detector_registry(configured_detector_dir, rois, {}, state_provider=lambda: None)
    with pytest.raises(RuntimeError, match="requires a current GameState snapshot"):
        without_state.get("health_low")(_image(True))


def test_other_fill_level_registry_predicates_are_preserved(configured_detector_dir: Path) -> None:
    shutil.copyfile(configured_detector_dir / "health_globe.yaml", configured_detector_dir / "other_fill.yaml")
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    registry = build_detector_registry(configured_detector_dir, rois, {})
    assert registry.get("other_fill")(_image(True)) is True
    assert registry.get("other_fill")(_image(False)) is False


def test_health_low_name_is_reserved(configured_detector_dir: Path) -> None:
    shutil.copyfile(configured_detector_dir / "health_globe.yaml", configured_detector_dir / "health_low.yaml")
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    with pytest.raises(ValueError, match="reserved for the GameState predicate"):
        build_detector_registry(configured_detector_dir, rois, {})


def test_health_registry_uses_updater_verdict_without_rerunning_detectors(configured_detector_dir: Path) -> None:
    class Health:
        calls = 0

        def update(self, frame: StampedFrame) -> FillLevelResult:
            self.calls += 1
            return FillLevelResult(True, 0, 0.3, 0)

    class Screen:
        calls = 0
        last_inference_frame_id = 4
        mounted_evidence: tuple[str, ...] = ()
        mode = "IN_WORLD"

        def update(self, frame: StampedFrame) -> ScreenModeResult:
            self.calls += 1
            return ScreenModeResult(self.mode, self.mode, ())

    health = Health()
    screen = Screen()
    updater = GameStateUpdater({"health_globe": health, "screen_mode": screen}, load_health_config(REPO_ROOT / "configs", "s09"))
    state = updater.update(_frame(4, True))
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    registry = build_detector_registry(configured_detector_dir, rois, {}, state_provider=lambda: state)
    assert registry.get("health_low")(_image(False)) is True
    screen.mode = "MAP"
    screen.last_inference_frame_id = 5
    state = updater.update(_frame(5, True))
    assert registry.get("health_low")(_image(True)) is False
    assert (health.calls, screen.calls) == (2, 2)


@pytest.mark.parametrize(("low", "expected"), [(False, "healthy"), (True, "low")])
def test_health_registry_works_with_frame_based_interpreter(
    configured_detector_dir: Path, low: bool, expected: str,
) -> None:
    state = GameState(
        frame_id=4, timestamp=0.0, character_moving=False, character_moving_frame_id=4,
        health_status="LOW" if low else "OK", health_low=low,
    )
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    registry = build_detector_registry(configured_detector_dir, rois, {}, state_provider=lambda: state)
    commands = CommandRegistry()
    commands.register("low", lambda: "low")
    commands.register("healthy", lambda: "healthy")
    definition = LoopDefinition("test", [
        BranchStep("health_low", [CommandStep("low")], [CommandStep("healthy")])
    ])
    interpreter = LoopInterpreter({"test": definition}, commands, registry, "test")
    assert interpreter.tick(_frame(4, False), {}) is None
    action = interpreter.tick(_frame(5, False), {})
    assert action is not None and action.payload == expected


def test_health_detector_rejects_missing_roi_and_invalid_cadence(configured_detector_dir: Path) -> None:
    cfg_path = configured_detector_dir / "health_globe.yaml"
    config = _config()
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    del config["roi"]
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key 'roi'"):
        build_detectors(configured_detector_dir, rois, {})
    config["roi"] = "health_globe"
    config["cadence"] = 0
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="cadence must be >= 1"):
        build_detectors(configured_detector_dir, rois, {})
