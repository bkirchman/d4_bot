from __future__ import annotations

from pathlib import Path

import pytest

from framework.contrib.detection import ScreenModeResult
from framework.interfaces import StampedFrame
from d4_bot.detectors.segment_bar import SegmentBarResult
from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater


ROOT = Path(__file__).resolve().parents[1]


class Screen:
    mounted_evidence: tuple[str, ...] = ()
    last_inference_frame_id = 4

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def update(self, frame: StampedFrame) -> ScreenModeResult:
        return ScreenModeResult(self.mode, self.mode, ())


@pytest.mark.parametrize("mode,contiguous,expected", [
    ("MAP", True, 5), ("IN_WORLD", True, None), ("UNKNOWN", True, None), ("MAP", False, None),
])
def test_favors_require_committed_map_and_contiguous(mode: str, contiguous: bool, expected: int | None) -> None:
    result = SegmentBarResult((1.0,) * 5 + (0.0,) * 5, 5, contiguous, 2)
    updater = GameStateUpdater(
        {"screen_mode": Screen(mode), "grim_favors": lambda frame: result},
        load_health_config(ROOT / "configs", "s09"),
    )
    state = updater.update(StampedFrame(4, 0, None))
    assert state.grim_favors == expected
    assert state.grim_favors_frame_id == (2 if expected is not None else None)


def test_absent_detector_has_no_value() -> None:
    updater = GameStateUpdater({"screen_mode": Screen("MAP")}, load_health_config(ROOT / "configs", "s09"))
    state = updater.update(StampedFrame(4, 0, None))
    assert state.grim_favors is None and state.grim_favors_frame_id is None


def test_invalid_favors_detector_result_rejected() -> None:
    updater = GameStateUpdater(
        {"screen_mode": Screen("MAP"), "grim_favors": lambda frame: 5},
        load_health_config(ROOT / "configs", "s09"),
    )
    with pytest.raises(TypeError, match="grim_favors"):
        updater.update(StampedFrame(4, 0, None))
