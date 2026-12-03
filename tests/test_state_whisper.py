from __future__ import annotations

from pathlib import Path

import pytest

from d4_bot.detectors.cadence import CadencedDetector
from d4_bot.health import load_health_config
from d4_bot.state import GameState, GameStateUpdater
from framework.contrib.detection import ScreenModeResult
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]


class Whisper:
    last_inference_frame_id = 3

    def __init__(self, value: object) -> None:
        self.value = value

    def update(self, frame: StampedFrame) -> object:
        return self.value


class Screen:
    mounted_evidence: tuple[str, ...] = ()
    last_inference_frame_id = 4

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def update(self, frame: StampedFrame) -> ScreenModeResult:
        return ScreenModeResult(self.mode, self.mode, ())


def _updater(detectors: dict[str, object]) -> GameStateUpdater:
    return GameStateUpdater(detectors, load_health_config(ROOT / "configs", "s09"))


@pytest.mark.parametrize("value", [True, False, None])
def test_whisper_state_value_and_inference_frame_id(value: bool | None) -> None:
    state = _updater({"whisper_silenced": Whisper(value)}).update(StampedFrame(4, 0, None))
    assert state.whisper_silenced is value
    assert state.whisper_silenced_frame_id == (3 if value is not None else None)


def test_whisper_state_defaults_when_detector_absent() -> None:
    state = _updater({}).update(StampedFrame(4, 0, None))
    assert state.whisper_silenced is None
    assert state.whisper_silenced_frame_id is None
    assert GameState(4, 0, False, 4).whisper_silenced is None
    assert GameState(4, 0, False, 4).whisper_silenced_frame_id is None


@pytest.mark.parametrize("value", ["false", 0, 1, [], object()])
def test_whisper_state_rejects_non_bool(value: object) -> None:
    with pytest.raises(TypeError, match="Detector 'whisper_silenced' must return bool or None"):
        _updater({"whisper_silenced": Whisper(value)}).update(StampedFrame(4, 0, None))


@pytest.mark.parametrize("mode", ["IN_WORLD", "MAP", "UNKNOWN"])
def test_whisper_state_is_not_gated_by_screen_mode(mode: str) -> None:
    state = _updater({"screen_mode": Screen(mode), "whisper_silenced": Whisper(True)}).update(
        StampedFrame(4, 0, None),
    )
    assert state.screen_mode == mode
    assert state.whisper_silenced is True
    assert state.whisper_silenced_frame_id == 3


def test_whisper_state_before_first_read_and_on_cached_frames() -> None:
    detector = CadencedDetector(lambda image: image, 3)
    updater = _updater({"whisper_silenced": detector})
    before = updater.update(StampedFrame(1, 0, True))
    first = updater.update(StampedFrame(3, 0, True))
    cached = updater.update(StampedFrame(4, 0, False))
    next_read = updater.update(StampedFrame(6, 0, False))
    assert (before.whisper_silenced, before.whisper_silenced_frame_id) == (None, None)
    assert (first.whisper_silenced, first.whisper_silenced_frame_id) == (True, 3)
    assert (cached.whisper_silenced, cached.whisper_silenced_frame_id) == (True, 3)
    assert (next_read.whisper_silenced, next_read.whisper_silenced_frame_id) == (False, 6)


def test_whisper_state_missing_detector_frame_id_is_none() -> None:
    state = _updater({"whisper_silenced": lambda frame: True}).update(StampedFrame(4, 0, None))
    assert state.whisper_silenced is True
    assert state.whisper_silenced_frame_id is None
