from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_pan import MapPanDetector
from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
W1 = ROOT / "frames" / "wl_w1_map_pan_whisper" / "frames"
W1C = ROOT / "frames" / "wl_w1c_city_card" / "frames"


def image(folder: Path, number: int) -> np.ndarray:
    path = folder / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame not available: {path}")
    result = cv2.imread(str(path))
    assert result is not None
    return result


def detector(cadence: int = 1) -> MapPanDetector:
    cv2.setNumThreads(2)
    overrides = {"detectors": {"map_pan": {"cadence": cadence}}}
    built = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), overrides, include=["map_pan"])
    result = built["map_pan"]
    assert isinstance(result, MapPanDetector)
    return result


class Screen:
    def __init__(self) -> None:
        self.mode = "MAP"
        self.last_inference_frame_id = None

    def update(self, frame: StampedFrame) -> SimpleNamespace:
        self.last_inference_frame_id = frame.frame_id
        return SimpleNamespace(mode=self.mode)


class Hover:
    def __init__(self) -> None:
        self.rect = None

    def update(self, frame: StampedFrame) -> MapHoverResult:
        return MapHoverResult(True, 1, "whisper" if self.rect else None, self.rect,
                              0, 0, 0, None, False, None, None, None, frame.frame_id)


def replay(folder: Path, first: int, last: int):
    d = detector()
    return [d.update(StampedFrame(n, n / 60, image(folder, n))) for n in range(first - 1, last + 1)][1:]


@pytest.mark.parametrize(("dx", "dy"), [(5, 5), (30, -30), (120, 0), (0, 120), (120, 120)])
@pytest.mark.parametrize("cadence", [1, 3])
def test_synthetic_known_shift(dx: int, dy: int, cadence: int) -> None:
    d = detector(cadence)
    d.screen = Screen()
    d.hover = Hover()
    original = image(W1, 3085)
    shifted = cv2.warpAffine(original, np.float32([[1, 0, dx], [0, 1, dy]]), (1920, 1080))
    for n in range(1, cadence * 2):
        d.update(StampedFrame(n, n / 60, original))
    result = d.update(StampedFrame(cadence * 2, cadence * 2 / 60, shifted))
    print("synthetic", dx, dy, result)
    assert result.valid
    assert result.span_frames == cadence
    assert d._previous.shape == (250, 480)
    assert result.dx == pytest.approx(dx, abs=2) and result.dy == pytest.approx(dy, abs=2)


def test_downscaled_mask_excludes_partially_covered_pixels() -> None:
    d = detector()
    mask = d._mask(((521, 181, 1, 1),))
    assert mask.shape == (250, 480)
    assert mask[0, 0] == 0
    assert mask[0, 1] == mask[1, 0] == mask[1, 1] == 1


def test_hud_and_moving_card_edges_do_not_bias_shift() -> None:
    d = detector()
    d.screen = Screen()
    d.hover = hover = Hover()
    first = image(W1, 3085)
    second = cv2.warpAffine(first, np.float32([[1, 0, 30], [0, 1, -5]]), (1920, 1080))
    # Overlay unrelated, high-contrast pixels in the masked reticle and moving card.
    rng = np.random.default_rng(42)
    card = rng.integers(0, 256, (200, 180, 3), dtype=np.uint8)
    first[250:450, 1050:1230] = card
    second[270:470, 1070:1250] = card
    first[490:590, 868:968] = 0
    second[490:590, 868:968] = 255
    first[180:190, 820:1100] = 0
    second[180:190, 820:1100] = 255
    hover.rect = (1050, 250, 180, 200)
    d.update(StampedFrame(1, 0, first))
    hover.rect = (1070, 270, 180, 200)
    result = d.update(StampedFrame(2, 1 / 60, second))
    assert result.valid
    assert result.dx == pytest.approx(30, abs=2) and result.dy == pytest.approx(-5, abs=2)


def test_screen_and_card_transition_gate_only_transition_frame() -> None:
    d = detector()
    d.screen = screen = Screen()
    d.hover = hover = Hover()
    frame = image(W1, 3085)
    results = []
    for n, rect in enumerate((None, None, (1050, 250, 180, 200), (1050, 250, 180, 200), None, None), 1):
        hover.rect = rect
        results.append(d.update(StampedFrame(n, n / 60, frame)))
    assert [r.valid for r in results] == [False, True, False, True, False, True]
    screen.mode = "IN_WORLD"
    assert not d.update(StampedFrame(7, 7 / 60, frame)).valid
    screen.mode = "MAP"
    assert not d.update(StampedFrame(8, 8 / 60, frame)).valid
    assert d.update(StampedFrame(9, 9 / 60, frame)).valid


def test_zoom_guard_and_frame_gap() -> None:
    d = detector()
    d.screen = Screen()
    d.hover = Hover()
    d.zoom_guard_frames = 3
    first = image(W1, 3085)
    zoomed = cv2.warpAffine(first, cv2.getRotationMatrix2D((960, 540), 0, 1.02), (1920, 1080))
    assert not d.update(StampedFrame(1, 0, first)).valid
    assert not d.update(StampedFrame(2, 1 / 60, zoomed)).valid
    for frame_id in (3, 4, 5):
        assert not d.update(StampedFrame(frame_id, frame_id / 60, zoomed)).valid
    assert d.update(StampedFrame(6, 6 / 60, zoomed)).valid
    assert not d.update(StampedFrame(8, 8 / 60, zoomed)).valid
    assert d.update(StampedFrame(9, 9 / 60, zoomed)).valid


def test_low_confidence_is_invalid() -> None:
    d = detector()
    d.screen = Screen()
    d.hover = Hover()
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    d.update(StampedFrame(1, 0, blank))
    result = d.update(StampedFrame(2, 1 / 60, blank))
    assert result.response < d.min_response and not result.valid


def test_game_state_exposes_opt_in_result() -> None:
    d = detector()
    d.screen = Screen()
    d.hover = Hover()
    updater = GameStateUpdater({"map_pan": d}, load_health_config(CONFIG, "s09"))
    state = updater.update(StampedFrame(1, 0, image(W1, 3085)))
    assert state.map_pan is not None and state.map_pan.frame_id == state.map_pan_frame_id == 1
    assert not state.map_pan.valid


def test_default_cadence_emits_once_per_sample_and_tracks_gaps() -> None:
    built = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["map_pan"])
    d = built["map_pan"]
    assert isinstance(d, MapPanDetector) and d.cadence == 3
    d.screen = Screen()
    d.hover = Hover()
    frame = image(W1, 3085)
    updater = GameStateUpdater({"map_pan": d}, load_health_config(CONFIG, "s09"))
    states = [updater.update(StampedFrame(n, n / 60, frame)) for n in range(1, 10)]
    assert [s.map_pan_frame_id for s in states] == [None, None, 3, None, None, 6, None, None, 9]
    assert states[2].map_pan is not None and states[2].map_pan.span_frames == 0
    assert states[5].map_pan is not None and states[5].map_pan.span_frames == 3 and states[5].map_pan.valid
    assert states[8].map_pan is not None and states[8].map_pan.span_frames == 3 and states[8].map_pan.valid
    assert d.update(StampedFrame(10, 10 / 60, frame)) is None
    result = d.update(StampedFrame(12, 12 / 60, frame))
    assert result is not None and result.span_frames == 3 and not result.valid
    assert d.update(StampedFrame(13, 13 / 60, frame)) is None
    assert d.update(StampedFrame(14, 14 / 60, frame)) is None
    result = d.update(StampedFrame(15, 15 / 60, frame))
    assert result is not None and result.span_frames == 3 and result.valid
    result = d.update(StampedFrame(21, 21 / 60, frame))
    assert result is not None and result.span_frames == 6 and not result.valid
    with pytest.raises(ValueError, match="IDs must increase"):
        d.update(StampedFrame(21, 21 / 60, frame))


def test_cadence_three_card_transitions_invalidate_sampled_span() -> None:
    d = detector(3)
    d.screen = Screen()
    d.hover = hover = Hover()
    frame = image(W1, 3085)
    observed = []
    for n in range(1, 16):
        hover.rect = (1050, 250, 180, 200) if 5 <= n < 11 else None
        result = d.update(StampedFrame(n, n / 60, frame))
        if result is not None:
            observed.append((result.frame_id, result.valid, result.span_frames))
    assert observed == [(3, False, 0), (6, False, 3), (9, True, 3), (12, False, 3), (15, True, 3)]


@pytest.mark.parametrize("cadence", [0, -1, True, 1.5])
def test_cadence_validation(cadence: object) -> None:
    with pytest.raises(ValueError, match="cadence"):
        detector(cadence)


@pytest.mark.slow
def test_cadence_three_matches_single_frame_left_hold() -> None:
    detectors = (detector(1), detector(3))
    sums = [0.0, 0.0]
    counts = [0, 0]
    for n in range(2988, 3128):
        frame = StampedFrame(n, n / 60, image(W1, n))
        for i, d in enumerate(detectors):
            result = d.update(frame)
            if result is not None and result.span_frames:
                assert result.valid, result
                assert result.span_frames == d.cadence
                sums[i] += result.dx
                counts[i] += 1
    print("W1 left hold cadence 1 and 3:", sums, "comparisons:", counts)
    assert sums[1] == pytest.approx(sums[0], rel=0.05)


def test_real_card_transition_frames() -> None:
    transitions = []
    for first, last in ((340, 350), (810, 840)):
        d = detector()
        previous = None
        for n in range(first, last + 1):
            result = d.update(StampedFrame(n, n / 60, image(W1C, n)))
            hover = d._previous_hover
            present = hover is not None and hover.card_rect is not None
            if previous is not None and present != previous:
                transitions.append(n)
                assert not result.valid
            if n in (345, 834):
                assert result.valid
            previous = present
    # Header-word dropouts on the fading waypoint (815-816, 826, 832) keep a rect via the generic "other" card.
    assert transitions == [342, 833]


@pytest.mark.parametrize(("cadence", "first", "last"), [
    pytest.param(1, 750, 870, id="1-750-870", marks=pytest.mark.slow),
    pytest.param(1, 990, 1020, id="1-990-1020"),
    pytest.param(3, 750, 870, id="3-750-870"),
    pytest.param(3, 990, 1020, id="3-990-1020"),
])
def test_real_zoom_frames_invalid(first: int, last: int, cadence: int) -> None:
    d = detector(cadence)
    results = []
    for n in range(first - cadence, last + 1):
        result = d.update(StampedFrame(n, n / 60, image(W1, n)))
        if n >= first and result is not None:
            results.append(result)
    assert results and not any(result.valid for result in results)


@pytest.mark.slow
def test_real_w1_taps() -> None:
    left = replay(W1, 1580, 1630)
    right = replay(W1, 2420, 2480)
    sums = [sum(r.dx for r in results if r.valid) for results in (left, right)]
    print("W1 tap dx sums:", sums)
    assert 80 <= -sums[0] <= 100
    assert 80 <= sums[1] <= 100


@pytest.mark.slow
def test_real_w1_holds() -> None:
    left = replay(W1, 2989, 3127)
    right = replay(W1, 3251, 3389)
    sums = [sum(r.dx for r in results if r.valid) for results in (left, right)]
    print("W1 hold dx sums:", sums)
    assert -sums[0] == pytest.approx(2200, rel=0.05)
    assert sums[1] == pytest.approx(2200, rel=0.05)
    assert sums[1] == pytest.approx(-sums[0], rel=0.05)
