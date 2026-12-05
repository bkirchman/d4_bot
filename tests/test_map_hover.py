from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.map_hover import MapHoverDetector, MapHoverResult
from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater
from framework.contrib.detection import ScreenModeResult
from framework.contrib.text import TextEngine
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
FRAMES = ROOT / "frames" / "wl_w1_map_pan_whisper" / "frames"


def recorded(number: int) -> np.ndarray:
    path = FRAMES / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame not available: {path}")
    image = cv2.imread(str(path))
    assert image is not None
    return image


def settings() -> dict:
    return yaml.safe_load((CONFIG / "detectors" / "map_hover.yaml").read_text(encoding="utf-8"))


def detector(
    config: dict | None = None, *, text_engine: TextEngine | None = None, season: str | None = None,
) -> MapHoverDetector:
    return MapHoverDetector(
        config or settings(), load_rois(CONFIG / "rois.yaml"), ROOT, text_engine=text_engine, season=season,
    )


def measure(image: np.ndarray) -> MapHoverResult:
    result = detector().update(StampedFrame(0, 0.0, image))
    assert result is not None
    return result


@pytest.mark.parametrize(("number", "reticle", "kind"), [
    (1799, True, "whisper"), (3957, True, "whisper"), (5575, True, "whisper"),
    (3990, True, "whisper"),
    (5815, True, "whisper"), (6235, True, "whisper"), (6594, True, "whisper"),
    (7373, True, "waypoint"), (481, True, None), (1440, True, None), (5784, True, None),
    (100, False, None), (7493, False, None), (7524, False, None), (8000, False, None),
])
def test_recorded_frames(number: int, reticle: bool, kind: str | None) -> None:
    result = measure(recorded(number))
    print(number, result)
    assert result.reticle_present is reticle
    assert result.card_kind == kind
    assert (result.card_rect is not None) is (kind is not None)
    assert (result.header_x is not None) is (kind is not None)
    assert (result.title, result.objective, result.expiry) == (None, None, None)


@pytest.mark.parametrize("background", [0, 45, 130])
@pytest.mark.parametrize(("kind", "number", "roi"), [
    ("whisper", 5815, (1006, 61, 400, 603)),
    ("waypoint", 7373, (695, 139, 450, 365)),
])
def test_pasted_cards_on_backgrounds(kind: str, number: int, roi: tuple[int, int, int, int], background: int) -> None:
    source = recorded(number)
    image = np.full_like(source, background)
    x, y, w, h = roi
    image[y:y + h, x:x + w] = source[y:y + h, x:x + w]
    assert measure(image).card_kind == kind


def test_card_outside_whisper_band_is_absent() -> None:
    source = recorded(5815)
    image = np.zeros_like(source)
    image[61:664, 500:900] = source[61:664, 1006:1406]
    assert measure(image).card_kind is None


def test_header_word_without_panel_is_absent() -> None:
    source = recorded(5815)
    image = np.zeros_like(source)
    image[90:115, 1160:1250] = source[90:115, 1160:1250]
    result = measure(image)
    assert result.whisper_score > 0.99
    assert result.card_kind is None


def test_header_glyph_and_corner_without_panel_are_absent() -> None:
    source = recorded(5815)
    image = np.zeros_like(source)
    image[90:115, 1160:1250] = source[90:115, 1160:1250]
    image[521:548, 1021:1048] = source[521:548, 1021:1048]
    image[644:664, 1006:1026] = source[644:664, 1006:1026]
    assert measure(image).card_kind is None


def test_simultaneous_cards_are_ambiguous() -> None:
    whisper, waypoint = recorded(5815), recorded(7373)
    image = np.zeros_like(whisper)
    image[139:504, 695:1145] = waypoint[139:504, 695:1145]
    image[61:664, 1006:1406] = whisper[61:664, 1006:1406]
    result = measure(image)
    assert result.ambiguous
    assert result.card_kind is None and result.card_rect is None


def test_reticle_over_bright_icon() -> None:
    config = settings()
    template = cv2.imread(str(ROOT / config["reticle"]["template"]), cv2.IMREAD_UNCHANGED)
    image = np.full((1080, 1920, 3), 100, dtype=np.uint8)
    x, y, w, h = config["reticle"]["crop"]
    image[y + 22:y + 62, x + 22:x + 62] = 255
    area = image[y:y + h, x:x + w]
    mask = template[:, :, 3] != 0
    area[mask] = template[:, :, :3][mask]
    assert measure(image).reticle_present


def test_two_chevrons_are_not_a_reticle() -> None:
    config = settings()
    template = cv2.imread(str(ROOT / config["reticle"]["template"]), cv2.IMREAD_UNCHANGED)
    image = np.full((1080, 1920, 3), 100, dtype=np.uint8)
    x, y, w, h = config["reticle"]["crop"]
    area = image[y:y + h, x:x + w]
    mask = template[:, :, 3] != 0
    mask[24:57, :] = False
    area[mask] = template[:, :, :3][mask]
    assert not measure(image).reticle_present


@pytest.mark.parametrize("brightness", [150, 200, 255])
def test_uniform_bright_background_is_not_a_reticle(brightness: int) -> None:
    image = np.full((1080, 1920, 3), brightness, dtype=np.uint8)
    assert not measure(image).reticle_present


@pytest.mark.parametrize(("key", "field", "value"), [
    ("whisper", "roi", "missing"), ("whisper", "crop", [0, 0, 0, 1]),
    ("waypoint", "template", "missing.png"), ("reticle", "scales", [0]),
    ("action", "threshold", float("nan")), ("text", "enabled", "yes"),
    ("text", "cadence", 0),
])
def test_invalid_config(key: str, field: str, value: object) -> None:
    config = deepcopy(settings())
    config[key][field] = value
    with pytest.raises(ValueError):
        detector(config)


def test_enabled_text_requires_engine_and_season() -> None:
    config = settings()
    config["text"]["enabled"] = True
    with pytest.raises(ValueError, match="text_engine and season"):
        detector(config)


def test_enabled_text_reads_anchored_regions() -> None:
    class Engine:
        def __init__(self) -> None:
            self.shapes: list[tuple[int, ...]] = []

        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            self.shapes.append(image.shape)
            return f"line {image.shape[0]}", 1.0

    config = settings()
    config["text"] = {"enabled": True, "cadence": 3}
    engine = Engine()
    d = detector(config, text_engine=engine, season="s09")
    assert d._text_reader is not None
    times = iter(float(i) for i in range(100))
    d._text_reader._clock = lambda: next(times)
    first = d.update(StampedFrame(0, 0, recorded(5815)))
    assert first is not None and (first.title, first.objective, first.expiry) == (
        "line 40", "line 75", "line 35",
    )
    moved = d.update(StampedFrame(3, 0, recorded(1799)))
    assert moved is not None and moved.title == "line 40" and moved.objective == "line 75"
    assert (40, 360) in engine.shapes and (75, 360) in engine.shapes and (35, 360) in engine.shapes


def test_factory_text_uses_vocabulary_and_season_override() -> None:
    class Engine:
        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            return "wejinhani", 1.0

    detectors = build_detectors(
        CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"),
        {"detectors": {"map_hover": {"text": {"enabled": True}}}},
        include=["map_hover"], text_engine=Engine(), season="s09",
    )
    d = detectors["map_hover"]
    assert isinstance(d, MapHoverDetector)
    result = d.update(StampedFrame(0, 0, recorded(7373)))
    assert result is not None and result.title == "Wejinhani"


def test_detector_factory_and_state_mode_gate() -> None:
    d = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["map_hover"])

    class Screen:
        last_inference_frame_id = 0
        mounted_evidence: tuple[str, ...] = ()
        mode = "MAP"

        def update(self, frame: StampedFrame) -> ScreenModeResult:
            self.last_inference_frame_id = frame.frame_id
            return ScreenModeResult(self.mode, self.mode, ())

    screen = Screen()
    updater = GameStateUpdater({"screen_mode": screen, **d}, load_health_config(CONFIG, "s09"))
    image = recorded(5815)
    state = updater.update(StampedFrame(0, 0, image))
    assert state.map_hover is not None and state.map_hover.card_kind == "whisper"
    assert state.map_hover_frame_id == 0
    cached = updater.update(StampedFrame(1, 0, image))
    assert cached.map_hover == state.map_hover and cached.map_hover_frame_id == 0
    screen.mode = "IN_WORLD"
    assert updater.update(StampedFrame(2, 0, image)).map_hover is None
