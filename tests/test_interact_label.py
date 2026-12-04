from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from d4_bot.detectors import build_detector_registry, build_detectors, load_rois
from d4_bot.detectors.interact_label import InteractLabelDetector, InteractLabelResult
from d4_bot.health import load_health_config
from d4_bot.state import GameState, GameStateUpdater
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
FRAMES = ROOT / "frames" / "wl_w3_tree_turnin" / "frames"


def detector() -> InteractLabelDetector:
    result = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["interact_label"])
    assert isinstance(result["interact_label"], InteractLabelDetector)
    return result["interact_label"]


def recorded(number: int) -> np.ndarray:
    path = FRAMES / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame not available: {path}")
    result = cv2.imread(str(path))
    assert result is not None
    return result


def image(position: tuple[int, int], *, title: bool = True, prompt: bool = True) -> np.ndarray:
    d = detector()
    result = np.zeros((1080, 1920, 3), dtype=np.uint8)
    x, y = position
    for template, dx, dy, enabled in ((d.title, 0, 0, title), (d.prompt, *d.offset, prompt)):
        if enabled:
            h, w = template.shape[:2]
            result[y + dy:y + dy + h, x + dx:x + dx + w] = template
    return result


def measure(frame: np.ndarray) -> InteractLabelResult:
    result = detector().update(StampedFrame(0, 0, frame))
    assert result is not None
    return result


@pytest.mark.parametrize(("frame_id", "present"), [
    (970, False), (1000, False), (1090, False), (1150, False),
    (1400, True), (1455, True), (2400, True),
])
def test_recorded_frames(frame_id: int, present: bool) -> None:
    result = measure(recorded(frame_id))
    assert result.present is present
    if present:
        assert result.x is not None and abs(result.x - 820) <= 8
        assert result.y is not None and abs(result.y - 122) <= 8
        assert result.score >= 0.8
    else:
        assert result.x is None and result.y is None


def test_templates_match_recorded_crops() -> None:
    source = recorded(1400)
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    for name in ("title", "prompt"):
        x, y, w, h = config[name]["crop"]
        assert np.array_equal(cv2.imread(str(ROOT / config[name]["template"])), source[y:y + h, x:x + w])


def test_recorded_scan_reports_present_range() -> None:
    d = detector()
    present = [number for number in range(1200, 1501, 3) if d._measure(recorded(number))[0]]
    assert present == list(range(1308, 1501, 3))


@pytest.mark.parametrize("position", [(610, 70), (820, 122), (1180, 250)])
def test_synthetic_label_positions(position: tuple[int, int]) -> None:
    result = measure(image(position))
    assert result.present and (result.x, result.y) == position and result.score > 0.99


def test_outside_search_roi_is_absent() -> None:
    assert not measure(image((100, 100))).present


@pytest.mark.parametrize(("title", "prompt"), [(True, False), (False, True)])
def test_both_templates_required(title: bool, prompt: bool) -> None:
    assert not measure(image((820, 122), title=title, prompt=prompt)).present


def test_distant_prompt_is_not_paired() -> None:
    frame = image((820, 122), prompt=False)
    prompt = detector().prompt
    h, w = prompt.shape[:2]
    frame[250:250 + h, 1000:1000 + w] = prompt
    assert not measure(frame).present


def test_heavily_blurred_label_is_absent() -> None:
    result = measure(cv2.GaussianBlur(image((820, 122)), (19, 19), 0))
    assert not result.present and result.score < 0.8


@pytest.mark.parametrize(("key", "value"), [
    ("roi", "missing"), ("cadence", 0), ("cadence", True), ("prompt_offset", [0]),
    ("prompt_offset", [True, 1]), ("offset_tolerance", [-1, 0]), ("title", None),
    ("prompt", None), ("prompt_offset", [9000, 9000]), ("offset_tolerance", [800, 0]),
])
def test_invalid_config(key: str, value: object) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    config[key] = value
    with pytest.raises(ValueError, match=key):
        InteractLabelDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize("key", ["roi", "title", "prompt", "prompt_offset", "offset_tolerance", "cadence"])
def test_required_config_keys(key: str) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    del config[key]
    with pytest.raises(ValueError, match=key):
        InteractLabelDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize(("key", "field", "value"), [
    ("title", "threshold", float("nan")), ("prompt", "threshold", -1),
    ("title", "threshold", 1.1), ("prompt", "threshold", True),
    ("title", "crop", [0, 0, 5, 5]), ("prompt", "crop", [600, 60, 0, 1]),
    ("title", "template", "missing.png"),
])
def test_invalid_template_config(key: str, field: str, value: object) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    config[key][field] = value
    with pytest.raises(ValueError):
        InteractLabelDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize(("key", "field"), [(key, field) for key in ("title", "prompt")
                                            for field in ("threshold", "crop", "template")])
def test_required_template_keys(key: str, field: str) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    del config[key][field]
    with pytest.raises(ValueError):
        InteractLabelDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


def test_invalid_roi_rejected() -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="roi"):
        InteractLabelDetector(config, {"interact_label_search": (0, 0, 0, 4)}, ROOT)
    with pytest.raises(ValueError, match="ROI"):
        measure(np.zeros((20, 20, 3), dtype=np.uint8))


def test_cadence_and_state_wiring() -> None:
    updater = GameStateUpdater({"interact_label": detector()}, load_health_config(CONFIG, "s09"))
    frame = image((820, 122))
    assert updater.update(StampedFrame(1, 0, frame)).interact_label is None
    first = updater.update(StampedFrame(3, 0, frame))
    assert first.interact_label is not None and first.interact_label.present and first.interact_label_frame_id == 3
    cached = updater.update(StampedFrame(4, 0, np.zeros_like(frame)))
    assert cached.interact_label == first.interact_label and cached.interact_label_frame_id == 3
    absent = updater.update(StampedFrame(6, 0, np.zeros_like(frame)))
    assert absent.interact_label is not None and not absent.interact_label.present and absent.interact_label_frame_id == 6
    assert GameState(0, 0, False, 0).interact_label is None
    assert GameState(0, 0, False, 0).interact_label_frame_id is None


def test_invalid_state_result_rejected() -> None:
    updater = GameStateUpdater({"interact_label": lambda frame: True}, load_health_config(CONFIG, "s09"))
    with pytest.raises(TypeError, match="interact_label"):
        updater.update(StampedFrame(0, 0, None))


def test_registry_predicate(tmp_path: Path) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    for key in ("title", "prompt"):
        config[key]["template"] = str(ROOT / config[key]["template"])
    (tmp_path / "interact_label.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    predicate = build_detector_registry(tmp_path, load_rois(CONFIG / "rois.yaml"), {}).get("interact_label")
    assert predicate(image((820, 122))) is True
    assert predicate(np.zeros((1080, 1920, 3), dtype=np.uint8)) is False
