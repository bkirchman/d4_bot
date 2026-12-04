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


def detector() -> InteractLabelDetector:
    result = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["interact_label"])
    assert isinstance(result["interact_label"], InteractLabelDetector)
    return result["interact_label"]


def recorded(number: int, folder: str = "wl_w3_tree_turnin") -> np.ndarray:
    path = ROOT / "frames" / folder / "frames" / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame not available: {path}")
    result = cv2.imread(str(path))
    assert result is not None
    return result


def image(position: tuple[int, int], *, title: bool = True, glyph: bool = True,
          background: str = "dark", circle_only: bool = False) -> np.ndarray:
    d = detector()
    if background == "noisy":
        result = np.random.default_rng(42).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    else:
        result = np.full((1080, 1920, 3), 220 if background == "bright" else 0, dtype=np.uint8)
    x, y = position
    for template, dx, dy, enabled in ((d.title, 0, 0, title), (d.glyph, *d.offset, glyph)):
        if enabled:
            h, w = template.shape[:2]
            area = result[y + dy:y + dy + h, x + dx:x + dx + w]
            if template is d.glyph and circle_only:
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.ellipse(mask, (w // 2, h // 2), (w // 2 - 1, h // 2), 0, 0, 360, 255, -1)
                np.copyto(area, template, where=mask[:, :, None] != 0)
            else:
                area[:] = template
    return result


def measure(frame: np.ndarray) -> InteractLabelResult:
    result = detector().update(StampedFrame(0, 0, frame))
    assert result is not None
    return result


@pytest.mark.parametrize(("folder", "frame_id", "present"), [
    ("wl_w3_tree_turnin", 970, False), ("wl_w3_tree_turnin", 1000, False),
    ("wl_w3_tree_turnin", 1090, False), ("wl_w3_tree_turnin", 1150, False),
    ("wl_w3_tree_turnin", 1294, True), ("wl_w3_tree_turnin", 1400, True),
    ("wl_w3_tree_turnin", 1455, True), ("wl_w3_tree_turnin", 2400, True),
    ("turnin_walk_17", 1004, False), ("turnin_walk_17", 1008, True),
    ("turnin_walk_17", 1014, True), ("turnin_walk_17", 1020, True),
    ("turnin_walk_17", 1026, False), ("turnin_walk_17", 1100, False),
    ("turnin_walk_16", 1008, False), ("turnin_walk_16", 1032, True),
    ("turnin_walk_16", 1044, True),
])
def test_recorded_frames(folder: str, frame_id: int, present: bool) -> None:
    result = measure(recorded(frame_id, folder))
    assert result.present is present
    if present:
        assert result.x is not None and result.y is not None
        assert result.score >= 0.8
    else:
        assert result.x is None and result.y is None


def test_templates_match_recorded_crops() -> None:
    source = recorded(1400)
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    for name in ("title", "glyph"):
        x, y, w, h = config[name]["crop"]
        assert np.array_equal(cv2.imread(str(ROOT / config[name]["template"])), source[y:y + h, x:x + w])


def test_recorded_scan_reports_present_range() -> None:
    d = detector()
    present = [number for number in range(1200, 1501, 3) if d._measure(recorded(number))[0]]
    assert present == list(range(1293, 1501, 3))


@pytest.mark.parametrize(("folder", "expected"), [
    ("turnin_walk_17", list(range(1006, 1021, 3))),
    ("turnin_walk_16", list(range(1033, 1046, 3))),
])
def test_recorded_walk_scans(folder: str, expected: list[int]) -> None:
    d = detector()
    available = [n for n in range(940, 1251, 3)
                 if (ROOT / "frames" / folder / "frames" / f"frame_{n:08}.jpg").exists()]
    if not available:
        pytest.skip(f"recorded frames not available: {folder}")
    assert [n for n in available if d._measure(recorded(n, folder))[0]] == [
        n for n in expected if n in available
    ]


@pytest.mark.parametrize("position", [(610, 70), (820, 122), (1180, 250)])
def test_synthetic_label_positions(position: tuple[int, int]) -> None:
    result = measure(image(position))
    assert result.present and (result.x, result.y) == position and result.score > 0.99


@pytest.mark.parametrize("background", ["dark", "bright", "noisy"])
def test_glyph_on_different_backgrounds(background: str) -> None:
    result = measure(image((820, 122), background=background, circle_only=True))
    assert result.present and (result.x, result.y) == (820, 122)


def test_outside_search_roi_is_absent() -> None:
    assert not measure(image((100, 100))).present


@pytest.mark.parametrize(("title", "glyph"), [(True, False), (False, True)])
def test_both_templates_required(title: bool, glyph: bool) -> None:
    assert not measure(image((820, 122), title=title, glyph=glyph)).present


def test_distant_glyph_is_not_paired() -> None:
    frame = image((820, 122), glyph=False)
    glyph = detector().glyph
    h, w = glyph.shape[:2]
    frame[250:250 + h, 1000:1000 + w] = glyph
    assert not measure(frame).present


def test_green_square_is_not_glyph() -> None:
    frame = image((820, 122), glyph=False)
    d = detector()
    x, y = 820 + d.offset[0], 122 + d.offset[1]
    frame[y:y + 28, x:x + 28] = (0, 255, 0)
    result = measure(frame)
    assert not result.present and result.score < d.glyph_threshold


def test_full_glyph_window_must_fit_roi() -> None:
    assert not measure(image((741, 409))).present
    assert measure(image((741, 408))).present


def test_pairs_glyph_with_each_title_candidate() -> None:
    frame = image((741, 409), glyph=False)
    d = detector()
    h, w = d.title.shape[:2]
    frame[122:122 + h, 820:820 + w] = d.title
    h, w = d.glyph.shape[:2]
    x, y = 820 + d.offset[0], 122 + d.offset[1]
    frame[y:y + h, x:x + w] = d.glyph
    result = measure(frame)
    assert result.present and (result.x, result.y) == (820, 122)


def test_heavily_blurred_label_is_absent() -> None:
    result = measure(cv2.GaussianBlur(image((820, 122)), (19, 19), 0))
    assert not result.present and result.score < 0.8


@pytest.mark.parametrize(("key", "value"), [
    ("roi", "missing"), ("cadence", 0), ("cadence", True), ("prompt_offset", [0]),
    ("prompt_offset", [True, 1]), ("offset_tolerance", [-1, 0]), ("title", None),
    ("glyph", None), ("prompt_offset", [9000, 9000]), ("offset_tolerance", [1000, 0]),
])
def test_invalid_config(key: str, value: object) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    config[key] = value
    with pytest.raises(ValueError, match=key):
        InteractLabelDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize("key", ["roi", "title", "glyph", "prompt_offset", "offset_tolerance", "cadence"])
def test_required_config_keys(key: str) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    del config[key]
    with pytest.raises(ValueError, match=key):
        InteractLabelDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize(("key", "field", "value"), [
    ("title", "threshold", float("nan")), ("glyph", "threshold", -1),
    ("title", "threshold", 1.1), ("glyph", "threshold", True),
    ("title", "crop", [0, 0, 5, 5]), ("glyph", "crop", [600, 60, 0, 1]),
    ("title", "template", "missing.png"),
])
def test_invalid_template_config(key: str, field: str, value: object) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    config[key][field] = value
    with pytest.raises(ValueError):
        InteractLabelDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


@pytest.mark.parametrize(("key", "field"), [(key, field) for key in ("title", "glyph")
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


def test_glyph_template_requires_green_pixels(tmp_path: Path) -> None:
    config = yaml.safe_load((CONFIG / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    config["title"]["template"] = str(ROOT / config["title"]["template"])
    glyph_path = tmp_path / "not_green.png"
    assert cv2.imwrite(str(glyph_path), np.zeros((29, 28, 3), dtype=np.uint8))
    config["glyph"]["template"] = str(glyph_path)
    with pytest.raises(ValueError, match="glyph.*green"):
        InteractLabelDetector(config, load_rois(CONFIG / "rois.yaml"), ROOT)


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
    for key in ("title", "glyph"):
        config[key]["template"] = str(ROOT / config[key]["template"])
    (tmp_path / "interact_label.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    predicate = build_detector_registry(tmp_path, load_rois(CONFIG / "rois.yaml"), {}).get("interact_label")
    assert predicate(image((820, 122))) is True
    assert predicate(np.zeros((1080, 1920, 3), dtype=np.uint8)) is False
