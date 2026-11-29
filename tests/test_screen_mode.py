from __future__ import annotations

import copy
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from d4_bot.detectors import build_detector_registry, build_detectors, load_rois
from d4_bot.detectors.screen_mode import CadencedScreenModeDetector
from framework.interfaces import StampedFrame


@pytest.fixture
def configured(tmp_path: Path) -> tuple[Path, dict]:
    config_dir = tmp_path / "configs"
    detector_dir = config_dir / "detectors"
    detector_dir.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "configs" / "detectors" / "screen_mode.yaml", detector_dir / "screen_mode.yaml")
    shutil.copytree(REPO_ROOT / "configs" / "templates" / "screen_mode", config_dir / "templates" / "screen_mode")
    cfg = yaml.safe_load((detector_dir / "screen_mode.yaml").read_text(encoding="utf-8"))
    return detector_dir, cfg


def _build(detector_dir: Path) -> CadencedScreenModeDetector:
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    detector = build_detectors(detector_dir, rois, {})["screen_mode"]
    assert isinstance(detector, CadencedScreenModeDetector)
    return detector


def _image(*names: str, map_pixels: int = 1470) -> np.ndarray:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "detectors" / "screen_mode.yaml").read_text(encoding="utf-8"))
    for name in names:
        spec = cfg["evidence"][name]
        x, y, w, _ = rois[spec["roi"]]
        if name == "map_tab":
            indices = np.arange(map_pixels)
            image[y + indices // w, x + indices % w] = (0, 0, 255)
        else:
            template = cv2.imread(str(REPO_ROOT / spec["template"]), cv2.IMREAD_COLOR)
            assert template is not None
            image[y : y + template.shape[0], x : x + template.shape[1]] = template
    return image


def _frame(frame_id: int, image: np.ndarray) -> StampedFrame:
    return StampedFrame(frame_id=frame_id, timestamp=float(frame_id), frame=image)


def test_configured_values(configured: tuple[Path, dict]) -> None:
    cfg = configured[1]
    assert (cfg["cadence"], cfg["enter_evaluations"], cfg["unknown_mode"]) == (2, 2, "UNKNOWN")
    assert cfg["mounted_evidence"] == ["horse_corner"]
    assert cfg["rules"] == [
        {"name": "DEATH", "any_of": ["death_banner"]},
        {"name": "MAP", "any_of": ["map_tab"]},
        {"name": "MENU_OTHER", "all_of": ["menu_lb", "menu_rb"]},
        {"name": "IN_WORLD", "any_of": ["gargoyle", "horse_corner"]},
    ]
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    assert {name: rois[name] for name in (
        "screen_gargoyle_search", "screen_death_banner_search", "screen_map_tab",
        "screen_menu_lb_search", "screen_menu_rb_search",
    )} == {
        "screen_gargoyle_search": (100, 966, 74, 65),
        "screen_death_banner_search": (730, 145, 450, 90),
        "screen_map_tab": (675, 15, 105, 35),
        "screen_menu_lb_search": (1480, 8, 90, 50),
        "screen_menu_rb_search": (1845, 8, 75, 50),
    }
    evidence = cfg["evidence"]
    assert evidence["map_tab"] == {
        "type": "color_match", "roi": "screen_map_tab", "hue_range": [170, 10],
        "saturation_min": 150, "value_min": 90, "pixel_threshold": 1470,
    }
    for name, template, roi, threshold in (
        ("death_banner", "death_banner", "screen_death_banner_search", 0.85),
        ("menu_lb", "lb_glyph", "screen_menu_lb_search", 0.90),
        ("menu_rb", "rb_glyph", "screen_menu_rb_search", 0.90),
        ("gargoyle", "gargoyle", "screen_gargoyle_search", 0.75),
        ("horse_corner", "horse_corner", "screen_gargoyle_search", 0.90),
    ):
        assert evidence[name] == {
            "type": "template_match", "template": f"configs/templates/screen_mode/{template}.png",
            "roi": roi, "threshold": threshold,
        }


@pytest.mark.parametrize(
    ("names", "mode", "matched"),
    [
        (("death_banner",), "DEATH", ("death_banner",)),
        (("map_tab",), "MAP", ("map_tab",)),
        (("menu_lb", "menu_rb"), "MENU_OTHER", ("menu_lb", "menu_rb")),
        (("gargoyle",), "IN_WORLD", ("gargoyle",)),
        (("horse_corner",), "IN_WORLD", ("horse_corner",)),
        (("menu_lb",), "UNKNOWN", ()),
        (("menu_rb",), "UNKNOWN", ()),
        (("menu_lb", "menu_rb", "gargoyle"), "MENU_OTHER", ("menu_lb", "menu_rb")),
        (("death_banner", "map_tab"), "DEATH", ("death_banner",)),
        ((), "UNKNOWN", ()),
    ],
)
def test_rules_and_priority(configured: tuple[Path, dict], names: tuple[str, ...], mode: str, matched: tuple[str, ...]) -> None:
    detector = _build(configured[0])
    image = _image(*names)
    first = detector.update(_frame(0, image))
    result = detector.update(_frame(2, image))
    assert first is not None and first.mode == "UNKNOWN" and first.raw_mode == mode
    assert result is not None
    assert (result.mode, result.raw_mode, result.matched) == (mode, mode, matched)
    assert detector.mounted_evidence == ("horse_corner",)


def test_map_pixel_threshold(configured: tuple[Path, dict]) -> None:
    detector = _build(configured[0])
    below = detector.update(_frame(0, _image("map_tab", map_pixels=1469)))
    at = detector.update(_frame(2, _image("map_tab", map_pixels=1470)))
    assert below is not None and below.raw_mode == "UNKNOWN"
    assert at is not None and at.raw_mode == "MAP"


def test_cadence_hysteresis_and_frame_origin(configured: tuple[Path, dict]) -> None:
    detector = _build(configured[0])
    world = _image("gargoyle")
    death = _image("death_banner")
    assert detector.update(_frame(1, world)) is None
    assert detector.last_inference_frame_id is None
    first = detector.update(_frame(2, world))
    assert first is not None and (first.mode, first.raw_mode) == ("UNKNOWN", "IN_WORLD")
    assert detector.update(_frame(3, death)) is first
    assert detector.last_inference_frame_id == 2
    entered = detector.update(_frame(4, world))
    assert entered is not None and entered.mode == "IN_WORLD"
    changed = detector.update(_frame(6, death))
    assert changed is not None and (changed.mode, changed.raw_mode) == ("UNKNOWN", "DEATH")
    assert detector.update(_frame(7, world)) is changed
    assert detector.last_inference_frame_id == 6
    entered_death = detector.update(_frame(8, death))
    assert entered_death is not None and entered_death.mode == "DEATH"
    assert detector.last_inference_frame_id == 8


def test_relative_templates_are_resolved_from_config_root(configured: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    result = _build(configured[0]).update(_frame(0, _image("death_banner")))
    assert result is not None and result.raw_mode == "DEATH"


def test_screen_mode_not_in_boolean_registry(configured: tuple[Path, dict]) -> None:
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    registry = build_detector_registry(configured[0], rois, {})
    assert "screen_mode" not in registry


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.pop("rules"), "missing required key 'rules'"),
        (lambda c: c.update(rules=[]), "rules must be a non-empty list"),
        (lambda c: c["rules"][0].update(any_of=["missing"]), "unknown evidence 'missing'"),
        (lambda c: c["rules"][0].update(any_of="death_banner"), "any_of must be a list"),
        (lambda c: c["evidence"]["map_tab"].update(roi="missing"), "unknown roi 'missing'"),
        (lambda c: c["evidence"]["map_tab"].pop("roi"), "missing required key 'roi'"),
        (lambda c: c["evidence"]["map_tab"].update(hue_range=[1]), "hue_range must contain two values"),
        (lambda c: c["evidence"]["map_tab"].update(type="other"), "unsupported type 'other'"),
        (lambda c: c.update(mounted_evidence=["missing"]), "unknown mounted evidence 'missing'"),
        (lambda c: c.update(enter_evaluations=0), "enter_evaluations must be an integer"),
        (lambda c: c.update(cadence=0), "cadence must be >= 1"),
        (lambda c: c.update(cadence=True), "cadence must be an integer"),
        (lambda c: c.update(cadence=2.5), "cadence must be an integer"),
        (lambda c: c["evidence"]["death_banner"].update(template="missing.png"), "failed to load template"),
    ],
)
def test_invalid_config(configured: tuple[Path, dict], mutate, message: str) -> None:
    detector_dir, original = configured
    cfg = copy.deepcopy(original)
    mutate(cfg)
    (detector_dir / "screen_mode.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _build(detector_dir)
