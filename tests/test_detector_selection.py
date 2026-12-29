from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import d4_bot.detectors as builders
from d4_bot.combat.config import load_combat_config


CONFIG_DIR = REPO_ROOT / "configs"


def _stub_navigation(monkeypatch: pytest.MonkeyPatch, *, forbid: bool = False) -> list[str]:
    built: list[str] = []

    def factory(name: str):
        def build(*args, **kwargs):
            if forbid:
                pytest.fail(f"combat touched navigation builder: {name}")
            built.append(name)
            return object()
        return build

    monkeypatch.setattr(builders, "YoloDetector", factory("yolo"))
    monkeypatch.setattr(builders, "RoiMotionDetector", factory("roi_motion"))
    monkeypatch.setattr(builders, "MinimapPinDetector", factory("minimap_pin"))
    monkeypatch.setattr(builders, "_load_class_map", factory("class_map"))
    if forbid:
        monkeypatch.setattr(builders, "_load_navigation_config", factory("navigation_config"))
    return built


def test_default_detector_builder_still_builds_all(monkeypatch: pytest.MonkeyPatch) -> None:
    built = _stub_navigation(monkeypatch)
    rois = builders.load_rois(CONFIG_DIR / "rois.yaml")
    overrides = builders.load_season_overrides(CONFIG_DIR, "s09")
    detectors = builders.build_detectors(CONFIG_DIR / "detectors", rois, overrides)
    expected = [
        path.stem for path in sorted((CONFIG_DIR / "detectors").glob("*.yaml"))
        if path.stem not in ("map_hover", "map_icons", "map_pan", "map_legend", "teleport_dialog", "interact_prompt", "minimap_crow", "helltide_panel")
    ]
    assert list(detectors) == expected + ["minimap_pin"]
    assert "map_hover" not in detectors
    assert "map_icons" not in detectors
    assert "map_pan" not in detectors
    assert "teleport_dialog" not in detectors
    assert {"yolo", "roi_motion", "minimap_pin", "class_map"} <= set(built)


def test_include_builds_only_combat_names_in_sorted_file_order(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_navigation(monkeypatch, forbid=True)
    config = load_combat_config(CONFIG_DIR, "s09")
    rois = builders.load_rois(CONFIG_DIR / "rois.yaml")
    detectors = builders.build_detectors(
        CONFIG_DIR / "detectors", rois, builders.load_season_overrides(CONFIG_DIR, "s09"),
        include=config.detectors,
    )
    assert list(detectors) == sorted(config.detectors)
    assert set(detectors) == set(config.detectors)


def test_unknown_include_is_rejected_before_any_detector_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_navigation(monkeypatch, forbid=True)
    with pytest.raises(ValueError, match="missing_detector"):
        builders.build_detectors(CONFIG_DIR / "detectors", {}, {}, include=["nav_arrow", "missing_detector"])


def test_empty_include_builds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_navigation(monkeypatch, forbid=True)
    assert builders.build_detectors(CONFIG_DIR / "detectors", {}, {}, include=[]) == {}
