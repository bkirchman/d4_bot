from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.detection import BorderedBarDetector, BorderedBarResult
from framework.interfaces import StampedFrame
from d4_bot.detectors import build_detector_registry, build_detectors, load_bordered_bar_detector, load_rois
from d4_bot.detectors.bordered_bar import CadencedBorderedBarDetector
from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater


@pytest.fixture
def configured_detector_dir(tmp_path: Path) -> Path:
    detector_dir = tmp_path / "detectors"
    detector_dir.mkdir()
    shutil.copyfile(
        REPO_ROOT / "configs" / "detectors" / "target_bar_presence.yaml",
        detector_dir / "target_bar_presence.yaml",
    )
    return detector_dir


def _config() -> dict:
    path = REPO_ROOT / "configs" / "detectors" / "target_bar_presence.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _rois() -> dict[str, tuple[int, int, int, int]]:
    return load_rois(REPO_ROOT / "configs" / "rois.yaml")


def _image(present: bool) -> np.ndarray:
    x, y, w, h = _rois()["target_bar_presence"]
    cfg = _config()
    image = np.zeros((y + h, x + w, 3), dtype=np.uint8)
    if present:
        top = 2
        bottom = top + cfg["min_row_gap"]
        image[y + top + 1 : y + bottom + 1, x : x + cfg["min_run"]] = 255
    return image


def _frame(frame_id: int, present: bool) -> StampedFrame:
    return StampedFrame(frame_id=frame_id, timestamp=float(frame_id), frame=_image(present))


def test_load_and_build_configured_target_bar(configured_detector_dir: Path) -> None:
    path = configured_detector_dir / "target_bar_presence.yaml"
    detector = build_detectors(configured_detector_dir, _rois(), {})["target_bar_presence"]
    loaded = load_bordered_bar_detector(path, _rois())
    assert isinstance(detector, CadencedBorderedBarDetector)
    assert isinstance(detector.bordered_bar_detector, BorderedBarDetector)
    assert detector.bordered_bar_detector == loaded.bordered_bar_detector
    cfg = _config()
    assert detector.bordered_bar_detector.roi == _rois()[cfg["roi"]]
    for key in ("edge_threshold", "min_run", "min_row_gap", "max_row_gap"):
        assert getattr(detector.bordered_bar_detector, key) == cfg[key]


@pytest.mark.parametrize("key", ["type", "roi", "cadence", "edge_threshold", "min_run", "min_row_gap", "max_row_gap"])
def test_config_missing_key(configured_detector_dir: Path, key: str) -> None:
    cfg = _config()
    del cfg[key]
    (configured_detector_dir / "target_bar_presence.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        build_detectors(configured_detector_dir, _rois(), {})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("type", "unknown"),
        ("roi", 123),
        ("cadence", True),
        ("cadence", "2"),
        ("edge_threshold", True),
        ("min_run", "250"),
        ("min_row_gap", 1.5),
        ("max_row_gap", None),
    ],
)
def test_config_wrong_type(configured_detector_dir: Path, key: str, value: object) -> None:
    cfg = _config()
    cfg[key] = value
    (configured_detector_dir / "target_bar_presence.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        build_detectors(configured_detector_dir, _rois(), {})


def test_config_unknown_roi(configured_detector_dir: Path) -> None:
    cfg = _config()
    cfg["roi"] = "missing"
    (configured_detector_dir / "target_bar_presence.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown roi"):
        build_detectors(configured_detector_dir, _rois(), {})


def test_registry_predicate_returns_presence(configured_detector_dir: Path) -> None:
    registry = build_detector_registry(configured_detector_dir, _rois(), {})
    assert registry.get("target_bar_presence")(_image(True)) is True
    assert registry.get("target_bar_presence")(_image(False)) is False


def test_target_bar_cadence_and_state_origin(configured_detector_dir: Path) -> None:
    detector = build_detectors(configured_detector_dir, _rois(), {})["target_bar_presence"]
    updater = GameStateUpdater({"target_bar_presence": detector}, load_health_config(REPO_ROOT / "configs", "s09"))
    before_first = updater.update(_frame(1, True))
    assert before_first.target_bar_present is None
    assert before_first.target_bar_frame_id is None
    measured = updater.update(_frame(2, True))
    assert measured.target_bar_present is True
    assert measured.target_bar_frame_id == 2
    cached = updater.update(_frame(3, False))
    assert cached.target_bar_present is True
    assert cached.target_bar_frame_id == 2
    absent = updater.update(_frame(4, False))
    assert absent.target_bar_present is False
    assert absent.target_bar_frame_id == 4


def test_target_bar_state_missing_and_uncadenced() -> None:
    config = load_health_config(REPO_ROOT / "configs", "s09")
    missing = GameStateUpdater({}, config).update(_frame(1, False))
    assert missing.target_bar_present is None
    assert missing.target_bar_frame_id is None
    result = BorderedBarResult(True, 0, 10, 12)
    measured = GameStateUpdater({"target_bar_presence": lambda frame: result}, config).update(_frame(9, True))
    assert measured.target_bar_present is True
    assert measured.target_bar_frame_id == 9
