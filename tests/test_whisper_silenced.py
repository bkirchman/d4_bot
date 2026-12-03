from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import yaml

from d4_bot.detectors import build_detector_registry, build_detectors, load_rois
from d4_bot.detectors.cadence import CadencedDetector
from framework.contrib.detection import TemplateMatchDetector
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
TEMPLATE = CONFIG / "templates" / "whisper" / "whisper_silenced.png"


def _detector() -> CadencedDetector[bool]:
    detectors = build_detectors(
        CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["whisper_silenced"],
    )
    detector = detectors["whisper_silenced"]
    assert isinstance(detector, CadencedDetector)
    assert isinstance(detector.detector, TemplateMatchDetector)
    return detector


def _image(with_popup: tuple[int, int] | None = None) -> np.ndarray:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    if with_popup is not None:
        template = cv2.imread(str(TEMPLATE))
        assert template is not None
        x, y = with_popup
        image[y:y + template.shape[0], x:x + template.shape[1]] = template
    return image


def test_shipped_detector_has_expected_template_roi_threshold_and_cadence() -> None:
    detector = _detector()
    assert detector.detector.roi == (0, 400, 900, 800)
    assert detector.detector.threshold == 0.80
    assert detector.detector.template.shape == (30, 210, 3)
    assert detector._cadence == 3


def test_template_is_exact_copy_of_candidate() -> None:
    candidate = ROOT / "frames" / "_claude_analysis" / "whisper_silenced_candidate.png"
    if not candidate.exists():
        pytest.skip("candidate template not available")
    assert TEMPLATE.read_bytes() == candidate.read_bytes()


def test_template_without_cadence_remains_bare(tmp_path: Path) -> None:
    config = {"type": "template_match", "template": str(TEMPLATE)}
    (tmp_path / "test.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    detector = build_detectors(tmp_path, {}, {})["test"]
    assert isinstance(detector, TemplateMatchDetector)
    assert detector.roi is None
    assert detector.threshold == 0.95
    assert detector(_image((300, 520))) is True


@pytest.mark.parametrize("cadence", [0, -1, True, "3", None, 1.5])
def test_template_invalid_cadence_rejected(tmp_path: Path, cadence: object) -> None:
    config = {"type": "template_match", "template": str(TEMPLATE), "cadence": cadence}
    (tmp_path / "test.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="cadence"):
        build_detectors(tmp_path, {}, {})


def test_cadence_runs_only_on_frames_zero_and_three_and_caches_results() -> None:
    detector = _detector()
    blank = _image()
    popup = _image((300, 520))
    with patch.object(TemplateMatchDetector, "__call__", autospec=True, wraps=None) as match:
        match.side_effect = lambda inner, frame: frame is popup
        states = []
        frame_ids = []
        for i in range(6):
            states.append(detector.update(StampedFrame(i, 0, popup if i < 3 else blank)))
            frame_ids.append(detector.last_inference_frame_id)
        assert states == [True, True, True, False, False, False]
        assert frame_ids == [0, 0, 0, 3, 3, 3]
        assert match.call_count == 2
        assert match.call_args_list[0].args[1] is popup
        assert match.call_args_list[1].args[1] is blank
        assert detector.last_inference_frame_id == 3


def test_cadence_frame_id_before_and_between_reads() -> None:
    detector = _detector()
    image = _image()
    for frame_id, expected_id in [(1, None), (2, None), (3, 3), (4, 3), (5, 3), (6, 6)]:
        result = detector.update(StampedFrame(frame_id, 0, image))
        assert result is (None if expected_id is None else False)
        assert detector.last_inference_frame_id == expected_id


def test_registry_registers_boolean_template_predicate(tmp_path: Path) -> None:
    (tmp_path / "whisper_silenced.yaml").write_text(
        (CONFIG / "detectors" / "whisper_silenced.yaml").read_text(encoding="utf-8"), encoding="utf-8",
    )
    registry = build_detector_registry(tmp_path, load_rois(CONFIG / "rois.yaml"), {})
    predicate = registry.get("whisper_silenced")
    assert predicate(_image((300, 520))) is True
    assert predicate(_image()) is False


@pytest.mark.parametrize("position,expected", [((300, 520), True), (None, False), ((1200, 520), False)])
def test_synthetic_popup_detection_and_roi(position: tuple[int, int] | None, expected: bool) -> None:
    assert _detector().update(StampedFrame(0, 0, _image(position))) is expected


@pytest.mark.parametrize("frame_id,expected", [(7300, True), (7000, False), (100, False)])
def test_real_whisper_frames(frame_id: int, expected: bool) -> None:
    path = ROOT / "frames" / "wl_w2_whisper_complete" / "frames" / f"frame_{frame_id:08}.jpg"
    if not path.exists():
        pytest.skip(f"frame not available: {path}")
    image = cv2.imread(str(path))
    assert image is not None
    assert _detector().update(StampedFrame(0, 0, image)) is expected
