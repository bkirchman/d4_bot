from pathlib import Path

import cv2
import numpy as np
import pytest

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.phase_gate import PhaseGate
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]


def detector(gate=None):
    return build_detectors(ROOT / "configs" / "detectors", load_rois(ROOT / "configs" / "rois.yaml"),
                           {}, include=("teleport_dialog",), phase_gate=gate)["teleport_dialog"]


def test_synthetic_templates_and_gate():
    gate = PhaseGate()
    d = detector(gate)
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    header = cv2.imread(str(ROOT / "configs" / "templates" / "teleport_header.png"))
    accept = cv2.imread(str(ROOT / "configs" / "templates" / "teleport_accept.png"))
    image[396:441, 625:1295] = header
    image[637:670, 839:871] = accept
    result = d.update(StampedFrame(0, 0, image))
    assert result.present and result.frame_id == 0
    image[637:670, 839:871] = 0
    gate.active = False
    assert d.update(StampedFrame(1, 1, image)).frame_id == 0
    gate.active = True
    assert not d.update(StampedFrame(2, 2, image)).present


@pytest.mark.slow
def test_replay_threshold_margins_over_10_seconds():
    w1 = ROOT / "frames" / "wl_w1_map_pan_whisper" / "frames"
    l1 = ROOT / "frames" / "wl5_l1_05" / "frames"
    if not w1.is_dir() or not l1.is_dir():
        pytest.skip("replay frames unavailable")
    d = detector()
    positives, negatives = [], []
    for directory in (w1, l1):
        for path in sorted(directory.glob("frame_*.jpg")):
            number = int(path.stem.split("_")[-1])
            positive = directory == w1 and 7460 <= number <= 7560
            if not positive and (number % 10 or (directory == w1 and 7400 <= number <= 7600)):
                continue
            image = cv2.imread(str(path))
            assert image is not None, path
            result = d.update(StampedFrame(number, 0, image))
            (positives if positive else negatives).append(result)
    assert len(positives) == 101 and negatives
    assert all(r.present for r in positives)
    assert all(not r.present for r in negatives)
    assert min(r.header_score for r in positives) > max(r.header_score for r in negatives)
    assert min(r.accept_score for r in positives) > max(r.accept_score for r in negatives)
