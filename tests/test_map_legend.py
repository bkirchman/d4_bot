from pathlib import Path

import cv2
import pytest
from framework.contrib.text import EasyOcrEngine
from framework.interfaces import StampedFrame

from d4_bot.detectors.map_legend import MapLegendDetector
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.detectors import build_detectors, load_rois

ROOT = Path(__file__).resolve().parents[1]
ROI = (1100, 1028, 320, 40)


def test_recorded_unpinned_legend():
    path = ROOT / "frames" / "loop_03" / "frames" / "frame_00001795.jpg"
    if not path.exists():
        pytest.skip("local recorded frame not available")
    engine = EasyOcrEngine(gpu=False)
    engine.warmup()
    result = MapLegendDetector(ROI, engine, 1).update(StampedFrame(1795, 0, cv2.imread(str(path))))
    assert result.pin_state == "unpinned"
    assert result.frame_id == 1795


def test_pinned_and_phase_gate():
    class Engine:
        def read(self, image, allowlist):
            return "Remove Pin", 1.0
    gate = PhaseGate()
    detector = MapLegendDetector(ROI, Engine(), 1, gate)
    image = cv2.imread(str(ROOT / "frames" / "loop_03" / "frames" / "frame_00001795.jpg"))
    if image is None:
        import numpy as np
        image = np.zeros((1080, 1920, 3), dtype="uint8")
    gate.active = False
    assert detector.update(StampedFrame(1, 0, image)) is None
    gate.active = True
    assert detector.update(StampedFrame(2, 0, image)).pin_state == "pinned"


def test_detector_factory_wires_legend_and_gate():
    class Engine:
        def read(self, image, allowlist):
            return "Remove Pin", 1.0
    gate = PhaseGate()
    detectors = build_detectors(ROOT / "configs" / "detectors", load_rois(ROOT / "configs" / "rois.yaml"),
                                {}, include=("map_legend",), text_engine=Engine(), phase_gate=gate)
    assert detectors["map_legend"].roi == ROI
    assert detectors["map_legend"].gate is gate
