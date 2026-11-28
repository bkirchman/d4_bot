from __future__ import annotations

from framework.contrib.detection import BorderedBarDetector, BorderedBarResult

from .cadence import CadencedDetector


class CadencedBorderedBarDetector(CadencedDetector[BorderedBarResult]):
    def __init__(self, detector: BorderedBarDetector, cadence: int) -> None:
        self.bordered_bar_detector = detector
        super().__init__(detector.detect, cadence)
