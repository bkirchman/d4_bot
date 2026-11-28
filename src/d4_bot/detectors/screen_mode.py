from __future__ import annotations

from framework.contrib.detection import ScreenModeClassifier, ScreenModeResult

from .cadence import CadencedDetector


class CadencedScreenModeDetector(CadencedDetector[ScreenModeResult]):
    def __init__(
        self, detector: ScreenModeClassifier, cadence: int, mounted_evidence: tuple[str, ...]
    ) -> None:
        super().__init__(detector, cadence)
        self.mounted_evidence = mounted_evidence
