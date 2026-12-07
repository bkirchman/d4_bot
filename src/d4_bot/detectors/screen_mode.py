from __future__ import annotations

from framework.contrib.detection import ScreenModeClassifier, ScreenModeResult

from .cadence import CadencedDetector
from .phase_gate import PhaseGate


class CadencedScreenModeDetector(CadencedDetector[ScreenModeResult]):
    def __init__(
        self, detector: ScreenModeClassifier, cadence: int, mounted_evidence: tuple[str, ...],
        gate: PhaseGate | None = None,
    ) -> None:
        super().__init__(detector, cadence, gate)
        self.mounted_evidence = mounted_evidence
