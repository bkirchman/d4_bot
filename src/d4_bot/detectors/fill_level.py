from __future__ import annotations

from framework.contrib.detection import FillLevelResult

from .cadence import CadencedDetector


class CadencedFillLevelDetector(CadencedDetector[FillLevelResult]):
    pass
