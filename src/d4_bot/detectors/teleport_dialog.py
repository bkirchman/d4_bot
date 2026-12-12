from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from framework.interfaces import StampedFrame

from .cadence import CadencedDetector
from .map_hover import MapHoverDetector
from .phase_gate import PhaseGate
from .reward_dialog import RewardDialogDetector, Roi


@dataclass(frozen=True, slots=True)
class TeleportDialogResult:
    present: bool
    frame_id: int
    header_score: float
    accept_score: float


class TeleportDialogDetector:
    def __init__(self, config: dict[str, Any], rois: dict[str, Roi], root: Path,
                 *, gate: PhaseGate | None = None) -> None:
        self.header = MapHoverDetector._template(config, "header", rois, root)
        self.accept = MapHoverDetector._template(config, "accept", rois, root)
        self._cadenced = CadencedDetector(
            self._measure, RewardDialogDetector._integer(config, "cadence", 1), gate,
        )

    def _measure(self, image: np.ndarray) -> tuple[bool, float, float]:
        assert self.header.roi is not None and self.accept.roi is not None
        header, _ = MapHoverDetector._match(image, self.header, self.header.roi)
        accept, _ = MapHoverDetector._match(image, self.accept, self.accept.roi)
        return header >= self.header.threshold and accept >= self.accept.threshold, header, accept

    @property
    def last_inference_frame_id(self) -> int | None:
        return self._cadenced.last_inference_frame_id

    def update(self, frame: StampedFrame) -> TeleportDialogResult | None:
        result = self._cadenced.update(frame)
        if result is None:
            return None
        assert self.last_inference_frame_id is not None
        present, header, accept = result
        return TeleportDialogResult(present, self.last_inference_frame_id, header, accept)
