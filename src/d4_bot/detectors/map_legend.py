from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from framework.contrib.text import TextEngine
from framework.interfaces import StampedFrame

from .phase_gate import PhaseGate


@dataclass(frozen=True, slots=True)
class MapLegendResult:
    pin_state: Literal["unpinned", "pinned"] | None
    frame_id: int


class MapLegendDetector:
    def __init__(self, roi: tuple[int, int, int, int], engine: TextEngine,
                 cadence: int, gate: PhaseGate | None = None) -> None:
        if type(cadence) is not int or cadence < 1:
            raise ValueError("map legend cadence must be a positive integer")
        self.roi, self.engine, self.cadence, self.gate = roi, engine, cadence, gate
        self.last_inference_frame_id: int | None = None
        self._result: MapLegendResult | None = None

    def update(self, frame: StampedFrame) -> MapLegendResult | None:
        if frame.frame_id % self.cadence or (self.gate is not None and not self.gate.active):
            return self._result
        x, y, w, h = self.roi
        if y + h > frame.frame.shape[0] or x + w > frame.frame.shape[1]:
            raise ValueError("map legend ROI is outside the frame")
        text, _ = self.engine.read(frame.frame[y:y + h, x:x + w], None)
        text = " ".join(text.casefold().split())
        pin_state = "pinned" if "remove pin" in text else "unpinned" if "pin location" in text else None
        self._result = MapLegendResult(pin_state, frame.frame_id)
        self.last_inference_frame_id = frame.frame_id
        return self._result
