from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Generic, TypeVar

from framework.interfaces import StampedFrame

if TYPE_CHECKING:
    from .phase_gate import PhaseGate


ResultT = TypeVar("ResultT")


class CadencedDetector(Generic[ResultT]):
    def __init__(self, detector: Callable[[Any], ResultT], cadence: int, gate: PhaseGate | None = None) -> None:
        if cadence < 1:
            raise ValueError("cadence must be >= 1")
        self.detector = detector
        self._cadence = cadence
        self.gate = gate
        self._last_result: ResultT | None = None
        self.last_inference_frame_id: int | None = None

    def update(self, frame: StampedFrame) -> ResultT | None:
        if frame.frame_id % self._cadence == 0 and (self.gate is None or self.gate.active):
            self._last_result = self.detector(frame.frame)
            self.last_inference_frame_id = frame.frame_id
        return self._last_result
