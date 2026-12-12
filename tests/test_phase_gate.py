from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.cadence import CadencedDetector
from d4_bot.detectors.phase_gate import PhaseGate
from framework.interfaces import StampedFrame

ROOT = Path(__file__).resolve().parents[1]


def frames(count: int) -> list[StampedFrame]:
    return [StampedFrame(i, i / 60, np.full((2, 2), i, dtype=np.uint8)) for i in range(count)]


def reference(cadence: int, sequence: list[StampedFrame]) -> list[tuple[object, int | None, int]]:
    """Pre-gate CadencedDetector semantics, written out independently."""
    last = inferred = None
    calls = 0
    out = []
    for frame in sequence:
        if frame.frame_id % cadence == 0:
            calls += 1
            last, inferred = int(frame.frame[0, 0]) * 10, frame.frame_id
        out.append((last, inferred, calls))
    return out


@pytest.mark.parametrize("cadence", [1, 2, 3, 5])
def test_no_gate_is_identical_to_ungated_semantics(cadence: int) -> None:
    calls = []
    detector = CadencedDetector(lambda image: calls.append(1) or int(image[0, 0]) * 10, cadence)
    assert detector.gate is None
    sequence = frames(17)
    got = [(detector.update(f), detector.last_inference_frame_id, len(calls)) for f in sequence]
    assert got == reference(cadence, sequence)
    explicit = CadencedDetector(lambda image: int(image[0, 0]) * 10, cadence, None)
    assert [explicit.update(f) for f in sequence] == [r[0] for r in reference(cadence, sequence)]


def test_inactive_gate_skips_and_returns_last_result_or_none() -> None:
    gate = PhaseGate()
    calls = []
    detector = CadencedDetector(lambda image: calls.append(int(image[0, 0])) or int(image[0, 0]), 2, gate)
    sequence = frames(10)
    gate.active = False
    assert gate.phase == "moving"
    assert detector.update(sequence[0]) is None and calls == []
    gate.active = True
    assert gate.phase == "evaluating"
    assert detector.update(sequence[2]) == 2 and detector.last_inference_frame_id == 2
    gate.active = False
    assert [detector.update(f) for f in sequence[3:7]] == [2, 2, 2, 2]
    assert calls == [2] and detector.last_inference_frame_id == 2
    gate.active = True
    assert detector.update(sequence[7]) == 2
    assert detector.update(sequence[8]) == 8 and calls == [2, 8]


def _build(gate: PhaseGate | None) -> dict:
    config_dir = ROOT / "configs" / "detectors"
    return build_detectors(
        config_dir, load_rois(ROOT / "configs" / "rois.yaml"), {},
        include=("screen_mode", "map_hover", "map_icons", "map_pan", "teleport_dialog"), phase_gate=gate,
    )


def test_build_detectors_wires_gate_only_into_heavy_detectors() -> None:
    ungated = _build(None)
    assert ungated["screen_mode"].gate is None
    assert ungated["map_hover"]._cadenced.gate is None
    assert ungated["map_icons"]._cadenced.gate is None
    assert ungated["teleport_dialog"]._cadenced.gate is None
    gate = PhaseGate()
    gated = _build(gate)
    assert gated["screen_mode"].gate is gate
    assert gated["map_hover"]._cadenced.gate is gate
    assert gated["map_icons"]._cadenced.gate is gate
    assert gated["teleport_dialog"]._cadenced.gate is gate
    pan = gated["map_pan"]
    assert pan.screen.gate is None and pan.hover._cadenced.gate is None
    assert set(PhaseGate.GATED_DETECTORS) == {"screen_mode", "map_hover", "map_icons", "map_legend", "teleport_dialog"}
