from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import measure_ocr_live as probe
from framework.contrib.text import ReadStatus
from framework.contrib.detection import BorderedBarDetector
from framework.interfaces import StampedFrame
from d4_bot.detectors.bordered_bar import CadencedBorderedBarDetector
from d4_bot.state import GameState
from d4_bot.text import build_text_gates, build_text_reader, load_text_config


def test_percentile_interpolation_and_validation() -> None:
    assert probe.percentile([20, 0, 10], 50) == 10
    assert probe.percentile([0, 10], 95) == pytest.approx(9.5)
    assert probe.percentile([7], 95) == 7
    with pytest.raises(ValueError):
        probe.percentile([], 50)
    with pytest.raises(ValueError):
        probe.percentile([1], 101)


def test_phase_summary_windows_boundaries_and_partial() -> None:
    summary = probe.summarize_phase([1.0, 4.0, 5.0, 9.0, 11.0], [1, 2, 3, 4, 5], 12.0)
    assert summary.frames == 5
    assert summary.average_fps == pytest.approx(5 / 12)
    assert [(w.start, w.end, w.fps, w.full) for w in summary.windows] == [
        (0.0, 5.0, 0.4, True), (5.0, 10.0, 0.4, True), (10.0, 12.0, 0.5, False),
    ]
    assert summary.interval_p95_ms == pytest.approx(3850)
    assert summary.processing_p95_ms == pytest.approx(4.8)


def test_phase_summary_empty_window_and_no_intervals() -> None:
    summary = probe.summarize_phase([11.0], [2.0], 11.0)
    assert [w.fps for w in summary.windows] == [0, 0, 1]
    assert summary.interval_p95_ms is None
    assert summary.processing_p95_ms == 2
    empty = probe.summarize_phase([], [], 1.0)
    assert empty.average_fps == 0
    assert empty.processing_p95_ms is None


@pytest.mark.parametrize(
    ("completions", "processing", "elapsed"),
    [([1], [], 2), ([2, 1], [1, 1], 2), ([3], [1], 2), ([-1], [1], 2),
     ([1], [-1], 2), ([1], [float("nan")], 2), ([], [], 0)],
)
def test_invalid_phase_summary(completions: list[float], processing: list[float], elapsed: float) -> None:
    with pytest.raises(ValueError):
        probe.summarize_phase(completions, processing, elapsed)


def test_report_phase_counts_and_escalation(capsys: pytest.CaptureFixture[str]) -> None:
    summary = probe.summarize_phase([1, 2, 3, 4, 6], [1, 2, 3, 4, 5], 7)
    measurements = probe.PhaseMeasurements(
        summary, Counter({ReadStatus.READ: 1, ReadStatus.CACHED: 3, ReadStatus.GATED: 1}), [10], 1, None, None,
        [(1, ReadStatus.READ), (2, ReadStatus.CACHED), (3, ReadStatus.CACHED),
         (4, ReadStatus.GATED), (6, ReadStatus.CACHED)],
    )
    probe.report_phase("OCR on", measurements, True)
    output = capsys.readouterr().out
    assert "1/1 full 5s windows below 45 fps" in output
    assert "partial" in output
    assert "READ=1, CACHED=3, SUPPRESSED=0, RATE_LIMITED=0, GATED=1" in output
    assert "OCR window: GATED=1, READ=1" in output
    assert "OCR window: GATED=0, READ=0" in output
    assert "read latency p50: 10.00 ms; p95: 10.00 ms" in output
    assert "over budget: 1" in output
    assert "last parsed target bar: n/a" in output
    assert "last non-gated parsed target bar: n/a" in output


def test_measure_phase_gates_same_frame_and_retains_last_non_gated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = load_text_config(REPO_ROOT / "configs", "s09")
    now = [0.0]
    monkeypatch.setattr(probe.time, "perf_counter", lambda: now[0])

    class Capture:
        def get_frame(self) -> StampedFrame:
            now[0] += 1
            return StampedFrame(int(now[0]), now[0], np.zeros((110, 1260, 3), dtype=np.uint8))

    class Updater:
        def update(self, frame: StampedFrame) -> GameState:
            present = frame.frame_id in (1, 2, 6, 7)
            return GameState(frame.frame_id, frame.timestamp, False, frame.frame_id,
                             target_bar_present=present, target_bar_frame_id=frame.frame_id)

    class Engine:
        calls = 0

        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            self.calls += 1
            return f"Target {self.calls}", 0.9

    engine = Engine()
    latest_state: list[GameState | None] = [None]
    reader = build_text_reader(
        config, engine, gates=build_text_gates(config, lambda: latest_state[0]), clock=lambda: now[0],
    )
    measurements = probe.measure_phase(
        Capture(), Updater(), 10, "target_bar", reader, probe.VocabularyMatcher((), 0.8), latest_state,
    )
    assert measurements.counts[ReadStatus.READ] == 2
    assert measurements.counts[ReadStatus.GATED] == 4
    assert measurements.last_target is not None
    assert measurements.last_target.status == ReadStatus.GATED
    assert measurements.last_non_gated_target is not None
    assert measurements.last_non_gated_target.raw == "Target 2"
    assert measurements.last_non_gated_target.name == "Target 2"
    assert measurements.last_non_gated_target.affixes == ()
    probe.report_phase("OCR on", measurements, True)
    output = capsys.readouterr().out
    assert "OCR window: GATED=1, READ=1" in output
    assert "OCR window: GATED=3, READ=1" in output
    assert "last parsed target bar:" in output
    assert "last non-gated parsed target bar:" in output
    assert "Target 2" in output


@pytest.mark.parametrize("no_gate", [False, True])
def test_main_passes_selected_gating(
    monkeypatch: pytest.MonkeyPatch, no_gate: bool
) -> None:
    config = load_text_config(REPO_ROOT / "configs", "s09")
    monkeypatch.setattr(sys, "argv", ["measure_ocr_live.py"] + (["--no-gate"] if no_gate else []))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setattr(probe, "load_hardware_config", lambda path: {"active_season": "s09"})
    monkeypatch.setattr(probe, "load_text_config", lambda path, season: config)
    monkeypatch.setattr(probe, "load_vocabulary", lambda path: ())
    monkeypatch.setattr(probe, "EasyOcrEngine", lambda gpu: SimpleNamespace(warmup=lambda: None))
    monkeypatch.setattr(probe, "load_rois", lambda path: {})
    monkeypatch.setattr(probe, "load_season_overrides", lambda path, season: {})
    detectors = {
        "nav_arrow": SimpleNamespace(last_inference_frame_id=0),
        "target_bar_presence": CadencedBorderedBarDetector(BorderedBarDetector((0, 0, 2, 3), 1, 1, 1, 2), 1),
    }
    monkeypatch.setattr(probe, "build_detectors", lambda *args: detectors)
    monkeypatch.setattr(probe, "load_health_config", lambda *args: object())
    state = GameState(0, 0.0, False, 0)
    monkeypatch.setattr(probe, "GameStateUpdater", lambda *args: SimpleNamespace(update=lambda frame: state))
    passed_gates = []
    monkeypatch.setattr(probe, "build_text_reader", lambda config, engine, **kwargs: passed_gates.append(kwargs["gates"]))
    capture = SimpleNamespace(flush=lambda: None, close=lambda: None)
    monkeypatch.setattr(probe, "build_capture", lambda path: (capture, object()))
    monkeypatch.setattr(probe, "measure_phase", lambda *args: None)
    monkeypatch.setattr(probe, "report_phase", lambda *args: None)

    assert probe.main() == 0
    if no_gate:
        assert passed_gates == [None]
    else:
        assert set(passed_gates[0]) == {"target_bar"}
        del detectors["target_bar_presence"]
        with pytest.raises(ValueError, match="target_bar_presence detector is required"):
            probe.main()


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "not-a-number"])
def test_seconds_must_be_positive(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        probe.positive_seconds(value)
