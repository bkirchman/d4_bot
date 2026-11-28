from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import measure_ocr_live as probe
from framework.contrib.text import ReadStatus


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
    measurements = probe.PhaseMeasurements(summary, Counter({ReadStatus.READ: 1, ReadStatus.CACHED: 4}), [10], 1, None)
    probe.report_phase("OCR on", measurements, True)
    output = capsys.readouterr().out
    assert "1/1 full 5s windows below 45 fps" in output
    assert "partial" in output
    assert "READ=1, CACHED=4, SUPPRESSED=0, RATE_LIMITED=0" in output
    assert "read latency p50: 10.00 ms; p95: 10.00 ms" in output
    assert "over budget: 1" in output
    assert "last parsed target bar: n/a" in output


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "not-a-number"])
def test_seconds_must_be_positive(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        probe.positive_seconds(value)
