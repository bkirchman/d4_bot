from __future__ import annotations

import argparse
import json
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
    assert output == (
        "\nOCR on: 5 frames in 7.00 s; average 0.71 fps\n"
        "  0.00-5.00 s (5s): 0.80 fps\n"
        "    OCR window: GATED=1, READ=1\n"
        "  5.00-7.00 s (partial): 0.50 fps\n"
        "    OCR window: GATED=0, READ=0\n"
        "  frame interval p95: 1850.00 ms\n"
        "  processing p95 (excluding capture): 4.80 ms\n"
        "  45 fps escalation trigger: 1/1 full 5s windows below 45 fps"
        " (sustained drop requires escalation review; partial windows excluded)\n"
        "  OCR counts: READ=1, CACHED=3, SUPPRESSED=0, RATE_LIMITED=0, GATED=1\n"
        "  read latency p50: 10.00 ms; p95: 10.00 ms\n"
        "  over budget: 1\n"
        "  last parsed target bar: n/a\n"
        "  last non-gated parsed target bar: n/a\n"
    )


def _measure_results(
    monkeypatch: pytest.MonkeyPatch, statuses_and_texts: list[tuple[ReadStatus, str | None]], region: str,
) -> probe.PhaseMeasurements:
    now = [0.0]
    monkeypatch.setattr(probe.time, "perf_counter", lambda: now[0])

    class Capture:
        def __init__(self) -> None:
            self.frame_id = 0

        def get_frame(self) -> SimpleNamespace:
            self.frame_id += 1
            now[0] += 1
            return SimpleNamespace(frame_id=self.frame_id)

    class Reader:
        def __init__(self) -> None:
            self.index = 0

        def read(self, frame: SimpleNamespace, selected_region: str) -> SimpleNamespace:
            status, text = statuses_and_texts[self.index]
            self.index += 1
            return SimpleNamespace(
                status=status,
                text=text,
                frame_id=frame.frame_id,
                source_frame_id=frame.frame_id - 1 if status == ReadStatus.READ else None,
                confidence=0.9 if status == ReadStatus.READ else None,
                latency_ms=12.5 if status == ReadStatus.READ else None,
                over_budget=False,
            )

    return probe.measure_phase(
        Capture(), SimpleNamespace(update=lambda frame: None), len(statuses_and_texts), region, Reader(),
        probe.VocabularyMatcher((), 0.8), [None],
    )


def test_measure_phase_records_only_reads_and_gate_flips(monkeypatch: pytest.MonkeyPatch) -> None:
    statuses_and_texts = [
        (ReadStatus.GATED, None),
        (ReadStatus.READ, "123"),
        (ReadStatus.READ, ""),
        (ReadStatus.RATE_LIMITED, "cached"),
        (ReadStatus.CACHED, "cached"),
        (ReadStatus.SUPPRESSED, "cached"),
        (ReadStatus.GATED, None),
        (ReadStatus.GATED, None),
        (ReadStatus.READ, "Target"),
    ]
    measurements = _measure_results(monkeypatch, statuses_and_texts, "other")
    assert [record.frame_id for record in measurements.read_records] == [2, 3, 9]
    assert measurements.read_records[0].source_frame_id == 1
    assert measurements.read_records[0].text == "123"
    assert measurements.read_records[0].confidence == 0.9
    assert measurements.read_records[0].latency_ms == 12.5
    assert [record.time_s for record in measurements.read_records] == [2, 3, 9]
    assert [transition.frame_id for transition in measurements.gate_transitions] == [2, 7, 9]
    assert [transition.event for transition in measurements.gate_transitions] == [
        "gate_opened", "gate_closed", "gate_opened",
    ]


def test_read_summary_counts_empty_tags_and_caps_order(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    values = ["123", "", "letters", "123", "junk", "letters"]
    measurements = _measure_results(
        monkeypatch, [(ReadStatus.READ, value) for value in values], "target_bar",
    )
    probe.report_read_summary(measurements, show_top=2)
    capped_output = capsys.readouterr().out
    assert "READ summary: 6 reads; 1 empty" in capped_output
    assert "2x '123' [no letters]" in capped_output
    assert "2x 'letters'" in capped_output
    assert "... 2 more omitted" in capped_output
    probe.report_read_summary(measurements, show_top=10)
    complete_output = capsys.readouterr().out
    assert "1x <empty>" in complete_output
    assert "1x 'junk'" in complete_output
    assert "Gate transitions:\n    (none)" in complete_output


def test_read_summary_truncates_values_and_caps_gate_transitions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    summary = probe.summarize_phase([1], [1], 1)
    transitions = [
        probe.GateTransition(frame_id, float(frame_id), "gate_closed")
        for frame_id in range(probe.GATE_TRANSITION_DISPLAY_LIMIT + 1)
    ]
    measurements = probe.PhaseMeasurements(
        summary, Counter(), [], 0, None, None, [], gate_transitions=transitions,
    )
    long_text = "x" * (probe.DISPLAY_STRING_LIMIT + 1)
    assert len(probe._display_text(long_text)) == probe.DISPLAY_STRING_LIMIT
    probe.report_read_summary(measurements)
    output = capsys.readouterr().out
    assert output.count("gate_closed") == probe.GATE_TRANSITION_DISPLAY_LIMIT
    assert f"... 1 more omitted" in output


def test_target_bar_records_parsed_values_only_for_target_region(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    values = [(ReadStatus.READ, "Boss\nUnmatched affix"), (ReadStatus.READ, "")]
    target = _measure_results(monkeypatch, values, "target_bar")
    record = target.read_records[0]
    assert record.target_bar
    assert record.name == "Boss"
    assert record.affixes == ()
    assert record.unmatched_lines == ("Unmatched affix",)
    probe.report_read_summary(target)
    target_summary = capsys.readouterr().out
    assert "Parsed names (1 distinct)" in target_summary
    assert "Unmatched lines (1 distinct)" in target_summary
    assert "1x 'Unmatched affix'" in target_summary

    other = _measure_results(monkeypatch, values, "health")
    record = other.read_records[0]
    assert not record.target_bar
    assert record.name is None
    assert record.affixes == ()
    assert record.unmatched_lines == ()
    probe.report_read_summary(other)
    assert "Parsed names" not in capsys.readouterr().out


def test_write_read_log_jsonl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    measurements = _measure_results(
        monkeypatch,
        [(ReadStatus.GATED, None), (ReadStatus.READ, "Boss\nUnknown")],
        "target_bar",
    )
    path = tmp_path / "reads.jsonl"
    probe.write_read_log(path, measurements)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records == [
        {
            "kind": "read",
            "frame_id": 2,
            "source_frame_id": 1,
            "text": "Boss\nUnknown",
            "confidence": 0.9,
            "latency_ms": 12.5,
            "time_s": 2,
            "phase": "ocr_on",
            "name": "Boss",
            "affixes": [],
            "unmatched_lines": ["Unknown"],
        },
        {
            "kind": "gate",
            "frame_id": 2,
            "time_s": 2,
            "event": "gate_opened",
        },
    ]


def test_main_refuses_existing_read_log_before_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    path = tmp_path / "existing.jsonl"
    path.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["measure_ocr_live.py", "--log-reads", str(path)])
    monkeypatch.setattr(probe, "load_hardware_config", lambda *args: pytest.fail("measurement setup started"))
    with pytest.raises(FileExistsError, match="refusing to overwrite existing read log"):
        probe.main()
    assert path.read_text(encoding="utf-8") == "keep"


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
    monkeypatch.setattr(probe, "report_read_summary", lambda *args: None)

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
