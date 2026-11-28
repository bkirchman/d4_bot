"""Measure synchronous live capture and OCR without sending any inputs.

OCR results are at least three capture frames old when read; actions would add
another three frames, and cached results can be older still.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.text import EasyOcrEngine, ReadStatus, TextReader
from framework.interfaces import CaptureSource

from d4_bot.capture import build_capture, load_hardware_config
from d4_bot.detectors import build_detectors, load_rois, load_season_overrides
from d4_bot.detectors.bordered_bar import CadencedBorderedBarDetector
from d4_bot.health import load_health_config
from d4_bot.state import GameState, GameStateUpdater
from d4_bot.text import (
    TargetBarReading,
    VocabularyMatcher,
    build_text_gates,
    build_text_reader,
    load_text_config,
    load_vocabulary,
    make_health_suppressor,
    parse_target_bar,
)


WINDOW_SECONDS = 5.0
ESCALATION_FPS = 45.0
DEFAULT_SHOW_TOP = 15
DISPLAY_STRING_LIMIT = 80
GATE_TRANSITION_DISPLAY_LIMIT = 20
MIN_SHOW_TOP = 1


def percentile(values: list[float], percent: float) -> float:
    if not values or not 0 <= percent <= 100:
        raise ValueError("percentile requires nonempty values and a percentage from 0 to 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


@dataclass(frozen=True)
class FpsWindow:
    start: float
    end: float
    fps: float
    full: bool


@dataclass(frozen=True)
class PhaseSummary:
    elapsed: float
    frames: int
    average_fps: float
    windows: tuple[FpsWindow, ...]
    interval_p95_ms: float | None
    processing_p95_ms: float | None


@dataclass(frozen=True)
class ReadRecord:
    frame_id: int
    source_frame_id: int | None
    text: str
    confidence: float | None
    latency_ms: float | None
    time_s: float
    target_bar: bool = False
    name: str | None = None
    affixes: tuple[str, ...] = ()
    unmatched_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateTransition:
    frame_id: int
    time_s: float
    event: str


def summarize_phase(completions: list[float], processing_ms: list[float], elapsed: float) -> PhaseSummary:
    """Summarize completion times relative to phase start, including empty windows."""
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("phase elapsed must be finite and positive")
    if len(completions) != len(processing_ms):
        raise ValueError("one processing duration is required per frame")
    if any(not math.isfinite(t) or t < 0 or t > elapsed for t in completions):
        raise ValueError("completion times must be finite and within the phase")
    if any(a > b for a, b in zip(completions, completions[1:])):
        raise ValueError("completion times must be ordered")
    if any(not math.isfinite(t) or t < 0 for t in processing_ms):
        raise ValueError("processing durations must be finite and non-negative")
    windows = []
    start = 0.0
    index = 0
    while start < elapsed:
        end = min(start + WINDOW_SECONDS, elapsed)
        first = index
        while index < len(completions) and (completions[index] < end or end == elapsed):
            index += 1
        windows.append(FpsWindow(start, end, (index - first) / (end - start), end - start >= WINDOW_SECONDS))
        start = end
    intervals = [(b - a) * 1000 for a, b in zip(completions, completions[1:])]
    return PhaseSummary(
        elapsed, len(completions), len(completions) / elapsed, tuple(windows),
        percentile(intervals, 95) if intervals else None,
        percentile(processing_ms, 95) if processing_ms else None,
    )


@dataclass
class PhaseMeasurements:
    summary: PhaseSummary
    counts: Counter[ReadStatus]
    latencies_ms: list[float]
    over_budget: int
    last_target: TargetBarReading | None
    last_non_gated_target: TargetBarReading | None
    status_completions: list[tuple[float, ReadStatus]]
    read_records: list[ReadRecord] = field(default_factory=list)
    gate_transitions: list[GateTransition] = field(default_factory=list)
    region: str = ""


def measure_phase(
    capture: CaptureSource,
    updater: GameStateUpdater,
    seconds: float,
    region: str,
    reader: TextReader | None,
    affixes: VocabularyMatcher,
    latest_state: list[GameState | None],
) -> PhaseMeasurements:
    completions: list[float] = []
    processing_ms: list[float] = []
    counts: Counter[ReadStatus] = Counter()
    latencies: list[float] = []
    over_budget = 0
    last_target = None
    last_non_gated_target = None
    status_completions: list[tuple[float, ReadStatus]] = []
    read_records: list[ReadRecord] = []
    gate_transitions: list[GateTransition] = []
    previous_gated: bool | None = None
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        frame = capture.get_frame()
        processing_start = time.perf_counter()
        latest_state[0] = updater.update(frame)
        if reader is not None:
            result = reader.read(frame, region)
            counts[result.status] += 1
            if result.latency_ms is not None:
                latencies.append(result.latency_ms)
            over_budget += int(result.over_budget)
            if region == "target_bar":
                last_target = parse_target_bar(result, affixes)
                if result.status != ReadStatus.GATED:
                    last_non_gated_target = last_target
        end = time.perf_counter()
        time_s = end - start
        completions.append(end - start)
        if reader is not None:
            status_completions.append((end - start, result.status))
            gated = result.status == ReadStatus.GATED
            if previous_gated is not None and gated != previous_gated:
                gate_transitions.append(GateTransition(
                    result.frame_id, time_s, "gate_closed" if gated else "gate_opened",
                ))
            previous_gated = gated
            if result.status == ReadStatus.READ:
                text = result.text or ""
                reading = last_target if region == "target_bar" else None
                read_records.append(ReadRecord(
                    result.frame_id, result.source_frame_id, text, result.confidence, result.latency_ms, time_s,
                    target_bar=reading is not None,
                    name=reading.name if reading is not None else None,
                    affixes=reading.affixes if reading is not None else (),
                    unmatched_lines=reading.unmatched if reading is not None else (),
                ))
        processing_ms.append((end - processing_start) * 1000)
    elapsed = time.perf_counter() - start
    return PhaseMeasurements(
        summarize_phase(completions, processing_ms, elapsed), counts, latencies, over_budget,
        last_target, last_non_gated_target, status_completions, read_records, gate_transitions, region,
    )


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} ms"


def report_phase(name: str, measurements: PhaseMeasurements, ocr_on: bool) -> None:
    summary = measurements.summary
    print(f"\n{name}: {summary.frames} frames in {summary.elapsed:.2f} s; average {summary.average_fps:.2f} fps")
    status_index = 0
    for window in summary.windows:
        label = "5s" if window.full else "partial"
        print(f"  {window.start:.2f}-{window.end:.2f} s ({label}): {window.fps:.2f} fps")
        if ocr_on:
            window_counts: Counter[ReadStatus] = Counter()
            while status_index < len(measurements.status_completions):
                completed, status = measurements.status_completions[status_index]
                if completed >= window.end and window.end != summary.elapsed:
                    break
                window_counts[status] += 1
                status_index += 1
            print(f"    OCR window: GATED={window_counts[ReadStatus.GATED]}, READ={window_counts[ReadStatus.READ]}")
    print(f"  frame interval p95: {_format_ms(summary.interval_p95_ms)}")
    print(f"  processing p95 (excluding capture): {_format_ms(summary.processing_p95_ms)}")
    full_windows = [window for window in summary.windows if window.full]
    below = sum(window.fps < ESCALATION_FPS for window in full_windows)
    print(f"  45 fps escalation trigger: {below}/{len(full_windows)} full 5s windows below 45 fps"
          " (sustained drop requires escalation review; partial windows excluded)")
    if ocr_on:
        print("  OCR counts: " + ", ".join(f"{status.value}={measurements.counts[status]}" for status in ReadStatus))
        latencies = measurements.latencies_ms
        print(f"  read latency p50: {_format_ms(percentile(latencies, 50) if latencies else None)}; "
              f"p95: {_format_ms(percentile(latencies, 95) if latencies else None)}")
        print(f"  over budget: {measurements.over_budget}")
        print(f"  last parsed target bar: {measurements.last_target if measurements.last_target is not None else 'n/a'}")
        print(f"  last non-gated parsed target bar: "
              f"{measurements.last_non_gated_target if measurements.last_non_gated_target is not None else 'n/a'}")


def _display_text(text: str) -> str:
    if len(text) > DISPLAY_STRING_LIMIT:
        return text[:DISPLAY_STRING_LIMIT - len("...")] + "..."
    return text


def _report_counter(label: str, counts: Counter[str], show_top: int) -> None:
    print(f"  {label} ({len(counts)} distinct):")
    for text, count in counts.most_common(show_top):
        display = _display_text(text)
        if label == "Raw text":
            if not text:
                display = "<empty>"
                tag = ""
            else:
                display = repr(display)
                tag = " [no letters]" if not any(character.isalpha() for character in text) else ""
        else:
            display = repr(display)
            tag = ""
        print(f"    {count}x {display}{tag}")
    omitted = len(counts) - min(len(counts), show_top)
    if omitted:
        print(f"    ... {omitted} more omitted")


def report_read_summary(measurements: PhaseMeasurements, show_top: int = DEFAULT_SHOW_TOP) -> None:
    reads = measurements.read_records
    empty_count = sum(record.text == "" for record in reads)
    print(f"\nREAD summary: {len(reads)} reads; {empty_count} empty")
    raw_counts = Counter(record.text for record in reads)
    _report_counter("Raw text", raw_counts, show_top)
    if measurements.region == "target_bar":
        name_counts = Counter(record.name for record in reads if record.name is not None)
        unmatched_counts = Counter(line for record in reads for line in record.unmatched_lines)
        _report_counter("Parsed names", name_counts, show_top)
        _report_counter("Unmatched lines", unmatched_counts, show_top)
    print("  Gate transitions:")
    for transition in measurements.gate_transitions[:GATE_TRANSITION_DISPLAY_LIMIT]:
        print(f"    t={transition.time_s:.2f} s frame {transition.frame_id} {transition.event}")
    omitted = max(0, len(measurements.gate_transitions) - GATE_TRANSITION_DISPLAY_LIMIT)
    if omitted:
        print(f"    ... {omitted} more omitted")
    elif not measurements.gate_transitions:
        print("    (none)")


def write_read_log(path: Path, measurements: PhaseMeasurements) -> None:
    records: list[tuple[float, dict[str, object]]] = []
    for read in measurements.read_records:
        record: dict[str, object] = {
            "kind": "read",
            "frame_id": read.frame_id,
            "source_frame_id": read.source_frame_id,
            "text": read.text,
            "confidence": read.confidence,
            "latency_ms": read.latency_ms,
            "time_s": read.time_s,
            "phase": "ocr_on",
        }
        if read.target_bar:
            record.update({
                "name": read.name,
                "affixes": list(read.affixes),
                "unmatched_lines": list(read.unmatched_lines),
            })
        records.append((read.time_s, record))
    for transition in measurements.gate_transitions:
        records.append((transition.time_s, {
            "kind": "gate",
            "frame_id": transition.frame_id,
            "time_s": transition.time_s,
            "event": transition.event,
        }))
    with path.open("x", encoding="utf-8") as log_file:
        for _, record in sorted(records, key=lambda item: item[0]):
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seconds must be a finite positive number") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("seconds must be a finite positive number")
    return seconds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=positive_seconds, default=30.0, help="Duration of each phase")
    parser.add_argument("--region", default="target_bar")
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--season", default=None, help="Defaults to hardware.yaml active_season")
    parser.add_argument("--no-gate", action="store_true", help="Disable presence gates for an ungated comparison")
    parser.add_argument("--show-top", type=int, default=DEFAULT_SHOW_TOP,
                        help="Number of distinct values to show in the READ summary")
    parser.add_argument("--log-reads", type=Path, default=None, help="Write OCR-on reads and gate transitions as JSONL")
    args = parser.parse_args()
    if args.show_top < MIN_SHOW_TOP:
        parser.error("--show-top must be a positive integer")
    if args.log_reads is not None and args.log_reads.exists():
        raise FileExistsError(f"refusing to overwrite existing read log: {args.log_reads}")

    hardware = load_hardware_config(args.config_dir)
    season = args.season or str(hardware["active_season"])
    text_config = load_text_config(args.config_dir, season)
    if args.region not in text_config.regions:
        parser.error(f"unknown text region: {args.region}")
    affixes = VocabularyMatcher(load_vocabulary(args.config_dir / "vocab" / "affixes.yaml"),
                                 text_config.vocabulary_match_threshold)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("GPU OCR requires PyTorch with CUDA support") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("GPU OCR requires CUDA; EasyOCR must not silently fall back to CPU")
    engine = EasyOcrEngine(gpu=True)
    try:
        engine.warmup()
    except (FileNotFoundError, RuntimeError) as exc:
        raise RuntimeError(
            f"EasyOCR warmup failed: {exc}. Model downloads are disabled; install the required models locally first."
        ) from exc

    rois = load_rois(args.config_dir / "rois.yaml")
    detectors = build_detectors(args.config_dir / "detectors", rois, load_season_overrides(args.config_dir, season))
    if "nav_arrow" not in detectors:
        raise ValueError("nav_arrow detector is required for the live OCR measurement")
    if not args.no_gate and args.region == "target_bar" and args.region in text_config.gates:
        if not isinstance(detectors.get("target_bar_presence"), CadencedBorderedBarDetector):
            raise ValueError("target_bar_presence detector is required for the target bar presence gate")
    updater = GameStateUpdater(detectors, load_health_config(args.config_dir, season))
    latest_state: list[GameState | None] = [None]
    state_provider = lambda: latest_state[0]
    gates = None if args.no_gate else build_text_gates(text_config, state_provider)
    reader = build_text_reader(text_config, engine, suppress=make_health_suppressor(state_provider), gates=gates)
    print("Live capture measurement (not replay); no inputs will be sent.")
    print("OCR is at least 3 capture frames old when read; actions add 3 more frames, and cached results may be older.")
    print(f"Season={season}; region={args.region}; each phase={args.seconds:.2f} s; warmup completed before timing.")
    capture, first_frame = build_capture(args.config_dir)
    try:
        latest_state[0] = updater.update(first_frame)
        if getattr(detectors["nav_arrow"], "last_inference_frame_id", None) is None:
            raise RuntimeError("nav_arrow did not run on the startup frame; cannot warm the detector before timing")
        print("Detector startup inference completed before timing.")
        capture.flush()
        off = measure_phase(capture, updater, args.seconds, args.region, None, affixes, latest_state)
        on = measure_phase(capture, updater, args.seconds, args.region, reader, affixes, latest_state)
    finally:
        capture.close()
    if args.log_reads is not None:
        write_read_log(args.log_reads, on)
    report_phase("OCR off", off, False)
    report_phase("OCR on", on, True)
    report_read_summary(on, args.show_top)
    print("These measurements omit BotLoop, navigation processing and output; validate acceptance with the real loop.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
