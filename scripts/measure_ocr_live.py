"""Measure synchronous live capture and OCR without sending any inputs.

OCR results are at least three capture frames old when read; actions would add
another three frames, and cached results can be older still.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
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
        completions.append(end - start)
        if reader is not None:
            status_completions.append((end - start, result.status))
        processing_ms.append((end - processing_start) * 1000)
    elapsed = time.perf_counter() - start
    return PhaseMeasurements(
        summarize_phase(completions, processing_ms, elapsed), counts, latencies, over_budget,
        last_target, last_non_gated_target, status_completions,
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
    args = parser.parse_args()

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
    report_phase("OCR off", off, False)
    report_phase("OCR on", on, True)
    print("These measurements omit BotLoop, navigation processing and output; validate acceptance with the real loop.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
