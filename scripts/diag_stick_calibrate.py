"""Measure the relation between screen-space stick headings and minimap motion."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence, TextIO

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.interfaces import Action, CaptureSource, OutputDevice, StampedFrame
from d4_bot.capture import build_capture, build_output, load_hardware_config
from d4_bot.detectors import load_rois


# Diagnostic thresholds are intentionally local, not game configuration.
MIN_RESPONSE = 0.5
SETTLE_SECONDS = 0.3
BLOCKED_SPEED = 2.0
ROTATED_ERROR_DEGREES = 20.0
MIXED_SPREAD_DEGREES = 25.0
MIN_RELIABLE_HEADINGS = 6
STEP_SECONDS = 0.1
MASK_BORDER_PX = 12
MASK_CENTER_RADIUS_PX = 14
DEFAULT_BURST_MS = 200
DEFAULT_RESEND_SECONDS = 0.1
NEUTRAL_DURATION_MS = 1
HEADINGS = tuple(range(0, 360, 45))


@dataclass(frozen=True)
class Dependencies:
    build_capture: Callable[[Path], tuple[CaptureSource, StampedFrame]] = build_capture
    build_output: Callable[[Path], OutputDevice] = build_output
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    stdout: TextIO = field(default_factory=lambda: sys.stdout)
    stderr: TextIO = field(default_factory=lambda: sys.stderr)


class DryRunOutput(OutputDevice):
    def __init__(self, stdout: TextIO) -> None:
        self.stdout = stdout

    def execute(self, action: Action) -> None:
        print(f"DRY-RUN f={action.frame_id} {action.payload}", file=self.stdout)

    def close(self) -> None:
        pass


def _non_negative(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be finite and non-negative") from exc
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return number


def _magnitude(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 100") from exc
    if not 1 <= number <= 100:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 100")
    return number


def _burst_ms(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer in milliseconds") from exc
    if not 1 <= number <= 2147483647:
        raise argparse.ArgumentTypeError("must be a positive integer in controller millisecond range")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default=None)
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--start-delay", type=_non_negative, default=5.0)
    parser.add_argument("--magnitude", type=_magnitude, default=100)
    parser.add_argument("--hold-seconds", type=_non_negative, default=1.5)
    parser.add_argument("--burst-ms", type=_burst_ms, default=DEFAULT_BURST_MS)
    parser.add_argument("--resend-seconds", type=_non_negative, default=DEFAULT_RESEND_SECONDS)
    parser.add_argument("--rest-seconds", type=_non_negative, default=1.5)
    parser.add_argument("--frame-timeout", type=_non_negative, default=2.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.hold_seconds <= SETTLE_SECONDS:
        parser.error(f"--hold-seconds must be greater than {SETTLE_SECONDS}")
    if args.hold_seconds > 2147483.647:
        parser.error("--hold-seconds exceeds the controller's signed millisecond range")
    if args.frame_timeout <= 0:
        parser.error("--frame-timeout must be greater than zero")
    if args.resend_seconds <= 0 or args.resend_seconds >= args.burst_ms / 1000:
        parser.error("--resend-seconds must be positive and less than --burst-ms / 1000")
    return args


def stick_payload(heading: int, magnitude: int, seconds: float) -> dict[str, int]:
    angle = math.radians(heading)
    return {
        "move_x": round(math.cos(angle) * magnitude),
        "move_y": round(math.sin(angle) * magnitude),
        "move_duration": round(seconds * 1000),
    }


def neutral(frame: StampedFrame) -> Action:
    return Action(frame.frame_id, frame.timestamp, {
        "move_x": 0, "move_y": 0, "move_duration": NEUTRAL_DURATION_MS,
    })


def angular_error(measured: float, commanded: float) -> float:
    return (measured - commanded + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Measurement:
    commanded_heading: int
    move_x: int
    move_y: int
    dx: float | None
    dy: float | None
    measured_heading: float | None
    speed: float | None
    response: float | None
    angular_error: float | None
    blocked: bool | None
    reliable: bool
    step_responses: list[float] = field(default_factory=list)


def _crop(frame: StampedFrame, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    image = frame.frame
    if x < 0 or y < 0 or w <= 0 or h <= 0 or image.shape[1] < x + w or image.shape[0] < y + h:
        raise ValueError("minimap ROI is outside the capture frame")
    crop = image[y:y + h, x:x + w]
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    elif crop.ndim != 2:
        raise ValueError("capture frame must be grayscale or BGR")
    return np.array(crop, copy=True)


def measure(
    heading: int, payload: dict[str, int], samples: Sequence[tuple[float, np.ndarray]],
) -> Measurement:
    empty = Measurement(heading, payload["move_x"], payload["move_y"],
                        None, None, None, None, None, None, None, False)
    if len(samples) < 2:
        return empty
    height, width = samples[0][1].shape
    if width <= 2 * MASK_BORDER_PX or height <= 2 * MASK_BORDER_PX:
        raise ValueError("minimap crop is too small for the correlation mask")
    source_mask = np.ones((height, width), dtype=np.uint8)
    source_mask[:MASK_BORDER_PX, :] = source_mask[-MASK_BORDER_PX:, :] = 0
    source_mask[:, :MASK_BORDER_PX] = source_mask[:, -MASK_BORDER_PX:] = 0
    cv2.circle(source_mask, (width // 2, height // 2), MASK_CENTER_RADIUS_PX, 0, -1)
    mask = np.ones((height * 2, width * 2), dtype=np.uint8)
    border = MASK_BORDER_PX * 2
    mask[:border, :] = mask[-border:, :] = 0
    mask[:, :border] = mask[:, -border:] = 0
    cv2.circle(mask, (width, height), MASK_CENTER_RADIUS_PX * 2, 0, -1)
    if not np.any(source_mask):
        raise ValueError("minimap correlation mask has no usable pixels")
    window = cv2.createHanningWindow((width * 2, height * 2), cv2.CV_32F)

    def prepare(crop: np.ndarray) -> np.ndarray:
        if crop.shape != (height, width):
            raise ValueError("minimap crop dimensions changed during measurement")
        image = crop.astype(np.float32)
        mean = cv2.mean(image, mask=source_mask)[0]
        image = (image - mean) * source_mask
        image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        return image * window * mask

    dx = dy = path_length = 0.0
    responses: list[float] = []
    before = prepare(samples[0][1])
    for (prev_time, _), (timestamp, crop) in zip(samples, samples[1:]):
        if not math.isfinite(prev_time) or not math.isfinite(timestamp) or timestamp <= prev_time:
            raise ValueError("measurement timestamps must be finite and strictly increasing")
        after = prepare(crop)
        (map_dx, map_dy), response = cv2.phaseCorrelate(before, after)
        if not all(math.isfinite(value) for value in (map_dx, map_dy, response)):
            return empty
        step_dx, step_dy = -map_dx / 2.0, -map_dy / 2.0
        dx += step_dx
        dy += step_dy
        path_length += math.hypot(step_dx, step_dy)
        responses.append(response)
        before = after
    response = statistics.median(responses)
    speed = path_length / (samples[-1][0] - samples[0][0])
    measured_heading = math.degrees(math.atan2(dy, dx)) % 360.0
    blocked = speed < BLOCKED_SPEED
    return Measurement(heading, payload["move_x"], payload["move_y"], dx, dy, measured_heading,
                       speed, response, angular_error(measured_heading, heading), blocked,
                       response >= MIN_RESPONSE and not blocked, responses)


def summarize(results: Sequence[Measurement]) -> dict[str, float | int | str | None]:
    reliable = [result for result in results if result.reliable]
    if not reliable:
        return {"reliable_count": 0, "mean_angular_error": None, "spread": None,
                "mean_speed": None, "verdict": "TOO FEW RELIABLE HEADINGS"}
    errors = [result.angular_error for result in reliable if result.angular_error is not None]
    speeds = [result.speed for result in reliable if result.speed is not None]
    mean_error = sum(errors) / len(errors)
    spread = max(errors) - min(errors)
    mean_speed = sum(speeds) / len(speeds)
    if len(reliable) < MIN_RELIABLE_HEADINGS:
        verdict = "TOO FEW RELIABLE HEADINGS"
    elif spread >= MIXED_SPREAD_DEGREES:
        verdict = "MIXED"
    elif abs(mean_error) > ROTATED_ERROR_DEGREES:
        verdict = f"ROTATED by ~{mean_error:.1f} deg"
    else:
        verdict = "OK"
    return {"reliable_count": len(reliable), "mean_angular_error": mean_error, "spread": spread,
            "mean_speed": mean_speed, "verdict": verdict}


class CaptureFailure(RuntimeError):
    pass


class FrameReader:
    def __init__(self, capture: CaptureSource, *, clock: Callable[[], float], timeout: float) -> None:
        self.capture = capture
        self.clock = clock
        self.timeout = timeout
        self.last: StampedFrame | None = None
        self.skipped_duplicates = 0

    def read(self) -> StampedFrame:
        start = self.clock()
        while True:
            try:
                frame = self.capture.get_frame()
            except Exception as exc:
                raise CaptureFailure(f"capture read failed: {exc}") from exc
            if not math.isfinite(frame.timestamp):
                raise CaptureFailure("capture returned a non-finite frame timestamp")
            duplicate = self.last is not None and (
                frame.timestamp <= self.last.timestamp or frame.frame_id <= self.last.frame_id
            )
            if duplicate:
                self.skipped_duplicates += 1
            if self.clock() - start >= self.timeout:
                raise CaptureFailure(f"capture timed out after {self.timeout:g}s waiting for a newer frame")
            if not duplicate:
                self.last = frame
                return frame


def _countdown(seconds: float, deps: Dependencies) -> None:
    deadline = deps.clock() + seconds
    while seconds > 0:
        print(f"Starting in {seconds:.1f}s...", file=deps.stdout, flush=True)
        deps.sleep(min(seconds, 1.0))
        seconds = deadline - deps.clock()


def _print_result(result: Measurement, stdout: TextIO) -> None:
    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}"
    flags = []
    if result.blocked:
        flags.append("blocked")
    if not result.reliable:
        flags.append("unreliable")
    print(f"{result.commanded_heading:3} {result.move_x:4} {result.move_y:4} "
          f"{number(result.dx):>8} {number(result.dy):>8} {number(result.measured_heading):>8} "
          f"{number(result.speed):>8} {number(result.response):>8} {number(result.angular_error):>8} "
          f"{','.join(flags) or 'reliable'}", file=stdout)


def run_capture(
    capture: CaptureSource, output: OutputDevice, roi: tuple[int, int, int, int],
    args: argparse.Namespace, deps: Dependencies, *, reader: FrameReader | None = None,
) -> list[Measurement]:
    if reader is None:
        reader = FrameReader(capture, clock=deps.clock, timeout=args.frame_timeout)
    last_action_frame = StampedFrame(-1, deps.clock(), None)
    results: list[Measurement] = []
    try:
        try:
            capture.flush()
        except Exception as exc:
            raise CaptureFailure(f"capture flush failed: {exc}") from exc
        print("cmd    x    y       dx       dy  heading    speed response    error flags", file=deps.stdout)
        frame = reader.read()
        for heading in HEADINGS:
            payload = stick_payload(heading, args.magnitude, args.burst_ms / 1000)
            output.execute(Action(frame.frame_id, frame.timestamp, payload))
            last_action_frame = frame
            start = frame.timestamp
            last_issue = start
            count = 0
            samples: list[tuple[float, np.ndarray]] = []
            last_sample: tuple[float, np.ndarray] | None = None
            while frame.timestamp - start < args.hold_seconds:
                if frame.timestamp - last_issue >= args.resend_seconds - 1e-9:
                    output.execute(Action(frame.frame_id, frame.timestamp, payload))
                    last_action_frame = frame
                    last_issue = frame.timestamp
                if count >= capture.latency_frames and frame.timestamp - start >= SETTLE_SECONDS:
                    sample = (frame.timestamp, _crop(frame, roi))
                    last_sample = sample
                    if not samples or frame.timestamp - samples[-1][0] >= STEP_SECONDS - 1e-9:
                        samples.append(sample)
                count += 1
                frame = reader.read()
            if last_sample is not None and last_sample[0] != samples[-1][0]:
                samples.append(last_sample)
            output.execute(neutral(frame))
            last_action_frame = frame
            rest_start = frame.timestamp
            result = measure(heading, payload, samples)
            results.append(result)
            _print_result(result, deps.stdout)
            if args.verbose:
                print(f"  hold samples={len(samples)} "
                      f"measurement_window={None if len(samples) < 2 else samples[-1][0] - samples[0][0]}",
                      file=deps.stdout)
            while frame.timestamp - rest_start < args.rest_seconds:
                frame = reader.read()
        return results
    finally:
        output.execute(neutral(reader.last or last_action_frame))


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    args = parse_args(argv)
    deps = deps or Dependencies()
    if args.dry_run:
        output = DryRunOutput(deps.stdout)
        frame = StampedFrame(-1, 0.0, None)
        try:
            for heading in HEADINGS:
                output.execute(Action(frame.frame_id, frame.timestamp,
                                      stick_payload(heading, args.magnitude, args.burst_ms / 1000)))
                output.execute(neutral(frame))
        finally:
            output.execute(neutral(frame))
            print("skipped duplicate frames=0", file=deps.stdout)
        return 0

    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    roi = load_rois(config_dir / "rois.yaml")["minimap"]
    reader: FrameReader | None = None
    try:
        with ExitStack() as cleanup:
            try:
                capture, _ = deps.build_capture(config_dir)
            except Exception as exc:
                raise CaptureFailure(f"capture startup failed: {exc}") from exc
            cleanup.callback(capture.close)
            output = deps.build_output(config_dir)
            cleanup.callback(output.close)
            reader = FrameReader(capture, clock=deps.clock, timeout=args.frame_timeout)
            print(f"season={season} latency_frames={capture.latency_frames}", file=deps.stdout)
            try:
                _countdown(args.start_delay, deps)
            except BaseException:
                output.execute(neutral(StampedFrame(-1, deps.clock(), None)))
                raise
            results = run_capture(capture, output, roi, args, deps, reader=reader)
        summary = summarize(results)
        print(f"mean angular error={summary['mean_angular_error']} spread={summary['spread']} "
              f"mean speed={summary['mean_speed']}", file=deps.stdout)
        print(summary["verdict"], file=deps.stdout)
        path = args.output or REPO_ROOT / "frames" / "_logs" / f"stick_cal_{datetime.now():%Y%m%d_%H%M%S}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "season": season, "latency_frames": capture.latency_frames,
            "magnitude": args.magnitude, "hold_seconds": args.hold_seconds, "rest_seconds": args.rest_seconds,
            "burst_ms": args.burst_ms, "resend_seconds": args.resend_seconds,
            "measurements": [asdict(result) for result in results], "summary": summary,
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved {path}", file=deps.stdout)
        return 0
    except KeyboardInterrupt:
        print("KeyboardInterrupt: calibration interrupted", file=deps.stderr)
        return 130
    except CaptureFailure as exc:
        print(str(exc), file=deps.stderr)
        return 2
    finally:
        print(f"skipped duplicate frames={reader.skipped_duplicates if reader is not None else 0}", file=deps.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
