from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from d4_bot.capture import build_capture, build_output
from framework.contrib.hardware import AVerMediaCapture, UDPXboxOutput
from framework.contrib.hardware.console_power import wake_console
from framework.interfaces import StampedFrame

MEASUREMENTS_PATH = REPO_ROOT / "logs" / "diag_console_wake_measurements.json"
_LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure capture luma or explicitly wake the console over IR"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--measure", action="store_true", help="Measure N live frames and report luma statistics")
    mode.add_argument("--wake", action="store_true", help="Run the capture-gated IR wake diagnostic")
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs"), help="Path to config directory")
    parser.add_argument("--frames", type=_positive_int, default=120, help="Frames to measure (default: 120)")
    parser.add_argument("--state", choices=("awake", "asleep"), help="State label required with --measure")
    parser.add_argument("--threshold", type=_threshold, default=5.0, help="Console-dark luma threshold (default: 5)")
    parser.add_argument(
        "--boot-timeout",
        type=_positive_float,
        default=30.0,
        help="Seconds to wait for video after each wake attempt (default: 30)",
    )
    parser.add_argument(
        "--poll-interval",
        type=_positive_float,
        default=1.0,
        help="Seconds between video checks while waking (default: 1)",
    )
    parser.add_argument(
        "--i-am-not-playing",
        action="store_true",
        help="Required acknowledgement: wake mode must never be used during play",
    )
    args = parser.parse_args()
    if args.measure and args.state is None:
        parser.error("--state awake|asleep is required with --measure")
    if args.wake and args.state is not None:
        parser.error("--state can only be used with --measure")
    if args.wake and not args.i_am_not_playing:
        parser.error("--wake requires --i-am-not-playing; never wake during play")
    if args.measure and args.i_am_not_playing:
        parser.error("--i-am-not-playing can only be used with --wake")
    return args


def main() -> int:
    args = parse_args()
    capture, first_frame = build_capture(args.config_dir)
    try:
        if args.measure:
            return _measure(args.state, args.frames, capture, first_frame)
        return _wake(args, capture)
    finally:
        capture.close()


def _measure(
    state: str,
    frame_count: int,
    capture: AVerMediaCapture,
    first_frame: StampedFrame,
) -> int:
    lumas = [_frame_luma(first_frame)]
    for frame_index in range(1, frame_count):
        try:
            frame = capture.get_frame()
        except RuntimeError as exc:
            _LOG.warning("Capture read %d/%d failed: %s", frame_index + 1, frame_count, exc)
            continue
        lumas.append(_frame_luma(frame))

    print(f"Frame reads successful: {len(lumas)}/{frame_count}")

    values = np.asarray(lumas, dtype=np.float64)
    stats = {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "max": float(np.max(values)),
        "p5": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "successful_frames": len(lumas),
        "requested_frames": frame_count,
        "measured_at": datetime.now(timezone.utc).isoformat(),
    }
    print(
        "Luma: "
        f"min={stats['min']:.3f} mean={stats['mean']:.3f} max={stats['max']:.3f} "
        f"p5={stats['p5']:.3f} p95={stats['p95']:.3f}"
    )

    measurements = _load_measurements()
    if state == "awake":
        measurements = {}
    measurements[state] = stats
    _save_measurements(measurements)
    _print_threshold_recommendation(measurements)
    return 0


def _frame_luma(frame: StampedFrame) -> float:
    image = frame.frame
    if image.size == 0:
        raise ValueError("capture frame must not be empty")
    if len(image.shape) == 2:
        luma = float(image.mean())
    elif len(image.shape) == 3 and image.shape[2] == 3:
        luma = (
            0.114 * float(image[..., 0].mean())
            + 0.587 * float(image[..., 1].mean())
            + 0.299 * float(image[..., 2].mean())
        )
    else:
        raise ValueError("capture frame must be a grayscale or BGR image")
    if not math.isfinite(luma):
        raise ValueError("capture frame luma must be finite")
    return luma


def _load_measurements() -> dict[str, dict[str, Any]]:
    if not MEASUREMENTS_PATH.exists():
        return {}
    measurements = json.loads(MEASUREMENTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(measurements, dict):
        raise ValueError(f"console wake measurements must be a JSON object: {MEASUREMENTS_PATH}")
    return measurements


def _save_measurements(measurements: dict[str, dict[str, Any]]) -> None:
    MEASUREMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEASUREMENTS_PATH.write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")


def _print_threshold_recommendation(measurements: dict[str, dict[str, Any]]) -> None:
    awake = measurements.get("awake")
    asleep = measurements.get("asleep")
    if awake is None or asleep is None:
        print(
            "Threshold recommendation unavailable: record both states "
            "(run --measure --state awake, then --measure --state asleep)."
        )
        return

    awake_p5 = float(awake["p5"])
    asleep_max = float(asleep["max"])
    if asleep_max >= awake_p5:
        print(
            "Threshold recommendation: the awake and asleep ranges overlap "
            f"at the decision boundary (asleep max={asleep_max:.3f}, awake p5={awake_p5:.3f})."
        )
        return

    threshold = (asleep_max + awake_p5) / 2
    print(
        "Threshold recommendation: "
        f"{threshold:.3f} (midpoint between asleep max={asleep_max:.3f} "
        f"and awake p5={awake_p5:.3f})."
    )


class _TrackingWakeOutput:
    def __init__(self, output: UDPXboxOutput) -> None:
        self._output = output
        self.sent_count = 0
        self.first_sent_at: float | None = None

    def send_ir_wake(self) -> None:
        if self.first_sent_at is None:
            self.first_sent_at = time.monotonic()
        self.sent_count += 1
        self._output.send_ir_wake()


def _wake(args: argparse.Namespace, capture: AVerMediaCapture) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output = build_output(args.config_dir, debug_mode=True)
    tracked_output = _TrackingWakeOutput(output)
    try:
        video_present = wake_console(
            capture,
            tracked_output,
            args.boot_timeout,
            luma_threshold=args.threshold,
            poll_interval_s=args.poll_interval,
        )
    finally:
        output.close()

    print(f"IR wake sent: {'yes' if tracked_output.sent_count else 'no'} ({tracked_output.sent_count} packet(s))")
    if tracked_output.first_sent_at is None:
        print("Video appeared: already present; elapsed until video appeared: 0.000s (no wake sent).")
    elif video_present:
        elapsed = time.monotonic() - tracked_output.first_sent_at
        print(f"Video appeared: yes; elapsed from first IR send: {elapsed:.3f}s.")
    else:
        elapsed = time.monotonic() - tracked_output.first_sent_at
        print(f"Video appeared: no; elapsed while waiting after first IR send: {elapsed:.3f}s.")
    return 0 if video_present else 1


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed


def _threshold(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 < parsed <= 255:
        raise argparse.ArgumentTypeError("must be finite and in (0, 255]")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
