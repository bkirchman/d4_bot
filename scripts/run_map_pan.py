"""Supervised open-map panning and zoom calibration. Never activates an icon."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TextIO


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from framework.contrib.recording import FrameRecorder
from framework.contrib.text import EasyOcrEngine
from framework.interfaces import Action, FrameProcessor, OutputDevice, StampedFrame
from framework.loop import BotLoop
from framework.temporal import FrameHistory

from d4_bot.capture import build_capture, build_output, load_hardware_config
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors import build_detectors, load_rois, load_season_overrides
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.detectors.map_pan import measure_scale
from d4_bot.health import load_health_config
from d4_bot.map_pan_config import MapPanConfig, load_map_pan_config
from d4_bot.processors.map_pan import (
    CardBandDebounce, MapPanSkill, ScaleCrop, pair_mask, scale_crop, zoom_pair_stable,
)
from d4_bot.state import GameState, GameStateUpdater
from d4_bot.survival import SurvivalReflex
from map_runner_setup import hover_text_overrides, open_capture_and_record

LIMIT_SECONDS = 90.0
NEUTRAL = {"move_x": 0, "move_y": 0, "move_duration": 1,
           "aim_x": 0, "aim_y": 0, "aim_duration": 1}


@dataclass(frozen=True)
class Dependencies:
    build_capture: Callable = build_capture
    build_output: Callable = build_output
    build_detectors: Callable = build_detectors
    time: Callable[[], float] = time.monotonic
    stdout: TextIO = field(default_factory=lambda: sys.stdout)
    build_text_engine: Callable = EasyOcrEngine


def _seconds(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be finite non-negative seconds") from exc
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite non-negative seconds")
    return number


def _bounded_int(low: int, high: int) -> Callable[[str], int]:
    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"must be an integer in {low}..{high}") from exc
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"must be an integer in {low}..{high}")
        return number
    return parse


TARGET_KINDS = ("waypoint", "city", "whisper_fight")


def _title(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("title must be non-empty")
    return value.strip()


def title_matches(expected: str | None, title: str | None) -> bool | None:
    if expected is None:
        return None
    return title is not None and expected.casefold() in title.casefold()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Pan mode requires EasyOCR and its locally installed models for the final card title. "
                "Each run writes a JSONL log in a new or empty recording directory."),
    )
    parser.add_argument("--mode", choices=("pan", "zoom-probe"), default="pan")
    parser.add_argument("--season")
    parser.add_argument("--config-dir", default=str(ROOT / "configs"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--start-delay", type=_seconds, default=3.0)
    parser.add_argument("--aim-y", type=_bounded_int(-100, 100))
    parser.add_argument("--duration-ms", type=_bounded_int(20, 400))
    parser.add_argument("--taps", type=_bounded_int(1, 12))
    parser.add_argument("--gap-seconds", type=_seconds, default=3.0)
    parser.add_argument("--target-kind", choices=TARGET_KINDS, default="waypoint")
    parser.add_argument("--expect-title", type=_title,
                        help="case-insensitive substring the final card title must contain")
    args = parser.parse_args(argv)
    if args.mode == "zoom-probe" and any(v is None for v in (args.aim_y, args.duration_ms, args.taps)):
        parser.error("zoom-probe requires --aim-y, --duration-ms and --taps")
    if args.mode == "zoom-probe" and args.expect_title is not None:
        parser.error("--expect-title applies to pan mode only")
    return args


class DeadlineExceeded(Exception):
    pass


class DryRunOutput(OutputDevice):
    def __init__(self, stdout: TextIO) -> None:
        self.stdout = stdout

    def execute(self, action: Action) -> None:
        print(f"DRY-RUN f={action.frame_id} {action.payload}", file=self.stdout)

    def close(self) -> None:
        pass


class SafeOutput(OutputDevice):
    def __init__(self, output: OutputDevice, zooms: Sequence[dict[str, Any]],
                 clock: Callable[[], float], deadline: float, burst_ms: int, allow_pan: bool) -> None:
        self.output, self.zooms = output, tuple(zooms)
        self.clock, self.deadline, self.burst_ms = clock, deadline, burst_ms
        self.allow_pan = allow_pan
        self.lock = threading.Lock()
        self.neutralized = False

    def execute(self, action: Action) -> None:
        with self.lock:
            self._execute(action)

    def _execute(self, action: Action) -> None:
        payload = action.payload
        if payload == NEUTRAL:
            if not self.neutralized:
                self.output.execute(action)
                self.neutralized = True
            return
        if self.neutralized or self.clock() >= self.deadline:
            raise DeadlineExceeded()
        if not isinstance(payload, dict):
            raise ValueError("unsafe non-dictionary controller action")
        if payload not in self.zooms:
            if not self.allow_pan or set(payload) != {"move_x", "move_y", "move_duration"}:
                raise ValueError(f"unsafe controller action: {payload!r}")
            if any(type(payload[k]) is not int or not -100 <= payload[k] <= 100 for k in ("move_x", "move_y")):
                raise ValueError(f"unsafe pan axes: {payload!r}")
            if type(payload["move_duration"]) is not int or not 1 <= payload["move_duration"] <= self.burst_ms:
                raise ValueError(f"unsafe pan duration: {payload!r}")
        self.output.execute(action)


class NeutralWatchdog:
    def __init__(self, output: SafeOutput, clock: Callable[[], float], deadline: float) -> None:
        self.output, self.clock = output, clock
        self.error: Exception | None = None
        self.timer = threading.Timer(max(0.0, deadline - clock()), self._expire)
        self.timer.daemon = True
        self.timer.start()

    def _expire(self) -> None:
        try:
            self.output.execute(Action(-1, self.clock(), dict(NEUTRAL)))
        except Exception as exc:
            self.error = exc

    def close(self) -> None:
        self.timer.cancel()
        self.timer.join()
        if self.error is not None:
            raise RuntimeError("deadline neutralization failed") from self.error


def _crop(frame: StampedFrame, state: GameState, config: MapPanConfig,
          band: CardBandDebounce | None = None) -> ScaleCrop:
    confirmed = band.observe(state.map_hover) if band is not None else False
    return scale_crop(frame, state.map_hover, config, band_confirmed=confirmed)


class Stability:
    def __init__(self, config: MapPanConfig) -> None:
        self.config = config
        self.previous: ScaleCrop | None = None
        self.frame_id: int | None = None
        self.count = 0
        self.band = CardBandDebounce(config.card_band_confirm_reads)

    def observe(self, frame: StampedFrame, state: GameState) -> ScaleCrop:
        current = _crop(frame, state, self.config, self.band)
        stable = False
        if self.previous is not None and self.frame_id == frame.frame_id - 1:
            mask = pair_mask(self.previous, current, self.config)
            stable = zoom_pair_stable(self.previous[0], current[0], mask, self.config)
        self.count = self.count + 1 if stable else 0
        self.previous, self.frame_id = current, frame.frame_id
        return current

    def reset(self) -> None:
        self.previous, self.frame_id, self.count = None, None, 0


class RunnerProcessor(FrameProcessor):
    def __init__(self, updater: GameStateUpdater, hover: Any, config: MapPanConfig,
                 skill: MapPanSkill | None, args: argparse.Namespace, stream: TextIO,
                 stdout: TextIO, clock: Callable[[], float], deadline: float, latency: int) -> None:
        self.updater, self.hover, self.config, self.skill = updater, hover, config, skill
        self.args, self.stream, self.stdout, self.clock, self.deadline = args, stream, stdout, clock, deadline
        self.latency = latency
        self.status: str | None = None
        self.latest_state: GameState | None = None
        self.latest_frame: StampedFrame | None = None
        self.card_title: str | None = None
        self.card_rect: Any = None
        self.started: float | None = None
        self.reads = self.good_reads = 0
        self.last_hover_id: int | None = None
        self.stability = Stability(config)
        self.before: ScaleCrop | None = None
        self.before_id = self.send_id = self.gate = 0
        self.next_tap = 0.0
        self.taps: list[dict[str, Any]] = []
        self.saturation: int | None = None
        self.bad_reads = 0
        self.frames = 0
        self.first_timestamp: float | None = None
        self.last_timestamp: float | None = None
        self.ages: list[float] = []
        self.snaps: list[dict[str, Any]] = []
        self.phase_seconds = {"moving": 0.0, "evaluating": 0.0}
        self.phase_frames = {"moving": 0, "evaluating": 0}
        self._phase_mark: tuple[str, float] | None = None

    def process(self, frame: StampedFrame, services: Mapping[str, Any]) -> Action | None:
        self.latest_frame = frame
        self.frames += 1
        if self.first_timestamp is None:
            self.first_timestamp = frame.timestamp
        self.last_timestamp = frame.timestamp
        if self.clock() >= self.deadline:
            self.status = "timeout"
            return None
        if self.started is None:
            self.started = frame.timestamp
        if frame.timestamp - self.started < self.args.start_delay:
            return None
        if self.reads < 3:
            hover = self.hover.update(frame)
            if hover is not None and hover.frame_id != self.last_hover_id:
                self.last_hover_id = hover.frame_id
                self.reads += 1
                self.good_reads = self.good_reads + 1 if hover.reticle_present else 0
                if self.reads == 3 and self.good_reads < 3:
                    self.status = "map_not_open"
            return None
        state = self.updater.update(frame)
        self.latest_state = state
        hover = state.map_hover
        if hover is not None:
            if hover.card_rect != self.card_rect:
                self.card_title = None
                self.card_rect = hover.card_rect
            if hover.title is not None:
                self.card_title = hover.title
        if self.clock() >= self.deadline:
            self.status = "timeout"
            return None
        if self.skill is not None:
            push = self.skill._push
            pan = state.map_pan
            position = self.skill._position
            if (push is not None and pan is not None and pan.valid and pan.frame_id > push["start_id"]
                    and (self.skill._last_pan_id is None or pan.frame_id > self.skill._last_pan_id)
                    and self.skill._fps is not None and position is not None):
                jump = math.hypot(pan.dx, pan.dy)
                expected = push["expected_speed"] * pan.span_frames / self.skill._fps
                if jump > self.config.snap_jump_factor * max(expected, 1):
                    self.snaps.append({"frame_id": pan.frame_id, "jump_px": jump,
                                       "distance_before_px": math.hypot(
                                           position[0] - self.config.reticle_center[0],
                                           position[1] - self.config.reticle_center[1])})
            phase = self.skill.phase
            if self._phase_mark is not None:
                previous, stamp = self._phase_mark
                self.phase_seconds[previous] += max(0.0, frame.timestamp - stamp)
            self.phase_frames[phase] += 1
            self._phase_mark = (phase, frame.timestamp)
            log_count = len(self.skill.logs)
            action = self.skill.step(frame, state, services)
            if len(self.skill.logs) > log_count or action is not None:
                self.ages.append(max(0.0, self.clock() - frame.timestamp))
            self.status = self.skill.outcome
            return action
        hover = state.map_hover
        if hover is not None and hover.frame_id != self.last_hover_id:
            self.last_hover_id = hover.frame_id
            self.bad_reads = self.bad_reads + 1 if not hover.reticle_present else 0
        elif state.screen_mode != "MAP":
            self.bad_reads += 1
        if self.bad_reads >= self.config.map_lost_reads:
            self.status = "map_lost"
            return None
        if state.screen_mode != "MAP":
            self.stability.reset()
            return None
        if self.before is not None and frame.frame_id < self.gate:
            self.stability.reset()
            return None
        current = self.stability.observe(frame, state)
        if self.stability.count < 30:
            return None
        if self.before is not None:
            ratio, inliers, valid = measure_scale(self.before[0], current[0], pair_mask(self.before, current, self.config))
            if not valid or not math.isfinite(ratio) or ratio <= 0:
                raise ValueError(f"invalid zoom scale measurement: ratio={ratio}, inliers={inliers}")
            entry = {"tap": len(self.taps) + 1, "send_frame_id": self.send_id,
                     "before_frame_id": self.before_id, "after_frame_id": frame.frame_id,
                     "ratio": ratio, "no_op": abs(ratio - 1) < self.config.zoom_noop_tolerance}
            self.taps.append(entry)
            self.stream.write(json.dumps(entry, allow_nan=False) + "\n")
            self.stream.flush()
            print(f"ZOOM {json.dumps(entry)}", file=self.stdout)
            if len(self.taps) >= 2 and self.taps[-1]["no_op"] and self.taps[-2]["no_op"] and self.saturation is None:
                self.saturation = len(self.taps)
            self.before = None
            if len(self.taps) == self.args.taps:
                self.status = "probe_done"
                return None
        if frame.timestamp < self.next_tap:
            return None
        self.before, self.before_id, self.send_id = current, frame.frame_id, frame.frame_id
        self.gate = frame.frame_id + self.latency + self.config.loop_margin_frames + self.config.zoom_settle_frames
        self.next_tap = frame.timestamp + self.args.gap_seconds
        self.stability.reset()
        return Action(frame.frame_id, frame.timestamp,
                      {"aim_x": 0, "aim_y": self.args.aim_y, "aim_duration": self.args.duration_ms})


def nearest(candidates: tuple) -> Any:
    return min(candidates, key=lambda c: math.hypot(c.cx - 918, c.cy - 540), default=None)


def _summary(processor: RunnerProcessor, status: str, elapsed: float, stdout: TextIO) -> None:
    print(f"MAP_PAN outcome={status} total_seconds={elapsed:.3f} frames_processed={processor.frames}", file=stdout)
    span = ((processor.last_timestamp or 0) - (processor.first_timestamp or 0))
    fps = (processor.frames - 1) / span if span > 0 else None
    print(f"measured_fps={fps} decision_age_mean_s={sum(processor.ages) / len(processor.ages) if processor.ages else None} "
          f"decision_age_max_s={max(processor.ages) if processor.ages else None}", file=stdout)
    if processor.skill is not None:
        rates = {phase: (processor.phase_frames[phase] / seconds if seconds > 0 else None)
                 for phase, seconds in processor.phase_seconds.items()}
        print(f"moving_seconds={processor.phase_seconds['moving']:.3f} "
              f"evaluating_seconds={processor.phase_seconds['evaluating']:.3f} "
              f"moving_fps={rates['moving']} evaluating_fps={rates['evaluating']} "
              f"total_seconds={elapsed:.3f}", file=stdout)
    if processor.skill is not None:
        logs = processor.skill.logs
        print(f"pushes={sum(e['event'] == 'push' for e in logs)} speed_estimates={processor.skill.speed_estimates}", file=stdout)
        for event in processor.snaps:
            print(f"snap_jump={json.dumps(event)}", file=stdout)
        zooms = []
        for entry in logs:
            if entry["event"] == "zoom":
                zooms.append({"frame_id": entry["frame_id"], "payload": entry["push"],
                              "ratio": None, "valid": None})
            elif "scale_ratio" in entry and zooms:
                zooms[-1]["ratio"] = entry["scale_ratio"]
                zooms[-1]["valid"] = entry.get("scale_valid")
        print(f"zoom_taps={json.dumps(zooms)}", file=stdout)
        print(f"card_title={processor.card_title!r}", file=stdout)
        hover = processor.latest_state.map_hover if processor.latest_state is not None else None
        print(f"target_kind={processor.args.target_kind} card_kind={hover.card_kind if hover is not None else None} "
              f"card_title={processor.card_title!r} expect_title={processor.args.expect_title!r} "
              f"title_matched={title_matches(processor.args.expect_title, processor.card_title)}", file=stdout)
    else:
        ratios = [entry["ratio"] for entry in processor.taps]
        print(f"ratios={ratios} saturation_taps={processor.saturation} product={math.prod(ratios)}", file=stdout)


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    deps = deps or Dependencies()
    args = parse_args(argv)
    started = deps.time()
    deadline = started + LIMIT_SECONDS
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    config = load_map_pan_config(config_dir, season)
    commands = build_command_registry(load_buttons_config(config_dir / "buttons.yaml"))
    if (config.zoom_in_command, config.zoom_out_command) != ("map_zoom_in", "map_zoom_out"):
        raise ValueError("runner requires the map_zoom_in and map_zoom_out commands")
    config.validate_commands(commands)
    zooms = [dict(commands.get(config.zoom_in_command)()), dict(commands.get(config.zoom_out_command)())]
    if args.mode == "zoom-probe":
        zooms = [{"aim_x": 0, "aim_y": args.aim_y, "aim_duration": args.duration_ms}]
    record_dir = (args.record_dir or ROOT / "frames" / "map_pan_run").resolve()
    if record_dir.exists() and (not record_dir.is_dir() or any(record_dir.iterdir())):
        print(f"REFUSING non-empty run directory: {record_dir}", file=deps.stdout)
        return 1
    rois = load_rois(config_dir / "rois.yaml")
    overrides = load_season_overrides(config_dir, season)
    processor = None
    status = "interrupted"
    with ExitStack() as stack:
        try:
            output = DryRunOutput(deps.stdout) if args.dry_run else deps.build_output(config_dir)
            stack.callback(output.close)
            safe = SafeOutput(output, zooms, deps.time, deadline, config.burst_ms, args.mode == "pan")
            def neutralize() -> None:
                safe.execute(Action(-1, deps.time(), dict(NEUTRAL)))

            watchdog = NeutralWatchdog(safe, deps.time, deadline)
            stack.callback(watchdog.close)
            stack.callback(neutralize)
            title_detector = None
            if args.mode == "pan":
                text_engine = deps.build_text_engine()
                text_engine.warmup()
                if deps.time() >= deadline:
                    raise DeadlineExceeded()
                text_overrides = hover_text_overrides(overrides, cadence=1)
                title_detector = deps.build_detectors(
                    config_dir / "detectors", rois, text_overrides, include=("map_hover",),
                    text_engine=text_engine, season=season,
                )["map_hover"]
            gate = PhaseGate() if args.mode == "pan" and config.phase_gate else None
            pan_overrides, extra = overrides, {}
            if args.mode == "pan" and args.expect_title is not None:
                # The skill confirms the title on every hover read, so the pan hover needs OCR.
                pan_overrides = hover_text_overrides(overrides)
                extra["text_engine"] = text_engine
            if gate is not None:
                extra["phase_gate"] = gate
            detectors = deps.build_detectors(
                config_dir / "detectors", rois, pan_overrides,
                include=("screen_mode", "map_hover", "map_icons", "map_pan")
                if args.mode == "pan" else ("screen_mode", "map_hover"),
                season=season, **extra,
            )
            updater = GameStateUpdater(detectors, load_health_config(config_dir, season))
            def check_deadline() -> None:
                if deps.time() >= deadline:
                    raise DeadlineExceeded()
            capture, log, recorder = open_capture_and_record(
                stack, deps, config_dir, record_dir,
                "map_pan.jsonl" if args.mode == "pan" else "zoom_probe.jsonl",
                args.record, FrameRecorder, check_deadline)
            skill = None
            if args.mode == "pan":
                survival = SurvivalReflex(commands, None, 0, None)
                skill = MapPanSkill(commands, config, survival, capture.latency_frames, args.target_kind,
                                    selector=nearest, log_stream=log, phase_gate=gate,
                                    expected_title=args.expect_title)
            processor = RunnerProcessor(updater, detectors["map_hover"], config, skill, args, log,
                                        deps.stdout, deps.time, deadline, capture.latency_frames)
            loop = BotLoop(capture, safe, processor, FrameHistory(capacity=1), clock=deps.time)
            stack.callback(loop.stop)
            stack.callback(neutralize)
            loop.start()
            while processor.status is None:
                if deps.time() >= deadline:
                    processor.status = "timeout"
                    break
                frame, action = loop.step()
                if recorder is not None:
                    recorder.record(frame, action)
                if args.verbose and action is not None:
                    print(f"[f={frame.frame_id}] ACTION {action.payload}", file=deps.stdout)
            status = processor.status
            neutralize()
            if (title_detector is not None and processor.latest_frame is not None
                    and processor.latest_state is not None and processor.latest_state.map_hover is not None
                    and processor.latest_state.map_hover.card_rect is not None):
                if deps.time() >= deadline:
                    status = "timeout"
                else:
                    title_read = title_detector.update(processor.latest_frame)
                    processor.card_title = title_read.title if title_read is not None else None
                    if deps.time() >= deadline:
                        status = "timeout"
        except DeadlineExceeded:
            status = "timeout"
        except KeyboardInterrupt:
            status = "interrupted"
    if processor is not None:
        _summary(processor, status, deps.time() - started, deps.stdout)
    else:
        print(f"MAP_PAN outcome={status}", file=deps.stdout)
    return 0 if status in ("on_target", "probe_done") else 4 if status == "map_not_open" else 130 if status == "interrupted" else 5


if __name__ == "__main__":
    raise SystemExit(main())
