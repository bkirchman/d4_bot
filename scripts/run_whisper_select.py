"""Supervised whisper selection on an already-open map."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from framework.contrib.recording import FrameRecorder
from framework.interfaces import Action, FrameProcessor, StampedFrame
from framework.loop import BotLoop
from framework.temporal import FrameHistory

from d4_bot.capture import load_hardware_config
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors import load_rois, load_season_overrides
from d4_bot.detectors.minimap_pin import MinimapPinDetector
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.health import load_health_config
from d4_bot.map_pan_config import load_map_pan_config
from d4_bot.navigation_config import load_navigation_config
from d4_bot.processors.whisper_select import WhisperSelectSkill, WhisperSelectState
from d4_bot.state import GameStateUpdater
from d4_bot.survival import SurvivalReflex
from d4_bot.whisper_select_config import load_whisper_select_config
from map_runner_setup import hover_text_overrides, open_capture_and_record
from run_map_pan import Dependencies, DeadlineExceeded, DryRunOutput, NEUTRAL, NeutralWatchdog, SafeOutput as PanSafeOutput, _seconds


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop-after", choices=("read", "select"), default="read")
    parser.add_argument("--season")
    parser.add_argument("--config-dir", default=str(ROOT / "configs"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--start-delay", type=_seconds, default=3.0)
    return parser.parse_args(argv)


class SafeOutput(PanSafeOutput):
    def __init__(self, output, zooms, clock, deadline, burst_ms, *, mode, select_payload, close_payload, retries):
        super().__init__(output, zooms, clock, deadline, burst_ms, True)
        if mode not in ("read", "select"):
            raise ValueError("invalid output mode")
        self.mode = mode
        self.select_payload = select_payload
        self.close_payload = close_payload
        self.max_presses = 1 + retries
        self.a_presses = 0
        self.b_presses = 0
        self.authorized: tuple[int, str] | None = None

    def authorize(self, frame_id: int, kind: str) -> None:
        with self.lock:
            if self.authorized is not None or kind not in ("select", "close"):
                raise ValueError("invalid button authorization")
            self.authorized = (frame_id, kind)

    def _execute(self, action: Action) -> None:
        payload = action.payload
        if isinstance(payload, dict) and any(str(k).startswith("button_") for k in payload):
            kind = "select" if payload == self.select_payload else "close" if payload == self.close_payload else None
            if (self.mode != "select" or kind is None or self.authorized != (action.frame_id, kind)
                    or (kind == "select" and self.a_presses >= self.max_presses)
                    or (kind == "close" and self.b_presses >= 1)):
                raise ValueError(f"unsafe controller action: {payload!r}")
            self.authorized = None
            if self.neutralized or self.clock() >= self.deadline:
                raise DeadlineExceeded()
            self.output.execute(action)
            if kind == "select":
                self.a_presses += 1
            else:
                self.b_presses += 1
            return
        super()._execute(action)


class RunnerProcessor(FrameProcessor):
    def __init__(self, updater, hover, skill, safe, args, pin, log):
        self.updater, self.hover, self.skill, self.safe = updater, hover, skill, safe
        self.args, self.pin, self.log = args, pin, log
        self.started = None
        self.reads = self.good_reads = 0
        self.last_hover_id = None
        self.status = None
        self.closed_at = None
        self.close_fresh_from = None
        self.neutral_after_close = False
        self.last_report = None
        self.pin_reports: list[dict[str, Any]] = []

    def process(self, frame: StampedFrame, services: Mapping[str, Any]) -> Action | None:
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
        if self.closed_at is not None:
            if not self.neutral_after_close:
                self.neutral_after_close = True
                self.closed_at = frame.timestamp
                self.close_fresh_from = (frame.frame_id + self.skill.latency_frames
                                         + self.skill.map_pan_config.loop_margin_frames
                                         + self.skill.map_pan_config.pan_settle_frames)
                return Action(frame.frame_id, frame.timestamp, dict(NEUTRAL))
            if (frame.frame_id >= self.close_fresh_from and state.screen_mode_frame_id is not None
                    and state.screen_mode_frame_id >= self.close_fresh_from
                    and (self.last_report is None or frame.timestamp - self.last_report >= 1)):
                pin = self.pin.update(frame)
                if (self.pin.last_inference_frame_id is not None
                        and self.pin.last_inference_frame_id >= self.close_fresh_from):
                    self.last_report = frame.timestamp
                    entry = {"frame_id": frame.frame_id, "event": "post_close", "pin_visible": pin.pin_visible,
                             "screen_mode": state.screen_mode}
                    self.pin_reports.append(entry)
                    self.log.write(json.dumps(entry) + "\n")
                    self.log.flush()
            if frame.timestamp - self.closed_at >= 5 and self.pin_reports:
                self.status = "selected"
            return None
        before = self.skill.state
        action = self.skill.step(frame, state, services)
        if action is not None and action.payload == self.safe.select_payload:
            if before != WhisperSelectState.SELECT or self.skill.state != WhisperSelectState.VERIFY:
                raise ValueError("unsafe select outside SELECT")
            self.safe.authorize(frame.frame_id, "select")
        if self.skill.outcome == "selected":
            self.safe.authorize(frame.frame_id, "close")
            self.closed_at = frame.timestamp
            self.close_fresh_from = (frame.frame_id + self.skill.latency_frames
                                     + self.skill.map_pan_config.loop_margin_frames
                                     + self.skill.map_pan_config.pan_settle_frames)
            return Action(frame.frame_id, frame.timestamp, dict(self.safe.close_payload))
        if self.skill.outcome is not None:
            self.status = self.skill.outcome
        return action


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    deps = deps or Dependencies()
    args = parse_args(argv)
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    pan = load_map_pan_config(config_dir, season)
    config = load_whisper_select_config(config_dir, season)
    commands = build_command_registry(load_buttons_config(config_dir / "buttons.yaml"))
    pan.validate_commands(commands)
    if (pan.zoom_in_command, pan.zoom_out_command) != ("map_zoom_in", "map_zoom_out"):
        raise ValueError("runner requires the map_zoom_in and map_zoom_out commands")
    zooms = [dict(commands.get(name)()) for name in (pan.zoom_in_command, pan.zoom_out_command)]
    select_payload = dict(commands.get(config.select_command)())
    close_payload = dict(commands.get("press_b")())
    if set(close_payload) != {"button_2", "button_2_duration"} or close_payload["button_2"] != 1:
        raise ValueError("press_b must be a B button press")
    directory = (args.record_dir or ROOT / "frames" / "whisper_select_run").resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        print(f"REFUSING non-empty run directory: {directory}", file=deps.stdout)
        return 1
    started = deps.time()
    deadline = started + args.start_delay + config.max_visits * (
        pan.max_seconds + config.read_timeout_seconds * 2) + (config.select_retries + 1) * (
            config.select_confirm_seconds + config.read_timeout_seconds) + 15
    status = "interrupted"
    processor = None
    safe = None
    with ExitStack() as stack:
        try:
            output = DryRunOutput(deps.stdout) if args.dry_run else deps.build_output(config_dir)
            stack.callback(output.close)
            safe = SafeOutput(output, zooms, deps.time, deadline, pan.burst_ms, mode=args.stop_after,
                              select_payload=select_payload, close_payload=close_payload, retries=config.select_retries)
            def neutralize():
                safe.execute(Action(-1, deps.time(), dict(NEUTRAL)))
            watchdog = NeutralWatchdog(safe, deps.time, deadline)
            stack.callback(watchdog.close)
            stack.callback(neutralize)
            text = deps.build_text_engine()
            text.warmup()
            overrides = load_season_overrides(config_dir, season)
            gate = PhaseGate()
            detectors = deps.build_detectors(
                config_dir / "detectors", load_rois(config_dir / "rois.yaml"),
                hover_text_overrides(overrides, cadence=1),
                include=("screen_mode", "map_hover", "map_icons", "map_pan"), text_engine=text,
                season=season, phase_gate=gate)
            updater = GameStateUpdater(detectors, load_health_config(config_dir, season))
            pin = None
            if args.stop_after == "select":
                navigation = load_navigation_config(config_dir, season)
                template = Path(navigation["minimap_pin_template_path"])
                if not template.is_absolute():
                    template = config_dir / template
                pin = MinimapPinDetector(navigation, template)
            def check_deadline():
                if deps.time() >= deadline:
                    raise DeadlineExceeded()
            capture, log, recorder = open_capture_and_record(
                stack, deps, config_dir, directory, "whisper_select.jsonl", args.record, FrameRecorder, check_deadline)
            skill = WhisperSelectSkill(commands, config, pan, SurvivalReflex(commands, None, 0, None),
                                       capture.latency_frames, allow_select=args.stop_after == "select",
                                       phase_gate=gate, log_stream=log)
            processor = RunnerProcessor(updater, detectors["map_hover"], skill, safe, args, pin, log)
            loop = BotLoop(capture, safe, processor, FrameHistory(capacity=1), clock=deps.time)
            stack.callback(loop.stop)
            loop.start()
            while processor.status is None:
                check_deadline()
                frame, action = loop.step()
                if recorder is not None:
                    recorder.record(frame, action)
                if args.verbose and action is not None:
                    print(f"[f={frame.frame_id}] ACTION {action.payload}", file=deps.stdout)
            status = processor.status
        except DeadlineExceeded:
            status = "timeout"
        except KeyboardInterrupt:
            status = "interrupted"
    print(f"WHISPER_SELECT outcome={status}", file=deps.stdout)
    if processor is not None and safe is not None:
        print(f"visits={processor.skill.visits}", file=deps.stdout)
        for item in processor.skill.candidates:
            print(f"candidate={json.dumps(item)}", file=deps.stdout)
        print(f"accepted_record={json.dumps(processor.skill.record)}", file=deps.stdout)
        print(f"A_presses={safe.a_presses} B_press={safe.b_presses} pin_visible_after_close="
              f"{json.dumps(processor.pin_reports)}", file=deps.stdout)
    return 0 if status in ("selected", "accepted_dry") else 130 if status == "interrupted" else 4 if status == "map_not_open" else 5


if __name__ == "__main__":
    raise SystemExit(main())
