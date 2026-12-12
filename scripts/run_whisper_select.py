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
from d4_bot.processors.waypoint_teleport import WaypointTeleportSkill
from d4_bot.processors.whisper_travel import WhisperToWaypoint
from d4_bot.state import GameStateUpdater
from d4_bot.survival import SurvivalReflex
from d4_bot.town_config import load_town_config
from d4_bot.waypoint_teleport_config import load_waypoint_teleport_config
from d4_bot.whisper_select_config import load_whisper_select_config
from map_runner_setup import hover_text_overrides, open_capture_and_record
from run_map_pan import Dependencies, DeadlineExceeded, DryRunOutput, NEUTRAL, NeutralWatchdog, SafeOutput as PanSafeOutput, _seconds


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop-after", choices=("read", "select", "dialog", "teleport"), default="read")
    parser.add_argument("--season")
    parser.add_argument("--config-dir", default=str(ROOT / "configs"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--start-delay", type=_seconds, default=3.0)
    return parser.parse_args(argv)


class SafeOutput(PanSafeOutput):
    def __init__(self, output, zooms, clock, deadline, burst_ms, *, mode, select_payload, close_payload, pin_payload=None):
        super().__init__(output, zooms, clock, deadline, burst_ms, True)
        if mode not in ("read", "select", "dialog", "teleport"):
            raise ValueError("invalid output mode")
        self.mode = mode
        self.select_payload = select_payload
        self.close_payload = close_payload
        self.pin_payload = pin_payload
        self.a_presses = 0
        self.b_presses = 0
        self.authorized: tuple[int, str] | None = None
        self._button_sequence: tuple[str, ...] = ()

    def authorize(self, frame_id: int, kind: str) -> None:
        with self.lock:
            if self.authorized is not None or kind not in ("select", "close", "travel", "accept", "cancel", "walk_close", "direct_walk_close", "pin"):
                raise ValueError("invalid button authorization")
            self.authorized = (frame_id, kind)

    def _execute(self, action: Action) -> None:
        payload = action.payload
        if isinstance(payload, dict) and any(str(k).startswith("button_") for k in payload):
            kind = self.authorized[1] if self.authorized is not None else None
            a_kinds = ("select", "travel", "accept")
            b_kinds = ("close", "cancel", "walk_close", "direct_walk_close")
            allowed = {
                "read": (),
                "select": ("select", "pin", "close"),
                "dialog": ("select", "pin", "travel", "cancel", "close", "walk_close"),
                "teleport": ("select", "pin", "travel", "accept", "walk_close", "direct_walk_close"),
            }[self.mode]
            a_cap = {"read": 0, "select": 1, "dialog": 2, "teleport": 3}[self.mode]
            b_cap = {"read": 0, "select": 1, "dialog": 2, "teleport": 0}[self.mode]
            sequences = {
                "read": ((),),
                "select": (("select", "close"),),
                "dialog": (("select", "travel", "cancel", "close"), ("select", "travel", "walk_close")),
                "teleport": (("select", "travel", "accept"), ("select", "travel", "walk_close"), ("select", "direct_walk_close")),
            }[self.mode]
            sequences = sequences + tuple((s[0], "pin", *s[1:]) for s in sequences if s)
            attempted = self._button_sequence + (kind,)
            sequence_allowed = any(sequence[:len(attempted)] == attempted for sequence in sequences)
            is_a = kind in a_kinds and payload == self.select_payload
            is_b = kind in b_kinds and payload == self.close_payload
            is_pin = kind == "pin" and self.pin_payload is not None and payload == self.pin_payload
            walk = ((kind == "walk_close" and self.a_presses == 2)
                    or (kind == "direct_walk_close" and self.a_presses == 1)) and self.b_presses == 0
            if (kind not in allowed or not sequence_allowed or self.authorized != (action.frame_id, kind)
                    or not (is_a or is_b or is_pin) or (is_a and self.a_presses >= a_cap)
                    or (is_b and self.b_presses >= b_cap and not walk)):
                raise ValueError(f"unsafe controller action: {payload!r}")
            self.authorized = None
            if self.neutralized or self.clock() >= self.deadline:
                raise DeadlineExceeded()
            self.output.execute(action)
            self._button_sequence = attempted
            if is_a:
                self.a_presses += 1
            elif is_b:
                self.b_presses += 1
            return
        super()._execute(action)


class RunnerProcessor(FrameProcessor):
    def __init__(self, updater, hover, skill, safe, args, pin, log, waypoint=None):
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
        self.waypoint = waypoint
        self.waypoint_active = False
        self.pair = WhisperToWaypoint(skill, waypoint) if waypoint is not None and args.stop_after == "teleport" else None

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
        if self.pair is not None:
            before = self.skill.state
            was_waypoint_active = self.pair.waypoint_active
            action = self.pair.step(frame, state, services)
            if not was_waypoint_active and self.pair.waypoint_active:
                self.hover.text_enabled = False
            if action is not None and was_waypoint_active and self.pair.last_press_kind is not None:
                self.safe.authorize(frame.frame_id, self.pair.last_press_kind)
            elif action is not None and action.payload == self.safe.select_payload:
                if before != WhisperSelectState.SELECT or self.skill.state != WhisperSelectState.VERIFY:
                    raise ValueError("unsafe select outside SELECT")
                self.safe.authorize(frame.frame_id, "select")
            elif action is not None and action.payload == self.safe.pin_payload:
                self.safe.authorize(frame.frame_id, "pin")
            self.status = self.pair.outcome
            return action
        if self.waypoint_active:
            action = self.waypoint.step(frame, state, services)
            if action is not None and self.waypoint.last_press_kind is not None:
                self.safe.authorize(frame.frame_id, self.waypoint.last_press_kind)
            if self.waypoint.outcome is not None:
                self.status = self.waypoint.outcome
            return action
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
        elif action is not None and action.payload == self.safe.pin_payload:
            self.safe.authorize(frame.frame_id, "pin")
        if self.skill.outcome == "selected":
            if self.waypoint is not None:
                self.hover.text_enabled = False
                self.waypoint_active = True
                return action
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
    waypoint_config = load_waypoint_teleport_config(config_dir, season) if args.stop_after in ("dialog", "teleport") else None
    town_config = load_town_config(config_dir, season) if waypoint_config is not None else None
    commands = build_command_registry(load_buttons_config(config_dir / "buttons.yaml"))
    pan.validate_commands(commands)
    if (pan.zoom_in_command, pan.zoom_out_command) != ("map_zoom_in", "map_zoom_out"):
        raise ValueError("runner requires the map_zoom_in and map_zoom_out commands")
    zooms = [dict(commands.get(name)()) for name in (pan.zoom_in_command, pan.zoom_out_command)]
    select_payload = dict(commands.get(config.select_command)())
    if waypoint_config is not None and select_payload != dict(commands.get("press_a")()):
        raise ValueError("waypoint teleport requires select_command to match press_a")
    close_payload = dict(commands.get("press_b")())
    pin_payload = dict(commands.get("map_pin_location")())
    if set(pin_payload) != {"button_0", "button_0_duration"} or pin_payload["button_0"] != 1 or pin_payload["button_0_duration"] != 80:
        raise ValueError("map_pin_location must be an 80 ms X button press")
    if set(close_payload) != {"button_2", "button_2_duration"} or close_payload["button_2"] != 1:
        raise ValueError("press_b must be a B button press")
    directory = (args.record_dir or ROOT / "frames" / "whisper_select_run").resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        print(f"REFUSING non-empty run directory: {directory}", file=deps.stdout)
        return 1
    started = deps.time()
    deadline = started + args.start_delay + config.max_visits * (
        pan.max_seconds + config.read_timeout_seconds * 2) + 1.0 + 15
    if waypoint_config is not None and town_config is not None:
        deadline += (pan.max_seconds + waypoint_config.card_timeout_seconds +
                     2 * waypoint_config.dialog_timeout_seconds + 2 * town_config.leave_timeout_seconds +
                     town_config.arrive_timeout_seconds + town_config.confirm_timeout_seconds +
                     waypoint_config.pin_timeout_seconds)
    status = "interrupted"
    processor = None
    safe = None
    with ExitStack() as stack:
        try:
            output = DryRunOutput(deps.stdout) if args.dry_run else deps.build_output(config_dir)
            stack.callback(output.close)
            safe = SafeOutput(output, zooms, deps.time, deadline, pan.burst_ms, mode=args.stop_after,
                              select_payload=select_payload, close_payload=close_payload, pin_payload=pin_payload)
            def neutralize():
                safe.execute(Action(-1, deps.time(), dict(NEUTRAL)))
            watchdog = NeutralWatchdog(safe, deps.time, deadline)
            stack.callback(watchdog.close)
            stack.callback(neutralize)
            text = deps.build_text_engine()
            text.warmup()
            overrides = load_season_overrides(config_dir, season)
            gate = PhaseGate()
            detector_names = ["screen_mode", "map_hover", "map_icons", "map_pan", "map_legend"]
            if waypoint_config is not None:
                detector_names.append("teleport_dialog")
            detectors = deps.build_detectors(
                config_dir / "detectors", load_rois(config_dir / "rois.yaml"),
                hover_text_overrides(overrides, cadence=1),
                include=tuple(detector_names), text_engine=text,
                season=season, phase_gate=gate)
            updater = GameStateUpdater(detectors, load_health_config(config_dir, season))
            pin = None
            if args.stop_after != "read":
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
            survival = SurvivalReflex(commands, None, 0, None)
            stack.callback(survival.clear_expected_absence)
            skill = WhisperSelectSkill(commands, config, pan, survival,
                                       capture.latency_frames, allow_select=args.stop_after != "read",
                                       phase_gate=gate, log_stream=log)
            waypoint = None
            if waypoint_config is not None and town_config is not None:
                waypoint = WaypointTeleportSkill(
                    commands, waypoint_config, pan, town_config, survival, capture.latency_frames, pin,
                    stop_after_dialog=args.stop_after == "dialog", phase_gate=gate, log_stream=log)
            processor = RunnerProcessor(updater, detectors["map_hover"], skill, safe, args, pin, log, waypoint)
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
        if processor.waypoint is not None:
            print(f"waypoint_record={json.dumps(processor.waypoint.record)}", file=deps.stdout)
        print(f"A_presses={safe.a_presses} B_press={safe.b_presses} pin_visible_after_close="
              f"{json.dumps(processor.pin_reports)}", file=deps.stdout)
    return 0 if status in ("selected", "accepted_dry", "walk", "dialog_cancelled", "ready_to_travel") else 130 if status == "interrupted" else 4 if status == "map_not_open" else 5


if __name__ == "__main__":
    raise SystemExit(main())
