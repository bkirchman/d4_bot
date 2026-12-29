"""Run an unattended, bounded Whisper cycle."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from framework.contrib.config import load_layered_config
from framework.contrib.recording import FrameRecorder
from framework.interfaces import Action
from framework.loop import BotLoop
from framework.temporal import FrameHistory

from d4_bot.capture import load_hardware_config
from d4_bot.clear_config import load_clear_config
from d4_bot.combat.config import load_combat_config
from d4_bot.combat.loadout import load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors import load_rois, load_season_overrides
from d4_bot.detectors.minimap_pin import MinimapPinDetector
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.enemy import load_enemy_config
from d4_bot.health import load_health_config
from d4_bot.map_config import load_map_config
from d4_bot.map_pan_config import load_map_pan_config
from d4_bot.navigation_config import load_navigation_config, _validate_required_navigation_keys
from d4_bot.objective_tracker import ObjectiveTrackerReader
from d4_bot.planner import RulePlanner
from d4_bot.processors.clear import ClearProcessor
from d4_bot.processors.combat import CombatProcessor
from d4_bot.processors.map_favors import ReadFavorsSkill
from d4_bot.processors.navigation import NavigationProcessor
from d4_bot.processors.pursue import PursueMode
from d4_bot.processors.town_teleport import TeleportToTownSkill
from d4_bot.processors.travel import TravelProcessor
from d4_bot.processors.turnin import TurnInSkill
from d4_bot.processors.waypoint_teleport import WaypointTeleportSkill
from d4_bot.processors.whisper_loop import NEUTRAL, WhisperLoop
from d4_bot.processors.whisper_select import WhisperSelectSkill
from d4_bot.processors.whisper_travel import WhisperToWaypoint
from d4_bot.state import GameStateUpdater, diff
from d4_bot.survival import SurvivalReflex, load_survival_config
from d4_bot.town_config import load_town_config
from d4_bot.travel import load_travel_config
from d4_bot.turnin_config import load_turnin_config
from d4_bot.waypoint_teleport_config import load_waypoint_teleport_config
from d4_bot.whisper_select_config import load_whisper_select_config
from map_runner_setup import hover_text_overrides, open_capture_and_record
from run_map_pan import Dependencies, DeadlineExceeded, NeutralWatchdog, _seconds


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _positive_minutes(value: str) -> float:
    result = _seconds(value)
    if result <= 0 or not math.isfinite(result):
        raise argparse.ArgumentTypeError("must be positive finite minutes")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season")
    parser.add_argument("--config-dir", default=str(ROOT / "configs"))
    parser.add_argument("--max-cycles", type=_positive_int)
    parser.add_argument("--max-minutes", type=_positive_minutes)
    parser.add_argument("--max-consecutive-failures", type=_positive_int)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--record-max-frames", type=_positive_int, default=20000,
                        help="record every frame up to this limit (default: 20000); the loop continues")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--start-delay", type=_seconds, default=3.0)
    return parser.parse_args(argv)


class SafeOutput:
    def __init__(self, output, payloads, clock, deadline, max_move_ms):
        self.output, self.payloads, self.clock, self.deadline = output, tuple(payloads), clock, deadline
        self.max_move_ms = max_move_ms
        self.lock = threading.Lock()

    def execute(self, action: Action) -> None:
        with self.lock:
            payload = action.payload
            if payload == NEUTRAL:
                self.output.execute(action)
                return
            if self.clock() >= self.deadline:
                raise DeadlineExceeded()
            if not isinstance(payload, dict):
                raise ValueError(f"unsafe controller action: {payload!r}")
            if payload not in self.payloads:
                move_keys = {"move_x", "move_y", "move_duration"}
                movement = {key: payload[key] for key in move_keys if key in payload}
                remainder = {key: value for key, value in payload.items() if key not in move_keys}
                valid_move = (set(movement) == move_keys and
                              all(type(movement[key]) is int and -100 <= movement[key] <= 100
                                  for key in ("move_x", "move_y")) and
                              type(movement["move_duration"]) is int and
                              1 <= movement["move_duration"] <= self.max_move_ms)
                if not valid_move or (remainder and remainder not in self.payloads):
                    raise ValueError(f"unsafe controller action: {payload!r}")
            self.output.execute(action)


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    deps = deps or Dependencies()
    args = parse_args(argv)
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    settings = load_layered_config(config_dir / "whisper_loop.yaml")["whisper_loop"]
    if settings.get("planner") != "rule":
        raise ValueError("whisper_loop.planner must be 'rule'")
    max_cycles = args.max_cycles if args.max_cycles is not None else settings["max_cycles"]
    max_wall = args.max_minutes * 60 if args.max_minutes is not None else settings["max_wall_seconds"]
    max_failures = (args.max_consecutive_failures if args.max_consecutive_failures is not None
                    else settings["max_consecutive_failures"])
    directory = (args.record_dir or ROOT / "frames" / "whisper_loop_run").resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        print(f"REFUSING non-empty run directory: {directory}", file=deps.stdout)
        return 1
    if args.record:
        print(f"WARNING: a {max_wall / 60:g}-minute recording is large.", file=deps.stdout)
    buttons = load_buttons_config(config_dir / "buttons.yaml")
    commands = build_command_registry(buttons)
    payloads = [dict(commands.get(name)()) for name in buttons]
    close_payload = dict(commands.get("press_b")())
    if set(close_payload) != {"button_2", "button_2_duration"} or close_payload["button_2"] != 1:
        raise ValueError("press_b must be a B button press")
    health = load_health_config(config_dir, season)
    enemy = load_enemy_config(config_dir, season)
    survival_config = load_survival_config(config_dir, season)
    town = load_town_config(config_dir, season)
    favors = load_map_config(config_dir, season)
    turnin = load_turnin_config(config_dir, season)
    pan = load_map_pan_config(config_dir, season)
    select = load_whisper_select_config(config_dir, season)
    waypoint = load_waypoint_teleport_config(config_dir, season)
    navigation = load_navigation_config(config_dir, season)
    _validate_required_navigation_keys(navigation)
    travel = load_travel_config(config_dir, season)
    clear = load_clear_config(config_dir, season)
    combat = load_combat_config(config_dir, season)
    loadout = load_combat_loadout(combat.loadout_path, set(buttons))
    survival = SurvivalReflex(commands, loadout.potion.command if loadout.potion else None,
                              health.potion_cooldown_s, survival_config.left_world_seconds)
    rois = load_rois(config_dir / "rois.yaml")
    overrides = load_season_overrides(config_dir, season)
    detector_dir = config_dir / "detectors"
    updaters = {}
    for name, include in (
        ("town", ("screen_mode", "skill_bar_color")),
        ("favors", ("screen_mode", "grim_favors")),
        ("turnin", ("screen_mode", "skill_bar_color", "interact_label", "reward_dialog", "minimap_crow")
                   + (("grim_favors",) if turnin.favors_check else ())),
    ):
        detectors = deps.build_detectors(detector_dir, rois, overrides, include=include)
        if name == "turnin":
            turnin_detectors = detectors
        updaters[name] = GameStateUpdater(detectors, health)
    text = deps.build_text_engine()
    text.warmup()
    gate = PhaseGate()
    map_detectors = deps.build_detectors(
        detector_dir, rois, hover_text_overrides(overrides, cadence=1),
        include=("screen_mode", "map_hover", "map_icons", "map_pan", "map_legend", "teleport_dialog"),
        text_engine=text, season=season, phase_gate=gate)
    updaters["map"] = GameStateUpdater(map_detectors, health)
    field_detectors = deps.build_detectors(detector_dir, rois, overrides)
    field_detectors.update(deps.build_detectors(detector_dir, rois, overrides, include=("interact_prompt",)))
    field_detectors["objective_tracker"] = ObjectiveTrackerReader(config_dir, season, text)
    for name in ("whisper_silenced", "minimap_enemy_dots", "interact_prompt", *combat.detectors):
        if name not in field_detectors:
            raise ValueError(f"field detector not present: '{name}'")
    updaters["field"] = GameStateUpdater(field_detectors, health, enemy)
    template = Path(navigation["minimap_pin_template_path"])
    if not template.is_absolute():
        template = config_dir / template
    pin = MinimapPinDetector(navigation, template)
    max_move_ms = max(pan.burst_ms, navigation["burst_duration_ms"], turnin.walk.burst_ms,
                      turnin.walk.creep.burst_ms, turnin.walk.neutral_duration_ms,
                      combat.aim_move_duration_ms)
    deadline = deps.time() + args.start_delay + max_wall
    processor = None
    status = "interrupted"
    with ExitStack() as stack:
        try:
            output = deps.build_output(config_dir)
            stack.callback(output.close)
            safe = SafeOutput(output, payloads, deps.time, deadline, max_move_ms)
            watchdog = NeutralWatchdog(safe, deps.time, deadline)
            stack.callback(watchdog.close)
            stack.callback(lambda: safe.execute(Action(-1, deps.time(), dict(NEUTRAL))))
            def check_deadline():
                if deps.time() >= deadline:
                    raise DeadlineExceeded()
            capture, log, recorder = open_capture_and_record(
                stack, deps, config_dir, directory, "whisper_loop.jsonl", args.record,
                FrameRecorder, check_deadline, record_max_frames=args.record_max_frames,
                on_record_limit=lambda: print(
                    f"WARNING: recording reached --record-max-frames={args.record_max_frames}; "
                    "frame/action recording stops, the loop and stage logs continue.", file=deps.stdout))
            select_log = stack.enter_context((directory / "whisper_select.jsonl").open("a", encoding="utf-8"))
            clear_log = stack.enter_context((directory / "clear.jsonl").open("a", encoding="utf-8"))
            planner_log = stack.enter_context((directory / "planner.jsonl").open("a", encoding="utf-8"))
            latency = capture.latency_frames
            planner = RulePlanner()
            select_attempt = 0
            def make_select():
                nonlocal select_attempt
                select_attempt += 1
                select_log.write(json.dumps({"event": "select_attempt", "n": select_attempt}) + "\n")
                select_log.flush()
                map_detectors["map_hover"].text_enabled = True
                gate.active = True
                def make_survey():
                    return WhisperSelectSkill(commands, select, pan, survival, latency, allow_select=True,
                                              phase_gate=gate, log_stream=select_log,
                                              survey_stop_after_accepts=select.survey_stop_after_accepts,
                                              evidence_dir=directory / "evidence")
                def make_target(*, target):
                    return WhisperSelectSkill(commands, select, pan, survival, latency, allow_select=True,
                                              phase_gate=gate, log_stream=select_log, target=target)
                s = make_survey()
                w = WaypointTeleportSkill(commands, waypoint, pan, town, survival, latency, pin,
                                          phase_gate=gate, log_stream=select_log)
                return WhisperToWaypoint(s, w, hover=map_detectors["map_hover"], planner=planner,
                                         select_factory=make_target)
            def make_combat():
                return CombatProcessor(updater=None, state_differ=diff, commands=commands, loadout=loadout,
                                       config=combat, latency_frames=latency,
                                       potion_cooldown_seconds=health.potion_cooldown_s, run_opener=True,
                                       standalone_survival=False, left_world_seconds=survival_config.left_world_seconds,
                                       episodic=True)
            def make_travel():
                nav = NavigationProcessor(updater=None, state_differ=diff, commands=commands,
                                          latency_frames=latency, config=navigation)
                return TravelProcessor(None, nav, make_combat(), survival, travel, latency,
                                       stop_on_whisper_complete=True, silenced_confirm_reads=clear.silenced_confirm_reads,
                                       objective_fresh_seconds=clear.objective_fresh_seconds, log_stream=clear_log)
            def make_clear(seed_bearing=None):
                pursue = PursueMode(commands, latency, {**navigation, **clear.navigation_overrides}, clear.pursue_stop_radius_px,
                                    stall_exclusion_seconds=clear.stall_exclusion_seconds,
                                    stall_exclusion_degrees=clear.stall_exclusion_degrees,
                                    max_wall_exclusions=clear.max_wall_exclusions, log_stream=clear_log)
                arbiter = TravelProcessor(None, pursue, make_combat(), survival, clear.travel, latency)
                return ClearProcessor(None, arbiter, clear, log_stream=clear_log, seed_bearing=seed_bearing,
                                      latency_frames=latency, loop_margin_frames=pan.loop_margin_frames)
            factories = {
                "TOWN": lambda: TeleportToTownSkill(commands, town, survival, latency),
                "FAVORS": lambda: ReadFavorsSkill(commands, favors, survival, latency,
                                                  keep_open_below=settings["turnin_favors"]),
                "TURN_IN": lambda: TurnInSkill(commands, turnin, town, survival, latency, pan.loop_margin_frames,
                                                getattr(turnin_detectors["minimap_crow"], "reset", None)),
                "SELECT": make_select, "TRAVEL": make_travel, "CLEAR": make_clear,
            }
            processor = WhisperLoop(updaters, factories, survival, close_payload, latency_frames=latency,
                                    loop_margin_frames=pan.loop_margin_frames, max_cycles=max_cycles,
                                    max_wall_seconds=max_wall, max_consecutive_failures=max_failures,
                                    no_whisper_wait_seconds=settings["no_whisper_wait_seconds"],
                                    unread_retry_seconds=settings["unread_retry_seconds"],
                                    pin_lost_restart=settings.get("pin_lost_restart", True),
                                    max_consecutive_pin_lost=settings.get("max_consecutive_pin_lost", 5),
                                    max_resumes_per_cycle=settings.get("max_resumes_per_cycle", 2),
                                    max_town_attempts=settings["max_town_attempts"],
                                    max_unread_retries=settings["max_unread_retries"],
                                    turnin_favors=settings["turnin_favors"],
                                    seed_walk_enabled=clear.seed_walk_enabled,
                                    silenced_confirm_reads=clear.silenced_confirm_reads,
                                    objective_fresh_seconds=clear.objective_fresh_seconds,
                                    select_failure_wait_seconds=settings["select_failure_wait_seconds"],
                                    world_return_seconds=settings["world_return_seconds"],
                                    world_return_timeout_seconds=settings["world_return_timeout_seconds"],
                                    clear_log_stream=clear_log,
                                    planner=planner,
                                    planner_log_stream=planner_log,
                                    log_stream=log)
            loop = BotLoop(capture, safe, processor, FrameHistory(capacity=max(travel.history_capacity,
                                                                            clear.travel.history_capacity)),
                           clock=deps.time)
            stack.callback(loop.stop)
            if args.start_delay:
                import time
                time.sleep(args.start_delay)
            loop.start()
            while processor.outcome is None:
                check_deadline()
                frame, action = loop.step()
                if recorder is not None:
                    recorder.record(frame, action)
                if args.verbose and action is not None:
                    print(f"[f={frame.frame_id}] ACTION {action.payload}", file=deps.stdout)
            status = processor.outcome
        except DeadlineExceeded:
            status = "max_wall_seconds"
            if processor is not None:
                processor.stop(status)
        except KeyboardInterrupt:
            status = "interrupted"
            if processor is not None:
                processor.stop(status)
    print(f"WHISPER_LOOP outcome={status} cycles_completed={processor.cycles_completed if processor else 0} "
          f"failures={processor.failures if processor else 0} turnins={processor.turnins if processor else 0} "
          f"elapsed_s={processor.elapsed_s if processor else 0:.3f}", file=deps.stdout)
    if processor is not None:
        for number, record in enumerate(processor.records, 1):
            print(f"cycle={number} {json.dumps(record, sort_keys=True)}", file=deps.stdout)
    return 0 if status == "max_cycles" else 130 if status == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
