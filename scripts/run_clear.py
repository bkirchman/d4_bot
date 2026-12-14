"""Run red-target pursuit with episodic combat until whisper completion."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Sequence, TextIO

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.recording import FrameRecorder
from framework.contrib.text import EasyOcrEngine
from framework.interfaces import StampedFrame
from framework.loop import BotLoop
from framework.temporal import FrameHistory

from d4_bot.capture import load_hardware_config
from d4_bot.clear_config import load_clear_config
from d4_bot.combat.config import load_combat_config
from d4_bot.combat.loadout import load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors import load_rois, load_season_overrides
from d4_bot.enemy import load_enemy_config
from d4_bot.health import load_health_config
from d4_bot.navigation_config import load_navigation_config, _validate_required_navigation_keys
from d4_bot.objective_tracker import ObjectiveTrackerReader
from d4_bot.processors.clear import ClearProcessor
from d4_bot.processors.combat import CombatProcessor
from d4_bot.processors.pursue import PursueMode
from d4_bot.processors.travel import TravelProcessor
from d4_bot.state import GameState, GameStateUpdater, diff
from d4_bot.survival import SurvivalReflex, load_survival_config
from run_travel import (
    Dependencies, DryRunOutput, DEFAULT_START_DELAY_SECONDS, VERBOSE_STATE_INTERVAL_TICKS,
    AnomalyRecorder, MinimapSampler, _close_device, _command_name, _countdown, _engagement_flags, _engagement_text,
    _non_negative_seconds, _sustain_duration,
)


EXIT_CODES = {
    "whisper_complete": 0, "no_targets": 6, "stuck_unrecoverable": 2, "travel_timeout": 2,
    "combat_timeouts_exceeded": 2, "character_dead": 3, "left_world": 4,
    "mounted_at_start": 5, "interrupted": 130,
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clear a whisper with red-target pursuit")
    parser.add_argument("--season", default=None)
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs"))
    parser.add_argument("--skip-opener", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--start-delay", type=_non_negative_seconds, default=DEFAULT_START_DELAY_SECONDS)
    return parser.parse_args(argv)


def _event(handle: TextIO | None, frame: StampedFrame, event: str, *,
           state: GameState | None = None, **details: Any) -> None:
    if handle is not None:
        record = {"frame_id": frame.frame_id, "timestamp": frame.timestamp, "event": event, **details}
        if event in ("action", "mode"):
            record.update(_engagement_flags(state))
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    deps = deps if deps is not None else Dependencies()
    args = parse_args(argv)
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    clear_config = load_clear_config(config_dir, season)
    navigation_config = load_navigation_config(config_dir, season)
    _validate_required_navigation_keys(navigation_config)
    navigation_config = {**navigation_config, **clear_config.navigation_overrides}
    combat_config = load_combat_config(config_dir, season)
    survival_config = load_survival_config(config_dir, season)
    health_config = load_health_config(config_dir, season)
    enemy_config = load_enemy_config(config_dir, season)
    buttons = load_buttons_config(config_dir / "buttons.yaml")
    commands = build_command_registry(buttons)
    loadout = load_combat_loadout(combat_config.loadout_path, set(buttons))
    payloads = {name: dict(commands.get(name)()) for name in buttons}
    duration_ms = _sustain_duration(loadout, payloads)
    record_dir = (args.record_dir.resolve() if args.record_dir is not None
                  else (REPO_ROOT / clear_config.record_output_dir).resolve())
    if args.record and record_dir.exists() and (not record_dir.is_dir() or any(record_dir.iterdir())):
        print(f"REFUSING recording: directory must be empty: {record_dir}", file=deps.stdout)
        return 1
    rois = load_rois(config_dir / "rois.yaml")
    overrides = load_season_overrides(config_dir, season)
    detectors = deps.build_detectors(config_dir / "detectors", rois, overrides)
    detectors.update(deps.build_detectors(config_dir / "detectors", rois, overrides, include=("interact_prompt",)))
    for name in ("whisper_silenced", "minimap_enemy_dots", "interact_prompt", *combat_config.detectors):
        if name not in detectors:
            raise ValueError(f"clear detector not present: '{name}'")
    text = EasyOcrEngine()
    text.warmup()
    detectors["objective_tracker"] = ObjectiveTrackerReader(config_dir, season, text)
    updater = GameStateUpdater(detectors, health_config, enemy_config)
    with ExitStack() as cleanup:
        record_dir.mkdir(parents=True, exist_ok=True)
        clear_log = cleanup.enter_context((record_dir / "clear.jsonl").open("a", encoding="utf-8"))
        events = None
        if args.record:
            record_dir.mkdir(parents=True, exist_ok=True)
            events = cleanup.enter_context((record_dir / "clear_events.jsonl").open("x", encoding="utf-8"))
        first_frame = StampedFrame(-1, 0.0, None)
        processor = None
        pursue = None
        travel = None
        first_timestamp = None
        last_frame = first_frame
        anomaly = AnomalyRecorder(record_dir, rois["minimap"], deps.stdout) if args.record else None
        sampler = (MinimapSampler(record_dir, rois["minimap"], events, deps.stdout,
                                  combat_config.minimap_sample_ticks, combat_config.minimap_sample_cap)
                   if events is not None else None)
        try:
            capture, first_frame = deps.build_capture(config_dir)
            last_frame = first_frame
            cleanup.callback(_close_device, capture)
            output = DryRunOutput(payloads, deps.stdout) if args.dry_run else deps.build_output(config_dir)
            cleanup.callback(_close_device, output)
            pursue = PursueMode(
                commands, capture.latency_frames, navigation_config, clear_config.pursue_stop_radius_px,
                stall_exclusion_seconds=clear_config.stall_exclusion_seconds,
                stall_exclusion_degrees=clear_config.stall_exclusion_degrees,
                max_wall_exclusions=clear_config.max_wall_exclusions,
                log_stream=clear_log,
            )
            combat = CombatProcessor(
                updater=None, state_differ=diff, commands=commands, loadout=loadout, config=combat_config,
                latency_frames=capture.latency_frames, potion_cooldown_seconds=health_config.potion_cooldown_s,
                run_opener=not args.skip_opener, standalone_survival=False,
                left_world_seconds=survival_config.left_world_seconds, episodic=True,
            )
            survival = SurvivalReflex(
                commands, loadout.potion.command if loadout.potion is not None else None,
                health_config.potion_cooldown_s, survival_config.left_world_seconds,
            )
            travel = TravelProcessor(None, pursue, combat, survival, clear_config.travel, capture.latency_frames)
            processor = ClearProcessor(updater, travel, clear_config, log_stream=clear_log)
            history = FrameHistory(capacity=clear_config.travel.history_capacity)
            recorder = FrameRecorder(output_dir=record_dir) if args.record else None
            if recorder is not None:
                cleanup.callback(recorder.close)
            loop = BotLoop(capture=capture, output=output, processor=processor, history=history, clock=deps.time)
            cleanup.callback(loop.stop)
            print(f"run_clear: season={season} latency_frames={capture.latency_frames}", file=deps.stdout)
            _countdown(args.start_delay, deps)
            loop.start()
            previous_mode = travel.mode
            while not processor.is_terminal:
                previous_bursts = pursue.bursts_sent
                frame, action = loop.step()
                last_frame = frame
                if first_timestamp is None:
                    first_timestamp = frame.timestamp
                if travel.mode != previous_mode:
                    print(f"[f={frame.frame_id}] MODE {previous_mode.name} -> {travel.mode.name} reason={travel.last_switch_reason}", file=deps.stdout)
                    _event(events, frame, "mode", from_mode=previous_mode.value, to_mode=travel.mode.value,
                           reason=travel.last_switch_reason, state=processor.latest_state)
                    if travel.last_switch_reason == "episode_stalled":
                        _event(events, frame, "stall", kind=combat.last_stall_kind, bearing=combat.last_stall_bearing)
                if action is not None:
                    command = _command_name(action.payload, payloads)
                    potion = loadout.potion is not None and command == loadout.potion.command
                    print(f"[f={frame.frame_id}] CAST {command if command is not None else str(action.payload)}{' POTION' if potion else ''}", file=deps.stdout)
                    if args.verbose:
                        print(f"[f={frame.frame_id}] ACTION {command} {action.payload}", file=deps.stdout)
                    _event(events, frame, "action", command=command, payload=action.payload,
                           state=processor.latest_state)
                if pursue.bursts_sent != previous_bursts:
                    _event(events, frame, "pursue", bearing=pursue.last_bearing)
                if args.verbose and processor.counters.ticks % VERBOSE_STATE_INTERVAL_TICKS == 0:
                    state = processor.latest_state
                    assert state is not None
                    dots = state.minimap_enemy_dots
                    red = dots.by_band.get("red") if dots is not None else None
                    nearest = red.nearest_cluster if red is not None else None
                    near = f"{nearest.distance:.1f}" if nearest is not None else "None"
                    print(f"[f={frame.frame_id}] mode={travel.mode.name} red_n={red.dots_total if red else None} "
                          f"red_near={near} pursuing={pursue.pursuing} last_bearing={pursue.last_bearing} "
                          f"stuck_events={pursue.stuck_event_count} screen_mode={state.screen_mode} "
                          f"{_engagement_text(state)}", file=deps.stdout)
                if anomaly is not None:
                    anomaly.observe(frame, processor.latest_state, travel.counters.episodes)
                if sampler is not None:
                    sampler.observe(frame, processor.latest_state, travel.mode.value)
                if recorder is not None:
                    recorder.record(frame, action)
                previous_mode = travel.mode
            status = processor.status
        except KeyboardInterrupt:
            status = "interrupted"
            print("KeyboardInterrupt: clear interrupted", file=deps.stdout)
            if duration_ms is not None:
                print(f"Sustain self-releases within {duration_ms} ms without further refreshes.", file=deps.stdout)
        elapsed = last_frame.timestamp - first_timestamp if first_timestamp is not None else 0.0
        _event(events, last_frame, "terminal", status=status)
        travel_counts = travel.counters if travel is not None else None
        clear_counts = processor.counters if processor is not None else None
        print(
            f"CLEAR outcome={status} elapsed_s={elapsed:.3f} "
            f"episodes={travel_counts.episodes if travel_counts else 0} "
            f"engagements={travel_counts.engagements if travel_counts else 0} "
            f"pursue_bursts={pursue.bursts_sent if pursue else 0} "
            f"pursuing_ticks={pursue.pursuing_ticks if pursue else 0} "
            f"red_seen_ticks={clear_counts.red_seen_ticks if clear_counts else 0} "
            f"ticks={clear_counts.ticks if clear_counts else 0} "
            f"stuck_events={pursue.stuck_event_count if pursue else 0} "
            f"potions_used={travel_counts.potions_used if travel_counts else 0} "
            f"anomaly_snapshots={anomaly.snapshots if anomaly else 0} "
            f"anomaly_failures={anomaly.failures if anomaly else 0} "
            f"stalls={travel_counts.stalls if travel_counts else 0} "
            f"bar_stalls={combat.bar_stalls if travel is not None else 0} "
            f"far_dot_stalls={combat.far_dot_stalls if travel is not None else 0} "
            f"static_stalls={combat.static_stalls if travel is not None else 0} "
            f"pursuit_exclusions={pursue.pursuit_exclusions if pursue else 0} "
            f"minimap_samples={sampler.samples if sampler else 0} "
            f"minimap_sample_failures={sampler.failures if sampler else 0}", file=deps.stdout,
        )
    if status not in EXIT_CODES:
        print(f"unknown clear status: {status}", file=deps.stdout)
        return 1
    return EXIT_CODES[status]


if __name__ == "__main__":
    raise SystemExit(main())
