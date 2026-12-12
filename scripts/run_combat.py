"""Run parked combat; timed sustain self-releases when the loop stops refreshing."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time as timing
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TextIO

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.recording import FrameRecorder
from framework.interfaces import Action, CaptureSource, OutputDevice, StampedFrame
from framework.loop import BotLoop
from framework.temporal import FrameHistory

from d4_bot.capture import build_capture, build_output, load_hardware_config
from d4_bot.combat.config import CombatConfig, load_combat_config
from d4_bot.combat.loadout import CombatLoadout, load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors import build_detectors, load_rois, load_season_overrides
from d4_bot.enemy import load_enemy_config
from d4_bot.health import load_health_config
from d4_bot.processors.combat import CombatProcessor, CombatState
from d4_bot.state import GameStateUpdater, diff
from d4_bot.survival import load_survival_config


DEFAULT_START_DELAY_SECONDS = 3.0
COUNTDOWN_STEP_SECONDS = 1.0
VERBOSE_STATE_INTERVAL_TICKS = 30
EXIT_CODES = {
    "combat_clear": 0,
    "max_engagements": 0,
    "combat_timeout": 2,
    "character_dead": 3,
    "left_world": 4,
    "interrupted": 130,
}


@dataclass(frozen=True)
class Dependencies:
    build_capture: Callable[[Path], tuple[CaptureSource, StampedFrame]] = build_capture
    build_output: Callable[[Path], OutputDevice] = build_output
    build_detectors: Callable[..., dict[str, object]] = build_detectors
    time: Callable[[], float] = timing.monotonic
    sleep: Callable[[float], None] = timing.sleep
    stdout: TextIO = field(default_factory=lambda: sys.stdout)


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer at least 1") from exc
    if result < 1:
        raise argparse.ArgumentTypeError("must be an integer at least 1")
    return result


def _non_negative_seconds(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be finite seconds >= 0") from exc
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be finite seconds >= 0")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M1 parked combat with self-releasing sustain")
    parser.add_argument("--season", default=None, help="Season folder (defaults to hardware.yaml active_season)")
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs"), help="Path to config directory")
    parser.add_argument("--max-engagements", type=_positive_int, help="Override the engagement limit (integer >= 1)")
    parser.add_argument("--skip-opener", action="store_true", help="Skip the opener when already in demon form")
    parser.add_argument("--dry-run", action="store_true", help="Print actions instead of constructing UDP output")
    parser.add_argument("--record", action="store_true", help="Record frames, actions and combat events")
    parser.add_argument("--record-dir", type=Path, help="Empty recording directory (default from combat config)")
    parser.add_argument("--verbose", action="store_true", help="Print every action and throttled state diagnostics")
    parser.add_argument(
        "--start-delay", type=_non_negative_seconds, default=DEFAULT_START_DELAY_SECONDS,
        help="Countdown seconds before starting (default: 3.0; 0 disables)",
    )
    return parser.parse_args(argv)


def _command_name(payload: Any, payloads: Mapping[str, dict[str, Any]]) -> str | None:
    return next((name for name, expected in payloads.items() if payload == expected), None)


class DryRunOutput(OutputDevice):
    def __init__(self, payloads: Mapping[str, dict[str, Any]], stdout: TextIO) -> None:
        self._payloads = payloads
        self._stdout = stdout

    def execute(self, action: Action) -> None:
        name = _command_name(action.payload, self._payloads)
        label = name if name is not None else str(action.payload)
        print(f"DRY-RUN f={action.frame_id} {label} {action.payload}", file=self._stdout)

    def close(self) -> None:
        pass


def _close_device(device: CaptureSource | OutputDevice) -> None:
    close = getattr(device, "close", None)
    if not callable(close):
        raise TypeError(f"{type(device).__name__} must provide close()")
    close()


def _sustain_duration(loadout: CombatLoadout, payloads: Mapping[str, dict[str, Any]]) -> int | None:
    if loadout.sustain is None:
        return None
    durations = [
        value for key, value in payloads[loadout.sustain.command].items() if key.endswith("_duration")
    ]
    if (
        len(durations) != 1 or isinstance(durations[0], bool)
        or not isinstance(durations[0], int) or durations[0] <= 0
    ):
        raise ValueError(f"sustain command '{loadout.sustain.command}' must have a positive integer press duration")
    return durations[0]


def _preflight(
    season: str, capture: CaptureSource, loadout: CombatLoadout, config: CombatConfig,
    duration_ms: int | None, detectors: Mapping[str, object], stdout: TextIO,
    left_world_seconds: float,
) -> None:
    if not math.isfinite(capture.fps) or capture.fps <= 0:
        raise ValueError("capture fps must be finite and positive")
    sustain = loadout.sustain
    potion = loadout.potion
    print(
        f"run_combat: season={season} latency_frames={capture.latency_frames} loadout={loadout.name}",
        file=stdout,
    )
    print(
        f"opener={list(loadout.opener)} engage={list(loadout.engage)} "
        f"sustain={sustain.command if sustain else None} potion={potion.command if potion else None}",
        file=stdout,
    )
    if sustain is not None:
        refresh_ms = sustain.refresh_ticks / capture.fps * 1000.0
        print(f"sustain press duration={duration_ms} ms refresh period={refresh_ms:g} ms", file=stdout)
    print(
        f"opener_settle_seconds={config.opener_settle_seconds:g} idle_clear_seconds={config.idle_clear_seconds:g} "
        f"engagement_timeout_seconds={config.engagement_timeout_seconds:g} "
        f"kill_verify_extra_ticks={config.kill_verify_extra_ticks} max_engagements={config.max_engagements} "
        f"left_world_seconds={left_world_seconds:g}",
        file=stdout,
    )
    print(f"detectors={list(detectors)}", file=stdout)


def _countdown(seconds: float, deps: Dependencies) -> None:
    deadline = deps.time() + seconds
    while seconds > 0:
        print(f"Starting in {seconds:.1f}s...", file=deps.stdout, flush=True)
        deps.sleep(min(seconds, COUNTDOWN_STEP_SECONDS))
        seconds = deadline - deps.time()


def _event(
    handle: TextIO | None, frame: StampedFrame, processor: CombatProcessor | None,
    event: str, **details: Any,
) -> None:
    if handle is None:
        return
    state = processor.latest_state if processor is not None else None
    record = {
        "frame_id": frame.frame_id,
        "timestamp": frame.timestamp,
        "combat_state": processor.combat_state.value if processor is not None else CombatState.START.value,
        "event": event,
        "enemy_present": state.enemy_present if state is not None else None,
        "enemy_nearby": state.enemy_nearby if state is not None else None,
        "dots_in_radius": state.minimap_enemy_dots.dots_in_radius if state is not None and state.minimap_enemy_dots else None,
        "diagnostic_counts": state.minimap_enemy_dots.diagnostic_counts if state is not None and state.minimap_enemy_dots else None,
        "target_bar_present": state.target_bar_present if state is not None else None,
        "health_low": state.health_low if state is not None else None,
        "screen_mode": state.screen_mode if state is not None else None,
        **details,
    }
    handle.write(json.dumps(record) + "\n")
    handle.flush()


def _decorate_action_for_recording(action: Action | None, processor: CombatProcessor) -> Action | None:
    if action is None:
        return None
    return Action(
        frame_id=action.frame_id, timestamp=action.timestamp,
        payload={**action.payload, "__combat_state": processor.combat_state.value},
    )


def _report_interrupt(duration_ms: int | None, stdout: TextIO) -> None:
    print("KeyboardInterrupt: combat interrupted", file=stdout)
    if duration_ms is not None:
        print(f"Sustain self-releases within {duration_ms} ms without further refreshes.", file=stdout)


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    deps = deps if deps is not None else Dependencies()
    args = parse_args(argv)
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    config = load_combat_config(config_dir, season)
    survival_config = load_survival_config(config_dir, season)
    if args.max_engagements is not None:
        config = replace(config, max_engagements=args.max_engagements)
    buttons = load_buttons_config(config_dir / "buttons.yaml")
    commands = build_command_registry(buttons)
    loadout = load_combat_loadout(config.loadout_path, set(buttons))
    payloads = {name: dict(commands.get(name)()) for name in buttons}
    duration_ms = _sustain_duration(loadout, payloads)
    record_dir = (
        args.record_dir.resolve() if args.record_dir is not None
        else (REPO_ROOT / config.record_output_dir).resolve()
    )
    if args.record and record_dir.exists() and (not record_dir.is_dir() or any(record_dir.iterdir())):
        print(f"REFUSING recording: directory must be empty: {record_dir}", file=deps.stdout)
        return 1

    rois = load_rois(config_dir / "rois.yaml")
    season_overrides = load_season_overrides(config_dir, season)
    detectors = deps.build_detectors(config_dir / "detectors", rois, season_overrides, include=config.detectors)
    health_config = load_health_config(config_dir, season)
    updater = GameStateUpdater(detectors, health_config, load_enemy_config(config_dir, season))

    with ExitStack() as cleanup:
        events: TextIO | None = None
        if args.record:
            record_dir.mkdir(parents=True, exist_ok=True)
            events = cleanup.enter_context((record_dir / "combat_events.jsonl").open("x", encoding="utf-8"))
        first_frame = StampedFrame(frame_id=-1, timestamp=0.0, frame=None)
        processor: CombatProcessor | None = None
        try:
            capture, first_frame = deps.build_capture(config_dir)
            cleanup.callback(_close_device, capture)
            output = DryRunOutput(payloads, deps.stdout) if args.dry_run else deps.build_output(config_dir)
            cleanup.callback(_close_device, output)
            processor = CombatProcessor(
                updater=updater, state_differ=diff, commands=commands, loadout=loadout, config=config,
                latency_frames=capture.latency_frames, potion_cooldown_seconds=health_config.potion_cooldown_s,
                run_opener=not args.skip_opener,
                left_world_seconds=survival_config.left_world_seconds,
            )
            history = FrameHistory(capacity=config.history_capacity)
            recorder = FrameRecorder(output_dir=record_dir) if args.record else None
            if recorder is not None:
                cleanup.callback(recorder.close)
            loop = BotLoop(capture=capture, output=output, processor=processor, history=history, clock=deps.time)
            cleanup.callback(loop.stop)
        except KeyboardInterrupt:
            _report_interrupt(duration_ms, deps.stdout)
            _event(events, first_frame, processor, "terminal", status="interrupted")
            print(
                "TERMINAL status=interrupted engagements=0 potions_used=0 sustains_sent=0 rotation_casts=0 "
                "engage_casts=0 openers_sent=0 ticks=0 elapsed_s=0.000 fps=None",
                file=deps.stdout,
            )
            return EXIT_CODES["interrupted"]
        assert processor is not None
        previous_state = processor.combat_state
        completed_engagements = 0
        engagement_sustains = 0
        first_timestamp: float | None = None
        last_frame = first_frame
        try:
            _preflight(
                season, capture, loadout, config, duration_ms, detectors, deps.stdout,
                survival_config.left_world_seconds,
            )
            if recorder is not None:
                print(f"recording enabled: output_dir={record_dir}", file=deps.stdout)
            _countdown(args.start_delay, deps)
            loop.start()
            while not processor.is_terminal:
                frame, action = loop.step()
                last_frame = frame
                if first_timestamp is None:
                    first_timestamp = frame.timestamp
                current_state = processor.combat_state
                if current_state != previous_state:
                    print(f"[f={frame.frame_id}] state: {previous_state.name} -> {current_state.name}", file=deps.stdout)
                    _event(events, frame, processor, "transition", from_state=previous_state.value)
                if action is not None:
                    command = _command_name(action.payload, payloads)
                    label = command if command is not None else str(action.payload)
                    if loadout.sustain is not None and command == loadout.sustain.command:
                        engagement_sustains += 1
                    else:
                        potion_label = " POTION" if loadout.potion and command == loadout.potion.command else ""
                        print(f"[f={frame.frame_id}] CAST {label}{potion_label}", file=deps.stdout)
                    if args.verbose:
                        print(f"[f={frame.frame_id}] ACTION {label} {action.payload}", file=deps.stdout)
                    _event(events, frame, processor, "action", command=command, payload=action.payload)
                if processor.counters.engagements != completed_engagements or (
                    processor.is_terminal and previous_state in (CombatState.ATTACKING, CombatState.KILL_VERIFY)
                ):
                    print(f"[f={frame.frame_id}] sustain refresh x{engagement_sustains}", file=deps.stdout)
                    engagement_sustains = 0
                    completed_engagements = processor.counters.engagements
                if args.verbose and processor.counters.ticks % VERBOSE_STATE_INTERVAL_TICKS == 0:
                    state = processor.latest_state
                    assert state is not None
                    nearest = state.minimap_enemy_dots.nearest_cluster if state.minimap_enemy_dots else None
                    nearest_text = (
                        f"{nearest.dx:.1f},{nearest.dy:.1f},{nearest.distance:.1f},{nearest.est_count}"
                        if nearest is not None else "None"
                    )
                    band_text = " ".join(
                        f"{name}_n={summary.dots_total} "
                        f"{name}_near={f'{summary.nearest_cluster.distance:.1f}' if summary.nearest_cluster else 'None'}"
                        for name, summary in state.minimap_enemy_dots.by_band.items()
                    ) if state.minimap_enemy_dots else ""
                    print(
                        f"[f={frame.frame_id}] state={current_state.name} enemy_present={state.enemy_present} "
                        f"enemy_nearby={state.enemy_nearby} "
                        f"dots_in_radius={state.minimap_enemy_dots.dots_in_radius if state.minimap_enemy_dots else None} "
                        f"diagnostic_counts={state.minimap_enemy_dots.diagnostic_counts if state.minimap_enemy_dots else None} "
                        f"est_in_radius={state.minimap_enemy_dots.est_in_radius if state.minimap_enemy_dots else None} "
                        f"nearest={nearest_text} "
                        f"{band_text + ' ' if band_text else ''}"
                        f"target_bar_present={state.target_bar_present} health_low={state.health_low} "
                        f"screen_mode={state.screen_mode}", file=deps.stdout,
                    )
                if recorder is not None:
                    recorder.record(frame, _decorate_action_for_recording(action, processor))
                previous_state = current_state
            status = processor.status
        except KeyboardInterrupt:
            status = "interrupted"
            _report_interrupt(duration_ms, deps.stdout)
            latest = processor.latest_state
            if latest is not None:
                last_frame = StampedFrame(latest.frame_id, latest.timestamp, None)
                if first_timestamp is None:
                    first_timestamp = latest.timestamp
            if engagement_sustains or processor.combat_state in (CombatState.ATTACKING, CombatState.KILL_VERIFY):
                print(f"[f={last_frame.frame_id}] sustain refresh x{engagement_sustains}", file=deps.stdout)

        counters = processor.counters
        elapsed = last_frame.timestamp - first_timestamp if first_timestamp is not None else 0.0
        _event(events, last_frame, processor, "terminal", status=status)
        print(
            f"TERMINAL status={status} engagements={counters.engagements} potions_used={counters.potions_used} "
            f"sustains_sent={counters.sustains_sent} rotation_casts={counters.rotation_casts} aims_sent={counters.aims_sent} engage_casts={counters.engage_casts} "
            f"openers_sent={counters.openers_sent} ticks={counters.ticks} elapsed_s={elapsed:.3f} "
            f"fps={loop.achieved_fps}", file=deps.stdout,
        )
    return EXIT_CODES[status]


if __name__ == "__main__":
    raise SystemExit(main())
