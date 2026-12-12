"""Run the live travel arbiter: navigation with episodic combat on the way."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time as timing
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TextIO

import cv2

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
from d4_bot.navigation_config import load_navigation_config, _validate_required_navigation_keys
from d4_bot.processors.combat import CombatProcessor
from d4_bot.processors.navigation import NavigationProcessor
from d4_bot.processors.travel import TravelProcessor
from d4_bot.state import GameState, GameStateUpdater, diff
from d4_bot.survival import SurvivalReflex, load_survival_config
from d4_bot.travel import TravelConfig, load_travel_config


DEFAULT_START_DELAY_SECONDS = 3.0
COUNTDOWN_STEP_SECONDS = 1.0
VERBOSE_STATE_INTERVAL_TICKS = 30
ANOMALY_TICKS = 10
MAX_ANOMALY_SNAPSHOTS = 5
EXIT_CODES = {
    "arrived": 0,
    "guide_lost": 2,
    "pin_not_reached": 2,
    "stuck_unrecoverable": 2,
    "travel_timeout": 2,
    "combat_timeouts_exceeded": 2,
    "character_dead": 3,
    "left_world": 4,
    "mounted_at_start": 5,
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


def _non_negative_seconds(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be finite seconds >= 0") from exc
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be finite seconds >= 0")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M2 live travel control path")
    parser.add_argument("--season", default=None, help="Season folder (defaults to hardware.yaml active_season)")
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs"), help="Path to config directory")
    parser.add_argument("--skip-opener", action="store_true", help="Skip combat opener")
    parser.add_argument("--dry-run", action="store_true", help="Print actions instead of constructing UDP output")
    parser.add_argument("--record", action="store_true", help="Record frames, actions and travel events")
    parser.add_argument("--record-dir", type=Path, help="Empty recording directory (default from travel config)")
    parser.add_argument("--verbose", action="store_true", help="Print every action and throttled state diagnostics")
    parser.add_argument("--start-delay", type=_non_negative_seconds, default=DEFAULT_START_DELAY_SECONDS,
                        help="Countdown seconds before starting (default: 3.0; 0 disables)")
    return parser.parse_args(argv)


class DryRunOutput(OutputDevice):
    def __init__(self, payloads: Mapping[str, dict[str, Any]], stdout: TextIO) -> None:
        self._payloads = payloads
        self._stdout = stdout

    def execute(self, action: Action) -> None:
        name = next((key for key, payload in self._payloads.items() if payload == action.payload), None)
        print(f"DRY-RUN f={action.frame_id} {name if name is not None else str(action.payload)} {action.payload}", file=self._stdout)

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
    durations = [value for key, value in payloads[loadout.sustain.command].items() if key.endswith("_duration")]
    if len(durations) != 1 or isinstance(durations[0], bool) or not isinstance(durations[0], int) or durations[0] <= 0:
        raise ValueError(f"sustain command '{loadout.sustain.command}' must have a positive integer press duration")
    return durations[0]


def _countdown(seconds: float, deps: Dependencies) -> None:
    deadline = deps.time() + seconds
    while seconds > 0:
        print(f"Starting in {seconds:.1f}s...", file=deps.stdout, flush=True)
        deps.sleep(min(seconds, COUNTDOWN_STEP_SECONDS))
        seconds = deadline - deps.time()


def _engagement_flags(state: GameState | None) -> dict[str, bool | int | None]:
    dots = state.minimap_enemy_dots if state is not None else None
    return {
        "target_bar_present": state.target_bar_present if state is not None else None,
        "enemy_present": state.enemy_present if state is not None else None,
        "enemy_nearby": state.enemy_nearby if state is not None else None,
        "dots_in_radius": dots.dots_in_radius if dots is not None else None,
    }


def _engagement_text(state: GameState) -> str:
    flags = _engagement_flags(state)
    bar = flags["target_bar_present"]
    return (
        f"bar={int(bar) if bar is not None else None} present={int(state.enemy_present)} "
        f"nearby={int(state.enemy_nearby)} in_radius={flags['dots_in_radius']}"
    )


class AnomalyRecorder:
    def __init__(self, record_dir: Path, roi: tuple[int, int, int, int], stdout: TextIO) -> None:
        self._directory = record_dir / "anomaly"
        self._roi = roi
        self._stdout = stdout
        self._consecutive = 0
        self._episode: int | None = None
        self._attempted = False
        self.snapshots = 0
        self.failures = 0

    def observe(self, frame: StampedFrame, state: GameState | None, episode: int) -> None:
        if episode != self._episode:
            self._episode = episode
            self._attempted = False
        flags = _engagement_flags(state)
        if state is None or not state.enemy_engaged or state.target_bar_present is True or flags["dots_in_radius"] != 0:
            self._consecutive = 0
            return
        self._consecutive += 1
        if self._consecutive < ANOMALY_TICKS or self._attempted or self.snapshots >= MAX_ANOMALY_SNAPSHOTS:
            return
        self._attempted = True
        image_path = self._directory / f"frame_{frame.frame_id}_minimap.png"
        flags_path = self._directory / f"frame_{frame.frame_id}_flags.json"
        try:
            x, y, width, height = self._roi
            image = frame.frame
            if x < 0 or y < 0 or width <= 0 or height <= 0 or y + height > image.shape[0] or x + width > image.shape[1]:
                raise OSError("minimap ROI does not fit the frame")
            ok, encoded = cv2.imencode(".png", image[y:y + height, x:x + width])
            if not ok:
                raise OSError("PNG encoding failed")
            self._directory.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(encoded.tobytes())
            flags_path.write_text(json.dumps({
                "frame_id": frame.frame_id,
                "timestamp": frame.timestamp,
                **flags,
                "minimap_enemy_dots": asdict(state.minimap_enemy_dots) if state.minimap_enemy_dots is not None else None,
            }, sort_keys=True) + "\n", encoding="utf-8")
        except (OSError, cv2.error) as exc:
            self.failures += 1
            print(f"ANOMALY f={frame.frame_id} snapshot failed: {exc}", file=self._stdout)
            return
        self.snapshots += 1
        print(f"ANOMALY f={frame.frame_id} engaged with no bar and no dots in radius, saved {image_path}",
              file=self._stdout)


class MinimapSampler:
    def __init__(self, record_dir: Path, roi: tuple[int, int, int, int], events: TextIO,
                 stdout: TextIO, sample_ticks: int, sample_cap: int) -> None:
        self._directory = record_dir / "minimap"
        self._roi = roi
        self._events = events
        self._stdout = stdout
        self._sample_ticks = sample_ticks
        self._sample_cap = sample_cap
        self._engaged_ticks = 0
        self._attempts = 0
        self.samples = 0
        self.failures = 0

    def observe(self, frame: StampedFrame, state: GameState | None, mode: str) -> None:
        if state is None or not state.enemy_engaged or self._attempts >= self._sample_cap:
            return
        self._engaged_ticks += 1
        if self._engaged_ticks % self._sample_ticks:
            return
        self._attempts += 1
        try:
            x, y, width, height = self._roi
            image = frame.frame
            if x < 0 or y < 0 or width <= 0 or height <= 0 or y + height > image.shape[0] or x + width > image.shape[1]:
                raise OSError("minimap ROI does not fit the frame")
            ok, encoded = cv2.imencode(".png", image[y:y + height, x:x + width])
            if not ok:
                raise OSError("PNG encoding failed")
            self._directory.mkdir(parents=True, exist_ok=True)
            (self._directory / f"frame_{frame.frame_id}.png").write_bytes(encoded.tobytes())
            dots = state.minimap_enemy_dots
            cluster = dots.nearest_cluster if dots is not None else None
            record = {
                "event": "minimap_sample", "frame_id": frame.frame_id, "timestamp": frame.timestamp,
                "mode": mode, "enemy_present": state.enemy_present, "enemy_nearby": state.enemy_nearby,
                "dots_in_radius": dots.dots_in_radius if dots is not None else None,
                "est_in_radius": dots.est_in_radius if dots is not None else None,
                "nearest_cluster_distance": cluster.distance if cluster is not None else None,
                "dots": [asdict(dot) for dot in dots.dots] if dots is not None else [],
                "bearing_radius_px": dots.bearing_radius_px if dots is not None else None,
                "icons_ignored": dots.icons_ignored if dots is not None else None,
            }
            self._events.write(json.dumps(record, sort_keys=True) + "\n")
            self._events.flush()
        except Exception as exc:
            self.failures += 1
            print(f"MINIMAP f={frame.frame_id} sample failed: {exc}", file=self._stdout)
            return
        self.samples += 1


def _event(handle: TextIO | None, frame: StampedFrame, processor: TravelProcessor | None,
           event: str, **details: Any) -> None:
    if handle is None:
        return
    state = processor.latest_state if processor is not None else None
    record = {"frame_id": frame.frame_id, "timestamp": frame.timestamp, "event": event, **details}
    if event in ("action", "mode"):
        record.update(_engagement_flags(state))
    if state is not None:
        record.update({"screen_mode": state.screen_mode, "health_low": state.health_low,
                       "enemy_engaged": state.enemy_engaged, "mounted": state.mounted,
                       "pin_visible": state.pin_visible})
    handle.write(json.dumps(record, sort_keys=True) + "\n")
    handle.flush()


def _command_name(payload: Any, payloads: Mapping[str, dict[str, Any]]) -> str | None:
    return next((name for name, expected in payloads.items() if payload == expected), None)


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    deps = deps if deps is not None else Dependencies()
    args = parse_args(argv)
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])

    travel_config = load_travel_config(config_dir, season)
    navigation_config = load_navigation_config(config_dir, season)
    _validate_required_navigation_keys(navigation_config)
    combat_config = load_combat_config(config_dir, season)
    survival_config = load_survival_config(config_dir, season)

    buttons = load_buttons_config(config_dir / "buttons.yaml")
    commands = build_command_registry(buttons)
    loadout = load_combat_loadout(combat_config.loadout_path, set(buttons))
    payloads = {name: dict(commands.get(name)()) for name in buttons}
    duration_ms = _sustain_duration(loadout, payloads)

    record_dir = (args.record_dir.resolve() if args.record_dir is not None
                  else (REPO_ROOT / travel_config.record_output_dir).resolve())
    if args.record and record_dir.exists() and (not record_dir.is_dir() or any(record_dir.iterdir())):
        print(f"REFUSING recording: directory must be empty: {record_dir}", file=deps.stdout)
        return 1

    rois = load_rois(config_dir / "rois.yaml")
    season_overrides = load_season_overrides(config_dir, season)
    detectors = deps.build_detectors(config_dir / "detectors", rois, season_overrides)
    missing = [name for name in combat_config.detectors if name not in detectors]
    if missing:
        raise ValueError(f"combat config detector not present: '{missing[0]}'")

    health_config = load_health_config(config_dir, season)
    enemy_config = load_enemy_config(config_dir, season)
    updater = GameStateUpdater(detectors, health_config, enemy_config)

    with ExitStack() as cleanup:
        events: TextIO | None = None
        if args.record:
            record_dir.mkdir(parents=True, exist_ok=True)
            events = cleanup.enter_context((record_dir / "travel_events.jsonl").open("x", encoding="utf-8"))

        first_frame = StampedFrame(-1, 0.0, None)
        processor: TravelProcessor | None = None
        anomaly = AnomalyRecorder(record_dir, rois["minimap"], deps.stdout) if args.record else None
        sampler = (MinimapSampler(record_dir, rois["minimap"], events, deps.stdout,
                                  combat_config.minimap_sample_ticks, combat_config.minimap_sample_cap)
                   if events is not None else None)
        try:
            capture, first_frame = deps.build_capture(config_dir)
            cleanup.callback(_close_device, capture)
            output = DryRunOutput(payloads, deps.stdout) if args.dry_run else deps.build_output(config_dir)
            cleanup.callback(_close_device, output)

            navigation = NavigationProcessor(
                updater=None, state_differ=diff, commands=commands,
                latency_frames=capture.latency_frames, config=navigation_config,
            )
            combat = CombatProcessor(
                updater=None, state_differ=diff, commands=commands, loadout=loadout, config=combat_config,
                latency_frames=capture.latency_frames,
                potion_cooldown_seconds=health_config.potion_cooldown_s,
                run_opener=not args.skip_opener,
                standalone_survival=False,
                left_world_seconds=survival_config.left_world_seconds,
                episodic=True,
            )
            survival = SurvivalReflex(
                commands,
                loadout.potion.command if loadout.potion is not None else None,
                health_config.potion_cooldown_s,
                survival_config.left_world_seconds,
            )
            processor = TravelProcessor(updater, navigation, combat, survival, travel_config, capture.latency_frames)
            history = FrameHistory(capacity=travel_config.history_capacity)
            recorder = FrameRecorder(output_dir=record_dir) if args.record else None
            if recorder is not None:
                cleanup.callback(recorder.close)
            loop = BotLoop(capture=capture, output=output, processor=processor, history=history, clock=deps.time)
            cleanup.callback(loop.stop)
        except KeyboardInterrupt:
            print("KeyboardInterrupt: travel interrupted", file=deps.stdout)
            if duration_ms is not None:
                print(f"Sustain self-releases within {duration_ms} ms without further refreshes.", file=deps.stdout)
            _event(events, first_frame, processor, "terminal", status="interrupted")
            print("TERMINAL status=interrupted episodes=0 engagements=0 combat_timeouts=0 potions_used=0 bursts_sent=0 sustains_sent=0 rotation_casts=0 aims_sent=0 suspends=0 ticks=0 elapsed_s=0.000 fps=None anomaly_snapshots=0 anomaly_failures=0 stalls=0 bar_stalls=0 far_dot_stalls=0 static_stalls=0 pursuit_exclusions=0 minimap_samples=0 minimap_sample_failures=0", file=deps.stdout)
            return EXIT_CODES["interrupted"]

        assert processor is not None
        previous_mode = processor.mode
        first_timestamp: float | None = None
        last_frame = first_frame
        try:
            print(
                f"run_travel: season={season} latency_frames={capture.latency_frames}", file=deps.stdout,
            )
            print(
                f"travel min_navigate_dwell_ticks={travel_config.min_navigate_dwell_ticks} "
                f"reengage_cooldown_ticks={travel_config.reengage_cooldown_ticks} "
                f"travel_timeout_seconds={travel_config.travel_timeout_seconds:g} "
                f"max_combat_timeouts={travel_config.max_combat_timeouts} "
                f"history_capacity={travel_config.history_capacity} record_output_dir={travel_config.record_output_dir}",
                file=deps.stdout,
            )
            print(
                f"combat aim_threshold_degrees={combat_config.aim_threshold_degrees:g} "
                f"aim_stick_magnitude={combat_config.aim_stick_magnitude} "
                f"aim_move_duration_ms={combat_config.aim_move_duration_ms} "
                f"left_world_seconds={survival_config.left_world_seconds:g} record_dir={record_dir}",
                file=deps.stdout,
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
                current_mode = processor.mode
                if current_mode != previous_mode:
                    reason = processor.last_switch_reason
                    print(f"[f={frame.frame_id}] MODE {previous_mode.name} -> {current_mode.name} reason={reason}", file=deps.stdout)
                    _event(events, frame, processor, "mode", from_mode=previous_mode.value,
                           to_mode=current_mode.value, reason=reason)
                    if reason == "episode_stalled":
                        _event(events, frame, processor, "stall",
                               kind=combat.last_stall_kind, bearing=combat.last_stall_bearing)
                if action is not None:
                    command = _command_name(action.payload, payloads)
                    potion = loadout.potion is not None and command == loadout.potion.command
                    print(f"[f={frame.frame_id}] CAST {command if command is not None else str(action.payload)}{' POTION' if potion else ''}", file=deps.stdout)
                    if args.verbose:
                        print(f"[f={frame.frame_id}] ACTION {command} {action.payload}", file=deps.stdout)
                    _event(events, frame, processor, "action", command=command, payload=action.payload)
                if args.verbose and processor.counters.ticks % VERBOSE_STATE_INTERVAL_TICKS == 0:
                    state = processor.latest_state
                    assert state is not None
                    nearest = state.minimap_enemy_dots.nearest_cluster if state.minimap_enemy_dots else None
                    nearest_text = f"{nearest.dx:.1f},{nearest.dy:.1f},{nearest.distance:.1f},{nearest.est_count}" if nearest is not None else "None"
                    band_text = " ".join(
                        f"{name}_n={summary.dots_total} "
                        f"{name}_near={f'{summary.nearest_cluster.distance:.1f}' if summary.nearest_cluster else 'None'}"
                        for name, summary in state.minimap_enemy_dots.by_band.items()
                    ) if state.minimap_enemy_dots else ""
                    print(
                        f"[f={frame.frame_id}] mode={current_mode.name} nav_state={navigation.nav_state.name} "
                        f"enemy_engaged={state.enemy_engaged} nearest={nearest_text} "
                        f"{band_text + ' ' if band_text else ''}"
                        f"pin_visible={state.pin_visible} screen_mode={state.screen_mode} "
                        f"health_low={state.health_low} mounted={state.mounted} {_engagement_text(state)}", file=deps.stdout,
                    )
                if anomaly is not None:
                    anomaly.observe(frame, processor.latest_state, processor.counters.episodes)
                if sampler is not None:
                    sampler.observe(frame, processor.latest_state, current_mode.value)
                if recorder is not None:
                    recorder.record(frame, action)
                previous_mode = current_mode
            status = processor.status
        except KeyboardInterrupt:
            status = "interrupted"
            print("KeyboardInterrupt: travel interrupted", file=deps.stdout)
            if duration_ms is not None:
                print(f"Sustain self-releases within {duration_ms} ms without further refreshes.", file=deps.stdout)

        counters = processor.counters
        elapsed = last_frame.timestamp - first_timestamp if first_timestamp is not None else 0.0
        _event(events, last_frame, processor, "terminal", status=status)
        print(
            f"TERMINAL status={status} episodes={counters.episodes} engagements={counters.engagements} "
            f"combat_timeouts={counters.combat_timeouts} potions_used={counters.potions_used} "
            f"bursts_sent={counters.bursts_sent} sustains_sent={counters.sustains_sent} rotation_casts={counters.rotation_casts} "
            f"aims_sent={counters.aims_sent} suspends={counters.suspends} ticks={counters.ticks} "
            f"elapsed_s={elapsed:.3f} fps={loop.achieved_fps} "
            f"anomaly_snapshots={anomaly.snapshots if anomaly else 0} "
            f"anomaly_failures={anomaly.failures if anomaly else 0} stalls={counters.stalls} "
            f"bar_stalls={combat.bar_stalls} far_dot_stalls={combat.far_dot_stalls} "
            f"static_stalls={combat.static_stalls} pursuit_exclusions=0 "
            f"minimap_samples={sampler.samples if sampler else 0} "
            f"minimap_sample_failures={sampler.failures if sampler else 0}", file=deps.stdout,
        )
    if status in EXIT_CODES:
        return EXIT_CODES[status]
    print(status, file=deps.stdout)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
