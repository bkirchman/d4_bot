"""Teleport to the Tree and select a Whisper reward."""

from __future__ import annotations

import argparse
import math
import sys
import time as timing
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TextIO

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.recording import FrameRecorder
from framework.interfaces import Action, CaptureSource, FrameProcessor, OutputDevice, StampedFrame
from framework.loop import BotLoop
from framework.temporal import FrameHistory

from d4_bot.capture import build_capture, build_output, load_hardware_config
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors import build_detectors, load_rois, load_season_overrides
from d4_bot.health import load_health_config
from d4_bot.map_pan_config import load_map_pan_config
from d4_bot.processors.turnin import TurnInSkill, TurnInState
from d4_bot.state import GameState, GameStateUpdater
from d4_bot.survival import SurvivalReflex, load_survival_config
from d4_bot.town_config import load_town_config
from d4_bot.turnin_config import load_turnin_config


DEFAULT_START_DELAY_SECONDS = 3.0
EXIT_CODES = {
    "turnin_done": 0, "teleport_failed": 2, "prompt_not_found": 5,
    "reward_dialog_missing": 5, "reward_not_accepted": 5, "mount_failed": 5, "timeout": 5,
    "crow_not_reached": 5, "crow_icon_missing": 5, "icon_lost": 5, "walk_blocked": 5,
    "character_dead": 3, "left_world": 4, "interrupted": 130,
}


@dataclass(frozen=True)
class Dependencies:
    build_capture: Callable[[Path], tuple[CaptureSource, StampedFrame]] = build_capture
    build_output: Callable[[Path], OutputDevice] = build_output
    build_detectors: Callable[..., dict[str, object]] = build_detectors
    time: Callable[[], float] = timing.monotonic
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
    parser = argparse.ArgumentParser(description="Turn in Whisper favors")
    parser.add_argument("--season", default=None)
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--start-delay", type=_non_negative_seconds, default=DEFAULT_START_DELAY_SECONDS)
    return parser.parse_args(argv)


class DryRunOutput(OutputDevice):
    def __init__(self, stdout: TextIO) -> None:
        self._stdout = stdout

    def execute(self, action: Action) -> None:
        print(f"DRY-RUN f={action.frame_id} {action.payload}", file=self._stdout)

    def close(self) -> None:
        pass


def _close_device(device: CaptureSource | OutputDevice) -> None:
    close = getattr(device, "close", None)
    if not callable(close):
        raise TypeError(f"{type(device).__name__} must provide close()")
    close()


class TurnInProcessor(FrameProcessor):
    def __init__(
        self, updater: GameStateUpdater, survival: SurvivalReflex, skill: TurnInSkill,
        start_delay: float, stdout: TextIO,
    ) -> None:
        self._updater = updater
        self._survival = survival
        self.skill = skill
        self._start_delay = start_delay
        self._countdown_start: float | None = None
        self._countdown_remaining: int | None = None
        self._stdout = stdout
        self.latest_state: GameState | None = None
        self.status: str | None = None

    def process(self, frame: StampedFrame, services: Mapping[str, Any]) -> Action | None:
        if self.status is not None:
            return None
        if self._countdown_start is None:
            self._countdown_start = frame.timestamp
        remaining = self._start_delay - (frame.timestamp - self._countdown_start)
        if remaining > 0:
            tick = math.ceil(remaining)
            if tick != self._countdown_remaining:
                print(f"Starting in {remaining:.1f}s...", file=self._stdout, flush=True)
                self._countdown_remaining = tick
            return None
        state = self._updater.update(frame)
        self.latest_state = state
        self.status = self._survival.check_terminal(frame, state)
        if self.status is not None:
            if self.status == "character_dead":
                self.skill.character_dead()
            return None
        action = self.skill.step(frame, state, services)
        self.status = self.skill.outcome
        return action


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    deps = deps if deps is not None else Dependencies()
    args = parse_args(argv)
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    config = load_turnin_config(config_dir, season)
    margin = load_map_pan_config(config_dir, season).loop_margin_frames
    town_config = load_town_config(config_dir, season)
    record_dir = (args.record_dir.resolve() if args.record_dir is not None
                  else (REPO_ROOT / "frames" / "turnin_run").resolve())
    if args.record and record_dir.exists() and (not record_dir.is_dir() or any(record_dir.iterdir())):
        print(f"REFUSING recording: directory must be empty: {record_dir}", file=deps.stdout)
        return 1
    commands = build_command_registry(load_buttons_config(config_dir / "buttons.yaml"))
    config.validate_commands(commands)
    town_config.validate_commands(commands)
    survival_config = load_survival_config(config_dir, season)
    rois = load_rois(config_dir / "rois.yaml")
    overrides = load_season_overrides(config_dir, season)
    include = ("screen_mode", "skill_bar_color", "interact_label", "reward_dialog", "minimap_crow")
    if config.favors_check:
        include += ("grim_favors",)
    detectors = deps.build_detectors(config_dir / "detectors", rois, overrides, include=include)
    updater = GameStateUpdater(detectors, load_health_config(config_dir, season))
    survival = SurvivalReflex(commands, None, 0.0, survival_config.left_world_seconds)
    status = "interrupted"
    skill: TurnInSkill | None = None

    with ExitStack() as cleanup:
        try:
            capture, _ = deps.build_capture(config_dir)
            cleanup.callback(_close_device, capture)
            output = DryRunOutput(deps.stdout) if args.dry_run else deps.build_output(config_dir)
            cleanup.callback(_close_device, output)
            crow = detectors.get("minimap_crow")
            reset_crow = getattr(crow, "reset", None)
            skill = TurnInSkill(commands, config, town_config, survival, capture.latency_frames, margin, reset_crow)
            processor = TurnInProcessor(updater, survival, skill, args.start_delay, deps.stdout)
            recorder = FrameRecorder(output_dir=record_dir) if args.record else None
            if recorder is not None:
                cleanup.callback(recorder.close)
            loop = BotLoop(capture, output, processor, FrameHistory(capacity=1), clock=deps.time)
            cleanup.callback(loop.stop)
            print(f"run_turnin: season={season} latency_frames={capture.latency_frames}", file=deps.stdout)
            loop.start()
            previous_skill = skill.state
            previous_screen: str | None = None
            while processor.status is None:
                frame, action = loop.step()
                if recorder is not None:
                    recorder.record(frame, action)
                state = processor.latest_state
                if state is None:
                    continue
                if state.screen_mode != previous_screen:
                    print(f"[f={frame.frame_id}] screen: {previous_screen} -> {state.screen_mode}", file=deps.stdout)
                    previous_screen = state.screen_mode
                if skill.state != previous_skill:
                    print(f"[f={frame.frame_id}] state: {previous_skill.name} -> {skill.state.name}", file=deps.stdout)
                    previous_skill = skill.state
                if action is not None:
                    print(f"[f={frame.frame_id}] ACTION {action.payload}", file=deps.stdout)
                if args.verbose:
                    label, dialog = state.interact_label, state.reward_dialog
                    mounted = f"mounted={state.mounted} " if skill.state.value in ("mount", "walk") else ""
                    creep = (
                        f"creep_steps={skill.creep_step_count} "
                        if skill.state == TurnInState.WALK and action is not None else ""
                    )
                    print(
                        f"[f={frame.frame_id}] state={skill.state.value} {mounted}{creep}"
                        f"label={label.present if label is not None else None} label_frame={state.interact_label_frame_id} "
                        f"dialog={dialog.present if dialog is not None else None} "
                        f"highlight={dialog.highlighted_row if dialog is not None else None}",
                        file=deps.stdout,
                    )
            status = processor.status
        except KeyboardInterrupt:
            print("KeyboardInterrupt: turn-in interrupted", file=deps.stdout)

    reason = skill.reason or skill.state.value if skill is not None else "startup"
    print(f"TURNIN outcome={status} reason={reason}", file=deps.stdout)
    if skill is not None and skill.verify_note is not None:
        print(f"TURNIN note={skill.verify_note}", file=deps.stdout)
    return EXIT_CODES[status]


if __name__ == "__main__":
    raise SystemExit(main())
