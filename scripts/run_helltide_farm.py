"""Farm Helltide enemies until a configured stop, then return to town."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from framework.contrib.recording import FrameRecorder
from framework.interfaces import Action
from framework.loop import BotLoop
from framework.temporal import FrameHistory

from d4_bot.capture import load_hardware_config
from d4_bot.combat.config import load_combat_config
from d4_bot.combat.loadout import load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors import load_rois, load_season_overrides
from d4_bot.enemy import load_enemy_config
from d4_bot.health import load_health_config
from d4_bot.helltide_farm_config import load_helltide_farm_config
from d4_bot.map_pan_config import load_map_pan_config
from d4_bot.minimap_walls_config import load_minimap_walls_config
from d4_bot.navigation_config import load_navigation_config, _validate_required_navigation_keys
from d4_bot.processors.combat import CombatProcessor
from d4_bot.processors.helltide_farm import HelltideFarmProcessor
from d4_bot.processors.pursue import PursueMode
from d4_bot.processors.town_teleport import TeleportToTownSkill
from d4_bot.processors.travel import TravelProcessor
from d4_bot.processors.whisper_loop import NEUTRAL
from d4_bot.state import GameStateUpdater, diff
from d4_bot.survival import SurvivalReflex, load_survival_config
from d4_bot.town_config import load_town_config
from d4_bot.wall_router import WallRouter
from run_map_pan import Dependencies as MapDependencies
from run_travel import Dependencies, DryRunOutput, DEFAULT_START_DELAY_SECONDS, _close_device, _countdown, _non_negative_seconds


@dataclass(frozen=True)
class FarmDependencies(Dependencies):
    build_text_engine: Callable = MapDependencies().build_text_engine


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _positive_minutes(value: str) -> float:
    result = _non_negative_seconds(value)
    if result == 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default=str(ROOT / "configs"))
    parser.add_argument("--season")
    parser.add_argument("--max-minutes", type=_positive_minutes)
    parser.add_argument("--cinder-target", type=_positive_int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--record-max-frames", type=_positive_int, default=20000)
    parser.add_argument("--start-delay", type=_non_negative_seconds, default=DEFAULT_START_DELAY_SECONDS)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, deps: FarmDependencies | None = None) -> int:
    from contextlib import ExitStack

    deps = deps or FarmDependencies()
    args = parse_args(argv)
    directory = (args.record_dir or ROOT / "frames" / "helltide_farm").resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        print(f"REFUSING non-empty run directory: {directory}", file=deps.stdout)
        return 1
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    config = load_helltide_farm_config(config_dir, season)
    if args.max_minutes is not None:
        config = replace(config, time_cap_seconds=args.max_minutes * 60)
    if args.cinder_target is not None:
        config = replace(config, cinder_target=args.cinder_target)
    health = load_health_config(config_dir, season)
    enemy = load_enemy_config(config_dir, season)
    survival_config = load_survival_config(config_dir, season)
    combat = load_combat_config(config_dir, season)
    town = load_town_config(config_dir, season)
    pan = load_map_pan_config(config_dir, season)
    navigation = load_navigation_config(config_dir, season)
    _validate_required_navigation_keys(navigation)
    navigation = {**navigation, **config.navigation_overrides}
    buttons = load_buttons_config(config_dir / "buttons.yaml")
    commands = build_command_registry(buttons)
    payloads = {name: dict(commands.get(name)()) for name in buttons}
    loadout = load_combat_loadout(combat.loadout_path, set(buttons))
    rois = load_rois(config_dir / "rois.yaml")
    overrides = load_season_overrides(config_dir, season)
    text = deps.build_text_engine()
    text.warmup()
    includes = tuple(dict.fromkeys((*combat.detectors, "minimap_motion", "interact_prompt", "helltide_panel")))
    field_detectors = deps.build_detectors(config_dir / "detectors", rois, overrides, include=includes,
                                           text_engine=text, season=season)
    town_detectors = deps.build_detectors(config_dir / "detectors", rois, overrides,
                                          include=("screen_mode", "skill_bar_color"))
    updaters = {"field": GameStateUpdater(field_detectors, health, enemy),
                "town": GameStateUpdater(town_detectors, health)}
    with ExitStack() as stack:
        directory.mkdir(parents=True, exist_ok=True)
        log = stack.enter_context((directory / "farm.jsonl").open("x", encoding="utf-8"))
        capture, first_frame = deps.build_capture(config_dir)
        stack.callback(_close_device, capture)
        output = DryRunOutput(payloads, deps.stdout) if args.dry_run else deps.build_output(config_dir)
        stack.callback(_close_device, output)
        def survival():
            return SurvivalReflex(commands, loadout.potion.command if loadout.potion else None,
                                  health.potion_cooldown_s, survival_config.left_world_seconds)
        router = (WallRouter(load_minimap_walls_config(config_dir), config.pursue_stop_radius_px,
                             ("red", "orange"), log, directory / "minimap" if args.record else None,
                             stuck_dir=directory / "stuck")
                  if config.routing_enabled else None)
        def field():
            pursue = PursueMode(commands, capture.latency_frames, navigation, config.pursue_stop_radius_px,
                                stall_exclusion_seconds=config.stall_exclusion_seconds,
                                stall_exclusion_degrees=config.stall_exclusion_degrees,
                                max_wall_exclusions=config.max_wall_exclusions, log_stream=log,
                                target_bands=("red", "orange"), keep_walking=True, router=router)
            fighter = CombatProcessor(updater=None, state_differ=diff, commands=commands, loadout=loadout,
                                      config=combat, latency_frames=capture.latency_frames,
                                      potion_cooldown_seconds=health.potion_cooldown_s, run_opener=True,
                                      standalone_survival=False,
                                      left_world_seconds=survival_config.left_world_seconds, episodic=True)
            return TravelProcessor(None, pursue, fighter, survival(), config.travel, capture.latency_frames)
        def make_town():
            return TeleportToTownSkill(commands, town, survival(), capture.latency_frames)
        processor = HelltideFarmProcessor(updaters, {"field": field, "town": make_town}, commands, config,
                                           capture.latency_frames, pan.loop_margin_frames, log, router=router)
        loop = BotLoop(capture, output, processor, FrameHistory(config.travel.history_capacity), clock=deps.time)
        recorder = FrameRecorder(directory) if args.record else None
        if recorder is not None:
            stack.callback(recorder.close)
        last_frame = first_frame
        recorded = 0
        try:
            _countdown(args.start_delay, deps)
            loop.start()
            stack.callback(loop.stop)
            while processor.outcome is None:
                last_frame, action = loop.step()
                if recorder is not None and recorded < args.record_max_frames:
                    recorder.record(last_frame, action)
                    recorded += 1
                if args.verbose and action is not None:
                    print(f"[f={last_frame.frame_id}] ACTION {action.payload}", file=deps.stdout)
        except KeyboardInterrupt:
            output.execute(Action(last_frame.frame_id, last_frame.timestamp, dict(NEUTRAL)))
            processor.interrupt(last_frame)
        print(json.dumps(processor.record, sort_keys=True, allow_nan=False), file=deps.stdout)
        return 130 if processor.outcome == "interrupted" else 0 if processor.outcome in (
            "cinder_target", "time_cap", "helltide_over") else 1


if __name__ == "__main__":
    raise SystemExit(main())
