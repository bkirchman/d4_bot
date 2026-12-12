from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class SustainSpec:
    command: str
    refresh_ticks: int
    hold_behaviour: str = "aim"


@dataclass(frozen=True, slots=True)
class PotionSpec:
    command: str


@dataclass(frozen=True, slots=True)
class RotationStep:
    command: str
    every_seconds: float
    min_health_fraction: float | None = None


@dataclass(frozen=True, slots=True)
class CombatLoadout:
    name: str
    opener: tuple[str, ...]
    engage: tuple[str, ...]
    sustain: SustainSpec | None
    potion: PotionSpec | None
    rotation: tuple[RotationStep, ...]
    melee_reach_px: float | None = None


def _fail(path: Path, key: str, message: str) -> ValueError:
    return ValueError(f"{path}: {key}: {message}")


def _mapping(value: Any, path: Path, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(path, key, "must be a mapping")
    return value


def _command(value: Any, path: Path, key: str, registry_names: Collection[str]) -> str:
    if not isinstance(value, str):
        raise _fail(path, key, "must be a command name")
    if value not in registry_names:
        raise _fail(path, key, f"unknown command '{value}'")
    return value


def _command_list(value: Any, path: Path, key: str, registry_names: Collection[str]) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise _fail(path, key, "must be a list of command names")
    return tuple(_command(command, path, key, registry_names) for command in value)


def _positive_int(value: Any, path: Path, key: str, *, allow_zero: bool) -> int:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "non-negative" if allow_zero else "at least 1"
        raise _fail(path, key, f"must be an integer of {qualifier}")
    return value


def load_combat_loadout(path: str | Path, registry_names: Collection[str]) -> CombatLoadout:
    loadout_path = Path(path)
    loaded = yaml.safe_load(loadout_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise _fail(loadout_path, "root", "must be a mapping")

    allowed_keys = {"name", "opener", "engage", "sustain", "potion", "rotation", "melee_reach_px"}
    for key in loaded:
        if key not in allowed_keys:
            raise _fail(loadout_path, key, "unknown top-level key")
    if "name" not in loaded:
        raise _fail(loadout_path, "name", "is required")
    name = loaded["name"]
    if not isinstance(name, str) or not name:
        raise _fail(loadout_path, "name", "must be a non-empty string")

    opener = _command_list(loaded.get("opener", []), loadout_path, "opener", registry_names)
    engage = _command_list(loaded.get("engage", []), loadout_path, "engage", registry_names)

    sustain = None
    sustain_value = loaded.get("sustain")
    if sustain_value is not None:
        sustain_map = _mapping(sustain_value, loadout_path, "sustain")
        for key in sustain_map:
            if key not in {"command", "refresh_ticks", "hold_behaviour"}:
                raise _fail(loadout_path, f"sustain.{key}", "unknown key")
        for key in ("command", "refresh_ticks", "hold_behaviour"):
            if key not in sustain_map:
                raise _fail(loadout_path, f"sustain.{key}", "is required")
        command = _command(sustain_map["command"], loadout_path, "sustain.command", registry_names)
        refresh_ticks = _positive_int(
            sustain_map["refresh_ticks"], loadout_path, "sustain.refresh_ticks", allow_zero=False,
        )
        hold_behaviour = sustain_map["hold_behaviour"]
        if hold_behaviour == "move":
            raise _fail(loadout_path, "sustain.hold_behaviour", "'move' is not supported in M2 v1")
        if hold_behaviour != "aim":
            raise _fail(loadout_path, "sustain.hold_behaviour", "must be 'aim'")
        sustain = SustainSpec(command, refresh_ticks, hold_behaviour)

    potion = None
    potion_value = loaded.get("potion")
    if potion_value is not None:
        potion_map = _mapping(potion_value, loadout_path, "potion")
        if "command" not in potion_map:
            raise _fail(loadout_path, "potion.command", "is required")
        potion = PotionSpec(_command(potion_map["command"], loadout_path, "potion.command", registry_names))

    rotation_value = loaded.get("rotation", [])
    if not isinstance(rotation_value, list):
        raise _fail(loadout_path, "rotation", "must be a list")
    rotation = []
    for index, value in enumerate(rotation_value):
        key = f"rotation[{index}]"
        step = _mapping(value, loadout_path, key)
        for field in step:
            if field not in {"command", "every_seconds", "min_health_fraction"}:
                raise _fail(loadout_path, f"{key}.{field}", "unknown key")
        for field in ("command", "every_seconds"):
            if field not in step:
                raise _fail(loadout_path, f"{key}.{field}", "is required")
        command = _command(step["command"], loadout_path, f"{key}.command", registry_names)
        interval = step["every_seconds"]
        if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
            raise _fail(loadout_path, f"{key}.every_seconds", "must be a positive finite number")
        minimum = step.get("min_health_fraction")
        if minimum is not None and (
            isinstance(minimum, bool) or not isinstance(minimum, (int, float))
            or not math.isfinite(minimum) or not 0 < minimum <= 1
        ):
            raise _fail(loadout_path, f"{key}.min_health_fraction", "must be in (0, 1] or null")
        rotation.append(RotationStep(command, float(interval), float(minimum) if minimum is not None else None))

    reach = loaded.get("melee_reach_px")
    if reach is not None:
        if isinstance(reach, bool) or not isinstance(reach, (int, float)) or not math.isfinite(reach) or reach <= 0:
            raise _fail(loadout_path, "melee_reach_px", "must be a positive finite number or null")
        reach = float(reach)
    return CombatLoadout(name, opener, engage, sustain, potion, tuple(rotation), reach)
