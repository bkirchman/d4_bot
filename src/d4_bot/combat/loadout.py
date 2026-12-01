from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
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
    delay_ticks: int
    gate: str
    gate_field: str | None
    gate_threshold: int | float | None
    gate_polarity: str | None


@dataclass(frozen=True, slots=True)
class CombatLoadout:
    name: str
    opener: tuple[str, ...]
    engage: tuple[str, ...]
    sustain: SustainSpec | None
    potion: PotionSpec | None
    rotation: tuple[RotationStep, ...]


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

    allowed_keys = {"name", "opener", "engage", "sustain", "potion", "rotation"}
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
        for field in ("command", "delay_ticks", "gate"):
            if field not in step:
                raise _fail(loadout_path, f"{key}.{field}", "is required")
        command = _command(step["command"], loadout_path, f"{key}.command", registry_names)
        delay_ticks = _positive_int(
            step["delay_ticks"], loadout_path, f"{key}.delay_ticks", allow_zero=True,
        )
        gate = step["gate"]
        if gate != "none":
            raise _fail(loadout_path, f"{key}.gate", f"gate '{gate}' is not supported in M1 v0")
        for field in ("gate_field", "gate_threshold", "gate_polarity"):
            if step.get(field) is not None:
                raise _fail(loadout_path, f"{key}.{field}", "must be null or absent when gate is none")
        rotation.append(RotationStep(
            command, delay_ticks, gate, None, None, None,
        ))

    return CombatLoadout(name, opener, engage, sustain, potion, tuple(rotation))
