from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from framework.contrib.config import load_layered_config
from framework.contrib.detection import DebouncedFlag


@dataclass(frozen=True, slots=True)
class EnemyConfig:
    enter_evaluations: int
    exit_evaluations: int
    nearby_enter_evaluations: int | None = None
    nearby_exit_evaluations: int | None = None

    def __post_init__(self) -> None:
        DebouncedFlag(self.enter_evaluations, self.exit_evaluations)
        if self.nearby_enter_evaluations is not None or self.nearby_exit_evaluations is not None:
            for name in ("nearby_enter_evaluations", "nearby_exit_evaluations"):
                value = getattr(self, name)
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    raise ValueError(f"{name} must be an integer of at least 1")
            assert self.nearby_enter_evaluations is not None and self.nearby_exit_evaluations is not None
            DebouncedFlag(self.nearby_enter_evaluations, self.nearby_exit_evaluations)


def load_enemy_config(config_dir: str | Path, season: str) -> EnemyConfig:
    config_dir = Path(config_dir)
    merged = load_layered_config(
        config_dir / "enemy.yaml", config_dir / "seasons" / season / "overrides.yaml"
    )
    override = merged.get("enemy", {})
    if not isinstance(override, dict):
        raise ValueError("season override 'enemy' must be a mapping")
    values: dict[str, Any] = dict(merged)
    values.update(override)
    keys = ("enter_evaluations", "exit_evaluations", "nearby_enter_evaluations", "nearby_exit_evaluations")
    for key in keys:
        if key not in values:
            raise ValueError(f"enemy config missing required key '{key}'")
    for key in keys[2:]:
        if not isinstance(values[key], int) or isinstance(values[key], bool) or values[key] < 1:
            raise ValueError(f"{key} must be an integer of at least 1")
    return EnemyConfig(
        enter_evaluations=values["enter_evaluations"],
        exit_evaluations=values["exit_evaluations"],
        nearby_enter_evaluations=values["nearby_enter_evaluations"],
        nearby_exit_evaluations=values["nearby_exit_evaluations"],
    )
