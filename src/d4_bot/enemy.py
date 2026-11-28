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

    def __post_init__(self) -> None:
        DebouncedFlag(self.enter_evaluations, self.exit_evaluations)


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
    keys = ("enter_evaluations", "exit_evaluations")
    for key in keys:
        if key not in values:
            raise ValueError(f"enemy config missing required key '{key}'")
    return EnemyConfig(
        enter_evaluations=values["enter_evaluations"],
        exit_evaluations=values["exit_evaluations"],
    )
