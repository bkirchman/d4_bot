from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields
from pathlib import Path

from framework.contrib.config import load_layered_config


@dataclass(frozen=True, slots=True)
class WhisperSelectConfig:
    title_prefix: str
    objective_pattern: str
    min_expiry_minutes: float
    require_expiry: bool
    max_visits: int
    read_timeout_seconds: float
    field_agree_reads: int
    select_command: str
    pin_confirm_seconds: float = 2.0
    walk_radius_px: float = 150.0
    survey_stop_after_accepts: int = 1

    def __post_init__(self) -> None:
        for name in ("title_prefix", "objective_pattern", "select_command"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"whisper select config '{name}' must be non-empty")
        try:
            re.compile(self.objective_pattern)
        except re.error as exc:
            raise ValueError("invalid whisper select objective_pattern") from exc
        if not isinstance(self.require_expiry, bool):
            raise ValueError("require_expiry must be a boolean")
        for name in ("max_visits", "field_agree_reads", "survey_stop_after_accepts"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 2147483647:
                raise ValueError(f"invalid whisper select config '{name}'")
        for name in ("min_expiry_minutes", "read_timeout_seconds", "pin_confirm_seconds", "walk_radius_px"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not math.isfinite(value) or value < 0
                    or (name != "min_expiry_minutes" and value == 0)):
                raise ValueError(f"invalid whisper select config '{name}'")


def load_whisper_select_config(config_dir: str | Path, season: str) -> WhisperSelectConfig:
    directory = Path(config_dir)
    override = directory / "seasons" / season / "overrides.yaml"
    base = directory / "whisper_select.yaml"
    merged = load_layered_config(base, override) if override.exists() else load_layered_config(base)
    values = merged.get("whisper_select")
    if not isinstance(values, dict):
        raise ValueError("whisper select config 'whisper_select' must be a mapping")
    keys = [field.name for field in fields(WhisperSelectConfig)]
    for key in keys:
        if key not in values:
            raise ValueError(f"whisper select config missing required key '{key}'")
    return WhisperSelectConfig(**{key: values[key] for key in keys})
