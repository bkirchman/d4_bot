from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

from d4_bot.travel import TravelConfig, load_travel_config


def test_shipped_travel_values_load() -> None:
    config = load_travel_config(REPO_ROOT / "configs", "s09")
    assert config.min_navigate_dwell_ticks == 12
    assert config.reengage_cooldown_ticks == 60
    assert config.travel_timeout_seconds == 600.0
    assert config.max_combat_timeouts == 2
    assert config.history_capacity == 64
    assert config.record_output_dir == "frames/travel_run"


@pytest.mark.parametrize("missing", [
    "min_navigate_dwell_ticks", "reengage_cooldown_ticks", "travel_timeout_seconds",
    "max_combat_timeouts", "history_capacity", "record_output_dir",
])
def test_missing_travel_key_rejected(tmp_path: Path, missing: str) -> None:
    (tmp_path / "travel.yaml").write_text(
        "travel:\n" + "".join(
            f"  {key}: {value}\n"
            for key, value in {
                "min_navigate_dwell_ticks": 12,
                "reengage_cooldown_ticks": 60,
                "travel_timeout_seconds": 600.0,
                "max_combat_timeouts": 2,
                "history_capacity": 64,
                "record_output_dir": "frames/travel_run",
            }.items()
            if key != missing
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=missing):
        load_travel_config(tmp_path, "s09")


@pytest.mark.parametrize("field,value", [
    ("min_navigate_dwell_ticks", -1), ("reengage_cooldown_ticks", -1),
    ("travel_timeout_seconds", 0), ("travel_timeout_seconds", float("inf")),
    ("max_combat_timeouts", 0), ("history_capacity", 0), ("record_output_dir", ""),
])
def test_invalid_travel_value_rejected(field: str, value: object) -> None:
    values = dict(
        min_navigate_dwell_ticks=12,
        reengage_cooldown_ticks=60,
        travel_timeout_seconds=600.0,
        max_combat_timeouts=2,
        history_capacity=64,
        record_output_dir="frames/travel_run",
    )
    values[field] = value
    with pytest.raises(ValueError):
        TravelConfig(**values)
