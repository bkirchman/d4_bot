from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from d4_bot.combat.config import load_combat_config
from d4_bot.combat.loadout import load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config


CONFIG_DIR = REPO_ROOT / "configs"
KEYS = (
    "loadout_path", "opener_settle_seconds", "idle_clear_seconds",
    "engagement_timeout_seconds", "kill_verify_extra_ticks", "max_engagements",
    "detectors", "history_capacity", "record_output_dir",
    "aim_threshold_degrees", "aim_stick_magnitude", "aim_move_duration_ms",
)


def _values() -> dict:
    return yaml.safe_load((CONFIG_DIR / "combat.yaml").read_text(encoding="utf-8"))["combat"]


def _write_config(tmp_path: Path, values: dict) -> None:
    (tmp_path / "combat.yaml").write_text(yaml.safe_dump({"combat": values}), encoding="utf-8")


def test_real_combat_defaults_and_loadout() -> None:
    config = load_combat_config(CONFIG_DIR, "s09")
    assert config.loadout_path == (CONFIG_DIR / "loadouts" / "blazing_scream_warlock.yaml").resolve()
    assert config.loadout_path.is_file()
    assert config.opener_settle_seconds == 1.5
    assert config.idle_clear_seconds == 15.0
    assert config.engagement_timeout_seconds == 60.0
    assert config.kill_verify_extra_ticks == 12
    assert config.max_engagements == 10
    assert config.detectors == ("target_bar_presence", "target_bar_fill", "minimap_enemy_dots", "health_globe", "screen_mode")
    assert config.history_capacity == 64
    assert config.record_output_dir == "frames/combat_run"
    buttons = load_buttons_config(CONFIG_DIR / "buttons.yaml")
    registry = build_command_registry(buttons)
    loadout = load_combat_loadout(config.loadout_path, set(buttons))
    assert loadout.sustain is not None
    assert loadout.sustain.command in registry
    with pytest.raises(FrozenInstanceError):
        config.max_engagements = None
    assert not hasattr(config, "__dict__")


def test_season_override_replaces_values_and_preserves_other_defaults(tmp_path: Path) -> None:
    _write_config(tmp_path, _values())
    season_dir = tmp_path / "seasons" / "test"
    season_dir.mkdir(parents=True)
    override = {
        "loadout_path": "loadouts/custom.yaml",
        "opener_settle_seconds": 0,
        "idle_clear_seconds": 8,
        "engagement_timeout_seconds": 20,
        "kill_verify_extra_ticks": 0,
        "max_engagements": None,
        "detectors": ["screen_mode"],
        "history_capacity": 8,
        "record_output_dir": "frames/test",
    }
    (season_dir / "overrides.yaml").write_text(
        yaml.safe_dump({"combat": override, "health": {"potion_cooldown_s": 7}}), encoding="utf-8",
    )
    config = load_combat_config(str(tmp_path), "test")
    assert config.loadout_path == (tmp_path / "loadouts" / "custom.yaml").resolve()
    for name, value in override.items():
        if name == "detectors":
            assert config.detectors == tuple(value)
        elif name != "loadout_path":
            assert getattr(config, name) == value
    (season_dir / "overrides.yaml").write_text(
        yaml.safe_dump({"combat": {"max_engagements": 2}}), encoding="utf-8",
    )
    partial = load_combat_config(tmp_path, "test")
    assert partial.max_engagements == 2
    assert partial.idle_clear_seconds == _values()["idle_clear_seconds"]


@pytest.mark.parametrize("key", KEYS)
def test_missing_required_key_names_key(tmp_path: Path, key: str) -> None:
    values = _values()
    del values[key]
    _write_config(tmp_path, values)
    with pytest.raises(ValueError, match=key):
        load_combat_config(tmp_path, "test")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (key, value)
        for key in ("opener_settle_seconds", "idle_clear_seconds", "engagement_timeout_seconds")
        for value in (-1, float("nan"), float("inf"), float("-inf"), True, "1", None)
    ] + [
        ("idle_clear_seconds", 0),
        ("engagement_timeout_seconds", 0),
    ] + [
        ("kill_verify_extra_ticks", value) for value in (-1, True, 1.5, "1", None)
    ] + [
        ("max_engagements", value) for value in (0, -1, True, 1.5, "1")
    ] + [
        ("loadout_path", value) for value in (None, True, 7, [], {})
    ] + [
        ("detectors", value) for value in (None, True, "screen_mode", {}, [], [""], [" "], [1], [[]], ["a", "a"])
    ] + [
        ("history_capacity", value) for value in (None, True, 0, -1, 1.5, "64")
    ] + [
        ("record_output_dir", value) for value in (None, True, 1, [], "", " ")
    ],
)
def test_invalid_values_name_key(tmp_path: Path, key: str, value: object) -> None:
    values = _values()
    values[key] = value
    _write_config(tmp_path, values)
    with pytest.raises(ValueError, match=key):
        load_combat_config(tmp_path, "test")


@pytest.mark.parametrize("value", [None, [], "invalid", True])
def test_combat_root_and_override_must_be_mappings(tmp_path: Path, value: object) -> None:
    (tmp_path / "combat.yaml").write_text(yaml.safe_dump({"combat": value}), encoding="utf-8")
    with pytest.raises(ValueError, match="combat.*mapping"):
        load_combat_config(tmp_path, "test")
    _write_config(tmp_path, _values())
    season_dir = tmp_path / "seasons" / "test"
    season_dir.mkdir(parents=True)
    (season_dir / "overrides.yaml").write_text(yaml.safe_dump({"combat": value}), encoding="utf-8")
    with pytest.raises(ValueError, match="combat.*mapping"):
        load_combat_config(tmp_path, "test")


def test_shipped_aiming_config_values() -> None:
    config = load_combat_config(CONFIG_DIR, "s09")
    assert config.aim_threshold_degrees == 45.0
    assert config.aim_stick_magnitude == 100
    assert config.aim_move_duration_ms == 200


@pytest.mark.parametrize("value", [0, 180])
def test_aim_threshold_accepts_inclusive_boundaries(tmp_path: Path, value: float) -> None:
    values = _values()
    values["aim_threshold_degrees"] = value
    _write_config(tmp_path, values)
    assert load_combat_config(tmp_path, "test").aim_threshold_degrees == value


@pytest.mark.parametrize("value", [-1, 181, float("nan"), float("inf"), float("-inf"), True, "45", None])
def test_aim_threshold_rejects_invalid_values(tmp_path: Path, value: object) -> None:
    values = _values()
    values["aim_threshold_degrees"] = value
    _write_config(tmp_path, values)
    with pytest.raises(ValueError, match="aim_threshold_degrees"):
        load_combat_config(tmp_path, "test")


@pytest.mark.parametrize("key", ["aim_stick_magnitude", "aim_move_duration_ms"])
@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "100", None])
def test_aim_positive_integer_config_rejects_invalid_values(tmp_path: Path, key: str, value: object) -> None:
    values = _values()
    values[key] = value
    _write_config(tmp_path, values)
    with pytest.raises(ValueError, match=key):
        load_combat_config(tmp_path, "test")
