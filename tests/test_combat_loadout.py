from __future__ import annotations

from pathlib import Path
import sys

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from d4_bot.combat.loadout import CombatLoadout, RotationStep, SustainSpec, load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config


BUTTONS_PATH = REPO_ROOT / "configs" / "buttons.yaml"
LOADOUT_PATH = REPO_ROOT / "configs" / "loadouts" / "blazing_scream_warlock.yaml"
REGISTRY_NAMES = set(load_buttons_config(BUTTONS_PATH))


@pytest.mark.parametrize(
    "command",
    [
        {},
        {"duration_ms": 80},
    ],
)
def test_commands_require_type_before_duration(command: dict) -> None:
    with pytest.raises(ValueError, match="missing required key 'type'"):
        build_command_registry({"command": command})


def test_unknown_command_type_lists_only_self_releasing_types() -> None:
    with pytest.raises(ValueError, match="Supported types: button_duration, hat_duration, move_duration, trigger_duration"):
        build_command_registry({"command": {"type": "unsupported", "duration_ms": 80}})


@pytest.mark.parametrize(
    "command",
    [
        {"type": "button_duration", "index": 1},
        {"type": "hat_duration", "hat_x": 0, "hat_y": 0},
        {"type": "move_duration", "move_x": 0, "move_y": 0},
        {"type": "trigger_duration", "trigger": 1},
        {"type": "trigger_duration", "trigger_lt": 1},
    ],
)
def test_existing_command_types_still_require_duration(command: dict) -> None:
    with pytest.raises(ValueError, match="missing required key 'duration_ms'"):
        build_command_registry({"command": command})


def test_real_button_config_builds_commands_and_preserves_existing_payloads() -> None:
    config = load_buttons_config(BUTTONS_PATH)
    registry = build_command_registry(config)
    assert {"sustain_a", "press_x", "press_y", "press_lb", "press_rb"} <= set(config)
    assert "hold_a" not in config and "release_a" not in config
    assert all(name in registry for name in config)
    assert registry.get("press_a")() == {"button_1": 1, "button_1_duration": 80}
    assert registry.get("press_b")() == {"button_2": 1, "button_2_duration": 80}
    assert registry.get("press_left_trigger")() == {"trigger_lt": 100, "trigger_lt_duration": 80}
    assert registry.get("press_rt")() == {"trigger": 100, "trigger_duration": 80}
    assert registry.get("sustain_x")() == {"button_0": 1, "button_0_duration": 500}
    assert registry.get("move_nav_burst")() == {
        "move_x": 0, "move_y": -100, "move_duration": 400,
    }
    payload = registry.get("sustain_a")()
    assert payload == {"button_1": 1, "button_1_duration": 500}
    assert isinstance(payload["button_1_duration"], int) and payload["button_1_duration"] > 0


def test_real_combat_loadout_loads_against_button_registry() -> None:
    loadout = load_combat_loadout(LOADOUT_PATH, REGISTRY_NAMES)
    assert isinstance(loadout, CombatLoadout)
    assert loadout.name == "blazing_scream_warlock"
    assert loadout.opener == ("press_rb",)
    assert loadout.engage == ("press_left_trigger",)
    assert loadout.sustain is not None
    assert (loadout.sustain.command, loadout.sustain.refresh_ticks) == (
        "sustain_a", 15,
    )
    assert loadout.potion is not None and loadout.potion.command == "press_lb"
    assert loadout.rotation == ()
    assert loadout.melee_reach_px is None


def test_paladin_melee_loadout() -> None:
    loadout = load_combat_loadout(REPO_ROOT / "configs" / "loadouts" / "paladin_melee.yaml", REGISTRY_NAMES)
    assert loadout.name == "paladin_melee" and loadout.opener == ()
    assert loadout.engage == ("press_y", "press_left_trigger")
    assert loadout.rotation == (
        RotationStep("press_a", 5.0), RotationStep("press_rt", 4.0, 0.5), RotationStep("press_rb", 10.0),
    )
    assert loadout.potion is not None and loadout.potion.command == "press_lb"
    assert loadout.sustain == SustainSpec("sustain_x", 15, "aim")
    assert loadout.melee_reach_px == 12


def _write_loadout(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "loadout.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _base_loadout() -> dict:
    return {
        "name": "test",
        "opener": [],
        "engage": [],
        "sustain": {
            "command": "sustain_a",
            "refresh_ticks": 1,
            "hold_behaviour": "aim",
        },
        "potion": {"command": "press_lb"},
        "rotation": [],
    }


@pytest.mark.parametrize("value", [0, -1, True, "12", float("nan"), float("inf")])
def test_invalid_melee_reach_names_file_and_key(tmp_path: Path, value: object) -> None:
    data = _base_loadout()
    data["melee_reach_px"] = value
    with pytest.raises(ValueError, match=r"loadout\.yaml: melee_reach_px:"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("value", [None, 2.5])
def test_optional_melee_reach(tmp_path: Path, value: float | None) -> None:
    data = _base_loadout()
    assert load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES).melee_reach_px is None
    data["melee_reach_px"] = value
    assert load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES).melee_reach_px == value


@pytest.mark.parametrize(
    ("field", "command"),
    [
        ("opener", ["missing"]),
        ("engage", ["missing"]),
        ("sustain", {"command": "missing", "refresh_ticks": 1, "hold_behaviour": "aim"}),
        ("potion", {"command": "missing"}),
        ("rotation", [{"command": "missing", "every_seconds": 1}]),
    ],
)
def test_loadout_rejects_unknown_commands(tmp_path: Path, field: str, command: object) -> None:
    data = _base_loadout()
    data[field] = command
    with pytest.raises(ValueError, match="unknown command"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_loadout_rejects_invalid_sustain_refresh_ticks(tmp_path: Path, value: object) -> None:
    data = _base_loadout()
    data["sustain"]["refresh_ticks"] = value
    with pytest.raises(ValueError, match="sustain.refresh_ticks"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("key", ["hold", "release", "unknown"])
def test_loadout_rejects_old_or_unknown_sustain_keys(tmp_path: Path, key: str) -> None:
    data = _base_loadout()
    data["sustain"][key] = "sustain_a"
    with pytest.raises(ValueError, match=f"sustain.{key}: unknown key"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("key", ["command", "refresh_ticks", "hold_behaviour"])
def test_loadout_rejects_missing_sustain_keys(tmp_path: Path, key: str) -> None:
    data = _base_loadout()
    del data["sustain"][key]
    with pytest.raises(ValueError, match=f"sustain.{key}: is required"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("value", [0, -1, True, "2", float("nan"), float("inf")])
def test_loadout_rejects_invalid_rotation_interval(tmp_path: Path, value: object) -> None:
    data = _base_loadout()
    data["rotation"] = [{"command": "press_x", "every_seconds": value}]
    with pytest.raises(ValueError, match=r"loadout\.yaml: rotation\[0\]\.every_seconds:"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("value", [0, -1, 1.01, True, "0.5", float("nan"), float("inf")])
def test_loadout_rejects_invalid_rotation_health(tmp_path: Path, value: object) -> None:
    data = _base_loadout()
    data["rotation"] = [{"command": "press_x", "every_seconds": 1, "min_health_fraction": value}]
    with pytest.raises(ValueError, match=r"loadout\.yaml: rotation\[0\]\.min_health_fraction:"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("field", ["delay_ticks", "gate", "unknown"])
def test_loadout_rejects_old_or_unknown_rotation_keys(tmp_path: Path, field: str) -> None:
    data = _base_loadout()
    data["rotation"] = [{"command": "press_x", "every_seconds": 1, field: None}]
    with pytest.raises(ValueError, match=rf"loadout\.yaml: rotation\[0\]\.{field}: unknown key"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


def test_loadout_rejects_unknown_top_level_key_and_missing_name(tmp_path: Path) -> None:
    data = _base_loadout()
    data["unknown"] = "value"
    with pytest.raises(ValueError, match="unknown top-level key"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)

    data = _base_loadout()
    del data["name"]
    with pytest.raises(ValueError, match="name: is required"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


def test_sustain_hold_behaviour_aim_is_accepted(tmp_path: Path) -> None:
    loadout = load_combat_loadout(_write_loadout(tmp_path, _base_loadout()), REGISTRY_NAMES)
    assert loadout.sustain is not None
    assert loadout.sustain.hold_behaviour == "aim"
    shipped = load_combat_loadout(LOADOUT_PATH, REGISTRY_NAMES)
    assert shipped.sustain is not None
    assert shipped.sustain.hold_behaviour == "aim"


def test_sustain_hold_behaviour_move_is_explicitly_unsupported(tmp_path: Path) -> None:
    data = _base_loadout()
    data["sustain"]["hold_behaviour"] = "move"
    with pytest.raises(ValueError, match="sustain.hold_behaviour: 'move' is not supported in M2 v1"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("value", ["other", "", None, True, 1, [], {}])
def test_sustain_hold_behaviour_rejects_unknown_values(tmp_path: Path, value: object) -> None:
    data = _base_loadout()
    data["sustain"]["hold_behaviour"] = value
    with pytest.raises(ValueError, match="sustain.hold_behaviour"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)
