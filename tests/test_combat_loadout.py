from __future__ import annotations

from pathlib import Path
import sys

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from d4_bot.combat.loadout import CombatLoadout, load_combat_loadout
from d4_bot.commands import build_command_registry, load_buttons_config


BUTTONS_PATH = REPO_ROOT / "configs" / "buttons.yaml"
LOADOUT_PATH = REPO_ROOT / "configs" / "loadouts" / "blazing_scream_warlock.yaml"
REGISTRY_NAMES = set(load_buttons_config(BUTTONS_PATH))


@pytest.mark.parametrize(
    ("pressed", "expected"),
    [(True, {"button_1": 1}), (False, {"button_1": 0})],
)
def test_button_state_payload_has_no_duration(pressed: bool, expected: dict[str, int]) -> None:
    registry = build_command_registry({
        "state": {"type": "button_state", "index": 1, "pressed": pressed},
    })
    assert registry.get("state")() == expected


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ({"type": "button_state", "pressed": True}, "missing required key 'index'"),
        ({"type": "button_state", "index": 1}, "missing required key 'pressed'"),
        ({"type": "button_state", "index": 1, "pressed": 1}, "pressed' must be a bool"),
        ({"type": "button_state", "index": True, "pressed": True}, "index' must be an integer"),
    ],
)
def test_button_state_rejects_missing_or_invalid_values(command: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_command_registry({"state": command})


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
    assert {"hold_a", "release_a", "press_x", "press_y", "press_lb", "press_rb"} <= set(config)
    assert all(name in registry for name in config)
    assert registry.get("press_a")() == {"button_1": 1, "button_1_duration": 80}
    assert registry.get("press_b")() == {"button_2": 1, "button_2_duration": 80}
    assert registry.get("press_left_trigger")() == {"trigger_lt": 100, "trigger_lt_duration": 80}
    assert registry.get("move_nav_burst")() == {
        "move_x": 0, "move_y": -100, "move_duration": 400,
    }


def test_real_combat_loadout_loads_against_button_registry() -> None:
    loadout = load_combat_loadout(LOADOUT_PATH, REGISTRY_NAMES)
    assert isinstance(loadout, CombatLoadout)
    assert loadout.name == "blazing_scream_warlock"
    assert loadout.opener == ("press_rb",)
    assert loadout.engage == ("press_left_trigger",)
    assert loadout.sustain is not None
    assert (loadout.sustain.hold, loadout.sustain.release, loadout.sustain.refresh_ticks) == (
        "hold_a", "release_a", 60,
    )
    assert loadout.potion is not None and loadout.potion.command == "press_lb"
    assert loadout.rotation == ()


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
            "hold": "hold_a",
            "release": "release_a",
            "refresh_ticks": 1,
        },
        "potion": {"command": "press_lb"},
        "rotation": [],
    }


@pytest.mark.parametrize(
    ("field", "command"),
    [
        ("opener", ["missing"]),
        ("engage", ["missing"]),
        ("sustain", {"hold": "missing", "release": "release_a", "refresh_ticks": 1}),
        ("sustain", {"hold": "hold_a", "release": "missing", "refresh_ticks": 1}),
        ("potion", {"command": "missing"}),
        ("rotation", [{"command": "missing", "delay_ticks": 0, "gate": "none"}]),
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


def test_loadout_rejects_equal_sustain_commands(tmp_path: Path) -> None:
    data = _base_loadout()
    data["sustain"]["release"] = data["sustain"]["hold"]
    with pytest.raises(ValueError, match="sustain.hold/release"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("gate", ["resource", "cooldown", "unsupported"])
def test_loadout_rejects_unsupported_rotation_gate(tmp_path: Path, gate: str) -> None:
    data = _base_loadout()
    data["rotation"] = [{"command": "press_x", "delay_ticks": 0, "gate": gate}]
    with pytest.raises(ValueError, match=f"gate '{gate}' is not supported in M1 v0"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gate_field", "resource"),
        ("gate_threshold", 5),
        ("gate_polarity", "below"),
    ],
)
def test_loadout_rejects_gate_fields_when_gate_is_none(tmp_path: Path, field: str, value: object) -> None:
    data = _base_loadout()
    data["rotation"] = [{"command": "press_x", "delay_ticks": 0, "gate": "none", field: value}]
    with pytest.raises(ValueError, match=f"rotation\\[0\\].{field}"):
        load_combat_loadout(_write_loadout(tmp_path, data), REGISTRY_NAMES)


@pytest.mark.parametrize("delay", [-1, True, 1.5])
def test_loadout_rejects_invalid_rotation_delay(tmp_path: Path, delay: object) -> None:
    data = _base_loadout()
    data["rotation"] = [{"command": "press_x", "delay_ticks": delay, "gate": "none"}]
    with pytest.raises(ValueError, match="rotation\\[0\\].delay_ticks"):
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
