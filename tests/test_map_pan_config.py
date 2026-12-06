from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.map_pan import map_pan_burst
from d4_bot.map_pan_config import load_map_pan_config


ROOT = Path(__file__).resolve().parents[1]


def test_config_loads_and_supports_layered_overrides(tmp_path: Path) -> None:
    (tmp_path / "map_pan.yaml").write_text((ROOT / "configs" / "map_pan.yaml").read_text(), encoding="utf-8")
    season = tmp_path / "seasons" / "s09"
    season.mkdir(parents=True)
    (season / "overrides.yaml").write_text(yaml.safe_dump({
        "map_pan": {"levels": {"FAR": {"hold_cap": 1300}}, "loop_margin_frames": 4},
    }))
    config = load_map_pan_config(tmp_path, "s09")
    assert config.far.hold_cap == 1300 and config.near.hold_cap == 1250
    assert config.gain == 0.7 and config.neighbours_radius_px == 40
    assert config.loop_margin_frames == 4


def test_loop_margin_default_and_zero() -> None:
    config = load_map_pan_config(ROOT / "configs", "s09")
    assert config.loop_margin_frames == 3
    assert replace(config, loop_margin_frames=0).loop_margin_frames == 0


def test_loop_margin_is_required(tmp_path: Path) -> None:
    values = yaml.safe_load((ROOT / "configs" / "map_pan.yaml").read_text())
    del values["map_pan"]["loop_margin_frames"]
    (tmp_path / "map_pan.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key 'loop_margin_frames'"):
        load_map_pan_config(tmp_path, "s09")


@pytest.mark.parametrize(("field", "value"), [
    ("far_taps", -1), ("near_taps", True), ("max_zoom_taps", 0), ("near_taps", 11),
    ("pan_settle_frames", -1), ("zoom_settle_frames", 1.5),
    ("loop_margin_frames", -1), ("loop_margin_frames", True), ("loop_margin_frames", 1.5),
    ("loop_margin_frames", 2147483648),
    ("min_push_ms", 0), ("min_push_ms", 501), ("max_push_ms", 2501),
    ("max_hold_ms", True), ("gain", 1.1), ("gain", float("nan")),
    ("coarse_radius_px", 39), ("near_radius_px", 0),
    ("snap_jump_factor", 1), ("max_pushes", 0), ("max_seconds", float("inf")),
    ("max_no_progress", 0), ("neighbours_radius_px", -1),
])
def test_config_rejects_invalid_values(field: str, value: object) -> None:
    config = load_map_pan_config(ROOT / "configs", "s09")
    with pytest.raises(ValueError):
        replace(config, **{field: value})


@pytest.mark.parametrize(("field", "value"), [
    ("tap_speed_px_s", 0), ("hold_v0", True), ("hold_cap", 449), ("hold_ramp_s", float("nan")),
])
def test_speed_rejects_invalid_values(field: str, value: object) -> None:
    config = load_map_pan_config(ROOT / "configs", "s09")
    with pytest.raises(ValueError):
        replace(config.far, **{field: value})


def test_map_pan_burst_builds_variable_payload() -> None:
    assert map_pan_burst(-100, 25, 200) == {"move_x": -100, "move_y": 25, "move_duration": 200}
    for args in ((101, 0, 10), (0, True, 10), (0, 0, 0), (0, 0, 2147483648)):
        with pytest.raises(ValueError):
            map_pan_burst(*args)


def test_aim_duration_registry_and_real_zoom_commands() -> None:
    buttons = load_buttons_config(ROOT / "configs" / "buttons.yaml")
    registry = build_command_registry(buttons)
    assert registry.get("map_zoom_in")() == {"aim_x": 0, "aim_y": 100, "aim_duration": 80}
    assert registry.get("map_zoom_out")() == {"aim_x": 0, "aim_y": -100, "aim_duration": 80}
    assert "map_pan_burst" not in registry


@pytest.mark.parametrize("command", [
    {"type": "aim_duration", "aim_x": 0, "duration_ms": 80},
    {"type": "aim_duration", "aim_y": 0, "duration_ms": 80},
    {"type": "aim_duration", "aim_x": True, "aim_y": 0, "duration_ms": 80},
    {"type": "aim_duration", "aim_x": 101, "aim_y": 0, "duration_ms": 80},
    {"type": "aim_duration", "aim_x": 0, "aim_y": -101, "duration_ms": 80},
    {"type": "aim_duration", "aim_x": 0, "aim_y": 0, "duration_ms": 0},
    {"type": "aim_duration", "aim_x": 0, "aim_y": 0, "duration_ms": 1.5},
])
def test_aim_duration_rejects_invalid_command(command: dict) -> None:
    with pytest.raises(ValueError):
        build_command_registry({"zoom": command})
