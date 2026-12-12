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


def test_phase_gate_defaults_off_and_yaml_enables_it(tmp_path: Path) -> None:
    assert load_map_pan_config(ROOT / "configs", "s09").phase_gate is True
    values = yaml.safe_load((ROOT / "configs" / "map_pan.yaml").read_text())
    del values["map_pan"]["phase_gate"]
    (tmp_path / "map_pan.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    assert load_map_pan_config(tmp_path, "s09").phase_gate is False


def test_fine_card_radius_default_and_bounds(tmp_path: Path) -> None:
    values = yaml.safe_load((ROOT / "configs" / "map_pan.yaml").read_text())
    del values["map_pan"]["fine_card_accept_radius_px"]
    (tmp_path / "map_pan.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    config = load_map_pan_config(tmp_path, "s09")
    assert config.fine_card_accept_radius_px == 25
    assert replace(config, fine_card_accept_radius_px=config.near_radius_px)
    assert replace(config, fine_card_accept_radius_px=config.neighbours_radius_px)


@pytest.mark.parametrize(("field", "value"), [
    ("far_taps", -1), ("near_taps", True), ("max_zoom_taps", 0), ("near_taps", 11),
    ("pan_settle_frames", -1), ("zoom_settle_frames", 1.5),
    ("loop_margin_frames", -1), ("loop_margin_frames", True), ("loop_margin_frames", 1.5),
    ("loop_margin_frames", 2147483648),
    ("min_push_ms", 0), ("min_push_ms", 501), ("max_push_ms", 2501),
    ("max_hold_ms", True), ("gain", 1.1), ("gain", float("nan")),
    ("coarse_radius_px", 11), ("near_radius_px", 0),
    ("fine_card_accept_radius_px", 0), ("fine_card_accept_radius_px", 11),
    ("fine_card_accept_radius_px", 41), ("fine_card_accept_radius_px", True),
    ("fine_card_accept_radius_px", float("nan")),
    ("snap_jump_factor", 1), ("max_pushes", 0), ("max_seconds", float("inf")),
    ("max_no_progress", 0), ("neighbours_radius_px", -1),
    ("far_zoom_taps", 2), ("near_zoom_taps", -1), ("near_zoom_taps", 11),
    ("max_zoom_retries", True), ("zoom_noop_tolerance", 1),
    ("zoom_stability_tolerance", 0), ("zoom_stability_tolerance", 1),
    ("zoom_tap_ratio_expected", 1), ("zoom_tap_ratio_tolerance", 100),
    ("zoom_in_expected_ratios", []), ("zoom_in_expected_ratios", [1.622]),
    ("zoom_in_expected_ratios", [1.622, 1]), ("zoom_in_expected_ratios", [1.622, float("nan")]),
    ("zoom_in_expected_ratios", "bad"), ("zoom_in_ratio_tolerance_fraction", 1),
    ("zoom_in_ratio_tolerance_fraction", -0.1), ("zoom_in_ratio_tolerance_fraction", True),
    ("zoom_stability_mad", -1), ("zoom_stability_mad", 256), ("zoom_stability_mad", float("nan")),
    ("zoom_unstable_mad", 0.5), ("zoom_unstable_mad", 256), ("zoom_unstable_mad", float("nan")),
    ("card_mask_margin_px", -1), ("card_mask_margin_px", True),
    ("zoom_moved_ratio_delta", 0.04), ("zoom_moved_ratio_delta", 1), ("zoom_moved_ratio_delta", float("nan")),
    ("zoom_moved_stage1_inliers", 0), ("zoom_moved_stage1_inliers", True), ("zoom_moved_stage1_inliers", 2.5),
    ("card_band_confirm_reads", 0), ("card_band_confirm_reads", True),
    ("card_mask_band", [695, 55, 0, 605]), ("card_mask_band", [695, 55, 710]),
    ("scale_roi", [0, 0, 0, 500]), ("scale_roi", [0, 0, 960]),
    ("reticle_center", [918, True]), ("reticle_mask", [0, 0, 100, -1]),
    ("scale_hud_masks", "bad"), ("scale_hud_masks", [[0, 0, 0, 10]]),
    ("target_lost_reads", 0), ("map_lost_reads", 0), ("confirm_reads", 1),
    ("association_radius_px", 0), ("wrong_card_max_pushes", 0),
    ("wrong_card_max_ms", 401), ("wrong_card_max_ms", 49),
    ("hold_threshold_px", float("nan")), ("burst_ms", 80), ("resend_ms", 150),
    ("stick_magnitude", 101), ("max_compare_px", 81), ("speed_learning_gain", 1.1),
    ("progress_min_px", 0), ("zoom_in_command", ""),
    ("target_identity_radius_px", 0), ("target_identity_radius_px", float("nan")),
    ("push_undershoot", 0), ("push_undershoot", 1.1), ("push_undershoot", True),
    ("ramp_min_s", -0.1), ("ramp_min_s", float("inf")),
    ("dead_reckoning_error_fraction", -0.1), ("dead_reckoning_error_fraction", 2.1),
    ("phase_gate", 1), ("phase_gate", "true"), ("phase_gate", None),
    ("rescue_zoom_taps", 0), ("rescue_zoom_taps", 5), ("rescue_zoom_taps", True),
])
def test_config_rejects_invalid_values(field: str, value: object) -> None:
    config = load_map_pan_config(ROOT / "configs", "s09")
    with pytest.raises(ValueError):
        replace(config, **{field: value})


@pytest.mark.parametrize(("field", "value"), [
    ("tap_speed_px_s", 0), ("hold_v0", True), ("hold_cap", 449), ("hold_ramp_s", float("nan")),
    ("learned_prior_px_s", 0), ("learned_prior_px_s", True), ("learned_prior_px_s", float("nan")),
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
    for name in ("map_zoom_in", "map_zoom_out"):
        command = buttons[name]
        assert registry.get(name)() == {
            "aim_x": command["aim_x"], "aim_y": command["aim_y"], "aim_duration": command["duration_ms"],
        }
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


def test_skill_config_fields_and_zoom_commands() -> None:
    config = load_map_pan_config(ROOT / "configs", "s09")
    assert config.far_zoom_taps == config.near_zoom_taps == 1
    assert config.near_radius_px == 12 and config.rescue_zoom_taps is None
    assert config.fine_card_accept_radius_px == 25
    assert config.zoom_noop_tolerance == 0.04
    assert config.zoom_in_expected_ratios == (1.622, 1.875, 2.398, 3.324)
    assert config.zoom_in_ratio_tolerance_fraction == 0.15 and config.zoom_stability_mad == 1.0
    assert config.zoom_unstable_mad == 4.0 and config.card_mask_margin_px == 24
    assert tuple(config.card_mask_band) == (695, 55, 710, 605)
    assert config.zoom_moved_ratio_delta == 0.1 and config.zoom_moved_stage1_inliers == 20
    assert config.card_band_confirm_reads == 2
    assert config.far.tap_speed_px_s == 430 and config.far.learned_prior_px_s == 535
    assert config.far.speed_prior_px_s == 535
    assert config.near.speed_prior_px_s == config.near.tap_speed_px_s
    assert config.target_identity_radius_px == 60 and config.push_undershoot == 0.7
    assert config.ramp_min_s == 0.3 and config.dead_reckoning_error_fraction == 0.5
    assert config.pan_settle_frames == 15 and config.max_compare_px == 80
    commands = build_command_registry(load_buttons_config(ROOT / "configs" / "buttons.yaml"))
    config.validate_commands(commands)
    with pytest.raises(ValueError, match="unknown zoom command"):
        replace(config, zoom_in_command="missing").validate_commands(commands)
    commands.register("not_zoom", lambda: {"move_x": 100, "move_y": 0, "move_duration": 80})
    with pytest.raises(ValueError, match="aim_duration"):
        replace(config, zoom_in_command="not_zoom").validate_commands(commands)


@pytest.mark.parametrize("missing", ["max_zoom_retries", "scale_hud_masks", "near_zoom_taps"])
def test_skill_config_fields_required(tmp_path: Path, missing: str) -> None:
    values = yaml.safe_load((ROOT / "configs" / "map_pan.yaml").read_text())
    del values["map_pan"][missing]
    (tmp_path / "map_pan.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError, match=f"missing required key '{missing}'"):
        load_map_pan_config(tmp_path, "s09")


def test_new_fields_have_defaults_for_existing_configs(tmp_path: Path) -> None:
    values = yaml.safe_load((ROOT / "configs" / "map_pan.yaml").read_text())
    for key in ("zoom_in_expected_ratios", "zoom_in_ratio_tolerance_fraction", "zoom_stability_mad",
                "zoom_unstable_mad", "card_mask_margin_px", "card_mask_band",
                "zoom_tap_ratio_expected", "zoom_tap_ratio_tolerance", "zoom_moved_ratio_delta",
                "zoom_moved_stage1_inliers", "card_band_confirm_reads", "target_identity_radius_px",
                "push_undershoot", "ramp_min_s", "dead_reckoning_error_fraction"):
        del values["map_pan"][key]
    del values["map_pan"]["levels"]["FAR"]["learned_prior_px_s"]
    (tmp_path / "map_pan.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    config = load_map_pan_config(tmp_path, "s09")
    assert config.zoom_in_expected_ratios == (1.622, 1.875, 2.398, 3.324)
    assert config.zoom_stability_mad == 1.0
    assert config.zoom_unstable_mad == 4.0 and config.card_mask_margin_px == 24
    assert config.card_mask_band == (695, 55, 710, 605)
    assert config.zoom_moved_ratio_delta == 0.1 and config.zoom_moved_stage1_inliers == 20
    assert config.card_band_confirm_reads == 2
    assert config.far.learned_prior_px_s is None and config.far.speed_prior_px_s == 430
    assert config.target_identity_radius_px == 60 and config.push_undershoot == 0.7
    assert config.ramp_min_s == 0.3 and config.dead_reckoning_error_fraction == 0.5
