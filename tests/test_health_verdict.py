from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.detection import FillLevelResult, ScreenModeResult
from framework.interfaces import StampedFrame
from d4_bot.health import HealthConfig, load_health_config
from d4_bot.state import GameState, GameStateUpdater, diff


@pytest.fixture
def health_config() -> HealthConfig:
    return load_health_config(REPO_ROOT / "configs", "s09")


def test_shipped_health_config(health_config: HealthConfig) -> None:
    assert health_config == HealthConfig(0.60, 0.70, 4, 1.0, 600)


class HealthDetector:
    def __init__(self) -> None:
        self.result: FillLevelResult | None = None
        self.last_inference_frame_id: int | None = None

    def update(self, frame: StampedFrame) -> FillLevelResult | None:
        return self.result


class ScreenDetector:
    mounted_evidence: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.result: ScreenModeResult | None = None
        self.last_inference_frame_id: int | None = None

    def update(self, frame: StampedFrame) -> ScreenModeResult | None:
        return self.result


class VerdictHarness:
    def __init__(self, config: HealthConfig) -> None:
        self.health = HealthDetector()
        self.screen = ScreenDetector()
        self.updater = GameStateUpdater({"health_globe": self.health, "screen_mode": self.screen}, config)

    def update(
        self, frame_id: int, mode: str, fraction: float | None,
        health_id: int | None = None, screen_id: int | None = None,
    ) -> GameState:
        self.health.last_inference_frame_id = frame_id if health_id is None else health_id
        self.screen.last_inference_frame_id = frame_id if screen_id is None else screen_id
        self.health.result = FillLevelResult(fraction is not None, None, fraction, None)
        self.screen.result = ScreenModeResult(mode, mode, ())
        return self.updater.update(StampedFrame(frame_id, float(frame_id), np.zeros((1, 1, 3), dtype=np.uint8)))


def test_hysteresis_and_recovery_from_unknown_or_occluded(health_config: HealthConfig) -> None:
    harness = VerdictHarness(health_config)
    for frame_id, mode, fill, expected in (
        (0, "IN_WORLD", 0.65, "OK"),
        (1, "IN_WORLD", 0.55, "LOW"),
        (2, "IN_WORLD", 0.60, "LOW"),
        (3, "IN_WORLD", 0.65, "LOW"),
        (4, "IN_WORLD", 0.70, "OK"),
        (5, "IN_WORLD", 0.65, "OK"),
        (6, "MAP", 0.55, "OCCLUDED"),
        (7, "IN_WORLD", 0.65, "OK"),
        (8, "IN_WORLD", 0.55, "LOW"),
    ):
        state = harness.update(frame_id, mode, fill)
        assert state.health_status == expected
        assert state.health_low is (expected == "LOW")


def test_missing_liquid_is_low_only_after_low(health_config: HealthConfig) -> None:
    harness = VerdictHarness(health_config)
    assert harness.update(0, "IN_WORLD", None).health_status == "OCCLUDED"
    assert harness.update(1, "IN_WORLD", 0.8).health_status == "OK"
    assert harness.update(2, "IN_WORLD", None).health_status == "OCCLUDED"
    assert harness.update(3, "IN_WORLD", 0.55).health_status == "LOW"
    assert harness.update(4, "IN_WORLD", None).health_status == "LOW"
    assert harness.update(5, "MAP", None).health_status == "OCCLUDED"
    assert harness.update(6, "IN_WORLD", None).health_status == "OCCLUDED"


@pytest.mark.parametrize("mode", ["MAP", "MENU_OTHER", "DEATH", "UNKNOWN", "LOADING"])
def test_non_world_is_occluded_even_with_visible_globe(health_config: HealthConfig, mode: str) -> None:
    state = VerdictHarness(health_config).update(10, mode, 0.2)
    assert (state.health_status, state.health_low) == ("OCCLUDED", False)


@pytest.mark.parametrize("stale", ["health", "screen"])
def test_stale_readings_take_priority_and_reset_hysteresis(health_config: HealthConfig, stale: str) -> None:
    harness = VerdictHarness(health_config)
    assert harness.update(10, "IN_WORLD", 0.55).health_status == "LOW"
    boundary = 20 - health_config.max_age_frames
    assert harness.update(20, "IN_WORLD", 0.65, boundary, boundary).health_status == "LOW"
    health_id = boundary - 1 if stale == "health" else 20
    screen_id = boundary - 1 if stale == "screen" else 20
    state = harness.update(20, "MAP", 0.55, health_id, screen_id)
    assert (state.health_status, state.health_low) == ("UNKNOWN", False)
    assert harness.update(21, "IN_WORLD", 0.65).health_status == "OK"


def test_missing_readings_and_bad_fill(health_config: HealthConfig) -> None:
    health = HealthDetector()
    screen = ScreenDetector()
    updater = GameStateUpdater({"health_globe": health, "screen_mode": screen}, health_config)
    frame = StampedFrame(0, 0.0, np.zeros((1, 1, 3), dtype=np.uint8))
    assert updater.update(frame).health_status == "UNKNOWN"
    health.result = FillLevelResult(True, 0, 0.5, 0)
    health.last_inference_frame_id = 0
    assert updater.update(frame).health_status == "UNKNOWN"
    screen.result = ScreenModeResult("IN_WORLD", "IN_WORLD", ())
    screen.last_inference_frame_id = 0
    health.result = None
    health.last_inference_frame_id = None
    assert updater.update(frame).health_status == "UNKNOWN"
    health.result = FillLevelResult(True, 0, None, 0)
    health.last_inference_frame_id = 0
    with pytest.raises(ValueError, match="without a fill fraction"):
        updater.update(frame)


def test_cooldown_does_not_affect_verdict(health_config: HealthConfig) -> None:
    a = VerdictHarness(health_config)
    b = VerdictHarness(replace(health_config, potion_cooldown_s=123.0))
    for frame_id, mode, fill in (
        (0, "IN_WORLD", 0.55), (1, "IN_WORLD", None),
        (2, "IN_WORLD", 0.65), (3, "IN_WORLD", 0.70),
        (4, "MAP", 0.2),
    ):
        first = a.update(frame_id, mode, fill)
        second = b.update(frame_id, mode, fill)
        assert (first.health_status, first.health_low) == (second.health_status, second.health_low)


def test_defaults() -> None:
    state = GameState(frame_id=0, timestamp=0.0, character_moving=False, character_moving_frame_id=0)
    assert (state.health_status, state.health_low) == ("UNKNOWN", False)


def _write_config(config_dir: Path, config: dict) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "health.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _config_values() -> dict:
    return {
        "low_threshold": 0.6, "release_threshold": 0.7, "max_age_frames": 4,
        "potion_cooldown_s": 5.0, "screen_unknown_hold_frames": 600,
    }


@pytest.mark.parametrize("key", [
    "low_threshold", "release_threshold", "max_age_frames", "potion_cooldown_s", "screen_unknown_hold_frames",
])
def test_config_missing_key(tmp_path: Path, key: str) -> None:
    cfg = _config_values()
    del cfg[key]
    _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match=f"missing required key '{key}'"):
        load_health_config(tmp_path, "test")


@pytest.mark.parametrize("key", [
    "low_threshold", "release_threshold", "max_age_frames", "potion_cooldown_s", "screen_unknown_hold_frames",
])
@pytest.mark.parametrize("value", ["not numeric", True, None])
def test_config_rejects_non_numeric(tmp_path: Path, key: str, value: object) -> None:
    cfg = _config_values()
    cfg[key] = value
    _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match=key):
        load_health_config(tmp_path, "test")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"low_threshold": 0.8}, "release_threshold"),
        ({"low_threshold": float("nan")}, "low_threshold"),
        ({"release_threshold": float("inf")}, "release_threshold"),
        ({"max_age_frames": -1}, "max_age_frames"),
        ({"max_age_frames": 2.5}, "max_age_frames"),
        ({"screen_unknown_hold_frames": -1}, "screen_unknown_hold_frames"),
        ({"screen_unknown_hold_frames": 2.5}, "screen_unknown_hold_frames"),
        ({"screen_unknown_hold_frames": float("nan")}, "screen_unknown_hold_frames"),
        ({"screen_unknown_hold_frames": float("inf")}, "screen_unknown_hold_frames"),
        ({"potion_cooldown_s": -1}, "potion_cooldown_s"),
        ({"low_threshold": -0.1}, "thresholds"),
    ],
)
def test_config_rejects_invalid_values(tmp_path: Path, changes: dict, message: str) -> None:
    cfg = _config_values()
    cfg.update(changes)
    _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match=message):
        load_health_config(tmp_path, "test")


def test_season_override_and_placeholder_loading(tmp_path: Path) -> None:
    _write_config(tmp_path, _config_values())
    override_path = tmp_path / "seasons" / "test" / "overrides.yaml"
    override_path.parent.mkdir(parents=True)
    override_path.write_text(yaml.safe_dump({"health": {
        "low_threshold": 0.4, "potion_cooldown_s": 12.0, "screen_unknown_hold_frames": 120,
    }}), encoding="utf-8")
    config = load_health_config(tmp_path, "test")
    assert config == HealthConfig(0.4, 0.7, 4, 12.0, 120)
    override_path.write_text(yaml.safe_dump({"health": "invalid"}), encoding="utf-8")
    with pytest.raises(ValueError, match="season override 'health' must be a mapping"):
        load_health_config(tmp_path, "test")


@pytest.mark.parametrize("hold_frames", [0, 7, 600])
def test_unknown_hold_inclusive_boundary_and_expiry(health_config: HealthConfig, hold_frames: int) -> None:
    harness = VerdictHarness(replace(health_config, screen_unknown_hold_frames=hold_frames))
    origin = 10
    assert harness.update(origin, "IN_WORLD", 0.8).health_status == "OK"
    state = harness.update(origin + hold_frames, "UNKNOWN", health_config.low_threshold / 2)
    assert (state.health_status, state.health_low) == ("LOW", True)
    assert state.screen_mode == "UNKNOWN"
    assert not state.mounted
    expired = harness.update(origin + hold_frames + 1, "UNKNOWN", health_config.low_threshold / 2)
    assert (expired.health_status, expired.health_low) == ("OCCLUDED", False)


@pytest.mark.parametrize("mode", ["MAP", "MENU_OTHER", "DEATH", "LOADING"])
def test_positive_nonworld_mode_overrides_hold_immediately(health_config: HealthConfig, mode: str) -> None:
    harness = VerdictHarness(health_config)
    assert harness.update(0, "IN_WORLD", 0.2).health_low
    state = harness.update(1, mode, 0.2)
    assert (state.health_status, state.health_low) == ("OCCLUDED", False)
    assert state.screen_mode == mode


def test_unknown_without_in_world_never_starts_hold(health_config: HealthConfig) -> None:
    harness = VerdictHarness(health_config)
    for frame_id in (0, 1, health_config.screen_unknown_hold_frames):
        state = harness.update(frame_id, "UNKNOWN", 0.2)
        assert (state.health_status, state.health_low) == ("OCCLUDED", False)


def test_new_in_world_reading_resets_hold_window(health_config: HealthConfig) -> None:
    harness = VerdictHarness(health_config)
    hold = health_config.screen_unknown_hold_frames
    harness.update(0, "IN_WORLD", 0.8)
    assert harness.update(hold, "UNKNOWN", 0.2).health_low
    reset = hold + 1
    assert harness.update(reset, "IN_WORLD", 0.8).health_status == "OK"
    assert harness.update(reset + hold, "UNKNOWN", 0.2).health_low
    assert harness.update(reset + hold + 1, "UNKNOWN", 0.2).health_status == "OCCLUDED"


def test_cached_in_world_uses_detector_origin_not_consumer_frame(health_config: HealthConfig) -> None:
    config = replace(health_config, screen_unknown_hold_frames=7)
    harness = VerdictHarness(config)
    origin = 10
    harness.update(origin, "IN_WORLD", 0.8)
    harness.update(origin + 1, "IN_WORLD", 0.8, screen_id=origin)
    assert harness.update(origin + config.screen_unknown_hold_frames, "UNKNOWN", 0.2).health_low
    expired = harness.update(origin + config.screen_unknown_hold_frames + 1, "UNKNOWN", 0.2)
    assert (expired.health_status, expired.health_low) == ("OCCLUDED", False)


@pytest.mark.parametrize("missing", ["health", "screen", "screen_result"])
def test_missing_reading_overrides_active_hold(health_config: HealthConfig, missing: str) -> None:
    harness = VerdictHarness(health_config)
    assert harness.update(0, "IN_WORLD", 0.2).health_low
    assert harness.update(1, "UNKNOWN", 0.2).health_low
    if missing == "health":
        harness.health.last_inference_frame_id = None
    elif missing == "screen":
        harness.screen.last_inference_frame_id = None
    else:
        harness.screen.result = None
    state = harness.updater.update(StampedFrame(2, 0.0, None))
    assert (state.health_status, state.health_low) == ("UNKNOWN", False)


@pytest.mark.parametrize("stale", ["health", "screen"])
def test_stale_reading_overrides_active_unknown_hold(health_config: HealthConfig, stale: str) -> None:
    harness = VerdictHarness(health_config)
    assert harness.update(0, "IN_WORLD", 0.2).health_low
    frame_id = health_config.max_age_frames + 1
    health_id = 0 if stale == "health" else frame_id
    screen_id = 0 if stale == "screen" else frame_id
    state = harness.update(frame_id, "UNKNOWN", 0.2, health_id=health_id, screen_id=screen_id)
    assert (state.health_status, state.health_low) == ("UNKNOWN", False)


def test_hold_changes_only_health_not_screen_diff_or_mounted(health_config: HealthConfig) -> None:
    harness = VerdictHarness(health_config)
    harness.screen.mounted_evidence = ("horse_corner",)
    harness.update(0, "IN_WORLD", 0.8)
    harness.screen.result = ScreenModeResult("IN_WORLD", "IN_WORLD", ("horse_corner",))
    previous = harness.updater.update(StampedFrame(0, 0.0, None))
    assert previous.mounted
    current = harness.update(1, "UNKNOWN", 0.2)
    edges = diff(previous, current)
    assert current.health_low
    assert current.screen_mode == "UNKNOWN"
    assert not current.mounted
    assert edges.screen_mode_changed
    assert not edges.death_entered
    dead = harness.update(2, "DEATH", 0.2)
    assert diff(current, dead).death_entered
    assert not dead.health_low


def test_unknown_hold_uses_frame_ids_not_timestamp(health_config: HealthConfig) -> None:
    harness = VerdictHarness(health_config)
    harness.update(0, "IN_WORLD", 0.8)
    harness.screen.result = ScreenModeResult("UNKNOWN", "UNKNOWN", ())
    harness.screen.last_inference_frame_id = 1
    harness.health.result = FillLevelResult(True, None, 0.2, None)
    harness.health.last_inference_frame_id = 1
    assert harness.updater.update(StampedFrame(1, float("inf"), None)).health_low


def test_zero_hold_config_is_valid(tmp_path: Path) -> None:
    cfg = _config_values()
    cfg["screen_unknown_hold_frames"] = 0
    _write_config(tmp_path, cfg)
    assert load_health_config(tmp_path, "test").screen_unknown_hold_frames == 0


@pytest.mark.parametrize("value", [True, -1, 1.5, None, "600"])
def test_health_config_direct_constructor_validates_hold(value: object) -> None:
    with pytest.raises(ValueError, match="screen_unknown_hold_frames"):
        HealthConfig(0.6, 0.7, 4, 5.0, value)


def test_combat_potion_waits_through_unknown_hold_until_first_in_world_frame(health_config: HealthConfig) -> None:
    from d4_bot.combat.config import load_combat_config
    from d4_bot.combat.loadout import load_combat_loadout
    from d4_bot.commands import build_command_registry, load_buttons_config
    from d4_bot.processors.combat import CombatProcessor

    config_dir = REPO_ROOT / "configs"
    config = load_combat_config(config_dir, "s09")
    buttons = load_buttons_config(config_dir / "buttons.yaml")
    commands = build_command_registry(buttons)
    loadout = load_combat_loadout(config.loadout_path, set(buttons))
    harness = VerdictHarness(health_config)
    processor = CombatProcessor(
        harness.updater, diff, commands, loadout, config,
        latency_frames=0, potion_cooldown_seconds=health_config.potion_cooldown_s, run_opener=False,
    )
    capture = type("Capture", (), {"fps": 60.0})()
    harness.update(0, "IN_WORLD", 0.8)
    assert processor.process(StampedFrame(0, 0.0, None), {"capture": capture}) is None
    for frame_id in range(1, 4):
        state = harness.update(frame_id, "UNKNOWN", health_config.low_threshold / 2)
        assert state.health_low and state.health_status == "LOW"
        assert state.screen_mode == "UNKNOWN"
        assert processor.process(StampedFrame(frame_id, 0.0, None), {"capture": capture}) is None
        assert processor.counters.potions_used == 0
    state = harness.update(4, "IN_WORLD", health_config.low_threshold / 2)
    assert state.health_low and state.screen_mode == "IN_WORLD"
    action = processor.process(StampedFrame(4, 0.0, None), {"capture": capture})
    assert action is not None and loadout.potion is not None
    assert action.frame_id == 4
    assert action.payload == commands.get(loadout.potion.command)()
    assert processor.counters.potions_used == 1
